"""End-to-end tests for the HTTP API.

Engine ``fallback`` is pinned wherever audio is generated, so the suite runs in
well under a second and does not depend on downloaded models.
"""

from __future__ import annotations

import io
import wave

import pytest
from fastapi.testclient import TestClient

from app.main import app


@pytest.fixture()
def client():
    # The context manager runs the lifespan handler, which builds the service.
    with TestClient(app) as test_client:
        yield test_client


def _wav_info(payload: bytes) -> tuple[int, int, int]:
    with wave.open(io.BytesIO(payload), "rb") as handle:
        return handle.getnchannels(), handle.getframerate(), handle.getnframes()


class TestMetaEndpoints:
    def test_health_reports_engines(self, client):
        response = client.get("/api/health")
        assert response.status_code == 200
        body = response.json()
        assert body["status"] in {"ok", "degraded"}
        assert "fallback" in body["engines_available"]
        assert body["max_text_length"] > 0

    def test_config_exposes_limits_and_defaults(self, client):
        body = client.get("/api/config").json()
        assert body["max_text_length"] == 2000  # set by conftest
        assert body["history_limit"] == 5
        assert "wav" in body["formats"]
        assert body["default_voice"]

    def test_engines_list_marks_fallback_available(self, client):
        engines = client.get("/api/engines").json()
        by_id = {engine["id"]: engine for engine in engines}
        assert by_id["fallback"]["available"] is True
        assert len(by_id["fallback"]["voices"]) == 2

    def test_voices_can_be_filtered_by_engine(self, client):
        all_voices = client.get("/api/voices").json()
        assert all_voices
        fallback_only = client.get("/api/voices", params={"engine": "fallback"}).json()
        assert fallback_only
        assert {voice["engine"] for voice in fallback_only} == {"fallback"}

    def test_voice_schema_fields(self, client):
        voice = client.get("/api/voices").json()[0]
        for field in ("id", "name", "language", "engine", "quality", "sample_rate"):
            assert field in voice


class TestSynthesis:
    def test_generate_returns_playable_wav(self, client):
        response = client.post(
            "/api/tts",
            json={"text": "Halo dunia.", "engine": "fallback", "include_base64": False},
        )
        assert response.status_code == 200
        body = response.json()
        assert body["status"] == "ok"
        assert body["engine"] == "fallback"
        assert body["duration_seconds"] > 0
        assert body["audio_base64"] is None

        audio = client.get(body["audio_url"])
        assert audio.status_code == 200
        assert audio.headers["content-type"].startswith("audio/")
        channels, rate, frames = _wav_info(audio.content)
        assert channels == 1
        assert rate == body["sample_rate"]
        assert frames > 0

    def test_base64_payload_is_a_data_uri(self, client):
        body = client.post("/api/tts", json={"text": "Halo.", "engine": "fallback"}).json()
        assert body["audio_base64"].startswith("data:audio/")
        assert ";base64," in body["audio_base64"]

    def test_download_endpoint_sets_attachment(self, client):
        body = client.post(
            "/api/tts", json={"text": "Halo.", "engine": "fallback", "include_base64": False}
        ).json()
        response = client.get(body["download_url"])
        assert response.status_code == 200
        assert "attachment" in response.headers["content-disposition"]
        assert body["id"] in response.headers["content-disposition"]

    @pytest.mark.parametrize("speed", [0.5, 1.0, 2.0])
    def test_speed_is_accepted_and_shortens_audio(self, client, speed):
        slow = client.post("/api/tts", json={"text": "abababa", "engine": "fallback", "speed": 0.5}).json()
        current = client.post(
            "/api/tts", json={"text": "abababa", "engine": "fallback", "speed": speed}
        ).json()
        assert current["duration_seconds"] <= slow["duration_seconds"] + 0.01

    def test_long_text_is_chunked(self, client):
        text = "Ini kalimat uji coba. " * 40
        body = client.post(
            "/api/tts", json={"text": text, "engine": "fallback", "include_base64": False}
        ).json()
        assert body["chunk_count"] > 1
        assert body["duration_seconds"] > 1.0

    def test_mp3_request_falls_back_to_wav_without_ffmpeg(self, client):
        body = client.post(
            "/api/tts", json={"text": "Halo.", "engine": "fallback", "response_format": "mp3"}
        ).json()
        if body["format"] == "wav":
            assert any("mp3" in note.lower() or "ffmpeg" in note.lower() for note in body["notes"])
        else:  # pragma: no cover - only when ffmpeg exists
            assert body["format"] == "mp3"

    def test_text_preview_is_truncated(self, client):
        body = client.post("/api/tts", json={"text": "kata " * 60, "engine": "fallback"}).json()
        assert len(body["text_preview"]) <= 80
        assert body["char_count"] > 80


class TestValidation:
    def test_blank_text_is_rejected(self, client):
        assert client.post("/api/tts", json={"text": "   "}).status_code == 422

    def test_missing_text_is_rejected(self, client):
        assert client.post("/api/tts", json={}).status_code == 422

    def test_text_over_limit_is_rejected(self, client):
        response = client.post("/api/tts", json={"text": "a" * 2500, "engine": "fallback"})
        assert response.status_code == 422

    def test_out_of_range_speed_is_rejected(self, client):
        response = client.post("/api/tts", json={"text": "hi", "speed": 99})
        assert response.status_code == 422

    def test_unknown_voice_is_rejected(self, client):
        response = client.post("/api/tts", json={"text": "hi", "voice": "ghost"})
        assert response.status_code == 422

    def test_unknown_engine_returns_503(self, client):
        response = client.post("/api/tts", json={"text": "hi", "engine": "ghost"})
        assert response.status_code == 503

    def test_missing_audio_returns_404(self, client):
        assert client.get("/api/audio/does-not-exist").status_code == 404
        assert client.get("/api/audio/does-not-exist/download").status_code == 404


class TestHistory:
    def test_generated_audio_appears_in_history(self, client):
        client.delete("/api/history")
        body = client.post("/api/tts", json={"text": "Simpan ini.", "engine": "fallback"}).json()
        history = client.get("/api/history").json()
        assert any(item["id"] == body["id"] for item in history)
        assert history[0]["audio_url"].endswith(body["id"])

    def test_history_respects_limit_query(self, client):
        for _ in range(3):
            client.post("/api/tts", json={"text": "satu dua", "engine": "fallback"})
        assert len(client.get("/api/history", params={"limit": 2}).json()) == 2

    def test_delete_single_entry(self, client):
        body = client.post("/api/tts", json={"text": "hapus aku", "engine": "fallback"}).json()
        response = client.delete(f"/api/history/{body['id']}")
        assert response.status_code == 200
        assert response.json()["deleted"] == 1
        assert client.get(f"/api/audio/{body['id']}").status_code == 404

    def test_delete_unknown_entry_returns_404(self, client):
        assert client.delete("/api/history/nope").status_code == 404

    def test_clear_history_removes_everything(self, client):
        for _ in range(3):
            client.post("/api/tts", json={"text": "isi", "engine": "fallback"})
        assert client.delete("/api/history").status_code == 200
        assert client.get("/api/history").json() == []

    def test_history_is_capped_by_config(self, client):
        for index in range(8):
            client.post("/api/tts", json={"text": f"entri {index}", "engine": "fallback"})
        assert len(client.get("/api/history", params={"limit": 100}).json()) <= 5


class TestUiAndDocs:
    def test_index_page_is_served(self, client):
        response = client.get("/")
        assert response.status_code == 200
        assert "text/html" in response.headers["content-type"]
        assert "Swari" in response.text

    def test_compiled_stylesheet_is_served(self, client):
        response = client.get("/static/tailwind.css")
        assert response.status_code == 200
        assert "--tw-" in response.text  # a Tailwind custom property

    def test_javascript_bundle_is_served(self, client):
        assert client.get("/static/app.js").status_code == 200

    def test_openapi_schema_lists_endpoints(self, client):
        schema = client.get("/openapi.json").json()
        assert "/api/tts" in schema["paths"]
        assert "/api/voices" in schema["paths"]


class TestOperationalEndpoints:
    """The endpoints added for long-form work and observability."""

    def test_health_reports_operational_fields(self, client):
        body = client.get("/api/health").json()
        for field in ("storage", "auth_enabled", "rate_limit_per_minute", "text_normalization"):
            assert field in body, f"field operasional '{field}' hilang dari /api/health"

    def test_metrics_endpoint_serves_prometheus_text(self, client):
        response = client.get("/metrics")
        assert response.status_code in (200, 404)
        if response.status_code == 200:
            assert response.headers["content-type"].startswith("text/plain")

    def test_metrics_status(self, client):
        body = client.get("/api/metrics/status").json()
        assert "enabled" in body and "client_available" in body

    def test_stream_returns_wav_bytes(self, client):
        response = client.post("/api/tts/stream", json={"text": "Satu. Dua.", "engine": "fallback"})
        assert response.status_code == 200
        assert response.content[:4] == b"RIFF"
        assert response.content[8:12] == b"WAVE"
        assert len(response.content) > 1000

    def test_batch_reports_per_item_results(self, client):
        response = client.post(
            "/api/tts/batch",
            json={
                "items": [
                    {"text": "Satu.", "engine": "fallback"},
                    {"text": "", "engine": "fallback"},
                ]
            },
        )
        assert response.status_code == 200
        body = response.json()
        assert body["total"] == 2
        assert body["succeeded"] == 1
        assert body["failed"] == 1
        assert body["results"][1]["status"] == "error"

    def test_batch_produces_a_downloadable_zip(self, client):
        body = client.post("/api/tts/batch", json={"items": [{"text": "Satu.", "engine": "fallback"}]}).json()
        assert body["archive_url"]
        archive = client.get(body["archive_url"])
        assert archive.status_code == 200
        assert archive.headers["content-type"] == "application/zip"
        assert archive.content[:2] == b"PK"

    def test_batch_archive_missing_returns_404(self, client):
        assert client.get("/api/tts/batch/batch-does-not-exist").status_code == 404

    def test_job_lifecycle(self, client):
        created = client.post("/api/jobs", json={"text": "Job singkat.", "engine": "fallback"})
        assert created.status_code == 202
        job_id = created.json()["id"]

        import time

        deadline = time.time() + 10
        status = created.json()
        while time.time() < deadline:
            status = client.get(f"/api/jobs/{job_id}").json()
            if status["status"] in {"done", "failed", "cancelled"}:
                break
            time.sleep(0.05)

        assert status["status"] == "done"
        assert status["result"]["audio_url"].endswith(status["result"]["id"])

    def test_job_list_and_cancel(self, client):
        job_id = client.post("/api/jobs", json={"text": "Dibatalkan.", "engine": "fallback"}).json()["id"]
        assert isinstance(client.get("/api/jobs").json(), list)
        response = client.delete(f"/api/jobs/{job_id}")
        assert response.status_code == 200
        assert response.json()["status"] in {"cancelled", "done", "running"}

    def test_unknown_job_returns_404(self, client):
        assert client.get("/api/jobs/nope").status_code == 404
        assert client.delete("/api/jobs/nope").status_code == 404

    def test_text_normalization_applies_to_indonesian_numbers(self, client):
        body = client.post(
            "/api/tts",
            json={"text": "Tahun 2024 harganya Rp1.500.000.", "engine": "fallback"},
        ).json()
        preview = body["text_preview"]
        assert "dua ribu dua puluh empat" in preview
        assert "rupiah" in preview
        assert "2024" not in preview

    def test_sample_weight_endpoint(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Bobot"}).json()["id"]
        upload = client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("a.wav", voice_wav_bytes, "audio/wav"))],
        ).json()
        sample_id = upload["samples"][0]["id"]
        response = client.patch(f"/api/clones/{profile_id}/samples/{sample_id}", json={"weight": 2.5})
        assert response.status_code == 200
        assert response.json()["samples"][0]["weight"] == 2.5

    def test_clone_detail_includes_history_after_training(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Riwayat"}).json()["id"]
        client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("a.wav", voice_wav_bytes, "audio/wav"))],
        )
        client.post(f"/api/clones/{profile_id}/train")
        detail = client.get(f"/api/clones/{profile_id}").json()
        assert isinstance(detail["history"], list)
        assert detail["history"], "riwayat pelatihan kosong setelah training"
        assert "quality" in detail["history"][-1]
