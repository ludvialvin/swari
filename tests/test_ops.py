"""Tests for the operational modules: security, jobs, storage, verify, observability."""

from __future__ import annotations

import time

import numpy as np
import pytest
from fastapi import FastAPI
from fastapi.responses import PlainTextResponse
from fastapi.testclient import TestClient

from app import audio as audio_utils
from app import verify as audio_verify
from app.config import Settings
from app.jobs import STATUS_CANCELLED, STATUS_DONE, STATUS_FAILED, JobManager
from app.security import ApiKeyMiddleware, RateLimiterMiddleware, keys_match
from app.storage import LocalStorage, build_storage


# --------------------------------------------------------------------- security
class TestApiKey:
    def _app(self, key: str = "secret123") -> FastAPI:
        app = FastAPI()

        @app.get("/api/ping")
        def ping() -> dict:
            return {"ok": True}

        @app.get("/api/health")
        def health() -> dict:
            return {"ok": True}

        @app.get("/")
        def root() -> PlainTextResponse:
            return PlainTextResponse("ui")

        app.add_middleware(ApiKeyMiddleware, api_key=key)
        return app

    def test_missing_header_is_rejected(self):
        with TestClient(self._app()) as client:
            assert client.get("/api/ping").status_code == 401

    def test_wrong_key_is_rejected(self):
        with TestClient(self._app()) as client:
            assert client.get("/api/ping", headers={"X-API-Key": "nope"}).status_code == 401

    def test_valid_key_passes(self):
        with TestClient(self._app()) as client:
            assert client.get("/api/ping", headers={"X-API-Key": "secret123"}).status_code == 200

    def test_query_parameter_key_passes(self):
        # <audio src> cannot send headers, so the key may travel in the query.
        with TestClient(self._app()) as client:
            assert client.get("/api/ping?api_key=secret123").status_code == 200

    def test_public_paths_stay_open(self):
        with TestClient(self._app()) as client:
            assert client.get("/api/health").status_code == 200
            assert client.get("/").status_code == 200

    def test_401_body_names_the_code(self):
        with TestClient(self._app()) as client:
            assert client.get("/api/ping").json()["code"] == "unauthorized"

    def test_disabled_when_key_empty(self):
        with TestClient(self._app(key="")) as client:
            assert client.get("/api/ping").status_code == 200

    def test_keys_match_helpers(self):
        assert keys_match("abc", "abc") is True
        assert keys_match("abc", "abd") is False
        assert keys_match(None, "abc") is False
        assert keys_match("", "abc") is False


class TestRateLimiter:
    def _app(self, limit: int = 3) -> FastAPI:
        app = FastAPI()

        @app.get("/api/work")
        def work() -> dict:
            return {"ok": True}

        @app.get("/api/health")
        def health() -> dict:
            return {"ok": True}

        app.add_middleware(RateLimiterMiddleware, limit=limit, window_seconds=60, burst=limit)
        return app

    def test_allows_burst_then_rejects(self):
        with TestClient(self._app(3)) as client:
            codes = [client.get("/api/work").status_code for _ in range(5)]
        assert codes[:3] == [200, 200, 200]
        assert codes[3] == 429

    def test_429_includes_retry_after_and_limit_headers(self):
        with TestClient(self._app(1)) as client:
            client.get("/api/work")
            response = client.get("/api/work")
        assert response.status_code == 429
        assert "retry-after" in response.headers
        assert response.headers["x-ratelimit-limit"] == "1"
        assert response.json()["code"] == "rate_limited"

    def test_health_is_exempt(self):
        with TestClient(self._app(1)) as client:
            for _ in range(5):
                assert client.get("/api/health").status_code == 200

    def test_successful_response_carries_remaining(self):
        with TestClient(self._app(2)) as client:
            response = client.get("/api/work")
        assert response.headers["x-ratelimit-remaining"] == "1"

    def test_disabled_when_limit_zero(self):
        with TestClient(self._app(0)) as client:
            assert all(client.get("/api/work").status_code == 200 for _ in range(5))


# ------------------------------------------------------------------------- jobs
class TestJobManager:
    def test_job_runs_to_completion(self):
        manager = JobManager(max_workers=1)
        try:
            job = manager.submit("test", lambda j: {"value": 42})
            deadline = time.time() + 5
            while time.time() < deadline:
                current = manager.get(job.id)
                if current and current.finished:
                    break
                time.sleep(0.02)
            assert current.status == STATUS_DONE
            assert current.result == {"value": 42}
            assert current.progress == 1.0
        finally:
            manager.shutdown()

    def test_failure_is_captured_not_raised(self):
        manager = JobManager(max_workers=1)

        def boom(_job):
            raise RuntimeError("engine exploded")

        try:
            job = manager.submit("test", boom)
            deadline = time.time() + 5
            while time.time() < deadline:
                current = manager.get(job.id)
                if current and current.finished:
                    break
                time.sleep(0.02)
            assert current.status == STATUS_FAILED
            assert "engine exploded" in current.error
        finally:
            manager.shutdown()

    def test_cancel_marks_status(self):
        manager = JobManager(max_workers=1)

        def slow(_job):
            # Long enough that the cancel below lands first.
            time.sleep(0.5)
            return {"value": 1}

        try:
            job = manager.submit("test", slow)
            cancelled = manager.cancel(job.id)
            assert cancelled is not None
            assert cancelled.status == STATUS_CANCELLED
            assert cancelled.cancel_requested is True
        finally:
            manager.shutdown()

    def test_cancel_unknown_returns_none(self):
        manager = JobManager()
        try:
            assert manager.cancel("nope") is None
        finally:
            manager.shutdown()

    def test_list_and_stats(self):
        manager = JobManager(max_workers=1)
        try:
            for _ in range(3):
                manager.submit("test", lambda j: {})
            assert len(manager.list()) == 3
            assert manager.stats()["jobs_total"] == 3
        finally:
            manager.shutdown()

    def test_forget_removes_job(self):
        manager = JobManager()
        try:
            job = manager.submit("test", lambda j: {})
            assert manager.forget(job.id) is True
            assert manager.get(job.id) is None
            assert manager.forget(job.id) is False
        finally:
            manager.shutdown()


# ---------------------------------------------------------------------- storage
class TestLocalStorage:
    def test_put_get_exists_delete(self, tmp_path):
        storage = LocalStorage(tmp_path / "audio")
        storage.put("a.wav", b"hello")
        assert storage.get("a.wav") == b"hello"
        assert storage.exists("a.wav") is True
        storage.delete("a.wav")
        assert storage.exists("a.wav") is False
        assert storage.get("a.wav") is None

    def test_missing_key_returns_none(self, tmp_path):
        assert LocalStorage(tmp_path).get("nope.wav") is None

    def test_keys_are_sanitised(self, tmp_path):
        storage = LocalStorage(tmp_path)
        storage.put("../../escape.wav", b"x")
        # Must land inside the root, not above it.
        assert (tmp_path / "escape.wav").exists()

    def test_describe(self, tmp_path):
        info = LocalStorage(tmp_path).describe()
        assert info["backend"] == "local"

    def test_build_storage_defaults_to_local(self, tmp_path, monkeypatch):
        monkeypatch.delenv("TTS_STORAGE", raising=False)
        storage = build_storage(Settings(output_dir=tmp_path))
        assert storage.name == "local"

    def test_s3_without_bucket_falls_back(self, tmp_path, monkeypatch):
        monkeypatch.setenv("TTS_STORAGE", "s3")
        monkeypatch.delenv("TTS_S3_BUCKET", raising=False)
        storage = build_storage(Settings(output_dir=tmp_path))
        assert storage.name == "local"


# ----------------------------------------------------------------------- verify
class TestVerify:
    def test_accepts_normal_audio(self, tone):
        payload = audio_utils.encode_wav(tone, 16000)
        stats = audio_verify.verify_wav(payload)
        assert stats["peak"] > 0.1
        assert stats["duration"] == pytest.approx(1.0, abs=0.01)

    def test_rejects_silence(self):
        silent = np.zeros(16000, dtype=np.float32)
        payload = audio_utils.encode_wav(silent, 16000)
        with pytest.raises(audio_verify.AudioVerificationError, match="hening"):
            audio_verify.verify_wav(payload)

    def test_rejects_empty_audio(self):
        payload = audio_utils.encode_wav(np.zeros(0, dtype=np.float32), 16000)
        with pytest.raises(audio_verify.AudioVerificationError):
            audio_verify.verify_wav(payload)

    def test_rejects_non_wav_bytes(self):
        with pytest.raises(audio_verify.AudioVerificationError, match="tidak bisa dibaca"):
            audio_verify.verify_wav(b"not a wav file")

    def test_check_result_reports_instead_of_raising(self):
        ok, reason = audio_verify.check_result(np.zeros(100, dtype=np.float32), 16000, "halo")
        assert ok is False
        assert reason and "hening" in reason

    def test_check_result_accepts_audio(self, tone):
        ok, reason = audio_verify.check_result(tone, 16000, "halo")
        assert ok is True
        assert reason is None

    def test_check_result_empty(self):
        ok, reason = audio_verify.check_result(np.zeros(0, dtype=np.float32), 16000, "halo")
        assert ok is False
        assert "sampel" in reason

    def test_analyse_stats(self, tone):
        stats = audio_verify.analyse(tone, 16000)
        assert stats["samples"] == tone.size
        assert stats["duration"] == pytest.approx(1.0, abs=0.01)


# ---------------------------------------------------------------- observability
class TestObservability:
    def test_json_formatter_emits_valid_json(self):
        import json
        import logging

        from app.observability import JsonFormatter

        record = logging.LogRecord("test", logging.INFO, __file__, 1, "halo %s", ("dunia",), None)
        payload = json.loads(JsonFormatter().format(record))
        assert payload["msg"] == "halo dunia"
        assert payload["level"] == "INFO"
        assert "request_id" in payload

    def test_request_id_roundtrip(self):
        from app.observability import current_request_id, new_request_id, set_request_id

        original = current_request_id()
        try:
            identifier = new_request_id()
            set_request_id(identifier)
            assert current_request_id() == identifier
        finally:
            set_request_id(original)

    def test_metrics_render(self):
        from app.observability import metrics_available, render_metrics

        body = render_metrics()
        assert isinstance(body, bytes)
        if metrics_available():
            assert b"swari_" in body or b"python_" in body
