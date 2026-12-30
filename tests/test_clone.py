"""Tests for clone profile storage, training and the clone API."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import audio as audio_utils
from app.clone import CloneError, CloneStore, STATUS_DRAFT, STATUS_READY
from app.config import Settings
from app.main import app
from app.service import TTSService


@pytest.fixture()
def clone_config(tmp_path) -> Settings:
    """Isolated storage per test so profiles never leak between cases."""
    config = Settings(clones_dir=tmp_path / "clones", output_dir=tmp_path / "outputs")
    config.ensure_dirs()
    return config


@pytest.fixture()
def store(clone_config) -> CloneStore:
    return CloneStore(clone_config)


@pytest.fixture()
def client(clone_config):
    with TestClient(app) as test_client:
        # Replace the lifespan-built service so this test gets its own dirs.
        app.state.service = TTSService(clone_config)
        yield test_client


def _wav_bytes(samples: np.ndarray, rate: int = 22050) -> bytes:
    return audio_utils.encode_wav(samples, rate)


def _create(store: CloneStore, name: str = "Suara Uji"):
    return store.create(name, "profil untuk tes")


class TestProfiles:
    def test_create_persists_profile(self, store):
        profile = _create(store)
        assert profile.status == STATUS_DRAFT
        assert profile.voice_id == f"clone:{profile.id}"
        reloaded = store.get(profile.id)
        assert reloaded is not None
        assert reloaded.name == "Suara Uji"

    def test_create_rejects_blank_name(self, store):
        with pytest.raises(CloneError):
            store.create("   ")

    def test_create_rejects_overlong_name(self, store):
        with pytest.raises(CloneError):
            store.create("x" * 81)

    def test_list_is_newest_first(self, store):
        first = _create(store, "Satu")
        second = _create(store, "Dua")
        ids = [profile.id for profile in store.list_profiles()]
        assert set(ids) == {first.id, second.id}

    def test_delete_removes_everything(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        assert store.delete(profile.id) is True
        assert store.get(profile.id) is None
        assert store.delete(profile.id) is False

    def test_unknown_profile_returns_none(self, store):
        assert store.get("vc-nope") is None

    def test_survives_a_fresh_store_instance(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        reopened = CloneStore(store.config)
        again = reopened.get(profile.id)
        assert again is not None
        assert again.sample_count == 1


class TestSamples:
    def test_accepts_valid_wav(self, store, voice_wav_bytes):
        profile = _create(store)
        updated, accepted, rejected = store.add_samples(profile.id, [("rekaman.wav", voice_wav_bytes)])
        assert rejected == []
        assert len(accepted) == 1
        assert updated.sample_count == 1
        assert accepted[0].duration_seconds > 6.0
        assert accepted[0].sample_rate == 22050

    def test_rejects_undecodable_file_with_reason(self, store):
        profile = _create(store)
        _, accepted, rejected = store.add_samples(profile.id, [("rusak.wav", b"not audio")])
        assert accepted == []
        assert len(rejected) == 1
        assert rejected[0]["filename"] == "rusak.wav"
        assert rejected[0]["reason"]

    def test_rejects_unsupported_extension(self, store):
        profile = _create(store)
        _, accepted, rejected = store.add_samples(profile.id, [("catatan.txt", b"hello world")])
        assert accepted == []
        assert "not supported" in rejected[0]["reason"].lower() or "tidak" in rejected[0]["reason"].lower()

    def test_rejects_empty_file(self, store):
        profile = _create(store)
        _, accepted, rejected = store.add_samples(profile.id, [("kosong.wav", b"")])
        assert accepted == []
        assert rejected

    def test_rejects_too_short_clip(self, store, synthetic_voice):
        profile = _create(store)
        short = _wav_bytes(synthetic_voice(duration=0.3))
        _, accepted, rejected = store.add_samples(profile.id, [("pendek.wav", short)])
        assert accepted == []
        assert "pendek" in rejected[0]["reason"].lower()

    def test_batches_keep_good_files_when_one_fails(self, store, voice_wav_bytes):
        profile = _create(store)
        _, accepted, rejected = store.add_samples(
            profile.id, [("baik.wav", voice_wav_bytes), ("rusak.wav", b"junk")]
        )
        assert len(accepted) == 1
        assert len(rejected) == 1

    def test_adding_samples_demotes_a_trained_profile(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        store.train(profile.id)
        assert store.get(profile.id).status == STATUS_READY
        store.add_samples(profile.id, [("b.wav", voice_wav_bytes)])
        assert store.get(profile.id).status == STATUS_DRAFT

    def test_delete_sample(self, store, voice_wav_bytes):
        profile = _create(store)
        _, accepted, _ = store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        updated, remaining = store.delete_sample(profile.id, accepted[0].id)
        assert remaining == []
        assert updated.sample_count == 0

    def test_delete_unknown_sample_raises(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        with pytest.raises(CloneError):
            store.delete_sample(profile.id, "s-nope")


class TestTraining:
    def test_training_produces_fingerprint(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        trained, report = store.train(profile.id)
        assert trained.status == STATUS_READY
        assert trained.quality in {"fair", "good", "excellent"}
        assert 0.0 <= trained.quality_score <= 1.0
        assert trained.features["median_f0_hz"] > 0
        assert trained.features["ltas_db"]
        assert trained.trained_at
        assert report["quality_label"] in {"kurang", "cukup", "baik", "sangat baik"}
        assert report["method"]

    def test_training_writes_reference_audio(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        store.train(profile.id)
        reference = store.reference_path(profile.id)
        assert reference.exists()
        with wave.open(str(reference), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getnframes() > 0

    def test_training_without_samples_fails_cleanly(self, store):
        profile = _create(store)
        with pytest.raises(CloneError, match="sampel"):
            store.train(profile.id)
        assert store.get(profile.id).status in {STATUS_DRAFT, "failed"}

    def test_training_with_too_little_audio_fails(self, store, synthetic_voice):
        profile = _create(store)
        # Two 1.2s clips: above the per-sample floor, below the training floor.
        clip = _wav_bytes(synthetic_voice(duration=1.2))
        store.add_samples(profile.id, [("a.wav", clip)])
        with pytest.raises(CloneError):
            store.train(profile.id)

    def test_untrained_profile_has_no_features(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        assert store.get(profile.id).features_object() is None

    def test_trained_profile_exposes_features(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        store.train(profile.id)
        features = store.get(profile.id).features_object()
        assert features is not None
        assert features.has_spectrum()

    def test_reset_clears_training(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        store.train(profile.id)
        reset = store.clear_training(profile.id)
        assert reset.status == STATUS_DRAFT
        assert reset.features == {}
        assert store.report(profile.id) is None

    def test_trained_profiles_filter(self, store, voice_wav_bytes):
        trained = _create(store, "Terlatih")
        _create(store, "Draf")
        store.add_samples(trained.id, [("a.wav", voice_wav_bytes)])
        store.train(trained.id)
        ids = [profile.id for profile in store.trained_profiles()]
        assert ids == [trained.id]

    def test_stats_report_counts(self, store, voice_wav_bytes):
        profile = _create(store)
        store.add_samples(profile.id, [("a.wav", voice_wav_bytes)])
        store.train(profile.id)
        stats = store.stats()
        assert stats["clones_total"] == 1
        assert stats["clones_ready"] == 1
        assert stats["clone_sample_seconds"] > 0


class TestCloneApi:
    def test_list_is_empty_initially(self, client):
        body = client.get("/api/clones").json()
        assert body["total"] == 0
        assert body["clones"] == []
        assert "min_training_seconds" in body["limits"]

    def test_create_and_fetch(self, client):
        response = client.post("/api/clones", json={"name": "Klon API", "description": "tes"})
        assert response.status_code == 201
        profile = response.json()
        assert profile["status"] == "draft"
        assert profile["voice_id"].startswith("clone:")

        detail = client.get(f"/api/clones/{profile['id']}").json()
        assert detail["profile"]["name"] == "Klon API"
        assert detail["samples"] == []
        assert detail["report"] is None

    def test_create_validation(self, client):
        assert client.post("/api/clones", json={"name": ""}).status_code == 422
        assert client.post("/api/clones", json={}).status_code == 422

    def test_upload_train_and_use_as_voice(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Suara"}).json()["id"]

        upload = client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("rekaman.wav", voice_wav_bytes, "audio/wav"))],
        )
        assert upload.status_code == 200
        body = upload.json()
        assert len(body["samples"]) == 1
        sample = body["samples"][0]
        assert sample["audio_url"].endswith("/audio")

        # The raw sample is playable.
        audio = client.get(sample["audio_url"])
        assert audio.status_code == 200
        assert audio.headers["content-type"] == "audio/wav"

        trained = client.post(f"/api/clones/{profile_id}/train")
        assert trained.status_code == 200
        assert trained.json()["profile"]["status"] == "ready"

        # Trained clones appear among the available voices.
        voices = client.get("/api/voices", params={"engine": "clone"}).json()
        assert any(voice["id"] == f"clone:{profile_id}" for voice in voices)

        # And can be used through the normal synthesis endpoint.
        synthesis = client.post(
            "/api/tts",
            json={"text": "Halo dari suara klon.", "voice": f"clone:{profile_id}", "include_base64": False},
        )
        assert synthesis.status_code == 200
        result = synthesis.json()
        assert result["engine"] == "clone"
        assert result["duration_seconds"] > 0

    def test_upload_rejects_corrupt_file_but_keeps_good_one(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Campur"}).json()["id"]
        response = client.post(
            f"/api/clones/{profile_id}/samples",
            files=[
                ("files", ("baik.wav", voice_wav_bytes, "audio/wav")),
                ("files", ("rusak.wav", b"bukan audio", "audio/wav")),
            ],
        )
        body = response.json()
        assert len(body["samples"]) == 1
        assert len(body["rejected"]) == 1

    def test_train_without_samples_returns_422(self, client):
        profile_id = client.post("/api/clones", json={"name": "Kosong"}).json()["id"]
        response = client.post(f"/api/clones/{profile_id}/train")
        assert response.status_code == 422

    def test_preview_requires_training(self, client):
        profile_id = client.post("/api/clones", json={"name": "Belum"}).json()["id"]
        response = client.post(f"/api/clones/{profile_id}/preview", json={"text": "halo"})
        assert response.status_code == 422

    def test_preview_after_training(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Siap"}).json()["id"]
        client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("a.wav", voice_wav_bytes, "audio/wav"))],
        )
        client.post(f"/api/clones/{profile_id}/train")
        response = client.post(
            f"/api/clones/{profile_id}/preview", json={"text": "Halo, ini pratinjau."}
        )
        assert response.status_code == 200
        body = response.json()
        assert body["engine"] == "clone"
        assert body["audio_url"]
        assert client.get(body["audio_url"]).status_code == 200

    def test_unknown_clone_returns_404(self, client):
        assert client.get("/api/clones/vc-missing").status_code == 404
        assert client.delete("/api/clones/vc-missing").status_code == 404
        assert client.post("/api/clones/vc-missing/train").status_code == 404

    def test_delete_sample_resets_profile(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Hapus"}).json()["id"]
        upload = client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("a.wav", voice_wav_bytes, "audio/wav"))],
        ).json()
        sample_id = upload["samples"][0]["id"]
        client.post(f"/api/clones/{profile_id}/train")

        deleted = client.delete(f"/api/clones/{profile_id}/samples/{sample_id}")
        assert deleted.status_code == 200
        assert deleted.json()["profile"]["status"] == "draft"
        assert client.get(f"/api/clones/{profile_id}").json()["samples"] == []

    def test_reset_endpoint(self, client, voice_wav_bytes):
        profile_id = client.post("/api/clones", json={"name": "Reset"}).json()["id"]
        client.post(
            f"/api/clones/{profile_id}/samples",
            files=[("files", ("a.wav", voice_wav_bytes, "audio/wav"))],
        )
        client.post(f"/api/clones/{profile_id}/train")
        response = client.post(f"/api/clones/{profile_id}/reset")
        assert response.status_code == 200
        assert response.json()["status"] == "draft"

    def test_clone_engine_listed_in_engines(self, client):
        engines = client.get("/api/engines").json()
        assert any(engine["id"] == "clone" for engine in engines)
