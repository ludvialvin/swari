"""Voice cloning: sample storage, training and profile persistence.

A *clone profile* is a persisted description of somebody's voice. It is built by
uploading audio samples and then *training*, which measures the voice and stores
a "fingerprint" (median pitch, pitch range, brightness, spectral tilt and the
long-term average spectrum).

Layout on disk::

    clones/
      vc-20261230-ab12cd/
        profile.json          metadata + the trained fingerprint
        samples.json          one entry per uploaded file
        report.json           the training report
        reference.wav         concatenated usable audio (the fingerprint source)
        samples/<id>.wav      normalised mono samples at the clone sample rate

Training is deterministic and CPU-only, so it can be re-run at any time; the
synthesis half of the feature lives in :mod:`app.engines.clone`.
"""

from __future__ import annotations

import json
import logging
import re
import shutil
import threading
import uuid
from collections.abc import Iterable
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np

from app import audio as audio_utils
from app import audio_io
from app.config import Settings
from app.config import settings as default_settings
from app.dsp import VoiceFeatures, extract_features, features_from_dict, median_f0, score_quality

logger = logging.getLogger(__name__)

STATUS_DRAFT = "draft"
STATUS_TRAINING = "training"
STATUS_READY = "ready"
STATUS_FAILED = "failed"

QUALITY_LABELS_ID = {
    "insufficient": "kurang",
    "fair": "cukup",
    "good": "baik",
    "excellent": "sangat baik",
}

_ID_SAFE = re.compile(r"[^a-z0-9]+")


class CloneError(RuntimeError):
    """Raised for user-facing cloning problems (bad upload, untrainable profile)."""


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_clone_id() -> str:
    return f"vc-{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:6]}"


def new_sample_id() -> str:
    return f"s-{uuid.uuid4().hex[:8]}"


def slugify(value: str) -> str:
    slug = _ID_SAFE.sub("-", (value or "").strip().lower()).strip("-")
    return slug or "voice"


@dataclass
class CloneSample:
    """One uploaded recording."""

    id: str
    filename: str
    duration_seconds: float
    sample_rate: int
    channels: int = 1
    size_bytes: int = 0
    created_at: str = field(default_factory=_now)
    usable: bool = True
    warning: str | None = None
    #: Relative contribution to training (0.1-3.0). A quiet or noisy clip can be
    #: down-weighted instead of deleted.
    weight: float = 1.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "filename": self.filename,
            "duration_seconds": round(float(self.duration_seconds), 2),
            "sample_rate": int(self.sample_rate),
            "channels": int(self.channels),
            "size_bytes": int(self.size_bytes),
            "created_at": self.created_at,
            "usable": bool(self.usable),
            "warning": self.warning,
            "weight": round(float(self.weight), 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CloneSample:
        return cls(
            id=str(data.get("id") or new_sample_id()),
            filename=str(data.get("filename") or "sample.wav"),
            duration_seconds=float(data.get("duration_seconds") or 0.0),
            sample_rate=int(data.get("sample_rate") or 0),
            channels=int(data.get("channels") or 1),
            size_bytes=int(data.get("size_bytes") or 0),
            created_at=str(data.get("created_at") or _now()),
            usable=bool(data.get("usable", True)),
            warning=data.get("warning"),
            weight=float(data.get("weight", 1.0) or 1.0),
        )


@dataclass
class CloneProfile:
    """A voice clone: metadata plus, once trained, its measured fingerprint."""

    id: str
    name: str
    description: str = ""
    status: str = STATUS_DRAFT
    language: str = "id"
    created_at: str = field(default_factory=_now)
    updated_at: str = field(default_factory=_now)
    trained_at: str | None = None
    quality: str = "insufficient"
    quality_score: float = 0.0
    features: dict[str, Any] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    error: str | None = None
    #: Voice id of the engine voice used as the "donor" of the words.
    base_voice: str | None = None
    base_engine: str | None = None
    sample_count: int = 0
    total_sample_seconds: float = 0.0

    @property
    def voice_id(self) -> str:
        return f"clone:{self.id}"

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "description": self.description,
            "status": self.status,
            "voice_id": self.voice_id,
            "language": self.language,
            "created_at": self.created_at,
            "updated_at": self.updated_at,
            "trained_at": self.trained_at,
            "quality": self.quality,
            "quality_score": round(float(self.quality_score), 3),
            "features": dict(self.features),
            "notes": list(self.notes),
            "error": self.error,
            "base_voice": self.base_voice,
            "base_engine": self.base_engine,
            "sample_count": int(self.sample_count),
            "total_sample_seconds": round(float(self.total_sample_seconds), 2),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CloneProfile:
        return cls(
            id=str(data["id"]),
            name=str(data.get("name") or "Tanpa nama"),
            description=str(data.get("description") or ""),
            status=str(data.get("status") or STATUS_DRAFT),
            language=str(data.get("language") or "id"),
            created_at=str(data.get("created_at") or _now()),
            updated_at=str(data.get("updated_at") or _now()),
            trained_at=data.get("trained_at"),
            quality=str(data.get("quality") or "insufficient"),
            quality_score=float(data.get("quality_score") or 0.0),
            features=dict(data.get("features") or {}),
            notes=list(data.get("notes") or []),
            error=data.get("error"),
            base_voice=data.get("base_voice"),
            base_engine=data.get("base_engine"),
            sample_count=int(data.get("sample_count") or 0),
            total_sample_seconds=float(data.get("total_sample_seconds") or 0.0),
        )

    def features_object(self) -> VoiceFeatures | None:
        """Return the trained fingerprint, or None when not trained yet."""
        if self.status != STATUS_READY or not self.features:
            return None
        return features_from_dict(self.features)


def detect_multiple_speakers(sample_pitches: list[float], tolerance_ratio: float = 0.18) -> dict[str, Any]:
    """Heuristically decide whether the samples hold more than one speaker.

    Each sample contributes one median F0. Voices of one speaker cluster tightly
    (male/female ranges differ by roughly a factor of two), so a large spread
    between the clusters is a strong hint of mixed speakers. This is a heuristic,
    not a diarization model - the report says so.
    """
    pitches = sorted(float(p) for p in sample_pitches if p and p > 0)
    if len(pitches) < 2:
        return {"likely_multiple": False, "clusters": len(pitches), "spread_ratio": 1.0, "note": None}

    low, high = pitches[0], pitches[-1]
    spread = high / low if low > 0 else 1.0
    # Count distinct clusters by grouping values within the tolerance band.
    clusters = 1
    anchor = pitches[0]
    for value in pitches[1:]:
        if value > anchor * (1.0 + tolerance_ratio):
            clusters += 1
            anchor = value
    likely = clusters >= 2 and spread >= 1.35
    note = None
    if likely:
        note = (
            f"Sampel tampaknya berisi {clusters} kelompok pitch berbeda "
            f"({low:.0f}-{high:.0f} Hz). Kloning akan terdengar campur; "
            "pakai rekaman satu pembicara untuk hasil terbaik."
        )
    return {"likely_multiple": likely, "clusters": clusters, "spread_ratio": round(spread, 2), "note": note}


class CloneStore:
    """File-backed storage and trainer for clone profiles."""

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self.root = self.config.clones_dir
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    # ------------------------------------------------------------------ paths
    def profile_dir(self, profile_id: str) -> Path:
        return self.root / profile_id

    def _profile_file(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "profile.json"

    def _samples_file(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "samples.json"

    def _report_file(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "report.json"

    def reference_path(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "reference.wav"

    def sample_audio_path(self, profile_id: str, sample_id: str) -> Path:
        return self.profile_dir(profile_id) / "samples" / f"{sample_id}.wav"

    # ------------------------------------------------------------------- read
    def _read_json(self, path: Path, default: Any) -> Any:
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return default
        except Exception:
            logger.warning("unreadable JSON at %s", path, exc_info=True)
            return default

    def _write_json(self, path: Path, payload: Any) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_suffix(path.suffix + ".tmp")
        temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        temporary.replace(path)

    def list_profiles(self) -> list[CloneProfile]:
        profiles: list[CloneProfile] = []
        if not self.root.exists():
            return profiles
        for directory in sorted(self.root.iterdir()):
            if not directory.is_dir():
                continue
            data = self._read_json(directory / "profile.json", None)
            if not isinstance(data, dict):
                continue
            try:
                profile = CloneProfile.from_dict(data)
            except Exception:
                logger.warning("skipping malformed profile in %s", directory, exc_info=True)
                continue
            profiles.append(self._refresh_counts(profile))
        profiles.sort(key=lambda item: item.created_at, reverse=True)
        return profiles

    def get(self, profile_id: str) -> CloneProfile | None:
        data = self._read_json(self._profile_file(profile_id), None)
        if not isinstance(data, dict):
            return None
        try:
            return self._refresh_counts(CloneProfile.from_dict(data))
        except Exception:
            logger.warning("malformed profile %s", profile_id, exc_info=True)
            return None

    def list_samples(self, profile_id: str) -> list[CloneSample]:
        raw = self._read_json(self._samples_file(profile_id), [])
        samples: list[CloneSample] = []
        for item in raw if isinstance(raw, list) else []:
            try:
                sample = CloneSample.from_dict(item)
            except Exception:
                continue
            if self.sample_audio_path(profile_id, sample.id).exists():
                samples.append(sample)
        return samples

    def report(self, profile_id: str) -> dict[str, Any] | None:
        data = self._read_json(self._report_file(profile_id), None)
        return data if isinstance(data, dict) else None

    def _refresh_counts(self, profile: CloneProfile) -> CloneProfile:
        samples = self.list_samples(profile.id)
        profile.sample_count = len(samples)
        profile.total_sample_seconds = float(sum(s.duration_seconds for s in samples if s.usable))
        return profile

    # ------------------------------------------------------------------ write
    def create(self, name: str, description: str = "", language: str | None = None) -> CloneProfile:
        cleaned = (name or "").strip()
        if not cleaned:
            raise CloneError("Nama klon suara wajib diisi.")
        if len(cleaned) > 80:
            raise CloneError("Nama klon suara maksimum 80 karakter.")
        if self.config.clone_max_profiles > 0:
            existing = len(self.list_profiles())
            if existing >= self.config.clone_max_profiles:
                raise CloneError(
                    f"Batas {self.config.clone_max_profiles} profil klon tercapai. "
                    "Hapus yang tidak terpakai sebelum membuat yang baru."
                )

        profile = CloneProfile(
            id=new_clone_id(),
            name=cleaned,
            description=(description or "").strip()[:500],
            language=(language or self.config.clone_default_language or "id").lower(),
        )
        with self._lock:
            self.profile_dir(profile.id).mkdir(parents=True, exist_ok=True)
            (self.profile_dir(profile.id) / "samples").mkdir(parents=True, exist_ok=True)
            self._save(profile)
            self._write_json(self._samples_file(profile.id), [])
        logger.info("created clone profile %s (%s)", profile.id, profile.name)
        return profile

    def _save(self, profile: CloneProfile) -> None:
        profile.updated_at = _now()
        self._write_json(self._profile_file(profile.id), profile.to_dict())

    def _save_samples(self, profile_id: str, samples: list[CloneSample]) -> None:
        self._write_json(self._samples_file(profile_id), [sample.to_dict() for sample in samples])

    def delete(self, profile_id: str) -> bool:
        with self._lock:
            directory = self.profile_dir(profile_id)
            if not directory.exists():
                return False
            shutil.rmtree(directory, ignore_errors=True)
        logger.info("deleted clone profile %s", profile_id)
        return True

    # ---------------------------------------------------------------- uploads
    def add_samples(
        self, profile_id: str, uploads: Iterable[tuple[str, bytes]]
    ) -> tuple[CloneProfile, list[CloneSample], list[dict[str, str]]]:
        """Store, normalise and measure uploaded recordings.

        Returns ``(profile, accepted_samples, rejected)`` where each rejected
        entry is ``{"filename": ..., "reason": ...}`` so the UI can explain what
        went wrong per file instead of failing the whole upload.
        """
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")

        accepted: list[CloneSample] = []
        rejected: list[dict[str, str]] = []
        samples = self.list_samples(profile_id)
        target_rate = self.config.clone_sample_rate
        max_bytes = self.config.clone_max_upload_bytes

        for filename, payload in uploads:
            label = Path(filename or "sample").name
            try:
                if not payload:
                    raise CloneError("berkas kosong")
                if len(payload) > max_bytes:
                    raise CloneError(
                        f"ukuran {len(payload) / 1048576:.1f} MB melebihi batas "
                        f"{self.config.clone_max_upload_mb:.0f} MB"
                    )

                samples_array, rate = audio_io.decode_audio(payload, label)
                original_seconds = audio_io.duration_seconds(samples_array, rate)
                if original_seconds < self.config.clone_min_sample_seconds:
                    raise CloneError(
                        f"durasi {original_seconds:.2f}s terlalu pendek "
                        f"(minimum {self.config.clone_min_sample_seconds:.1f}s)"
                    )

                if rate != target_rate:
                    samples_array = audio_utils.resample_linear(samples_array, rate, target_rate)
                    rate = target_rate

                trimmed = audio_io.trim_silence(samples_array, rate)
                max_samples = int(self.config.clone_max_sample_seconds * rate)
                if trimmed.size > max_samples:
                    trimmed = trimmed[:max_samples]
                if trimmed.size < int(self.config.clone_min_sample_seconds * rate):
                    raise CloneError("hampir seluruh berkas berisi keheningan")

                level = audio_io.dbfs(trimmed)
                warning: str | None = None
                if level < -40.0:
                    warning = f"volume sangat rendah ({level:.1f} dBFS); hasil klon bisa lemah"
                elif level > -12.0:
                    warning = f"volume hampir clipping ({level:.1f} dBFS); pertimbangkan rekaman ulang"

                seconds = audio_io.duration_seconds(trimmed, rate)
                usable = seconds >= self.config.clone_min_sample_seconds and level > -50.0
                if not usable:
                    warning = warning or "sampel terlalu pelan untuk dipakai melatih"

                sample = CloneSample(
                    id=new_sample_id(),
                    filename=label,
                    duration_seconds=seconds,
                    sample_rate=rate,
                    channels=1,
                    size_bytes=len(payload),
                    usable=usable,
                    warning=warning,
                )
                with self._lock:
                    audio_utils.encode_wav(trimmed, rate, path=self.sample_audio_path(profile_id, sample.id))
                    samples.append(sample)
                    self._save_samples(profile_id, samples)
                    accepted.append(sample)
            except CloneError as exc:
                rejected.append({"filename": label, "reason": str(exc)})
            except audio_io.AudioDecodeError as exc:
                rejected.append({"filename": label, "reason": f"gagal didekode: {exc}"})
            except Exception as exc:  # pragma: no cover - defensive
                logger.exception("upload failed for %s", label)
                rejected.append({"filename": label, "reason": f"kesalahan tak terduga: {exc}"})

        # New audio invalidates a previous training run.
        if accepted and profile.status == STATUS_READY:
            profile.status = STATUS_DRAFT
            profile.notes = ["Sampel baru ditambahkan; latih ulang untuk memperbarui profil."]

        profile = self._refresh_counts(profile)
        with self._lock:
            self._save(profile)
        return profile, accepted, rejected

    def delete_sample(self, profile_id: str, sample_id: str) -> tuple[CloneProfile, list[CloneSample]]:
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")
        samples = self.list_samples(profile_id)
        remaining = [sample for sample in samples if sample.id != sample_id]
        if len(remaining) == len(samples):
            raise CloneError(f"Sampel '{sample_id}' tidak ditemukan.")
        with self._lock:
            self.sample_audio_path(profile_id, sample_id).unlink(missing_ok=True)
            self._save_samples(profile_id, remaining)
            if profile.status == STATUS_READY:
                profile.status = STATUS_DRAFT
            profile = self._refresh_counts(profile)
            self._save(profile)
        return profile, remaining

    # ---------------------------------------------------------------- training
    def train(
        self,
        profile_id: str,
        *,
        pitch_strength: float | None = None,
        timbre_strength: float | None = None,
    ) -> tuple[CloneProfile, dict[str, Any]]:
        """Measure the uploaded samples and store the voice fingerprint."""
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")

        samples = [sample for sample in self.list_samples(profile_id) if sample.usable]
        usable_seconds = float(sum(sample.duration_seconds for sample in samples))
        if not samples:
            raise CloneError(
                "Belum ada sampel yang bisa dipakai. Unggah rekaman 10-30 detik "
                "berisi satu suara tanpa musik."
            )
        if usable_seconds < self.config.clone_min_training_seconds:
            raise CloneError(
                f"Total audio {usable_seconds:.1f}s terlalu pendek untuk melatih "
                f"(minimum {self.config.clone_min_training_seconds:.0f}s)."
            )

        profile.status = STATUS_TRAINING
        profile.error = None
        with self._lock:
            self._save(profile)

        try:
            rate = self.config.clone_sample_rate
            parts: list[np.ndarray] = []
            sample_pitches: list[float] = []
            for sample in samples:
                path = self.sample_audio_path(profile_id, sample.id)
                decoded, decoded_rate = audio_io.decode_audio(path.read_bytes(), path.name)
                if decoded_rate != rate:
                    decoded = audio_utils.resample_linear(decoded, decoded_rate, rate)
                # Measure each clip so mixed speakers can be reported.
                pitch = median_f0(decoded, rate)
                if pitch > 0:
                    sample_pitches.append(pitch)
                # Weighting: repeat a clip proportionally to its weight so it counts
                # more (or less) in the LTAS average, without resampling artefacts.
                weight = max(0.1, min(3.0, float(sample.weight or 1.0)))
                repeats = max(1, int(round(weight * 2)))
                parts.extend([decoded] * repeats)

            # 250 ms of silence between clips keeps the LTAS from smearing across
            # unrelated samples.
            reference = audio_utils.concatenate(parts, rate, gap_ms=250.0)
            reference = audio_utils.normalize(reference, peak=0.95)
            if reference.size == 0:
                raise CloneError("Audio referensi kosong setelah penggabungan.")

            features = extract_features(reference, rate)
            speaker_check = detect_multiple_speakers(sample_pitches)
            if not features.has_spectrum():
                raise CloneError("Tidak cukup sinyal untuk mengukur karakter suara.")

            score, quality = score_quality(features, usable_seconds)
            notes = self._training_notes(features, usable_seconds, score, len(samples))
            if speaker_check["note"]:
                notes.append(speaker_check["note"])

            # Training succeeded: publish the fingerprint.
            profile.features = features.to_dict()
            profile.quality = quality
            profile.quality_score = score
            profile.notes = notes
            profile.status = STATUS_READY
            profile.trained_at = _now()
            with self._lock:
                audio_utils.encode_wav(reference, rate, path=self.reference_path(profile_id))

            report = {
                "profile_id": profile.id,
                "trained_at": profile.trained_at,
                "sample_count": len(samples),
                "usable_seconds": round(usable_seconds, 2),
                "reference_seconds": round(audio_io.duration_seconds(reference, rate), 2),
                "sample_rate": rate,
                "quality": quality,
                "quality_label": QUALITY_LABELS_ID.get(quality, quality),
                "quality_score": round(score, 3),
                "features": profile.features,
                "pitch_strength": float(
                    self.config.clone_pitch_strength if pitch_strength is None else pitch_strength
                ),
                "timbre_strength": float(
                    self.config.clone_timbre_strength if timbre_strength is None else timbre_strength
                ),
                "notes": notes,
                "speaker_check": speaker_check,
                "sample_weights": {sample.id: round(float(sample.weight or 1.0), 2) for sample in samples},
                "method": (
                    "Analisis pitch (autokorelasi) + long-term average spectrum. "
                    "Konversi dilakukan dengan pergeseran pitch WSOLA dan transfer "
                    "amplop spektral."
                ),
            }
            with self._lock:
                self._write_json(self._report_file(profile_id), report)
                self._append_history(profile_id, report)
                profile = self._refresh_counts(profile)
                self._save(profile)
            logger.info(
                "trained clone %s: %.1fs audio, quality=%s (%.2f)",
                profile.id,
                usable_seconds,
                quality,
                score,
            )
            return profile, report
        except CloneError as exc:
            profile.status = STATUS_FAILED
            profile.error = str(exc)
            profile.notes = [str(exc)]
            with self._lock:
                self._save(profile)
            raise
        except Exception as exc:  # pragma: no cover - defensive
            logger.exception("training failed for %s", profile_id)
            profile.status = STATUS_FAILED
            profile.error = f"Pelatihan gagal: {exc}"
            with self._lock:
                self._save(profile)
            raise CloneError(profile.error) from exc

    def _history_file(self, profile_id: str) -> Path:
        return self.profile_dir(profile_id) / "history.json"

    def _append_history(self, profile_id: str, report: dict[str, Any]) -> None:
        """Keep a bounded log of training runs (the newest last).

        Only the latest report is needed for synthesis, but seeing how quality
        changed as samples were added is genuinely useful, so a short history is
        kept alongside it.
        """
        history = self._read_json(self._history_file(profile_id), [])
        if not isinstance(history, list):
            history = []
        summary = {
            "trained_at": report.get("trained_at"),
            "sample_count": report.get("sample_count"),
            "usable_seconds": report.get("usable_seconds"),
            "quality": report.get("quality"),
            "quality_score": report.get("quality_score"),
            "median_f0_hz": (report.get("features") or {}).get("median_f0_hz"),
            "brightness_hz": (report.get("features") or {}).get("brightness_hz"),
            "speaker_check": report.get("speaker_check"),
        }
        history.append(summary)
        limit = max(1, self.config.clone_history_limit)
        self._write_json(self._history_file(profile_id), history[-limit:])

    def training_history(self, profile_id: str) -> list[dict[str, Any]]:
        history = self._read_json(self._history_file(profile_id), [])
        return history if isinstance(history, list) else []

    def set_sample_weight(
        self, profile_id: str, sample_id: str, weight: float
    ) -> tuple[CloneProfile, list[CloneSample]]:
        """Change how strongly one sample influences the trained voice."""
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")
        samples = self.list_samples(profile_id)
        target = next((sample for sample in samples if sample.id == sample_id), None)
        if target is None:
            raise CloneError(f"Sampel '{sample_id}' tidak ditemukan.")
        target.weight = max(0.1, min(3.0, float(weight)))
        with self._lock:
            self._save_samples(profile_id, samples)
            if profile.status == STATUS_READY:
                profile.status = STATUS_DRAFT
                profile.notes = ["Bobot sampel diubah; latih ulang untuk menerapkannya."]
            self._save(profile)
        return profile, samples

    @staticmethod
    def _training_notes(
        features: VoiceFeatures, usable_seconds: float, score: float, sample_count: int
    ) -> list[str]:
        notes: list[str] = []
        if usable_seconds < 8.0:
            notes.append(f"Audio latih hanya {usable_seconds:.1f}s. 10-30s memberi hasil jauh lebih stabil.")
        if features.voiced_ratio < 0.25:
            notes.append(
                "Porsi suara bersuara rendah; pastikan rekaman berisi ucapan, bukan musik atau derau."
            )
        if not features.is_pitched:
            notes.append("Pitch dasar tidak terdeteksi, jadi penyesuaian nada dinonaktifkan.")
        if features.f0_std_hz > 0 and features.median_f0_hz > 0:
            spread = features.f0_std_hz / features.median_f0_hz
            if spread > 0.3:
                notes.append("Rentang nada lebar - sampel mungkin berisi beberapa pembicara.")
        if sample_count == 1:
            notes.append("Baru satu sampel. Menambah rekaman lain meningkatkan kemiripan.")
        if score >= 0.8:
            notes.append("Kualitas sampel sangat baik untuk kloning.")
        if not notes:
            notes.append("Profil siap dipakai. Coba beberapa teks untuk menilai kemiripannya.")
        return notes

    def clear_training(self, profile_id: str) -> CloneProfile:
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")
        with self._lock:
            self.reference_path(profile_id).unlink(missing_ok=True)
            self._report_file(profile_id).unlink(missing_ok=True)
            profile.status = STATUS_DRAFT
            profile.features = {}
            profile.quality = "insufficient"
            profile.quality_score = 0.0
            profile.notes = []
            profile.error = None
            profile.trained_at = None
            self._save(profile)
        return profile

    # ----------------------------------------------------------------- helpers
    def set_base_voice(self, profile_id: str, voice_id: str, engine_id: str) -> CloneProfile:
        profile = self.get(profile_id)
        if profile is None:
            raise CloneError(f"Klon suara '{profile_id}' tidak ditemukan.")
        profile.base_voice = voice_id
        profile.base_engine = engine_id
        with self._lock:
            self._save(profile)
        return profile

    def trained_profiles(self) -> list[CloneProfile]:
        return [profile for profile in self.list_profiles() if profile.status == STATUS_READY]

    def stats(self) -> dict[str, Any]:
        profiles = self.list_profiles()
        return {
            "clones_total": len(profiles),
            "clones_ready": sum(1 for profile in profiles if profile.status == STATUS_READY),
            "clone_sample_seconds": round(sum(profile.total_sample_seconds for profile in profiles), 1),
            "clones_dir": str(self.root),
            "max_profiles": self.config.clone_max_profiles,
        }
