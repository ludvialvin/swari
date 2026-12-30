"""Voice-clone synthesis engine.

A clone is produced in two steps:

1. **Words** come from a normal TTS engine (``onnx``, ``espeak`` or
   ``fallback``) - the *base voice*, chosen by language when possible.
2. **Identity** comes from the trained profile: :func:`app.dsp.convert_voice`
   moves the base voice's pitch to the cloned speaker's median F0 and imposes
   the cloned speaker's long-term spectrum (which relocates formants and hence
   timbre).

Honest scope: this is a classical signal-processing voice conversion, not a
neural speaker-embedding model. It reproduces pitch and timbre convincingly
enough to recognise a voice, and it needs no GPU, no training framework and no
downloads. It does not reproduce a speaker's individual pronunciation habits,
and the result is best described as "the base speaker talking with the cloned
speaker's pitch and timbre".
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any

import numpy as np

from app.audio import as_float32
from app.config import Settings, settings as default_settings
from app.clone import STATUS_READY, CloneError, CloneProfile, CloneStore
from app.dsp import convert_voice
from app.engines.base import (
    EngineUnavailable,
    SynthesisError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    Voice,
)

if TYPE_CHECKING:  # pragma: no cover - typing only
    from app.service import TTSService

logger = logging.getLogger(__name__)

#: Maps a profile quality label to the coarse quality buckets the UI understands.
_QUALITY_BUCKETS = {
    "insufficient": "low",
    "fair": "low",
    "good": "medium",
    "excellent": "high",
}

#: Engines that must never be used as a base (prevents recursion).
_EXCLUDED_BASE_ENGINES = {"clone"}


class VoiceCloneEngine(TTSEngine):
    """Serves trained clone profiles as if they were ordinary voices."""

    id = "clone"
    label = "Voice Clone (hasil pelatihan)"
    description = (
        "Suara hasil kloning dari sampel yang Anda unggah. Teks diucapkan oleh "
        "mesin TTS dasar, lalu pitch dan timbrenya diubah mengikuti profil suara."
    )
    kind = "clone"

    def __init__(
        self,
        config: Settings | None = None,
        store: CloneStore | None = None,
        registry: Any | None = None,
        processor: "TTSService | None" = None,
    ) -> None:
        self.config = config or default_settings
        self.store = store
        self.registry = registry
        self.processor = processor

    # ------------------------------------------------------------------ wiring
    def attach(self, registry: Any, processor: "TTSService") -> None:
        """Late binding: the registry and service are built after this engine."""
        self.registry = registry
        self.processor = processor

    @property
    def _store(self) -> CloneStore:
        if self.store is None:
            raise EngineUnavailable("penyimpanan klon suara belum dikonfigurasi")
        return self.store

    def has_profiles(self) -> bool:
        try:
            return bool(self._store.trained_profiles())
        except EngineUnavailable:
            return False

    # ------------------------------------------------------------ availability
    def is_available(self) -> bool:
        """Available once at least one profile has been trained."""
        return self.has_profiles()

    def list_voices(self) -> list[Voice]:
        if self.store is None:
            return []
        try:
            profiles = self.store.trained_profiles()
        except Exception:  # pragma: no cover - defensive
            logger.exception("failed to list clone profiles")
            return []
        return [self._voice_for(profile) for profile in profiles]

    def _voice_for(self, profile: CloneProfile) -> Voice:
        quality = _QUALITY_BUCKETS.get(profile.quality, "medium")
        return Voice(
            id=profile.voice_id,
            name=profile.name,
            language=profile.language or "id",
            engine=self.id,
            quality=quality,
            sample_rate=self.config.clone_sample_rate,
            description=(
                f"Klon suara · {profile.sample_count} sampel · "
                f"{profile.total_sample_seconds:.1f}s audio · "
                f"kualitas {profile.quality}"
            ),
            extra={"clone_id": profile.id, "quality_score": profile.quality_score},
        )

    def resolve_voice(self, voice_id: str | None) -> Voice:
        if voice_id:
            profile = self._profile_from_voice_id(voice_id)
            if profile is not None:
                return self._voice_for(profile)
        voices = self.list_voices()
        if not voices:
            raise EngineUnavailable(
                "Belum ada klon suara yang selesai dilatih. Buat klon dan tekan Latih dulu."
            )
        return voices[0]

    # ---------------------------------------------------------------- synthesis
    def _profile_from_voice_id(self, voice_id: str) -> CloneProfile | None:
        if not voice_id:
            return None
        raw = voice_id.split(":", 1)[1] if voice_id.startswith("clone:") else voice_id
        profile = self._store.get(raw)
        if profile is None:
            raise SynthesisError(f"Klon suara '{raw}' tidak ditemukan.")
        if profile.status != STATUS_READY:
            raise SynthesisError(
                f"Klon '{profile.name}' belum selesai dilatih (status: {profile.status}). "
                "Latih ulang sebelum memakainya."
            )
        return profile

    def _pick_base(self, profile: CloneProfile) -> tuple[Any, Voice]:
        """Choose the engine/voice that supplies the words.

        Preference order: the profile's saved base voice, then any neural voice
        in the profile's language, then the registry default.
        """
        registry = self.registry
        if registry is None:
            raise EngineUnavailable("registry engine belum terhubung")

        candidates = [
            engine
            for engine in registry.available()
            if engine.id not in _EXCLUDED_BASE_ENGINES
        ]
        if not candidates:
            raise EngineUnavailable(
                "Tidak ada mesin TTS dasar yang tersedia untuk menghasilkan suara."
            )

        if profile.base_voice:
            for engine in candidates:
                try:
                    voices = engine.list_voices()
                except Exception:
                    continue
                for voice in voices:
                    if voice.id == profile.base_voice:
                        return engine, voice

        language = (profile.language or "").lower()
        if language:
            for engine in candidates:
                try:
                    voices = engine.list_voices()
                except Exception:
                    continue
                for voice in voices:
                    if str(voice.language).lower().startswith(language):
                        return engine, voice

        default = candidates[0]
        voice = default.resolve_voice(None)
        return default, voice

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if self.store is None:
            raise EngineUnavailable("penyimpanan klon suara belum dikonfigurasi")

        profile = self._profile_from_voice_id(request.voice.id or "")
        if profile is None:
            raise SynthesisError("Voice id klon tidak valid.")

        features = profile.features_object()
        if features is None:
            raise SynthesisError(
                f"Klon '{profile.name}' belum memiliki profil suara. Latih terlebih dahulu."
            )

        base_engine, base_voice = self._pick_base(profile)

        base_request = SynthesisRequest(
            text=request.text,
            voice=base_voice,
            speed=request.speed,
            pitch=0.0,          # the clone stage owns pitch, so keep it neutral
            volume=1.0,
            speaker=request.speaker,
        )
        try:
            base_result = base_engine.synthesize(base_request)
        except (SynthesisError, EngineUnavailable) as exc:
            raise SynthesisError(
                f"Mesin dasar '{base_engine.id}' gagal menghasilkan suara: {exc}"
            ) from exc

        base_audio = as_float32(base_result.audio)
        if base_audio.size == 0:
            raise SynthesisError("Mesin dasar tidak menghasilkan audio.")

        converted, report = convert_voice(
            base_audio,
            base_result.sample_rate,
            features,
            pitch_strength=self.config.clone_pitch_strength,
            timbre_strength=self.config.clone_timbre_strength,
        )
        converted = as_float32(converted * float(np.clip(request.volume, 0.1, 2.0)))

        notes = list(base_result.notes)
        notes.append(
            f"Klon '{profile.name}' (kualitas {profile.quality}): kata dari "
            f"{base_voice.name}, pitch & timbre dari profil klon."
        )
        if report.get("pitch_applied"):
            notes.append(
                f"Pitch disesuaikan {report['source_median_f0_hz']:.0f} Hz → "
                f"{features.median_f0_hz:.0f} Hz."
            )
        if not report.get("timbre_applied"):
            notes.append("Transfer timbre dilewati karena spektrum profil tidak tersedia.")
        if profile.quality_score < 0.45:
            notes.append(
                "Kualitas sampel rendah; unggah 10-30s rekaman bersih untuk kemiripan lebih baik."
            )

        return SynthesisResult(
            audio=as_float32(converted),
            sample_rate=base_result.sample_rate,
            engine=self.id,
            voice_id=profile.voice_id,
            notes=notes,
        )

    # ----------------------------------------------------------------- preview
    def preview(
        self, profile: CloneProfile, text: str, *, voice_id: str | None = None
    ) -> tuple[SynthesisResult, dict[str, Any]]:
        """Synthesize with a profile directly, optionally pinning the base voice.

        Used by the Voice Clone page's preview button so the user can compare
        base voices without committing the choice to the profile.
        """
        voice = self._voice_for(profile)
        if voice_id:
            registry = self.registry
            if registry is not None:
                for engine in registry.available():
                    if engine.id in _EXCLUDED_BASE_ENGINES:
                        continue
                    try:
                        voices = engine.list_voices()
                    except Exception:
                        continue
                    if any(item.id == voice_id for item in voices):
                        profile = CloneProfile(**{**profile.__dict__, "base_voice": voice_id, "base_engine": engine.id})
                        break
        result = self.synthesize(SynthesisRequest(text=text, voice=voice))
        return result, {"profile_id": profile.id, "base_voice": profile.base_voice}
