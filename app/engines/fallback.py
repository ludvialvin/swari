"""Dependency-free formant-ish synthesiser.

It is deliberately crude: a buzzy pulse train shaped by vowel-like formants.
The point is not realism but making sure the service *always* returns playable
audio, so the UI and API can be exercised before any model is downloaded.
Every vowel writes one syllable-so the output length tracks the input text.
"""

from __future__ import annotations

import logging
import re

import numpy as np

from app.audio import as_float32, normalize
from app.config import Settings, settings as default_settings
from app.engines.base import (
    SynthesisError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    Voice,
)
from app.text import normalize_text

logger = logging.getLogger(__name__)

_VOWELS = "aeiouy"
_SAMPLE_RATE = 16000

#: (start frequency, phoneme length in seconds) chosen to sound vaguely speechy.
_TONAL_PATTERNS: dict[str, tuple[float, float]] = {
    "a": (730.0, 0.09),
    "e": (530.0, 0.085),
    "i": (270.0, 0.08),
    "o": (570.0, 0.09),
    "u": (300.0, 0.085),
    "y": (450.0, 0.085),
}
_CONSONANTS = "bcdfghjklmnpqrstvwxz"
_PUNCTUATION_PAUSES = {",": 0.12, ";": 0.16, ".": 0.24, "!": 0.24, "?": 0.24}


class FallbackEngine(TTSEngine):
    """Always-available placeholder synthesiser."""

    id = "fallback"
    label = "Offline placeholder synthesiser"
    description = (
        "Dependency-free formant synthesizer. Produces robotic placeholder audio "
        "so the app works before any neural voice is downloaded."
    )
    kind = "offline"

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings

    def is_available(self) -> bool:
        return True

    def list_voices(self) -> list[Voice]:
        return [
            Voice(
                id="placeholder-male",
                name="Placeholder (low pitch)",
                language="en",
                engine=self.id,
                quality="low",
                sample_rate=_SAMPLE_RATE,
                description="Formant-based placeholder voice; not a real narrator.",
                extra={"base_f0": 110.0},
            ),
            Voice(
                id="placeholder-female",
                name="Placeholder (high pitch)",
                language="en",
                engine=self.id,
                quality="low",
                sample_rate=_SAMPLE_RATE,
                description="Higher-pitched formant placeholder voice.",
                extra={"base_f0": 175.0},
            ),
        ]

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        text = normalize_text(request.text).lower()
        if not text:
            raise SynthesisError("text is empty after normalisation")

        base_f0 = float(request.voice.extra.get("base_f0", 130.0)) * (1.0 + 0.02 * request.pitch)
        rate = _SAMPLE_RATE
        pieces: list[np.ndarray] = []
        time_cursor = 0.0
        sentence_samples = int(rate * 0.12)

        for char in text:
            if char in _TONAL_PATTERNS:
                formant, length = _TONAL_PATTERNS[char]
                duration = length / max(0.3, request.speed)
                samples = int(rate * duration)
                t = np.arange(samples, dtype=np.float32) / rate
                # Glide slightly so repeated syllables do not sound identical.
                glide = 1.0 + 0.06 * np.sin(2 * np.pi * 2.5 * t)
                carrier = np.sin(2 * np.pi * base_f0 * (t + 0.9 * t * t * 0.05))
                vocal = (0.55 * carrier + 0.45 * np.sin(2 * np.pi * formant * t)) * glide
                envelope = np.minimum(1.0, np.minimum(t / 0.008, (duration - t) / 0.02))
                pieces.append(as_float32(vocal * np.clip(envelope, 0.0, 1.0) * 0.5))
                time_cursor += duration
            elif char in _CONSONANTS:
                # Short, quiet noise burst so words have rhythm.
                burst_ms = 26.0 / max(0.3, request.speed)
                samples = max(1, int(rate * burst_ms / 1000.0))
                rng = np.random.default_rng(seed=abs(hash(char)) + int(time_cursor * 1000) % 7919)
                noise = rng.standard_normal(samples).astype(np.float32)
                decay = np.linspace(1.0, 0.0, samples, dtype=np.float32)
                pieces.append(as_float32(noise * decay * 0.18))
                time_cursor += burst_ms / 1000.0
            elif char in _PUNCTUATION_PAUSES:
                pause = _PUNCTUATION_PAUSES[char] / max(0.3, request.speed)
                pieces.append(np.zeros(int(rate * pause), dtype=np.float32))
                time_cursor += pause
            elif char == " ":
                pieces.append(np.zeros(sentence_samples // 3, dtype=np.float32))

        if not pieces:
            raise SynthesisError("the placeholder engine could not render this text")
        audio = normalize(np.concatenate(pieces), peak=0.8)
        audio = as_float32(audio * float(request.volume))
        return SynthesisResult(
            audio=audio,
            sample_rate=rate,
            engine=self.id,
            voice_id=request.voice.id,
            notes=["placeholder audio - download an ONNX voice for real speech"],
        )
