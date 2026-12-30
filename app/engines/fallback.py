"""Dependency-free formant-ish synthesiser.

It is deliberately crude: a buzzy pulse train shaped by vowel-like formants.
The point is not realism but making sure the service *always* returns playable
audio, so the UI and API can be exercised before any model is downloaded.
Every vowel writes one syllable, so the output length tracks the input text.

Intonation is added per clause: pitch drifts down for statements, rises at a
question mark, and resets at every sentence boundary. Flat monotone is what makes a
placeholder voice tiring to listen to, so a little contour buys a lot.
"""

from __future__ import annotations

import logging

import numpy as np

from app.audio import as_float32, normalize
from app.config import Settings
from app.config import settings as default_settings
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

#: Intonation profile per sentence type: (start offset, end offset) in semitones.
#: Statements fall, questions rise, exclamations start higher and fall sharply.
_CONTOURS = {
    "statement": (0.0, -1.8),
    "question": (0.6, 2.2),
    "exclamation": (2.0, -3.0),
}
_SEMITONE = 2.0 ** (1.0 / 12.0)


def _split_intonation_units(text: str) -> list[dict[str, str]]:
    """Split text into sentences and label each with its intonation shape."""
    units: list[dict[str, str]] = []
    buffer = ""
    for char in text:
        buffer += char
        if char in ".!?":
            kind = "question" if char == "?" else "exclamation" if char == "!" else "statement"
            units.append({"text": buffer, "kind": kind})
            buffer = ""
    if buffer.strip():
        units.append({"text": buffer, "kind": "statement"})
    return units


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
        """Render text with per-sentence intonation contours.

        The text is first split into sentences so each one can carry its own
        pitch contour: statements drift down, questions rise, exclamations start
        high and fall. Inside a sentence the pitch walks smoothly between the
        contour's start and end offsets, which removes the flat monotone of the
        original implementation.
        """
        text = normalize_text(request.text).lower()
        if not text:
            raise SynthesisError("text is empty after normalisation")

        base_f0 = float(request.voice.extra.get("base_f0", 130.0)) * (1.0 + 0.02 * request.pitch)
        rate = _SAMPLE_RATE
        speed = max(0.3, request.speed)
        pieces: list[np.ndarray] = []
        word_gap = int(rate * 0.04)

        for sentence in _split_intonation_units(text):
            body = sentence["text"].strip()
            if not body:
                continue
            start_st, end_st = _CONTOURS[sentence["kind"]]
            syllables = [char for char in body if char in _TONAL_PATTERNS]
            total = max(1, len(syllables))
            produced = 0

            for char in body:
                if char in _TONAL_PATTERNS:
                    formant, length = _TONAL_PATTERNS[char]
                    duration = length / speed
                    samples = int(rate * duration)
                    # Interpolate the contour across the sentence's syllables.
                    progress = produced / max(1, total - 1) if total > 1 else 0.0
                    offset = start_st + (end_st - start_st) * progress
                    f0 = base_f0 * (_SEMITONE**offset)
                    t = np.arange(samples, dtype=np.float32) / rate
                    vibrato = 1.0 + 0.02 * np.sin(2 * np.pi * 5.0 * t)
                    carrier = np.sin(2 * np.pi * f0 * (t + 0.9 * t * t * 0.05))
                    vocal = 0.55 * carrier * vibrato + 0.45 * np.sin(
                        2 * np.pi * formant * (_SEMITONE**offset) * t
                    )
                    envelope = np.minimum(1.0, np.minimum(t / 0.008, (duration - t) / 0.02))
                    pieces.append(as_float32(vocal * np.clip(envelope, 0.0, 1.0) * 0.5))
                    produced += 1
                elif char in _CONSONANTS:
                    burst_ms = 26.0 / speed
                    samples = max(1, int(rate * burst_ms / 1000.0))
                    rng = np.random.default_rng(seed=abs(hash(char)) % 7919)
                    noise = rng.standard_normal(samples).astype(np.float32)
                    decay = np.linspace(1.0, 0.0, samples, dtype=np.float32)
                    pieces.append(as_float32(noise * decay * 0.18))
                elif char in _PUNCTUATION_PAUSES:
                    pause = _PUNCTUATION_PAUSES[char] / speed
                    pieces.append(np.zeros(int(rate * pause), dtype=np.float32))
                elif char == " ":
                    pieces.append(np.zeros(word_gap, dtype=np.float32))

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
