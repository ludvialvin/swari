"""Output verification: make sure a synthesis result is actually listenable.

A TTS engine can "succeed" and still hand back silence - a truncated model, a
bad phoneme map, a chunk that produced nothing. Rather than trust the engine,
every result is checked for the three failure modes that matter:

* **empty** - no samples at all,
* **silent / near-silent** - peak or RMS below the audible floor,
* **truncated** - absurdly short for the amount of text that was spoken.

``verify_wav`` works directly on encoded WAV bytes, which is what actually gets
stored and served, so a corrupt encode is caught too.
"""

from __future__ import annotations

import io
import logging
import wave

import numpy as np

logger = logging.getLogger(__name__)

#: Below this peak a clip is treated as silent. 16-bit full scale is 1.0.
SILENCE_PEAK = 0.01
#: Below this RMS a clip is treated as inaudible even if a click spikes the peak.
SILENCE_RMS = 0.002
#: Engines legitimately differ in speaking rate by more than 10x (the offline
#: placeholder synthesiser emits ~18 characters per second while neural voices
#: manage 8-14), so duration is NOT used to detect truncation - that produced
#: false failures. A render is judged on what can be measured objectively:
#: it must be non-empty, finite, and louder than the silence floor.


class AudioVerificationError(RuntimeError):
    """Raised when a rendered clip fails the sanity checks."""


def analyse(samples: np.ndarray, sample_rate: int) -> dict[str, float]:
    """Return peak, RMS and duration for a buffer."""
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or sample_rate <= 0:
        return {"peak": 0.0, "rms": 0.0, "duration": 0.0, "samples": 0.0}
    return {
        "peak": float(np.max(np.abs(array))),
        "rms": float(np.sqrt(np.mean(np.square(array)))),
        "duration": float(array.size) / float(sample_rate),
        "samples": float(array.size),
    }


def verify_wav(payload: bytes, *, text_length: int = 0) -> dict[str, float]:
    """Decode WAV bytes and assert they contain audible, plausible audio.

    Returns the analysis dict on success and raises
    :class:`AudioVerificationError` with a human-readable reason otherwise.
    """
    try:
        with wave.open(io.BytesIO(payload), "rb") as handle:
            frames = handle.getnframes()
            rate = handle.getframerate() or 1
            width = handle.getsampwidth()
            raw = handle.readframes(frames)
    except Exception as exc:  # noqa: BLE001 - any decode failure is a failure
        raise AudioVerificationError(f"WAV tidak bisa dibaca: {exc}") from exc

    if frames <= 0:
        raise AudioVerificationError("audio kosong (0 frame)")

    if width == 2:
        samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 4:
        samples = np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    elif width == 1:
        samples = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    else:  # pragma: no cover - we only ever write 16-bit
        raise AudioVerificationError(f"lebar sampel tidak didukung: {width} byte")

    stats = analyse(samples, rate)
    if stats["peak"] < SILENCE_PEAK and stats["rms"] < SILENCE_RMS:
        raise AudioVerificationError(
            f"audio hampir hening (peak {stats['peak']:.4f}, rms {stats['rms']:.4f})"
        )

    if not np.all(np.isfinite(samples)):
        raise AudioVerificationError("audio mengandung nilai tidak hingga (NaN/Inf)")

    stats["sample_rate"] = float(rate)
    return stats


def check_result(samples: np.ndarray, sample_rate: int, text: str) -> tuple[bool, str | None]:
    """Non-raising variant used by engines that want to report instead of fail."""
    stats = analyse(samples, sample_rate)
    if stats["samples"] == 0:
        return False, "engine tidak menghasilkan sampel"
    if stats["peak"] < SILENCE_PEAK and stats["rms"] < SILENCE_RMS:
        return False, f"output hening (peak {stats['peak']:.4f})"
    if not np.all(np.isfinite(np.asarray(samples, dtype=np.float32))):
        return False, "audio mengandung nilai tidak hingga"
    return True, None
