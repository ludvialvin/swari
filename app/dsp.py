"""Signal processing for voice cloning.

The cloning feature works in two stages and both live here:

**Training** (``extract_features``) measures what makes a voice recognisable:
its median pitch, pitch range, brightness, spectral tilt and how much of the
recording is actually voiced speech. The long-term average spectrum (LTAS)
captured during training is the "timbre fingerprint" that gets transplanted
later.

**Synthesis** (``convert_voice``) takes audio produced by any TTS engine and
reshapes it towards the trained profile:

1. a WSOLA pitch shift moves the source's median F0 to the profile's median F0,
2. a per-frame spectral correction imposes the profile's LTAS, which relocates
   formants and therefore timbre.

This is a classic source-filter style voice conversion. It transfers pitch and
timbre; it is *not* a neural speaker-embedding model, and the docstring in
:mod:`app.engines.clone` spells out that limitation for the user.

Everything is numpy-only: no torch, no librosa, no compiled DSP dependency.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from app.audio import as_float32

logger = logging.getLogger(__name__)

#: Analysis window for pitch tracking.
_F0_FRAME_MS = 40.0
_F0_HOP_MS = 10.0
_F0_MIN_HZ = 60.0
_F0_MAX_HZ = 400.0
#: Normalised autocorrelation above which a frame is considered voiced.
_VOICED_THRESHOLD = 0.35

#: LTAS band grid, log-spaced so low frequencies get the resolution they need.
_LTAS_F_MIN = 80.0
_LTAS_F_MAX = 8000.0
_LTAS_BANDS = 64

#: Maximum spectral correction applied during conversion.
_MAX_CORRECTION_DB = 15.0


@dataclass
class VoiceFeatures:
    """Everything the trainer measures about a voice."""

    median_f0_hz: float = 0.0
    f0_min_hz: float = 0.0
    f0_max_hz: float = 0.0
    f0_std_hz: float = 0.0
    brightness_hz: float = 0.0
    spectral_tilt: float = 0.0
    voiced_ratio: float = 0.0
    rms_dbfs: float = -120.0
    duration_seconds: float = 0.0
    sample_rate: int = 0
    #: Log-spaced frequencies (Hz) for :attr:`ltas_db`.
    ltas_freqs: list[float] = field(default_factory=list)
    #: Mean-removed long-term average spectrum in dB.
    ltas_db: list[float] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        data = asdict(self)
        # Round for readability; the raw curves keep full precision.
        for key in ("median_f0_hz", "f0_min_hz", "f0_max_hz", "f0_std_hz", "brightness_hz"):
            data[key] = round(float(data[key]), 1)
        data["spectral_tilt"] = round(float(data["spectral_tilt"]), 4)
        data["voiced_ratio"] = round(float(data["voiced_ratio"]), 3)
        data["rms_dbfs"] = round(float(data["rms_dbfs"]), 1)
        data["duration_seconds"] = round(float(data["duration_seconds"]), 2)
        data["ltas_freqs"] = [round(float(value), 1) for value in self.ltas_freqs]
        data["ltas_db"] = [round(float(value), 2) for value in self.ltas_db]
        return data

    @property
    def is_pitched(self) -> bool:
        return self.median_f0_hz > 0.0

    def has_spectrum(self) -> bool:
        return len(self.ltas_db) == len(self.ltas_freqs) and len(self.ltas_db) > 1


# ------------------------------------------------------------------ framing
def frame_signal(samples: np.ndarray, frame_length: int, hop: int) -> np.ndarray:
    """Split ``samples`` into overlapping frames of shape (n_frames, frame_length)."""
    array = np.asarray(samples, dtype=np.float32)
    if array.size < frame_length or frame_length <= 0 or hop <= 0:
        return np.zeros((0, max(frame_length, 0)), dtype=np.float32)
    count = 1 + (array.size - frame_length) // hop
    indices = np.arange(frame_length)[None, :] + (np.arange(count) * hop)[:, None]
    return array[indices]


def stft_magnitude(
    samples: np.ndarray, sample_rate: int, frame_ms: float = 32.0, hop_ms: float = 8.0
) -> tuple[np.ndarray, int, int]:
    """Short-time Fourier magnitude. Returns (magnitudes, frame_length, hop)."""
    frame_length = max(16, int(sample_rate * frame_ms / 1000.0))
    frame_length -= frame_length % 2  # keep it even for a clean rfft
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    frames = frame_signal(samples, frame_length, hop)
    if frames.shape[0] == 0:
        return np.zeros((0, frame_length // 2 + 1), dtype=np.float32), frame_length, hop
    windowed = frames * np.hanning(frame_length).astype(np.float32)[None, :]
    magnitude = np.abs(np.fft.rfft(windowed, axis=1)).astype(np.float32)
    return magnitude, frame_length, hop


# --------------------------------------------------------------------- pitch
def estimate_f0_track(
    samples: np.ndarray,
    sample_rate: int,
    *,
    fmin: float = _F0_MIN_HZ,
    fmax: float = _F0_MAX_HZ,
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate F0 per frame via normalised autocorrelation.

    Returns ``(f0, voiced)`` where ``f0`` is in Hz (0 for unvoiced frames) and
    ``voiced`` is a boolean mask. The autocorrelation is computed with an FFT so
    that a minute of audio still analyses in well under a second.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or sample_rate <= 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)

    lag_min = max(2, int(sample_rate / fmax))
    lag_max = min(int(sample_rate / fmin), array.size - 1)
    if lag_max <= lag_min:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)

    frame_length = max(int(sample_rate * _F0_FRAME_MS / 1000.0), 2 * lag_max + 2)
    hop = max(1, int(sample_rate * _F0_HOP_MS / 1000.0))
    frames = frame_signal(array, frame_length, hop)
    if frames.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=bool)

    centred = frames - frames.mean(axis=1, keepdims=True)
    centred *= np.hanning(frame_length).astype(np.float32)[None, :]

    size = 1 << int(np.ceil(np.log2(2 * frame_length)))
    spectrum = np.fft.rfft(centred, n=size, axis=1)
    autocorr = np.fft.irfft(np.abs(spectrum) ** 2, n=size, axis=1)[:, : frame_length + 1]
    autocorr /= np.maximum(autocorr[:, :1], 1e-9)

    segment = autocorr[:, lag_min : lag_max + 1]
    peak_offsets = np.argmax(segment, axis=1)
    peaks = peak_offsets + lag_min
    strengths = segment[np.arange(segment.shape[0]), peak_offsets]

    # Parabolic interpolation around each peak for sub-sample accuracy.
    left = np.clip(peaks - 1, 0, autocorr.shape[1] - 1)
    right = np.clip(peaks + 1, 0, autocorr.shape[1] - 1)
    rows = np.arange(peaks.size)
    y_left = autocorr[rows, left]
    y_mid = strengths
    y_right = autocorr[rows, right]
    denominator = y_left - 2.0 * y_mid + y_right
    # Guard the degenerate peak (flat autocorrelation) before dividing.
    safe = np.where(np.abs(denominator) > 1e-9, denominator, 1.0)
    adjustment = np.where(np.abs(denominator) > 1e-9, 0.5 * (y_left - y_right) / safe, 0.0)
    refined = peaks + np.clip(adjustment, -1.0, 1.0)

    voiced = strengths >= _VOICED_THRESHOLD
    f0 = np.zeros(peaks.size, dtype=np.float32)
    f0[voiced] = (sample_rate / refined[voiced]).astype(np.float32)
    return f0, voiced


def median_f0(samples: np.ndarray, sample_rate: int) -> float:
    f0, voiced = estimate_f0_track(samples, sample_rate)
    if not voiced.any():
        return 0.0
    return float(np.median(f0[voiced]))


# ------------------------------------------------------- spectra and timbre
def ltas(
    samples: np.ndarray,
    sample_rate: int,
    *,
    voiced_only: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Long-term average spectrum on a log-spaced band grid.

    Returns ``(freqs, db)`` with the dB curve mean-removed, so it describes the
    *shape* of the voice's spectrum rather than its loudness.
    """
    magnitude, frame_length, _ = stft_magnitude(samples, sample_rate)
    if magnitude.shape[0] == 0:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    if voiced_only:
        f0, voiced = estimate_f0_track(samples, sample_rate)
        if voiced.any() and f0.size:
            # Map pitch frames onto STFT frames (both are hop-based, different hops).
            ratio = max(1, int(round((sample_rate * _F0_HOP_MS / 1000.0) / max(1, int(sample_rate * 0.008)))))
            indices = np.flatnonzero(voiced) * ratio
            indices = indices[indices < magnitude.shape[0]]
            if indices.size >= 3:
                magnitude = magnitude[indices]

    average = magnitude.mean(axis=0)
    freqs = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    average = np.maximum(average, 1e-9)

    # Resample the linear-frequency spectrum onto log-spaced bands.
    grid = np.geomspace(_LTAS_F_MIN, min(_LTAS_F_MAX, sample_rate / 2.0 - 1.0), _LTAS_BANDS)
    interpolated = np.interp(grid, freqs, average)
    db = 20.0 * np.log10(np.maximum(interpolated, 1e-9))
    # Light smoothing kills single-bin noise without blurring formants.
    if db.size >= 5:
        kernel = np.array([0.15, 0.2, 0.3, 0.2, 0.15], dtype=np.float64)
        db = np.convolve(db, kernel, mode="same")
    db = db - float(db.mean())
    return grid.astype(np.float32), db.astype(np.float32)


def spectral_tilt(freqs: np.ndarray, db: np.ndarray) -> float:
    """Least-squares slope of the spectrum in dB per octave."""
    if freqs.size < 2 or db.size != freqs.size:
        return 0.0
    octaves = np.log2(np.maximum(freqs, 1.0))
    design = np.vstack([octaves, np.ones_like(octaves)]).T
    slope, _ = np.linalg.lstsq(design, db.astype(np.float64), rcond=None)[0]
    return float(slope)


def spectral_centroid(magnitude: np.ndarray, sample_rate: int, frame_length: int) -> float:
    if magnitude.shape[0] == 0:
        return 0.0
    average = magnitude.mean(axis=0)
    freqs = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    total = float(average.sum())
    if total <= 1e-9:
        return 0.0
    return float((freqs * average).sum() / total)


# ---------------------------------------------------------------- resampling
def resample_by(samples: np.ndarray, ratio: float) -> np.ndarray:
    """Resample by ``ratio`` (>1 raises pitch and shortens the signal)."""
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or abs(ratio - 1.0) < 1e-6:
        return array.copy()
    target = max(1, int(round(array.size / ratio)))
    positions = np.arange(target, dtype=np.float64) * ratio
    positions = np.clip(positions, 0, array.size - 1)
    return np.interp(positions, np.arange(array.size), array).astype(np.float32)


def time_stretch(samples: np.ndarray, sample_rate: int, factor: float) -> np.ndarray:
    """WSOLA time stretch: ``factor`` > 1 makes the signal longer.

    A plain overlap-add stretch would smear the phase and sound metallic; the
    waveform-similarity search re-aligns each new frame with the natural
    continuation of the previous one, which keeps voiced speech coherent.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or abs(factor - 1.0) < 1e-3 or sample_rate <= 0:
        return array.copy()

    window_length = max(64, int(sample_rate * 0.05))
    window_length -= window_length % 2
    synthesis_hop = max(1, window_length // 4)
    analysis_hop = synthesis_hop / max(factor, 1e-3)
    if analysis_hop >= window_length:
        analysis_hop = window_length - 1

    target_length = int(round(array.size * factor)) + window_length
    output = np.zeros(target_length, dtype=np.float64)
    weights = np.zeros(target_length, dtype=np.float64)
    window = np.hanning(window_length).astype(np.float64)
    search_radius = max(0, min(int(sample_rate * 0.008), synthesis_hop // 2))

    overlap_length = max(1, window_length - synthesis_hop)
    #: Never let the similarity search pull a frame further than this; without a
    #: bound the search can stick at one input position while the output keeps
    #: advancing, leaving the tail of the audio unread and silent.
    max_step = max(1, int(round(2.0 * synthesis_hop)))
    nominal_input = 0.0
    output_position = 0
    previous: np.ndarray | None = None
    last_input_position = 0

    while output_position + window_length <= target_length:
        nominal = int(round(nominal_input))
        if nominal + window_length >= array.size:
            break

        input_position = nominal
        if previous is not None and search_radius > 0:
            best_offset = 0
            best_score = -np.inf
            expected = array[
                last_input_position + synthesis_hop : last_input_position + synthesis_hop + overlap_length
            ]
            expected_norm = float(np.linalg.norm(expected)) + 1e-9
            if expected.size == overlap_length:
                for offset in range(-search_radius, search_radius + 1, 4):
                    candidate_index = nominal + offset
                    if candidate_index < 0 or candidate_index + window_length > array.size:
                        continue
                    if abs(candidate_index - last_input_position) > max_step:
                        continue
                    candidate = array[candidate_index : candidate_index + overlap_length].astype(np.float64)
                    score = float(np.dot(candidate, expected)) / (
                        float(np.linalg.norm(candidate)) * expected_norm + 1e-9
                    )
                    if score > best_score:
                        best_score = score
                        best_offset = offset
                input_position = nominal + best_offset

        frame = array[input_position : input_position + window_length].astype(np.float64)
        if frame.size < window_length:
            break
        output[output_position : output_position + window_length] += frame * window
        weights[output_position : output_position + window_length] += window
        previous = frame
        last_input_position = input_position

        nominal_input += analysis_hop
        output_position += synthesis_hop

    weights = np.maximum(weights, 1e-6)
    stretched = output / weights
    return as_float32(stretched[: int(round(array.size * factor))])


def pitch_shift(samples: np.ndarray, sample_rate: int, ratio: float) -> np.ndarray:
    """Shift pitch by ``ratio`` while preserving duration.

    Resampling changes both pitch and duration, so the result is stretched back
    by the same factor with WSOLA.
    """
    if abs(ratio - 1.0) < 1e-3:
        return np.asarray(samples, dtype=np.float32).copy()
    resampled = resample_by(samples, ratio)
    restored = time_stretch(resampled, sample_rate, ratio)
    array = np.asarray(samples, dtype=np.float32)
    if restored.size < array.size:
        restored = np.pad(restored, (0, array.size - restored.size))
    return as_float32(restored[: array.size])


# --------------------------------------------------- spectral envelope transfer
def apply_gain_curve(
    samples: np.ndarray,
    sample_rate: int,
    curve_freqs: np.ndarray,
    curve_db: np.ndarray,
    *,
    frame_ms: float = 32.0,
    hop_ms: float = 8.0,
) -> np.ndarray:
    """Apply a frequency-dependent gain (dB) to every STFT frame.

    This is what transplants a voice's timbre: the gain curve is the difference
    between the target voice's long-term spectrum and the source's, so peaks and
    valleys (formants) move towards the target positions.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or curve_freqs.size < 2 or curve_db.size != curve_freqs.size:
        return array.copy()

    frame_length = max(32, int(sample_rate * frame_ms / 1000.0))
    frame_length -= frame_length % 2
    hop = max(1, int(sample_rate * hop_ms / 1000.0))
    frames = frame_signal(array, frame_length, hop)
    if frames.shape[0] == 0:
        return array.copy()

    window = np.hanning(frame_length).astype(np.float32)
    bins = np.fft.rfftfreq(frame_length, d=1.0 / sample_rate)
    gains = np.power(10.0, np.interp(bins, curve_freqs, curve_db) / 20.0).astype(np.float32)

    spectrum = np.fft.rfft(frames * window[None, :], axis=1)
    spectrum *= gains[None, :]
    restored = np.fft.irfft(spectrum, n=frame_length, axis=1).astype(np.float32)

    length = frame_length + hop * (frames.shape[0] - 1)
    output = np.zeros(length, dtype=np.float64)
    weights = np.zeros(length, dtype=np.float64)
    window64 = window.astype(np.float64)
    for index in range(frames.shape[0]):
        start = index * hop
        output[start : start + frame_length] += restored[index] * window64
        weights[start : start + frame_length] += window64 * window64
    weights = np.maximum(weights, 1e-6)
    reconstructed = (output / weights).astype(np.float32)
    return as_float32(reconstructed[: array.size])


def build_correction_curve(
    target_freqs: np.ndarray,
    target_db: np.ndarray,
    source_samples: np.ndarray,
    source_rate: int,
    *,
    max_db: float = _MAX_CORRECTION_DB,
) -> tuple[np.ndarray, np.ndarray]:
    """Difference (target - source) in dB, clipped and smoothed."""
    if target_freqs.size < 2:
        return np.zeros(0, dtype=np.float32), np.zeros(0, dtype=np.float32)

    source_freqs, source_db = ltas(source_samples, source_rate, voiced_only=False)
    if source_freqs.size < 2:
        return target_freqs, np.zeros_like(target_freqs)

    interpolated = np.interp(target_freqs, source_freqs, source_db)
    correction = np.clip(target_db - interpolated, -max_db, max_db)
    if correction.size >= 5:
        kernel = np.array([0.1, 0.2, 0.4, 0.2, 0.1], dtype=np.float64)
        correction = np.convolve(correction, kernel, mode="same")
    return target_freqs.astype(np.float32), correction.astype(np.float32)


# ------------------------------------------------------------------ training
def extract_features(samples: np.ndarray, sample_rate: int) -> VoiceFeatures:
    """Measure pitch, brightness, tilt, voicing and the LTAS of a recording."""
    array = as_float32(samples)
    features = VoiceFeatures(
        duration_seconds=float(array.size) / float(sample_rate) if sample_rate else 0.0,
        sample_rate=int(sample_rate),
    )
    if array.size == 0 or sample_rate <= 0:
        return features

    features.rms_dbfs = float(20.0 * np.log10(max(float(np.sqrt(np.mean(array**2))), 1e-9)))

    f0, voiced = estimate_f0_track(array, sample_rate)
    if f0.size:
        features.voiced_ratio = float(np.count_nonzero(voiced)) / float(f0.size)
    if voiced.any():
        voiced_values = f0[voiced]
        features.median_f0_hz = float(np.median(voiced_values))
        features.f0_min_hz = float(np.percentile(voiced_values, 5))
        features.f0_max_hz = float(np.percentile(voiced_values, 95))
        features.f0_std_hz = float(np.std(voiced_values))

    magnitude, frame_length, _ = stft_magnitude(array, sample_rate)
    features.brightness_hz = spectral_centroid(magnitude, sample_rate, frame_length)

    grid, db = ltas(array, sample_rate)
    features.ltas_freqs = [float(value) for value in grid]
    features.ltas_db = [float(value) for value in db]
    features.spectral_tilt = spectral_tilt(grid, db)
    return features


def score_quality(features: VoiceFeatures, total_seconds: float) -> tuple[float, str]:
    """Turn measured features into a 0-1 score and a human label.

    Duration dominates because a few seconds of audio simply cannot describe a
    voice; voicing and pitch stability refine the verdict.
    """
    duration_score = min(1.0, total_seconds / 20.0)
    voiced_score = min(1.0, features.voiced_ratio / 0.5)
    if features.median_f0_hz > 0 and features.f0_std_hz > 0:
        relative_spread = features.f0_std_hz / features.median_f0_hz
        consistency = 1.0 - min(1.0, relative_spread / 0.35)
    else:
        consistency = 0.0
    level_score = 1.0 if features.rms_dbfs > -35.0 else max(0.0, (features.rms_dbfs + 55.0) / 20.0)

    score = 0.40 * duration_score + 0.25 * voiced_score + 0.20 * consistency + 0.15 * level_score
    score = float(np.clip(score, 0.0, 1.0))
    if score < 0.35:
        label = "insufficient"
    elif score < 0.6:
        label = "fair"
    elif score < 0.8:
        label = "good"
    else:
        label = "excellent"
    return score, label


# ------------------------------------------------------------------ synthesis
def convert_voice(
    samples: np.ndarray,
    sample_rate: int,
    features: VoiceFeatures,
    *,
    pitch_strength: float = 1.0,
    timbre_strength: float = 1.0,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Reshape ``samples`` towards a trained profile.

    Returns the converted audio plus a small report describing what was applied,
    which the API surfaces to the user so the transformation is never a black box.
    """
    array = as_float32(samples)
    report: dict[str, Any] = {
        "source_median_f0_hz": 0.0,
        "target_median_f0_hz": round(features.median_f0_hz, 1),
        "pitch_ratio": 1.0,
        "timbre_applied": False,
        "pitch_applied": False,
    }
    if array.size == 0 or sample_rate <= 0:
        return array, report

    converted = array

    # --- stage 1: pitch -----------------------------------------------------
    if features.is_pitched and pitch_strength > 0:
        source_f0 = median_f0(array, sample_rate)
        report["source_median_f0_hz"] = round(source_f0, 1)
        if source_f0 > 0:
            # Clamp: extreme ratios sound worse than an honest partial match.
            ratio = float(np.clip(features.median_f0_hz / source_f0, 0.5, 2.0))
            ratio = 1.0 + (ratio - 1.0) * float(np.clip(pitch_strength, 0.0, 1.0))
            report["pitch_ratio"] = round(ratio, 4)
            if abs(ratio - 1.0) > 1e-3:
                converted = pitch_shift(converted, sample_rate, ratio)
                report["pitch_applied"] = True

    # --- stage 2: timbre ----------------------------------------------------
    if features.has_spectrum() and timbre_strength > 0:
        target_freqs = np.asarray(features.ltas_freqs, dtype=np.float32)
        target_db = np.asarray(features.ltas_db, dtype=np.float32)
        freq_curve, correction = build_correction_curve(target_freqs, target_db, converted, sample_rate)
        if correction.size:
            correction = correction * float(np.clip(timbre_strength, 0.0, 1.0))
            converted = apply_gain_curve(converted, sample_rate, freq_curve, correction)
            report["timbre_applied"] = True
            report["max_correction_db"] = round(float(np.max(np.abs(correction))), 2)

    peak = float(np.max(np.abs(converted))) if converted.size else 0.0
    if peak > 0.99:
        converted = as_float32(converted * (0.95 / peak))
    report["output_seconds"] = round(float(converted.size) / float(sample_rate), 2)
    return as_float32(converted), report


def features_from_dict(data: dict[str, Any]) -> VoiceFeatures:
    """Rebuild a :class:`VoiceFeatures` from stored JSON."""
    known = set(VoiceFeatures.__dataclass_fields__)
    payload = {key: value for key, value in (data or {}).items() if key in known}
    payload.setdefault("ltas_freqs", [])
    payload.setdefault("ltas_db", [])
    features = VoiceFeatures(**payload)
    features.ltas_freqs = [float(value) for value in features.ltas_freqs]
    features.ltas_db = [float(value) for value in features.ltas_db]
    return features
