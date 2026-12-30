"""Shared pytest fixtures.

Environment variables are set *before* importing the application so the test
run gets its own temporary model/output directories and never touches the
developer's real cache or downloads.
"""

from __future__ import annotations

import os
import shutil
import tempfile
from pathlib import Path

import pytest

_TMP_ROOT = Path(tempfile.mkdtemp(prefix="tts-studio-tests-"))
_EMPTY_MODELS = _TMP_ROOT / "models"
_OUTPUTS = _TMP_ROOT / "outputs"
_CLONES = _TMP_ROOT / "clones"
_EMPTY_MODELS.mkdir(parents=True, exist_ok=True)

# An empty models directory keeps the neural engine out of the way, so tests are
# fast and deterministic. Synthesis tests pin engine="fallback" explicitly.
os.environ.setdefault("TTS_MODELS_DIR", str(_EMPTY_MODELS))
os.environ.setdefault("TTS_OUTPUT_DIR", str(_OUTPUTS))
os.environ.setdefault("TTS_CLONES_DIR", str(_CLONES))
os.environ.setdefault("TTS_MAX_TEXT_LENGTH", "2000")
os.environ.setdefault("TTS_HISTORY_LIMIT", "5")
os.environ.setdefault("TTS_LOG_LEVEL", "WARNING")

import numpy as np  # noqa: E402  (import after env setup on purpose)


@pytest.fixture(scope="session", autouse=True)
def _cleanup_tmp_root():
    yield
    shutil.rmtree(_TMP_ROOT, ignore_errors=True)


@pytest.fixture()
def models_dir() -> Path:
    return _EMPTY_MODELS


@pytest.fixture()
def output_dir() -> Path:
    return _OUTPUTS


@pytest.fixture()
def clones_dir() -> Path:
    return _CLONES


@pytest.fixture()
def tone() -> np.ndarray:
    """A one-second 220 Hz sine wave at 16 kHz."""
    rate = 16000
    time = np.arange(rate, dtype=np.float32) / rate
    return (0.5 * np.sin(2 * np.pi * 220.0 * time)).astype(np.float32)


def _synthetic_voice(
    f0: float = 120.0,
    duration: float = 6.0,
    sample_rate: int = 22050,
    formants: tuple[tuple[float, float], ...] = ((600.0, 1.0), (1200.0, 0.5), (2600.0, 0.25)),
) -> np.ndarray:
    """Build a deterministic voice-like signal for cloning tests.

    A harmonic buzz with vibrato, shaped by Gaussian formant peaks and gated into
    syllables, so pitch tracking and spectral analysis have something realistic
    to measure without shipping binary audio fixtures.
    """
    count = int(sample_rate * duration)
    time = np.arange(count, dtype=np.float64) / sample_rate
    frequency = f0 * (1.0 + 0.03 * np.sin(2 * np.pi * 4.0 * time))
    phase = 2 * np.pi * np.cumsum(frequency) / sample_rate
    signal = np.zeros(count, dtype=np.float64)
    for harmonic in range(1, 40):
        signal += (1.0 / harmonic) * np.sin(harmonic * phase)

    spectrum = np.fft.rfft(signal)
    freqs = np.fft.rfftfreq(count, 1.0 / sample_rate)
    gain = np.ones_like(freqs)
    for centre, boost in formants:
        gain += boost * np.exp(-0.5 * ((freqs - centre) / 120.0) ** 2)
    shaped = np.fft.irfft(spectrum * gain, n=count)

    gate = (np.sin(2 * np.pi * 3.0 * time) > -0.4).astype(np.float64)
    smoothing = np.ones(int(sample_rate * 0.02)) / int(sample_rate * 0.02)
    gate = np.convolve(gate, smoothing, mode="same")
    enveloped = shaped * gate * (0.7 + 0.3 * np.sin(2 * np.pi * 2.5 * time))
    enveloped /= np.max(np.abs(enveloped)) + 1e-9
    return (enveloped * 0.8).astype(np.float32)


@pytest.fixture()
def synthetic_voice():
    """Factory fixture: ``synthetic_voice(f0=..., duration=...)``."""
    return _synthetic_voice


@pytest.fixture()
def voice_wav_bytes(synthetic_voice) -> bytes:
    """A ready-to-upload 8 second WAV of a ~120 Hz synthetic voice."""
    from app import audio as audio_utils

    return audio_utils.encode_wav(synthetic_voice(f0=120.0, duration=8.0), 22050)
