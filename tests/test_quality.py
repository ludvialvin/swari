"""Audio quality regression tests.

These assert *properties* of rendered audio rather than exact waveforms, so they
keep working across numpy versions and model updates while still catching real
breakage: silence, clipping, truncated output, wrong sample rate, wrong format.

Each engine is exercised through its public ``synthesize`` so a regression in the
DSP, the encoder or the engine wiring fails here.
"""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from app import audio as audio_utils
from app import verify as audio_verify
from app.engines.base import SynthesisRequest
from app.engines.fallback import FallbackEngine

RATE = 22050


def wav_stats(payload: bytes) -> dict[str, float]:
    """Decode WAV bytes to peak/RMS/duration plus header facts."""
    with wave.open(io.BytesIO(payload), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.getnframes()
        raw = handle.readframes(frames)
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    return {
        "channels": channels,
        "width": width,
        "rate": rate,
        "frames": frames,
        "duration": frames / float(rate or 1),
        "peak": float(np.max(np.abs(samples))) if samples.size else 0.0,
        "rms": float(np.sqrt(np.mean(samples**2))) if samples.size else 0.0,
    }


@pytest.fixture()
def engine() -> FallbackEngine:
    return FallbackEngine()


@pytest.fixture()
def voice(engine):
    return engine.list_voices()[0]


class TestFallbackQuality:
    def test_format_is_mono_16_bit(self, engine, voice):
        result = engine.synthesize(SynthesisRequest(text="Halo dunia.", voice=voice))
        payload = audio_utils.encode_wav(result.audio, result.sample_rate)
        stats = wav_stats(payload)
        assert stats["channels"] == 1
        assert stats["width"] == 2
        assert stats["rate"] == result.sample_rate

    def test_duration_tracks_text_length(self, engine, voice):
        """Longer text must produce longer audio, monotonically."""
        lengths = []
        for text in ("aba", "aba aba", "aba aba aba aba", "aba " * 12):
            result = engine.synthesize(SynthesisRequest(text=text, voice=voice))
            lengths.append(result.duration)
        assert lengths == sorted(lengths)
        assert lengths[-1] > lengths[0] * 2

    def test_never_silent(self, engine, voice):
        for text in ("a", "Halo.", "Ini kalimat yang lebih panjang untuk diuji."):
            result = engine.synthesize(SynthesisRequest(text=text, voice=voice))
            ok, reason = audio_verify.check_result(result.audio, result.sample_rate, text)
            assert ok, f"'{text}' menghasilkan audio tidak valid: {reason}"

    def test_not_clipped(self, engine, voice):
        result = engine.synthesize(SynthesisRequest(text="Halo dunia " * 5, voice=voice))
        assert float(np.max(np.abs(result.audio))) <= 1.0

    def test_speed_scales_duration(self, engine, voice):
        text = "aba aba aba aba aba aba"
        slow = engine.synthesize(SynthesisRequest(text=text, voice=voice, speed=0.5))
        normal = engine.synthesize(SynthesisRequest(text=text, voice=voice, speed=1.0))
        fast = engine.synthesize(SynthesisRequest(text=text, voice=voice, speed=2.0))
        assert slow.duration > normal.duration > fast.duration

    def test_volume_scales_amplitude(self, engine, voice):
        quiet = engine.synthesize(SynthesisRequest(text="aba", voice=voice, volume=0.2))
        loud = engine.synthesize(SynthesisRequest(text="aba", voice=voice, volume=1.0))
        assert float(np.max(np.abs(loud.audio))) > float(np.max(np.abs(quiet.audio)))

    def test_survives_punctuation_only_and_digits(self, engine, voice):
        # Very short / odd inputs must either render or raise a clear error.
        for text in ("123", "...", "!!!", "a"):
            try:
                result = engine.synthesize(SynthesisRequest(text=text, voice=voice))
            except Exception as exc:  # noqa: BLE001 - must be a SynthesisError
                assert "text" in str(exc).lower() or "render" in str(exc).lower()
                continue
            assert result.sample_rate > 0
            assert np.all(np.isfinite(result.audio))


class TestWaveformHelpers:
    def test_concatenate_keeps_total_duration(self, tone):
        doubled = audio_utils.concatenate([tone, tone], 16000, gap_ms=0.0)
        assert doubled.size == tone.size * 2

    def test_resample_preserves_duration(self, tone):
        down = audio_utils.resample_linear(tone, 16000, 8000)
        half = audio_utils.resample_linear(down, 8000, 16000)
        assert half.size == pytest.approx(tone.size, rel=0.02)

    def test_normalize_reaches_requested_peak(self, tone):
        quiet = tone * 0.01
        loud = audio_utils.normalize(quiet, peak=0.9)
        assert float(np.max(np.abs(loud))) == pytest.approx(0.9, abs=1e-5)


class TestDspQuality:
    def test_pitch_shift_preserves_duration(self, synthetic_voice):
        from app.dsp import pitch_shift

        signal = synthetic_voice(f0=120.0, duration=2.0)
        shifted = pitch_shift(signal, RATE, 1.5)
        assert shifted.size == signal.size

    def test_conversion_preserves_duration(self, synthetic_voice):
        from app.dsp import convert_voice, extract_features

        target = extract_features(synthetic_voice(f0=200.0, duration=4.0), RATE)
        source = synthetic_voice(f0=110.0, duration=3.0)
        converted, _ = convert_voice(source, RATE, target)
        assert converted.size == pytest.approx(source.size, abs=RATE * 0.1)

    def test_conversion_never_clips(self, synthetic_voice):
        from app.dsp import convert_voice, extract_features

        target = extract_features(synthetic_voice(duration=4.0), RATE)
        converted, _ = convert_voice(synthetic_voice(duration=2.0, f0=140.0), RATE, target)
        assert float(np.max(np.abs(converted))) <= 1.0
