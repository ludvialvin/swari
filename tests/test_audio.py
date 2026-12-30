"""Tests for the audio helpers (``app.audio``)."""

from __future__ import annotations

import io
import wave

import numpy as np
import pytest

from app import audio as audio_utils


class TestEncoding:
    def test_round_trip_is_16_bit_mono_pcm(self, tone):
        payload = audio_utils.encode_wav(tone, 16000)
        with wave.open(io.BytesIO(payload), "rb") as handle:
            assert handle.getnchannels() == 1
            assert handle.getsampwidth() == 2
            assert handle.getframerate() == 16000
            assert handle.getnframes() == tone.size

    def test_duration_helper_matches_sample_count(self, tone):
        payload = audio_utils.encode_wav(tone, 16000)
        assert audio_utils.wav_duration(payload) == pytest.approx(1.0, abs=1e-3)

    def test_writes_to_disk_when_path_given(self, tone, tmp_path):
        target = tmp_path / "nested" / "clip.wav"
        audio_utils.encode_wav(tone, 16000, path=target)
        assert target.exists()
        assert target.stat().st_size > 44  # header + payload

    def test_clipping_is_bounded(self):
        loud = np.array([3.0, -3.0, 0.0], dtype=np.float32)
        payload = audio_utils.encode_wav(loud, 8000)
        with wave.open(io.BytesIO(payload), "rb") as handle:
            samples = np.frombuffer(handle.readframes(3), dtype="<i2")
        assert samples.max() <= 32767
        assert samples.min() >= -32768


class TestLevels:
    def test_as_float32_normalises_above_unit_range(self):
        result = audio_utils.as_float32(np.array([2.0, -4.0], dtype=np.float32))
        assert result.dtype == np.float32
        assert float(np.max(np.abs(result))) == pytest.approx(1.0)

    def test_as_float32_flattens_stereo(self):
        stereo = np.array([[0.1, 0.2], [0.3, 0.4]], dtype=np.float32)
        assert audio_utils.as_float32(stereo).shape == (4,)

    def test_as_float32_replaces_non_finite_values(self):
        result = audio_utils.as_float32(np.array([np.nan, np.inf, 0.5], dtype=np.float32))
        assert np.all(np.isfinite(result))

    def test_normalize_scales_peak(self):
        quiet = np.array([0.01, -0.02, 0.005], dtype=np.float32)
        assert float(np.max(np.abs(audio_utils.normalize(quiet, peak=0.9)))) == pytest.approx(0.9, abs=1e-6)

    def test_normalize_leaves_silence_alone(self):
        silent = np.zeros(64, dtype=np.float32)
        assert float(np.max(np.abs(audio_utils.normalize(silent)))) == 0.0

    def test_apply_gain(self):
        result = audio_utils.apply_gain(np.array([0.5, -0.5], dtype=np.float32), 0.5)
        assert result.tolist() == [0.25, -0.25]


class TestShaping:
    def test_silence_length(self):
        assert audio_utils.silence(100.0, 1000).size == 100

    def test_resample_changes_sample_count(self, tone):
        resampled = audio_utils.resample_linear(tone, 16000, 8000)
        assert resampled.size == tone.size // 2

    def test_resample_is_noop_at_same_rate(self, tone):
        assert audio_utils.resample_linear(tone, 16000, 16000).size == tone.size

    def test_fade_edges_zeroes_the_boundaries(self, tone):
        faded = audio_utils.fade_edges(tone, 16000, ms=8.0)
        assert faded[0] == pytest.approx(0.0, abs=1e-6)
        assert faded[-1] == pytest.approx(0.0, abs=1e-6)
        assert float(np.max(np.abs(faded))) > 0.4  # body untouched

    def test_concatenate_inserts_gaps(self, tone):
        joined = audio_utils.concatenate([tone, tone], 16000, gap_ms=100.0)
        assert joined.size == tone.size * 2 + 1600

    def test_concatenate_ignores_empty_chunks(self, tone):
        joined = audio_utils.concatenate([tone, np.zeros(0, dtype=np.float32)], 16000)
        assert joined.size == tone.size

    def test_concatenate_all_empty_returns_empty(self):
        assert audio_utils.concatenate([], 16000).size == 0


class TestTranscode:
    def test_transcode_rejects_unknown_format(self, tone):
        payload = audio_utils.encode_wav(tone, 16000)
        if audio_utils.ffmpeg_path() is None:
            with pytest.raises(RuntimeError, match="ffmpeg"):
                audio_utils.transcode_with_ffmpeg(payload, "mp3")
        else:  # pragma: no cover - depends on host tooling
            with pytest.raises(RuntimeError, match="unsupported"):
                audio_utils.transcode_with_ffmpeg(payload, "flac")
