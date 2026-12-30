"""Tests for the voice-cloning signal processing (``app.dsp``)."""

from __future__ import annotations

import numpy as np
import pytest

from app.dsp import (
    VoiceFeatures,
    build_correction_curve,
    convert_voice,
    estimate_f0_track,
    extract_features,
    features_from_dict,
    frame_signal,
    ltas,
    median_f0,
    pitch_shift,
    score_quality,
    spectral_tilt,
    time_stretch,
)

RATE = 22050


class TestFraming:
    def test_frame_count_and_shape(self):
        frames = frame_signal(np.arange(100, dtype=np.float32), 20, 10)
        assert frames.shape == (9, 20)

    def test_too_short_signal_yields_no_frames(self):
        assert frame_signal(np.arange(5, dtype=np.float32), 20, 10).shape[0] == 0


class TestPitchTracking:
    def test_detects_a_known_pitch(self, synthetic_voice):
        signal = synthetic_voice(f0=150.0, duration=3.0)
        assert median_f0(signal, RATE) == pytest.approx(150.0, rel=0.06)

    @pytest.mark.parametrize("f0", [90.0, 145.0, 210.0])
    def test_tracks_several_pitches(self, synthetic_voice, f0):
        signal = synthetic_voice(f0=f0, duration=2.5)
        assert median_f0(signal, RATE) == pytest.approx(f0, rel=0.08)

    def test_silence_is_unvoiced(self):
        f0, voiced = estimate_f0_track(np.zeros(RATE, dtype=np.float32), RATE)
        assert not voiced.any()
        assert float(np.max(f0, initial=0.0)) == 0.0

    def test_empty_input_is_handled(self):
        f0, voiced = estimate_f0_track(np.zeros(0, dtype=np.float32), RATE)
        assert f0.size == 0 and voiced.size == 0

    def test_median_f0_of_silence_is_zero(self):
        assert median_f0(np.zeros(RATE, dtype=np.float32), RATE) == 0.0


class TestSpectrum:
    def test_ltas_returns_matching_grids(self, synthetic_voice):
        freqs, db = ltas(synthetic_voice(duration=3.0), RATE)
        assert freqs.size == db.size > 10
        assert np.all(np.diff(freqs) > 0)      # log-spaced ascending
        assert abs(float(db.mean())) < 1e-6    # mean-removed

    def test_ltas_of_silence_is_finite(self):
        _, db = ltas(np.zeros(RATE, dtype=np.float32), RATE)
        assert np.all(np.isfinite(db))

    def test_spectral_tilt_is_negative_for_speech_like_audio(self, synthetic_voice):
        freqs, db = ltas(synthetic_voice(duration=4.0), RATE)
        assert spectral_tilt(freqs, db) < 0.0

    def test_brightness_separates_voices(self, synthetic_voice):
        dark = extract_features(
            synthetic_voice(f0=100.0, formants=((400.0, 1.0), (800.0, 0.4))), RATE
        )
        bright = extract_features(
            synthetic_voice(f0=100.0, formants=((900.0, 1.0), (2600.0, 0.9), (4200.0, 0.7))), RATE
        )
        assert bright.brightness_hz > dark.brightness_hz


class TestFeatures:
    def test_extract_reports_all_fields(self, synthetic_voice):
        features = extract_features(synthetic_voice(f0=130.0, duration=6.0), RATE)
        assert features.median_f0_hz == pytest.approx(130.0, rel=0.08)
        assert features.f0_min_hz > 0
        assert features.f0_max_hz >= features.f0_min_hz
        assert 0.0 < features.voiced_ratio <= 1.0
        assert features.duration_seconds == pytest.approx(6.0, abs=0.05)
        assert features.sample_rate == RATE
        assert features.has_spectrum()

    def test_empty_audio_gives_empty_features(self):
        features = extract_features(np.zeros(0, dtype=np.float32), RATE)
        assert features.duration_seconds == 0.0
        assert not features.has_spectrum()

    def test_round_trip_through_dict(self, synthetic_voice):
        original = extract_features(synthetic_voice(duration=3.0), RATE)
        restored = features_from_dict(original.to_dict())
        assert restored.median_f0_hz == pytest.approx(original.median_f0_hz, rel=0.02)
        assert len(restored.ltas_db) == len(original.ltas_db)

    def test_from_dict_ignores_unknown_keys(self):
        restored = features_from_dict({"median_f0_hz": 111.0, "bogus": 5})
        assert restored.median_f0_hz == 111.0


class TestQuality:
    def test_longer_audio_scores_higher(self, synthetic_voice):
        features = extract_features(synthetic_voice(duration=8.0), RATE)
        short, _ = score_quality(features, 2.0)
        long, _ = score_quality(features, 25.0)
        assert long > short

    @pytest.mark.parametrize(
        "seconds,expected",
        [(0.5, "insufficient"), (24.0, "excellent")],
    )
    def test_labels_reflect_duration(self, synthetic_voice, seconds, expected):
        # Duration dominates the score but is not the only term, so a very short
        # clip with otherwise ideal features lands at the floor, not below it.
        features = extract_features(synthetic_voice(duration=8.0), RATE)
        if seconds < 1.0:
            features.voiced_ratio = 0.2
            features.f0_std_hz = features.median_f0_hz * 0.5
            features.rms_dbfs = -45.0
        _, label = score_quality(features, seconds)
        assert label == expected

    def test_score_is_bounded(self, synthetic_voice):
        features = extract_features(synthetic_voice(duration=4.0), RATE)
        score, _ = score_quality(features, 1000.0)
        assert 0.0 <= score <= 1.0


class TestPitchShift:
    def test_shift_up_doubles_pitch_and_keeps_length(self, synthetic_voice):
        signal = synthetic_voice(f0=110.0, duration=2.0)
        shifted = pitch_shift(signal, RATE, 2.0)
        assert shifted.size == signal.size
        assert median_f0(shifted, RATE) == pytest.approx(2.0 * median_f0(signal, RATE), rel=0.12)

    def test_ratio_one_is_a_passthrough(self, synthetic_voice):
        signal = synthetic_voice(duration=1.0)
        assert np.allclose(pitch_shift(signal, RATE, 1.0), signal)

    def test_empty_input(self):
        assert pitch_shift(np.zeros(0, dtype=np.float32), RATE, 1.5).size == 0


class TestTimeStretch:
    def test_factor_scales_length(self, synthetic_voice):
        signal = synthetic_voice(duration=2.0)
        stretched = time_stretch(signal, RATE, 1.5)
        assert stretched.size == pytest.approx(int(signal.size * 1.5), abs=64)

    def test_factor_one_is_a_passthrough(self, synthetic_voice):
        signal = synthetic_voice(duration=1.0)
        assert np.allclose(time_stretch(signal, RATE, 1.0), signal)


class TestConversion:
    def test_moves_pitch_towards_the_target(self, synthetic_voice):
        target_features = extract_features(synthetic_voice(f0=210.0, duration=5.0), RATE)
        source = synthetic_voice(f0=105.0, duration=3.0)
        converted, report = convert_voice(source, RATE, target_features)
        assert report["pitch_applied"] is True
        result_f0 = median_f0(converted, RATE)
        assert abs(result_f0 - 210.0) < abs(median_f0(source, RATE) - 210.0)
        assert result_f0 == pytest.approx(210.0, rel=0.15)

    def test_preserves_duration(self, synthetic_voice):
        target = extract_features(synthetic_voice(f0=200.0, duration=4.0), RATE)
        source = synthetic_voice(f0=100.0, duration=2.5)
        converted, _ = convert_voice(source, RATE, target)
        assert converted.size == pytest.approx(source.size, abs=RATE * 0.06)

    def test_applies_timbre_correction(self, synthetic_voice):
        target = extract_features(synthetic_voice(f0=120.0, duration=4.0), RATE)
        source = synthetic_voice(f0=120.0, duration=2.0)
        _, report = convert_voice(source, RATE, target)
        assert report["timbre_applied"] is True
        assert report["max_correction_db"] > 0

    def test_strength_zero_disables_pitch_shift(self, synthetic_voice):
        target = extract_features(synthetic_voice(f0=220.0, duration=4.0), RATE)
        source = synthetic_voice(f0=110.0, duration=2.0)
        _, report = convert_voice(source, RATE, target, pitch_strength=0.0)
        assert report["pitch_applied"] is False

    def test_output_is_unit_scale(self, synthetic_voice):
        target = extract_features(synthetic_voice(duration=3.0), RATE)
        converted, _ = convert_voice(synthetic_voice(duration=2.0), RATE, target)
        assert float(np.max(np.abs(converted))) <= 1.0

    def test_untrained_features_still_convert(self, synthetic_voice):
        source = synthetic_voice(duration=2.0)
        converted, report = convert_voice(source, RATE, VoiceFeatures())
        assert converted.size == source.size
        assert report["pitch_applied"] is False
        assert report["timbre_applied"] is False

    def test_empty_audio_is_returned_unchanged(self):
        converted, report = convert_voice(np.zeros(0, dtype=np.float32), RATE, VoiceFeatures())
        assert converted.size == 0
        assert report["pitch_ratio"] == 1.0


class TestCorrectionCurve:
    def test_curve_is_clipped(self, synthetic_voice):
        freqs = np.geomspace(80.0, 8000.0, 32).astype(np.float32)
        loud_target = np.full(freqs.size, 40.0, dtype=np.float32)
        _, correction = build_correction_curve(
            freqs, loud_target, synthetic_voice(duration=3.0), RATE, max_db=10.0
        )
        assert float(np.max(np.abs(correction))) <= 10.0 + 1e-6

    def test_empty_target_returns_empty_curve(self, synthetic_voice):
        freqs, correction = build_correction_curve(
            np.zeros(0, dtype=np.float32),
            np.zeros(0, dtype=np.float32),
            synthetic_voice(duration=1.0),
            RATE,
        )
        assert freqs.size == 0 and correction.size == 0
