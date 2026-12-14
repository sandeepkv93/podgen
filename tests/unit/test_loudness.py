"""Signal-verified unit tests for src/podgen/audio/loudness.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from podgen.audio.buffer import AudioBuffer
from podgen.audio.loudness import (
    MONO_TO_STEREO_LUFS_DELTA,
    k_weighting_sos,
    measure_integrated_lufs,
    measure_true_peak_dbtp,
    normalize_turn_speech,
)
from podgen.exceptions import AudioProcessingError


def _sine_buf(
    *,
    duration_s: float = 2.0,
    freq_hz: float = 1000.0,
    sample_rate: int = 48000,
    channels: int = 1,
    amplitude: float = 1.0,
) -> AudioBuffer:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        return AudioBuffer(samples=mono, sample_rate=sample_rate)
    return AudioBuffer(samples=np.tile(mono[:, np.newaxis], (1, channels)), sample_rate=sample_rate)


class TestKWeightingAndBS1770:
    def test_k_weighting_sos_rejects_low_sr_and_keeps_rlb_numerator(self) -> None:
        sos = k_weighting_sos(48000)
        assert sos.shape == (2, 6)
        assert np.allclose(sos[1, :3], [1.0, -2.0, 1.0])

        with pytest.raises(AudioProcessingError):
            k_weighting_sos(3364)
        with pytest.raises(AudioProcessingError):
            k_weighting_sos(True)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        ("sr", "expected_mono", "expected_stereo"),
        [
            (48000, -3.0036, 0.0067),
            (24000, -2.9777, 0.0326),
            (44100, -3.005, 0.005),
        ],
    )
    def test_itu_1khz_0dbfs_sine_calibration(
        self, sr: int, expected_mono: float, expected_stereo: float
    ) -> None:
        mono = _sine_buf(duration_s=2.0, freq_hz=1000.0, sample_rate=sr, channels=1, amplitude=1.0)
        stereo = _sine_buf(
            duration_s=2.0, freq_hz=1000.0, sample_rate=sr, channels=2, amplitude=1.0
        )

        assert abs(measure_integrated_lufs(mono) - expected_mono) <= 0.1
        assert abs(measure_integrated_lufs(stereo) - expected_stereo) <= 0.1

    def test_relative_gating_ignores_quiet_segments(self) -> None:
        loud = _sine_buf(
            duration_s=2.0, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=0.2
        )
        quiet = _sine_buf(
            duration_s=4.0, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=0.004
        )
        loud_lufs = measure_integrated_lufs(loud)
        combined = AudioBuffer.concat([loud, quiet])
        combined_lufs = measure_integrated_lufs(combined)
        # Relative gate (-10 LU) discards the -34 dB quieter section (only 400 ms boundary
        # overlap blocks stay above -10 LU, vs -4.8 LU drop without gating).
        assert abs(combined_lufs - loud_lufs) <= 0.5
        assert combined_lufs > loud_lufs - 1.0

    @pytest.mark.parametrize("duration_s", [0.05, 0.15, 0.39])
    def test_short_clips_under_400ms_fallback_cleanly(self, duration_s: float) -> None:
        short = _sine_buf(
            duration_s=duration_s, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=0.25
        )
        lufs = measure_integrated_lufs(short)
        assert math.isfinite(lufs)
        expected = -2.9777 + 20.0 * math.log10(0.25)
        assert abs(lufs - expected) <= 0.3

    def test_silence_and_below_absolute_gate_return_minus_inf(self) -> None:
        assert measure_integrated_lufs(AudioBuffer.silence(0.0, 24000)) == -math.inf
        assert measure_integrated_lufs(AudioBuffer.silence(1.0, 24000)) == -math.inf

        tiny = AudioBuffer(samples=np.full((24000, 1), 1e-8, dtype=np.float32), sample_rate=24000)
        assert measure_integrated_lufs(tiny) == -math.inf

        below_70 = _sine_buf(
            duration_s=1.0, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=1e-4
        )
        assert measure_integrated_lufs(below_70) == -math.inf


class TestTruePeakAndTurnNormalization:
    def test_true_peak_detects_intersample_overshoot(self) -> None:
        # Quarter-Nyquist cosine shifted by pi/4: sample peak = cos(pi/4) = 0.7071 (-3.01 dBFS),
        # while continuous true peak = 1.0 (0.0 dBTP)! Scale by 0.95/0.7071 => sample peak <= 0.95
        # (-0.45 dBFS) while true peak > +2.0 dBTP.
        sr = 24000
        n = 4800
        idx = np.arange(n, dtype=np.float64)
        samples = (0.95 / math.cos(math.pi / 4.0)) * np.cos(0.5 * math.pi * idx + math.pi / 4.0)
        buf = AudioBuffer(samples=samples.astype(np.float32), sample_rate=sr)
        assert buf.peak_dbfs < 0.0
        assert measure_true_peak_dbtp(buf) > 1.0

        assert measure_true_peak_dbtp(AudioBuffer.silence(0.0, 24000)) == -math.inf
        assert measure_true_peak_dbtp(AudioBuffer.silence(0.5, 24000)) == -math.inf

    def test_mono_to_stereo_channel_aware_turn_normalization(self) -> None:
        assert math.isclose(MONO_TO_STEREO_LUFS_DELTA, 3.0102999566, abs_tol=1e-6)
        turn = _sine_buf(
            duration_s=1.5, freq_hz=440.0, sample_rate=24000, channels=1, amplitude=0.15
        )
        norm_for_stereo = normalize_turn_speech(turn, target_lufs=-16.0, mix_channels=2)
        upmixed = norm_for_stereo.to_stereo()
        assert abs(measure_integrated_lufs(upmixed) - (-16.0)) <= 0.1

        norm_for_mono = normalize_turn_speech(turn, target_lufs=-19.0, mix_channels=1)
        assert abs(measure_integrated_lufs(norm_for_mono) - (-19.0)) <= 0.1

    def test_turn_normalization_clamps_gain_caps_peak_and_skips_fallbacks(self) -> None:
        # Very quiet turn (-50 LUFS) capped at +18 dB max boost (not +34 dB).
        quiet = _sine_buf(
            duration_s=1.0, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=0.005
        )
        norm_q = normalize_turn_speech(quiet, target_lufs=-16.0, mix_channels=1)
        assert norm_q.peak_dbfs - quiet.peak_dbfs <= 18.01

        # Impulsive turn with high crest factor capped so peak <= -1.5 dBFS.
        spiky = np.full((24000, 1), 0.01, dtype=np.float32)
        spiky[1000:1010, 0] = 0.4
        spiky_buf = AudioBuffer(samples=spiky, sample_rate=24000)
        norm_s = normalize_turn_speech(spiky_buf, target_lufs=-16.0, mix_channels=1)
        assert norm_s.peak_dbfs <= -1.49

        # Silent and error fallback turns return unchanged.
        sil = AudioBuffer.silence(1.0, 24000)
        assert normalize_turn_speech(sil, -16.0) is sil
        assert normalize_turn_speech(quiet, -16.0, is_error_fallback=True) is quiet

        with pytest.raises(AudioProcessingError):
            normalize_turn_speech(quiet, -16.0, mix_channels=3)
        with pytest.raises(AudioProcessingError):
            normalize_turn_speech(quiet, -16.0, is_error_fallback="yes")  # type: ignore[arg-type]
