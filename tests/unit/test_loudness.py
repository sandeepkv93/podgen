"""Signal-verified unit tests for src/podgen/audio/loudness.py."""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from podgen.audio.buffer import AudioBuffer
from podgen.audio.loudness import (
    MONO_TO_STEREO_LUFS_DELTA,
    LoudnessMetrics,
    k_weighting_sos,
    measure_ebu_r128_metrics,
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

    def test_chunked_lufs_and_true_peak_match_full_buffer(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from podgen.audio import loudness as loudness_mod

        sr = 24000
        n = sr * 3  # 72,000 frames
        t = np.arange(n, dtype=np.float64) / float(sr)
        left = 0.25 * np.sin(2.0 * math.pi * 440.0 * t) + 0.1 * np.sin(2.0 * math.pi * 1200.0 * t)
        right = 0.20 * np.sin(2.0 * math.pi * 660.0 * t)
        # Plant a sharp spike right across a chunk boundary (16384 frames).
        left[16383:16386] = [0.9, 1.15, -0.85]
        stereo = np.stack([left, right], axis=1).astype(np.float32)
        buf = AudioBuffer(samples=stereo, sample_rate=sr)

        # Full-buffer reference (chunk threshold > n).
        monkeypatch.setattr(loudness_mod, "_DSP_CHUNK_FRAMES", n + 100)
        lufs_full = measure_integrated_lufs(buf)
        tp_full = measure_true_peak_dbtp(buf)

        # Chunked path (force multiple chunks with boundary crossing).
        monkeypatch.setattr(loudness_mod, "_DSP_CHUNK_FRAMES", 16384)
        lufs_chunked = measure_integrated_lufs(buf)
        tp_chunked = measure_true_peak_dbtp(buf)

        assert abs(lufs_chunked - lufs_full) <= 1e-9
        assert abs(tp_chunked - tp_full) <= 1e-6


class TestEbuR128Metrics:
    def test_ebu_tech_3342_lra_reference_signals_and_relative_gate(self) -> None:
        # Steady 1 kHz sine >= 3.5s -> LRA == 0.0 LU, crest factor == 20*log10(sqrt(2)) ≈ 3.01 dB.
        steady = _sine_buf(
            duration_s=4.0, freq_hz=1000.0, sample_rate=24000, channels=1, amplitude=0.25
        )
        m_steady = measure_ebu_r128_metrics(steady)
        assert isinstance(m_steady, LoudnessMetrics)
        assert abs(m_steady.integrated_lufs - measure_integrated_lufs(steady)) <= 1e-12
        assert m_steady.loudness_range_lu <= 0.05
        assert abs(m_steady.max_momentary_lufs - m_steady.integrated_lufs) <= 0.05
        assert abs(m_steady.max_short_term_lufs - m_steady.integrated_lufs) <= 0.05
        assert abs(m_steady.crest_factor_db - 3.0103) <= 0.05
        assert m_steady.dc_offset <= 1e-5

        # Two-level EBU Tech 3342 reference signal: 10s loud + 10s 10 dB quieter -> LRA == 10.0 LU.
        loud = _sine_buf(duration_s=10.0, freq_hz=1000.0, sample_rate=24000, amplitude=0.20)
        mid = _sine_buf(
            duration_s=10.0,
            freq_hz=1000.0,
            sample_rate=24000,
            amplitude=0.20 * (10.0 ** (-10.0 / 20.0)),
        )
        two_level = AudioBuffer.concat([loud, mid])
        m_two = measure_ebu_r128_metrics(two_level)
        assert abs(m_two.loudness_range_lu - 10.0) <= 0.25

        # Relative gate (-20 LU): 10s loud + 10s 26 dB quieter -> quiet segment gated out!
        very_quiet = _sine_buf(
            duration_s=10.0,
            freq_hz=1000.0,
            sample_rate=24000,
            amplitude=0.20 * (10.0 ** (-26.0 / 20.0)),
        )
        gated_sig = AudioBuffer.concat([loud, very_quiet])
        m_gated = measure_ebu_r128_metrics(gated_sig)
        assert m_gated.loudness_range_lu < 15.0

    def test_momentary_short_term_burst_dc_offset_and_short_clip_fallbacks(self) -> None:
        # 5s base with 0.5s +12 dB burst -> M_max > S_max > I.
        base_a = _sine_buf(duration_s=2.5, freq_hz=1000.0, sample_rate=24000, amplitude=0.05)
        burst = _sine_buf(duration_s=0.5, freq_hz=1000.0, sample_rate=24000, amplitude=0.25)
        base_b = _sine_buf(duration_s=2.5, freq_hz=1000.0, sample_rate=24000, amplitude=0.05)
        sig = AudioBuffer.concat([base_a, burst, base_b])
        m = measure_ebu_r128_metrics(sig)
        assert m.max_momentary_lufs > m.max_short_term_lufs
        assert m.max_short_term_lufs > m.integrated_lufs

        # Clips < 3.0s and < 0.4s fall back cleanly with LRA == 0.0.
        for dur in (0.2, 1.5):
            clip = _sine_buf(duration_s=dur, freq_hz=1000.0, sample_rate=24000, amplitude=0.2)
            mc = measure_ebu_r128_metrics(clip)
            assert mc.loudness_range_lu == 0.0
            assert math.isfinite(mc.max_short_term_lufs)
            assert math.isfinite(mc.max_momentary_lufs)
            assert abs(mc.integrated_lufs - measure_integrated_lufs(clip)) <= 1e-12

        # Asymmetric stereo DC offset detection (left +0.02, right -0.05 -> dc_offset == 0.05).
        sr = 24000
        t = np.arange(sr, dtype=np.float64) / float(sr)
        left = 0.2 * np.sin(2.0 * math.pi * 440.0 * t) + 0.02
        right = 0.2 * np.sin(2.0 * math.pi * 440.0 * t) - 0.05
        dc_buf = AudioBuffer(
            samples=np.stack([left, right], axis=1).astype(np.float32), sample_rate=sr
        )
        m_dc = measure_ebu_r128_metrics(dc_buf)
        assert abs(m_dc.dc_offset - 0.05) <= 1e-4

    def test_precomputed_true_peak_passthrough_chunked_match_and_json_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from podgen.audio import loudness as loudness_mod

        sr = 24000
        sig = AudioBuffer.concat(
            [
                _sine_buf(
                    duration_s=2.0, freq_hz=440.0, sample_rate=sr, channels=2, amplitude=0.25
                ),
                _sine_buf(
                    duration_s=2.0, freq_hz=440.0, sample_rate=sr, channels=2, amplitude=0.10
                ),
            ]
        )

        # Chunked vs full buffer match across every LoudnessMetrics field.
        monkeypatch.setattr(loudness_mod, "_DSP_CHUNK_FRAMES", sig.num_frames + 100)
        m_full = measure_ebu_r128_metrics(sig)
        monkeypatch.setattr(loudness_mod, "_DSP_CHUNK_FRAMES", 16384)
        m_chunked = measure_ebu_r128_metrics(sig)
        assert abs(m_chunked.integrated_lufs - m_full.integrated_lufs) <= 1e-9
        assert abs(m_chunked.loudness_range_lu - m_full.loudness_range_lu) <= 1e-9
        assert abs(m_chunked.max_short_term_lufs - m_full.max_short_term_lufs) <= 1e-9
        assert abs(m_chunked.max_momentary_lufs - m_full.max_momentary_lufs) <= 1e-9
        assert abs(m_chunked.dc_offset - m_full.dc_offset) <= 1e-9
        assert abs(m_chunked.crest_factor_db - m_full.crest_factor_db) <= 1e-9

        # Passing true_peak_dbtp skips measure_true_peak_dbtp completely.
        def _boom(_buf: AudioBuffer) -> float:
            raise AssertionError("measure_true_peak_dbtp should not be called")

        monkeypatch.setattr(loudness_mod, "measure_true_peak_dbtp", _boom)
        m_pass = measure_ebu_r128_metrics(sig, true_peak_dbtp=-1.23)
        assert m_pass.true_peak_dbtp == -1.23

        # Silence to_dict() converts -inf cleanly to None for strict JSON safety.
        m_sil = measure_ebu_r128_metrics(AudioBuffer.silence(1.0, sr), true_peak_dbtp=-math.inf)
        assert m_sil.integrated_lufs == -math.inf
        assert m_sil.crest_factor_db == 0.0
        assert m_sil.loudness_range_lu == 0.0
        dumped = json.dumps(m_sil.to_dict(), allow_nan=False)
        parsed = json.loads(dumped)
        assert parsed["integrated_lufs"] is None
        assert parsed["max_short_term_lufs"] is None
        assert parsed["max_momentary_lufs"] is None
        assert parsed["true_peak_dbtp"] is None
        assert parsed["loudness_range_lu"] == 0.0
        assert parsed["dc_offset"] == 0.0
        assert parsed["crest_factor_db"] == 0.0
