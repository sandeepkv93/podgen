"""Unit tests for EBU R128 broadcast QC suite, turn anomaly guard, and retry seed derivation."""

from __future__ import annotations

import hashlib
import json
import math

import numpy as np
import pytest

from podgen.audio import loudness as loudness_mod
from podgen.audio.buffer import AudioBuffer
from podgen.audio.loudness import LoudnessMetrics
from podgen.audio.mastering import LimiterStats, master_audio_with_stats
from podgen.audio.qc import (
    QC_PROFILES,
    AudioQCReport,
    QCProfile,
    evaluate_qc,
    inspect_turn_audio,
)
from podgen.exceptions import AudioProcessingError
from podgen.models import SynthesisRequest, VoiceProfile
from podgen.tts.fake import FakeTTSProvider
from podgen.tts.text_guard import derive_turn_seed


def _tone_buf(
    *,
    duration_s: float = 2.0,
    freq_hz: float = 300.0,
    sample_rate: int = 24000,
    channels: int = 1,
    amplitude: float = 0.25,
) -> AudioBuffer:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        return AudioBuffer(samples=mono, sample_rate=sample_rate)
    return AudioBuffer(samples=np.tile(mono[:, np.newaxis], (1, channels)), sample_rate=sample_rate)


class TestTurnAnomalyGuard:
    def test_low_freq_45hz_drone_flagged_while_deep_85hz_voice_and_fake_tts_pass(self) -> None:
        text = "Welcome back to our weekly engineering podcast episode today."
        drone = _tone_buf(duration_s=2.0, freq_hz=45.0, sample_rate=24000, amplitude=0.3)
        anomalies = inspect_turn_audio(drone, text)
        codes = [a.code for a in anomalies]
        assert codes == ["LOW_FREQ_DRONE"]
        assert anomalies[0].metric > 0.65

        # Whisper turns skip the low-frequency drone check.
        assert inspect_turn_audio(drone, text, is_whisper=True) == ()

        # Deep male bass voice (~85 Hz fundamental + harmonics) must NOT false-positive.
        sr = 24000
        t = np.arange(round(2.0 * sr), dtype=np.float64) / float(sr)
        deep_male = (
            0.22 * np.sin(2.0 * math.pi * 85.0 * t)
            + 0.14 * np.sin(2.0 * math.pi * 170.0 * t)
            + 0.08 * np.sin(2.0 * math.pi * 255.0 * t)
        ).astype(np.float32)
        deep_buf = AudioBuffer(samples=deep_male, sample_rate=sr)
        assert inspect_turn_audio(deep_buf, text) == ()

        # FakeTTSProvider (110..780 Hz) must pass cleanly across multiple speakers/presets/speeds.
        provider = FakeTTSProvider()
        samples_to_check = [
            ("Alex", VoiceProfile(mode="design", preset="host_male"), text, 1.0),
            ("Maya", VoiceProfile(mode="design", preset="cohost_female"), text, 1.3),
            ("Ken", VoiceProfile(mode="design", preset="deep_male"), text, 0.8),
            (
                "Lin",
                VoiceProfile(mode="auto"),
                "今天我们来聊聊音频工程与播客制作的最佳实践。",
                1.0,
            ),
        ]
        for speaker, profile, sample_text, speed in samples_to_check:
            synth = provider.synthesize(
                SynthesisRequest(speaker=speaker, text=sample_text, profile=profile, speed=speed)
            )
            buf = AudioBuffer.from_synthesized(synth)
            assert inspect_turn_audio(buf, sample_text, speed=speed) == ()

    def test_consecutive_hard_clipping_threshold(self) -> None:
        text = "This sentence has normal length for testing clipping bounds."
        base = _tone_buf(duration_s=2.0, freq_hz=300.0, sample_rate=24000, amplitude=0.25)

        # 7 consecutive samples at 1.0 -> strictly below 8-sample threshold -> clean.
        arr_7 = base.samples.copy()
        arr_7[1000:1007, 0] = 1.0
        assert inspect_turn_audio(AudioBuffer(samples=arr_7, sample_rate=24000), text) == ()

        # 8 consecutive samples at -0.999 -> flagged as HARD_CLIPPING.
        arr_8 = base.samples.copy()
        arr_8[1000:1008, 0] = -0.999
        anomalies = inspect_turn_audio(AudioBuffer(samples=arr_8, sample_rate=24000), text)
        assert [a.code for a in anomalies] == ["HARD_CLIPPING"]
        assert anomalies[0].metric == 8.0

        # Stereo clipping on right channel only must also be detected.
        stereo = base.to_stereo().samples.copy()
        stereo[2000:2012, 1] = 0.9995
        anomalies_st = inspect_turn_audio(AudioBuffer(samples=stereo, sample_rate=24000), text)
        assert [a.code for a in anomalies_st] == ["HARD_CLIPPING"]
        assert anomalies_st[0].metric == 12.0

    def test_silence_and_near_silence_detection(self) -> None:
        text = "Testing silent audio detection on synthesized turn."

        empty = AudioBuffer.silence(0.0, 24000)
        anomalies_empty = inspect_turn_audio(empty, text)
        assert [a.code for a in anomalies_empty] == ["SILENT_TURN"]
        assert anomalies_empty[0].metric == 0.0

        zeros = AudioBuffer.silence(2.0, 24000)
        anomalies_zero = inspect_turn_audio(zeros, text)
        assert [a.code for a in anomalies_zero] == ["SILENT_TURN"]

        tiny = _tone_buf(duration_s=2.0, freq_hz=45.0, sample_rate=24000, amplitude=1e-6)
        anomalies_tiny = inspect_turn_audio(tiny, text)
        # Near-silent turns report SILENT_TURN and skip LOW_FREQ_DRONE.
        assert [a.code for a in anomalies_tiny] == ["SILENT_TURN"]

    def test_speech_rate_hallucination_and_truncation_bounds(self) -> None:
        # 5 English words at speed=1.0 -> max_dur = max(6.0, 5*1.4 + 3.0) = 10.0s, min_dur = 0.30s.
        five_words = "One two three four five."
        too_long = _tone_buf(duration_s=11.0, freq_hz=300.0, sample_rate=24000, amplitude=0.25)
        a_long = inspect_turn_audio(too_long, five_words, speed=1.0)
        assert [a.code for a in a_long] == ["DURATION_TOO_LONG"]
        assert math.isclose(a_long[0].metric, 11.0, abs_tol=0.05)

        too_short = _tone_buf(duration_s=0.20, freq_hz=300.0, sample_rate=24000, amplitude=0.25)
        a_short = inspect_turn_audio(too_short, five_words, speed=1.0)
        assert [a.code for a in a_short] == ["DURATION_TOO_SHORT"]

        # At speed=2.0, max_dur = max(6.0, 5*1.4/2.0 + 3.0) = 6.5s -> 7.0s is now too long.
        mid_dur = _tone_buf(duration_s=7.0, freq_hz=300.0, sample_rate=24000, amplitude=0.25)
        assert inspect_turn_audio(mid_dur, five_words, speed=1.0) == ()
        assert [a.code for a in inspect_turn_audio(mid_dur, five_words, speed=2.0)] == [
            "DURATION_TOO_LONG"
        ]

        # Short turns (< 3 words or < 6 CJK chars) skip duration checks.
        short_en = "Hi there!"
        assert inspect_turn_audio(too_long, short_en) == ()
        assert inspect_turn_audio(too_short, short_en) == ()
        short_zh = "你好朋友\uff01"
        assert inspect_turn_audio(too_long, short_zh) == ()

        # CJK >= 6 chars (10 chars => 5.0 effective words -> bounds [0.30s, 10.0s]).
        ten_cjk = "今天天气真好我们开始吧。"
        assert [a.code for a in inspect_turn_audio(too_long, ten_cjk)] == ["DURATION_TOO_LONG"]
        assert [a.code for a in inspect_turn_audio(too_short, ten_cjk)] == ["DURATION_TOO_SHORT"]

    def test_inspect_turn_audio_rejects_invalid_args(self) -> None:
        buf = _tone_buf(duration_s=1.0)
        with pytest.raises(AudioProcessingError):
            inspect_turn_audio("not-a-buf", "hello world test")  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            inspect_turn_audio(buf, "hello world test", speed=0.0)
        with pytest.raises(AudioProcessingError):
            inspect_turn_audio(buf, "hello world test", is_whisper="yes")  # type: ignore[arg-type]


class TestBroadcastQCProfilesAndReporting:
    @pytest.mark.parametrize(
        ("profile_name", "target_lufs", "tolerance", "max_tp", "max_lra"),
        [
            ("apple_podcasts", -16.0, 1.0, -1.0, 18.0),
            ("spotify", -14.0, 1.0, -1.0, 18.0),
            ("ebu_r128", -23.0, 0.5, -1.0, 15.0),
            ("mono_speech", -19.0, 1.0, -1.0, 18.0),
        ],
    )
    def test_all_four_profiles_pass_properly_mastered_audio(
        self,
        profile_name: str,
        target_lufs: float,
        tolerance: float,
        max_tp: float,
        max_lra: float,
    ) -> None:
        prof = QC_PROFILES[profile_name]
        assert prof.name == profile_name
        assert prof.target_lufs == target_lufs
        assert prof.lufs_tolerance_lu == tolerance
        assert prof.max_true_peak_dbtp == max_tp
        assert prof.max_lra_lu == max_lra

        raw = _tone_buf(
            duration_s=4.0,
            freq_hz=440.0,
            sample_rate=24000,
            channels=1 if profile_name == "mono_speech" else 2,
            amplitude=0.25,
        )
        mastered, lim_stats = master_audio_with_stats(raw, target_lufs, ceiling_dbtp=-1.0)
        report = evaluate_qc(
            mastered,
            profile=profile_name,
            limiter=lim_stats,
            speaker_lufs={"Alex": target_lufs, "Maya": target_lufs - 0.8},
        )
        assert isinstance(report, AudioQCReport)
        assert report.profile == profile_name
        assert report.passed is True
        assert all(c.passed for c in report.checks)
        assert any(c.name == "speaker_balance" for c in report.checks)

    def test_evaluate_qc_reuses_limiter_true_peak_without_extra_4x_resample(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        raw = _tone_buf(duration_s=2.0, freq_hz=440.0, sample_rate=24000, amplitude=0.25)
        mastered, lim_stats = master_audio_with_stats(raw, target_lufs=-16.0, ceiling_dbtp=-1.0)

        def _fail_tp(_buf: AudioBuffer) -> float:
            raise AssertionError(
                "measure_true_peak_dbtp should not be called when limiter provided"
            )

        monkeypatch.setattr(loudness_mod, "measure_true_peak_dbtp", _fail_tp)
        report = evaluate_qc(mastered, profile="apple_podcasts", limiter=lim_stats)
        assert report.passed is True
        assert report.metrics.true_peak_dbtp == lim_stats.true_peak_dbtp

    def test_evaluate_qc_flags_each_failure_mode(self) -> None:
        # 1. LUFS out of tolerance
        bad_lufs = LoudnessMetrics(
            integrated_lufs=-20.0,
            loudness_range_lu=5.0,
            max_short_term_lufs=-18.0,
            max_momentary_lufs=-17.0,
            true_peak_dbtp=-1.5,
            dc_offset=0.0,
            crest_factor_db=6.0,
        )
        rep_lufs = evaluate_qc(bad_lufs, profile="apple_podcasts")
        assert rep_lufs.passed is False
        failed = {c.name for c in rep_lufs.checks if not c.passed}
        assert failed == {"integrated_lufs"}

        # 2. True peak overshoot, LRA excess, DC offset excess, speaker drift excess
        bad_all = LoudnessMetrics(
            integrated_lufs=-16.0,
            loudness_range_lu=22.0,
            max_short_term_lufs=-12.0,
            max_momentary_lufs=-10.0,
            true_peak_dbtp=-0.2,
            dc_offset=0.05,
            crest_factor_db=8.0,
        )
        rep_all = evaluate_qc(
            bad_all,
            profile="apple_podcasts",
            speaker_lufs={"Host": -15.0, "Guest": -20.5},
        )
        assert rep_all.passed is False
        failed_all = {c.name for c in rep_all.checks if not c.passed}
        assert failed_all == {"true_peak_dbtp", "loudness_range_lu", "dc_offset", "speaker_balance"}

        # 3. Custom QCProfile + unknown profile rejection
        custom = QCProfile(
            name="custom_strict",
            target_lufs=-18.0,
            lufs_tolerance_lu=0.2,
            max_true_peak_dbtp=-2.0,
            max_lra_lu=10.0,
            max_dc_offset=0.005,
            max_speaker_drift_lu=1.5,
        )
        rep_custom = evaluate_qc(
            LoudnessMetrics(
                integrated_lufs=-18.1,
                loudness_range_lu=4.0,
                max_short_term_lufs=-16.0,
                max_momentary_lufs=-15.0,
                true_peak_dbtp=-2.2,
                dc_offset=0.001,
                crest_factor_db=5.0,
            ),
            profile=custom,
            speaker_lufs={"A": -18.0, "B": -18.8},
        )
        assert rep_custom.profile == "custom_strict"
        assert rep_custom.passed is True

        with pytest.raises(AudioProcessingError):
            evaluate_qc(bad_lufs, profile="nonexistent_profile")

    def test_report_to_dict_is_json_safe_including_silence(self) -> None:
        sil = AudioBuffer.silence(1.0, 24000)
        lim = LimiterStats(
            true_peak_dbtp=-math.inf,
            max_gain_reduction_db=0.0,
            mean_gain_reduction_db=0.0,
        )
        report = evaluate_qc(
            sil,
            profile="apple_podcasts",
            limiter=lim,
            speaker_lufs={"Alex": -math.inf},
        )
        assert report.passed is False
        payload = report.to_dict()
        dumped = json.dumps(payload, allow_nan=False)
        parsed = json.loads(dumped)
        assert parsed["profile"] == "apple_podcasts"
        assert parsed["passed"] is False
        assert parsed["metrics"]["integrated_lufs"] is None
        assert parsed["metrics"]["true_peak_dbtp"] is None
        assert parsed["limiter"]["true_peak_dbtp"] is None
        assert parsed["speaker_lufs"]["Alex"] is None
        assert isinstance(parsed["checks"], list) and len(parsed["checks"]) == 4


class TestDeriveTurnSeedCompatibilityAndRetries:
    def test_attempt_zero_is_bit_identical_to_v2_hash_and_retries_diverge(self) -> None:
        base_seed = 123456
        speaker = "Alex"
        text = "Welcome back to the podcast."
        occ = 2

        expected_v2_digest = hashlib.sha256(f"{base_seed}:{speaker}:{text}:{occ}".encode()).digest()
        expected_v2_seed = int.from_bytes(expected_v2_digest[:4], "big") & 0x7FFFFFFF

        assert derive_turn_seed(base_seed, speaker, text, occ) == expected_v2_seed
        assert derive_turn_seed(base_seed, speaker, text, occ, attempt=0) == expected_v2_seed

        retry1 = derive_turn_seed(base_seed, speaker, text, occ, attempt=1)
        retry2 = derive_turn_seed(base_seed, speaker, text, occ, attempt=2)
        retry1_again = derive_turn_seed(base_seed, speaker, text, occ, attempt=1)

        assert retry1 == retry1_again
        assert len({expected_v2_seed, retry1, retry2}) == 3
        for s in (expected_v2_seed, retry1, retry2):
            assert 0 <= s <= 0x7FFFFFFF

        with pytest.raises(ValueError):
            derive_turn_seed(base_seed, speaker, text, occ, attempt=-1)
        with pytest.raises(ValueError):
            derive_turn_seed(base_seed, speaker, text, occ, attempt=True)  # type: ignore[arg-type]
