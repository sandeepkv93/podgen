"""Signal-verified unit tests for src/podgen/audio/mixer.py."""

from __future__ import annotations

import logging
import math

import numpy as np
import pytest

from podgen.audio.buffer import AudioBuffer
from podgen.audio.loudness import measure_integrated_lufs, measure_true_peak_dbtp
from podgen.audio.mixer import (
    MixConfig,
    SfxAudio,
    TurnAudio,
    apply_ducking,
    compute_ducking_envelope,
    loop_music,
    mix_podcast,
)
from podgen.exceptions import AudioProcessingError
from podgen.models import ChapterItem, PauseItem
from tests.conftest import make_speech_envelope_array


def _speech_turn(
    speaker: str,
    *,
    duration_s: float = 1.5,
    f0_hz: float = 160.0,
    sample_rate: int = 24000,
    rms_dbfs: float = -20.0,
) -> TurnAudio:
    arr = make_speech_envelope_array(
        duration_s=duration_s,
        f0_hz=f0_hz,
        sample_rate=sample_rate,
        channels=1,
        rms_dbfs=rms_dbfs,
    )
    return TurnAudio(speaker=speaker, buffer=AudioBuffer(samples=arr, sample_rate=sample_rate))


def _tone_buf(
    *,
    duration_s: float = 2.0,
    freq_hz: float = 220.0,
    sample_rate: int = 44100,
    channels: int = 2,
    amplitude: float = 0.2,
) -> AudioBuffer:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        return AudioBuffer(samples=mono, sample_rate=sample_rate)
    return AudioBuffer(samples=np.tile(mono[:, np.newaxis], (1, channels)), sample_rate=sample_rate)


class TestLoopMusicAndDucking:
    def test_loop_music_crossfades_trims_and_handles_short_clips(self) -> None:
        clip = _tone_buf(
            duration_s=1.0, freq_hz=220.0, sample_rate=24000, channels=2, amplitude=0.3
        )
        looped = loop_music(clip, target_frames=24000 * 3, crossfade_s=0.25)
        assert looped.num_frames == 24000 * 3
        assert looped.num_channels == 2
        # Equal-power crossfade on an uncorrelated / non-integer-period signal maintains ~0 dB RMS.
        uncorr = _tone_buf(
            duration_s=1.0, freq_hz=220.37, sample_rate=24000, channels=2, amplitude=0.3
        )
        looped_u = loop_music(uncorr, target_frames=24000 * 3, crossfade_s=0.25)
        assert abs(looped_u.slice_seconds(0.75, 1.25).rms_dbfs - uncorr.rms_dbfs) <= 0.6

        trimmed = loop_music(clip, target_frames=12000)
        assert trimmed.num_frames == 12000

        very_short = _tone_buf(duration_s=0.05, sample_rate=24000, channels=1)
        tiled = loop_music(very_short, target_frames=6000)
        assert tiled.num_frames == 6000

        assert loop_music(clip, target_frames=0).num_frames == 0
        assert loop_music(AudioBuffer.silence(0.5, 24000), target_frames=1200).is_silent

    def test_ducking_drops_during_speech_and_recovers_in_pause(self) -> None:
        sr = 24000
        speech_active = AudioBuffer(
            samples=make_speech_envelope_array(duration_s=1.5, sample_rate=sr, rms_dbfs=-18.0),
            sample_rate=sr,
        )
        pause = AudioBuffer.silence(2.5, sr, channels=1)
        speech_bus = AudioBuffer.concat([speech_active, pause, speech_active])

        music = _tone_buf(duration_s=5.5, freq_hz=200.0, sample_rate=sr, channels=1, amplitude=0.2)
        env = compute_ducking_envelope(speech_bus)
        assert len(env) == speech_bus.num_frames

        ducked = apply_ducking(music, speech_bus)
        during_speech_rms = ducked.slice_seconds(0.5, 1.3).rms_dbfs
        during_pause_rms = ducked.slice_seconds(2.8, 3.8).rms_dbfs
        assert (during_pause_rms - during_speech_rms) >= 6.0

        with pytest.raises(AudioProcessingError):
            apply_ducking(music, speech_bus.resample(44100))
        with pytest.raises(AudioProcessingError):
            apply_ducking(music, speech_bus.slice_frames(0, 1000))


class TestMixPodcastTimelineAndPauses:
    def test_speech_only_auto_geometry_pauses_and_error_fallback(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0, f0_hz=140.0)
        t2 = _speech_turn("Alex", duration_s=1.0, f0_hz=140.0)
        t3 = _speech_turn("Ben", duration_s=1.0, f0_hz=190.0)
        err_turn = TurnAudio(
            speaker="Ben",
            buffer=AudioBuffer.silence(1.0, 24000, channels=1),
            is_error_fallback=True,
        )

        res = mix_podcast(
            [t1, t2, PauseItem(duration_s=1.5, line_no=1), t3, err_turn],
            config=MixConfig(pause_scale=2.0),
        )
        # Speech-only stays 24 kHz mono, -19 LUFS, <= -1.0 dBTP, empty chapters.
        assert res.buffer.sample_rate == 24000
        assert res.buffer.num_channels == 1
        assert res.chapters == ()
        assert abs(res.integrated_lufs - (-19.0)) <= 0.5
        assert res.true_peak_dbtp <= -1.0

        # Expected duration:
        # 1.0 (t1) + 0.3*2.0 (same spk Alex->Alex) + 1.0 (t2) + 1.5 (UNSCALED @pause)
        # + 1.0 (t3) + 0.3*2.0 (same spk Ben->Ben before err_turn) + 1.0 (err_turn) = 6.7 s.
        assert abs(res.buffer.duration_s - 6.7) <= 0.05

    def test_chapter_markers_opening_vs_no_opening(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0)
        t2 = _speech_turn("Ben", duration_s=1.0)

        # Declared chapter at start: no Opening chapter.
        res_no_open = mix_podcast(
            [ChapterItem("Intro", line_no=1), t1, ChapterItem("Next", line_no=3), t2]
        )
        assert [c.index for c in res_no_open.chapters] == [1, 2]
        assert [c.title for c in res_no_open.chapters] == ["Intro", "Next"]
        assert math.isclose(res_no_open.chapters[0].start_s, 0.0, abs_tol=1e-4)
        # 1.0s (t1) + 2.0s (chapter pause) = 3.0s
        assert math.isclose(res_no_open.chapters[1].start_s, 3.0, abs_tol=0.05)

        # Pre-chapter turn + declared chapter: Opening (index=0) + Topic 1 (index=1).
        res_open = mix_podcast([t1, ChapterItem("Topic 1", line_no=2), t2])
        assert [c.index for c in res_open.chapters] == [0, 1]
        assert res_open.chapters[0].title == "Opening"
        assert math.isclose(res_open.chapters[0].start_s, 0.0, abs_tol=1e-4)
        assert math.isclose(res_open.chapters[1].start_s, 3.0, abs_tol=0.05)


class TestMixPodcastMusicAndSfx:
    def test_intro_bg_outro_ducking_speech_preservation_and_chapter_shift(self) -> None:
        t1 = _speech_turn("Alex", duration_s=2.0, f0_hz=145.0)
        t2 = _speech_turn("Ben", duration_s=2.0, f0_hz=200.0)
        t3 = _speech_turn("Alex", duration_s=2.0, f0_hz=145.0)

        intro = _tone_buf(
            duration_s=4.0, freq_hz=330.0, sample_rate=44100, channels=2, amplitude=0.2
        )
        bg = _tone_buf(duration_s=3.0, freq_hz=110.0, sample_rate=44100, channels=2, amplitude=0.2)
        outro = _tone_buf(
            duration_s=4.0, freq_hz=262.0, sample_rate=44100, channels=2, amplitude=0.2
        )

        baseline = mix_podcast(
            [ChapterItem("Part 1", 1), t1, PauseItem(2.5, 2), t2, t3],
            config=MixConfig(sample_rate=44100, channels=2),
        )
        res = mix_podcast(
            [ChapterItem("Part 1", 1), t1, PauseItem(2.5, 2), t2, t3],
            intro_music=intro,
            outro_music=outro,
            background_music=bg,
        )

        assert res.buffer.sample_rate == 44100
        assert res.buffer.num_channels == 2
        assert abs(res.integrated_lufs - (-16.0)) <= 0.8
        assert res.true_peak_dbtp <= -1.0

        # Intro solo = 4.0 - 2.0 = 2.0s; Chapter 1 shifts by +t_speech_start (+2.0s).
        assert abs(res.speech_start_s - 2.0) <= 0.02
        assert abs(res.chapters[0].start_s - res.speech_start_s) <= 0.01

        # Opening 1.0s and closing 1.0s of speech stay un-faded within +-2.0 dB of baseline.
        base_open_rms = baseline.buffer.slice_seconds(0.0, 1.0).rms_dbfs
        mix_open_rms = res.buffer.slice_seconds(
            res.speech_start_s, res.speech_start_s + 1.0
        ).rms_dbfs
        assert abs(mix_open_rms - base_open_rms) <= 2.0

        base_close_rms = baseline.buffer.slice_seconds(
            baseline.speech_end_s - 1.0, baseline.speech_end_s
        ).rms_dbfs
        mix_close_rms = res.buffer.slice_seconds(res.speech_end_s - 1.0, res.speech_end_s).rms_dbfs
        assert abs(mix_close_rms - base_close_rms) <= 2.0

        # During the 2.5s pause (bg music active), music swells relative to active speech ducking.
        pause_start = res.speech_start_s + 2.0
        pause_end = pause_start + 2.5
        bg_pause_rms = res.buffer.slice_seconds(pause_start + 0.8, pause_end - 0.2).rms_dbfs
        assert math.isfinite(bg_pause_rms) and bg_pause_rms > -42.0

    def test_short_under_2s_and_empty_silent_assets_never_crash(
        self, caplog: pytest.LogCaptureFixture
    ) -> None:
        short_speech = _speech_turn("Alex", duration_s=0.5)
        short_intro = _tone_buf(duration_s=0.3, sample_rate=44100, channels=2)
        short_outro = _tone_buf(duration_s=0.3, sample_rate=44100, channels=2)
        short_bg = _tone_buf(duration_s=0.4, sample_rate=44100, channels=2)

        res_short = mix_podcast(
            [short_speech],
            intro_music=short_intro,
            outro_music=short_outro,
            background_music=short_bg,
        )
        assert res_short.buffer.num_frames > 0
        assert res_short.true_peak_dbtp <= -1.0

        # Empty and pure-silence music + SFX skipped with warnings.
        empty_buf = AudioBuffer.silence(0.0, 48000, channels=2)
        silent_buf = AudioBuffer.silence(1.0, 48000, channels=2)
        with caplog.at_level(logging.WARNING):
            res_skip = mix_podcast(
                [short_speech, SfxAudio(buffer=empty_buf), SfxAudio(buffer=silent_buf)],
                intro_music=empty_buf,
                outro_music=silent_buf,
                background_music=silent_buf,
            )
        assert res_skip.buffer.sample_rate == 24000
        assert res_skip.buffer.num_channels == 1
        assert math.isfinite(res_skip.integrated_lufs)
        assert "Skipping empty/silent" in caplog.text

    def test_sfx_insert_and_overlay_semantics(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0)
        t2 = _speech_turn("Ben", duration_s=1.0)
        chime = _tone_buf(
            duration_s=0.5, freq_hz=880.0, sample_rate=24000, channels=1, amplitude=0.3
        )

        # Insert SFX adds 0.25s gaps before/after adjacent turns and shifts subsequent chapter.
        res_ins = mix_podcast(
            [t1, SfxAudio(buffer=chime, gain_db=-6.0, mode="insert"), t2, ChapterItem("Ch1", 1)],
            config=MixConfig(pause_scale=1.0),
        )
        # Expected before Ch1: 1.0 (t1) + 0.25 + 0.5 + 0.25 + 1.0 (t2) + 2.0 (ch pause) = 5.0s
        assert abs(res_ins.chapters[1].start_s - 5.0) <= 0.05
        # Chime slot [1.25s, 1.75s] must contain non-silent audio!
        assert res_ins.buffer.slice_seconds(1.3, 1.7).rms_dbfs > -40.0

        # Overlay SFX before Turn 2 anchors at Turn 2's start, and overflow extends body + chapter end_s.
        long_boom = _tone_buf(
            duration_s=2.5, freq_hz=120.0, sample_rate=24000, channels=1, amplitude=0.3
        )
        res_ov = mix_podcast(
            [
                ChapterItem("Ch1", 1),
                t1,
                SfxAudio(buffer=long_boom, gain_db=-6.0, mode="overlay"),
                t2,
            ],
            config=MixConfig(pause_scale=1.0),
        )
        # t1=1.0s + speaker_pause=0.8s => Turn 2 starts at 1.8s; 2.5s overlay ends at 4.3s!
        assert abs(res_ov.chapters[0].end_s - 4.3) <= 0.05
        assert abs(res_ov.speech_end_s - 4.3) <= 0.05
        # Tail [3.0s, 4.1s] after t2 ends (at 2.8s) contains the non-truncated overlay SFX.
        assert res_ov.buffer.slice_seconds(3.0, 4.1).rms_dbfs > -40.0
        assert math.isfinite(measure_integrated_lufs(res_ov.buffer))
        assert measure_true_peak_dbtp(res_ov.buffer) <= -1.0

    def test_consecutive_overlay_sfx_and_speech_only_ducking(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0)
        t2 = _speech_turn("Ben", duration_s=1.0)
        beep1 = _tone_buf(
            duration_s=0.4, freq_hz=700.0, sample_rate=24000, channels=1, amplitude=0.2
        )
        beep2 = _tone_buf(
            duration_s=0.4, freq_hz=900.0, sample_rate=24000, channels=1, amplitude=0.2
        )
        bg = _tone_buf(duration_s=3.0, freq_hz=150.0, sample_rate=24000, channels=1, amplitude=0.2)

        res = mix_podcast(
            [
                t1,
                SfxAudio(buffer=beep1, gain_db=-6.0, mode="overlay"),
                SfxAudio(buffer=beep2, gain_db=-6.0, mode="overlay"),
                t2,
                PauseItem(duration_s=2.0, line_no=5),
                SfxAudio(buffer=beep1, gain_db=-6.0, mode="overlay"),
                ChapterItem("End", line_no=6),
                t1,
            ],
            background_music=bg,
        )
        assert res.buffer.num_frames > 0
        assert len(res.chapters) == 2
        assert res.chapters[0].title == "Opening"
        assert res.chapters[1].title == "End"
        assert res.true_peak_dbtp <= -1.0

    def test_overlay_sfx_skips_silent_sfx_during_lookahead(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0)
        t2 = _speech_turn("Ben", duration_s=1.0)
        long_boom = _tone_buf(
            duration_s=2.5, freq_hz=120.0, sample_rate=24000, channels=1, amplitude=0.3
        )
        silent_sfx = AudioBuffer.silence(0.5, 24000, channels=1)

        res = mix_podcast(
            [
                t1,
                SfxAudio(buffer=long_boom, gain_db=-6.0, mode="overlay"),
                SfxAudio(buffer=silent_sfx, gain_db=-6.0, mode="insert"),
                t2,
            ],
            config=MixConfig(pause_scale=1.0),
        )
        # Overlay skips silent insert SFX and anchors at t2 start (1.8s), ending at 4.3s.
        assert abs(res.speech_end_s - 4.3) <= 0.05
        assert res.buffer.slice_seconds(3.0, 4.1).rms_dbfs > -40.0


class TestMixPodcastTurnTimings:
    def test_turn_timings_reflect_intro_offset_pauses_sfx_and_error_fallback(self) -> None:
        sr = 24000
        t0 = TurnAudio(
            speaker="Alex",
            buffer=AudioBuffer(
                samples=make_speech_envelope_array(duration_s=1.0, f0_hz=150.0, sample_rate=sr),
                sample_rate=sr,
            ),
            turn_index=0,
            line_no=5,
            text="First turn.",
        )
        err_fallback = TurnAudio(
            speaker="Ben",
            buffer=AudioBuffer.silence(2.0, sr, channels=1),
            is_error_fallback=True,
            turn_index=1,
            line_no=6,
            text="Failed turn.",
        )
        t2 = TurnAudio(
            speaker="Alex",
            buffer=AudioBuffer(
                samples=make_speech_envelope_array(duration_s=1.5, f0_hz=150.0, sample_rate=sr),
                sample_rate=sr,
            ),
            turn_index=2,
            line_no=8,
            text="Third turn after pause and sfx.",
        )
        chime = _tone_buf(duration_s=0.5, freq_hz=660.0, sample_rate=sr, channels=1, amplitude=0.2)
        intro = _tone_buf(duration_s=4.0, freq_hz=220.0, sample_rate=sr, channels=1, amplitude=0.2)

        cfg = MixConfig(
            pause_scale=1.0,
            speaker_pause_s=0.8,
            sfx_gap_s=0.25,
            intro_max_s=4.0,
            intro_overlap_s=1.0,
        )
        res = mix_podcast(
            [
                t0,
                err_fallback,
                PauseItem(duration_s=1.0, line_no=7),
                SfxAudio(buffer=chime, gain_db=-6.0, mode="insert"),
                t2,
            ],
            intro_music=intro,
            config=cfg,
        )

        # Intro is 4.0s with 1.0s overlap => speech starts at 3.0s at auto-promoted mix_sr (44100 Hz).
        mix_sr = res.buffer.sample_rate
        assert mix_sr == 44100
        speech_start_frames = round(res.speech_start_s * mix_sr)
        assert speech_start_frames == 3 * mix_sr

        # Error-fallback turn is excluded from turns, but occupies timeline frames!
        assert len(res.turns) == 2
        first, second = res.turns
        assert first.turn_index == 0
        assert first.line_no == 5
        assert first.speaker == "Alex"
        assert first.text == "First turn."
        assert first.start_frame == speech_start_frames
        assert first.end_frame == speech_start_frames + mix_sr
        assert math.isclose(first.start_s, 3.0, abs_tol=1e-6)
        assert math.isclose(first.end_s, 4.0, abs_tol=1e-6)

        # Timeline after t0 (1.0s):
        # + 0.8s speaker_pause + 2.0s err_fallback + 1.0s @pause + 0.5s insert @sfx + 0.25s sfx_gap
        # => relative start = 5.55s; absolute start = 3.0 + 5.55 = 8.55s
        expected_second_start = speech_start_frames + round(5.55 * mix_sr)
        expected_second_end = expected_second_start + round(1.5 * mix_sr)
        assert second.turn_index == 2
        assert second.line_no == 8
        assert second.text == "Third turn after pause and sfx."
        assert second.start_frame == expected_second_start
        assert second.end_frame == expected_second_end
        assert math.isclose(second.start_s, expected_second_start / mix_sr, abs_tol=1e-6)
        assert math.isclose(second.end_s, expected_second_end / mix_sr, abs_tol=1e-6)
        # Verify active speech audio exists inside the reported frame window.
        assert res.buffer.slice_frames(second.start_frame, second.end_frame).rms_dbfs > -30.0

    def test_turn_timings_default_seq_index_when_turn_index_unset(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.0)
        t2 = _speech_turn("Ben", duration_s=1.0)
        res = mix_podcast([t1, t2], config=MixConfig(pause_scale=1.0))
        assert [t.turn_index for t in res.turns] == [0, 1]
        assert res.turns[0].start_frame == 0
        assert res.turns[1].start_frame > res.turns[0].end_frame


class TestMixQCTelemetryAndSinglePass4x:
    def test_mix_populates_loudness_metrics_limiter_stats_and_speaker_lufs(self) -> None:
        t1 = _speech_turn("Alex", duration_s=1.5, f0_hz=210.0)
        t2 = _speech_turn("Ben", duration_s=1.5, f0_hz=330.0)
        t3 = _speech_turn("Alex", duration_s=1.5, f0_hz=240.0)
        err_fallback = TurnAudio(
            speaker="FallbackOnly",
            buffer=AudioBuffer.silence(2.0, 24000, 1),
            is_error_fallback=True,
        )

        res = mix_podcast([t1, t2, err_fallback, t3], config=MixConfig(pause_scale=1.0))

        assert res.limiter_stats is not None
        assert res.loudness_metrics is not None
        assert res.integrated_lufs == res.loudness_metrics.integrated_lufs
        assert res.true_peak_dbtp == res.limiter_stats.true_peak_dbtp
        assert res.loudness_metrics.true_peak_dbtp == res.limiter_stats.true_peak_dbtp
        assert res.limiter_stats.max_gain_reduction_db >= 0.0
        assert res.limiter_stats.mean_gain_reduction_db >= 0.0
        assert math.isfinite(res.loudness_metrics.loudness_range_lu)
        assert math.isfinite(res.loudness_metrics.crest_factor_db)
        assert res.loudness_metrics.dc_offset < 1e-3

        assert set(res.speaker_lufs.keys()) == {"Alex", "Ben"}
        assert "FallbackOnly" not in res.speaker_lufs
        assert abs(res.speaker_lufs["Alex"] - res.target_lufs) < 1.0
        assert abs(res.speaker_lufs["Ben"] - res.target_lufs) < 1.0

    def test_mix_podcast_no_redundant_4x_true_peak_resample(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import podgen.audio.loudness as loudness_mod
        import podgen.audio.mastering as mastering_mod

        orig_tp = loudness_mod.measure_true_peak_dbtp
        tp_calls = 0

        def _spy_tp(buf: AudioBuffer) -> float:
            nonlocal tp_calls
            tp_calls += 1
            return orig_tp(buf)

        monkeypatch.setattr(loudness_mod, "measure_true_peak_dbtp", _spy_tp)
        monkeypatch.setattr(mastering_mod, "measure_true_peak_dbtp", _spy_tp)

        # Case 1: Normal speech well below -1.0 dBTP ceiling -> 0 calls to measure_true_peak_dbtp!
        clean_turn = _speech_turn("Alex", duration_s=1.5, f0_hz=220.0)
        res_clean = mix_podcast([clean_turn], config=MixConfig(target_lufs=-19.0))
        assert res_clean.limiter_stats is not None
        assert res_clean.loudness_metrics is not None
        assert tp_calls == 0

        # Case 2: Hot target pushing limiter into action -> at most 1 call (inside limiter residual check,
        # NEVER a redundant 3rd 4x resample from mixer.py or measure_ebu_r128_metrics).
        tp_calls = 0
        sr = 24000
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        spiky = (0.2 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32)
        spiky[sr // 2] = 0.99
        spiky[sr // 2 + 1] = -0.99
        hot_turn = TurnAudio(speaker="Alex", buffer=AudioBuffer(samples=spiky, sample_rate=sr))
        res_hot = mix_podcast([hot_turn], config=MixConfig(target_lufs=-10.0, ceiling_dbtp=-3.0))
        assert res_hot.limiter_stats is not None
        assert res_hot.limiter_stats.max_gain_reduction_db > 0.0
        assert res_hot.true_peak_dbtp <= -3.0 + 1e-3
        assert tp_calls <= 1
