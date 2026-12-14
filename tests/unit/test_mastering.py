"""Signal-verified unit tests for src/podgen/audio/mastering.py."""

from __future__ import annotations

import math
import shutil
from pathlib import Path

import numpy as np
import pytest

from podgen.audio.buffer import AudioBuffer
from podgen.audio.io import export_audio, load_audio
from podgen.audio.loudness import measure_integrated_lufs, measure_true_peak_dbtp
from podgen.audio.mastering import (
    align_final_lufs,
    build_atempo_filter_chain,
    compress_dynamic_range,
    compress_speech_bus,
    limit_true_peak,
    master_audio,
    realign_speech_bus_lufs,
    time_stretch,
)
from podgen.exceptions import AudioProcessingError


def _sine_buf(
    *,
    duration_s: float = 2.0,
    freq_hz: float = 440.0,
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


def _dominant_freq(buf: AudioBuffer) -> float:
    x = buf.samples[:, 0].astype(np.float64)
    win = np.hanning(len(x))
    spec = np.abs(np.fft.rfft(x * win))
    freqs = np.fft.rfftfreq(len(x), 1.0 / float(buf.sample_rate))
    return float(freqs[int(np.argmax(spec))])


class TestCompressionAndLufsAlignment:
    def test_compressor_attenuates_loud_burst_and_preserves_quiet_passage(self) -> None:
        quiet = _sine_buf(duration_s=0.6, freq_hz=400.0, amplitude=0.03)  # ~ -30 dBFS peak
        loud = _sine_buf(duration_s=0.6, freq_hz=400.0, amplitude=0.60)  # ~ -4.4 dBFS peak
        combined = AudioBuffer.concat([quiet, loud, quiet])

        compressed = compress_dynamic_range(combined)
        assert compressed.num_frames == combined.num_frames

        q_in = combined.slice_seconds(0.1, 0.5).rms_dbfs
        q_out = compressed.slice_seconds(0.1, 0.5).rms_dbfs
        l_in = combined.slice_seconds(0.75, 1.15).rms_dbfs
        l_out = compressed.slice_seconds(0.75, 1.15).rms_dbfs

        # Quiet section untouched (< 0.2 dB diff); loud burst significantly reduced (> 4 dB).
        assert abs(q_out - q_in) <= 0.2
        assert (l_in - l_out) >= 4.0

        sil = AudioBuffer.silence(0.5, 24000)
        assert compress_dynamic_range(sil) is sil

    def test_compressor_long_buffer_block_envelope_path(self) -> None:
        # > 300,000 frames (13 s @ 24 kHz) exercises block-rate envelope path.
        long_loud = _sine_buf(duration_s=13.0, freq_hz=300.0, sample_rate=24000, amplitude=0.55)
        comp = compress_dynamic_range(long_loud)
        assert comp.num_frames == long_loud.num_frames
        assert comp.rms_dbfs < long_loud.rms_dbfs - 2.0

    def test_stage3_compress_speech_bus_realigns_lufs(self) -> None:
        speech = _sine_buf(
            duration_s=1.5, freq_hz=300.0, sample_rate=24000, channels=2, amplitude=0.5
        )
        bus = compress_speech_bus(speech, target_lufs=-16.0)
        assert abs(measure_integrated_lufs(bus) - (-16.0)) <= 0.2

        # Stage 3b and Stage 5 clamp adjustment to [-12, +12] dB.
        very_quiet = _sine_buf(duration_s=1.0, freq_hz=1000.0, amplitude=0.005)
        realigned = realign_speech_bus_lufs(very_quiet, target_lufs=-16.0)
        assert realigned.peak_dbfs - very_quiet.peak_dbfs <= 12.01

        final_aligned = align_final_lufs(very_quiet, target_lufs=-16.0)
        assert final_aligned.peak_dbfs - very_quiet.peak_dbfs <= 12.01


class TestZeroPhaseTruePeakLimiter:
    def test_limits_spikes_and_intersample_peaks_with_zero_sample_delay(self) -> None:
        sr = 24000
        n = sr  # 1.0 s
        t = np.arange(n, dtype=np.float64) / float(sr)
        sig = 0.2 * np.sin(2.0 * math.pi * 440.0 * t)
        spike_idx = 12000
        sig[spike_idx] = 1.6  # Exceeds -1.0 dBTP heavily
        buf = AudioBuffer(samples=sig.astype(np.float32), sample_rate=sr)

        limited = limit_true_peak(buf, ceiling_dbtp=-1.0)
        assert limited.num_frames == buf.num_frames
        assert measure_true_peak_dbtp(limited) <= -1.0
        # Zero-phase centered lookahead keeps peak exactly at spike_idx (0-sample delay!).
        assert int(np.argmax(np.abs(limited.samples[:, 0]))) == spike_idx

    def test_intersample_overshoot_trimmed_below_ceiling(self) -> None:
        sr = 24000
        idx = np.arange(4800, dtype=np.float64)
        samples = (0.95 / math.cos(math.pi / 4.0)) * np.cos(0.5 * math.pi * idx + math.pi / 4.0)
        buf = AudioBuffer(samples=samples.astype(np.float32), sample_rate=sr)
        assert measure_true_peak_dbtp(buf) > 0.0

        limited = limit_true_peak(buf, ceiling_dbtp=-1.0)
        assert limited.num_frames == buf.num_frames
        assert measure_true_peak_dbtp(limited) <= -1.0

    def test_clean_signal_and_master_audio(self) -> None:
        clean = _sine_buf(duration_s=1.0, freq_hz=440.0, sample_rate=24000, amplitude=0.2)
        assert limit_true_peak(clean, ceiling_dbtp=-1.0) is clean

        mastered = master_audio(clean, target_lufs=-19.0, ceiling_dbtp=-1.0)
        assert abs(measure_integrated_lufs(mastered) - (-19.0)) <= 0.3
        assert measure_true_peak_dbtp(mastered) <= -1.0

        one_frame = AudioBuffer(samples=np.array([[1.2]], dtype=np.float32), sample_rate=24000)
        lim1 = limit_true_peak(one_frame, ceiling_dbtp=-1.0)
        assert lim1.num_frames == 1
        assert measure_true_peak_dbtp(lim1) <= -1.0

    def test_pcm16_export_at_minus_6_lufs_stays_below_minus_1_dbtp(self, tmp_path: Path) -> None:
        sr = 24000
        t = np.arange(sr * 2, dtype=np.float64) / float(sr)
        wave = 0.35 * (
            np.sin(2.0 * math.pi * 150.0 * t)
            + 0.45 * np.sin(2.0 * math.pi * 300.0 * t)
            + 0.2 * np.sin(2.0 * math.pi * 450.0 * t)
        )
        buf = AudioBuffer(samples=wave.astype(np.float32), sample_rate=sr)
        mastered = master_audio(buf, target_lufs=-6.0, ceiling_dbtp=-1.0)
        assert measure_true_peak_dbtp(mastered) <= -1.001

        wav_path = tmp_path / "loud_pcm16.wav"
        export_audio(mastered, wav_path)
        reloaded = load_audio(wav_path)
        assert measure_true_peak_dbtp(reloaded) <= -1.0


class TestTimeStretch:
    def test_build_atempo_filter_chain(self) -> None:
        assert build_atempo_filter_chain(1.0) == "atempo=1.0"
        assert build_atempo_filter_chain(0.25) == "atempo=0.5,atempo=0.5"
        assert build_atempo_filter_chain(3.0) == "atempo=2.0,atempo=1.5"
        assert build_atempo_filter_chain(4.0) == "atempo=2.0,atempo=2.0"

        with pytest.raises(AudioProcessingError):
            build_atempo_filter_chain(0.2)
        with pytest.raises(AudioProcessingError):
            build_atempo_filter_chain(4.5)
        with pytest.raises(AudioProcessingError):
            build_atempo_filter_chain(True)  # type: ignore[arg-type]

    @pytest.mark.parametrize("speed", [0.75, 1.5, 2.0])
    def test_wsola_no_ffmpeg_preserves_pitch_and_duration(
        self, speed: float, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("PATH", "")
        assert shutil.which("ffmpeg") is None

        src = _sine_buf(duration_s=1.6, freq_hz=180.0, sample_rate=24000, channels=2, amplitude=0.4)
        stretched = time_stretch(src, speed, prefer_ffmpeg=True)

        assert stretched.sample_rate == src.sample_rate
        assert stretched.num_channels == 2
        # Stereo dual-mono remains phase-locked across channels.
        assert np.allclose(stretched.samples[:, 0], stretched.samples[:, 1], atol=1e-5)

        expected_dur = src.duration_s / speed
        assert abs(stretched.duration_s - expected_dur) <= 0.10 * expected_dur
        assert abs(_dominant_freq(stretched) - 180.0) <= 0.05 * 180.0

    def test_wsola_handles_identity_silence_and_ultra_short(self) -> None:
        src = _sine_buf(duration_s=0.5, freq_hz=200.0, sample_rate=24000)
        assert time_stretch(src, 1.0) is src

        sil = AudioBuffer.silence(0.8, 24000, channels=2)
        sil_fast = time_stretch(sil, 2.0, prefer_ffmpeg=False)
        assert sil_fast.is_silent
        assert abs(sil_fast.duration_s - 0.4) <= 0.01

        tiny = _sine_buf(duration_s=0.02, freq_hz=200.0, sample_rate=24000)
        tiny_slow = time_stretch(tiny, 0.5, prefer_ffmpeg=False)
        assert abs(tiny_slow.duration_s - 0.04) <= 0.005

    @pytest.mark.ffmpeg
    @pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg binary not on PATH")
    @pytest.mark.parametrize("speed", [0.75, 1.5, 3.0])
    def test_ffmpeg_atempo_preserves_pitch_and_duration(self, speed: float) -> None:
        src = _sine_buf(
            duration_s=1.5, freq_hz=200.0, sample_rate=24000, channels=2, amplitude=0.35
        )
        stretched = time_stretch(src, speed, prefer_ffmpeg=True)

        assert stretched.sample_rate == src.sample_rate
        assert stretched.num_channels == 2
        expected_dur = src.duration_s / speed
        assert abs(stretched.duration_s - expected_dur) <= 0.10 * expected_dur
        assert abs(_dominant_freq(stretched) - 200.0) <= 0.05 * 200.0

    @pytest.mark.parametrize("speed", [0.25, 4.0])
    def test_sub_100ms_clip_never_returns_zero_frames_with_prefer_ffmpeg(
        self, speed: float
    ) -> None:
        short = _sine_buf(duration_s=0.03, freq_hz=200.0, sample_rate=24000, amplitude=0.3)
        stretched = time_stretch(short, speed, prefer_ffmpeg=True)
        assert stretched.num_frames >= 1
        assert stretched.duration_s > 0.0
        assert np.all(np.isfinite(stretched.samples))

    def test_zero_frame_ffmpeg_result_falls_back_to_wsola(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        src = _sine_buf(duration_s=0.2, freq_hz=200.0, sample_rate=24000, amplitude=0.3)
        monkeypatch.setattr(
            shutil, "which", lambda name: "/usr/bin/ffmpeg" if name == "ffmpeg" else None
        )
        monkeypatch.setattr(
            "podgen.audio.mastering._time_stretch_ffmpeg",
            lambda buf, spd, bin_path, timeout_s=120.0: AudioBuffer(
                samples=np.zeros((0, buf.num_channels), dtype=np.float32),
                sample_rate=buf.sample_rate,
            ),
        )
        stretched = time_stretch(src, 2.0, prefer_ffmpeg=True)
        assert stretched.num_frames > 0
        assert abs(stretched.duration_s - 0.1) <= 0.02
