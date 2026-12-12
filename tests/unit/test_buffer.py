"""Unit tests for src/podgen/audio/buffer.py."""

from __future__ import annotations

import math

import numpy as np
import pytest

from podgen.audio.buffer import AudioBuffer, resolve_mix_geometry
from podgen.exceptions import AudioProcessingError
from podgen.models import SynthesizedAudio


def _sine_buf(
    *,
    duration_s: float = 1.0,
    freq_hz: float = 440.0,
    sample_rate: int = 24000,
    channels: int = 1,
    amplitude: float = 0.5,
) -> AudioBuffer:
    n = round(duration_s * sample_rate)
    t = np.arange(n, dtype=np.float64) / float(sample_rate)
    mono = (amplitude * np.sin(2.0 * math.pi * freq_hz * t)).astype(np.float32)
    if channels == 1:
        return AudioBuffer(samples=mono, sample_rate=sample_rate)
    return AudioBuffer(samples=np.tile(mono[:, np.newaxis], (1, channels)), sample_rate=sample_rate)


class TestAudioBufferConstructionAndImmutability:
    def test_1d_and_2d_coercion_copy_and_readonly(self) -> None:
        raw_1d = np.array([0.1, -0.2, 0.3], dtype=np.float64)
        buf = AudioBuffer(samples=raw_1d, sample_rate=24000)

        assert buf.samples.shape == (3, 1)
        assert buf.samples.dtype == np.float32
        assert buf.samples.flags["C_CONTIGUOUS"]
        assert buf.samples.flags["WRITEABLE"] is False
        assert buf.num_frames == 3
        assert buf.num_channels == 1
        assert math.isclose(buf.duration_s, 3 / 24000, rel_tol=1e-9)

        # Mutating original input array must not affect AudioBuffer.
        raw_1d[0] = 0.99
        assert math.isclose(float(buf.samples[0, 0]), 0.1, abs_tol=1e-6)

        with pytest.raises(ValueError):
            buf.samples[0, 0] = 0.5

        with pytest.raises(AttributeError):
            buf.sample_rate = 48000  # type: ignore[misc]

    def test_equality_and_unhashable(self) -> None:
        a = _sine_buf(duration_s=0.1, amplitude=0.25)
        b = _sine_buf(duration_s=0.1, amplitude=0.25)
        c = _sine_buf(duration_s=0.1, amplitude=0.35)
        d = _sine_buf(duration_s=0.1, sample_rate=48000, amplitude=0.25)

        assert a == b
        assert a != c
        assert a != d
        assert (a == "not-a-buffer") is False

        with pytest.raises(TypeError):
            hash(a)

    @pytest.mark.parametrize("bad_sr", [0, -1, -24000, True, False, 24000.0, "24000"])
    def test_rejects_invalid_or_bool_sample_rate(self, bad_sr: object) -> None:
        arr = np.zeros((10, 1), dtype=np.float32)
        with pytest.raises(AudioProcessingError):
            AudioBuffer(samples=arr, sample_rate=bad_sr)  # type: ignore[arg-type]

    @pytest.mark.parametrize(
        "bad_samples",
        [
            [0.1, 0.2],
            np.array([True, False]),
            np.array([1 + 2j, 3 + 4j]),
            np.array(0.5, dtype=np.float32),
            np.zeros((2, 2, 2), dtype=np.float32),
            np.zeros((10, 3), dtype=np.float32),
            np.array([0.0, float("nan")], dtype=np.float32),
            np.array([0.0, float("inf")], dtype=np.float32),
            np.array([0.0, float("-inf")], dtype=np.float32),
        ],
    )
    def test_rejects_invalid_samples(self, bad_samples: object) -> None:
        with pytest.raises(AudioProcessingError):
            AudioBuffer(samples=bad_samples, sample_rate=24000)  # type: ignore[arg-type]


class TestAudioBufferOperations:
    def test_properties_and_silence_factory(self) -> None:
        empty = AudioBuffer.silence(0.0, 24000, channels=1)
        assert empty.num_frames == 0
        assert empty.peak_linear == 0.0
        assert empty.peak_dbfs == -math.inf
        assert empty.rms_linear == 0.0
        assert empty.rms_dbfs == -math.inf
        assert empty.is_silent is True

        near_zero = AudioBuffer(
            samples=np.full((100, 1), 1e-8, dtype=np.float32), sample_rate=24000
        )
        assert near_zero.is_silent is True

        sil = AudioBuffer.silence(0.25, 24000, channels=2)
        assert sil.num_frames == 6000
        assert sil.num_channels == 2
        assert sil.is_silent is True

        with pytest.raises(AudioProcessingError):
            AudioBuffer.silence(True, 24000)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            AudioBuffer.silence(0.1, 24000, channels=True)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            AudioBuffer.silence(-0.1, 24000)

    def test_from_synthesized_and_concat(self) -> None:
        synth = SynthesizedAudio(samples=np.full((120,), 0.2, dtype=np.float32), sample_rate=24000)
        b1 = AudioBuffer.from_synthesized(synth)
        b2 = AudioBuffer(samples=np.full((80, 1), -0.2, dtype=np.float32), sample_rate=24000)
        joined = AudioBuffer.concat([b1, b2])

        assert joined.num_frames == 200
        assert joined.num_channels == 1
        assert math.isclose(float(joined.samples[0, 0]), 0.2, abs_tol=1e-6)
        assert math.isclose(float(joined.samples[150, 0]), -0.2, abs_tol=1e-6)

        with pytest.raises(AudioProcessingError):
            AudioBuffer.from_synthesized("bad")  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            AudioBuffer.concat([])
        with pytest.raises(AudioProcessingError):
            AudioBuffer.concat([b1, b1.to_stereo()])
        with pytest.raises(AudioProcessingError):
            AudioBuffer.concat([b1, b1.resample(48000)])

    def test_resample_preserves_duration_and_frequency(self) -> None:
        src = _sine_buf(duration_s=1.0, freq_hz=440.0, sample_rate=24000, channels=1, amplitude=0.4)
        assert src.resample(24000) is src

        up48 = src.resample(48000)
        assert up48.sample_rate == 48000
        assert up48.num_frames == 48000
        assert up48.num_channels == 1

        up44 = src.resample(44100)
        assert up44.sample_rate == 44100
        assert up44.num_frames == 44100

        # Check dominant frequency stays at 440 Hz after rational resampling.
        spec = np.abs(np.fft.rfft(up44.samples[:, 0]))
        freqs = np.fft.rfftfreq(up44.num_frames, 1.0 / 44100)
        peak_freq = float(freqs[int(np.argmax(spec))])
        assert abs(peak_freq - 440.0) <= 2.0

        empty_res = AudioBuffer.silence(0.0, 24000, 2).resample(48000)
        assert empty_res.num_frames == 0
        assert empty_res.sample_rate == 48000
        assert empty_res.num_channels == 2

        with pytest.raises(AudioProcessingError):
            src.resample(True)  # type: ignore[arg-type]

    def test_channel_conversions_and_gain(self) -> None:
        mono = AudioBuffer(samples=np.array([[0.2], [0.4]], dtype=np.float32), sample_rate=24000)
        stereo = mono.to_stereo()
        assert stereo.num_channels == 2
        assert np.allclose(stereo.samples[:, 0], mono.samples[:, 0])
        assert np.allclose(stereo.samples[:, 1], mono.samples[:, 0])
        assert stereo.match_channels(1) == mono
        assert mono.match_channels(2) == stereo

        lr = AudioBuffer(
            samples=np.array([[0.6, 0.2], [0.4, 0.0]], dtype=np.float32),
            sample_rate=24000,
        )
        down = lr.to_mono()
        assert np.allclose(down.samples[:, 0], [0.4, 0.2], atol=1e-6)

        boosted = mono.apply_gain_db(6.0205999)
        assert np.allclose(boosted.samples, mono.samples * 2.0, atol=1e-4)
        assert mono.apply_gain_db(0.0) is mono

        with pytest.raises(AudioProcessingError):
            mono.apply_gain_db(True)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            mono.match_channels(3)

    @pytest.mark.parametrize("curve", ["linear", "cosine"])
    def test_fade_in_out_and_short_edge_cases(self, curve: str) -> None:
        ones = AudioBuffer(samples=np.ones((2400, 1), dtype=np.float32), sample_rate=24000)
        fin = ones.fade_in(0.05, curve=curve)  # type: ignore[arg-type]
        fout = ones.fade_out(0.05, curve=curve)  # type: ignore[arg-type]

        assert fin.samples[0, 0] == 0.0
        assert math.isclose(float(fin.samples[1199, 0]), 1.0, abs_tol=1e-5)
        assert math.isclose(float(fin.samples[2000, 0]), 1.0, abs_tol=1e-5)
        assert math.isclose(float(fout.samples[-1, 0]), 0.0, abs_tol=1e-5)
        assert math.isclose(float(fout.samples[0, 0]), 1.0, abs_tol=1e-5)

        # 0-ms, 0-frame, and 1-frame safety.
        assert ones.fade_in(0.0, curve=curve) is ones  # type: ignore[arg-type]
        assert ones.fade_out(0.0, curve=curve) is ones  # type: ignore[arg-type]
        empty = AudioBuffer.silence(0.0, 24000)
        assert empty.fade_in(0.5, curve=curve).num_frames == 0  # type: ignore[arg-type]
        one_frame = AudioBuffer(samples=np.array([[0.5]], dtype=np.float32), sample_rate=24000)
        assert one_frame.fade_in(0.5, curve=curve).num_frames == 1  # type: ignore[arg-type]
        assert one_frame.fade_out(0.5, curve=curve).num_frames == 1  # type: ignore[arg-type]

        with pytest.raises(AudioProcessingError):
            ones.fade_in(0.1, curve="exp")  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            ones.fade_in(False)  # type: ignore[arg-type]

    def test_slicing_aliases_clamping_and_validation(self) -> None:
        buf = AudioBuffer(samples=np.arange(100, dtype=np.float32), sample_rate=100)
        s1 = buf.slice_frames(10, 50)
        s2 = buf.slice_samples(10, 50)
        s3 = buf.slice_seconds(0.10, 0.50)
        assert s1 == s2 == s3
        assert s1.num_frames == 40
        assert float(s1.samples[0, 0]) == 10.0

        # Upper bound clamps cleanly for float EOF rounding.
        clamped = buf.slice_frames(80, 150)
        assert clamped.num_frames == 20
        beyond = buf.slice_seconds(1.5, 2.0)
        assert beyond.num_frames == 0
        to_end = buf.slice_frames(90)
        assert to_end.num_frames == 10

        with pytest.raises(AudioProcessingError):
            buf.slice_frames(-1, 10)
        with pytest.raises(AudioProcessingError):
            buf.slice_frames(20, 10)
        with pytest.raises(AudioProcessingError):
            buf.slice_seconds(0.5, 0.2)
        with pytest.raises(AudioProcessingError):
            buf.slice_samples(True, 5)  # type: ignore[arg-type]


class TestResolveMixGeometry:
    def test_auto_policy_and_empty_silent_asset_ignoring(self) -> None:
        speech = [_sine_buf(duration_s=0.5, sample_rate=24000, channels=1)]
        assert resolve_mix_geometry(speech_buffers=speech) == (24000, 1)

        # Empty or pure-silence assets must be ignored -> stay speech-only 24 kHz mono.
        empty_asset = AudioBuffer.silence(0.0, 48000, channels=2)
        silent_asset = AudioBuffer.silence(1.0, 48000, channels=2)
        assert resolve_mix_geometry(
            speech_buffers=speech,
            assets=[None, empty_asset, silent_asset],
        ) == (24000, 1)

        # Active 44.1 kHz stereo asset -> (44100, 2).
        asset_44k = _sine_buf(duration_s=0.5, sample_rate=44100, channels=2)
        assert resolve_mix_geometry(speech_buffers=speech, assets=[asset_44k]) == (44100, 2)

        # Active 48 kHz mono asset -> (48000, 1); adding stereo asset -> (48000, 2).
        asset_48k_mono = _sine_buf(duration_s=0.5, sample_rate=48000, channels=1)
        assert resolve_mix_geometry(speech_buffers=speech, assets=[asset_48k_mono]) == (48000, 1)
        assert resolve_mix_geometry(
            speech_buffers=speech,
            assets=[asset_44k, asset_48k_mono],
        ) == (48000, 2)

    def test_explicit_overrides_and_validation(self) -> None:
        assert resolve_mix_geometry(sample_rate="48000", channels="stereo") == (48000, 2)
        assert resolve_mix_geometry(sample_rate=44100, channels=1) == (44100, 1)

        with pytest.raises(AudioProcessingError):
            resolve_mix_geometry(sample_rate=True)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            resolve_mix_geometry(channels=False)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            resolve_mix_geometry(sample_rate=22050)  # type: ignore[arg-type]
        with pytest.raises(AudioProcessingError):
            resolve_mix_geometry(channels="quad")  # type: ignore[arg-type]
