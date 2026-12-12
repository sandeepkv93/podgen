"""Unit tests for deterministic formant-modulated FakeTTSProvider."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from podgen.audio.buffer import AudioBuffer
from podgen.exceptions import VoiceValidationError
from podgen.models import SynthesisRequest, VoiceProfile
from podgen.tts.base import TTSProvider
from podgen.tts.fake import FakeTTSProvider


def _estimate_fft_f0(samples: np.ndarray, sr: int) -> float:
    x = samples.astype(np.float64) * np.hanning(len(samples))
    spec = np.abs(np.fft.rfft(x))
    freqs = np.fft.rfftfreq(len(x), d=1.0 / sr)
    mask = (freqs >= 90.0) & (freqs <= 300.0)
    idx = int(np.argmax(spec[mask]))
    return float(freqs[mask][idx])


def test_fake_provider_protocol_and_presets() -> None:
    provider = FakeTTSProvider()
    assert isinstance(provider, TTSProvider)
    assert provider.name == "fake"
    assert provider.supports_native_speed is True
    assert provider.sample_rate == 24000
    assert FakeTTSProvider.is_available() is True
    assert len(provider.list_presets()) == 17


def test_fake_provider_deterministic_formant_audio_and_speed_pitch_preservation() -> None:
    provider = FakeTTSProvider()
    alex_profile = VoiceProfile(mode="design", preset="host_male")
    ben_profile = VoiceProfile(mode="design", preset="cohost_female")

    alex_handle = provider.prepare_voice(
        "Alex",
        alex_profile,
        anchor_text="Welcome back everyone to today's conversation on clear sound.",
    )
    ben_handle = provider.prepare_voice("Ben", ben_profile)

    assert "Alex" in provider.locked_speakers
    assert isinstance(alex_handle.anchor_audio, AudioBuffer)
    assert len(provider.prepare_voice_calls) == 2

    text = "One two three four five six seven eight nine ten."
    s1 = provider.synthesize(
        SynthesisRequest(text=text, speaker="Alex", profile=alex_profile), alex_handle
    )
    s2 = provider.synthesize(
        SynthesisRequest(text=text, speaker="Alex", profile=alex_profile), alex_handle
    )
    assert np.array_equal(s1.samples, s2.samples)
    assert s1.sample_rate == 24000
    assert s1.samples.dtype == np.float32

    rms_db = 20.0 * float(np.log10(np.sqrt(np.mean(s1.samples.astype(np.float64) ** 2))))
    assert -21.5 <= rms_db <= -18.5

    f0_alex = _estimate_fft_f0(s1.samples, s1.sample_rate)
    s_ben = provider.synthesize(
        SynthesisRequest(text=text, speaker="Ben", profile=ben_profile), ben_handle
    )
    f0_ben = _estimate_fft_f0(s_ben.samples, s_ben.sample_rate)
    assert 110.0 <= f0_alex <= 260.0
    assert 110.0 <= f0_ben <= 260.0
    assert abs(f0_alex - f0_ben) > 1.0

    # Speed scales duration inversely while preserving f0 pitch within 5%
    s_fast = provider.synthesize(
        SynthesisRequest(text=text, speaker="Alex", profile=alex_profile, speed=1.6),
        alex_handle,
    )
    ratio = len(s1.samples) / float(len(s_fast.samples))
    assert abs(ratio - 1.6) < 0.08
    f0_fast = _estimate_fft_f0(s_fast.samples, s_fast.sample_rate)
    assert abs(f0_fast - f0_alex) / f0_alex <= 0.05


def test_fake_provider_clone_and_json_profile_roundtrip_and_rejections(tmp_path: Path) -> None:
    provider = FakeTTSProvider()

    # Valid clone WAV
    ref_wav = tmp_path / "ref.wav"
    t = np.arange(24000 * 2, dtype=np.float64) / 24000.0
    sf.write(str(ref_wav), (0.2 * np.sin(2.0 * np.pi * 165.0 * t)).astype(np.float32), 24000)
    clone_handle = provider.prepare_voice("Alex", VoiceProfile(mode="clone", ref_audio=ref_wav))
    assert clone_handle.mode == "clone"

    # Silent clone WAV rejected
    silent_wav = tmp_path / "silent.wav"
    sf.write(str(silent_wav), np.zeros(24000, dtype=np.float32), 24000)
    with pytest.raises(VoiceValidationError, match="silent"):
        provider.prepare_voice("Alex", VoiceProfile(mode="clone", ref_audio=silent_wav))

    # Save & reload JSON .pt profile
    pt_path = tmp_path / "alex.pt"
    design_handle = provider.prepare_voice(
        "Alex", VoiceProfile(mode="design", instruct="male, elderly, low pitch")
    )
    provider.save_voice_handle(design_handle, pt_path)
    data = json.loads(pt_path.read_text(encoding="utf-8"))
    assert data["podgen_fake_voice_profile"] == 1

    reloaded = provider.prepare_voice("Alex", VoiceProfile(mode="profile", profile_path=pt_path))
    assert reloaded.payload["f0_hz"] == design_handle.payload["f0_hz"]

    # Binary .pt / invalid JSON rejected cleanly
    bin_pt = tmp_path / "real_torch.pt"
    bin_pt.write_bytes(b"\x80\x02PK\x03\x04binary_torch_pickle")
    with pytest.raises(VoiceValidationError, match="FakeTTSProvider JSON"):
        provider.prepare_voice("Alex", VoiceProfile(mode="profile", profile_path=bin_pt))

    # Invalid closed-vocab instruct rejected
    with pytest.raises(VoiceValidationError):
        provider.prepare_voice("Alex", VoiceProfile(mode="design", instruct="warm"))
