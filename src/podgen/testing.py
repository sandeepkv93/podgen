"""Public TTS provider contract test harness for PodGen plugin authors."""

from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np

from podgen.models import (
    SynthesisRequest,
    SynthesizedAudio,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)
from podgen.tts.base import ProviderCapabilities, TTSProvider, get_provider_capabilities


def _select_contract_profile(
    caps: ProviderCapabilities,
    presets: dict[str, VoicePreset],
) -> VoiceProfile:
    """Pick a valid VoiceProfile supported by the provider's declared capabilities."""
    if "auto" in caps.supported_modes:
        return VoiceProfile(mode="auto")
    if "design" in caps.supported_modes and presets:
        first_preset = sorted(presets)[0]
        return VoiceProfile(mode="design", preset=first_preset)
    if "voice" in caps.supported_modes:
        return VoiceProfile(mode="voice", voice_id="default")
    if "design" in caps.supported_modes:
        return VoiceProfile(mode="design", instruct="male, middle-aged, moderate pitch")
    raise AssertionError(
        f"Provider supported_modes {sorted(caps.supported_modes)!r} does not include any "
        "synthesizable contract mode ('auto', 'design', or 'voice')."
    )


def assert_provider_contract(
    provider: TTSProvider,
    *,
    tmp_path: Path | None = None,
) -> None:
    """Verify that ``provider`` complies with the PodGen ``TTSProvider`` contract.

    Checks protocol conformance, metadata properties, capability declarations,
    preset definitions, ``prepare_voice()``, ``synthesize()`` returning finite
    float32 mono audio, ``save_voice_handle()`` (when ``supports_voice_profiles``
    is True), and ``close()``.
    """
    closed = False
    try:
        assert isinstance(provider, TTSProvider), (
            f"Provider {type(provider).__name__} does not satisfy the TTSProvider protocol."
        )

        name = provider.name
        assert isinstance(name, str) and name.strip(), (
            f"provider.name must be a non-empty string, got {name!r}."
        )
        assert name == name.strip().lower(), (
            f"provider.name must be normalized lowercase, got {name!r}."
        )

        assert isinstance(provider.supports_native_speed, bool), (
            f"provider.supports_native_speed must be bool, got {provider.supports_native_speed!r}."
        )

        sr = provider.sample_rate
        assert isinstance(sr, int) and not isinstance(sr, bool) and sr > 0, (
            f"provider.sample_rate must be a positive int, got {sr!r}."
        )

        avail = type(provider).is_available()
        assert isinstance(avail, bool), (
            f"type(provider).is_available() must return bool, got {avail!r}."
        )

        caps = get_provider_capabilities(provider)
        assert isinstance(caps, ProviderCapabilities), (
            f"get_provider_capabilities() must return ProviderCapabilities, got {type(caps).__name__}."
        )
        assert isinstance(caps.commercial_safe, bool)
        assert isinstance(caps.license_spdx, str) and caps.license_spdx.strip()
        assert isinstance(caps.supported_modes, frozenset) and len(caps.supported_modes) > 0
        assert isinstance(caps.prompt_extension, str) and caps.prompt_extension.startswith(".")

        presets = provider.list_presets()
        assert isinstance(presets, dict), (
            f"provider.list_presets() must return dict[str, VoicePreset], got {type(presets).__name__}."
        )
        for preset_key, preset in presets.items():
            assert isinstance(preset_key, str) and preset_key.strip(), (
                f"Preset key must be a non-empty string, got {preset_key!r}."
            )
            assert isinstance(preset, VoicePreset), (
                f"Preset {preset_key!r} must be a VoicePreset, got {type(preset).__name__}."
            )
            assert preset.name == preset_key, (
                f"Preset key {preset_key!r} does not match preset.name {preset.name!r}."
            )

        profile = _select_contract_profile(caps, presets)
        speaker = "ContractSpeaker"
        anchor_text = "Hello world, this is a provider contract check."

        handle = provider.prepare_voice(
            speaker,
            profile,
            anchor_text=anchor_text,
            anchor_language="en",
            anchor_seed=42,
        )
        assert isinstance(handle, VoiceHandle), (
            f"prepare_voice() must return VoiceHandle, got {type(handle).__name__}."
        )
        assert handle.speaker == speaker
        assert handle.provider_name == name
        assert handle.mode == profile.mode

        req = SynthesisRequest(
            text="Hello world, verifying PodGen TTS provider contract compliance.",
            speaker=speaker,
            profile=profile,
            language="en",
            speed=1.0,
            seed=42,
        )
        synth = provider.synthesize(req, handle)
        assert isinstance(synth, SynthesizedAudio), (
            f"synthesize() must return SynthesizedAudio, got {type(synth).__name__}."
        )
        assert isinstance(synth.sample_rate, int) and not isinstance(synth.sample_rate, bool)
        assert synth.sample_rate > 0
        assert isinstance(synth.samples, np.ndarray)
        assert synth.samples.dtype == np.float32
        assert synth.samples.ndim == 1 or (synth.samples.ndim == 2 and synth.samples.shape[1] == 1)
        assert synth.samples.size > 0
        assert bool(np.all(np.isfinite(synth.samples)))

        if caps.supports_voice_profiles and handle.payload is not None:
            if tmp_path is not None:
                out_file = Path(tmp_path) / f"contract_voice{caps.prompt_extension}"
                provider.save_voice_handle(handle, out_file)
                assert out_file.is_file() and out_file.stat().st_size > 0, (
                    f"save_voice_handle() did not write a non-empty file to {out_file}."
                )
            else:
                with tempfile.TemporaryDirectory() as tmp_dir:
                    out_file = Path(tmp_dir) / f"contract_voice{caps.prompt_extension}"
                    provider.save_voice_handle(handle, out_file)
                    assert out_file.is_file() and out_file.stat().st_size > 0, (
                        f"save_voice_handle() did not write a non-empty file to {out_file}."
                    )

        provider.close()
        closed = True
    finally:
        if not closed:
            provider.close()


__all__ = ["assert_provider_contract"]
