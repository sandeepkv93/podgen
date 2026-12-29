"""Unit tests for ProviderRegistry case-insensitivity, non-singleton, and entry points."""

from __future__ import annotations

import importlib.metadata
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from numpy.typing import NDArray

from podgen.exceptions import ConfigurationError
from podgen.models import SynthesisRequest, SynthesizedAudio, VoiceHandle, VoicePreset, VoiceProfile
from podgen.tts.fake import FakeTTSProvider
from podgen.tts.omnivoice import OmniVoiceProvider
from podgen.tts.registry import ENTRY_POINT_GROUP, ProviderRegistry


class _CustomPluginProvider:
    instantiated_count = 0

    def __init__(self, **_: Any) -> None:
        type(self).instantiated_count += 1

    @property
    def name(self) -> str:
        return "custom"

    @property
    def supports_native_speed(self) -> bool:
        return False

    @property
    def sample_rate(self) -> int:
        return 24000

    @classmethod
    def is_available(cls) -> bool:
        return True

    def prepare_voice(
        self,
        speaker: str,
        profile: VoiceProfile,
        *,
        anchor_text: str | None = None,
        anchor_language: str | None = None,
        anchor_seed: int | None = None,
        cached_prompt_path: Path | None = None,
        cached_anchor_audio: tuple[NDArray[np.float32], int] | None = None,
    ) -> VoiceHandle:
        return VoiceHandle(
            speaker=speaker, provider_name="custom", prompt_key="k", mode=profile.mode, payload={}
        )

    def synthesize(
        self, request: SynthesisRequest, voice_handle: VoiceHandle | None = None
    ) -> SynthesizedAudio:
        return SynthesizedAudio(samples=np.zeros(2400, dtype=np.float32), sample_rate=24000)

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        path.write_text("custom", encoding="utf-8")

    def list_presets(self) -> dict[str, VoicePreset]:
        return {}

    def close(self) -> None:
        return None


def test_registry_builtins_case_insensitive_and_non_singleton() -> None:
    reg = ProviderRegistry(load_entry_points=False)
    assert reg.list_names() == ["fake", "omnivoice", "openai", "openai_compat"]
    assert reg.get("FAKE") is FakeTTSProvider
    assert reg.get("  OmniVoice ") is OmniVoiceProvider

    p1 = reg.create("Fake")
    p2 = reg.create("fake")
    assert isinstance(p1, FakeTTSProvider)
    assert isinstance(p2, FakeTTSProvider)
    assert p1 is not p2

    with pytest.raises(ConfigurationError, match="Unknown TTS provider"):
        reg.get("nonexistent")

    with pytest.raises(ConfigurationError, match="non-empty"):
        reg.get("   ")


def test_registry_entry_points_lazy_and_no_instantiation_on_probe(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _CustomPluginProvider.instantiated_count = 0

    class _FakeEP:
        def __init__(self, name: str, loader: Any) -> None:
            self.name = name
            self._loader = loader

        def load(self) -> Any:
            return self._loader()

    def fake_entry_points(*, group: str = "") -> list[_FakeEP]:
        if group == ENTRY_POINT_GROUP:
            return [
                _FakeEP("CustomPlugin", lambda: _CustomPluginProvider),
                _FakeEP("BrokenPlugin", lambda: (_ for _ in ()).throw(ImportError("missing dep"))),
            ]
        return []

    monkeypatch.setattr(importlib.metadata, "entry_points", fake_entry_points)
    reg = ProviderRegistry(load_entry_points=True)

    avail = reg.available_providers()
    assert avail["fake"] is True
    assert avail["customplugin"] is True
    assert "brokenplugin" not in avail
    # Probing availability NEVER instantiates the provider
    assert _CustomPluginProvider.instantiated_count == 0

    instance = reg.create("CUSTOMPLUGIN")
    assert isinstance(instance, _CustomPluginProvider)
    assert _CustomPluginProvider.instantiated_count == 1
