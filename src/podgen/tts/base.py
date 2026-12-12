"""Abstract TTS provider protocol for PodGen v2.0."""

from __future__ import annotations

from pathlib import Path
from typing import Protocol, runtime_checkable

import numpy as np
from numpy.typing import NDArray

from podgen.models import (
    SynthesisRequest,
    SynthesizedAudio,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)


@runtime_checkable
class TTSProvider(Protocol):
    """Protocol implemented by all built-in and plugin PodGen TTS providers."""

    @property
    def name(self) -> str:
        """Canonical lowercase provider identifier (e.g. ``'omnivoice'``, ``'fake'``)."""
        ...

    @property
    def supports_native_speed(self) -> bool:
        """True if the provider handles ``SynthesisRequest.speed`` natively."""
        ...

    @property
    def sample_rate(self) -> int:
        """Native output sample rate in Hz (e.g. ``24000``)."""
        ...

    @classmethod
    def is_available(cls) -> bool:
        """Return True if runtime dependencies are importable (without loading models)."""
        ...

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
        """Prepare or lock a speaker voice handle prior to turn synthesis."""
        ...

    def synthesize(
        self,
        request: SynthesisRequest,
        voice_handle: VoiceHandle | None = None,
    ) -> SynthesizedAudio:
        """Synthesize a single turn into raw mono float32 audio."""
        ...

    def save_voice_handle(self, handle: VoiceHandle, path: Path) -> None:
        """Persist a prepared voice handle to disk."""
        ...

    def list_presets(self) -> dict[str, VoicePreset]:
        """Return built-in or provider-supported voice presets."""
        ...

    def close(self) -> None:
        """Release model weights, GPU/accelerator caches, and owned resources."""
        ...


__all__ = ["TTSProvider"]
