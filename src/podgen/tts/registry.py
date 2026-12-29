"""Case-insensitive, non-singleton TTS provider registry with entry-point discovery."""

from __future__ import annotations

import importlib.metadata
import logging
from typing import Any, cast

from podgen.exceptions import ConfigurationError
from podgen.tts.base import TTSProvider
from podgen.tts.fake import FakeTTSProvider
from podgen.tts.omnivoice import OmniVoiceProvider
from podgen.tts.openai_compat import OpenAICompatTTSProvider

logger = logging.getLogger("podgen.tts.registry")

ENTRY_POINT_GROUP = "podgen.providers"

_REQUIRED_PROVIDER_ATTRS: tuple[str, ...] = (
    "name",
    "supports_native_speed",
    "sample_rate",
    "is_available",
    "prepare_voice",
    "synthesize",
    "save_voice_handle",
    "list_presets",
    "close",
)


def _normalize_provider_name(name: str) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ConfigurationError(f"Provider name must be a non-empty string, got {name!r}.")
    return name.strip().lower()


def _validate_provider_class(provider_cls: Any, *, source: str) -> type[TTSProvider]:
    if not isinstance(provider_cls, type):
        raise ConfigurationError(
            f"Provider {source!r} must be a class implementing TTSProvider, "
            f"got {type(provider_cls).__name__}."
        )
    missing = [attr for attr in _REQUIRED_PROVIDER_ATTRS if not hasattr(provider_cls, attr)]
    if missing:
        raise ConfigurationError(
            f"Provider class '{provider_cls.__name__}' from {source!r} is missing "
            f"TTSProvider attribute(s): {', '.join(missing)}."
        )
    return cast(type[TTSProvider], provider_cls)


class ProviderRegistry:
    """Non-singleton registry mapping provider names to ``TTSProvider`` classes."""

    def __init__(self, *, load_entry_points: bool = True) -> None:
        self._providers: dict[str, type[TTSProvider]] = {}
        self._pending_entry_points: dict[str, importlib.metadata.EntryPoint] = {}

        self.register("omnivoice", OmniVoiceProvider)
        self.register("fake", FakeTTSProvider)
        self.register("openai", OpenAICompatTTSProvider)
        self.register("openai_compat", OpenAICompatTTSProvider)

        if load_entry_points:
            self._discover_entry_points()

    def _discover_entry_points(self) -> None:
        try:
            eps = importlib.metadata.entry_points(group=ENTRY_POINT_GROUP)
        except Exception as exc:
            logger.warning("Failed to query '%s' entry points: %s", ENTRY_POINT_GROUP, exc)
            return

        for ep in eps:
            raw_name = getattr(ep, "name", "")
            if not isinstance(raw_name, str) or not raw_name.strip():
                continue
            norm = raw_name.strip().lower()
            if norm not in self._providers and norm not in self._pending_entry_points:
                self._pending_entry_points[norm] = ep

    def _load_entry_point(self, norm_name: str) -> None:
        ep = self._pending_entry_points.pop(norm_name, None)
        if ep is None:
            return
        try:
            loaded = ep.load()
            provider_cls = _validate_provider_class(loaded, source=f"entry point {norm_name!r}")
            self._providers[norm_name] = provider_cls
        except Exception as exc:
            logger.warning(
                "Skipping broken TTS provider entry point '%s': %s",
                norm_name,
                exc,
            )

    def _load_all_pending_entry_points(self) -> None:
        for norm_name in list(self._pending_entry_points.keys()):
            self._load_entry_point(norm_name)

    def register(self, name: str, provider_cls: type[TTSProvider]) -> None:
        """Register a ``TTSProvider`` class under a normalized lowercase ``name``."""
        norm = _normalize_provider_name(name)
        validated = _validate_provider_class(provider_cls, source=norm)
        self._pending_entry_points.pop(norm, None)
        self._providers[norm] = validated

    def get(self, name: str) -> type[TTSProvider]:
        """Resolve a registered provider class case-insensitively without instantiating it."""
        norm = _normalize_provider_name(name)
        if norm in self._pending_entry_points:
            self._load_entry_point(norm)
        if norm not in self._providers:
            self._load_all_pending_entry_points()
            available = ", ".join(sorted(self._providers.keys()))
            raise ConfigurationError(
                f"Unknown TTS provider {name!r}. Available providers: {available}."
            )
        return self._providers[norm]

    def list_names(self) -> list[str]:
        """Return sorted registered provider names."""
        self._load_all_pending_entry_points()
        return sorted(self._providers.keys())

    def available_providers(self) -> dict[str, bool]:
        """Probe provider availability via ``cls.is_available()`` without instantiation."""
        self._load_all_pending_entry_points()
        result: dict[str, bool] = {}
        for name, provider_cls in sorted(self._providers.items()):
            try:
                result[name] = bool(provider_cls.is_available())
            except Exception as exc:
                logger.warning("Availability probe failed for provider '%s': %s", name, exc)
                result[name] = False
        return result

    def create(self, name: str, **kwargs: Any) -> TTSProvider:
        """Instantiate and return a fresh provider instance (caller owns ``close()``)."""
        provider_cls = self.get(name)
        return provider_cls(**kwargs)


__all__ = ["ENTRY_POINT_GROUP", "ProviderRegistry"]
