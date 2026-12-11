"""Typed exception hierarchy for PodGen v2.0."""

from __future__ import annotations

from pathlib import Path


class PodgenError(Exception):
    """Base exception for all PodGen errors."""


class ConfigurationError(PodgenError):
    """CLI, configuration, environment, or voice-spec syntax error."""


class ScriptParseError(PodgenError):
    """Line-indexed script parsing or missing-asset error."""

    def __init__(
        self,
        message: str,
        *,
        line: int | None = None,
        path: Path | None = None,
    ) -> None:
        self.message = message
        self.line = line
        self.path = path
        prefix_parts: list[str] = []
        if path is not None:
            prefix_parts.append(str(path))
        if line is not None:
            prefix_parts.append(f"line {line}")
        formatted = f"{': '.join(prefix_parts)}: {message}" if prefix_parts else message
        super().__init__(formatted)


class VoiceValidationError(PodgenError):
    """Closed-vocabulary, cross-field, or profile mismatch voice error."""


class MissingDependencyError(PodgenError):
    """Missing optional runtime dependency (omnivoice, tn, ffmpeg)."""


class TTSSynthesisError(PodgenError):
    """Provider synthesis or OOM failure."""


class AudioProcessingError(PodgenError):
    """Invalid AudioBuffer/audio payload or DSP processing failure."""


class AudioExportError(PodgenError):
    """Audio codec, ffmpeg subprocess, or disk write error."""


class CacheError(PodgenError):
    """Non-fatal cache I/O diagnostic error."""


__all__ = [
    "AudioExportError",
    "AudioProcessingError",
    "CacheError",
    "ConfigurationError",
    "MissingDependencyError",
    "PodgenError",
    "ScriptParseError",
    "TTSSynthesisError",
    "VoiceValidationError",
]
