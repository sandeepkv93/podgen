"""Core immutable data models and type aliases for PodGen v2.0."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, TypeGuard

import numpy as np
from numpy.typing import NDArray

from podgen.exceptions import (
    AudioProcessingError,
    ConfigurationError,
    ScriptParseError,
    VoiceValidationError,
)
from podgen.lexicon import normalize_lexicon

if TYPE_CHECKING:
    from podgen.audio.qc import AudioQCReport

VoiceMode = Literal["design", "clone", "profile", "auto", "voice"]
OnErrorPolicy = Literal["fail", "skip", "silence"]
SfxMode = Literal["insert", "overlay"]
SampleRateOption = Literal["auto", "24000", "44100", "48000"]
ChannelsOption = Literal["auto", "mono", "stereo"]

_VALID_VOICE_MODES: frozenset[str] = frozenset({"design", "clone", "profile", "auto", "voice"})
_VALID_PRESET_CATEGORIES: frozenset[str] = frozenset({"en", "neutral", "specialty"})
_VALID_SFX_MODES: frozenset[str] = frozenset({"insert", "overlay"})
_VALID_SEVERITIES: frozenset[str] = frozenset({"error", "warning", "info"})


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_finite_bounds(
    value: object,
    *,
    name: str,
    low: float,
    high: float,
    strict_low: bool = False,
    exc_cls: type[Exception],
    line: int | None = None,
) -> None:
    if not _is_real_number(value) or not math.isfinite(float(value)):
        msg = f"{name} must be a finite number, got {value!r}."
        if exc_cls is ScriptParseError:
            raise ScriptParseError(msg, line=line)
        raise exc_cls(msg)
    numeric = float(value)
    too_low = numeric <= low if strict_low else numeric < low
    if too_low or numeric > high:
        op = f"({low}, {high}]" if strict_low else f"[{low}, {high}]"
        msg = f"{name} must be in {op}, got {value!r}."
        if exc_cls is ScriptParseError:
            raise ScriptParseError(msg, line=line)
        raise exc_cls(msg)


@dataclass(frozen=True)
class VoicePreset:
    """Built-in closed-vocabulary voice design preset."""

    name: str
    instruct: str
    category: Literal["en", "neutral", "specialty"]
    description: str

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise VoiceValidationError("VoicePreset 'name' must be a non-empty string.")
        if not isinstance(self.instruct, str) or not self.instruct.strip():
            raise VoiceValidationError("VoicePreset 'instruct' must be a non-empty string.")
        if self.category not in _VALID_PRESET_CATEGORIES:
            raise VoiceValidationError(
                f"VoicePreset 'category' must be one of {sorted(_VALID_PRESET_CATEGORIES)}, "
                f"got {self.category!r}."
            )
        if not isinstance(self.description, str):
            raise VoiceValidationError("VoicePreset 'description' must be a string.")


@dataclass(frozen=True)
class VoiceProfile:
    """Unified per-speaker voice specification with pure structural cross-field validation."""

    mode: VoiceMode = "design"
    instruct: str | None = None
    ref_audio: Path | None = None
    ref_text: str | None = None
    profile_path: Path | None = None
    preset: str | None = None
    language: str | None = None
    speed: float | None = None
    seed: int | None = None
    lock_voice: bool = True
    denoise: bool = True
    voice_id: str | None = None
    provider_options: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.mode not in _VALID_VOICE_MODES:
            raise VoiceValidationError(
                f"Invalid VoiceProfile mode {self.mode!r}; expected one of "
                f"{sorted(_VALID_VOICE_MODES)}."
            )
        if not isinstance(self.lock_voice, bool):
            raise VoiceValidationError(
                f"VoiceProfile 'lock_voice' must be a bool, got {self.lock_voice!r}."
            )
        if not isinstance(self.denoise, bool):
            raise VoiceValidationError(
                f"VoiceProfile 'denoise' must be a bool, got {self.denoise!r}."
            )

        raw_opts: object = self.provider_options
        if isinstance(raw_opts, Mapping):
            normalized_items: list[tuple[str, str]] = []
            for k, v in raw_opts.items():
                if not isinstance(k, str) or not k.strip():
                    raise VoiceValidationError(
                        "VoiceProfile 'provider_options' keys must be non-empty strings."
                    )
                if not isinstance(v, str):
                    raise VoiceValidationError(
                        f"VoiceProfile 'provider_options[{k!r}]' value must be a string, "
                        f"got {type(v).__name__}."
                    )
                normalized_items.append((k.strip(), v))
            object.__setattr__(self, "provider_options", tuple(sorted(normalized_items)))
        elif isinstance(raw_opts, (tuple, list)):
            normalized_items = []
            seen_keys: set[str] = set()
            for entry in raw_opts:
                if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                    raise VoiceValidationError(
                        "VoiceProfile 'provider_options' entries must be (key, value) string pairs."
                    )
                k, v = entry
                if not isinstance(k, str) or not k.strip():
                    raise VoiceValidationError(
                        "VoiceProfile 'provider_options' keys must be non-empty strings."
                    )
                if not isinstance(v, str):
                    raise VoiceValidationError(
                        f"VoiceProfile 'provider_options[{k!r}]' value must be a string, "
                        f"got {type(v).__name__}."
                    )
                k_clean = k.strip()
                if k_clean in seen_keys:
                    raise VoiceValidationError(
                        f"Duplicate key {k_clean!r} in VoiceProfile 'provider_options'."
                    )
                seen_keys.add(k_clean)
                normalized_items.append((k_clean, v))
            object.__setattr__(self, "provider_options", tuple(sorted(normalized_items)))
        else:
            raise VoiceValidationError(
                "VoiceProfile 'provider_options' must be a tuple of (str, str) pairs or a mapping, "
                f"got {type(raw_opts).__name__}."
            )

        if self.preset is not None:
            if not isinstance(self.preset, str) or not self.preset.strip():
                raise VoiceValidationError("VoiceProfile 'preset' must be a non-empty string.")
            if self.mode != "design":
                raise VoiceValidationError(
                    f"VoiceProfile 'preset' requires mode='design', got mode={self.mode!r}."
                )
            if (
                self.instruct is not None
                or self.ref_audio is not None
                or self.ref_text is not None
                or self.profile_path is not None
                or self.voice_id is not None
            ):
                raise VoiceValidationError(
                    "VoiceProfile 'preset' cannot be combined with 'instruct', 'ref_audio', "
                    "'ref_text', 'profile_path', or 'voice_id'."
                )

        if self.mode != "voice" and self.voice_id is not None:
            raise VoiceValidationError(f"VoiceProfile mode={self.mode!r} forbids 'voice_id'.")

        if self.mode == "design":
            if self.ref_audio is not None or self.ref_text is not None:
                raise VoiceValidationError(
                    "VoiceProfile mode='design' forbids 'ref_audio' and 'ref_text'."
                )
            if self.profile_path is not None:
                raise VoiceValidationError("VoiceProfile mode='design' forbids 'profile_path'.")
            if self.instruct is None and self.preset is None:
                raise VoiceValidationError(
                    "VoiceProfile mode='design' requires either 'instruct' or 'preset'."
                )
            if self.instruct is not None and (
                not isinstance(self.instruct, str) or not self.instruct.strip()
            ):
                raise VoiceValidationError(
                    "VoiceProfile 'instruct' must be a non-empty string when provided."
                )

        elif self.mode == "clone":
            if (
                self.ref_audio is None
                or not isinstance(self.ref_audio, Path)
                or not str(self.ref_audio).strip()
            ):
                raise VoiceValidationError(
                    "VoiceProfile mode='clone' requires a non-empty 'ref_audio' Path."
                )
            if self.profile_path is not None:
                raise VoiceValidationError("VoiceProfile mode='clone' forbids 'profile_path'.")
            if self.ref_text is not None and (
                not isinstance(self.ref_text, str) or not self.ref_text.strip()
            ):
                raise VoiceValidationError(
                    "VoiceProfile 'ref_text' must be a non-empty string when provided."
                )
            if self.instruct is not None and (
                not isinstance(self.instruct, str) or not self.instruct.strip()
            ):
                raise VoiceValidationError(
                    "VoiceProfile 'instruct' must be a non-empty string when provided."
                )

        elif self.mode == "profile":
            if (
                self.profile_path is None
                or not isinstance(self.profile_path, Path)
                or not str(self.profile_path).strip()
            ):
                raise VoiceValidationError(
                    "VoiceProfile mode='profile' requires a non-empty 'profile_path' Path."
                )
            if self.ref_audio is not None or self.ref_text is not None or self.instruct is not None:
                raise VoiceValidationError(
                    "VoiceProfile mode='profile' forbids 'ref_audio', 'ref_text', and 'instruct'."
                )

        elif self.mode == "voice":
            if not isinstance(self.voice_id, str) or not self.voice_id.strip():
                raise VoiceValidationError(
                    "VoiceProfile mode='voice' requires a non-empty 'voice_id' string."
                )
            if (
                self.instruct is not None
                or self.preset is not None
                or self.ref_audio is not None
                or self.ref_text is not None
                or self.profile_path is not None
            ):
                raise VoiceValidationError(
                    "VoiceProfile mode='voice' forbids 'instruct', 'preset', 'ref_audio', "
                    "'ref_text', and 'profile_path'."
                )

        elif self.mode == "auto" and (
            self.instruct is not None
            or self.ref_audio is not None
            or self.ref_text is not None
            or self.profile_path is not None
        ):
            raise VoiceValidationError(
                "VoiceProfile mode='auto' forbids 'instruct', 'ref_audio', 'ref_text', "
                "'profile_path', and 'preset'."
            )

        if self.language is not None and (
            not isinstance(self.language, str) or not self.language.strip()
        ):
            raise VoiceValidationError(
                "VoiceProfile 'language' must be a non-empty string when provided."
            )

        if self.speed is not None:
            _validate_finite_bounds(
                self.speed,
                name="VoiceProfile 'speed'",
                low=0.25,
                high=4.0,
                exc_cls=VoiceValidationError,
            )

        if self.seed is not None and (not _is_strict_int(self.seed) or self.seed < 0):
            raise VoiceValidationError(
                f"VoiceProfile 'seed' must be a non-negative integer, got {self.seed!r}."
            )


@dataclass(frozen=True)
class VoiceHandle:
    """Opaque provider-prepared voice handle for consistent multi-turn synthesis."""

    speaker: str
    provider_name: str
    prompt_key: str
    mode: VoiceMode
    payload: Any
    anchor_text: str | None = None
    anchor_audio: Any = None

    def __post_init__(self) -> None:
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise VoiceValidationError("VoiceHandle 'speaker' must be a non-empty string.")
        if not isinstance(self.provider_name, str) or not self.provider_name.strip():
            raise VoiceValidationError("VoiceHandle 'provider_name' must be a non-empty string.")
        if not isinstance(self.prompt_key, str) or not self.prompt_key.strip():
            raise VoiceValidationError("VoiceHandle 'prompt_key' must be a non-empty string.")
        if self.mode not in _VALID_VOICE_MODES:
            raise VoiceValidationError(
                f"VoiceHandle 'mode' must be one of {sorted(_VALID_VOICE_MODES)}, "
                f"got {self.mode!r}."
            )


@dataclass(frozen=True)
class SynthesisRequest:
    """Single-turn TTS synthesis request passed to a TTSProvider."""

    text: str
    speaker: str
    profile: VoiceProfile
    language: str | None = None
    speed: float = 1.0
    seed: int | None = None
    denoise: bool = True
    num_step: int = 32
    guidance_scale: float = 2.0
    normalize_text: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.text, str) or not self.text.strip():
            raise ConfigurationError("SynthesisRequest 'text' must be a non-empty string.")
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise ConfigurationError("SynthesisRequest 'speaker' must be a non-empty string.")
        if not isinstance(self.profile, VoiceProfile):
            raise ConfigurationError("SynthesisRequest 'profile' must be a VoiceProfile instance.")
        if self.language is not None and (
            not isinstance(self.language, str) or not self.language.strip()
        ):
            raise ConfigurationError(
                "SynthesisRequest 'language' must be a non-empty string when provided."
            )
        _validate_finite_bounds(
            self.speed,
            name="SynthesisRequest 'speed'",
            low=0.25,
            high=4.0,
            exc_cls=ConfigurationError,
        )
        if self.seed is not None and (not _is_strict_int(self.seed) or self.seed < 0):
            raise ConfigurationError(
                f"SynthesisRequest 'seed' must be a non-negative integer, got {self.seed!r}."
            )
        if not isinstance(self.denoise, bool):
            raise ConfigurationError(
                f"SynthesisRequest 'denoise' must be a bool, got {self.denoise!r}."
            )
        if not _is_strict_int(self.num_step) or not (1 <= self.num_step <= 256):
            raise ConfigurationError(
                f"SynthesisRequest 'num_step' must be an integer in [1, 256], got {self.num_step!r}."
            )
        _validate_finite_bounds(
            self.guidance_scale,
            name="SynthesisRequest 'guidance_scale'",
            low=0.0,
            high=20.0,
            exc_cls=ConfigurationError,
        )
        if not isinstance(self.normalize_text, bool):
            raise ConfigurationError(
                f"SynthesisRequest 'normalize_text' must be a bool, got {self.normalize_text!r}."
            )


@dataclass(frozen=True)
class SynthesizedAudio:
    """Raw mono float32 waveform returned by a TTSProvider."""

    samples: NDArray[np.float32]
    sample_rate: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.sample_rate) or self.sample_rate <= 0:
            raise AudioProcessingError(
                f"SynthesizedAudio 'sample_rate' must be a positive integer, "
                f"got {self.sample_rate!r}."
            )
        if not isinstance(self.samples, np.ndarray):
            raise AudioProcessingError(
                f"SynthesizedAudio 'samples' must be a numpy.ndarray, "
                f"got {type(self.samples).__name__}."
            )
        if self.samples.dtype != np.float32:
            raise AudioProcessingError(
                f"SynthesizedAudio 'samples' must have dtype float32, got {self.samples.dtype}."
            )
        valid_shape = self.samples.ndim == 1 or (
            self.samples.ndim == 2 and self.samples.shape[1] == 1
        )
        if not valid_shape:
            raise AudioProcessingError(
                f"SynthesizedAudio 'samples' must have shape (N,) or (N, 1), "
                f"got {self.samples.shape}."
            )
        if self.samples.size > 0 and not bool(np.all(np.isfinite(self.samples))):
            raise AudioProcessingError(
                "SynthesizedAudio 'samples' contains non-finite values (NaN or Inf)."
            )


@dataclass(frozen=True)
class ScriptTurn:
    """Single dialogue turn in a parsed podcast script."""

    speaker: str
    text: str
    line_no: int
    speed: float | None = None
    language: str | None = None
    seed: int | None = None

    def __post_init__(self) -> None:
        if not _is_strict_int(self.line_no) or self.line_no < 0:
            raise ScriptParseError(
                f"ScriptTurn 'line_no' must be a non-negative integer, got {self.line_no!r}."
            )
        err_line = self.line_no if self.line_no > 0 else None
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise ScriptParseError(
                "ScriptTurn 'speaker' must be a non-empty string.", line=err_line
            )
        if not isinstance(self.text, str) or not self.text.strip():
            raise ScriptParseError(
                f"Empty dialogue for speaker '{self.speaker}'.",
                line=err_line,
            )
        if self.speed is not None:
            _validate_finite_bounds(
                self.speed,
                name="ScriptTurn 'speed'",
                low=0.25,
                high=4.0,
                exc_cls=ScriptParseError,
                line=err_line,
            )
        if self.language is not None and (
            not isinstance(self.language, str) or not self.language.strip()
        ):
            raise ScriptParseError(
                "ScriptTurn 'language' must be a non-empty string when provided.",
                line=err_line,
            )
        if self.seed is not None and (not _is_strict_int(self.seed) or self.seed < 0):
            raise ScriptParseError(
                f"ScriptTurn 'seed' must be a non-negative integer, got {self.seed!r}.",
                line=err_line,
            )


@dataclass(frozen=True)
class PauseItem:
    """Explicit authored pause directive (@pause) in a parsed script."""

    duration_s: float
    line_no: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.line_no) or self.line_no < 0:
            raise ScriptParseError(
                f"PauseItem 'line_no' must be a non-negative integer, got {self.line_no!r}."
            )
        err_line = self.line_no if self.line_no > 0 else None
        _validate_finite_bounds(
            self.duration_s,
            name="PauseItem 'duration_s'",
            low=0.0,
            high=30.0,
            strict_low=True,
            exc_cls=ScriptParseError,
            line=err_line,
        )


@dataclass(frozen=True)
class SfxItem:
    """Sound-effect directive (@sfx) in a parsed script."""

    path: Path
    gain_db: float = -6.0
    mode: SfxMode = "insert"
    line_no: int = 0

    def __post_init__(self) -> None:
        if not _is_strict_int(self.line_no) or self.line_no < 0:
            raise ScriptParseError(
                f"SfxItem 'line_no' must be a non-negative integer, got {self.line_no!r}."
            )
        err_line = self.line_no if self.line_no > 0 else None
        if not isinstance(self.path, Path) or not str(self.path).strip():
            raise ScriptParseError("SfxItem 'path' must be a non-empty Path.", line=err_line)
        _validate_finite_bounds(
            self.gain_db,
            name="SfxItem 'gain_db'",
            low=-60.0,
            high=12.0,
            exc_cls=ScriptParseError,
            line=err_line,
        )
        if self.mode not in _VALID_SFX_MODES:
            raise ScriptParseError(
                f"SfxItem 'mode' must be one of {sorted(_VALID_SFX_MODES)}, got {self.mode!r}.",
                line=err_line,
            )


@dataclass(frozen=True)
class ChapterItem:
    """Chapter marker directive (@chapter or legacy Segment N:) in a parsed script."""

    title: str
    line_no: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.line_no) or self.line_no < 0:
            raise ScriptParseError(
                f"ChapterItem 'line_no' must be a non-negative integer, got {self.line_no!r}."
            )
        err_line = self.line_no if self.line_no > 0 else None
        if not isinstance(self.title, str) or not self.title.strip():
            raise ScriptParseError("ChapterItem 'title' must be a non-empty string.", line=err_line)


ScriptItem = ScriptTurn | PauseItem | SfxItem | ChapterItem


@dataclass(frozen=True)
class EpisodeMetadata:
    """Episode-level metadata and audio configuration parsed from script headers/frontmatter."""

    title: str | None = None
    show: str | None = None
    author: str | None = None
    description: str | None = None
    language: str | None = None
    date: str | None = None
    intro_music: Path | None = None
    outro_music: Path | None = None
    background_music: Path | None = None
    target_lufs: float | None = None
    speed: float | None = None
    pause_scale: float | None = None
    denoise: bool | None = None
    pronunciations: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if self.target_lufs is not None:
            _validate_finite_bounds(
                self.target_lufs,
                name="EpisodeMetadata 'target_lufs'",
                low=-30.0,
                high=-6.0,
                exc_cls=ConfigurationError,
            )
        if self.speed is not None:
            _validate_finite_bounds(
                self.speed,
                name="EpisodeMetadata 'speed'",
                low=0.25,
                high=4.0,
                exc_cls=ConfigurationError,
            )
        if self.pause_scale is not None:
            _validate_finite_bounds(
                self.pause_scale,
                name="EpisodeMetadata 'pause_scale'",
                low=0.0,
                high=10.0,
                exc_cls=ConfigurationError,
            )
        if self.denoise is not None and not isinstance(self.denoise, bool):
            raise ConfigurationError(
                f"EpisodeMetadata 'denoise' must be a bool or None, got {self.denoise!r}."
            )
        raw_pron: Any = self.pronunciations
        if raw_pron is None:
            object.__setattr__(self, "pronunciations", ())
        else:
            normalized_pron = normalize_lexicon(raw_pron)
            object.__setattr__(self, "pronunciations", tuple(normalized_pron.items()))


@dataclass(frozen=True)
class ParsedScript:
    """Complete parsed podcast script AST."""

    metadata: EpisodeMetadata
    voices: dict[str, VoiceProfile]
    items: tuple[ScriptItem, ...]
    source_path: Path | None = None

    @property
    def turns(self) -> tuple[ScriptTurn, ...]:
        """All dialogue turns in script order."""
        return tuple(item for item in self.items if isinstance(item, ScriptTurn))

    @property
    def chapters(self) -> tuple[ChapterItem, ...]:
        """All declared chapter items in script order."""
        return tuple(item for item in self.items if isinstance(item, ChapterItem))

    @property
    def speakers(self) -> tuple[str, ...]:
        """Unique speaker names in order of first appearance."""
        return tuple(dict.fromkeys(turn.speaker for turn in self.turns))


def _json_float(value: float) -> float | None:
    """Convert a float to a JSON-safe finite float, mapping NaN/Inf to None."""
    numeric = float(value)
    return numeric if math.isfinite(numeric) else None


@dataclass(frozen=True)
class ChapterMarker:
    """Timed chapter boundary in the final mastered podcast timeline."""

    index: int
    title: str
    start_s: float
    end_s: float

    def __post_init__(self) -> None:
        if not _is_strict_int(self.index) or self.index < 0:
            raise ConfigurationError(
                f"ChapterMarker 'index' must be a non-negative integer, got {self.index!r}."
            )
        if not isinstance(self.title, str) or not self.title.strip():
            raise ConfigurationError("ChapterMarker 'title' must be a non-empty string.")
        if not _is_real_number(self.start_s) or not math.isfinite(float(self.start_s)):
            raise ConfigurationError(
                f"ChapterMarker 'start_s' must be a finite number, got {self.start_s!r}."
            )
        if not _is_real_number(self.end_s) or not math.isfinite(float(self.end_s)):
            raise ConfigurationError(
                f"ChapterMarker 'end_s' must be a finite number, got {self.end_s!r}."
            )
        if float(self.start_s) < 0.0:
            raise ConfigurationError(
                f"ChapterMarker 'start_s' must be >= 0.0, got {self.start_s!r}."
            )
        if float(self.end_s) < float(self.start_s):
            raise ConfigurationError(
                f"ChapterMarker 'end_s' ({self.end_s}) must be >= 'start_s' ({self.start_s})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this chapter marker into a JSON-compatible dictionary."""
        return {
            "index": self.index,
            "title": self.title,
            "start_s": _json_float(self.start_s),
            "end_s": _json_float(self.end_s),
        }


@dataclass(frozen=True)
class ValidationIssue:
    """Single structured diagnostic emitted by script validation."""

    severity: Literal["error", "warning", "info"]
    code: str
    message: str
    line: int | None = None
    speaker: str | None = None

    def __post_init__(self) -> None:
        if self.severity not in _VALID_SEVERITIES:
            raise ConfigurationError(
                f"ValidationIssue 'severity' must be one of {sorted(_VALID_SEVERITIES)}, "
                f"got {self.severity!r}."
            )
        if not isinstance(self.code, str) or not self.code.strip():
            raise ConfigurationError("ValidationIssue 'code' must be a non-empty string.")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ConfigurationError("ValidationIssue 'message' must be a non-empty string.")
        if self.line is not None and (not _is_strict_int(self.line) or self.line < 0):
            raise ConfigurationError(
                f"ValidationIssue 'line' must be a non-negative integer or None, got {self.line!r}."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this validation issue into a JSON-compatible dictionary."""
        return {
            "severity": self.severity,
            "code": self.code,
            "message": self.message,
            "line": self.line,
            "speaker": self.speaker,
        }


@dataclass(frozen=True)
class ValidationReport:
    """Aggregate report produced by validate_script()."""

    valid: bool
    issues: tuple[ValidationIssue, ...]
    speakers: tuple[str, ...]
    turn_count: int
    chapter_count: int

    @property
    def errors(self) -> tuple[ValidationIssue, ...]:
        """All error-severity issues."""
        return tuple(issue for issue in self.issues if issue.severity == "error")

    @property
    def warnings(self) -> tuple[ValidationIssue, ...]:
        """All warning-severity issues."""
        return tuple(issue for issue in self.issues if issue.severity == "warning")

    def to_dict(self) -> dict[str, Any]:
        """Serialize this validation report into a JSON-compatible dictionary."""
        return {
            "valid": self.valid,
            "issues": [issue.to_dict() for issue in self.issues],
            "speakers": list(self.speakers),
            "turn_count": self.turn_count,
            "chapter_count": self.chapter_count,
        }


@dataclass(frozen=True)
class TurnError:
    """Record of a non-fatal turn failure under --on-error skip|silence."""

    turn_index: int
    line_no: int | None
    speaker: str
    error_type: str
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this turn error record into a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "line_no": self.line_no,
            "speaker": self.speaker,
            "error_type": self.error_type,
            "message": self.message,
        }


@dataclass(frozen=True)
class ProgressEvent:
    """Structured pipeline progress event passed to ProgressCallback."""

    stage: Literal["validate", "voices", "synthesize", "mix", "master", "export"]
    current: int
    total: int
    message: str

    def to_dict(self) -> dict[str, Any]:
        """Serialize this progress event into a JSON-compatible dictionary."""
        return {
            "stage": self.stage,
            "current": self.current,
            "total": self.total,
            "message": self.message,
        }


ProgressCallback = Callable[[ProgressEvent], None]


@dataclass(frozen=True)
class TurnTiming:
    """Sample-accurate timing record for a single dialogue turn in the mastered timeline."""

    turn_index: int
    line_no: int
    speaker: str
    text: str
    start_s: float
    end_s: float
    start_frame: int
    end_frame: int

    def __post_init__(self) -> None:
        if not _is_strict_int(self.turn_index) or self.turn_index < 0:
            raise ConfigurationError(
                f"TurnTiming 'turn_index' must be a non-negative integer, got {self.turn_index!r}."
            )
        if not _is_strict_int(self.line_no) or self.line_no < 0:
            raise ConfigurationError(
                f"TurnTiming 'line_no' must be a non-negative integer, got {self.line_no!r}."
            )
        if not isinstance(self.speaker, str) or not self.speaker.strip():
            raise ConfigurationError("TurnTiming 'speaker' must be a non-empty string.")
        if not isinstance(self.text, str):
            raise ConfigurationError(
                f"TurnTiming 'text' must be a string, got {type(self.text).__name__}."
            )
        if not _is_real_number(self.start_s) or not math.isfinite(float(self.start_s)):
            raise ConfigurationError(
                f"TurnTiming 'start_s' must be a finite number, got {self.start_s!r}."
            )
        if not _is_real_number(self.end_s) or not math.isfinite(float(self.end_s)):
            raise ConfigurationError(
                f"TurnTiming 'end_s' must be a finite number, got {self.end_s!r}."
            )
        if float(self.start_s) < 0.0:
            raise ConfigurationError(f"TurnTiming 'start_s' must be >= 0.0, got {self.start_s!r}.")
        if float(self.end_s) < float(self.start_s):
            raise ConfigurationError(
                f"TurnTiming 'end_s' ({self.end_s}) must be >= 'start_s' ({self.start_s})."
            )
        if not _is_strict_int(self.start_frame) or self.start_frame < 0:
            raise ConfigurationError(
                f"TurnTiming 'start_frame' must be a non-negative integer, got {self.start_frame!r}."
            )
        if not _is_strict_int(self.end_frame) or self.end_frame < self.start_frame:
            raise ConfigurationError(
                f"TurnTiming 'end_frame' ({self.end_frame}) must be >= 'start_frame' "
                f"({self.start_frame})."
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize this turn timing record into a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "line_no": self.line_no,
            "speaker": self.speaker,
            "text": self.text,
            "start_s": _json_float(self.start_s),
            "end_s": _json_float(self.end_s),
            "start_frame": self.start_frame,
            "end_frame": self.end_frame,
        }


@dataclass(frozen=True)
class PipelineResult:
    """Final output summary returned by PodcastPipeline.run()."""

    output_path: Path
    duration_s: float
    sample_rate: int
    channels: int
    integrated_lufs: float
    true_peak_dbtp: float
    chapters: tuple[ChapterMarker, ...]
    chapter_files: tuple[Path, ...]
    saved_voice_profiles: dict[str, Path]
    cache_hits: int
    cache_misses: int
    errors: tuple[TurnError, ...]
    turns: tuple[TurnTiming, ...] = ()
    transcript_files: dict[str, Path] = field(default_factory=dict)
    show_notes_path: Path | None = None
    qc_report: AudioQCReport | None = None
    qc_report_path: Path | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this pipeline result into a JSON-compatible dictionary."""
        return {
            "output_path": str(self.output_path),
            "duration_s": _json_float(self.duration_s),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "integrated_lufs": _json_float(self.integrated_lufs),
            "true_peak_dbtp": _json_float(self.true_peak_dbtp),
            "chapters": [chapter.to_dict() for chapter in self.chapters],
            "chapter_files": [str(path) for path in self.chapter_files],
            "saved_voice_profiles": {
                speaker: str(path) for speaker, path in self.saved_voice_profiles.items()
            },
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "errors": [err.to_dict() for err in self.errors],
            "turns": [turn.to_dict() for turn in self.turns],
            "transcript_files": {fmt: str(path) for fmt, path in self.transcript_files.items()},
            "show_notes_path": (
                str(self.show_notes_path) if self.show_notes_path is not None else None
            ),
            "qc_report": self.qc_report.to_dict() if self.qc_report is not None else None,
            "qc_report_path": (
                str(self.qc_report_path) if self.qc_report_path is not None else None
            ),
        }


@dataclass(frozen=True)
class SpeakerPlan:
    """Planned voice resolution, anchor strategy, and prompt-cache state for one speaker."""

    speaker: str
    mode: VoiceMode
    preset: str | None
    voice_id: str | None
    lock_voice: bool
    prompt_key: str
    prompt_cached: bool
    anchor_tier: str | None
    anchor_turn_index: int | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this speaker plan into a JSON-compatible dictionary."""
        return {
            "speaker": self.speaker,
            "mode": self.mode,
            "preset": self.preset,
            "voice_id": self.voice_id,
            "lock_voice": self.lock_voice,
            "prompt_key": self.prompt_key,
            "prompt_cached": self.prompt_cached,
            "anchor_tier": self.anchor_tier,
            "anchor_turn_index": self.anchor_turn_index,
        }


@dataclass(frozen=True)
class TurnPlan:
    """Planned synthesis parameters, cache status, and duration estimate for one dialogue turn."""

    turn_index: int
    line_no: int
    speaker: str
    text_preview: str
    language: str | None
    speed: float
    turn_key: str
    cached: bool
    estimated_duration_s: float

    def to_dict(self) -> dict[str, Any]:
        """Serialize this turn plan into a JSON-compatible dictionary."""
        return {
            "turn_index": self.turn_index,
            "line_no": self.line_no,
            "speaker": self.speaker,
            "text_preview": self.text_preview,
            "language": self.language,
            "speed": _json_float(self.speed),
            "turn_key": self.turn_key,
            "cached": self.cached,
            "estimated_duration_s": _json_float(self.estimated_duration_s),
        }


@dataclass(frozen=True)
class ExecutionPlan:
    """Zero-model-load execution plan produced by PodcastPipeline.plan()."""

    provider: str
    model: str
    device: str
    dtype: str
    output_path: Path | None
    sample_rate: int
    channels: int
    target_lufs: float
    use_cache: bool
    cache_dir: Path
    speakers: tuple[SpeakerPlan, ...]
    turns: tuple[TurnPlan, ...]
    cache_hits: int
    cache_misses: int
    estimated_duration_s: float
    chapter_count: int
    transcript_formats: tuple[str, ...]
    warnings: tuple[ValidationIssue, ...]
    selected_turns: int | None = None
    total_turns: int | None = None
    slice_description: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize this execution plan into a JSON-compatible dictionary."""
        return {
            "provider": self.provider,
            "model": self.model,
            "device": self.device,
            "dtype": self.dtype,
            "output_path": str(self.output_path) if self.output_path is not None else None,
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "target_lufs": _json_float(self.target_lufs),
            "use_cache": self.use_cache,
            "cache_dir": str(self.cache_dir),
            "speakers": [speaker.to_dict() for speaker in self.speakers],
            "turns": [turn.to_dict() for turn in self.turns],
            "cache_hits": self.cache_hits,
            "cache_misses": self.cache_misses,
            "estimated_duration_s": _json_float(self.estimated_duration_s),
            "chapter_count": self.chapter_count,
            "transcript_formats": list(self.transcript_formats),
            "warnings": [warning.to_dict() for warning in self.warnings],
            "selected_turns": self.selected_turns,
            "total_turns": self.total_turns,
            "slice_description": self.slice_description,
        }


__all__ = [
    "ChannelsOption",
    "ChapterItem",
    "ChapterMarker",
    "EpisodeMetadata",
    "ExecutionPlan",
    "OnErrorPolicy",
    "ParsedScript",
    "PauseItem",
    "PipelineResult",
    "ProgressCallback",
    "ProgressEvent",
    "SampleRateOption",
    "ScriptItem",
    "ScriptTurn",
    "SfxItem",
    "SfxMode",
    "SpeakerPlan",
    "SynthesisRequest",
    "SynthesizedAudio",
    "TurnError",
    "TurnPlan",
    "TurnTiming",
    "ValidationIssue",
    "ValidationReport",
    "VoiceHandle",
    "VoiceMode",
    "VoicePreset",
    "VoiceProfile",
]
