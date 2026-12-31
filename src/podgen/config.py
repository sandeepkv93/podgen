"""Configuration, environment loading, voice-spec parsing, and 6-level precedence resolution."""

from __future__ import annotations

import json
import logging
import math
import os
import re
import warnings
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

import yaml

from podgen.exceptions import ConfigurationError, VoiceValidationError
from podgen.models import (
    ChannelsOption,
    OnErrorPolicy,
    ParsedScript,
    SampleRateOption,
    ScriptTurn,
    VoiceMode,
    VoiceProfile,
)

logger = logging.getLogger("podgen.config")

# Exact 17 built-in preset names (instruct definitions live in src/podgen/tts/voice_design.py).
DEFAULT_AUTO_CYCLE: tuple[str, ...] = (
    "host_male",
    "cohost_female",
    "deep_male",
    "bright_female",
    "australian_male",
    "canadian_female",
    "elder_narrator",
    "indian_host",
)

NEUTRAL_AUTO_CYCLE: tuple[str, ...] = (
    "neutral_male_1",
    "neutral_female_1",
    "neutral_male_2",
    "neutral_female_2",
    "neutral_male_3",
    "neutral_female_3",
)

SPECIALTY_PRESET_NAMES: tuple[str, ...] = (
    "whisper_female",
    "zh_male",
    "zh_female",
)

BUILTIN_PRESET_NAMES: frozenset[str] = frozenset(
    (*DEFAULT_AUTO_CYCLE, *NEUTRAL_AUTO_CYCLE, *SPECIALTY_PRESET_NAMES)
)

_VALID_DEVICES: frozenset[str] = frozenset({"auto", "cuda", "xpu", "mps", "cpu"})
_VALID_DTYPES: frozenset[str] = frozenset({"auto", "float16", "bfloat16", "float32"})
_VALID_SAMPLE_RATES: frozenset[str] = frozenset({"auto", "24000", "44100", "48000"})
_VALID_CHANNELS: frozenset[str] = frozenset({"auto", "mono", "stereo"})
_VALID_ON_ERROR: frozenset[str] = frozenset({"fail", "skip", "silence"})
_VOICE_PROFILE_KEYS: frozenset[str] = frozenset(
    {
        "mode",
        "instruct",
        "ref_audio",
        "ref_text",
        "profile_path",
        "preset",
        "voice_id",
        "provider_options",
        "language",
        "speed",
        "seed",
        "lock_voice",
        "denoise",
    }
)
_WINDOWS_ABS_RE = re.compile(r"^[A-Za-z]:[\\/]")


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_float_range(value: object, *, name: str, low: float, high: float) -> float:
    if not _is_real_number(value):
        raise ConfigurationError(f"{name} must be a finite number, got {value!r}.")
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ConfigurationError(f"{name} must be a finite number, got {value!r}.")
    if numeric < low or numeric > high:
        raise ConfigurationError(f"{name} must be in [{low}, {high}], got {value!r}.")
    return numeric


def _validate_int_range(value: object, *, name: str, low: int, high: int | None = None) -> int:
    if not _is_strict_int(value):
        raise ConfigurationError(f"{name} must be an integer, got {value!r}.")
    if value < low or (high is not None and value > high):
        bounds = f"[{low}, {high}]" if high is not None else f">= {low}"
        raise ConfigurationError(f"{name} must be {bounds}, got {value!r}.")
    return value


def select_auto_preset(speaker_index: int, language: str | None = None) -> str:
    """Deterministically select a built-in auto-cycle preset name for a speaker index."""
    idx = _validate_int_range(speaker_index, name="speaker_index", low=0)
    norm = "" if language is None else language.strip().lower()
    is_en = norm in {"", "en", "english"} or (norm.startswith(("en-", "en_")) and len(norm) > 3)
    cycle = DEFAULT_AUTO_CYCLE if is_en else NEUTRAL_AUTO_CYCLE
    return cycle[idx % len(cycle)]


def resolve_relative_path(path: Path | str, base_dir: Path | None = None) -> Path:
    """Resolve a relative path against base_dir while preserving Windows drive/UNC paths."""
    raw = str(path).strip()
    if not raw:
        raise ConfigurationError("Path cannot be empty.")
    if "\x00" in raw:
        raise ConfigurationError(f"Path contains embedded NUL byte: {raw!r}.")
    if _WINDOWS_ABS_RE.match(raw) or raw.startswith("\\\\"):
        return Path(raw)
    parsed = Path(raw).expanduser()
    if parsed.is_absolute():
        return parsed
    root = base_dir if base_dir is not None else Path.cwd()
    try:
        return (root / parsed).resolve()
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Invalid path {raw!r}: {exc}") from exc


def _read_nonempty_env(environ: Mapping[str, str], key: str) -> str | None:
    raw = environ.get(key)
    if raw is None:
        return None
    stripped = raw.strip()
    return stripped if stripped else None


def _parse_env_float(raw: str, *, env_var: str, low: float, high: float) -> float:
    try:
        parsed = float(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid float for environment variable {env_var}: {raw!r}."
        ) from exc
    if not math.isfinite(parsed) or parsed < low or parsed > high:
        raise ConfigurationError(
            f"Environment variable {env_var} must be in [{low}, {high}], got {raw!r}."
        )
    return parsed


def _parse_env_int(raw: str, *, env_var: str, low: int, high: int) -> int:
    try:
        parsed = int(raw)
    except ValueError as exc:
        raise ConfigurationError(
            f"Invalid integer for environment variable {env_var}: {raw!r}."
        ) from exc
    if parsed < low or parsed > high:
        raise ConfigurationError(
            f"Environment variable {env_var} must be in [{low}, {high}], got {raw!r}."
        )
    return parsed


@dataclass(frozen=True)
class PodgenSettings:
    """Environment-backed PodGen settings aligned 1:1 with .env.example."""

    provider: str = "omnivoice"
    model: str = "k2-fsa/OmniVoice"
    device: str = "auto"
    dtype: str = "auto"
    language: str | None = None
    speed: float = 1.0
    pause_scale: float = 1.0
    target_lufs: float | None = None
    num_step: int = 32
    cache_dir: Path = Path(".podgen_cache")
    jobs: int = 1

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not self.provider.strip():
            raise ConfigurationError("PODGEN_PROVIDER must be a non-empty string.")
        object.__setattr__(self, "provider", self.provider.strip().lower())

        if not isinstance(self.model, str) or not self.model.strip():
            raise ConfigurationError("PODGEN_MODEL must be a non-empty string.")
        object.__setattr__(self, "model", self.model.strip())

        if not isinstance(self.device, str) or self.device.strip().lower() not in _VALID_DEVICES:
            raise ConfigurationError(
                f"PODGEN_DEVICE must be one of {sorted(_VALID_DEVICES)}, got {self.device!r}."
            )
        object.__setattr__(self, "device", self.device.strip().lower())

        if not isinstance(self.dtype, str) or self.dtype.strip().lower() not in _VALID_DTYPES:
            raise ConfigurationError(
                f"PODGEN_DTYPE must be one of {sorted(_VALID_DTYPES)}, got {self.dtype!r}."
            )
        object.__setattr__(self, "dtype", self.dtype.strip().lower())

        if self.language is not None:
            if not isinstance(self.language, str):
                raise ConfigurationError(
                    f"PODGEN_LANGUAGE must be a string or None, got {self.language!r}."
                )
            stripped_lang = self.language.strip()
            object.__setattr__(self, "language", stripped_lang or None)

        speed_val = _validate_float_range(self.speed, name="PODGEN_SPEED", low=0.25, high=4.0)
        object.__setattr__(self, "speed", speed_val)

        pause_val = _validate_float_range(
            self.pause_scale, name="PODGEN_PAUSE_SCALE", low=0.0, high=10.0
        )
        object.__setattr__(self, "pause_scale", pause_val)

        if self.target_lufs is not None:
            lufs_val = _validate_float_range(
                self.target_lufs, name="PODGEN_TARGET_LUFS", low=-30.0, high=-6.0
            )
            object.__setattr__(self, "target_lufs", lufs_val)

        step_val = _validate_int_range(self.num_step, name="PODGEN_NUM_STEP", low=1, high=256)
        object.__setattr__(self, "num_step", step_val)

        jobs_val = _validate_int_range(self.jobs, name="PODGEN_JOBS", low=1, high=32)
        object.__setattr__(self, "jobs", jobs_val)

        if isinstance(self.cache_dir, str):
            if not self.cache_dir.strip():
                raise ConfigurationError("PODGEN_CACHE_DIR must be a non-empty path.")
            object.__setattr__(self, "cache_dir", Path(self.cache_dir.strip()))
        elif not isinstance(self.cache_dir, Path) or not str(self.cache_dir).strip():
            raise ConfigurationError("PODGEN_CACHE_DIR must be a non-empty Path.")

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> PodgenSettings:
        """Build PodgenSettings from an environment mapping without mutating it."""
        env = os.environ if environ is None else environ

        provider = _read_nonempty_env(env, "PODGEN_PROVIDER") or "omnivoice"
        model = _read_nonempty_env(env, "PODGEN_MODEL") or "k2-fsa/OmniVoice"
        device = _read_nonempty_env(env, "PODGEN_DEVICE") or "auto"
        dtype = _read_nonempty_env(env, "PODGEN_DTYPE") or "auto"
        language = _read_nonempty_env(env, "PODGEN_LANGUAGE")

        speed_raw = _read_nonempty_env(env, "PODGEN_SPEED")
        if speed_raw is not None:
            speed = _parse_env_float(speed_raw, env_var="PODGEN_SPEED", low=0.25, high=4.0)
        else:
            legacy_speed_raw = _read_nonempty_env(env, "DEFAULT_SPEECH_RATE")
            if legacy_speed_raw is not None:
                msg = (
                    "Environment variable DEFAULT_SPEECH_RATE is deprecated; "
                    "use PODGEN_SPEED instead."
                )
                warnings.warn(msg, DeprecationWarning, stacklevel=2)
                logger.warning(msg)
                speed = _parse_env_float(
                    legacy_speed_raw, env_var="DEFAULT_SPEECH_RATE", low=0.25, high=4.0
                )
            else:
                speed = 1.0

        pause_raw = _read_nonempty_env(env, "PODGEN_PAUSE_SCALE")
        if pause_raw is not None:
            pause_scale = _parse_env_float(
                pause_raw, env_var="PODGEN_PAUSE_SCALE", low=0.0, high=10.0
            )
        else:
            legacy_pause_raw = _read_nonempty_env(env, "DEFAULT_PAUSE_SCALE")
            if legacy_pause_raw is not None:
                msg = (
                    "Environment variable DEFAULT_PAUSE_SCALE is deprecated; "
                    "use PODGEN_PAUSE_SCALE instead."
                )
                warnings.warn(msg, DeprecationWarning, stacklevel=2)
                logger.warning(msg)
                pause_scale = _parse_env_float(
                    legacy_pause_raw, env_var="DEFAULT_PAUSE_SCALE", low=0.0, high=10.0
                )
            else:
                pause_scale = 1.0

        lufs_raw = _read_nonempty_env(env, "PODGEN_TARGET_LUFS")
        target_lufs = (
            _parse_env_float(lufs_raw, env_var="PODGEN_TARGET_LUFS", low=-30.0, high=-6.0)
            if lufs_raw is not None
            else None
        )

        step_raw = _read_nonempty_env(env, "PODGEN_NUM_STEP")
        num_step = (
            _parse_env_int(step_raw, env_var="PODGEN_NUM_STEP", low=1, high=256)
            if step_raw is not None
            else 32
        )

        jobs_raw = _read_nonempty_env(env, "PODGEN_JOBS")
        jobs = (
            _parse_env_int(jobs_raw, env_var="PODGEN_JOBS", low=1, high=32)
            if jobs_raw is not None
            else 1
        )

        cache_raw = _read_nonempty_env(env, "PODGEN_CACHE_DIR")
        cache_dir = Path(cache_raw) if cache_raw is not None else Path(".podgen_cache")

        return cls(
            provider=provider,
            model=model,
            device=device,
            dtype=dtype,
            language=language,
            speed=speed,
            pause_scale=pause_scale,
            target_lufs=target_lufs,
            num_step=num_step,
            cache_dir=cache_dir,
            jobs=jobs,
        )


def load_settings(
    dotenv_path: Path | None = None,
    *,
    load_dotenv_file: bool = True,
    environ: Mapping[str, str] | None = None,
) -> PodgenSettings:
    """Explicitly load PodgenSettings from environment and optional .env file.

    Never invoked at module import time and never mutates ``os.environ``.
    Explicit ``environ`` (or ``os.environ`` when omitted) always takes precedence
    over ``.env`` values.
    """
    base_env: Mapping[str, str] = os.environ if environ is None else environ
    if not load_dotenv_file:
        return PodgenSettings.from_env(base_env)

    if dotenv_path is None and environ is not None:
        return PodgenSettings.from_env(base_env)

    # Lazy import keeps `import podgen` free of dotenv side effects and imports.
    from dotenv import dotenv_values, find_dotenv

    target_path: str | Path = dotenv_path if dotenv_path is not None else find_dotenv(usecwd=True)

    file_values: dict[str, str] = {}
    if target_path:
        raw_values = dotenv_values(target_path)
        file_values = {key: val for key, val in raw_values.items() if val is not None}

    merged_env: dict[str, str] = {**file_values, **base_env}
    return PodgenSettings.from_env(merged_env)


def parse_voice_spec(
    raw: str,
    *,
    base_dir: Path | None = None,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    default_denoise: bool = True,
    defer_preset_validation: bool = False,
) -> tuple[str, VoiceProfile]:
    """Parse repeatable ``--voice '<Speaker>=<spec>'`` syntax (comma- and Windows-path-safe)."""
    if not isinstance(raw, str) or "=" not in raw:
        raise ConfigurationError(
            f"Invalid --voice spec {raw!r}; expected '<Speaker>=<spec>' "
            "(e.g. 'Alex=host_male', 'Alex=voice:alloy', 'Alex=design:male, low pitch', "
            "'Ben=clone:ben.wav|ref_text=Hello', 'Host=profile:host.pt', or 'Alex=auto')."
        )

    speaker_raw, spec_raw = raw.split("=", 1)
    speaker = speaker_raw.strip()
    spec = spec_raw.strip()
    if not speaker:
        raise ConfigurationError(f"Missing speaker name in --voice spec {raw!r}.")
    if not spec:
        raise ConfigurationError(f"Missing voice specification for speaker '{speaker}' in {raw!r}.")

    spec_lower = spec.lower()

    if spec_lower == "auto":
        return speaker, VoiceProfile(mode="auto", denoise=default_denoise)

    if spec_lower.startswith("voice:"):
        voice_id = spec[len("voice:") :].strip()
        if not voice_id:
            raise ConfigurationError(f"Missing voice ID after 'voice:' for speaker '{speaker}'.")
        return speaker, VoiceProfile(mode="voice", voice_id=voice_id, denoise=default_denoise)

    if spec_lower.startswith("preset:"):
        preset_name = spec[len("preset:") :].strip()
        if not preset_name:
            raise ConfigurationError(
                f"Missing preset name after 'preset:' for speaker '{speaker}'."
            )
        if known_presets is not None and preset_name not in known_presets:
            raise VoiceValidationError(
                f"Unknown voice preset {preset_name!r} for speaker '{speaker}'. "
                f"Available presets: {', '.join(sorted(known_presets))}."
            )
        return speaker, VoiceProfile(mode="design", preset=preset_name, denoise=default_denoise)

    if spec_lower.startswith("design:"):
        instruct = spec[len("design:") :].strip()
        if not instruct:
            raise ConfigurationError(
                f"Missing Voice Design attributes after 'design:' for speaker '{speaker}'."
            )
        if instruct_validator is not None:
            instruct = instruct_validator(instruct)
        return speaker, VoiceProfile(mode="design", instruct=instruct, denoise=default_denoise)

    if spec_lower.startswith("clone:"):
        rest = spec[len("clone:") :].strip()
        ref_text: str | None
        if "|" in rest:
            path_part, opt_part = rest.split("|", 1)
            if "=" not in opt_part:
                raise ConfigurationError(
                    f"Invalid clone option {opt_part.strip()!r} for speaker '{speaker}'; "
                    "expected 'clone:<path>[|ref_text=<text>]'."
                )
            opt_key, opt_val = opt_part.split("=", 1)
            opt_key_norm = opt_key.strip().lower()
            if opt_key_norm != "ref_text":
                raise ConfigurationError(
                    f"Unsupported clone option {opt_key.strip()!r} for speaker '{speaker}'; "
                    "expected 'clone:<path>[|ref_text=<text>]'."
                )
            ref_text = opt_val.strip()
            if not ref_text:
                raise ConfigurationError(
                    f"Empty 'ref_text=' in clone voice spec for speaker '{speaker}'; "
                    "expected 'clone:<path>[|ref_text=<text>]'."
                )
        else:
            path_part = rest
            ref_text = None
        path_str = path_part.strip()
        if not path_str:
            raise ConfigurationError(
                f"Missing reference audio path after 'clone:' for speaker '{speaker}'."
            )
        ref_audio = resolve_relative_path(path_str, base_dir)
        return speaker, VoiceProfile(
            mode="clone",
            ref_audio=ref_audio,
            ref_text=ref_text,
            denoise=default_denoise,
        )

    if spec_lower.startswith("profile:"):
        path_str = spec[len("profile:") :].strip()
        if not path_str:
            raise ConfigurationError(
                f"Missing profile path after 'profile:' for speaker '{speaker}'."
            )
        profile_path = resolve_relative_path(path_str, base_dir)
        return speaker, VoiceProfile(
            mode="profile",
            profile_path=profile_path,
            denoise=default_denoise,
        )

    if defer_preset_validation and known_presets is None:
        if ":" not in spec:
            return speaker, VoiceProfile(mode="design", preset=spec, denoise=default_denoise)
        raise ConfigurationError(
            f"Unrecognized voice spec {spec!r} for speaker '{speaker}'. "
            "Expected one of: 'auto', 'voice:<id>', 'preset:<name>', 'design:<instruct>', "
            "'clone:<path>[|ref_text=<transcript>]', 'profile:<path>', or a provider preset name."
        )

    bare_presets = BUILTIN_PRESET_NAMES if known_presets is None else known_presets
    if ":" not in spec and spec in bare_presets:
        return speaker, VoiceProfile(mode="design", preset=spec, denoise=default_denoise)

    raise ConfigurationError(
        f"Unrecognized voice spec {spec!r} for speaker '{speaker}'. "
        "Expected one of: 'auto', 'voice:<id>', 'preset:<name>', 'design:<instruct>', "
        "'clone:<path>[|ref_text=<transcript>]', 'profile:<path>', or a built-in preset name "
        f"({', '.join(sorted(bare_presets))})."
    )


def parse_voice_dict(
    speaker: str,
    data: Any,
    *,
    base_dir: Path | None = None,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    default_denoise: bool = True,
    defer_preset_validation: bool = False,
) -> VoiceProfile:
    """Parse a structured voice mapping (or shorthand string) into a validated VoiceProfile."""
    if isinstance(data, str):
        _, profile = parse_voice_spec(
            f"{speaker}={data}",
            base_dir=base_dir,
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            default_denoise=default_denoise,
            defer_preset_validation=defer_preset_validation,
        )
        return profile

    if not isinstance(data, Mapping):
        raise ConfigurationError(
            f"Voice config for speaker '{speaker}' must be a mapping or string, "
            f"got {type(data).__name__}."
        )

    unknown_keys = sorted(str(k) for k in data if k not in _VOICE_PROFILE_KEYS)
    if unknown_keys:
        raise ConfigurationError(
            f"Unknown key(s) in voice config for speaker '{speaker}': {', '.join(unknown_keys)}. "
            f"Allowed keys: {', '.join(sorted(_VOICE_PROFILE_KEYS))}."
        )

    raw_mode = data.get("mode", "design")
    if not isinstance(raw_mode, str):
        raise VoiceValidationError(
            f"Voice 'mode' for speaker '{speaker}' must be a string, got {raw_mode!r}."
        )
    mode_str = raw_mode.strip().lower()
    if mode_str not in {"design", "clone", "profile", "auto", "voice"}:
        raise VoiceValidationError(
            f"Invalid voice 'mode' {raw_mode!r} for speaker '{speaker}'; "
            "expected 'design', 'clone', 'profile', 'auto', or 'voice'."
        )
    mode = cast(VoiceMode, mode_str)

    raw_preset = data.get("preset")
    preset: str | None = None
    if raw_preset is not None:
        if not isinstance(raw_preset, str) or not raw_preset.strip():
            raise VoiceValidationError(
                f"Voice 'preset' for speaker '{speaker}' must be a non-empty string."
            )
        preset = raw_preset.strip()
        if known_presets is not None and preset not in known_presets:
            raise VoiceValidationError(
                f"Unknown voice preset {preset!r} for speaker '{speaker}'. "
                f"Available presets: {', '.join(sorted(known_presets))}."
            )

    raw_instruct = data.get("instruct")
    instruct: str | None = None
    if raw_instruct is not None:
        if not isinstance(raw_instruct, str) or not raw_instruct.strip():
            raise VoiceValidationError(
                f"Voice 'instruct' for speaker '{speaker}' must be a non-empty string."
            )
        instruct = raw_instruct.strip()
        if instruct_validator is not None:
            instruct = instruct_validator(instruct)

    raw_ref_audio = data.get("ref_audio")
    ref_audio: Path | None = None
    if raw_ref_audio is not None:
        if not isinstance(raw_ref_audio, (str, Path)) or not str(raw_ref_audio).strip():
            raise VoiceValidationError(
                f"Voice 'ref_audio' for speaker '{speaker}' must be a non-empty path."
            )
        ref_audio = resolve_relative_path(raw_ref_audio, base_dir)

    raw_ref_text = data.get("ref_text")
    ref_text: str | None = None
    if raw_ref_text is not None:
        if not isinstance(raw_ref_text, str) or not raw_ref_text.strip():
            raise VoiceValidationError(
                f"Voice 'ref_text' for speaker '{speaker}' must be a non-empty string."
            )
        ref_text = raw_ref_text.strip()

    raw_profile_path = data.get("profile_path")
    profile_path: Path | None = None
    if raw_profile_path is not None:
        if not isinstance(raw_profile_path, (str, Path)) or not str(raw_profile_path).strip():
            raise VoiceValidationError(
                f"Voice 'profile_path' for speaker '{speaker}' must be a non-empty path."
            )
        profile_path = resolve_relative_path(raw_profile_path, base_dir)

    raw_voice_id = data.get("voice_id")
    voice_id: str | None = None
    if raw_voice_id is not None:
        if not isinstance(raw_voice_id, str) or not raw_voice_id.strip():
            raise VoiceValidationError(
                f"Voice 'voice_id' for speaker '{speaker}' must be a non-empty string."
            )
        voice_id = raw_voice_id.strip()

    raw_provider_options = data.get("provider_options")
    provider_options: tuple[tuple[str, str], ...] = ()
    if raw_provider_options is not None:
        if isinstance(raw_provider_options, Mapping):
            opt_items: list[tuple[str, str]] = []
            for opt_k, opt_v in raw_provider_options.items():
                if not isinstance(opt_k, str) or not opt_k.strip():
                    raise VoiceValidationError(
                        f"Voice 'provider_options' key for speaker '{speaker}' must be a non-empty string."
                    )
                if not isinstance(opt_v, str):
                    raise VoiceValidationError(
                        f"Voice 'provider_options[{opt_k!r}]' for speaker '{speaker}' must be a string, "
                        f"got {type(opt_v).__name__}."
                    )
                opt_items.append((opt_k.strip(), opt_v))
            provider_options = tuple(sorted(opt_items))
        else:
            raise VoiceValidationError(
                f"Voice 'provider_options' for speaker '{speaker}' must be a mapping of strings, "
                f"got {type(raw_provider_options).__name__}."
            )

    raw_language = data.get("language")
    language: str | None = None
    if raw_language is not None:
        if not isinstance(raw_language, str) or not raw_language.strip():
            raise VoiceValidationError(
                f"Voice 'language' for speaker '{speaker}' must be a non-empty string."
            )
        language = raw_language.strip()

    raw_speed = data.get("speed")
    speed: float | None = None
    if raw_speed is not None:
        if not _is_real_number(raw_speed):
            raise VoiceValidationError(
                f"Voice 'speed' for speaker '{speaker}' must be a number, got {raw_speed!r}."
            )
        speed = float(raw_speed)

    raw_seed = data.get("seed")
    seed: int | None = None
    if raw_seed is not None:
        if not _is_strict_int(raw_seed):
            raise VoiceValidationError(
                f"Voice 'seed' for speaker '{speaker}' must be an integer, got {raw_seed!r}."
            )
        seed = raw_seed

    lock_voice_raw = data.get("lock_voice", True)
    if not isinstance(lock_voice_raw, bool):
        raise VoiceValidationError(
            f"Voice 'lock_voice' for speaker '{speaker}' must be a bool, got {lock_voice_raw!r}."
        )

    denoise_raw = data.get("denoise", default_denoise)
    if not isinstance(denoise_raw, bool):
        raise VoiceValidationError(
            f"Voice 'denoise' for speaker '{speaker}' must be a bool, got {denoise_raw!r}."
        )

    return VoiceProfile(
        mode=mode,
        instruct=instruct,
        ref_audio=ref_audio,
        ref_text=ref_text,
        profile_path=profile_path,
        preset=preset,
        language=language,
        speed=speed,
        seed=seed,
        lock_voice=lock_voice_raw,
        denoise=denoise_raw,
        voice_id=voice_id,
        provider_options=provider_options,
    )


def load_voices_file(
    path: Path | str,
    *,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    default_denoise: bool = True,
    defer_preset_validation: bool = False,
) -> dict[str, VoiceProfile]:
    """Load a YAML or JSON speaker-voice mapping file, resolving paths against its directory."""
    file_path = Path(path)
    if not file_path.is_file():
        raise ConfigurationError(f"Voices file not found: {file_path.resolve()}")

    suffix = file_path.suffix.lower()
    raw_text = file_path.read_text(encoding="utf-8-sig")

    loaded: Any
    if suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Failed to parse YAML voices file {file_path}: {exc}"
            ) from exc
    elif suffix == ".json":
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Failed to parse JSON voices file {file_path}: {exc}"
            ) from exc
    else:
        raise ConfigurationError(
            f"Unsupported voices file format {file_path.suffix!r}; expected .yaml, .yml, or .json."
        )

    if loaded is None:
        return {}
    if not isinstance(loaded, dict):
        raise ConfigurationError(
            f"Voices file {file_path} must contain a mapping of speaker names to voice configs."
        )

    # Support optional top-level {"voices": {Speaker: {...}}} wrapper.
    mapping: Mapping[str, Any] = loaded
    if set(loaded.keys()) == {"voices"} and isinstance(loaded["voices"], dict):
        inner = loaded["voices"]
        is_single_profile = (
            bool(inner)
            and set(inner.keys()) <= _VOICE_PROFILE_KEYS
            and any(
                key in inner
                for key in ("mode", "preset", "instruct", "ref_audio", "profile_path", "voice_id")
            )
        )
        if not is_single_profile:
            mapping = inner

    base_dir = file_path.resolve().parent
    result: dict[str, VoiceProfile] = {}
    for raw_speaker, voice_entry in mapping.items():
        if not isinstance(raw_speaker, str) or not raw_speaker.strip():
            raise ConfigurationError(
                f"Invalid speaker key {raw_speaker!r} in voices file {file_path}."
            )
        speaker = raw_speaker.strip()
        result[speaker] = parse_voice_dict(
            speaker,
            voice_entry,
            base_dir=base_dir,
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            default_denoise=default_denoise,
            defer_preset_validation=defer_preset_validation,
        )
    return result


def validate_voice_profile(
    profile: VoiceProfile,
    *,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    check_files: bool = False,
    supported_modes: Collection[str] | None = None,
) -> VoiceProfile:
    """Validate mode/preset membership, optional closed-vocab instruct, and optional file existence."""
    if not isinstance(profile, VoiceProfile):
        raise VoiceValidationError(f"Expected VoiceProfile instance, got {type(profile).__name__}.")

    if supported_modes is not None and profile.mode not in supported_modes:
        raise VoiceValidationError(
            f"Unsupported voice mode {profile.mode!r}; "
            f"supported modes: {', '.join(sorted(supported_modes))}."
        )

    if (
        profile.preset is not None
        and known_presets is not None
        and profile.preset not in known_presets
    ):
        available = ", ".join(sorted(known_presets)) if known_presets else "(none)"
        raise VoiceValidationError(
            f"Unknown voice preset {profile.preset!r}. Available presets: {available}."
        )

    updated = profile
    if profile.instruct is not None and instruct_validator is not None:
        canonical = instruct_validator(profile.instruct)
        if canonical != profile.instruct:
            updated = replace(profile, instruct=canonical)

    if check_files:
        if updated.ref_audio is not None and not updated.ref_audio.is_file():
            raise VoiceValidationError(f"Reference audio file not found: {updated.ref_audio}")
        if updated.profile_path is not None and not updated.profile_path.is_file():
            raise VoiceValidationError(f"Voice profile file not found: {updated.profile_path}")

    return updated


def resolve_target_lufs(configured_lufs: float | None, *, channels: int) -> float:
    """Return configured LUFS target or channel-aware broadcast default (-16 stereo / -19 mono)."""
    if not _is_strict_int(channels) or channels not in (1, 2):
        raise ConfigurationError(f"Unsupported channel count {channels!r}; expected 1 or 2.")
    if configured_lufs is not None:
        return _validate_float_range(configured_lufs, name="target_lufs", low=-30.0, high=-6.0)
    return -16.0 if channels == 2 else -19.0


@dataclass(frozen=True)
class ResolvedConfig:
    """Fully resolved episode and per-turn runtime configuration."""

    provider: str
    model: str
    device: str
    dtype: str
    language: str | None
    speed: float
    pause_scale: float
    denoise_override: bool | None
    default_denoise: bool
    intro_music: Path | None
    outro_music: Path | None
    background_music: Path | None
    bg_music_db: float
    target_lufs: float | None
    num_step: int
    jobs: int
    guidance_scale: float
    seed: int | None
    normalize_text: bool
    sample_rate: SampleRateOption
    channels: ChannelsOption
    cache_dir: Path
    use_cache: bool
    on_error: OnErrorPolicy
    chapter_split: bool
    voices: dict[str, VoiceProfile]

    def effective_target_lufs(self, channels: int) -> float:
        """Resolve effective integrated loudness target for the final channel count."""
        return resolve_target_lufs(self.target_lufs, channels=channels)

    def resolve_turn_speed(self, turn: ScriptTurn) -> float:
        """Precedence: @speed -> VoiceProfile.speed -> CLI -> frontmatter -> env -> 1.0."""
        if turn.speed is not None:
            return turn.speed
        profile = self.voices.get(turn.speaker)
        if profile is not None and profile.speed is not None:
            return profile.speed
        return self.speed

    def resolve_turn_language(self, turn: ScriptTurn) -> str | None:
        """Precedence: @lang -> VoiceProfile.language -> CLI -> frontmatter/header -> env -> None."""
        if turn.language is not None:
            return turn.language
        profile = self.voices.get(turn.speaker)
        if profile is not None and profile.language is not None:
            return profile.language
        return self.language

    def resolve_turn_denoise(self, speaker: str) -> bool:
        """Precedence: CLI --denoise/--no-denoise -> VoiceProfile.denoise -> frontmatter -> True."""
        if self.denoise_override is not None:
            return self.denoise_override
        profile = self.voices.get(speaker)
        if profile is not None:
            return profile.denoise
        return self.default_denoise


def _resolve_music_override(
    cli_overrides: Mapping[str, Any],
    key: Literal["intro_music", "outro_music", "background_music"],
    script_value: Path | None,
    cli_base_dir: Path | None,
) -> Path | None:
    if key in cli_overrides and cli_overrides[key] is not None:
        val = cli_overrides[key]
        if not isinstance(val, (str, Path)):
            raise ConfigurationError(
                f"Invalid CLI override '{key}': {val!r}; expected str, Path, or 'none'."
            )
        raw_val = str(val).strip()
        if raw_val.lower() == "none":
            return None
        if not raw_val:
            raise ConfigurationError(f"CLI override '{key}' cannot be empty.")
        return resolve_relative_path(raw_val, cli_base_dir)
    return script_value


def _pick_cli(cli_overrides: Mapping[str, Any], key: str) -> Any:
    if key in cli_overrides and cli_overrides[key] is not None:
        return cli_overrides[key]
    return None


def resolve_config(
    cli_overrides: Mapping[str, Any],
    script: ParsedScript,
    env_settings: PodgenSettings,
    *,
    cli_voices: Mapping[str, VoiceProfile] | None = None,
    cast_voices: Mapping[str, VoiceProfile] | None = None,
    cli_base_dir: Path | None = None,
    auto_voice_mode: Literal["builtin_presets", "auto"] | None = None,
) -> ResolvedConfig:
    """Resolve full 6-level configuration precedence without clobbering lower levels.

    Keys omitted from ``cli_overrides`` (or set to ``None``) NEVER override frontmatter,
    script headers, or environment settings.
    """
    raw_provider = _pick_cli(cli_overrides, "provider")
    provider = (
        raw_provider.strip().lower()
        if isinstance(raw_provider, str) and raw_provider.strip()
        else env_settings.provider
    )
    if raw_provider is not None and (not isinstance(raw_provider, str) or not raw_provider.strip()):
        raise ConfigurationError(f"Invalid provider override: {raw_provider!r}.")

    raw_model = _pick_cli(cli_overrides, "model")
    if raw_model is not None and (not isinstance(raw_model, str) or not raw_model.strip()):
        raise ConfigurationError(f"Invalid model override: {raw_model!r}.")
    model = raw_model.strip() if isinstance(raw_model, str) else env_settings.model

    raw_device = _pick_cli(cli_overrides, "device")
    if raw_device is not None:
        if not isinstance(raw_device, str) or raw_device.strip().lower() not in _VALID_DEVICES:
            raise ConfigurationError(
                f"Invalid device {raw_device!r}; expected one of {sorted(_VALID_DEVICES)}."
            )
        device = raw_device.strip().lower()
    else:
        device = env_settings.device

    raw_dtype = _pick_cli(cli_overrides, "dtype")
    if raw_dtype is not None:
        if not isinstance(raw_dtype, str) or raw_dtype.strip().lower() not in _VALID_DTYPES:
            raise ConfigurationError(
                f"Invalid dtype {raw_dtype!r}; expected one of {sorted(_VALID_DTYPES)}."
            )
        dtype = raw_dtype.strip().lower()
    else:
        dtype = env_settings.dtype

    raw_lang = _pick_cli(cli_overrides, "language")
    if raw_lang is not None:
        if not isinstance(raw_lang, str) or not raw_lang.strip():
            raise ConfigurationError(f"Invalid language override: {raw_lang!r}.")
        language: str | None = raw_lang.strip()
    elif script.metadata.language is not None:
        language = script.metadata.language
    else:
        language = env_settings.language

    raw_speed = _pick_cli(cli_overrides, "speed")
    if raw_speed is not None:
        speed = _validate_float_range(raw_speed, name="speed", low=0.25, high=4.0)
    elif script.metadata.speed is not None:
        speed = script.metadata.speed
    else:
        speed = env_settings.speed

    raw_pause_scale = _pick_cli(cli_overrides, "pause_scale")
    if raw_pause_scale is not None:
        pause_scale = _validate_float_range(raw_pause_scale, name="pause_scale", low=0.0, high=10.0)
    elif script.metadata.pause_scale is not None:
        pause_scale = script.metadata.pause_scale
    else:
        pause_scale = env_settings.pause_scale

    raw_denoise = _pick_cli(cli_overrides, "denoise")
    if raw_denoise is not None and not isinstance(raw_denoise, bool):
        raise ConfigurationError(f"Invalid denoise override: {raw_denoise!r}; expected bool.")
    denoise_override: bool | None = raw_denoise
    default_denoise = script.metadata.denoise if script.metadata.denoise is not None else True

    intro_music = _resolve_music_override(
        cli_overrides, "intro_music", script.metadata.intro_music, cli_base_dir
    )
    outro_music = _resolve_music_override(
        cli_overrides, "outro_music", script.metadata.outro_music, cli_base_dir
    )
    background_music = _resolve_music_override(
        cli_overrides, "background_music", script.metadata.background_music, cli_base_dir
    )

    raw_bg_db = _pick_cli(cli_overrides, "bg_music_db")
    bg_music_db = (
        _validate_float_range(raw_bg_db, name="bg_music_db", low=-48.0, high=0.0)
        if raw_bg_db is not None
        else -18.0
    )

    raw_target_lufs = _pick_cli(cli_overrides, "target_lufs")
    if raw_target_lufs is not None:
        target_lufs: float | None = _validate_float_range(
            raw_target_lufs, name="target_lufs", low=-30.0, high=-6.0
        )
    elif script.metadata.target_lufs is not None:
        target_lufs = script.metadata.target_lufs
    else:
        target_lufs = env_settings.target_lufs

    raw_num_step = _pick_cli(cli_overrides, "num_step")
    num_step = (
        _validate_int_range(raw_num_step, name="num_step", low=1, high=256)
        if raw_num_step is not None
        else env_settings.num_step
    )

    raw_jobs = _pick_cli(cli_overrides, "jobs")
    jobs = (
        _validate_int_range(raw_jobs, name="jobs", low=1, high=32)
        if raw_jobs is not None
        else env_settings.jobs
    )

    raw_guidance = _pick_cli(cli_overrides, "guidance_scale")
    guidance_scale = (
        _validate_float_range(raw_guidance, name="guidance_scale", low=0.0, high=20.0)
        if raw_guidance is not None
        else 2.0
    )

    raw_seed = _pick_cli(cli_overrides, "seed")
    seed: int | None = (
        _validate_int_range(raw_seed, name="seed", low=0) if raw_seed is not None else None
    )

    raw_norm = _pick_cli(cli_overrides, "normalize_text")
    if raw_norm is not None and not isinstance(raw_norm, bool):
        raise ConfigurationError(f"Invalid normalize_text override: {raw_norm!r}; expected bool.")
    normalize_text = bool(raw_norm) if raw_norm is not None else False

    raw_sr = _pick_cli(cli_overrides, "sample_rate")
    if raw_sr is not None:
        sr_str = str(raw_sr).strip().lower()
        if sr_str not in _VALID_SAMPLE_RATES:
            raise ConfigurationError(
                f"Invalid sample_rate {raw_sr!r}; expected one of {sorted(_VALID_SAMPLE_RATES)}."
            )
        sample_rate = cast(SampleRateOption, sr_str)
    else:
        sample_rate = "auto"

    raw_ch = _pick_cli(cli_overrides, "channels")
    if raw_ch is not None:
        ch_str = str(raw_ch).strip().lower()
        if ch_str not in _VALID_CHANNELS:
            raise ConfigurationError(
                f"Invalid channels {raw_ch!r}; expected one of {sorted(_VALID_CHANNELS)}."
            )
        channels = cast(ChannelsOption, ch_str)
    else:
        channels = "auto"

    raw_cache_dir = _pick_cli(cli_overrides, "cache_dir")
    if raw_cache_dir is not None:
        if not isinstance(raw_cache_dir, (str, Path)) or not str(raw_cache_dir).strip():
            raise ConfigurationError(f"Invalid cache_dir override: {raw_cache_dir!r}.")
        cache_dir = Path(str(raw_cache_dir).strip())
    else:
        cache_dir = env_settings.cache_dir

    raw_no_cache = _pick_cli(cli_overrides, "no_cache")
    raw_use_cache = _pick_cli(cli_overrides, "use_cache")
    if raw_no_cache is not None:
        if not isinstance(raw_no_cache, bool):
            raise ConfigurationError(f"Invalid no_cache override: {raw_no_cache!r}; expected bool.")
        use_cache = not raw_no_cache
    elif raw_use_cache is not None:
        if not isinstance(raw_use_cache, bool):
            raise ConfigurationError(
                f"Invalid use_cache override: {raw_use_cache!r}; expected bool."
            )
        use_cache = raw_use_cache
    else:
        use_cache = True

    raw_on_error = _pick_cli(cli_overrides, "on_error")
    if raw_on_error is not None:
        if not isinstance(raw_on_error, str) or raw_on_error.strip().lower() not in _VALID_ON_ERROR:
            raise ConfigurationError(
                f"Invalid on_error {raw_on_error!r}; expected one of {sorted(_VALID_ON_ERROR)}."
            )
        on_error = cast(OnErrorPolicy, raw_on_error.strip().lower())
    else:
        on_error = "fail"

    raw_split = _pick_cli(cli_overrides, "chapter_split")
    if raw_split is not None and not isinstance(raw_split, bool):
        raise ConfigurationError(f"Invalid chapter_split override: {raw_split!r}; expected bool.")
    chapter_split = bool(raw_split) if raw_split is not None else False

    # Merge voice precedence: CLI --voice > CLI --voices cast.yaml > frontmatter > auto-preset cycle.
    merged_voices: dict[str, VoiceProfile] = dict(script.voices)
    if cast_voices is not None:
        merged_voices.update(cast_voices)
    if cli_voices is not None:
        merged_voices.update(cli_voices)

    effective_auto_mode = (
        auto_voice_mode
        if auto_voice_mode is not None
        else ("builtin_presets" if provider in {"omnivoice", "fake"} else "auto")
    )
    for idx, speaker in enumerate(script.speakers):
        if speaker not in merged_voices:
            if effective_auto_mode == "builtin_presets":
                merged_voices[speaker] = VoiceProfile(
                    mode="design",
                    preset=select_auto_preset(idx, language),
                    denoise=default_denoise,
                )
            else:
                merged_voices[speaker] = VoiceProfile(
                    mode="auto",
                    denoise=default_denoise,
                )

    return ResolvedConfig(
        provider=provider,
        model=model,
        device=device,
        dtype=dtype,
        language=language,
        speed=speed,
        pause_scale=pause_scale,
        denoise_override=denoise_override,
        default_denoise=default_denoise,
        intro_music=intro_music,
        outro_music=outro_music,
        background_music=background_music,
        bg_music_db=bg_music_db,
        target_lufs=target_lufs,
        num_step=num_step,
        jobs=jobs,
        guidance_scale=guidance_scale,
        seed=seed,
        normalize_text=normalize_text,
        sample_rate=sample_rate,
        channels=channels,
        cache_dir=cache_dir,
        use_cache=use_cache,
        on_error=on_error,
        chapter_split=chapter_split,
        voices=merged_voices,
    )


__all__ = [
    "BUILTIN_PRESET_NAMES",
    "DEFAULT_AUTO_CYCLE",
    "NEUTRAL_AUTO_CYCLE",
    "SPECIALTY_PRESET_NAMES",
    "PodgenSettings",
    "ResolvedConfig",
    "load_settings",
    "load_voices_file",
    "parse_voice_dict",
    "parse_voice_spec",
    "resolve_config",
    "resolve_relative_path",
    "resolve_target_lufs",
    "select_auto_preset",
    "validate_voice_profile",
]
