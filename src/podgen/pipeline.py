"""Podcast generation pipeline orchestrator: validation, voice locking, caching, DSP, export."""

from __future__ import annotations

import contextlib
import inspect
import json
import logging
import os
import re
import shutil
import threading
import uuid
from collections.abc import Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal, NoReturn

import soundfile as sf

from podgen.audio import (
    QC_PROFILES,
    SUPPORTED_EXPORT_FORMATS,
    AudioBuffer,
    MixConfig,
    SfxAudio,
    TimelineItem,
    TurnAnomaly,
    TurnAudio,
    evaluate_qc,
    export_audio,
    inspect_turn_audio,
    load_audio,
    mix_podcast,
    time_stretch,
)
from podgen.cache import CACHE_SCHEMA_VERSION, PodgenCache, compute_prompt_key, compute_turn_key
from podgen.config import (
    PodgenSettings,
    ResolvedConfig,
    load_settings,
    load_voices_file,
    resolve_config,
    resolve_relative_path,
    validate_voice_profile,
)
from podgen.exceptions import (
    AudioExportError,
    AudioProcessingError,
    ConfigurationError,
    ScriptParseError,
    TTSSynthesisError,
    VoiceValidationError,
)
from podgen.lexicon import apply_lexicon, load_lexicon_file, merge_lexicons
from podgen.models import (
    ChannelsOption,
    ChapterItem,
    ExecutionPlan,
    OnErrorPolicy,
    ParsedScript,
    PauseItem,
    PipelineResult,
    ProgressCallback,
    ProgressEvent,
    SampleRateOption,
    ScriptItem,
    ScriptTurn,
    SfxItem,
    SpeakerPlan,
    SynthesisRequest,
    SynthesizedAudio,
    TurnError,
    TurnPlan,
    ValidationReport,
    VoiceHandle,
    VoicePreset,
    VoiceProfile,
)
from podgen.parser import (
    BRACKET_SPAN_RE,
    NONVERBAL_TAGS,
    is_valid_cmu_bracket,
    parse_script,
    validate_script,
)
from podgen.transcripts import (
    export_show_notes,
    export_transcripts,
    normalize_transcript_formats,
)
from podgen.tts import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    OPENAI_VOICE_PRESETS,
    VOICE_PRESETS,
    AnchorSelection,
    OpenAICompatTTSProvider,
    ProviderCapabilities,
    ProviderRegistry,
    TTSProvider,
    adapt_instruct_for_language,
    count_cjk_chars,
    count_words,
    derive_anchor_seed,
    derive_turn_seed,
    get_provider_capabilities,
    is_cjk_text,
    select_anchor_for_speaker,
    strip_bracket_tags,
    validate_instruct,
)

logger = logging.getLogger("podgen.pipeline")

_VOICE_VALIDATION_CODES: frozenset[str] = frozenset(
    {"UNKNOWN_PRESET", "INVALID_INSTRUCT", "UNSUPPORTED_VOICE_MODE"}
)
_OMNIVOICE_DEFAULT_MODEL = "k2-fsa/OmniVoice"
_DEFAULT_SPEECH_SAMPLE_RATE = 24000
_TEXT_PREVIEW_MAX_CHARS = 80
_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")


@dataclass(frozen=True)
class PipelineConfig:
    """Configuration overrides for :class:`PodcastPipeline` (``None`` fields preserve lower precedence)."""

    output_path: Path | str | None = None
    provider: str | None = None
    voices: Mapping[str, VoiceProfile] | None = None
    speed: float | None = None
    pause_scale: float | None = None
    target_lufs: float | None = None
    bg_music_db: float | None = None
    intro_music: Path | str | None = None
    outro_music: Path | str | None = None
    background_music: Path | str | None = None
    sample_rate: SampleRateOption | int | None = None
    channels: ChannelsOption | int | None = None
    chapter_split: bool | None = None
    save_voices_dir: Path | str | None = None
    cache_dir: Path | str | None = None
    no_cache: bool | None = None
    on_error: OnErrorPolicy | None = None
    seed: int | None = None
    language: str | None = None
    denoise: bool | None = None
    num_step: int | None = None
    jobs: int | None = None
    guidance_scale: float | None = None
    normalize_text: bool | None = None
    model: str | None = None
    device: str | None = None
    dtype: str | None = None
    asr_model: str | None = None
    asr_device: str | None = None
    voices_file: Path | str | None = None
    transcript_formats: tuple[str, ...] | None = None
    show_notes_path: Path | str | None = None
    qc_retry_attempts: int = 0
    qc_profile: str | None = None
    qc_report_path: Path | str | None = None
    qc_strict: bool = False
    turns_slice: str | None = None
    chapter_filter: str | None = None
    turn_seeds: Mapping[int, int] | None = None
    lexicon_path: Path | str | None = None
    pronunciations: Mapping[str, str] | None = None


def slugify_chapter_title(title: str) -> str:
    """Convert a chapter title into a safe, Unicode-aware, max-48-char filename slug."""
    raw = re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")
    slug = raw[:48].rstrip("-")
    return slug or "chapter"


def parse_turns_slice(spec: str, total_turns: int) -> set[int]:
    """Parse 1-based inclusive turn specs (e.g. ``'5'``, ``'2-4'``, ``'1,3-5'``) into 0-based indices."""
    if not isinstance(spec, str) or not spec.strip():
        raise ConfigurationError(
            "Invalid '--turns' specification: value must be a non-empty string."
        )
    if isinstance(total_turns, bool) or not isinstance(total_turns, int) or total_turns < 1:
        raise ConfigurationError(
            f"Cannot apply '--turns' slice to a script with {total_turns} turn(s)."
        )

    selected: set[int] = set()
    for raw_part in spec.split(","):
        part = raw_part.strip()
        if not part:
            raise ConfigurationError(f"Invalid '--turns' specification {spec!r}: empty segment.")
        if "-" in part:
            bounds = part.split("-")
            if len(bounds) != 2:
                raise ConfigurationError(
                    f"Invalid '--turns' range {part!r}; expected '<start>-<end>'."
                )
            start_str = bounds[0].strip()
            end_str = bounds[1].strip()
            if (
                _ASCII_DIGITS_RE.fullmatch(start_str) is None
                or _ASCII_DIGITS_RE.fullmatch(end_str) is None
            ):
                raise ConfigurationError(
                    f"Invalid '--turns' range {part!r}; bounds must be positive integers."
                )
            start_num = int(start_str)
            end_num = int(end_str)
            if start_num < 1 or end_num < 1:
                raise ConfigurationError(f"Turn range {part!r} must use 1-based indices >= 1.")
            if start_num > end_num:
                raise ConfigurationError(
                    f"Invalid '--turns' range {part!r}: start ({start_num}) > end ({end_num})."
                )
            if end_num > total_turns:
                raise ConfigurationError(
                    f"Turn range {part!r} exceeds script turn count ({total_turns}); "
                    f"valid range is 1..{total_turns}."
                )
            selected.update(range(start_num - 1, end_num))
        else:
            if _ASCII_DIGITS_RE.fullmatch(part) is None:
                raise ConfigurationError(
                    f"Invalid '--turns' token {part!r}; expected positive integer or '<start>-<end>'."
                )
            turn_num = int(part)
            if turn_num < 1 or turn_num > total_turns:
                raise ConfigurationError(
                    f"Turn index {turn_num} is out of bounds for script with {total_turns} turn(s) "
                    f"(valid range is 1..{total_turns})."
                )
            selected.add(turn_num - 1)

    if not selected:
        raise ConfigurationError(f"Invalid '--turns' specification {spec!r}: no turns selected.")
    return selected


def resolve_chapter_slice(
    chapter_filter: str,
    items: Sequence[ScriptItem],
) -> tuple[set[int], tuple[int, int]]:
    """Resolve a chapter filter (title or 1-based index) to ``(0-based turn indices, (start, end))``."""
    if not isinstance(chapter_filter, str) or not chapter_filter.strip():
        raise ConfigurationError("Invalid '--chapter' filter: value must be a non-empty string.")

    needle = chapter_filter.strip()
    needle_lower = needle.lower()

    chapter_positions: list[tuple[int, ChapterItem]] = [
        (idx, item) for idx, item in enumerate(items) if isinstance(item, ChapterItem)
    ]
    if not chapter_positions:
        raise ConfigurationError(
            f"Cannot select chapter {chapter_filter!r}: script declares no @chapter markers."
        )

    item_to_turn_idx: dict[int, int] = {}
    turn_counter = 0
    for idx, item in enumerate(items):
        if isinstance(item, ScriptTurn):
            item_to_turn_idx[idx] = turn_counter
            turn_counter += 1

    first_ch_idx = chapter_positions[0][0]
    has_opening_turns = any(idx < first_ch_idx for idx in item_to_turn_idx)

    matched_span: tuple[int, int] | None = None

    # 1. Exact case-insensitive match against declared chapter titles.
    for pos, (start_idx, ch_item) in enumerate(chapter_positions):
        if ch_item.title.strip().lower() == needle_lower:
            end_idx = (
                chapter_positions[pos + 1][0] if pos + 1 < len(chapter_positions) else len(items)
            )
            matched_span = (start_idx, end_idx)
            break

    # 2. 1-based declared chapter index (or '0' for pre-chapter opening turns).
    if matched_span is None and _ASCII_DIGITS_RE.fullmatch(needle) is not None:
        ch_num = int(needle)
        if 1 <= ch_num <= len(chapter_positions):
            start_idx = chapter_positions[ch_num - 1][0]
            end_idx = (
                chapter_positions[ch_num][0] if ch_num < len(chapter_positions) else len(items)
            )
            matched_span = (start_idx, end_idx)
        elif ch_num == 0 and has_opening_turns:
            matched_span = (0, first_ch_idx)

    # 3. Optional 'opening' alias when pre-chapter turns exist.
    if matched_span is None and needle_lower == "opening" and has_opening_turns:
        matched_span = (0, first_ch_idx)

    if matched_span is None:
        available = ", ".join(
            f"{i}: {ch.title!r}" for i, (_, ch) in enumerate(chapter_positions, start=1)
        )
        if has_opening_turns:
            available = f"0: 'Opening', {available}"
        raise ConfigurationError(
            f"Chapter {chapter_filter!r} not found. Available chapters: {available}."
        )

    span_start, span_end = matched_span
    turn_indices = {
        t_idx for item_idx, t_idx in item_to_turn_idx.items() if span_start <= item_idx < span_end
    }
    if not turn_indices:
        raise ConfigurationError(
            f"Chapter {chapter_filter!r} contains no dialogue turns to synthesize."
        )
    return turn_indices, (span_start, span_end)


def _validate_turn_seeds(
    turn_seeds: Mapping[int, int] | None,
    total_turns: int,
) -> dict[int, int]:
    if turn_seeds is None:
        return {}
    if not isinstance(turn_seeds, Mapping):
        raise ConfigurationError(
            f"PipelineConfig 'turn_seeds' must be a mapping of 1-based turn index to seed, "
            f"got {type(turn_seeds).__name__}."
        )
    validated: dict[int, int] = {}
    for raw_turn, raw_seed in turn_seeds.items():
        if isinstance(raw_turn, bool) or not isinstance(raw_turn, int):
            raise ConfigurationError(
                f"Invalid turn_seeds turn index {raw_turn!r}; expected 1-based integer."
            )
        if raw_turn < 1 or raw_turn > total_turns:
            raise ConfigurationError(
                f"turn_seeds index {raw_turn} is out of bounds for script with {total_turns} "
                f"turn(s) (valid range is 1..{total_turns})."
            )
        if isinstance(raw_seed, bool) or not isinstance(raw_seed, int) or raw_seed < 0:
            raise ConfigurationError(
                f"Invalid seed {raw_seed!r} for turn {raw_turn}; expected non-negative integer."
            )
        validated[raw_turn] = raw_seed
    return validated


def _compute_turns_item_indices(
    items: Sequence[ScriptItem],
    selected_turn_indices: frozenset[int],
) -> frozenset[int]:
    """Select item indices spanning first..last selected ScriptTurn (excluding unselected turns)."""
    turn_item_positions: dict[int, int] = {}
    turn_idx = 0
    for item_idx, item in enumerate(items):
        if isinstance(item, ScriptTurn):
            turn_item_positions[turn_idx] = item_idx
            turn_idx += 1

    first_item_idx = min(turn_item_positions[ti] for ti in selected_turn_indices)
    last_item_idx = max(turn_item_positions[ti] for ti in selected_turn_indices)

    selected_items: set[int] = set()
    curr_turn_idx = 0
    for item_idx, item in enumerate(items):
        is_turn = isinstance(item, ScriptTurn)
        if first_item_idx <= item_idx <= last_item_idx and (
            not is_turn or curr_turn_idx in selected_turn_indices
        ):
            selected_items.add(item_idx)
        if is_turn:
            curr_turn_idx += 1
    return frozenset(selected_items)


def _merge_pipeline_configs(
    base: PipelineConfig, override: PipelineConfig | None
) -> PipelineConfig:
    if override is None:
        return base
    merged: dict[str, Any] = {}
    for field_name in base.__dataclass_fields__:
        val = getattr(override, field_name)
        if field_name == "qc_retry_attempts":
            base_val = getattr(base, field_name)
            merged[field_name] = val if (isinstance(val, bool) or val != 0) else base_val
        elif field_name == "qc_strict":
            base_val = getattr(base, field_name)
            merged[field_name] = val if (not isinstance(val, bool) or val) else base_val
        else:
            merged[field_name] = val if val is not None else getattr(base, field_name)
    return PipelineConfig(**merged)


def _config_to_overrides(cfg: PipelineConfig) -> dict[str, Any]:
    override_keys = (
        "provider",
        "model",
        "device",
        "dtype",
        "language",
        "speed",
        "pause_scale",
        "denoise",
        "intro_music",
        "outro_music",
        "background_music",
        "bg_music_db",
        "target_lufs",
        "num_step",
        "jobs",
        "guidance_scale",
        "seed",
        "normalize_text",
        "sample_rate",
        "channels",
        "cache_dir",
        "no_cache",
        "on_error",
        "chapter_split",
    )
    out: dict[str, Any] = {}
    for key in override_keys:
        val = getattr(cfg, key)
        if val is not None:
            if key == "channels":
                if isinstance(val, bool):
                    raise ConfigurationError(f"Invalid channels value: {val!r}.")
                if isinstance(val, int):
                    if val == 1:
                        val = "mono"
                    elif val == 2:
                        val = "stereo"
                    else:
                        raise ConfigurationError(
                            f"Invalid channels value {val!r}; expected 1, 2, 'auto', 'mono', or 'stereo'."
                        )
            out[key] = val
    return out


def _safe_speaker_filename(speaker: str, used_stems: set[str], *, ext: str = ".pt") -> str:
    base = re.sub(r"[^\w\-]+", "_", speaker, flags=re.UNICODE).strip("_") or "speaker"
    candidate = base
    suffix_idx = 2
    while candidate in used_stems:
        candidate = f"{base}_{suffix_idx}"
        suffix_idx += 1
    used_stems.add(candidate)
    norm_ext = ext.strip() or ".pt"
    if not norm_ext.startswith("."):
        norm_ext = f".{norm_ext}"
    return f"{candidate}{norm_ext}"


def _atomic_copy_file(src: Path, dst: Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp_dst = dst.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{dst.name}"
    try:
        shutil.copyfile(src, tmp_dst)
        os.replace(tmp_dst, dst)
    except OSError:
        with contextlib.suppress(OSError):
            if tmp_dst.exists():
                tmp_dst.unlink()
        raise


def _atomic_write_text(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{path.name}"
    try:
        tmp_path.write_text(text, encoding="utf-8")
        os.replace(tmp_path, path)
    except OSError as exc:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise AudioExportError(f"Failed to write file '{path}': {exc}") from exc
    return path


def _is_whisper_profile(profile: VoiceProfile, canonical_instruct: str | None) -> bool:
    if profile.preset == "whisper_female":
        return True
    if profile.instruct and ("whisper" in profile.instruct.lower() or "耳语" in profile.instruct):
        return True
    return bool(
        canonical_instruct
        and ("whisper" in canonical_instruct.lower() or "耳语" in canonical_instruct)
    )


def _create_provider_from_registry(
    registry: ProviderRegistry,
    resolved: ResolvedConfig,
    cfg: PipelineConfig,
    *,
    explicit_model: bool = False,
) -> TTSProvider:
    provider_cls = registry.get(resolved.provider)
    candidate_kwargs: dict[str, Any] = {
        "device": resolved.device,
        "dtype": resolved.dtype,
        "asr_model": cfg.asr_model,
        "asr_device": cfg.asr_device,
        "num_step": resolved.num_step,
        "guidance_scale": resolved.guidance_scale,
        "normalize_text": resolved.normalize_text,
    }
    if (
        resolved.provider in {"omnivoice", "fake"}
        or explicit_model
        or resolved.model != _OMNIVOICE_DEFAULT_MODEL
    ):
        candidate_kwargs["model_id"] = resolved.model

    try:
        sig = inspect.signature(provider_cls.__init__)
    except (TypeError, ValueError):
        return registry.create(resolved.provider)

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return registry.create(resolved.provider, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return registry.create(resolved.provider, **filtered)


def _canonical_instruct_for_profile(
    profile: VoiceProfile,
    *,
    provider_presets: Mapping[str, VoicePreset] = VOICE_PRESETS,
    is_omnivoice_family: bool = True,
) -> str | None:
    if profile.preset is not None:
        if profile.preset not in provider_presets:
            available = ", ".join(sorted(provider_presets)) if provider_presets else "(none)"
            raise VoiceValidationError(
                f"Unknown voice preset {profile.preset!r}. Available presets: {available}."
            )
        return provider_presets[profile.preset].instruct
    if profile.instruct is not None:
        return (
            validate_instruct(profile.instruct) if is_omnivoice_family else profile.instruct.strip()
        )
    return None


def _sanitize_turn_text_for_provider(
    text: str,
    caps: ProviderCapabilities,
    *,
    provider_name: str,
    speaker: str,
    turn_index: int,
) -> str:
    if caps.supports_nonverbal_tags and caps.supports_phonemes:
        return text
    if not BRACKET_SPAN_RE.search(text):
        return text

    if not caps.supports_nonverbal_tags and not caps.supports_phonemes:
        cleaned = strip_bracket_tags(text)
    else:

        def _replace_span(match: re.Match[str]) -> str:
            span = match.group(0)
            if span in NONVERBAL_TAGS:
                return span if caps.supports_nonverbal_tags else " "
            if is_valid_cmu_bracket(span):
                return span if caps.supports_phonemes else " "
            return " "

        cleaned = " ".join(BRACKET_SPAN_RE.sub(_replace_span, text).split()).strip()

    if cleaned != text:
        logger.warning(
            "Provider '%s' does not support inline bracket tags; stripped unsupported tags "
            "for speaker '%s' (turn %d).",
            provider_name,
            speaker,
            turn_index,
        )
        if cleaned:
            return cleaned
    return text


def _require_and_load_asset(
    path: Path,
    *,
    label: str,
    line: int | None = None,
    source_path: Path | None = None,
) -> AudioBuffer:
    if not path.is_file():
        raise ScriptParseError(f"Missing {label} audio file: {path}", line=line, path=source_path)
    try:
        return load_audio(path)
    except FileNotFoundError as exc:
        raise ScriptParseError(
            f"Missing {label} audio file: {path}", line=line, path=source_path
        ) from exc


@dataclass(frozen=True)
class _AssetHeaderInfo:
    """Lightweight audio header metadata probed without decoding full waveforms into RAM."""

    sample_rate: int
    channels: int
    duration_s: float


def _probe_asset_header(
    path: Path,
    *,
    label: str,
    line: int | None = None,
    source_path: Path | None = None,
) -> _AssetHeaderInfo | None:
    """Validate asset existence and probe header geometry using ``soundfile.info()``."""
    if not path.is_file():
        raise ScriptParseError(f"Missing {label} audio file: {path}", line=line, path=source_path)
    try:
        info = sf.info(str(path))
    except (sf.LibsndfileError, RuntimeError, OSError) as exc:
        logger.debug(
            "soundfile.info() could not probe %s '%s' (%s); falling back gracefully.",
            label,
            path,
            exc,
        )
        try:
            if path.stat().st_size <= 0:
                return None
        except OSError:
            return None
        return _AssetHeaderInfo(sample_rate=44100, channels=1, duration_s=0.0)

    if info.frames <= 0 or info.samplerate <= 0 or info.channels <= 0:
        return None
    return _AssetHeaderInfo(
        sample_rate=int(info.samplerate),
        channels=int(info.channels),
        duration_s=float(info.frames) / float(info.samplerate),
    )


def _probe_cached_turn_duration(cache: PodgenCache, turn_key: str) -> float | None:
    """Read-only probe of a cached turn WAV duration via ``soundfile.info()``."""
    wav_path, meta_path = cache.turn_paths(turn_key)
    if not wav_path.is_file() or not meta_path.is_file():
        return None
    try:
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict) or raw_meta.get("schema_version") != CACHE_SCHEMA_VERSION:
            return None
        info = sf.info(str(wav_path))
        if info.frames <= 0 or info.samplerate <= 0:
            return None
        return float(info.frames) / float(info.samplerate)
    except (
        OSError,
        UnicodeDecodeError,
        json.JSONDecodeError,
        ValueError,
        TypeError,
        sf.LibsndfileError,
        RuntimeError,
    ):
        return None


def _probe_prompt_cached(cache: PodgenCache, prompt_key: str, *, ext: str = ".pt") -> bool:
    """Read-only probe checking whether a valid cached prompt entry exists."""
    if not prompt_key or prompt_key == "unlocked":
        return False
    pt_path, meta_path = cache.prompt_paths(prompt_key, ext=ext)
    if not pt_path.is_file() or not meta_path.is_file():
        return False
    try:
        raw_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if not isinstance(raw_meta, dict) or raw_meta.get("schema_version") != CACHE_SCHEMA_VERSION:
            return False
        if pt_path.stat().st_size <= 0:
            return False
        with pt_path.open("rb") as fh:
            head = fh.read(128)
        starts_json = head.lstrip().startswith(b"{")
        is_fake = raw_meta.get("provider") == "fake"
        if is_fake:
            pt_data = json.loads(pt_path.read_text(encoding="utf-8"))
            if not isinstance(pt_data, dict) or pt_data.get("podgen_fake_voice_profile") != 1:
                return False
        elif starts_json:
            pt_data = json.loads(pt_path.read_text(encoding="utf-8"))
            if isinstance(pt_data, dict) and "podgen_fake_voice_profile" in pt_data:
                return False
        return True
    except (OSError, UnicodeDecodeError, json.JSONDecodeError, ValueError, TypeError):
        return False


def _estimate_turn_duration_s(text: str, speed: float) -> float:
    """Estimate spoken turn duration from CJK character or word count adjusted by speed."""
    if is_cjk_text(text):
        chars = max(1, count_cjk_chars(text))
        base_s = chars / 4.0
    else:
        words = max(1, count_words(text))
        base_s = words / 2.5
    eff_speed = max(float(speed), 0.25)
    return round(max(0.25, base_s / eff_speed), 3)


def _truncate_preview(text: str, max_chars: int = _TEXT_PREVIEW_MAX_CHARS) -> str:
    """Collapse whitespace and truncate dialogue text for compact plan previews."""
    collapsed = " ".join(text.split())
    if len(collapsed) <= max_chars:
        return collapsed
    return f"{collapsed[: max_chars - 3].rstrip()}..."


def _static_provider_metadata(
    provider_cls: type[TTSProvider],
    resolved: ResolvedConfig,
    *,
    explicit_model: bool,
) -> tuple[str, dict[str, VoicePreset], bool, str, str, int]:
    """Inspect provider metadata from its class without instantiating any TTS model."""
    provider_name = resolved.provider
    is_omnivoice_family = provider_name in {"omnivoice", "fake"}
    if is_omnivoice_family:
        return (
            provider_name,
            dict(VOICE_PRESETS),
            True,
            "",
            resolved.model,
            _DEFAULT_SPEECH_SAMPLE_RATE,
        )

    if provider_cls is OpenAICompatTTSProvider or provider_name in {"openai", "openai_compat"}:
        raw_base = os.environ.get("PODGEN_OPENAI_BASE_URL", DEFAULT_OPENAI_BASE_URL)
        norm_base = raw_base.strip().rstrip("/") or DEFAULT_OPENAI_BASE_URL
        if explicit_model or resolved.model != _OMNIVOICE_DEFAULT_MODEL:
            model_id = resolved.model
        else:
            model_id = DEFAULT_OPENAI_MODEL
        return (
            "openai",
            dict(OPENAI_VOICE_PRESETS),
            False,
            f"openai_compat:{norm_base}",
            model_id,
            _DEFAULT_SPEECH_SAMPLE_RATE,
        )

    presets: dict[str, VoicePreset] = {}
    list_presets_attr = inspect.getattr_static(provider_cls, "list_presets", None)
    if isinstance(list_presets_attr, (classmethod, staticmethod)):
        try:
            raw_presets = provider_cls.list_presets()  # type: ignore[call-arg]
            if isinstance(raw_presets, Mapping):
                presets = dict(raw_presets)
        except Exception:
            presets = {}

    return (
        provider_name,
        presets,
        False,
        "",
        resolved.model,
        _DEFAULT_SPEECH_SAMPLE_RATE,
    )


def _estimate_plan_geometry(
    resolved: ResolvedConfig,
    asset_headers: list[_AssetHeaderInfo],
    *,
    default_speech_sr: int = _DEFAULT_SPEECH_SAMPLE_RATE,
) -> tuple[int, int, float]:
    """Estimate output ``(sample_rate, channels, target_lufs)`` from config and asset headers."""
    if resolved.sample_rate == "auto":
        if asset_headers:
            max_asset_sr = max(header.sample_rate for header in asset_headers)
            sample_rate = 48000 if max_asset_sr >= 48000 else 44100
        else:
            sample_rate = default_speech_sr
    else:
        sample_rate = int(resolved.sample_rate)

    if resolved.channels == "auto":
        channels = 2 if any(header.channels >= 2 for header in asset_headers) else 1
    elif resolved.channels == "stereo":
        channels = 2
    else:
        channels = 1

    target_lufs = resolved.effective_target_lufs(channels)
    return sample_rate, channels, target_lufs


def _estimate_episode_duration_s(
    parsed: ParsedScript,
    turn_durations: Mapping[int, float],
    *,
    pause_scale: float,
    intro_header: _AssetHeaderInfo | None,
    outro_header: _AssetHeaderInfo | None,
    sfx_headers: Mapping[int, _AssetHeaderInfo],
    selected_item_indices: frozenset[int] | None = None,
    selected_turn_indices: frozenset[int] | None = None,
) -> float:
    """Estimate total episode duration in seconds mirroring mixer pause and intro/outro rules."""
    mix_defaults = MixConfig(pause_scale=pause_scale)
    total_s = 0.0
    prev_kind: Literal["none", "turn", "pause", "sfx_insert", "chapter"] = "none"
    prev_speaker: str | None = None
    first_content_seen = False
    turn_idx = 0

    for item_idx, item in enumerate(parsed.items):
        if isinstance(item, ScriptTurn):
            curr_turn_idx = turn_idx
            turn_idx += 1
            if selected_item_indices is not None and item_idx not in selected_item_indices:
                continue
            if selected_turn_indices is not None and curr_turn_idx not in selected_turn_indices:
                continue
            if prev_kind == "turn":
                pause_dur = (
                    mix_defaults.same_speaker_pause_s
                    if item.speaker == prev_speaker
                    else mix_defaults.speaker_pause_s
                )
                total_s += pause_dur * mix_defaults.pause_scale
            elif prev_kind == "sfx_insert":
                total_s += mix_defaults.sfx_gap_s * mix_defaults.pause_scale

            total_s += turn_durations[curr_turn_idx]
            first_content_seen = True
            prev_kind = "turn"
            prev_speaker = item.speaker
            continue

        if selected_item_indices is not None and item_idx not in selected_item_indices:
            continue

        if isinstance(item, ChapterItem):
            if first_content_seen and prev_kind not in ("none", "chapter", "pause"):
                total_s += mix_defaults.chapter_pause_s * mix_defaults.pause_scale
            prev_kind = "chapter"
        elif isinstance(item, PauseItem):
            total_s += float(item.duration_s)
            first_content_seen = True
            prev_kind = "pause"
        elif isinstance(item, SfxItem):
            header = sfx_headers.get(item_idx)
            if header is None:
                continue
            if item.mode == "insert":
                if prev_kind == "turn":
                    total_s += mix_defaults.sfx_gap_s * mix_defaults.pause_scale
                total_s += header.duration_s
                first_content_seen = True
                prev_kind = "sfx_insert"

    if intro_header is not None and intro_header.duration_s > 0.0:
        intro_dur = min(intro_header.duration_s, mix_defaults.intro_max_s)
        total_s += max(0.0, intro_dur - min(intro_dur, mix_defaults.intro_overlap_s))
    if outro_header is not None and outro_header.duration_s > 0.0:
        outro_dur = min(outro_header.duration_s, mix_defaults.outro_max_s)
        total_s += max(0.0, outro_dur - min(outro_dur, mix_defaults.outro_overlap_s))

    return round(total_s, 3)


def _coerce_anchor_buffer(raw_anchor: Any) -> AudioBuffer | None:
    if raw_anchor is None:
        return None
    if isinstance(raw_anchor, AudioBuffer):
        return raw_anchor
    if isinstance(raw_anchor, SynthesizedAudio):
        return AudioBuffer.from_synthesized(raw_anchor)
    return None


@dataclass(frozen=True)
class _TurnOutcome:
    """Result of synthesizing one cache-miss turn, applied to shared state by the main thread."""

    turn_idx: int
    audio: TurnAudio | None
    counts_success: bool
    message: str
    error: TurnError | None = None
    exc: Exception | None = None


@dataclass(frozen=True)
class _PreparedExecution:
    """Shared pre-synthesis state used identically by both ``plan()`` and ``run()``."""

    merged_cfg: PipelineConfig
    out_path: Path | None
    validated_transcript_formats: tuple[str, ...]
    show_notes_out_path: Path | None
    validated_qc_profile: str | None
    qc_report_out_path: Path | None
    save_voices_path: Path | None
    parsed: ParsedScript
    overrides: dict[str, Any]
    resolved: ResolvedConfig
    report: ValidationReport
    registry_instance: ProviderRegistry | None
    active_provider: TTSProvider | None
    owns_provider: bool
    provider_name: str
    model_id: str
    asr_model_id: str | None
    caps: ProviderCapabilities
    provider_presets: dict[str, VoicePreset]
    is_omnivoice_family: bool
    provider_fingerprint: str
    default_speech_sr: int
    effective_lexicon: dict[str, str]
    speaker_canonical_instruct: dict[str, str | None]
    speaker_anchors: dict[str, AnchorSelection]
    speaker_anchor_seeds: dict[str, int | None]
    speaker_prompt_keys: dict[str, str]
    turn_eff_speeds: list[float]
    turn_eff_langs: list[str | None]
    turn_eff_denoise: list[bool]
    turn_synth_texts: list[str]
    turn_occ_indices: list[int]
    turn_seeds: list[int | None]
    turn_has_seed_override: list[bool]
    turn_keys: list[str]
    selected_turn_indices: frozenset[int]
    selected_item_indices: frozenset[int]
    slice_description: str | None


class PodcastPipeline:
    """Orchestrates PodGen script validation, voice locking, caching, synthesis, mixing, and export."""

    def __init__(
        self,
        config: PipelineConfig | TTSProvider | None = None,
        *,
        provider: TTSProvider | None = None,
        progress_callback: ProgressCallback | None = None,
        registry: ProviderRegistry | None = None,
        settings: PodgenSettings | None = None,
    ) -> None:
        if isinstance(config, PipelineConfig):
            self._default_config = config
            self._injected_provider = provider
        elif config is not None:
            if not isinstance(config, TTSProvider):
                raise ConfigurationError(
                    f"PodcastPipeline expected PipelineConfig or TTSProvider, got {type(config).__name__}."
                )
            if provider is not None:
                raise ConfigurationError(
                    "Cannot pass TTSProvider both positionally and as 'provider='."
                )
            self._default_config = PipelineConfig()
            self._injected_provider = config
        else:
            self._default_config = PipelineConfig()
            self._injected_provider = provider

        self._progress_callback = progress_callback
        self._registry = registry
        self._settings = settings

    def _emit(
        self,
        stage: LiteralStage,
        current: int,
        total: int,
        message: str,
    ) -> None:
        if self._progress_callback is not None:
            self._progress_callback(
                ProgressEvent(stage=stage, current=current, total=total, message=message)
            )

    def _prepare_execution(
        self,
        script: Path | str | ParsedScript,
        config: PipelineConfig | None = None,
        *,
        output_path: Path | str | None = None,
        explicit_overrides: Mapping[str, Any] | None = None,
        cli_voices: Mapping[str, VoiceProfile] | None = None,
        cast_voices: Mapping[str, VoiceProfile] | None = None,
        cli_base_dir: Path | None = None,
        require_output_path: bool,
        allow_provider_create: bool,
        emit_events: bool,
    ) -> _PreparedExecution:
        """Run shared parsing, config resolution, validation, anchor selection, and key hashing."""
        merged_cfg = _merge_pipeline_configs(self._default_config, config)

        raw_out = output_path if output_path is not None else merged_cfg.output_path
        out_path: Path | None = None
        if raw_out is None:
            if require_output_path:
                raise ConfigurationError("Missing output_path for PodcastPipeline.run().")
        else:
            out_path = (
                resolve_relative_path(raw_out, cli_base_dir)
                if cli_base_dir is not None
                else Path(raw_out)
            )
            out_fmt = out_path.suffix.lstrip(".").lower()
            if not out_fmt:
                raise AudioExportError(
                    "Output path must include a file extension (.wav, .flac, .ogg, .mp3, .m4a, .opus)."
                )
            if out_fmt not in SUPPORTED_EXPORT_FORMATS:
                raise AudioExportError(
                    f"Unsupported export format '.{out_fmt}'; expected one of "
                    f"{sorted(SUPPORTED_EXPORT_FORMATS)}."
                )

        validated_transcript_formats: tuple[str, ...] = ()
        if merged_cfg.transcript_formats is not None:
            validated_transcript_formats = normalize_transcript_formats(
                merged_cfg.transcript_formats
            )

        show_notes_out_path: Path | None = None
        if merged_cfg.show_notes_path is not None:
            if (
                not isinstance(merged_cfg.show_notes_path, (Path, str))
                or not str(merged_cfg.show_notes_path).strip()
            ):
                raise ConfigurationError(
                    "PipelineConfig 'show_notes_path' must be a non-empty Path or str."
                )
            show_notes_out_path = (
                resolve_relative_path(merged_cfg.show_notes_path, cli_base_dir)
                if cli_base_dir is not None
                else Path(merged_cfg.show_notes_path)
            )

        if (
            isinstance(merged_cfg.qc_retry_attempts, bool)
            or not isinstance(merged_cfg.qc_retry_attempts, int)
            or merged_cfg.qc_retry_attempts < 0
        ):
            raise ConfigurationError(
                "PipelineConfig 'qc_retry_attempts' must be a non-negative integer, "
                f"got {merged_cfg.qc_retry_attempts!r}."
            )

        validated_qc_profile: str | None = None
        if merged_cfg.qc_profile is not None:
            if not isinstance(merged_cfg.qc_profile, str) or not merged_cfg.qc_profile.strip():
                raise ConfigurationError(
                    "PipelineConfig 'qc_profile' must be a non-empty string or None."
                )
            norm_qc_profile = merged_cfg.qc_profile.strip().lower()
            if norm_qc_profile not in QC_PROFILES:
                available = ", ".join(sorted(QC_PROFILES))
                raise ConfigurationError(
                    f"Unknown QC profile {merged_cfg.qc_profile!r}. Available: {available}."
                )
            validated_qc_profile = norm_qc_profile

        qc_report_out_path: Path | None = None
        if merged_cfg.qc_report_path is not None:
            if (
                not isinstance(merged_cfg.qc_report_path, (Path, str))
                or not str(merged_cfg.qc_report_path).strip()
            ):
                raise ConfigurationError(
                    "PipelineConfig 'qc_report_path' must be a non-empty Path or str."
                )
            qc_report_out_path = (
                resolve_relative_path(merged_cfg.qc_report_path, cli_base_dir)
                if cli_base_dir is not None
                else Path(merged_cfg.qc_report_path)
            )

        if not isinstance(merged_cfg.qc_strict, bool):
            raise ConfigurationError(
                f"PipelineConfig 'qc_strict' must be a bool, got {merged_cfg.qc_strict!r}."
            )

        if merged_cfg.turns_slice is not None and merged_cfg.chapter_filter is not None:
            raise ConfigurationError("Cannot combine '--turns' and '--chapter'.")

        file_lexicon: dict[str, str] | None = None
        if merged_cfg.lexicon_path is not None:
            if (
                not isinstance(merged_cfg.lexicon_path, (Path, str))
                or not str(merged_cfg.lexicon_path).strip()
            ):
                raise ConfigurationError(
                    "PipelineConfig 'lexicon_path' must be a non-empty Path or str."
                )
            resolved_lex_path = (
                resolve_relative_path(merged_cfg.lexicon_path, cli_base_dir)
                if cli_base_dir is not None
                else Path(merged_cfg.lexicon_path)
            )
            file_lexicon = load_lexicon_file(resolved_lex_path)

        if emit_events:
            self._emit("validate", 0, 1, "Parsing and validating script...")
        if isinstance(script, ParsedScript):
            parsed = script
        elif isinstance(script, (str, Path)):
            parsed = parse_script(
                script,
                validate_assets=False,
                known_presets=None,
                instruct_validator=None,
                defer_preset_validation=True,
            )
        else:
            caller = "PodcastPipeline.run" if require_output_path else "PodcastPipeline.plan"
            raise ConfigurationError(
                f"{caller} expected Path, str, or ParsedScript, got {type(script).__name__}."
            )

        effective_lexicon = merge_lexicons(
            parsed.metadata.pronunciations,
            file_lexicon,
            merged_cfg.pronunciations,
        )

        env_settings = self._settings if self._settings is not None else load_settings()

        effective_cast_voices = cast_voices
        if effective_cast_voices is None and merged_cfg.voices_file is not None:
            vf_path = resolve_relative_path(merged_cfg.voices_file, cli_base_dir)
            default_denoise = (
                parsed.metadata.denoise if parsed.metadata.denoise is not None else True
            )
            try:
                effective_cast_voices = load_voices_file(
                    vf_path,
                    known_presets=None,
                    instruct_validator=None,
                    default_denoise=default_denoise,
                    defer_preset_validation=True,
                )
            except (UnicodeDecodeError, ValueError) as exc:
                raise ConfigurationError(f"Failed to read voices file '{vf_path}': {exc}") from exc

        combined_cli_voices: dict[str, VoiceProfile] = {}
        if merged_cfg.voices is not None:
            combined_cli_voices.update(merged_cfg.voices)
        if cli_voices is not None:
            combined_cli_voices.update(cli_voices)

        explicit_speakers: set[str] = (
            set(parsed.voices)
            | (set(effective_cast_voices) if effective_cast_voices is not None else set())
            | set(combined_cli_voices)
        )

        overrides: dict[str, Any] = _config_to_overrides(merged_cfg)
        if explicit_overrides is not None:
            overrides.update(explicit_overrides)

        raw_override_provider = overrides.get("provider")
        target_provider_name = (
            self._injected_provider.name
            if self._injected_provider is not None
            else (
                raw_override_provider.strip().lower()
                if isinstance(raw_override_provider, str) and raw_override_provider.strip()
                else env_settings.provider
            )
        )

        resolved = resolve_config(
            overrides,
            parsed,
            env_settings,
            cli_voices=combined_cli_voices or None,
            cast_voices=effective_cast_voices,
            cli_base_dir=cli_base_dir,
            auto_voice_mode=(
                "builtin_presets" if target_provider_name in {"omnivoice", "fake"} else "auto"
            ),
        )

        active_provider: TTSProvider | None = self._injected_provider
        owns_provider = False
        registry_instance: ProviderRegistry | None = None

        try:
            validate_profile_fn: Any = None
            select_auto_voice_fn: Any = None
            default_speech_sr = _DEFAULT_SPEECH_SAMPLE_RATE
            known_presets_for_validation: Any = None

            if active_provider is None:
                registry_instance = (
                    self._registry if self._registry is not None else ProviderRegistry()
                )
                provider_cls = registry_instance.get(resolved.provider)
                static_auto_attr = inspect.getattr_static(provider_cls, "select_auto_voice", None)
                if isinstance(static_auto_attr, (classmethod, staticmethod)):
                    select_auto_voice_fn = getattr(provider_cls, "select_auto_voice", None)
                if resolved.provider in {"omnivoice", "fake"} or not allow_provider_create:
                    (
                        provider_name,
                        provider_presets,
                        is_omnivoice_family,
                        provider_fingerprint,
                        static_model_id,
                        default_speech_sr,
                    ) = _static_provider_metadata(
                        provider_cls,
                        resolved,
                        explicit_model="model" in overrides,
                    )
                    caps = get_provider_capabilities(provider_cls)
                    known_presets_for_validation = (
                        provider_presets.keys()
                        if (is_omnivoice_family or provider_presets)
                        else None
                    )
                else:
                    active_provider = _create_provider_from_registry(
                        registry_instance,
                        resolved,
                        merged_cfg,
                        explicit_model="model" in overrides,
                    )
                    owns_provider = True
                    static_model_id = resolved.model

            if active_provider is not None:
                provider_name = active_provider.name
                caps = get_provider_capabilities(active_provider)
                provider_presets = active_provider.list_presets()
                is_omnivoice_family = provider_name in {"omnivoice", "fake"}
                validate_profile_fn = getattr(active_provider, "validate_profile", None)
                select_auto_voice_fn = getattr(active_provider, "select_auto_voice", None)
                fp_fn = getattr(active_provider, "cache_fingerprint", None)
                provider_fingerprint = str(fp_fn()) if callable(fp_fn) else ""
                default_speech_sr = int(active_provider.sample_rate)
                known_presets_for_validation = provider_presets.keys()
                static_model_id = str(
                    getattr(
                        active_provider,
                        "_model_id",
                        getattr(active_provider, "model_id", resolved.model),
                    )
                )

            # Resolve provider-deterministic auto voice bindings in FULL-SCRIPT speaker order
            # BEFORE cache-key hashing and slice filtering so slices and partial cache hits
            # preserve the exact same auto voice assignments as a full render.
            if callable(select_auto_voice_fn):
                remapped_auto: dict[str, VoiceProfile] = dict(resolved.voices)
                auto_idx = 0
                auto_changed = False
                for spk in parsed.speakers:
                    prof = remapped_auto.get(spk)
                    if prof is not None and prof.mode == "auto":
                        eff_lang = prof.language if prof.language is not None else resolved.language
                        selected = select_auto_voice_fn(
                            auto_idx,
                            eff_lang,
                            denoise=prof.denoise,
                        )
                        if isinstance(selected, VoiceProfile):
                            remapped_auto[spk] = replace(
                                selected,
                                language=(
                                    prof.language
                                    if prof.language is not None
                                    else selected.language
                                ),
                                speed=prof.speed if prof.speed is not None else selected.speed,
                                seed=prof.seed if prof.seed is not None else selected.seed,
                                lock_voice=prof.lock_voice,
                                denoise=prof.denoise,
                                provider_options=(
                                    prof.provider_options or selected.provider_options
                                ),
                            )
                            auto_changed = True
                        auto_idx += 1
                if auto_changed:
                    resolved = replace(resolved, voices=remapped_auto)

            # If an unmapped speaker got mode="auto" but this provider does not support "auto",
            # fall back to cycling the provider's own presets when "design" is supported.
            if (
                "auto" not in caps.supported_modes
                and "design" in caps.supported_modes
                and provider_presets
            ):
                preset_cycle = sorted(provider_presets)
                remapped_voices = dict(resolved.voices)
                for idx, spk in enumerate(parsed.speakers):
                    if spk not in explicit_speakers and remapped_voices.get(spk) is not None:
                        remapped_voices[spk] = VoiceProfile(
                            mode="design",
                            preset=preset_cycle[idx % len(preset_cycle)],
                            denoise=resolved.default_denoise,
                        )
                resolved = replace(resolved, voices=remapped_voices)

            effective_parsed = replace(
                parsed,
                metadata=replace(
                    parsed.metadata,
                    intro_music=resolved.intro_music,
                    outro_music=resolved.outro_music,
                    background_music=resolved.background_music,
                ),
            )
            effective_instruct_validator = validate_instruct if is_omnivoice_family else None
            report = validate_script(
                effective_parsed,
                voices=resolved.voices,
                check_assets=True,
                known_presets=known_presets_for_validation,
                instruct_validator=effective_instruct_validator,
                supported_modes=caps.supported_modes,
            )
            for issue in report.issues:
                loc = f"line {issue.line}" if issue.line is not None else "script"
                if issue.severity == "warning":
                    logger.warning(
                        "[%s] (%s, speaker=%r): %s", issue.code, loc, issue.speaker, issue.message
                    )
                elif issue.severity == "info":
                    logger.info(
                        "[%s] (%s, speaker=%r): %s", issue.code, loc, issue.speaker, issue.message
                    )

            if not report.valid:
                first_err = report.errors[0]
                if first_err.code in _VOICE_VALIDATION_CODES or (
                    first_err.code == "MISSING_ASSET" and first_err.speaker is not None
                ):
                    raise VoiceValidationError(first_err.message)
                raise ScriptParseError(
                    first_err.message,
                    line=first_err.line,
                    path=parsed.source_path,
                )

            validated_voices: dict[str, VoiceProfile] = {}
            for spk, prof in resolved.voices.items():
                v_prof = validate_voice_profile(
                    prof,
                    known_presets=known_presets_for_validation,
                    instruct_validator=effective_instruct_validator,
                    check_files=True,
                    supported_modes=caps.supported_modes,
                )
                if callable(validate_profile_fn):
                    maybe_prof = validate_profile_fn(v_prof)
                    if isinstance(maybe_prof, VoiceProfile):
                        v_prof = maybe_prof
                validated_voices[spk] = v_prof
            resolved = replace(resolved, voices=validated_voices)

            save_voices_path = (
                resolve_relative_path(merged_cfg.save_voices_dir, cli_base_dir)
                if merged_cfg.save_voices_dir is not None and cli_base_dir is not None
                else (
                    Path(merged_cfg.save_voices_dir)
                    if merged_cfg.save_voices_dir is not None
                    else None
                )
            )
            if save_voices_path is not None and not caps.supports_voice_profiles:
                raise ConfigurationError(
                    f"Provider '{provider_name}' does not support saving voice profiles "
                    "(--save-voices-dir / save_voices_dir)."
                )

            turns = parsed.turns
            speakers = parsed.speakers
            validated_turn_seeds = _validate_turn_seeds(merged_cfg.turn_seeds, len(turns))

            # Resolve slice indices (applied AFTER full-script anchor/seed/key computation).
            slice_description: str | None = None
            if merged_cfg.turns_slice is not None:
                selected_turn_indices = frozenset(
                    parse_turns_slice(merged_cfg.turns_slice, len(turns))
                )
                selected_item_indices = _compute_turns_item_indices(
                    parsed.items, selected_turn_indices
                )
                slice_description = f"turns {merged_cfg.turns_slice.strip()}"
            elif merged_cfg.chapter_filter is not None:
                ch_turns, (ch_start, ch_end) = resolve_chapter_slice(
                    merged_cfg.chapter_filter, parsed.items
                )
                selected_turn_indices = frozenset(ch_turns)
                selected_item_indices = frozenset(range(ch_start, ch_end))
                ch_head = parsed.items[ch_start]
                if isinstance(ch_head, ChapterItem):
                    slice_description = f"chapter {ch_head.title!r}"
                else:
                    slice_description = "chapter 'Opening'"
            else:
                selected_turn_indices = frozenset(range(len(turns)))
                selected_item_indices = frozenset(range(len(parsed.items)))

            # Apply pronunciation lexicon on the full script before anchor selection and hashing.
            if effective_lexicon:
                turn_tts_texts = [apply_lexicon(t.text, effective_lexicon) for t in turns]
                anchor_turns = tuple(
                    replace(t, text=tts_t) if tts_t != t.text else t
                    for t, tts_t in zip(turns, turn_tts_texts, strict=True)
                )
            else:
                turn_tts_texts = [t.text for t in turns]
                anchor_turns = turns

            model_id = static_model_id
            asr_model_id = (
                getattr(active_provider, "_asr_model", merged_cfg.asr_model)
                if active_provider is not None
                else merged_cfg.asr_model
            )

            # Precompute speaker anchors, seeds, and prompt keys on the UNFILTERED FULL SCRIPT.
            speaker_canonical_instruct: dict[str, str | None] = {}
            speaker_anchors: dict[str, AnchorSelection] = {}
            speaker_anchor_seeds: dict[str, int | None] = {}
            speaker_prompt_keys: dict[str, str] = {}

            auto_speaker_counter = 0
            for spk in speakers:
                prof = resolved.voices[spk]
                if prof.preset is not None and not is_omnivoice_family and not provider_presets:
                    canonical: str | None = prof.preset
                else:
                    canonical = _canonical_instruct_for_profile(
                        prof,
                        provider_presets=provider_presets,
                        is_omnivoice_family=is_omnivoice_family,
                    )
                speaker_canonical_instruct[spk] = canonical

                default_spk_lang = prof.language if prof.language is not None else resolved.language
                anchor_sel = select_anchor_for_speaker(anchor_turns, default_spk_lang, speaker=spk)
                speaker_anchors[spk] = anchor_sel

                eff_speaker_seed = prof.seed if prof.seed is not None else resolved.seed
                anchor_seed = (
                    derive_anchor_seed(eff_speaker_seed, spk)
                    if eff_speaker_seed is not None
                    else None
                )
                speaker_anchor_seeds[spk] = anchor_seed

                prompt_fp = provider_fingerprint
                if prof.mode == "auto" and not caps.supports_voice_profiles:
                    prompt_fp = (
                        f"{provider_fingerprint}#auto_idx={auto_speaker_counter}"
                        if provider_fingerprint
                        else f"auto_idx={auto_speaker_counter}"
                    )
                    auto_speaker_counter += 1

                speaker_prompt_keys[spk] = compute_prompt_key(
                    provider_name=provider_name,
                    model_id=model_id,
                    mode=prof.mode,
                    lock_voice=prof.lock_voice,
                    canonical_instruct=canonical,
                    anchor_text=anchor_sel.text,
                    anchor_language=anchor_sel.language,
                    anchor_seed=anchor_seed,
                    num_step=resolved.num_step,
                    guidance_scale=resolved.guidance_scale,
                    normalize_text=resolved.normalize_text,
                    ref_audio=prof.ref_audio,
                    ref_text=prof.ref_text,
                    asr_model_id=asr_model_id,
                    profile_path=prof.profile_path,
                    voice_id=prof.voice_id,
                    provider_options=prof.provider_options,
                    provider_fingerprint=prompt_fp,
                )

            # Precompute per-turn effective parameters, sanitized text, seeds, and turn cache keys.
            seen_turn_counts: dict[tuple[str, str], int] = {}
            turn_eff_speeds: list[float] = []
            turn_eff_langs: list[str | None] = []
            turn_eff_denoise: list[bool] = []
            turn_synth_texts: list[str] = []
            turn_occ_indices: list[int] = []
            turn_seeds: list[int | None] = []
            turn_has_seed_override: list[bool] = []
            turn_keys: list[str] = []

            for turn_idx, turn in enumerate(turns):
                prof = resolved.voices[turn.speaker]
                occ_key = (turn.speaker, turn.text)
                occ_idx = seen_turn_counts.get(occ_key, 0)
                seen_turn_counts[occ_key] = occ_idx + 1

                eff_speaker_seed = prof.seed if prof.seed is not None else resolved.seed
                one_based_turn = turn_idx + 1
                if one_based_turn in validated_turn_seeds:
                    t_seed: int | None = validated_turn_seeds[one_based_turn]
                    has_seed_override = True
                elif turn.seed is not None:
                    t_seed = turn.seed
                    has_seed_override = True
                else:
                    t_seed = (
                        derive_turn_seed(eff_speaker_seed, turn.speaker, turn.text, occ_idx)
                        if eff_speaker_seed is not None
                        else None
                    )
                    has_seed_override = False

                eff_speed = resolved.resolve_turn_speed(turn)
                eff_lang = resolved.resolve_turn_language(turn)
                eff_denoise = resolved.resolve_turn_denoise(turn.speaker)
                synth_text = _sanitize_turn_text_for_provider(
                    turn_tts_texts[turn_idx],
                    caps,
                    provider_name=provider_name,
                    speaker=turn.speaker,
                    turn_index=turn_idx,
                )
                canonical = speaker_canonical_instruct[turn.speaker]
                if prof.mode in ("auto", "profile", "voice"):
                    eff_instruct: str | None = None
                elif is_omnivoice_family:
                    eff_instruct = adapt_instruct_for_language(canonical, eff_lang)
                else:
                    eff_instruct = canonical

                t_key = compute_turn_key(
                    provider_name=provider_name,
                    model_id=model_id,
                    prompt_key=speaker_prompt_keys[turn.speaker],
                    turn_text=synth_text,
                    effective_instruct=eff_instruct,
                    effective_language=eff_lang,
                    effective_speed=eff_speed,
                    turn_seed=t_seed,
                    denoise=eff_denoise,
                    num_step=resolved.num_step,
                    guidance_scale=resolved.guidance_scale,
                    normalize_text=resolved.normalize_text,
                    provider_fingerprint=provider_fingerprint,
                )

                turn_eff_speeds.append(eff_speed)
                turn_eff_langs.append(eff_lang)
                turn_eff_denoise.append(eff_denoise)
                turn_synth_texts.append(synth_text)
                turn_occ_indices.append(occ_idx)
                turn_seeds.append(t_seed)
                turn_has_seed_override.append(has_seed_override)
                turn_keys.append(t_key)

            return _PreparedExecution(
                merged_cfg=merged_cfg,
                out_path=out_path,
                validated_transcript_formats=validated_transcript_formats,
                show_notes_out_path=show_notes_out_path,
                validated_qc_profile=validated_qc_profile,
                qc_report_out_path=qc_report_out_path,
                save_voices_path=save_voices_path,
                parsed=parsed,
                overrides=overrides,
                resolved=resolved,
                report=report,
                registry_instance=registry_instance,
                active_provider=active_provider,
                owns_provider=owns_provider,
                provider_name=provider_name,
                model_id=model_id,
                asr_model_id=asr_model_id,
                caps=caps,
                provider_presets=provider_presets,
                is_omnivoice_family=is_omnivoice_family,
                provider_fingerprint=provider_fingerprint,
                default_speech_sr=default_speech_sr,
                effective_lexicon=effective_lexicon,
                speaker_canonical_instruct=speaker_canonical_instruct,
                speaker_anchors=speaker_anchors,
                speaker_anchor_seeds=speaker_anchor_seeds,
                speaker_prompt_keys=speaker_prompt_keys,
                turn_eff_speeds=turn_eff_speeds,
                turn_eff_langs=turn_eff_langs,
                turn_eff_denoise=turn_eff_denoise,
                turn_synth_texts=turn_synth_texts,
                turn_occ_indices=turn_occ_indices,
                turn_seeds=turn_seeds,
                turn_has_seed_override=turn_has_seed_override,
                turn_keys=turn_keys,
                selected_turn_indices=selected_turn_indices,
                selected_item_indices=selected_item_indices,
                slice_description=slice_description,
            )
        except Exception:
            if owns_provider and active_provider is not None:
                active_provider.close()
            raise

    def plan(
        self,
        script: Path | str | ParsedScript,
        config: PipelineConfig | None = None,
        *,
        output_path: Path | str | None = None,
        explicit_overrides: Mapping[str, Any] | None = None,
        cli_voices: Mapping[str, VoiceProfile] | None = None,
        cast_voices: Mapping[str, VoiceProfile] | None = None,
        cli_base_dir: Path | None = None,
    ) -> ExecutionPlan:
        """Build a zero-model-load :class:`ExecutionPlan` without instantiating any TTS provider."""
        prep = self._prepare_execution(
            script,
            config,
            output_path=output_path,
            explicit_overrides=explicit_overrides,
            cli_voices=cli_voices,
            cast_voices=cast_voices,
            cli_base_dir=cli_base_dir,
            require_output_path=False,
            allow_provider_create=False,
            emit_events=False,
        )
        parsed = prep.parsed
        resolved = prep.resolved
        caps = prep.caps
        selected_turn_indices = prep.selected_turn_indices
        selected_item_indices = prep.selected_item_indices
        ordered_selected_turns = sorted(selected_turn_indices)
        selected_speakers = tuple(
            dict.fromkeys(parsed.turns[idx].speaker for idx in ordered_selected_turns)
        )

        # Probe asset existence and header geometry without decoding full waveforms into RAM.
        asset_headers: list[_AssetHeaderInfo] = []
        intro_header: _AssetHeaderInfo | None = None
        if resolved.intro_music is not None:
            intro_header = _probe_asset_header(
                resolved.intro_music, label="intro_music", source_path=parsed.source_path
            )
            if intro_header is not None:
                asset_headers.append(intro_header)

        outro_header: _AssetHeaderInfo | None = None
        if resolved.outro_music is not None:
            outro_header = _probe_asset_header(
                resolved.outro_music, label="outro_music", source_path=parsed.source_path
            )
            if outro_header is not None:
                asset_headers.append(outro_header)

        if resolved.background_music is not None:
            bg_header = _probe_asset_header(
                resolved.background_music, label="background_music", source_path=parsed.source_path
            )
            if bg_header is not None:
                asset_headers.append(bg_header)

        sfx_headers: dict[int, _AssetHeaderInfo] = {}
        for item_idx, item in enumerate(parsed.items):
            if item_idx in selected_item_indices and isinstance(item, SfxItem):
                sfx_header = _probe_asset_header(
                    item.path,
                    label="@sfx",
                    line=item.line_no if item.line_no > 0 else None,
                    source_path=parsed.source_path,
                )
                if sfx_header is not None:
                    sfx_headers[item_idx] = sfx_header
                    asset_headers.append(sfx_header)

        sample_rate, channels, target_lufs = _estimate_plan_geometry(
            resolved,
            asset_headers,
            default_speech_sr=prep.default_speech_sr,
        )

        cache = PodgenCache(resolved.cache_dir)
        prompt_ext = caps.prompt_extension

        speaker_plans: list[SpeakerPlan] = []
        for spk in selected_speakers:
            prof = resolved.voices[spk]
            p_key = prep.speaker_prompt_keys[spk]
            prompt_cached = (
                _probe_prompt_cached(cache, p_key, ext=prompt_ext)
                if (caps.supports_voice_profiles and resolved.use_cache and p_key != "unlocked")
                else False
            )
            uses_text_anchor = (
                caps.supports_voice_profiles and prof.mode in ("design", "auto") and prof.lock_voice
            )
            anchor_sel = prep.speaker_anchors[spk]
            speaker_plans.append(
                SpeakerPlan(
                    speaker=spk,
                    mode=prof.mode,
                    preset=prof.preset,
                    voice_id=prof.voice_id,
                    lock_voice=prof.lock_voice,
                    prompt_key=p_key,
                    prompt_cached=prompt_cached,
                    anchor_tier=anchor_sel.tier if uses_text_anchor else None,
                    anchor_turn_index=anchor_sel.source_turn_index if uses_text_anchor else None,
                )
            )

        turn_plans: list[TurnPlan] = []
        turn_durations: dict[int, float] = {}
        cache_hits = 0
        cache_misses = 0

        for turn_idx in ordered_selected_turns:
            turn = parsed.turns[turn_idx]
            t_key = prep.turn_keys[turn_idx]
            cached_dur = _probe_cached_turn_duration(cache, t_key) if resolved.use_cache else None
            is_cached = cached_dur is not None
            if is_cached:
                cache_hits += 1
                assert cached_dur is not None
                est_dur = round(cached_dur, 3)
            else:
                cache_misses += 1
                est_dur = _estimate_turn_duration_s(
                    prep.turn_synth_texts[turn_idx],
                    prep.turn_eff_speeds[turn_idx],
                )
            turn_durations[turn_idx] = est_dur
            turn_plans.append(
                TurnPlan(
                    turn_index=turn_idx,
                    line_no=turn.line_no,
                    speaker=turn.speaker,
                    text_preview=_truncate_preview(turn.text),
                    language=prep.turn_eff_langs[turn_idx],
                    speed=prep.turn_eff_speeds[turn_idx],
                    turn_key=t_key,
                    cached=is_cached,
                    estimated_duration_s=est_dur,
                )
            )

        estimated_total_s = _estimate_episode_duration_s(
            parsed,
            turn_durations,
            pause_scale=resolved.pause_scale,
            intro_header=intro_header,
            outro_header=outro_header,
            sfx_headers=sfx_headers,
            selected_item_indices=selected_item_indices,
            selected_turn_indices=selected_turn_indices,
        )
        selected_chapter_count = sum(
            1
            for item_idx, item in enumerate(parsed.items)
            if item_idx in selected_item_indices and isinstance(item, ChapterItem)
        )

        return ExecutionPlan(
            provider=prep.provider_name,
            model=prep.model_id,
            device=resolved.device,
            dtype=resolved.dtype,
            output_path=prep.out_path,
            sample_rate=sample_rate,
            channels=channels,
            target_lufs=target_lufs,
            use_cache=resolved.use_cache,
            cache_dir=resolved.cache_dir,
            speakers=tuple(speaker_plans),
            turns=tuple(turn_plans),
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            estimated_duration_s=estimated_total_s,
            chapter_count=selected_chapter_count,
            transcript_formats=prep.validated_transcript_formats,
            warnings=prep.report.warnings,
            selected_turns=len(selected_turn_indices),
            total_turns=len(parsed.turns),
            slice_description=prep.slice_description,
        )

    def run(
        self,
        script: Path | str | ParsedScript,
        config: PipelineConfig | None = None,
        *,
        output_path: Path | str | None = None,
        explicit_overrides: Mapping[str, Any] | None = None,
        cli_voices: Mapping[str, VoiceProfile] | None = None,
        cast_voices: Mapping[str, VoiceProfile] | None = None,
        cli_base_dir: Path | None = None,
    ) -> PipelineResult:
        """Execute the complete podcast generation pipeline and return a :class:`PipelineResult`."""
        prep = self._prepare_execution(
            script,
            config,
            output_path=output_path,
            explicit_overrides=explicit_overrides,
            cli_voices=cli_voices,
            cast_voices=cast_voices,
            cli_base_dir=cli_base_dir,
            require_output_path=True,
            allow_provider_create=True,
            emit_events=True,
        )
        assert prep.out_path is not None
        merged_cfg = prep.merged_cfg
        out_path = prep.out_path
        validated_transcript_formats = prep.validated_transcript_formats
        show_notes_out_path = prep.show_notes_out_path
        validated_qc_profile = prep.validated_qc_profile
        qc_report_out_path = prep.qc_report_out_path
        save_voices_path = prep.save_voices_path
        parsed = prep.parsed
        overrides = prep.overrides
        resolved = prep.resolved
        registry_instance = prep.registry_instance
        active_provider = prep.active_provider
        owns_provider = prep.owns_provider
        caps = prep.caps
        speaker_canonical_instruct = prep.speaker_canonical_instruct
        speaker_anchors = prep.speaker_anchors
        speaker_anchor_seeds = prep.speaker_anchor_seeds
        speaker_prompt_keys = prep.speaker_prompt_keys
        turn_eff_speeds = prep.turn_eff_speeds
        turn_eff_langs = prep.turn_eff_langs
        turn_eff_denoise = prep.turn_eff_denoise
        turn_synth_texts = prep.turn_synth_texts
        turn_occ_indices = prep.turn_occ_indices
        turn_seeds = prep.turn_seeds
        turn_has_seed_override = prep.turn_has_seed_override
        turn_keys = prep.turn_keys
        selected_turn_indices = prep.selected_turn_indices
        selected_item_indices = prep.selected_item_indices
        ordered_selected_turns = sorted(selected_turn_indices)

        provider_closed = False

        try:
            intro_buf = (
                _require_and_load_asset(
                    resolved.intro_music, label="intro_music", source_path=parsed.source_path
                )
                if resolved.intro_music is not None
                else None
            )
            outro_buf = (
                _require_and_load_asset(
                    resolved.outro_music, label="outro_music", source_path=parsed.source_path
                )
                if resolved.outro_music is not None
                else None
            )
            bg_buf = (
                _require_and_load_asset(
                    resolved.background_music,
                    label="background_music",
                    source_path=parsed.source_path,
                )
                if resolved.background_music is not None
                else None
            )

            loaded_sfx: dict[int, SfxAudio] = {}
            for item_idx, item in enumerate(parsed.items):
                if item_idx in selected_item_indices and isinstance(item, SfxItem):
                    sfx_buf = _require_and_load_asset(
                        item.path,
                        label="@sfx",
                        line=item.line_no if item.line_no > 0 else None,
                        source_path=parsed.source_path,
                    )
                    loaded_sfx[item_idx] = SfxAudio(
                        buffer=sfx_buf,
                        gain_db=item.gain_db,
                        mode=item.mode,
                    )

            self._emit("validate", 1, 1, "Script and assets validated.")

            turns = parsed.turns
            speakers = parsed.speakers
            selected_speakers = tuple(
                dict.fromkeys(turns[idx].speaker for idx in ordered_selected_turns)
            )
            cache = PodgenCache(resolved.cache_dir)

            # Step 1: Probe turn cache ONLY for selected turns BEFORE touching TTS providers.
            cached_turn_buffers: list[AudioBuffer | None] = [None] * len(turns)
            cache_hits = 0
            cache_misses = 0

            if resolved.use_cache:
                for idx in ordered_selected_turns:
                    cached_buf = cache.get_turn(turn_keys[idx])
                    if cached_buf is not None:
                        cached_turn_buffers[idx] = cached_buf
                        cache_hits += 1

            speakers_with_misses: set[str] = {
                turns[idx].speaker
                for idx in ordered_selected_turns
                if cached_turn_buffers[idx] is None
            }

            prompt_ext = caps.prompt_extension
            saved_voice_profiles: dict[str, Path] = {}
            used_voice_stems: set[str] = set()
            speaker_export_filenames: dict[str, str] = {
                spk: _safe_speaker_filename(spk, used_voice_stems, ext=prompt_ext)
                for spk in speakers
            }

            # Check which selected speakers need prepare_voice() vs can be satisfied from cache.
            speakers_needing_prepare: list[str] = []
            cached_prompt_paths: dict[str, Path | None] = {}
            for spk in selected_speakers:
                p_key = speaker_prompt_keys[spk]
                cached_pt = (
                    cache.get_prompt_path(p_key, ext=prompt_ext)
                    if (caps.supports_voice_profiles and resolved.use_cache and p_key != "unlocked")
                    else None
                )
                cached_prompt_paths[spk] = cached_pt
                if spk in speakers_with_misses:
                    speakers_needing_prepare.append(spk)
                elif save_voices_path is not None and resolved.voices[spk].lock_voice:
                    if cached_pt is not None:
                        export_path = save_voices_path / speaker_export_filenames[spk]
                        _atomic_copy_file(cached_pt, export_path)
                        saved_voice_profiles[spk] = export_path
                    else:
                        speakers_needing_prepare.append(spk)

            turn_results: list[TurnAudio | None] = [
                TurnAudio(
                    speaker=turns[idx].speaker,
                    buffer=buf,
                    turn_index=idx,
                    line_no=turns[idx].line_no,
                    text=turns[idx].text,
                )
                if buf is not None
                else None
                for idx, buf in enumerate(cached_turn_buffers)
            ]
            turn_errors: list[TurnError] = []
            successful_turns = sum(
                1 for idx in ordered_selected_turns if cached_turn_buffers[idx] is not None
            )

            if not speakers_needing_prepare:
                self._emit(
                    "voices",
                    len(selected_speakers),
                    len(selected_speakers),
                    "All voices and turns loaded from cache.",
                )
                self._emit(
                    "synthesize",
                    len(ordered_selected_turns),
                    len(ordered_selected_turns),
                    "All turns loaded from cache.",
                )
            else:
                if active_provider is None:
                    reg = registry_instance if registry_instance is not None else ProviderRegistry()
                    active_provider = _create_provider_from_registry(
                        reg,
                        resolved,
                        merged_cfg,
                        explicit_model="model" in overrides,
                    )
                    owns_provider = True

                voice_handles: dict[str, VoiceHandle | None] = {}
                failed_prepare_errors: dict[
                    str, TTSSynthesisError | AudioProcessingError | RuntimeError
                ] = {}
                needed_prepare_set = set(speakers_needing_prepare)
                prepare_sequence = list(speakers_needing_prepare)
                if not caps.supports_voice_profiles:
                    auto_needed_positions = [
                        idx
                        for idx, spk_name in enumerate(speakers)
                        if spk_name in needed_prepare_set
                        and resolved.voices[spk_name].mode == "auto"
                    ]
                    if auto_needed_positions:
                        max_auto_pos = max(auto_needed_positions)
                        prepare_sequence = [
                            spk_name
                            for idx, spk_name in enumerate(speakers)
                            if spk_name in needed_prepare_set
                            or (idx < max_auto_pos and resolved.voices[spk_name].mode == "auto")
                        ]

                total_prep = len(speakers_needing_prepare)
                prep_idx = 0
                for spk in prepare_sequence:
                    is_needed_speaker = spk in needed_prepare_set
                    if is_needed_speaker:
                        prep_idx += 1
                        self._emit(
                            "voices", prep_idx - 1, total_prep, f"Preparing voice for '{spk}'..."
                        )
                    prof = resolved.voices[spk]
                    eff_prof = replace(prof, denoise=resolved.resolve_turn_denoise(spk))
                    anchor_sel = speaker_anchors[spk]
                    anchor_seed = speaker_anchor_seeds[spk]
                    p_key = speaker_prompt_keys[spk]
                    cached_pt = cached_prompt_paths.get(spk)

                    cached_anchor_tuple: tuple[Any, int] | None = None
                    if (
                        is_needed_speaker
                        and cached_pt is None
                        and not anchor_sel.is_calibration
                        and anchor_sel.source_turn_index is not None
                    ):
                        src_idx = anchor_sel.source_turn_index
                        if not turn_has_seed_override[src_idx]:
                            src_buf = cached_turn_buffers[src_idx]
                            if (
                                src_buf is None
                                and resolved.use_cache
                                and src_idx not in selected_turn_indices
                            ):
                                src_buf = cache.get_turn(turn_keys[src_idx])
                            if (
                                src_buf is not None
                                and abs(turn_eff_speeds[src_idx] - 1.0) <= 1e-6
                                and turn_eff_langs[src_idx] == anchor_sel.language
                                and turn_eff_denoise[src_idx] == eff_prof.denoise
                            ):
                                mono_anchor = src_buf.to_mono()
                                cached_anchor_tuple = (
                                    mono_anchor.samples[:, 0],
                                    mono_anchor.sample_rate,
                                )

                    try:
                        handle = active_provider.prepare_voice(
                            spk,
                            eff_prof,
                            anchor_text=anchor_sel.text,
                            anchor_language=anchor_sel.language,
                            anchor_seed=anchor_seed,
                            cached_prompt_path=cached_pt,
                            cached_anchor_audio=cached_anchor_tuple,
                        )
                    except (TTSSynthesisError, AudioProcessingError, RuntimeError) as exc:
                        if resolved.on_error == "fail":
                            if isinstance(exc, (TTSSynthesisError, AudioProcessingError)):
                                raise
                            raise TTSSynthesisError(str(exc)) from exc
                        logger.warning(
                            "Voice preparation failed for speaker '%s' under on_error=%s: %s",
                            spk,
                            resolved.on_error,
                            exc,
                        )
                        failed_prepare_errors[spk] = exc
                        handle = None

                    if not is_needed_speaker:
                        continue

                    voice_handles[spk] = handle

                    if (
                        handle is not None
                        and handle.payload is not None
                        and caps.supports_voice_profiles
                    ):
                        if resolved.use_cache and cached_pt is None and p_key != "unlocked":
                            cache.save_prompt(
                                p_key,
                                handle,
                                active_provider,
                                metadata={"speaker": spk, "mode": eff_prof.mode},
                                ext=prompt_ext,
                            )
                        if save_voices_path is not None and spk not in saved_voice_profiles:
                            save_voices_path.mkdir(parents=True, exist_ok=True)
                            export_path = save_voices_path / speaker_export_filenames[spk]
                            active_provider.save_voice_handle(handle, export_path)
                            saved_voice_profiles[spk] = export_path

                    voice_msg = (
                        f"Voice preparation failed for '{spk}'."
                        if spk in failed_prepare_errors
                        else f"Prepared voice for '{spk}'."
                    )
                    self._emit("voices", prep_idx, total_prep, voice_msg)

                total_selected = len(ordered_selected_turns)
                synth_provider: TTSProvider = active_provider
                miss_turns = [
                    idx for idx in ordered_selected_turns if cached_turn_buffers[idx] is None
                ]

                # Parallelism gate: only providers that declare concurrent-synthesis support
                # may run turns on a worker pool; otherwise fall back to the sequential path.
                workers = 1
                if resolved.jobs > 1:
                    if get_provider_capabilities(synth_provider).supports_concurrent_synthesis:
                        workers = max(1, min(resolved.jobs, len(miss_turns)))
                    else:
                        logger.warning(
                            "jobs=%d requested but provider '%s' does not support concurrent "
                            "synthesis; falling back to sequential synthesis.",
                            resolved.jobs,
                            synth_provider.name,
                        )

                # Set once a failure that must stop the run is observed, so no new turn starts.
                abort_event = threading.Event()

                def _process_turn(turn_idx: int) -> _TurnOutcome:
                    turn = turns[turn_idx]
                    spk = turn.speaker
                    prof = resolved.voices[spk]
                    eff_prof = replace(prof, denoise=resolved.resolve_turn_denoise(spk))
                    handle = voice_handles.get(spk)
                    anchor_sel = speaker_anchors[spk]
                    eff_speed = turn_eff_speeds[turn_idx]
                    eff_lang = turn_eff_langs[turn_idx]
                    eff_denoise = turn_eff_denoise[turn_idx]
                    synth_text = turn_synth_texts[turn_idx]
                    occ_idx = turn_occ_indices[turn_idx]
                    t_seed = turn_seeds[turn_idx]
                    has_seed_override = turn_has_seed_override[turn_idx]
                    t_key = turn_keys[turn_idx]
                    eff_speaker_seed = prof.seed if prof.seed is not None else resolved.seed
                    is_whisper = _is_whisper_profile(eff_prof, speaker_canonical_instruct[spk])

                    # Reuse Tier 1 / Tier 2a anchor_audio directly only when parameters and seed match.
                    reused_anchor: AudioBuffer | None = None
                    if (
                        handle is not None
                        and not anchor_sel.is_calibration
                        and anchor_sel.source_turn_index == turn_idx
                        and not has_seed_override
                        and abs(eff_speed - 1.0) <= 1e-6
                        and eff_lang == anchor_sel.language
                        and eff_denoise == eff_prof.denoise
                    ):
                        reused_anchor = _coerce_anchor_buffer(handle.anchor_audio)

                    anchor_anomalies: tuple[TurnAnomaly, ...] = ()
                    if reused_anchor is not None:
                        anchor_anomalies = inspect_turn_audio(
                            reused_anchor,
                            synth_text,
                            speed=eff_speed,
                            is_whisper=is_whisper,
                        )
                        if not anchor_anomalies:
                            turn_buf = reused_anchor
                            if resolved.use_cache:
                                cache.save_turn(
                                    t_key,
                                    turn_buf,
                                    metadata={"speaker": spk, "line_no": turn.line_no},
                                )
                            return _TurnOutcome(
                                turn_idx=turn_idx,
                                audio=TurnAudio(
                                    speaker=spk,
                                    buffer=turn_buf,
                                    turn_index=turn_idx,
                                    line_no=turn.line_no,
                                    text=turn.text,
                                ),
                                counts_success=True,
                                message=f"Turn {turn_idx + 1}/{len(turns)} (anchor reused)",
                            )

                    try:
                        if spk in failed_prepare_errors:
                            raise failed_prepare_errors[spk]
                        req_speed = eff_speed if synth_provider.supports_native_speed else 1.0

                        if reused_anchor is not None:
                            best_buf = reused_anchor
                            best_anomalies = anchor_anomalies
                        else:
                            req = SynthesisRequest(
                                text=synth_text,
                                speaker=spk,
                                profile=eff_prof,
                                language=eff_lang,
                                speed=req_speed,
                                seed=t_seed,
                                denoise=eff_denoise,
                                num_step=resolved.num_step,
                                guidance_scale=resolved.guidance_scale,
                                normalize_text=resolved.normalize_text,
                            )
                            synth = synth_provider.synthesize(req, handle)
                            best_buf = AudioBuffer.from_synthesized(synth)
                            if (
                                not synth_provider.supports_native_speed
                                and abs(eff_speed - 1.0) > 1e-6
                            ):
                                best_buf = time_stretch(best_buf, eff_speed)
                            best_anomalies = inspect_turn_audio(
                                best_buf,
                                synth_text,
                                speed=eff_speed,
                                is_whisper=is_whisper,
                            )

                        if best_anomalies and merged_cfg.qc_retry_attempts > 0:
                            retry_base_seed = t_seed if has_seed_override else eff_speaker_seed
                            for attempt in range(1, merged_cfg.qc_retry_attempts + 1):
                                retry_seed = (
                                    derive_turn_seed(
                                        retry_base_seed,
                                        spk,
                                        turn.text,
                                        occ_idx,
                                        attempt=attempt,
                                    )
                                    if retry_base_seed is not None
                                    else None
                                )
                                retry_req = SynthesisRequest(
                                    text=synth_text,
                                    speaker=spk,
                                    profile=eff_prof,
                                    language=eff_lang,
                                    speed=req_speed,
                                    seed=retry_seed,
                                    denoise=eff_denoise,
                                    num_step=resolved.num_step,
                                    guidance_scale=resolved.guidance_scale,
                                    normalize_text=resolved.normalize_text,
                                )
                                retry_synth = synth_provider.synthesize(retry_req, handle)
                                cand_buf = AudioBuffer.from_synthesized(retry_synth)
                                if (
                                    not synth_provider.supports_native_speed
                                    and abs(eff_speed - 1.0) > 1e-6
                                ):
                                    cand_buf = time_stretch(cand_buf, eff_speed)
                                cand_anomalies = inspect_turn_audio(
                                    cand_buf,
                                    synth_text,
                                    speed=eff_speed,
                                    is_whisper=is_whisper,
                                )
                                if len(cand_anomalies) < len(best_anomalies):
                                    best_buf = cand_buf
                                    best_anomalies = cand_anomalies
                                if not best_anomalies:
                                    break

                        if best_anomalies:
                            codes = ", ".join(a.code for a in best_anomalies)
                            details = "; ".join(f"{a.code}: {a.message}" for a in best_anomalies)
                            logger.warning(
                                "Turn %d (line %s, speaker=%r) failed audio anomaly check "
                                "after %d retry attempt(s) [%s]: %s",
                                turn_idx,
                                turn.line_no,
                                spk,
                                merged_cfg.qc_retry_attempts,
                                codes,
                                details,
                            )
                            if merged_cfg.qc_strict:
                                raise TTSSynthesisError(
                                    f"Turn {turn_idx} (speaker '{spk}') rejected by audio QC "
                                    f"guard [{codes}]: {details}"
                                )

                        turn_buf = best_buf
                        if resolved.use_cache and not any(
                            a.code == "SILENT_TURN" for a in best_anomalies
                        ):
                            cache.save_turn(
                                t_key,
                                turn_buf,
                                metadata={"speaker": spk, "line_no": turn.line_no},
                            )
                        return _TurnOutcome(
                            turn_idx=turn_idx,
                            audio=TurnAudio(
                                speaker=spk,
                                buffer=turn_buf,
                                turn_index=turn_idx,
                                line_no=turn.line_no,
                                text=turn.text,
                            ),
                            counts_success=True,
                            message=f"Synthesized turn {turn_idx + 1}/{len(turns)} ({spk}).",
                        )
                    except (TTSSynthesisError, AudioProcessingError, RuntimeError) as exc:
                        if resolved.on_error == "fail":
                            # Flag the abort before logging so no new turn can start after this.
                            abort_event.set()
                        err_type = type(exc).__name__
                        logger.error(
                            "[ERROR] Turn %d (line %s, speaker=%r): %s: %s",
                            turn_idx,
                            turn.line_no,
                            spk,
                            err_type,
                            exc,
                        )
                        turn_error = TurnError(
                            turn_index=turn_idx,
                            line_no=turn.line_no,
                            speaker=spk,
                            error_type=err_type,
                            message=str(exc),
                        )
                        fallback: TurnAudio | None = None
                        if resolved.on_error == "silence":
                            # 2.0 s placeholder, never cached.
                            fallback = TurnAudio(
                                speaker=spk,
                                buffer=AudioBuffer.silence(2.0, synth_provider.sample_rate, 1),
                                is_error_fallback=True,
                                turn_index=turn_idx,
                                line_no=turn.line_no,
                                text=turn.text,
                            )
                        return _TurnOutcome(
                            turn_idx=turn_idx,
                            audio=fallback,
                            counts_success=False,
                            message=f"Synthesized turn {turn_idx + 1}/{len(turns)} ({spk}).",
                            error=turn_error,
                            exc=exc,
                        )

                def _record_outcome(outcome: _TurnOutcome) -> None:
                    nonlocal successful_turns
                    if outcome.error is not None:
                        turn_errors.append(outcome.error)
                    turn_results[outcome.turn_idx] = outcome.audio
                    if outcome.counts_success:
                        successful_turns += 1

                def _raise_failure(exc: BaseException) -> NoReturn:
                    if isinstance(exc, (TTSSynthesisError, AudioProcessingError)):
                        raise exc
                    if isinstance(exc, RuntimeError):
                        raise TTSSynthesisError(str(exc)) from exc
                    raise exc

                if workers <= 1:
                    for pos, turn_idx in enumerate(ordered_selected_turns, start=1):
                        if cached_turn_buffers[turn_idx] is not None:
                            self._emit(
                                "synthesize",
                                pos,
                                total_selected,
                                f"Turn {turn_idx + 1}/{len(turns)} (cache hit)",
                            )
                            continue

                        cache_misses += 1
                        outcome = _process_turn(turn_idx)
                        _record_outcome(outcome)
                        if outcome.exc is not None and resolved.on_error == "fail":
                            _raise_failure(outcome.exc)
                        self._emit("synthesize", pos, total_selected, outcome.message)
                else:
                    completed_count = 0
                    for turn_idx in ordered_selected_turns:
                        if cached_turn_buffers[turn_idx] is not None:
                            completed_count += 1
                            self._emit(
                                "synthesize",
                                completed_count,
                                total_selected,
                                f"Turn {turn_idx + 1}/{len(turns)} (cache hit)",
                            )
                    cache_misses += len(miss_turns)

                    def _run_task(turn_idx: int) -> _TurnOutcome | None:
                        if abort_event.is_set():
                            return None
                        try:
                            return _process_turn(turn_idx)
                        except BaseException:
                            abort_event.set()
                            raise

                    fatal_failures: dict[int, BaseException] = {}
                    executor = ThreadPoolExecutor(
                        max_workers=workers, thread_name_prefix="podgen-synth"
                    )
                    try:
                        future_turns = {executor.submit(_run_task, idx): idx for idx in miss_turns}
                        pending: set[Future[_TurnOutcome | None]] = set(future_turns)
                        while pending:
                            done, pending = wait(pending, return_when=FIRST_COMPLETED)
                            for fut in sorted(done, key=lambda f: future_turns[f]):
                                fut_turn_idx = future_turns[fut]
                                if fut.cancelled():
                                    continue
                                try:
                                    outcome_or_none = fut.result()
                                except Exception as exc:
                                    fatal_failures[fut_turn_idx] = exc
                                    abort_event.set()
                                    for other in pending:
                                        other.cancel()
                                    continue
                                if outcome_or_none is None:
                                    continue
                                if outcome_or_none.exc is not None and resolved.on_error == "fail":
                                    fatal_failures[fut_turn_idx] = outcome_or_none.exc
                                    abort_event.set()
                                    for other in pending:
                                        other.cancel()
                                    continue
                                _record_outcome(outcome_or_none)
                                completed_count += 1
                                self._emit(
                                    "synthesize",
                                    completed_count,
                                    total_selected,
                                    outcome_or_none.message,
                                )
                    finally:
                        # Always wait for in-flight turns (no orphan threads), including on
                        # KeyboardInterrupt; queued turns that never started are dropped.
                        abort_event.set()
                        executor.shutdown(wait=True, cancel_futures=True)

                    if fatal_failures:
                        _raise_failure(fatal_failures[min(fatal_failures)])
                    turn_errors.sort(key=lambda err: err.turn_index)

            if owns_provider and active_provider is not None:
                active_provider.close()
                provider_closed = True
        finally:
            if owns_provider and active_provider is not None and not provider_closed:
                active_provider.close()

        if len(ordered_selected_turns) > 0 and successful_turns == 0:
            raise TTSSynthesisError(
                f"All {len(ordered_selected_turns)} dialogue turns failed during synthesis; "
                "aborting export."
            )

        if turn_errors:
            logger.warning(
                "Completed synthesis with %d turn error(s) under on_error=%s (%d/%d turns succeeded).",
                len(turn_errors),
                resolved.on_error,
                successful_turns,
                len(ordered_selected_turns),
            )

        # Build timeline items preserving selected chapters, pauses, @sfx, and non-skipped turns.
        timeline_items: list[TimelineItem] = []
        next_turn_idx = 0
        for item_idx, item in enumerate(parsed.items):
            if isinstance(item, ScriptTurn):
                curr_turn_idx = next_turn_idx
                next_turn_idx += 1
                if item_idx in selected_item_indices and curr_turn_idx in selected_turn_indices:
                    t_audio = turn_results[curr_turn_idx]
                    if t_audio is not None:
                        timeline_items.append(t_audio)
            elif item_idx in selected_item_indices:
                if isinstance(item, (ChapterItem, PauseItem)):
                    timeline_items.append(item)
                elif isinstance(item, SfxItem):
                    timeline_items.append(loaded_sfx[item_idx])

        self._emit("mix", 0, 1, "Mixing and mastering audio timeline...")
        mix_config = MixConfig(
            sample_rate=resolved.sample_rate,
            channels=resolved.channels,
            target_lufs=resolved.target_lufs,
            pause_scale=resolved.pause_scale,
            bg_music_offset_db=resolved.bg_music_db,
        )
        mix_result = mix_podcast(
            timeline_items,
            intro_music=intro_buf,
            outro_music=outro_buf,
            background_music=bg_buf,
            config=mix_config,
        )
        self._emit("mix", 1, 1, "Audio timeline mixed.")
        self._emit(
            "master",
            1,
            1,
            f"Mastered to {mix_result.integrated_lufs:.1f} LUFS "
            f"(peak {mix_result.true_peak_dbtp:.1f} dBTP).",
        )

        eff_qc_profile = validated_qc_profile or (
            "mono_speech" if mix_result.buffer.num_channels == 1 else "apple_podcasts"
        )
        qc_report = evaluate_qc(
            mix_result.loudness_metrics or mix_result.buffer,
            profile=eff_qc_profile,
            limiter=mix_result.limiter_stats,
            speaker_lufs=mix_result.speaker_lufs,
        )
        exported_qc_report_path: Path | None = None
        if qc_report_out_path is not None:
            exported_qc_report_path = _atomic_write_text(
                qc_report_out_path,
                json.dumps(qc_report.to_dict(), indent=2) + "\n",
            )
        if merged_cfg.qc_strict and not qc_report.passed:
            failed_summary = "; ".join(
                f"{check.name}: {check.detail}" for check in qc_report.checks if not check.passed
            )
            raise AudioProcessingError(
                f"Broadcast QC failed for profile '{qc_report.profile}': {failed_summary}"
            )

        self._emit("export", 0, 1, f"Exporting audio to '{out_path}'...")
        exported_path = export_audio(
            mix_result.buffer,
            out_path,
            metadata=parsed.metadata,
            chapters=mix_result.chapters,
        )

        chapter_files: list[Path] = []
        if resolved.chapter_split:
            stem = exported_path.stem
            ext = exported_path.suffix
            if mix_result.chapters:
                sr = mix_result.buffer.sample_rate
                total_frames = mix_result.buffer.num_frames
                chapters = mix_result.chapters
                n_chapters = len(chapters)
                for idx_pos, ch in enumerate(chapters):
                    start_frame = (
                        0 if idx_pos == 0 else max(0, min(total_frames, round(ch.start_s * sr)))
                    )
                    end_frame = (
                        total_frames
                        if idx_pos == n_chapters - 1
                        else max(start_frame, min(total_frames, round(ch.end_s * sr)))
                    )
                    ch_buf = mix_result.buffer.slice_frames(start_frame, end_frame)
                    slug = slugify_chapter_title(ch.title)
                    ch_path = exported_path.parent / f"{stem}_{ch.index:02d}_{slug}{ext}"
                    if ch_buf.num_frames == 0:
                        logger.warning(
                            "Chapter %d (%r) has 0 frames; padding 10ms silence for valid export to '%s'.",
                            ch.index,
                            ch.title,
                            ch_path.name,
                        )
                        ch_buf = AudioBuffer.silence(0.01, sr, mix_result.buffer.num_channels)
                    else:
                        ch_buf = ch_buf.fade_in(0.005).fade_out(0.005)
                    export_audio(
                        ch_buf,
                        ch_path,
                        metadata=replace(parsed.metadata, title=ch.title),
                    )
                    chapter_files.append(ch_path)
            else:
                logger.warning(
                    "No chapters declared in script; exporting single split file '%s_01_episode%s'.",
                    stem,
                    ext,
                )
                ch_path = exported_path.parent / f"{stem}_01_episode{ext}"
                export_audio(mix_result.buffer, ch_path, metadata=parsed.metadata)
                chapter_files.append(ch_path)

        transcript_files: dict[str, Path] = {}
        if validated_transcript_formats:
            transcript_files = export_transcripts(
                mix_result.turns,
                exported_path,
                validated_transcript_formats,
                chapters=mix_result.chapters,
                metadata=parsed.metadata,
            )

        exported_show_notes: Path | None = None
        if show_notes_out_path is not None:
            exported_show_notes = export_show_notes(
                parsed.metadata,
                show_notes_out_path,
                chapters=mix_result.chapters,
                turns=mix_result.turns,
                duration_s=mix_result.buffer.duration_s,
            )

        self._emit("export", 1, 1, f"Exported podcast to '{exported_path}'.")

        return PipelineResult(
            output_path=exported_path,
            duration_s=mix_result.buffer.duration_s,
            sample_rate=mix_result.buffer.sample_rate,
            channels=mix_result.buffer.num_channels,
            integrated_lufs=mix_result.integrated_lufs,
            true_peak_dbtp=mix_result.true_peak_dbtp,
            chapters=mix_result.chapters,
            chapter_files=tuple(chapter_files),
            saved_voice_profiles=saved_voice_profiles,
            cache_hits=cache_hits,
            cache_misses=cache_misses,
            errors=tuple(turn_errors),
            turns=mix_result.turns,
            transcript_files=transcript_files,
            show_notes_path=exported_show_notes,
            qc_report=qc_report,
            qc_report_path=exported_qc_report_path,
        )

    generate = run


LiteralStage = Literal["validate", "voices", "synthesize", "mix", "master", "export"]


__all__ = [
    "PipelineConfig",
    "PodcastPipeline",
    "parse_turns_slice",
    "resolve_chapter_slice",
    "slugify_chapter_title",
]
