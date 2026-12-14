"""Podcast generation pipeline orchestrator: validation, voice locking, caching, DSP, export."""

from __future__ import annotations

import contextlib
import inspect
import logging
import os
import re
import shutil
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, Literal

from podgen.audio import (
    SUPPORTED_EXPORT_FORMATS,
    AudioBuffer,
    MixConfig,
    SfxAudio,
    TimelineItem,
    TurnAudio,
    export_audio,
    load_audio,
    mix_podcast,
    time_stretch,
)
from podgen.cache import PodgenCache, compute_prompt_key, compute_turn_key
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
from podgen.models import (
    ChannelsOption,
    ChapterItem,
    OnErrorPolicy,
    ParsedScript,
    PauseItem,
    PipelineResult,
    ProgressCallback,
    ProgressEvent,
    SampleRateOption,
    ScriptTurn,
    SfxItem,
    SynthesisRequest,
    SynthesizedAudio,
    TurnError,
    VoiceHandle,
    VoiceProfile,
)
from podgen.parser import parse_script, validate_script
from podgen.tts import (
    VOICE_PRESETS,
    AnchorSelection,
    ProviderRegistry,
    TTSProvider,
    adapt_instruct_for_language,
    derive_anchor_seed,
    derive_turn_seed,
    select_anchor_for_speaker,
    validate_instruct,
)

logger = logging.getLogger("podgen.pipeline")

_VOICE_VALIDATION_CODES: frozenset[str] = frozenset({"UNKNOWN_PRESET", "INVALID_INSTRUCT"})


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
    guidance_scale: float | None = None
    normalize_text: bool | None = None
    model: str | None = None
    device: str | None = None
    dtype: str | None = None
    asr_model: str | None = None
    asr_device: str | None = None
    voices_file: Path | str | None = None


def slugify_chapter_title(title: str) -> str:
    """Convert a chapter title into a safe, Unicode-aware, max-48-char filename slug."""
    raw = re.sub(r"[^\w]+", "-", title.lower(), flags=re.UNICODE).strip("-")
    slug = raw[:48].rstrip("-")
    return slug or "chapter"


def _merge_pipeline_configs(
    base: PipelineConfig, override: PipelineConfig | None
) -> PipelineConfig:
    if override is None:
        return base
    merged: dict[str, Any] = {}
    for field_name in base.__dataclass_fields__:
        val = getattr(override, field_name)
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


def _safe_speaker_filename(speaker: str, used_stems: set[str]) -> str:
    base = re.sub(r"[^\w\-]+", "_", speaker, flags=re.UNICODE).strip("_") or "speaker"
    candidate = base
    suffix_idx = 2
    while candidate in used_stems:
        candidate = f"{base}_{suffix_idx}"
        suffix_idx += 1
    used_stems.add(candidate)
    return f"{candidate}.pt"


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


def _create_provider_from_registry(
    registry: ProviderRegistry,
    resolved: ResolvedConfig,
    cfg: PipelineConfig,
) -> TTSProvider:
    provider_cls = registry.get(resolved.provider)
    candidate_kwargs: dict[str, Any] = {
        "model_id": resolved.model,
        "device": resolved.device,
        "dtype": resolved.dtype,
        "asr_model": cfg.asr_model,
        "asr_device": cfg.asr_device,
        "num_step": resolved.num_step,
        "guidance_scale": resolved.guidance_scale,
        "normalize_text": resolved.normalize_text,
    }
    try:
        sig = inspect.signature(provider_cls.__init__)
    except (TypeError, ValueError):
        return registry.create(resolved.provider)

    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return registry.create(resolved.provider, **candidate_kwargs)
    filtered = {k: v for k, v in candidate_kwargs.items() if k in params}
    return registry.create(resolved.provider, **filtered)


def _canonical_instruct_for_profile(profile: VoiceProfile) -> str | None:
    if profile.preset is not None:
        if profile.preset not in VOICE_PRESETS:
            raise VoiceValidationError(
                f"Unknown voice preset {profile.preset!r}. "
                f"Available presets: {', '.join(sorted(VOICE_PRESETS))}."
            )
        return VOICE_PRESETS[profile.preset].instruct
    if profile.instruct is not None:
        return validate_instruct(profile.instruct)
    return None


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


def _coerce_anchor_buffer(raw_anchor: Any) -> AudioBuffer | None:
    if raw_anchor is None:
        return None
    if isinstance(raw_anchor, AudioBuffer):
        return raw_anchor
    if isinstance(raw_anchor, SynthesizedAudio):
        return AudioBuffer.from_synthesized(raw_anchor)
    return None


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
        merged_cfg = _merge_pipeline_configs(self._default_config, config)

        raw_out = output_path if output_path is not None else merged_cfg.output_path
        if raw_out is None:
            raise ConfigurationError("Missing output_path for PodcastPipeline.run().")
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

        self._emit("validate", 0, 1, "Parsing and validating script...")
        if isinstance(script, ParsedScript):
            parsed = script
        elif isinstance(script, (str, Path)):
            parsed = parse_script(
                script,
                validate_assets=False,
                known_presets=VOICE_PRESETS.keys(),
                instruct_validator=validate_instruct,
            )
        else:
            raise ConfigurationError(
                f"PodcastPipeline.run expected Path, str, or ParsedScript, got {type(script).__name__}."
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
                    known_presets=VOICE_PRESETS.keys(),
                    instruct_validator=validate_instruct,
                    default_denoise=default_denoise,
                )
            except (UnicodeDecodeError, ValueError) as exc:
                raise ConfigurationError(f"Failed to read voices file '{vf_path}': {exc}") from exc

        combined_cli_voices: dict[str, VoiceProfile] = {}
        if merged_cfg.voices is not None:
            combined_cli_voices.update(merged_cfg.voices)
        if cli_voices is not None:
            combined_cli_voices.update(cli_voices)

        overrides: dict[str, Any] = _config_to_overrides(merged_cfg)
        if explicit_overrides is not None:
            overrides.update(explicit_overrides)

        resolved = resolve_config(
            overrides,
            parsed,
            env_settings,
            cli_voices=combined_cli_voices or None,
            cast_voices=effective_cast_voices,
            cli_base_dir=cli_base_dir,
        )

        effective_parsed = replace(
            parsed,
            metadata=replace(
                parsed.metadata,
                intro_music=resolved.intro_music,
                outro_music=resolved.outro_music,
                background_music=resolved.background_music,
            ),
        )
        report = validate_script(
            effective_parsed,
            voices=resolved.voices,
            check_assets=True,
            known_presets=VOICE_PRESETS.keys(),
            instruct_validator=validate_instruct,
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
            if first_err.code in _VOICE_VALIDATION_CODES or any(
                "voice" in err.message.lower() or "reference audio" in err.message.lower()
                for err in report.errors
            ):
                raise VoiceValidationError(first_err.message)
            raise ScriptParseError(
                first_err.message,
                line=first_err.line,
                path=parsed.source_path,
            )

        validated_voices: dict[str, VoiceProfile] = {}
        for spk, prof in resolved.voices.items():
            validated_voices[spk] = validate_voice_profile(
                prof,
                known_presets=VOICE_PRESETS.keys(),
                instruct_validator=validate_instruct,
                check_files=True,
            )
        resolved = replace(resolved, voices=validated_voices)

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
                resolved.background_music, label="background_music", source_path=parsed.source_path
            )
            if resolved.background_music is not None
            else None
        )

        loaded_sfx: dict[int, SfxAudio] = {}
        for item_idx, item in enumerate(parsed.items):
            if isinstance(item, SfxItem):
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
        cache = PodgenCache(resolved.cache_dir)

        provider_name = (
            self._injected_provider.name
            if self._injected_provider is not None
            else resolved.provider
        )
        model_id = (
            str(getattr(self._injected_provider, "_model_id", resolved.model))
            if self._injected_provider is not None
            else resolved.model
        )
        asr_model_id = (
            getattr(self._injected_provider, "_asr_model", merged_cfg.asr_model)
            if self._injected_provider is not None
            else merged_cfg.asr_model
        )

        # Precompute speaker anchors, seeds, and prompt keys.
        speaker_canonical_instruct: dict[str, str | None] = {}
        speaker_anchors: dict[str, AnchorSelection] = {}
        speaker_anchor_seeds: dict[str, int | None] = {}
        speaker_prompt_keys: dict[str, str] = {}

        for spk in speakers:
            prof = resolved.voices[spk]
            canonical = _canonical_instruct_for_profile(prof)
            speaker_canonical_instruct[spk] = canonical

            default_spk_lang = prof.language if prof.language is not None else resolved.language
            anchor_sel = select_anchor_for_speaker(turns, default_spk_lang, speaker=spk)
            speaker_anchors[spk] = anchor_sel

            eff_speaker_seed = prof.seed if prof.seed is not None else resolved.seed
            anchor_seed = (
                derive_anchor_seed(eff_speaker_seed, spk) if eff_speaker_seed is not None else None
            )
            speaker_anchor_seeds[spk] = anchor_seed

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
            )

        # Precompute per-turn effective parameters, content-stable seeds, and turn cache keys.
        seen_turn_counts: dict[tuple[str, str], int] = {}
        turn_eff_speeds: list[float] = []
        turn_eff_langs: list[str | None] = []
        turn_eff_denoise: list[bool] = []
        turn_seeds: list[int | None] = []
        turn_keys: list[str] = []

        for turn in turns:
            prof = resolved.voices[turn.speaker]
            occ_key = (turn.speaker, turn.text)
            occ_idx = seen_turn_counts.get(occ_key, 0)
            seen_turn_counts[occ_key] = occ_idx + 1

            eff_speaker_seed = prof.seed if prof.seed is not None else resolved.seed
            t_seed = (
                derive_turn_seed(eff_speaker_seed, turn.speaker, turn.text, occ_idx)
                if eff_speaker_seed is not None
                else None
            )
            eff_speed = resolved.resolve_turn_speed(turn)
            eff_lang = resolved.resolve_turn_language(turn)
            eff_denoise = resolved.resolve_turn_denoise(turn.speaker)
            canonical = speaker_canonical_instruct[turn.speaker]
            eff_instruct = (
                None
                if prof.mode in ("auto", "profile")
                else adapt_instruct_for_language(canonical, eff_lang)
            )
            t_key = compute_turn_key(
                provider_name=provider_name,
                model_id=model_id,
                prompt_key=speaker_prompt_keys[turn.speaker],
                turn_text=turn.text,
                effective_instruct=eff_instruct,
                effective_language=eff_lang,
                effective_speed=eff_speed,
                turn_seed=t_seed,
                denoise=eff_denoise,
                num_step=resolved.num_step,
                guidance_scale=resolved.guidance_scale,
                normalize_text=resolved.normalize_text,
            )

            turn_eff_speeds.append(eff_speed)
            turn_eff_langs.append(eff_lang)
            turn_eff_denoise.append(eff_denoise)
            turn_seeds.append(t_seed)
            turn_keys.append(t_key)

        # Step 1: Probe turn cache BEFORE touching TTS providers or model weights.
        cached_turn_buffers: list[AudioBuffer | None] = [None] * len(turns)
        cache_hits = 0
        cache_misses = 0

        if resolved.use_cache:
            for idx, t_key in enumerate(turn_keys):
                cached_buf = cache.get_turn(t_key)
                if cached_buf is not None:
                    cached_turn_buffers[idx] = cached_buf
                    cache_hits += 1

        speakers_with_misses: set[str] = {
            turns[idx].speaker for idx in range(len(turns)) if cached_turn_buffers[idx] is None
        }

        save_voices_path = (
            resolve_relative_path(merged_cfg.save_voices_dir, cli_base_dir)
            if merged_cfg.save_voices_dir is not None and cli_base_dir is not None
            else (
                Path(merged_cfg.save_voices_dir) if merged_cfg.save_voices_dir is not None else None
            )
        )
        saved_voice_profiles: dict[str, Path] = {}
        used_voice_stems: set[str] = set()
        speaker_export_filenames: dict[str, str] = {
            spk: _safe_speaker_filename(spk, used_voice_stems) for spk in speakers
        }

        # Check which speakers actually need prepare_voice() vs can be satisfied purely from cache.
        speakers_needing_prepare: list[str] = []
        cached_prompt_paths: dict[str, Path | None] = {}
        for spk in speakers:
            p_key = speaker_prompt_keys[spk]
            cached_pt = (
                cache.get_prompt_path(p_key)
                if (resolved.use_cache and p_key != "unlocked")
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
            TurnAudio(speaker=turns[idx].speaker, buffer=buf) if buf is not None else None
            for idx, buf in enumerate(cached_turn_buffers)
        ]
        turn_errors: list[TurnError] = []
        successful_turns = sum(1 for buf in cached_turn_buffers if buf is not None)

        if not speakers_needing_prepare:
            self._emit(
                "voices", len(speakers), len(speakers), "All voices and turns loaded from cache."
            )
            self._emit("synthesize", len(turns), len(turns), "All turns loaded from cache.")
        else:
            owns_provider = self._injected_provider is None
            if self._injected_provider is not None:
                active_provider = self._injected_provider
            else:
                registry = self._registry if self._registry is not None else ProviderRegistry()
                active_provider = _create_provider_from_registry(registry, resolved, merged_cfg)

            try:
                voice_handles: dict[str, VoiceHandle | None] = {}
                failed_prepare_errors: dict[
                    str, TTSSynthesisError | AudioProcessingError | RuntimeError
                ] = {}
                total_prep = len(speakers_needing_prepare)
                for prep_idx, spk in enumerate(speakers_needing_prepare, start=1):
                    self._emit(
                        "voices", prep_idx - 1, total_prep, f"Preparing voice for '{spk}'..."
                    )
                    prof = resolved.voices[spk]
                    eff_prof = replace(prof, denoise=resolved.resolve_turn_denoise(spk))
                    anchor_sel = speaker_anchors[spk]
                    anchor_seed = speaker_anchor_seeds[spk]
                    p_key = speaker_prompt_keys[spk]
                    cached_pt = cached_prompt_paths[spk]

                    cached_anchor_tuple: tuple[Any, int] | None = None
                    if (
                        cached_pt is None
                        and not anchor_sel.is_calibration
                        and anchor_sel.source_turn_index is not None
                    ):
                        src_idx = anchor_sel.source_turn_index
                        src_buf = cached_turn_buffers[src_idx]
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

                    voice_handles[spk] = handle

                    if handle is not None and handle.payload is not None:
                        if resolved.use_cache and cached_pt is None and p_key != "unlocked":
                            cache.save_prompt(
                                p_key,
                                handle,
                                active_provider,
                                metadata={"speaker": spk, "mode": eff_prof.mode},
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

                total_turns = len(turns)
                for turn_idx, turn in enumerate(turns):
                    if cached_turn_buffers[turn_idx] is not None:
                        self._emit(
                            "synthesize",
                            turn_idx + 1,
                            total_turns,
                            f"Turn {turn_idx + 1}/{total_turns} (cache hit)",
                        )
                        continue

                    cache_misses += 1
                    spk = turn.speaker
                    prof = resolved.voices[spk]
                    eff_prof = replace(prof, denoise=resolved.resolve_turn_denoise(spk))
                    handle = voice_handles.get(spk)
                    anchor_sel = speaker_anchors[spk]
                    eff_speed = turn_eff_speeds[turn_idx]
                    eff_lang = turn_eff_langs[turn_idx]
                    eff_denoise = turn_eff_denoise[turn_idx]
                    t_seed = turn_seeds[turn_idx]
                    t_key = turn_keys[turn_idx]

                    # Reuse Tier 1 / Tier 2a anchor_audio directly when parameters match.
                    reused_anchor: AudioBuffer | None = None
                    if (
                        handle is not None
                        and not anchor_sel.is_calibration
                        and anchor_sel.source_turn_index == turn_idx
                        and abs(eff_speed - 1.0) <= 1e-6
                        and eff_lang == anchor_sel.language
                        and eff_denoise == eff_prof.denoise
                    ):
                        reused_anchor = _coerce_anchor_buffer(handle.anchor_audio)

                    if reused_anchor is not None:
                        turn_buf = reused_anchor
                        if resolved.use_cache:
                            cache.save_turn(
                                t_key,
                                turn_buf,
                                metadata={"speaker": spk, "line_no": turn.line_no},
                            )
                        turn_results[turn_idx] = TurnAudio(speaker=spk, buffer=turn_buf)
                        successful_turns += 1
                        self._emit(
                            "synthesize",
                            turn_idx + 1,
                            total_turns,
                            f"Turn {turn_idx + 1}/{total_turns} (anchor reused)",
                        )
                        continue

                    try:
                        if spk in failed_prepare_errors:
                            raise failed_prepare_errors[spk]
                        req_speed = eff_speed if active_provider.supports_native_speed else 1.0
                        req = SynthesisRequest(
                            text=turn.text,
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
                        synth = active_provider.synthesize(req, handle)
                        turn_buf = AudioBuffer.from_synthesized(synth)
                        if (
                            not active_provider.supports_native_speed
                            and abs(eff_speed - 1.0) > 1e-6
                        ):
                            turn_buf = time_stretch(turn_buf, eff_speed)
                        if resolved.use_cache:
                            cache.save_turn(
                                t_key,
                                turn_buf,
                                metadata={"speaker": spk, "line_no": turn.line_no},
                            )
                        turn_results[turn_idx] = TurnAudio(speaker=spk, buffer=turn_buf)
                        successful_turns += 1
                    except (TTSSynthesisError, AudioProcessingError, RuntimeError) as exc:
                        err_type = type(exc).__name__
                        logger.error(
                            "[ERROR] Turn %d (line %s, speaker=%r): %s: %s",
                            turn_idx,
                            turn.line_no,
                            spk,
                            err_type,
                            exc,
                        )
                        turn_errors.append(
                            TurnError(
                                turn_index=turn_idx,
                                line_no=turn.line_no,
                                speaker=spk,
                                error_type=err_type,
                                message=str(exc),
                            )
                        )
                        if resolved.on_error == "fail":
                            if isinstance(exc, (TTSSynthesisError, AudioProcessingError)):
                                raise
                            raise TTSSynthesisError(str(exc)) from exc
                        if resolved.on_error == "skip":
                            turn_results[turn_idx] = None
                        else:
                            # on_error == "silence": 2.0 s placeholder, never cached.
                            turn_results[turn_idx] = TurnAudio(
                                speaker=spk,
                                buffer=AudioBuffer.silence(2.0, active_provider.sample_rate, 1),
                                is_error_fallback=True,
                            )

                    self._emit(
                        "synthesize",
                        turn_idx + 1,
                        total_turns,
                        f"Synthesized turn {turn_idx + 1}/{total_turns} ({spk}).",
                    )
            finally:
                if owns_provider:
                    active_provider.close()

        if len(turns) > 0 and successful_turns == 0:
            raise TTSSynthesisError(
                f"All {len(turns)} dialogue turns failed during synthesis; aborting export."
            )

        if turn_errors:
            logger.warning(
                "Completed synthesis with %d turn error(s) under on_error=%s (%d/%d turns succeeded).",
                len(turn_errors),
                resolved.on_error,
                successful_turns,
                len(turns),
            )

        # Build timeline items preserving chapters, pauses, @sfx, and non-skipped turns.
        timeline_items: list[TimelineItem] = []
        next_turn_idx = 0
        for item_idx, item in enumerate(parsed.items):
            if isinstance(item, (ChapterItem, PauseItem)):
                timeline_items.append(item)
            elif isinstance(item, SfxItem):
                timeline_items.append(loaded_sfx[item_idx])
            elif isinstance(item, ScriptTurn):
                t_audio = turn_results[next_turn_idx]
                next_turn_idx += 1
                if t_audio is not None:
                    timeline_items.append(t_audio)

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
        )

    generate = run


LiteralStage = Literal["validate", "voices", "synthesize", "mix", "master", "export"]


__all__ = [
    "PipelineConfig",
    "PodcastPipeline",
    "slugify_chapter_title",
]
