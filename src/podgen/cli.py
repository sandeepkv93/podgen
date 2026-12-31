"""Click CLI for PodGen v2.1 (generate, validate, voices, voice-create, cache, doctor, qc, schema)."""

from __future__ import annotations

import dataclasses
import inspect
import json
import logging
import math
import re
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import click

from podgen import __version__
from podgen.exceptions import ConfigurationError, PodgenError

_ASCII_DIGITS_RE = re.compile(r"^[0-9]+$")

_LEGACY_V1_FLAGS: frozenset[str] = frozenset(
    {"-s", "--script", "--speaker-map", "--preview-voices", "--export-json"}
)

_CLI_NON_OVERRIDE_KEYS: frozenset[str] = frozenset(
    {
        "script",
        "out",
        "voice",
        "voices",
        "verbose",
        "quiet",
        "asr_model",
        "asr_device",
        "save_voices_dir",
        "transcript",
        "show_notes",
        "qc_retry",
        "qc_profile",
        "qc_report",
        "qc_strict",
        "turns",
        "chapter",
        "turn_seed",
        "lexicon",
        "dry_run",
        "as_json",
        "progress",
    }
)


class PodgenGroup(click.Group):
    """Root Click group that intercepts legacy PodGen v1 flags with a migration hint."""

    def parse_args(self, ctx: click.Context, args: list[str]) -> list[str]:
        if args:
            first = args[0].split("=", 1)[0]
            if first in _LEGACY_V1_FLAGS:
                raise click.UsageError(
                    f"Legacy PodGen v1 flag '{first}' is not supported in v2.0. "
                    "Use the new subcommands instead:\n"
                    "  podgen generate <script> -o <output.wav>\n"
                    "  podgen validate <script>\n"
                    "  podgen voices\n"
                    "  podgen voice-create -o <voice.pt>",
                    ctx=ctx,
                )
        return super().parse_args(ctx, args)


def _explicit_cli_overrides(ctx: click.Context, params: Mapping[str, Any]) -> dict[str, Any]:
    """Extract only options explicitly supplied on the CLI command line."""
    return {
        key: value
        for key, value in params.items()
        if ctx.get_parameter_source(key) is click.core.ParameterSource.COMMANDLINE
    }


def _sync_cli_log_stream() -> None:
    """Redirect any attached CLI log handler to the current ``sys.stderr``."""
    podgen_logger = logging.getLogger("podgen")
    for handler in podgen_logger.handlers:
        if getattr(handler, "_podgen_cli_handler", False) and isinstance(
            handler, logging.StreamHandler
        ):
            handler.setStream(sys.stderr)


def _configure_cli_logging(*, verbose: bool, quiet: bool) -> None:
    podgen_logger = logging.getLogger("podgen")
    if verbose:
        podgen_logger.setLevel(logging.DEBUG)
    elif quiet:
        podgen_logger.setLevel(logging.ERROR)
    else:
        podgen_logger.setLevel(logging.WARNING)

    cli_handler: logging.StreamHandler[Any] | None = None
    for handler in podgen_logger.handlers:
        if getattr(handler, "_podgen_cli_handler", False) and isinstance(
            handler, logging.StreamHandler
        ):
            cli_handler = handler
            break

    if cli_handler is not None:
        cli_handler.setStream(sys.stderr)
    else:
        new_handler: logging.StreamHandler[Any] = logging.StreamHandler(sys.stderr)
        new_handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        new_handler._podgen_cli_handler = True  # type: ignore[attr-defined]
        podgen_logger.addHandler(new_handler)


def _error_payload(exc: PodgenError) -> dict[str, Any]:
    raw_line = getattr(exc, "line", None)
    raw_path = getattr(exc, "path", None)
    return {
        "error": True,
        "error_type": type(exc).__name__,
        "message": str(exc),
        "line": raw_line if isinstance(raw_line, int) and not isinstance(raw_line, bool) else None,
        "path": str(raw_path) if raw_path is not None else None,
    }


def _emit_error(exc: PodgenError, *, as_json: bool) -> None:
    if as_json:
        click.echo(json.dumps(_error_payload(exc), indent=2, ensure_ascii=False))
    else:
        click.echo(f"Error: {exc}", err=True)


def _stderr_is_tty() -> bool:
    isatty = getattr(sys.stderr, "isatty", None)
    if not callable(isatty):
        return False
    try:
        return bool(isatty())
    except (OSError, ValueError):
        return False


def _resolve_progress_mode(
    progress: str,
    *,
    verbose: bool,
    quiet: bool,
    as_json: bool,
) -> str:
    norm = progress.strip().lower()
    if norm != "auto":
        return norm
    if quiet or as_json:
        return "none"
    if verbose:
        return "lines"
    return "bar" if _stderr_is_tty() else "none"


class _ProgressReporter:
    """Context-managed stderr progress reporter for bar, lines, jsonl, and none modes."""

    def __init__(self, mode: str) -> None:
        self.mode = mode
        self._bar_ctx: Any = None
        self._bar: Any = None
        self._synth_pos = 0

    def __enter__(self) -> _ProgressReporter:
        return self

    def __exit__(self, *_: object) -> None:
        self._close_bar()

    def _close_bar(self) -> None:
        if self._bar_ctx is not None:
            try:
                self._bar_ctx.__exit__(None, None, None)
            finally:
                self._bar_ctx = None
                self._bar = None
                self._synth_pos = 0

    def __call__(self, event: Any) -> None:
        if self.mode == "none":
            return
        if self.mode == "jsonl":
            click.echo(json.dumps(event.to_dict(), ensure_ascii=False), err=True)
            return
        if self.mode == "lines":
            click.echo(
                f"[{event.stage}] ({event.current}/{event.total}) {event.message}",
                err=True,
            )
            return
        if self.mode == "bar":
            if event.stage == "synthesize" and event.total > 0:
                if self._bar is None:
                    self._bar_ctx = click.progressbar(
                        length=event.total,
                        label="Synthesizing",
                        file=sys.stderr,
                        show_pos=True,
                    )
                    self._bar = self._bar_ctx.__enter__()
                    self._synth_pos = 0
                delta = max(0, int(event.current) - self._synth_pos)
                if delta > 0:
                    self._bar.update(delta)
                    self._synth_pos = int(event.current)
                if event.current >= event.total:
                    self._close_bar()
            else:
                self._close_bar()
                click.echo(f"[{event.stage}] {event.message}", err=True)


def _format_execution_plan(plan: Any) -> str:
    """Render a clean human-readable dry-run execution plan summary."""
    out_label = str(plan.output_path) if plan.output_path is not None else "(none)"
    cache_state = "enabled" if plan.use_cache else "disabled"
    lines: list[str] = [
        "PodGen Execution Plan (dry-run)",
        f"Provider: {plan.provider} | Model: {plan.model} | Device: {plan.device} ({plan.dtype})",
        f"Output: {out_label} ({plan.sample_rate} Hz, {plan.channels}ch, {plan.target_lufs:.1f} LUFS)",
        (
            f"Cache: {cache_state} ({plan.cache_dir}) | "
            f"Turns: {len(plan.turns)} ({plan.cache_hits} cached, {plan.cache_misses} to synthesize)"
        ),
        (
            f"Estimated Duration: {plan.estimated_duration_s:.2f}s | "
            f"Chapters: {plan.chapter_count}"
            + (
                f" | Transcripts: {', '.join(plan.transcript_formats)}"
                if plan.transcript_formats
                else ""
            )
        ),
    ]
    slice_desc = getattr(plan, "slice_description", None)
    if slice_desc:
        sel_count = getattr(plan, "selected_turns", len(plan.turns))
        tot_count = getattr(plan, "total_turns", len(plan.turns))
        lines.append(f"Slice: {slice_desc} ({sel_count}/{tot_count} turns)")

    if plan.speakers:
        lines.append("")
        lines.append("Speakers:")
        for spk in plan.speakers:
            detail_parts = [f"mode={spk.mode}"]
            if spk.preset is not None:
                detail_parts.append(f"preset={spk.preset}")
            if spk.voice_id is not None:
                detail_parts.append(f"voice_id={spk.voice_id}")
            if spk.anchor_tier is not None:
                anchor_src = (
                    f"turn {spk.anchor_turn_index + 1}"
                    if spk.anchor_turn_index is not None
                    else "calibration"
                )
                detail_parts.append(f"anchor={spk.anchor_tier} ({anchor_src})")
            prompt_status = "cached" if spk.prompt_cached else "miss"
            detail_parts.append(f"prompt={prompt_status}")
            lines.append(f"  - {spk.speaker}: {', '.join(detail_parts)}")

    if plan.turns:
        lines.append("")
        lines.append("Turns:")
        for turn in plan.turns:
            status = "HIT " if turn.cached else "MISS"
            lang_part = f", {turn.language}" if turn.language else ""
            lines.append(
                f"  [{turn.turn_index + 1:02d}] {status} "
                f"({turn.estimated_duration_s:5.2f}s{lang_part}) "
                f"{turn.speaker}: {turn.text_preview}"
            )

    if plan.warnings:
        lines.append("")
        lines.append(f"Warnings ({len(plan.warnings)}):")
        for warning in plan.warnings:
            loc = f"line {warning.line}" if warning.line is not None else "script"
            lines.append(f"  [{warning.code}] ({loc}): {warning.message}")

    return "\n".join(lines)


def _parse_turn_seed_specs(specs: tuple[str, ...]) -> dict[int, int] | None:
    """Parse repeatable ``--turn-seed <TURN>=<SEED>`` CLI specs into a 1-based mapping."""
    if not specs:
        return None
    parsed: dict[int, int] = {}
    for raw in specs:
        if "=" not in raw:
            raise ConfigurationError(
                f"Invalid --turn-seed value {raw!r}; expected '<TURN>=<SEED>' (e.g. '3=42')."
            )
        raw_turn, raw_seed = raw.split("=", 1)
        turn_str = raw_turn.strip()
        seed_str = raw_seed.strip()
        if _ASCII_DIGITS_RE.fullmatch(turn_str) is None:
            raise ConfigurationError(
                f"Invalid --turn-seed turn number in {raw!r}; expected 1-based integer >= 1."
            )
        if _ASCII_DIGITS_RE.fullmatch(seed_str) is None:
            raise ConfigurationError(
                f"Invalid --turn-seed seed value in {raw!r}; expected non-negative integer >= 0."
            )
        turn_num = int(turn_str)
        seed_val = int(seed_str)
        if turn_num < 1:
            raise ConfigurationError(
                f"Invalid --turn-seed {raw!r}: turn number must be >= 1, got {turn_num}."
            )
        parsed[turn_num] = seed_val
    return parsed


def _parse_cli_voices(
    *,
    voices_file: Path | None,
    voice_specs: tuple[str, ...],
    default_denoise: bool,
    defer_validation: bool = False,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    from podgen.config import load_voices_file, parse_voice_spec
    from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

    known_presets = None if defer_validation else VOICE_PRESETS.keys()
    instruct_validator = None if defer_validation else validate_instruct

    cast_voices = None
    if voices_file is not None:
        try:
            cast_voices = load_voices_file(
                voices_file,
                known_presets=known_presets,
                instruct_validator=instruct_validator,
                default_denoise=default_denoise,
                defer_preset_validation=defer_validation,
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise ConfigurationError(f"Failed to read voices file '{voices_file}': {exc}") from exc

    cli_voices: dict[str, Any] = {}
    for raw_spec in voice_specs:
        speaker, profile = parse_voice_spec(
            raw_spec,
            base_dir=Path.cwd(),
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            default_denoise=default_denoise,
            defer_preset_validation=defer_validation,
        )
        cli_voices[speaker] = profile

    return cast_voices, (cli_voices or None)


def _create_provider(
    provider_name: str,
    *,
    model_id: str,
    device: str,
    dtype: str,
    num_step: int = 32,
    guidance_scale: float = 2.0,
    normalize_text: bool = False,
    asr_model: str | None = None,
    asr_device: str | None = None,
    explicit_model: bool = False,
) -> Any:
    from podgen.tts.registry import ProviderRegistry

    registry = ProviderRegistry()
    provider_cls = registry.get(provider_name)
    norm_provider = provider_name.strip().lower()
    kwargs: dict[str, Any] = {
        "device": device,
        "dtype": dtype,
        "num_step": num_step,
        "guidance_scale": guidance_scale,
        "normalize_text": normalize_text,
        "asr_model": asr_model,
        "asr_device": asr_device,
    }
    if norm_provider in {"omnivoice", "fake"} or explicit_model or model_id != "k2-fsa/OmniVoice":
        kwargs["model_id"] = model_id
    try:
        sig = inspect.signature(provider_cls.__init__)
    except (TypeError, ValueError):
        return registry.create(provider_name)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return registry.create(provider_name, **kwargs)
    filtered = {k: v for k, v in kwargs.items() if k in params}
    return registry.create(provider_name, **filtered)


@click.group(cls=PodgenGroup, context_settings={"help_option_names": ["-h", "--help"]})
@click.version_option(version=__version__, prog_name="podgen")
def cli() -> None:
    """PodGen v2.0 — Multi-speaker AI podcast generator powered by OmniVoice."""


@cli.command("generate")
@click.argument("script", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "-o",
    "--out",
    required=False,
    default=None,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output podcast audio file path (.wav, .flac, .ogg, .mp3, .m4a, .opus). Required unless --dry-run is set.",
)
@click.option(
    "--provider",
    type=str,
    default=None,
    help="TTS provider name (omnivoice, openai, fake).",
)
@click.option("--model", type=str, default=None, help="Model ID or local checkpoint directory.")
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "xpu", "mps", "cpu"], case_sensitive=False),
    default=None,
    help="Inference device.",
)
@click.option(
    "--dtype",
    type=click.Choice(["auto", "float16", "bfloat16", "float32"], case_sensitive=False),
    default=None,
    help="Model tensor precision.",
)
@click.option(
    "--voice",
    multiple=True,
    type=str,
    help="Speaker voice mapping '<Speaker>=<spec>' (repeatable).",
)
@click.option(
    "--voices",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="YAML or JSON cast voices mapping file.",
)
@click.option("--language", type=str, default=None, help="Default episode language code/name.")
@click.option(
    "--num-step",
    type=click.IntRange(1, 256),
    default=None,
    help="OmniVoice diffusion steps (1..256).",
)
@click.option(
    "--jobs",
    type=click.IntRange(1, 32),
    default=None,
    help=(
        "Parallel turn-synthesis workers (1..32; default 1 or PODGEN_JOBS). "
        "Ignored with a warning for providers without concurrent synthesis."
    ),
)
@click.option(
    "--guidance-scale",
    type=click.FloatRange(0.0, 20.0),
    default=None,
    help="Classifier-free guidance scale (0.0..20.0).",
)
@click.option(
    "--seed",
    type=click.IntRange(min=0),
    default=None,
    help="Base deterministic RNG seed (>= 0).",
)
@click.option(
    "--normalize-text/--no-normalize-text",
    default=None,
    help="Enable/disable OmniVoice WeTextProcessing normalization.",
)
@click.option(
    "--denoise/--no-denoise",
    default=None,
    help="Enable/disable OmniVoice reference denoising.",
)
@click.option("--asr-model", type=str, default=None, help="Optional ASR model ID for clone mode.")
@click.option("--asr-device", type=str, default=None, help="Optional ASR device for clone mode.")
@click.option(
    "--save-voices-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Export locked speaker voice prompts (.pt) into this directory.",
)
@click.option(
    "--speed",
    type=click.FloatRange(0.25, 4.0),
    default=None,
    help="Speech speed multiplier (0.25..4.0).",
)
@click.option(
    "--pause-scale",
    type=click.FloatRange(0.0, 10.0),
    default=None,
    help="Multiplier for implicit pauses (0.0..10.0).",
)
@click.option(
    "--intro-music",
    type=str,
    default=None,
    help="Intro music audio path (or 'none' to disable script intro music).",
)
@click.option(
    "--outro-music",
    type=str,
    default=None,
    help="Outro music audio path (or 'none' to disable script outro music).",
)
@click.option(
    "--background-music",
    type=str,
    default=None,
    help="Background music audio path (or 'none' to disable script background music).",
)
@click.option(
    "--bg-music-db",
    type=click.FloatRange(-48.0, 0.0),
    default=None,
    help="Background music level relative to target LUFS (-48.0..0.0 dB).",
)
@click.option(
    "--target-lufs",
    type=click.FloatRange(-30.0, -6.0),
    default=None,
    help="Target integrated loudness in LUFS (-30.0..-6.0).",
)
@click.option(
    "--sample-rate",
    type=click.Choice(["auto", "24000", "44100", "48000"], case_sensitive=False),
    default=None,
    help="Output sample rate (auto, 24000, 44100, 48000).",
)
@click.option(
    "--channels",
    type=click.Choice(["auto", "mono", "stereo"], case_sensitive=False),
    default=None,
    help="Output channel layout (auto, mono, stereo).",
)
@click.option(
    "--chapter-split/--no-chapter-split",
    default=None,
    help="Export separate audio files per chapter alongside the main episode.",
)
@click.option(
    "--transcript",
    multiple=True,
    type=str,
    help="Export timed transcripts: comma-separated formats from vtt,srt,json,md (repeatable).",
)
@click.option(
    "--show-notes",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Export Markdown episode show notes to PATH.",
)
@click.option(
    "--qc-retry",
    type=click.IntRange(0, 10),
    default=0,
    help="Max synthesis retries when pre-cache QC detects turn anomalies (0..10).",
)
@click.option(
    "--qc-profile",
    type=click.Choice(
        ["apple_podcasts", "ebu_r128", "mono_speech", "spotify"],
        case_sensitive=False,
    ),
    default=None,
    help="Broadcast QC profile for post-mastering checks (defaults to mono_speech or apple_podcasts).",
)
@click.option(
    "--qc-report",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write post-mastering EBU R128 broadcast QC report JSON to PATH.",
)
@click.option(
    "--qc-strict",
    is_flag=True,
    default=False,
    help="Reject turns with unresolved QC anomalies and fail if final broadcast QC fails.",
)
@click.option(
    "--turns",
    type=str,
    default=None,
    help="Render a 1-based turn slice preview (e.g. '12-18' or '1,3-5').",
)
@click.option(
    "--chapter",
    type=str,
    default=None,
    help="Render a single chapter preview by title or 1-based index.",
)
@click.option(
    "--turn-seed",
    multiple=True,
    type=str,
    help="Override RNG seed for a 1-based turn '<TURN>=<SEED>' (repeatable).",
)
@click.option(
    "--lexicon",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="YAML or JSON pronunciation lexicon mapping terms to spoken/phonetic text.",
)
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Directory for PodGen turn and prompt cache.",
)
@click.option(
    "--no-cache",
    is_flag=True,
    default=None,
    help="Bypass cache reads and writes for this run.",
)
@click.option(
    "--on-error",
    type=click.Choice(["fail", "skip", "silence"], case_sensitive=False),
    default=None,
    help="Policy when a turn synthesis fails (fail, skip, silence).",
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="Validate script and probe cache/assets without loading TTS models or writing audio.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit generation result or dry-run execution plan as JSON on stdout.",
)
@click.option(
    "--progress",
    type=click.Choice(["auto", "bar", "lines", "jsonl", "none"], case_sensitive=False),
    default="auto",
    help="Progress output mode on stderr (auto, bar, lines, jsonl, none).",
)
@click.option("-v", "--verbose", is_flag=True, default=False, help="Enable verbose logging.")
@click.option("-q", "--quiet", is_flag=True, default=False, help="Suppress progress output.")
@click.pass_context
def generate_cmd(
    ctx: click.Context,
    /,
    script: Path,
    out: Path | None,
    voice: tuple[str, ...],
    voices: Path | None,
    asr_model: str | None,
    asr_device: str | None,
    save_voices_dir: Path | None,
    transcript: tuple[str, ...],
    show_notes: Path | None,
    qc_retry: int,
    qc_profile: str | None,
    qc_report: Path | None,
    qc_strict: bool,
    turns: str | None,
    chapter: str | None,
    turn_seed: tuple[str, ...],
    lexicon: Path | None,
    dry_run: bool,
    as_json: bool,
    progress: str,
    verbose: bool,
    quiet: bool,
    **_: Any,
) -> None:
    """Generate a mixed and mastered podcast episode from SCRIPT."""
    if not dry_run and out is None:
        raise click.UsageError(
            "Missing option '-o' / '--out' (required unless '--dry-run' is set).",
            ctx=ctx,
        )

    _configure_cli_logging(verbose=verbose, quiet=quiet)
    effective_progress = _resolve_progress_mode(
        progress,
        verbose=verbose,
        quiet=quiet,
        as_json=as_json,
    )

    try:
        from podgen.config import load_settings
        from podgen.parser import parse_script
        from podgen.pipeline import PipelineConfig, PodcastPipeline

        settings = load_settings()
        parsed = parse_script(
            script,
            validate_assets=False,
            known_presets=None,
            instruct_validator=None,
            defer_preset_validation=True,
        )
        default_denoise = parsed.metadata.denoise if parsed.metadata.denoise is not None else True
        cast_voices, cli_voices = _parse_cli_voices(
            voices_file=voices,
            voice_specs=voice,
            default_denoise=default_denoise,
            defer_validation=True,
        )
        parsed_turn_seeds = _parse_turn_seed_specs(turn_seed)

        raw_explicit = _explicit_cli_overrides(ctx, ctx.params)
        explicit_overrides = {
            k: v for k, v in raw_explicit.items() if k not in _CLI_NON_OVERRIDE_KEYS
        }

        pipeline_cfg = PipelineConfig(
            save_voices_dir=save_voices_dir,
            asr_model=asr_model,
            asr_device=asr_device,
            transcript_formats=transcript if transcript else None,
            show_notes_path=show_notes,
            qc_retry_attempts=qc_retry,
            qc_profile=qc_profile.lower() if qc_profile is not None else None,
            qc_report_path=qc_report,
            qc_strict=qc_strict,
            turns_slice=turns,
            chapter_filter=chapter,
            turn_seeds=parsed_turn_seeds,
            lexicon_path=lexicon,
        )

        if dry_run:
            pipeline = PodcastPipeline(
                config=pipeline_cfg,
                settings=settings,
            )
            plan = pipeline.plan(
                parsed,
                output_path=out,
                explicit_overrides=explicit_overrides,
                cli_voices=cli_voices,
                cast_voices=cast_voices,
                cli_base_dir=Path.cwd(),
            )
            if as_json:
                click.echo(json.dumps(plan.to_dict(), indent=2, ensure_ascii=False))
            elif not quiet:
                click.echo(_format_execution_plan(plan))
            return

        with _ProgressReporter(effective_progress) as reporter:
            pipeline = PodcastPipeline(
                config=pipeline_cfg,
                progress_callback=reporter if effective_progress != "none" else None,
                settings=settings,
            )
            result = pipeline.run(
                parsed,
                output_path=out,
                explicit_overrides=explicit_overrides,
                cli_voices=cli_voices,
                cast_voices=cast_voices,
                cli_base_dir=Path.cwd(),
            )
    except PodgenError as exc:
        _emit_error(exc, as_json=as_json)
        sys.exit(1)

    if as_json:
        click.echo(json.dumps(result.to_dict(), indent=2, ensure_ascii=False))
        return

    if not quiet:
        click.echo(
            f"Generated {result.output_path} "
            f"({result.duration_s:.2f}s, {result.sample_rate} Hz, {result.channels}ch, "
            f"{result.integrated_lufs:.1f} LUFS, peak {result.true_peak_dbtp:.1f} dBTP)"
        )
        if result.qc_report is not None:
            qc_status = "PASS" if result.qc_report.passed else "FAIL"
            qc_line = (
                f"QC [{result.qc_report.profile}]: {qc_status} "
                f"(LRA {result.qc_report.metrics.loudness_range_lu:.1f} LU, "
                f"DC {result.qc_report.metrics.dc_offset:.4f})"
            )
            if result.qc_report_path is not None:
                qc_line = f"{qc_line} -> {result.qc_report_path}"
            click.echo(qc_line)
        if result.chapter_files:
            click.echo(f"Exported {len(result.chapter_files)} chapter file(s).")
        if result.transcript_files:
            fmts = ", ".join(sorted(result.transcript_files))
            click.echo(f"Exported {len(result.transcript_files)} transcript file(s) ({fmts}).")
        if result.show_notes_path is not None:
            click.echo(f"Exported show notes to {result.show_notes_path}.")
        if result.saved_voice_profiles:
            click.echo(f"Saved {len(result.saved_voice_profiles)} voice profile(s).")
        if result.errors:
            click.echo(
                f"Warning: {len(result.errors)} turn(s) failed during generation.",
                err=True,
            )


@cli.command("validate")
@click.argument("script", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--provider",
    type=str,
    default=None,
    help="TTS provider to validate presets/capabilities against (defaults to OmniVoice built-ins).",
)
@click.option(
    "--voice",
    multiple=True,
    type=str,
    help="Speaker voice mapping '<Speaker>=<spec>' (repeatable).",
)
@click.option(
    "--voices",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="YAML or JSON cast voices mapping file.",
)
@click.option(
    "--lexicon",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="YAML or JSON pronunciation lexicon file to merge with script pronunciations.",
)
@click.option(
    "--preview-tts",
    is_flag=True,
    default=False,
    help="Preview turns transformed by the merged pronunciation lexicon.",
)
@click.option(
    "--export-json",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Export parsed lossless script AST to a JSON file.",
)
@click.option(
    "--strict",
    is_flag=True,
    default=False,
    help="Treat validation warnings as errors (exit code 1).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit validation report as JSON on stdout.",
)
def validate_cmd(
    script: Path,
    provider: str | None,
    voice: tuple[str, ...],
    voices: Path | None,
    lexicon: Path | None,
    preview_tts: bool,
    export_json: Path | None,
    strict: bool,
    as_json: bool,
) -> None:
    """Validate SCRIPT structure, assets, voice configs, and inline tags."""
    _sync_cli_log_stream()
    tts_previews: list[dict[str, Any]] = []
    try:
        from podgen.config import validate_voice_profile
        from podgen.parser import export_script_json, parse_script, validate_script
        from podgen.tts.base import get_provider_capabilities
        from podgen.tts.registry import ProviderRegistry
        from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

        parsed = parse_script(
            script,
            validate_assets=False,
            known_presets=None,
            instruct_validator=None,
            defer_preset_validation=True,
        )
        if lexicon is not None or preview_tts:
            from podgen.lexicon import apply_lexicon, load_lexicon_file, merge_lexicons

            file_lexicon = load_lexicon_file(lexicon) if lexicon is not None else None
            if preview_tts:
                effective_lexicon = merge_lexicons(parsed.metadata.pronunciations, file_lexicon)
                for turn_idx, turn in enumerate(parsed.turns):
                    tts_text = apply_lexicon(turn.text, effective_lexicon)
                    if tts_text != turn.text:
                        tts_previews.append(
                            {
                                "turn_index": turn_idx,
                                "turn_number": turn_idx + 1,
                                "line_no": turn.line_no,
                                "speaker": turn.speaker,
                                "original_text": turn.text,
                                "tts_text": tts_text,
                            }
                        )

        default_denoise = parsed.metadata.denoise if parsed.metadata.denoise is not None else True
        cast_voices, cli_voices = _parse_cli_voices(
            voices_file=voices,
            voice_specs=voice,
            default_denoise=default_denoise,
            defer_validation=True,
        )

        merged_voices = dict(parsed.voices)
        if cast_voices is not None:
            merged_voices.update(cast_voices)
        if cli_voices is not None:
            merged_voices.update(cli_voices)

        known_presets: Any = VOICE_PRESETS.keys()
        instruct_validator: Any = validate_instruct
        supported_modes: Any = None
        validate_profile_fn: Any = None
        prov_instance: Any = None

        try:
            if provider is not None:
                norm_prov = provider.strip().lower()
                registry = ProviderRegistry()
                prov_cls = registry.get(norm_prov)
                if norm_prov in {"omnivoice", "fake"}:
                    caps = get_provider_capabilities(prov_cls)
                    supported_modes = caps.supported_modes
                    known_presets = VOICE_PRESETS.keys()
                    instruct_validator = validate_instruct
                else:
                    prov_instance = registry.create(norm_prov)
                    caps = get_provider_capabilities(prov_instance)
                    supported_modes = caps.supported_modes
                    known_presets = prov_instance.list_presets().keys()
                    instruct_validator = None
                    validate_profile_fn = getattr(prov_instance, "validate_profile", None)

            for prof in merged_voices.values():
                v_prof = validate_voice_profile(
                    prof,
                    known_presets=known_presets,
                    instruct_validator=instruct_validator,
                    check_files=False,
                    supported_modes=supported_modes,
                )
                if callable(validate_profile_fn):
                    validate_profile_fn(v_prof)

            report = validate_script(
                parsed,
                voices=merged_voices,
                check_assets=True,
                known_presets=known_presets,
                instruct_validator=instruct_validator,
                supported_modes=supported_modes,
            )
        finally:
            if prov_instance is not None:
                prov_instance.close()

        if export_json is not None:
            export_script_json(parsed, export_json)
    except PodgenError as exc:
        _emit_error(exc, as_json=as_json)
        sys.exit(1)

    if as_json:
        payload = report.to_dict()
        if preview_tts:
            payload["tts_previews"] = tts_previews
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        speakers_str = ", ".join(report.speakers) if report.speakers else "none"
        click.echo(
            f"Script: {script} | Speakers: {len(report.speakers)} ({speakers_str}) | "
            f"Turns: {report.turn_count} | Chapters: {report.chapter_count}"
        )
        for issue in report.issues:
            loc_parts: list[str] = []
            if issue.line is not None:
                loc_parts.append(f"line {issue.line}")
            if issue.speaker is not None:
                loc_parts.append(f"speaker={issue.speaker}")
            loc = f" ({', '.join(loc_parts)})" if loc_parts else ""
            click.echo(f"  [{issue.severity.upper()}] {issue.code}{loc}: {issue.message}")
        if preview_tts:
            if tts_previews:
                click.echo(f"\nTTS Lexicon Previews ({len(tts_previews)} transformed turn(s)):")
                for item in tts_previews:
                    click.echo(
                        f"  [{item['turn_number']:02d}] {item['speaker']}: "
                        f"{item['original_text']!r} -> {item['tts_text']!r}"
                    )
            else:
                click.echo("\nTTS Lexicon Previews: no turns transformed.")

    has_warnings = len(report.warnings) > 0
    if not report.valid or (strict and has_warnings):
        sys.exit(1)


@cli.command("voices")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit providers, capabilities, presets, and closed vocabulary as JSON.",
)
def voices_cmd(as_json: bool) -> None:
    """List available TTS providers, built-in presets, and OmniVoice Voice Design tokens."""
    from podgen.tts.base import get_provider_capabilities
    from podgen.tts.registry import ProviderRegistry
    from podgen.tts.voice_design import CLOSED_VOCAB_CATEGORIES, VOICE_PRESETS

    registry = ProviderRegistry()
    providers = registry.available_providers()
    provider_caps = {
        prov_name: get_provider_capabilities(registry.get(prov_name)) for prov_name in providers
    }

    if as_json:
        payload = {
            "providers": providers,
            "provider_capabilities": {
                prov_name: {
                    "available": available,
                    "commercial_safe": provider_caps[prov_name].commercial_safe,
                    "license_spdx": provider_caps[prov_name].license_spdx,
                    "supported_modes": sorted(provider_caps[prov_name].supported_modes),
                    "supports_voice_profiles": provider_caps[prov_name].supports_voice_profiles,
                    "supports_nonverbal_tags": provider_caps[prov_name].supports_nonverbal_tags,
                    "supports_phonemes": provider_caps[prov_name].supports_phonemes,
                    "supports_concurrent_synthesis": provider_caps[
                        prov_name
                    ].supports_concurrent_synthesis,
                    "prompt_extension": provider_caps[prov_name].prompt_extension,
                }
                for prov_name, available in providers.items()
            },
            "presets": {
                name: {
                    "name": preset.name,
                    "instruct": preset.instruct,
                    "category": preset.category,
                    "description": preset.description,
                }
                for name, preset in VOICE_PRESETS.items()
            },
            "closed_vocabulary": {
                cat: {lang: list(tokens) for lang, tokens in lang_map.items()}
                for cat, lang_map in CLOSED_VOCAB_CATEGORIES.items()
            },
        }
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
        return

    click.echo("TTS Providers:")
    for prov_name, available in providers.items():
        status = "available" if available else "not installed"
        caps = provider_caps[prov_name]
        commercial_label = "commercial-safe" if caps.commercial_safe else "non-commercial"
        click.echo(f"  - {prov_name}: {status} ({commercial_label}, license: {caps.license_spdx})")

    click.echo(f"\nBuilt-in Voice Presets ({len(VOICE_PRESETS)}):")
    for preset in VOICE_PRESETS.values():
        click.echo(
            f"  - {preset.name} [{preset.category}]: {preset.instruct} -- {preset.description}"
        )

    click.echo(f"\nClosed-Vocabulary Voice Design Categories ({len(CLOSED_VOCAB_CATEGORIES)}):")
    for cat, lang_map in CLOSED_VOCAB_CATEGORIES.items():
        en_tokens = ", ".join(lang_map["en"]) or "(none)"
        zh_tokens = ", ".join(lang_map["zh"]) or "(none)"
        click.echo(f"  - {cat}: EN=[{en_tokens}] | ZH=[{zh_tokens}]")


@cli.command("voice-create")
@click.option(
    "-o",
    "--out",
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output voice profile path (.pt).",
)
@click.option(
    "--ref-audio",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Reference audio WAV/MP3/FLAC for voice cloning.",
)
@click.option("--ref-text", type=str, default=None, help="Transcript of reference audio.")
@click.option("--design", type=str, default=None, help="Closed-vocabulary Voice Design instruct.")
@click.option("--preset", type=str, default=None, help="Built-in preset name.")
@click.option(
    "--anchor-text",
    type=str,
    default=None,
    help="Calibration text used to synthesize the locked anchor for design/preset.",
)
@click.option("--language", type=str, default=None, help="Language code or name.")
@click.option("--seed", type=click.IntRange(min=0), default=None, help="Deterministic RNG seed.")
@click.option("--provider", type=str, default=None, help="TTS provider (omnivoice, fake).")
@click.option("--model", type=str, default=None, help="Model ID or local checkpoint directory.")
@click.option(
    "--device",
    type=click.Choice(["auto", "cuda", "xpu", "mps", "cpu"], case_sensitive=False),
    default=None,
    help="Inference device.",
)
@click.option(
    "--dtype",
    type=click.Choice(["auto", "float16", "bfloat16", "float32"], case_sensitive=False),
    default=None,
    help="Model tensor precision.",
)
@click.option(
    "--num-step",
    type=click.IntRange(1, 256),
    default=None,
    help="OmniVoice diffusion steps (1..256).",
)
@click.option(
    "--guidance-scale",
    type=click.FloatRange(0.0, 20.0),
    default=None,
    help="Classifier-free guidance scale (0.0..20.0).",
)
@click.option(
    "--denoise/--no-denoise",
    default=True,
    help="Enable/disable OmniVoice reference denoising.",
)
@click.option(
    "--normalize-text/--no-normalize-text",
    default=False,
    help="Enable/disable OmniVoice WeTextProcessing normalization.",
)
@click.option("--asr-model", type=str, default=None, help="Optional ASR model ID for clone mode.")
@click.option("--asr-device", type=str, default=None, help="Optional ASR device for clone mode.")
@click.option(
    "--audition",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional output WAV/audio path to synthesize a sample audition clip.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit created voice profile summary as JSON on stdout.",
)
def voice_create_cmd(
    out: Path,
    ref_audio: Path | None,
    ref_text: str | None,
    design: str | None,
    preset: str | None,
    anchor_text: str | None,
    language: str | None,
    seed: int | None,
    provider: str | None,
    model: str | None,
    device: str | None,
    dtype: str | None,
    num_step: int | None,
    guidance_scale: float | None,
    denoise: bool,
    normalize_text: bool,
    asr_model: str | None,
    asr_device: str | None,
    audition: Path | None,
    as_json: bool,
) -> None:
    """Create and save a reusable locked voice profile (.pt) from clone audio, design, or preset."""
    _sync_cli_log_stream()
    try:
        from podgen.audio import AudioBuffer, export_audio
        from podgen.config import load_settings, validate_voice_profile
        from podgen.models import SynthesisRequest, VoiceProfile
        from podgen.tts.base import get_provider_capabilities
        from podgen.tts.text_guard import CALIBRATION_PHRASES, normalize_language_code
        from podgen.tts.voice_design import validate_instruct

        source_count = sum(x is not None for x in (ref_audio, design, preset))
        if source_count != 1:
            raise ConfigurationError(
                "Specify exactly one of '--ref-audio', '--design', or '--preset'."
            )
        if ref_text is not None and ref_audio is None:
            raise ConfigurationError("'--ref-text' can only be used together with '--ref-audio'.")

        settings = load_settings()
        eff_provider = provider.strip().lower() if provider else settings.provider
        eff_model = model.strip() if model else settings.model
        eff_device = device.strip().lower() if device else settings.device
        eff_dtype = dtype.strip().lower() if dtype else settings.dtype
        eff_lang = language.strip() if language else settings.language
        eff_num_step = num_step if num_step is not None else settings.num_step
        eff_guidance = guidance_scale if guidance_scale is not None else 2.0

        norm_lang = normalize_language_code(eff_lang) or "en"
        eff_anchor = (
            anchor_text.strip()
            if anchor_text and anchor_text.strip()
            else CALIBRATION_PHRASES.get(norm_lang, CALIBRATION_PHRASES["en"])
        )

        tts_provider = _create_provider(
            eff_provider,
            model_id=eff_model,
            device=eff_device,
            dtype=eff_dtype,
            num_step=eff_num_step,
            guidance_scale=eff_guidance,
            normalize_text=normalize_text,
            asr_model=asr_model,
            asr_device=asr_device,
            explicit_model=model is not None,
        )
        try:
            caps = get_provider_capabilities(tts_provider)
            if not caps.supports_voice_profiles:
                raise ConfigurationError(
                    f"Provider '{tts_provider.name}' does not support creating saved voice "
                    "profiles (supports_voice_profiles=False)."
                )

            if ref_audio is not None:
                profile = VoiceProfile(
                    mode="clone",
                    ref_audio=ref_audio.resolve(),
                    ref_text=ref_text,
                    language=eff_lang,
                    seed=seed,
                    denoise=denoise,
                )
            elif preset is not None:
                profile = VoiceProfile(
                    mode="design",
                    preset=preset,
                    language=eff_lang,
                    seed=seed,
                    denoise=denoise,
                )
            else:
                assert design is not None
                profile = VoiceProfile(
                    mode="design",
                    instruct=design,
                    language=eff_lang,
                    seed=seed,
                    denoise=denoise,
                )

            is_omnivoice_family = tts_provider.name in {"omnivoice", "fake"}
            profile = validate_voice_profile(
                profile,
                known_presets=tts_provider.list_presets().keys(),
                instruct_validator=validate_instruct if is_omnivoice_family else None,
                check_files=False,
                supported_modes=caps.supported_modes,
            )
            validate_profile_fn = getattr(tts_provider, "validate_profile", None)
            if callable(validate_profile_fn):
                maybe_prof = validate_profile_fn(profile)
                if isinstance(maybe_prof, VoiceProfile):
                    profile = maybe_prof

            handle = tts_provider.prepare_voice(
                "voice",
                profile,
                anchor_text=eff_anchor if profile.mode != "clone" else None,
                anchor_language=eff_lang,
                anchor_seed=seed,
            )
            tts_provider.save_voice_handle(handle, out)

            if audition is not None:
                req = SynthesisRequest(
                    text=eff_anchor,
                    speaker="voice",
                    profile=profile,
                    language=eff_lang,
                    seed=seed,
                    denoise=denoise,
                    num_step=eff_num_step,
                    guidance_scale=eff_guidance,
                    normalize_text=normalize_text,
                )
                synth = tts_provider.synthesize(req, handle)
                buf = AudioBuffer.from_synthesized(synth)
                export_audio(buf, audition)
        finally:
            tts_provider.close()
    except PodgenError as exc:
        _emit_error(exc, as_json=as_json)
        sys.exit(1)

    if as_json:
        click.echo(
            json.dumps(
                {
                    "output_path": str(out),
                    "audition_path": str(audition) if audition is not None else None,
                    "mode": profile.mode,
                    "prompt_key": handle.prompt_key,
                },
                indent=2,
                ensure_ascii=False,
            )
        )
        return

    click.echo(f"Saved voice profile to {out}")
    if audition is not None:
        click.echo(f"Saved audition audio to {audition}")


def _format_bytes(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KiB", "MiB", "GiB"):
        if size < 1024.0 or unit == "GiB":
            return f"{int(size)} B" if unit == "B" else f"{size:.2f} {unit}"
        size /= 1024.0
    return f"{num_bytes} B"


_SIZE_UNITS: dict[str, int] = {
    "b": 1,
    "kb": 1000,
    "mb": 1000**2,
    "gb": 1000**3,
    "tb": 1000**4,
    "kib": 1024,
    "mib": 1024**2,
    "gib": 1024**3,
    "tib": 1024**4,
}
_SIZE_PATTERN = re.compile(r"^(\d+(?:\.\d+)?)\s*([A-Za-z]*)$")


def _parse_size_bytes(value: str) -> int:
    """Parse ``1048576``, ``500MB`` or ``1.5 GiB`` into an integer byte count."""
    from decimal import Decimal

    match = _SIZE_PATTERN.match(value.strip())
    if match is None:
        raise ConfigurationError(
            f"Invalid --max-size {value!r}; use bytes or a number with a B/KB/MB/GB/TB/"
            "KiB/MiB/GiB/TiB suffix (e.g. 500MB, 1.5GiB, 1048576)."
        )
    number, unit = match.groups()
    if not unit:
        if "." in number:
            raise ConfigurationError(
                f"Invalid --max-size {value!r}; a fractional size needs a unit suffix "
                "(e.g. 1.5GiB)."
            )
        return int(number)
    multiplier = _SIZE_UNITS.get(unit.lower())
    if multiplier is None:
        raise ConfigurationError(
            f"Invalid --max-size {value!r}; unknown unit {unit!r} "
            "(expected B, KB, MB, GB, TB, KiB, MiB, GiB or TiB)."
        )
    return int(Decimal(number) * multiplier)


@cli.command("cache")
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Cache directory to inspect, clear or prune (defaults to PODGEN_CACHE_DIR / .podgen_cache).",
)
@click.option(
    "--clear",
    is_flag=True,
    default=False,
    help="Remove cached turn WAVs and/or locked voice prompts.",
)
@click.option(
    "--prune",
    is_flag=True,
    default=False,
    help="Evict stale entries by age and/or least-recently-used entries over a size budget.",
)
@click.option(
    "--max-age-days",
    type=float,
    default=None,
    help="With --prune, remove entries not used for more than this many days.",
)
@click.option(
    "--max-size",
    "max_size",
    type=str,
    default=None,
    help=(
        "With --prune, evict least-recently-used entries until the selected kinds fit this size "
        "(bytes, or e.g. 500MB, 1.5GiB; KB/MB/GB/TB are powers of 1000, KiB/MiB/GiB/TiB of 1024)."
    ),
)
@click.option(
    "--dry-run",
    is_flag=True,
    default=False,
    help="With --prune, report what would be removed without deleting anything.",
)
@click.option(
    "--turns-only",
    is_flag=True,
    default=False,
    help="With --clear or --prune, affect only cached turn WAVs (keep locked voice prompts).",
)
@click.option(
    "--prompts-only",
    is_flag=True,
    default=False,
    help="With --clear or --prune, affect only cached voice prompts (keep turn WAVs).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit cache statistics, clear or prune results as JSON.",
)
def cache_cmd(
    cache_dir: Path | None,
    clear: bool,
    prune: bool,
    max_age_days: float | None,
    max_size: str | None,
    dry_run: bool,
    turns_only: bool,
    prompts_only: bool,
    as_json: bool,
) -> None:
    """Inspect, clear or prune the PodGen two-level disk cache (.podgen_cache)."""
    _sync_cli_log_stream()
    try:
        from podgen.cache import PodgenCache
        from podgen.config import load_settings

        if turns_only and prompts_only:
            raise ConfigurationError("Cannot combine '--turns-only' and '--prompts-only'.")
        if clear and prune:
            raise ConfigurationError("Cannot combine '--clear' and '--prune'.")
        if (turns_only or prompts_only) and not (clear or prune):
            raise ConfigurationError(
                "'--turns-only' and '--prompts-only' require '--clear' or '--prune'."
            )
        if dry_run and not prune:
            raise ConfigurationError("'--dry-run' requires '--prune'.")
        if (max_age_days is not None or max_size is not None) and not prune:
            raise ConfigurationError("'--max-age-days' and '--max-size' require '--prune'.")
        if prune and max_age_days is None and max_size is None:
            raise ConfigurationError("'--prune' requires '--max-age-days' and/or '--max-size'.")
        max_bytes = _parse_size_bytes(max_size) if max_size is not None else None

        settings = load_settings()
        target_dir = cache_dir if cache_dir is not None else settings.cache_dir
        cache = PodgenCache(target_dir)

        if prune:
            result = cache.prune(
                max_age_days=max_age_days,
                max_bytes=max_bytes,
                turns=not prompts_only,
                prompts=not turns_only,
                dry_run=dry_run,
            )
            if as_json:
                click.echo(
                    json.dumps(
                        {"cache_dir": str(cache.cache_dir), **dataclasses.asdict(result)},
                        indent=2,
                    )
                )
            else:
                summary = (
                    f"{result.removed_turn_entries} turn(s), "
                    f"{result.removed_prompt_entries} prompt(s), "
                    f"{result.removed_orphan_files} orphan file(s), "
                    f"{result.removed_tmp_files} stale temp file(s) "
                    f"({_format_bytes(result.removed_bytes)})"
                )
                tail = (
                    f"from {cache.cache_dir} (remaining: {result.remaining_turn_entries} turns, "
                    f"{result.remaining_prompt_entries} prompts, "
                    f"{_format_bytes(result.remaining_bytes)})."
                )
                if dry_run:
                    click.echo(f"Dry run: would prune {summary} {tail} Nothing was removed.")
                else:
                    click.echo(f"Pruned {summary} {tail}")
            return

        if clear:
            removed = cache.clear(turns=not prompts_only, prompts=not turns_only)
            after = cache.stats()
            if as_json:
                click.echo(
                    json.dumps(
                        {
                            "cache_dir": str(after.cache_dir),
                            "removed_files": removed,
                            "turn_entries": after.turn_entries,
                            "prompt_entries": after.prompt_entries,
                            "total_bytes": after.total_bytes,
                        },
                        indent=2,
                    )
                )
            else:
                click.echo(
                    f"Cleared {removed} cache file(s) from {after.cache_dir} "
                    f"(remaining: {after.turn_entries} turns, {after.prompt_entries} prompts, "
                    f"{_format_bytes(after.total_bytes)})."
                )
            return

        info = cache.stats()
        if as_json:
            click.echo(
                json.dumps(
                    {
                        "cache_dir": str(info.cache_dir),
                        "turn_entries": info.turn_entries,
                        "prompt_entries": info.prompt_entries,
                        "total_bytes": info.total_bytes,
                    },
                    indent=2,
                )
            )
            return

        click.echo(
            f"Cache: {info.cache_dir} | Turns: {info.turn_entries} | "
            f"Prompts: {info.prompt_entries} | Size: {_format_bytes(info.total_bytes)}"
        )
    except PodgenError as exc:
        _emit_error(exc, as_json=as_json)
        sys.exit(1)


@cli.command("doctor")
@click.option(
    "--cache-dir",
    type=click.Path(file_okay=False, path_type=Path),
    default=None,
    help="Cache directory to inspect (defaults to PODGEN_CACHE_DIR / .podgen_cache).",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit environment diagnostic report as JSON on stdout.",
)
def doctor_cmd(cache_dir: Path | None, as_json: bool) -> None:
    """Run environment diagnostics for Python, dependencies, accelerator, ffmpeg, providers, and cache."""
    _sync_cli_log_stream()
    from podgen.doctor import run_diagnostics

    report = run_diagnostics(cache_dir=cache_dir)
    if as_json:
        click.echo(json.dumps(report.to_dict(), indent=2, ensure_ascii=False))
    else:
        click.echo(report.format_text())
    if not report.ok:
        sys.exit(1)


def _fmt_metric(value: float, unit: str) -> str:
    return f"{value:.2f} {unit}" if math.isfinite(value) else f"{value} {unit}"


@cli.command("qc")
@click.argument("audio_file", type=click.Path(dir_okay=False, path_type=Path))
@click.option(
    "--profile",
    type=click.Choice(
        ["apple_podcasts", "ebu_r128", "mono_speech", "spotify"],
        case_sensitive=False,
    ),
    default="apple_podcasts",
    show_default=True,
    help="Broadcast QC profile to evaluate against.",
)
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit EBU R128 broadcast QC report as JSON on stdout.",
)
def qc_cmd(audio_file: Path, profile: str, as_json: bool) -> None:
    """Run EBU R128 broadcast quality-control checks on an existing AUDIO_FILE."""
    _sync_cli_log_stream()
    try:
        from podgen.audio.io import load_audio
        from podgen.audio.qc import evaluate_qc
        from podgen.exceptions import AudioProcessingError

        if not audio_file.is_file():
            raise AudioProcessingError(f"Audio file not found: {audio_file}")
        buf = load_audio(audio_file)
        report = evaluate_qc(buf, profile=profile.lower())
    except FileNotFoundError:
        from podgen.exceptions import AudioProcessingError

        _emit_error(
            AudioProcessingError(f"Audio file not found: {audio_file}"),
            as_json=as_json,
        )
        sys.exit(1)
    except PodgenError as exc:
        _emit_error(exc, as_json=as_json)
        sys.exit(1)

    if as_json:
        payload = report.to_dict()
        payload["file"] = str(audio_file)
        click.echo(json.dumps(payload, indent=2, ensure_ascii=False))
    else:
        m = report.metrics
        status = "PASS" if report.passed else "FAIL"
        click.echo(f"Audio QC Report: {audio_file} [{report.profile}] - {status}")
        click.echo(
            f"  Integrated: {_fmt_metric(m.integrated_lufs, 'LUFS')} | "
            f"True Peak: {_fmt_metric(m.true_peak_dbtp, 'dBTP')} | "
            f"LRA: {_fmt_metric(m.loudness_range_lu, 'LU')}"
        )
        click.echo(
            f"  Max Short-Term: {_fmt_metric(m.max_short_term_lufs, 'LUFS')} | "
            f"Max Momentary: {_fmt_metric(m.max_momentary_lufs, 'LUFS')} | "
            f"Crest: {_fmt_metric(m.crest_factor_db, 'dB')} | "
            f"DC: {m.dc_offset:.6f}"
        )
        for check in report.checks:
            mark = "PASS" if check.passed else "FAIL"
            click.echo(f"  [{mark}] {check.name}: {check.detail}")

    if not report.passed:
        sys.exit(1)


@cli.command("schema")
@click.argument(
    "target",
    type=click.Choice(["script", "voices", "result", "lexicon"], case_sensitive=False),
)
@click.option(
    "-o",
    "--out",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Write JSON Schema atomically to PATH instead of printing to stdout.",
)
def schema_cmd(target: str, out: Path | None) -> None:
    """Emit Draft 2020-12 JSON Schema for PodGen script, voices, result, or lexicon."""
    _sync_cli_log_stream()
    try:
        from podgen.schemas import export_schema

        payload = export_schema(target, out)
    except PodgenError as exc:
        _emit_error(exc, as_json=False)
        sys.exit(1)

    if out is not None:
        click.echo(f"Exported {target.lower()} JSON Schema to {out}")
    else:
        click.echo(payload, nl=False)


__all__ = ["PodgenGroup", "cli"]
