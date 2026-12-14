"""Click CLI for PodGen v2.0 (generate, validate, voices, voice-create)."""

from __future__ import annotations

import inspect
import json
import logging
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import click

from podgen import __version__
from podgen.exceptions import ConfigurationError, PodgenError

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


def _configure_cli_logging(*, verbose: bool, quiet: bool) -> None:
    podgen_logger = logging.getLogger("podgen")
    if verbose:
        podgen_logger.setLevel(logging.DEBUG)
    elif quiet:
        podgen_logger.setLevel(logging.ERROR)
    else:
        podgen_logger.setLevel(logging.WARNING)

    if not any(getattr(h, "_podgen_cli_handler", False) for h in podgen_logger.handlers):
        handler = logging.StreamHandler(sys.stderr)
        handler.setFormatter(logging.Formatter("%(levelname)s: %(message)s"))
        handler._podgen_cli_handler = True  # type: ignore[attr-defined]
        podgen_logger.addHandler(handler)


def _parse_cli_voices(
    *,
    voices_file: Path | None,
    voice_specs: tuple[str, ...],
    default_denoise: bool,
) -> tuple[dict[str, Any] | None, dict[str, Any] | None]:
    from podgen.config import load_voices_file, parse_voice_spec
    from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

    cast_voices = None
    if voices_file is not None:
        try:
            cast_voices = load_voices_file(
                voices_file,
                known_presets=VOICE_PRESETS.keys(),
                instruct_validator=validate_instruct,
                default_denoise=default_denoise,
            )
        except (UnicodeDecodeError, ValueError) as exc:
            raise ConfigurationError(f"Failed to read voices file '{voices_file}': {exc}") from exc

    cli_voices: dict[str, Any] = {}
    for raw_spec in voice_specs:
        speaker, profile = parse_voice_spec(
            raw_spec,
            base_dir=Path.cwd(),
            known_presets=VOICE_PRESETS.keys(),
            instruct_validator=validate_instruct,
            default_denoise=default_denoise,
        )
        cli_voices[speaker] = profile

    return cast_voices, (cli_voices or None)


def _create_provider(
    provider_name: str,
    *,
    model_id: str,
    device: str,
    dtype: str,
) -> Any:
    from podgen.tts.registry import ProviderRegistry

    registry = ProviderRegistry()
    provider_cls = registry.get(provider_name)
    kwargs: dict[str, Any] = {
        "model_id": model_id,
        "device": device,
        "dtype": dtype,
    }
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
    required=True,
    type=click.Path(dir_okay=False, path_type=Path),
    help="Output podcast audio file path (.wav, .flac, .ogg, .mp3, .m4a, .opus).",
)
@click.option("--provider", type=str, default=None, help="TTS provider name (omnivoice, fake).")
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
@click.option("-v", "--verbose", is_flag=True, default=False, help="Enable verbose logging.")
@click.option("-q", "--quiet", is_flag=True, default=False, help="Suppress progress output.")
@click.pass_context
def generate_cmd(
    ctx: click.Context,
    /,
    script: Path,
    out: Path,
    voice: tuple[str, ...],
    voices: Path | None,
    asr_model: str | None,
    asr_device: str | None,
    save_voices_dir: Path | None,
    verbose: bool,
    quiet: bool,
    **_: Any,
) -> None:
    """Generate a mixed and mastered podcast episode from SCRIPT."""
    _configure_cli_logging(verbose=verbose, quiet=quiet)

    try:
        from podgen.config import load_settings
        from podgen.models import ProgressEvent
        from podgen.parser import parse_script
        from podgen.pipeline import PipelineConfig, PodcastPipeline
        from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

        settings = load_settings()
        parsed = parse_script(
            script,
            validate_assets=False,
            known_presets=VOICE_PRESETS.keys(),
            instruct_validator=validate_instruct,
        )
        default_denoise = parsed.metadata.denoise if parsed.metadata.denoise is not None else True
        cast_voices, cli_voices = _parse_cli_voices(
            voices_file=voices,
            voice_specs=voice,
            default_denoise=default_denoise,
        )

        raw_explicit = _explicit_cli_overrides(ctx, ctx.params)
        explicit_overrides = {
            k: v for k, v in raw_explicit.items() if k not in _CLI_NON_OVERRIDE_KEYS
        }

        def _on_progress(event: ProgressEvent) -> None:
            if verbose and not quiet:
                click.echo(f"[{event.stage}] ({event.current}/{event.total}) {event.message}")

        pipeline = PodcastPipeline(
            config=PipelineConfig(
                save_voices_dir=save_voices_dir,
                asr_model=asr_model,
                asr_device=asr_device,
            ),
            progress_callback=_on_progress if (verbose and not quiet) else None,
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
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    if not quiet:
        click.echo(
            f"Generated {result.output_path} "
            f"({result.duration_s:.2f}s, {result.sample_rate} Hz, {result.channels}ch, "
            f"{result.integrated_lufs:.1f} LUFS, peak {result.true_peak_dbtp:.1f} dBTP)"
        )
        if result.chapter_files:
            click.echo(f"Exported {len(result.chapter_files)} chapter file(s).")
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
def validate_cmd(
    script: Path,
    voice: tuple[str, ...],
    voices: Path | None,
    export_json: Path | None,
    strict: bool,
) -> None:
    """Validate SCRIPT structure, assets, voice configs, and OmniVoice inline tags."""
    try:
        from podgen.config import validate_voice_profile
        from podgen.parser import export_script_json, parse_script, validate_script
        from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

        parsed = parse_script(
            script,
            validate_assets=False,
            known_presets=VOICE_PRESETS.keys(),
            instruct_validator=validate_instruct,
        )
        default_denoise = parsed.metadata.denoise if parsed.metadata.denoise is not None else True
        cast_voices, cli_voices = _parse_cli_voices(
            voices_file=voices,
            voice_specs=voice,
            default_denoise=default_denoise,
        )

        merged_voices = dict(parsed.voices)
        if cast_voices is not None:
            merged_voices.update(cast_voices)
        if cli_voices is not None:
            merged_voices.update(cli_voices)

        for prof in merged_voices.values():
            validate_voice_profile(
                prof,
                known_presets=VOICE_PRESETS.keys(),
                instruct_validator=validate_instruct,
                check_files=False,
            )

        report = validate_script(
            parsed,
            voices=merged_voices,
            check_assets=True,
            known_presets=VOICE_PRESETS.keys(),
            instruct_validator=validate_instruct,
        )

        if export_json is not None:
            export_script_json(parsed, export_json)
    except PodgenError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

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

    has_warnings = len(report.warnings) > 0
    if not report.valid or (strict and has_warnings):
        sys.exit(1)


@cli.command("voices")
@click.option(
    "--json",
    "as_json",
    is_flag=True,
    default=False,
    help="Emit providers, presets, and closed vocabulary as JSON.",
)
def voices_cmd(as_json: bool) -> None:
    """List available TTS providers, built-in presets, and OmniVoice Voice Design tokens."""
    from podgen.tts.registry import ProviderRegistry
    from podgen.tts.voice_design import CLOSED_VOCAB_CATEGORIES, VOICE_PRESETS

    providers = ProviderRegistry().available_providers()

    if as_json:
        payload = {
            "providers": providers,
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
        click.echo(f"  - {prov_name}: {status}")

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
    "--audition",
    type=click.Path(dir_okay=False, path_type=Path),
    default=None,
    help="Optional output WAV/audio path to synthesize a sample audition clip.",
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
    audition: Path | None,
) -> None:
    """Create and save a reusable locked voice profile (.pt) from clone audio, design, or preset."""
    try:
        from podgen.audio import AudioBuffer, export_audio
        from podgen.config import load_settings
        from podgen.models import SynthesisRequest, VoiceProfile
        from podgen.tts.text_guard import CALIBRATION_PHRASES, normalize_language_code
        from podgen.tts.voice_design import VOICE_PRESETS, validate_instruct

        source_count = sum(x is not None for x in (ref_audio, design, preset))
        if source_count != 1:
            raise ConfigurationError(
                "Specify exactly one of '--ref-audio', '--design', or '--preset'."
            )

        settings = load_settings()
        eff_provider = provider.strip().lower() if provider else settings.provider
        eff_model = model.strip() if model else settings.model
        eff_device = device.strip().lower() if device else settings.device
        eff_dtype = dtype.strip().lower() if dtype else settings.dtype
        eff_lang = language.strip() if language else settings.language

        if ref_audio is not None:
            profile = VoiceProfile(
                mode="clone",
                ref_audio=ref_audio.resolve(),
                ref_text=ref_text,
                language=eff_lang,
                seed=seed,
            )
        elif preset is not None:
            if preset not in VOICE_PRESETS:
                raise ConfigurationError(
                    f"Unknown voice preset {preset!r}. "
                    f"Available presets: {', '.join(sorted(VOICE_PRESETS))}."
                )
            profile = VoiceProfile(
                mode="design",
                preset=preset,
                language=eff_lang,
                seed=seed,
            )
        else:
            assert design is not None
            canonical = validate_instruct(design)
            profile = VoiceProfile(
                mode="design",
                instruct=canonical,
                language=eff_lang,
                seed=seed,
            )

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
        )
        try:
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
                )
                synth = tts_provider.synthesize(req, handle)
                buf = AudioBuffer.from_synthesized(synth)
                export_audio(buf, audition)
        finally:
            tts_provider.close()
    except PodgenError as exc:
        click.echo(f"Error: {exc}", err=True)
        sys.exit(1)

    click.echo(f"Saved voice profile to {out}")
    if audition is not None:
        click.echo(f"Saved audition audio to {audition}")


__all__ = ["PodgenGroup", "cli"]
