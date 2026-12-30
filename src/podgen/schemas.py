"""Draft 2020-12 JSON Schema generation for PodGen scripts, voices, results, and lexicons.

All schemas are derived dynamically from live codebase constants (voice presets,
closed-vocabulary tokens, voice modes, transcript formats, QC profiles, and
model validation bounds) with zero import-time side effects.
"""

from __future__ import annotations

import contextlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, get_args

from podgen.audio.qc import QC_PROFILES
from podgen.exceptions import ConfigurationError
from podgen.models import SfxMode, VoiceMode
from podgen.parser import NONVERBAL_TAGS
from podgen.transcripts import SUPPORTED_TRANSCRIPT_FORMATS
from podgen.tts.openai_compat import OPENAI_VOICE_PRESETS
from podgen.tts.voice_design import CLOSED_VOCAB_CATEGORIES, VOICE_PRESETS

SCHEMA_DRAFT_2020_12: str = "https://json-schema.org/draft/2020-12/schema"
SCHEMA_BASE_ID: str = "https://github.com/sandeepkv93/podgen/schemas"

SUPPORTED_SCHEMA_TARGETS: frozenset[str] = frozenset({"script", "voices", "result", "lexicon"})


def _voice_modes() -> list[str]:
    return [str(mode) for mode in get_args(VoiceMode)]


def _sfx_modes() -> list[str]:
    return [str(mode) for mode in get_args(SfxMode)]


def _preset_names() -> list[str]:
    return list(VOICE_PRESETS.keys())


def _openai_preset_names() -> list[str]:
    return list(OPENAI_VOICE_PRESETS.keys())


def _closed_vocab_description() -> str:
    parts: list[str] = []
    for category, langs in CLOSED_VOCAB_CATEGORIES.items():
        en_tokens = langs.get("en", ())
        zh_tokens = langs.get("zh", ())
        segments: list[str] = []
        if en_tokens:
            segments.append(f"EN: {', '.join(en_tokens)}")
        if zh_tokens:
            segments.append(f"ZH: {', '.join(zh_tokens)}")
        parts.append(f"{category} ({'; '.join(segments)})")
    return (
        "Voice design instructions. For OmniVoice, use comma-separated closed-vocabulary tokens "
        "(at most one token per category; do not mix English accents with Chinese dialects). "
        + " ".join(f"{part}." for part in parts)
        + " OpenAI-compatible and custom providers also accept free-form style instructions."
    )


def _preset_catalog_description() -> str:
    entries = [
        f"{name} ({preset.category}: {preset.description})"
        for name, preset in VOICE_PRESETS.items()
    ]
    return (
        f"Built-in OmniVoice voice design preset ({len(entries)} presets): "
        + "; ".join(entries)
        + "."
    )


def _openai_preset_catalog_description() -> str:
    entries = [f"{name} ({preset.description})" for name, preset in OPENAI_VOICE_PRESETS.items()]
    return (
        f"Built-in OpenAI-compatible voice preset ({len(entries)} presets): "
        + "; ".join(entries)
        + "."
    )


def _pronunciation_map_def() -> dict[str, Any]:
    return {
        "type": "object",
        "description": (
            "Mapping of written terms (acronyms, brand names, technical jargon) to spoken "
            "replacements or OmniVoice CMU ARPAbet phoneme brackets (e.g. 'Kubernetes': "
            "'koo-ber-net-eez', 'bass': '[B EY1 S]')."
        ),
        "propertyNames": {
            "type": "string",
            "minLength": 1,
        },
        "additionalProperties": {
            "type": "string",
            "minLength": 1,
        },
    }


def _voice_defs() -> dict[str, Any]:
    preset_names = _preset_names()
    openai_preset_names = _openai_preset_names()
    voice_modes = _voice_modes()
    return {
        "voicePreset": {
            "anyOf": [
                {
                    "type": "string",
                    "enum": preset_names,
                    "description": _preset_catalog_description(),
                },
                {
                    "type": "string",
                    "enum": openai_preset_names,
                    "description": _openai_preset_catalog_description(),
                },
                {
                    "type": "string",
                    "minLength": 1,
                    "pattern": r"\S",
                    "description": (
                        "Provider-specific voice preset name supported by the active TTS provider "
                        "(e.g. OpenAI-compatible or custom plugin presets)."
                    ),
                },
            ],
            "description": (
                "Built-in OmniVoice preset, built-in OpenAI-compatible preset, or any non-empty "
                "provider-specific preset identifier."
            ),
        },
        "voiceSpecString": {
            "anyOf": [
                {"$ref": "#/$defs/voicePreset"},
                {"const": "auto"},
                {
                    "type": "string",
                    "pattern": r"^(voice|preset|design|clone|profile):.+$",
                },
            ],
            "description": (
                "Shorthand voice specification: a built-in or provider-specific preset name, "
                "'auto', 'voice:<id>', 'preset:<name>', 'design:<instruct>', "
                "'clone:<path>[|ref_text=<transcript>]', or 'profile:<path>'."
            ),
        },
        "voiceProfile": {
            "type": "object",
            "description": "Structured per-speaker voice profile configuration.",
            "properties": {
                "mode": {
                    "type": "string",
                    "enum": voice_modes,
                    "default": "design",
                    "description": (
                        "Voice synthesis mode: 'design' (Voice Design preset/instruct), "
                        "'clone' (zero-shot reference audio cloning), 'profile' (saved .pt "
                        "voice profile), 'auto' (deterministic built-in cycle), or 'voice' "
                        "(named provider voice_id)."
                    ),
                },
                "preset": {
                    "anyOf": [
                        {"$ref": "#/$defs/voicePreset"},
                        {"type": "null"},
                    ],
                    "description": (
                        "Built-in or provider-specific voice preset name (requires mode='design'; "
                        "cannot be combined with instruct, ref_audio, ref_text, profile_path, "
                        "or voice_id)."
                    ),
                },
                "instruct": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": _closed_vocab_description(),
                },
                "ref_audio": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": (
                        "Path to a reference audio clip (WAV/FLAC/MP3) for mode='clone', "
                        "resolved relative to the script or voices file directory."
                    ),
                },
                "ref_text": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": (
                        "Optional transcript of ref_audio for mode='clone' (avoids ASR "
                        "transcription overhead)."
                    ),
                },
                "profile_path": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": (
                        "Path to a saved voice profile (.pt) for mode='profile', resolved "
                        "relative to the script or voices file directory."
                    ),
                },
                "voice_id": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": (
                        "Provider-specific voice identifier (required when mode='voice', "
                        "e.g. 'alloy' for OpenAI-compatible providers)."
                    ),
                },
                "provider_options": {
                    "type": ["object", "null"],
                    "description": "Optional provider-specific string key/value parameters.",
                    "propertyNames": {
                        "type": "string",
                        "minLength": 1,
                    },
                    "additionalProperties": {
                        "type": "string",
                    },
                    "default": {},
                },
                "language": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": "Optional per-speaker BCP-47 language code or name (e.g. 'en', 'zh', 'es').",
                },
                "speed": {
                    "type": ["number", "null"],
                    "minimum": 0.25,
                    "maximum": 4.0,
                    "description": "Optional per-speaker speech speed multiplier in [0.25, 4.0].",
                },
                "seed": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Optional non-negative deterministic RNG seed for this speaker.",
                },
                "lock_voice": {
                    "type": "boolean",
                    "default": True,
                    "description": (
                        "Enable Anchor-and-Clone voice locking so Voice Design speakers "
                        "keep a consistent timbre across turns."
                    ),
                },
                "denoise": {
                    "type": "boolean",
                    "default": True,
                    "description": "Enable OmniVoice post-synthesis denoising for this speaker.",
                },
            },
            "additionalProperties": False,
            "allOf": [
                {
                    "if": {
                        "properties": {"mode": {"const": "clone"}},
                        "required": ["mode"],
                    },
                    "then": {
                        "required": ["ref_audio"],
                        "properties": {"ref_audio": {"type": "string", "minLength": 1}},
                    },
                },
                {
                    "if": {
                        "properties": {"mode": {"const": "profile"}},
                        "required": ["mode"],
                    },
                    "then": {
                        "required": ["profile_path"],
                        "properties": {"profile_path": {"type": "string", "minLength": 1}},
                    },
                },
                {
                    "if": {
                        "properties": {"mode": {"const": "voice"}},
                        "required": ["mode"],
                    },
                    "then": {
                        "required": ["voice_id"],
                        "properties": {"voice_id": {"type": "string", "minLength": 1}},
                    },
                },
            ],
        },
        "voiceEntry": {
            "oneOf": [
                {"$ref": "#/$defs/voiceSpecString"},
                {"$ref": "#/$defs/voiceProfile"},
            ],
            "description": "Speaker voice assignment as a shorthand string or structured VoiceProfile object.",
        },
        "voiceMap": {
            "type": "object",
            "description": "Mapping of speaker names to voice specifications.",
            "propertyNames": {
                "type": "string",
                "minLength": 1,
            },
            "additionalProperties": {
                "$ref": "#/$defs/voiceEntry",
            },
        },
    }


def _build_script_schema() -> dict[str, Any]:
    sfx_modes = _sfx_modes()
    nonverbal_summary = ", ".join(sorted(NONVERBAL_TAGS))
    defs: dict[str, Any] = {
        **_voice_defs(),
        "pronunciationMap": _pronunciation_map_def(),
        "episodeMetadata": {
            "type": "object",
            "description": (
                "Episode-level metadata and audio configuration (shared by structured "
                "YAML/JSON scripts and Markdown/text YAML frontmatter)."
            ),
            "properties": {
                "title": {
                    "type": ["string", "null"],
                    "description": "Episode title.",
                },
                "show": {
                    "type": ["string", "null"],
                    "description": "Podcast show or series name.",
                },
                "author": {
                    "type": ["string", "null"],
                    "description": "Episode author or host credit.",
                },
                "description": {
                    "type": ["string", "null"],
                    "description": "Episode summary or show notes description.",
                },
                "language": {
                    "type": ["string", "null"],
                    "description": "Default episode language code or name (e.g. 'en', 'zh', 'fr').",
                },
                "date": {
                    "type": ["string", "null"],
                    "description": "Publication date (ISO-8601 string such as '2026-01-15').",
                },
                "intro_music": {
                    "type": ["string", "null"],
                    "description": "Path to intro music audio asset, resolved relative to the script directory.",
                },
                "outro_music": {
                    "type": ["string", "null"],
                    "description": "Path to outro music audio asset, resolved relative to the script directory.",
                },
                "background_music": {
                    "type": ["string", "null"],
                    "description": "Path to background music bed audio asset, resolved relative to the script directory.",
                },
                "target_lufs": {
                    "type": ["number", "null"],
                    "minimum": -30.0,
                    "maximum": -6.0,
                    "description": "Integrated loudness target in LUFS within [-30.0, -6.0].",
                },
                "speed": {
                    "type": ["number", "null"],
                    "minimum": 0.25,
                    "maximum": 4.0,
                    "description": "Default episode speech speed multiplier in [0.25, 4.0].",
                },
                "pause_scale": {
                    "type": ["number", "null"],
                    "minimum": 0.0,
                    "maximum": 10.0,
                    "description": "Multiplier applied to inter-turn pauses in [0.0, 10.0].",
                },
                "denoise": {
                    "type": ["boolean", "null"],
                    "description": "Default OmniVoice denoising flag for episode speakers.",
                },
                "pronunciations": {
                    "anyOf": [
                        {"$ref": "#/$defs/pronunciationMap"},
                        {"type": "null"},
                    ],
                    "description": "Episode-scoped pronunciation lexicon mapping terms to spoken forms.",
                },
            },
            "additionalProperties": False,
        },
        "chapterItem": {
            "type": "object",
            "description": "Chapter boundary marker (@chapter directive).",
            "properties": {
                "type": {"const": "chapter"},
                "title": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Non-empty chapter title.",
                },
                "line_no": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional source line number (0 when synthesized programmatically).",
                },
            },
            "required": ["type", "title"],
            "additionalProperties": False,
        },
        "turnItem": {
            "type": "object",
            "description": "Single speaker dialogue turn.",
            "properties": {
                "type": {"const": "turn"},
                "speaker": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Speaker name matching an entry in voices or auto-assigned.",
                },
                "text": {
                    "type": "string",
                    "minLength": 1,
                    "description": (
                        "Spoken dialogue text. May include CMU ARPAbet phoneme brackets "
                        "(e.g. [B EY1 S]) and OmniVoice non-verbal tags: "
                        f"{nonverbal_summary}."
                    ),
                },
                "speed": {
                    "type": ["number", "null"],
                    "minimum": 0.25,
                    "maximum": 4.0,
                    "description": "Optional turn-level speech speed override in [0.25, 4.0].",
                },
                "language": {
                    "type": ["string", "null"],
                    "minLength": 1,
                    "description": "Optional turn-level language override.",
                },
                "seed": {
                    "type": ["integer", "null"],
                    "minimum": 0,
                    "description": "Optional non-negative per-turn RNG seed override.",
                },
                "line_no": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional source line number (0 when synthesized programmatically).",
                },
            },
            "required": ["type", "speaker", "text"],
            "additionalProperties": False,
        },
        "pauseItem": {
            "type": "object",
            "description": "Explicit authored silence directive (@pause).",
            "properties": {
                "type": {"const": "pause"},
                "duration_s": {
                    "type": "number",
                    "exclusiveMinimum": 0.0,
                    "maximum": 30.0,
                    "description": "Pause duration in seconds within (0.0, 30.0].",
                },
                "line_no": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional source line number (0 when synthesized programmatically).",
                },
            },
            "required": ["type", "duration_s"],
            "additionalProperties": False,
        },
        "sfxItem": {
            "type": "object",
            "description": "Sound-effect directive (@sfx).",
            "properties": {
                "type": {"const": "sfx"},
                "path": {
                    "type": "string",
                    "minLength": 1,
                    "description": "Path to sound-effect audio file, resolved relative to the script directory.",
                },
                "gain_db": {
                    "type": "number",
                    "minimum": -60.0,
                    "maximum": 12.0,
                    "default": -6.0,
                    "description": "Sound-effect gain adjustment in dB within [-60.0, 12.0].",
                },
                "mode": {
                    "type": "string",
                    "enum": sfx_modes,
                    "default": "insert",
                    "description": "Placement mode: 'insert' sequentially or 'overlay' onto the following turn.",
                },
                "line_no": {
                    "type": "integer",
                    "minimum": 0,
                    "description": "Optional source line number (0 when synthesized programmatically).",
                },
            },
            "required": ["type", "path"],
            "additionalProperties": False,
        },
        "scriptItem": {
            "oneOf": [
                {"$ref": "#/$defs/chapterItem"},
                {"$ref": "#/$defs/turnItem"},
                {"$ref": "#/$defs/pauseItem"},
                {"$ref": "#/$defs/sfxItem"},
            ],
            "description": "Discriminated podcast script timeline item ('chapter', 'turn', 'pause', or 'sfx').",
        },
    }

    return {
        "$schema": SCHEMA_DRAFT_2020_12,
        "$id": f"{SCHEMA_BASE_ID}/script.schema.json",
        "title": "PodGen Structured Podcast Script",
        "description": (
            "Schema for PodGen structured YAML/JSON podcast scripts (metadata, voices, and "
            "ordered timeline items) and YAML frontmatter metadata fields."
        ),
        "type": "object",
        "properties": {
            "metadata": {
                "$ref": "#/$defs/episodeMetadata",
            },
            "voices": {
                "$ref": "#/$defs/voiceMap",
            },
            "items": {
                "type": "array",
                "description": "Ordered sequence of chapters, dialogue turns, pauses, and sound effects.",
                "items": {"$ref": "#/$defs/scriptItem"},
            },
        },
        "required": ["items"],
        "additionalProperties": False,
        "$defs": defs,
    }


def _build_voices_schema() -> dict[str, Any]:
    return {
        "$schema": SCHEMA_DRAFT_2020_12,
        "$id": f"{SCHEMA_BASE_ID}/voices.schema.json",
        "title": "PodGen Cast Voices File",
        "description": (
            "Schema for PodGen '--voices' YAML/JSON files. Accepts either a top-level "
            "speaker-to-voice mapping or an explicit {'voices': {...}} wrapper."
        ),
        "type": "object",
        "anyOf": [
            {
                "type": "object",
                "description": "Wrapped speaker voice mapping under a top-level 'voices' key.",
                "properties": {
                    "voices": {"$ref": "#/$defs/voiceMap"},
                },
                "required": ["voices"],
                "additionalProperties": False,
            },
            {
                "$ref": "#/$defs/voiceMap",
            },
        ],
        "$defs": _voice_defs(),
    }


def _build_result_schema() -> dict[str, Any]:
    transcript_formats = sorted(SUPPORTED_TRANSCRIPT_FORMATS)
    qc_profile_names = sorted(QC_PROFILES.keys())
    qc_profile_desc = (
        "Broadcast QC profile name. Built-in profiles: "
        + ", ".join(
            f"{name} (target {QC_PROFILES[name].target_lufs:.1f} LUFS, "
            f"max peak {QC_PROFILES[name].max_true_peak_dbtp:.1f} dBTP)"
            for name in qc_profile_names
        )
        + "."
    )

    return {
        "$schema": SCHEMA_DRAFT_2020_12,
        "$id": f"{SCHEMA_BASE_ID}/result.schema.json",
        "title": "PodGen Pipeline Result",
        "description": (
            "Schema for JSON output serialized by PipelineResult.to_dict() and "
            "'podgen generate --json'."
        ),
        "type": "object",
        "properties": {
            "output_path": {
                "type": "string",
                "minLength": 1,
                "description": "Filesystem path to the exported mastered audio file.",
            },
            "duration_s": {
                "type": ["number", "null"],
                "minimum": 0.0,
                "description": "Total mastered episode duration in seconds (null if non-finite).",
            },
            "sample_rate": {
                "type": "integer",
                "minimum": 1,
                "description": "Output audio sample rate in Hz (e.g. 24000, 44100, 48000).",
            },
            "channels": {
                "type": "integer",
                "minimum": 1,
                "description": "Output audio channel count (1 for mono, 2 for stereo).",
            },
            "integrated_lufs": {
                "type": ["number", "null"],
                "description": "Measured ITU-R BS.1770-4 / EBU R128 integrated loudness in LUFS (null if silence/non-finite).",
            },
            "true_peak_dbtp": {
                "type": ["number", "null"],
                "description": "Measured 4x oversampled true peak in dBTP (null if silence/non-finite).",
            },
            "chapters": {
                "type": "array",
                "description": "Timed chapter markers in the mastered timeline.",
                "items": {"$ref": "#/$defs/chapterMarker"},
            },
            "chapter_files": {
                "type": "array",
                "description": "Paths to individually exported per-chapter audio files.",
                "items": {"type": "string", "minLength": 1},
            },
            "saved_voice_profiles": {
                "type": "object",
                "description": "Mapping of speaker name to saved .pt voice profile path.",
                "additionalProperties": {"type": "string", "minLength": 1},
            },
            "cache_hits": {
                "type": "integer",
                "minimum": 0,
                "description": "Number of dialogue turns served from the content-addressed turn cache.",
            },
            "cache_misses": {
                "type": "integer",
                "minimum": 0,
                "description": "Number of dialogue turns freshly synthesized by the TTS provider.",
            },
            "errors": {
                "type": "array",
                "description": "Non-fatal turn synthesis errors recorded under --on-error skip|silence.",
                "items": {"$ref": "#/$defs/turnError"},
            },
            "turns": {
                "type": "array",
                "description": "Sample-accurate timing records for each dialogue turn.",
                "items": {"$ref": "#/$defs/turnTiming"},
            },
            "transcript_files": {
                "type": "object",
                "description": (
                    "Mapping of transcript format to exported file path. Supported formats: "
                    f"{', '.join(transcript_formats)}."
                ),
                "propertyNames": {
                    "type": "string",
                    "enum": transcript_formats,
                },
                "additionalProperties": {"type": "string", "minLength": 1},
            },
            "show_notes_path": {
                "type": ["string", "null"],
                "description": "Path to exported Markdown show notes file, or null if not generated.",
            },
            "qc_report": {
                "anyOf": [
                    {"$ref": "#/$defs/audioQCReport"},
                    {"type": "null"},
                ],
                "description": "Broadcast audio quality-control evaluation report, or null if not evaluated.",
            },
            "qc_report_path": {
                "type": ["string", "null"],
                "description": "Path to exported JSON QC report file, or null if not written.",
            },
        },
        "required": [
            "output_path",
            "duration_s",
            "sample_rate",
            "channels",
            "integrated_lufs",
            "true_peak_dbtp",
            "chapters",
            "chapter_files",
            "saved_voice_profiles",
            "cache_hits",
            "cache_misses",
            "errors",
            "turns",
            "transcript_files",
            "show_notes_path",
            "qc_report",
            "qc_report_path",
        ],
        "additionalProperties": False,
        "$defs": {
            "chapterMarker": {
                "type": "object",
                "description": "Timed chapter boundary in the mastered episode.",
                "properties": {
                    "index": {"type": "integer", "minimum": 0},
                    "title": {"type": "string", "minLength": 1},
                    "start_s": {"type": ["number", "null"], "minimum": 0.0},
                    "end_s": {"type": ["number", "null"], "minimum": 0.0},
                },
                "required": ["index", "title", "start_s", "end_s"],
                "additionalProperties": False,
            },
            "turnTiming": {
                "type": "object",
                "description": "Sample-accurate timing record for a single dialogue turn.",
                "properties": {
                    "turn_index": {"type": "integer", "minimum": 0},
                    "line_no": {"type": "integer", "minimum": 0},
                    "speaker": {"type": "string", "minLength": 1},
                    "text": {"type": "string"},
                    "start_s": {"type": ["number", "null"], "minimum": 0.0},
                    "end_s": {"type": ["number", "null"], "minimum": 0.0},
                    "start_frame": {"type": "integer", "minimum": 0},
                    "end_frame": {"type": "integer", "minimum": 0},
                },
                "required": [
                    "turn_index",
                    "line_no",
                    "speaker",
                    "text",
                    "start_s",
                    "end_s",
                    "start_frame",
                    "end_frame",
                ],
                "additionalProperties": False,
            },
            "turnError": {
                "type": "object",
                "description": "Record of a non-fatal turn failure under --on-error skip|silence.",
                "properties": {
                    "turn_index": {"type": "integer", "minimum": 0},
                    "line_no": {"type": ["integer", "null"], "minimum": 0},
                    "speaker": {"type": "string", "minLength": 1},
                    "error_type": {"type": "string", "minLength": 1},
                    "message": {"type": "string"},
                },
                "required": ["turn_index", "line_no", "speaker", "error_type", "message"],
                "additionalProperties": False,
            },
            "qcProfileName": {
                "type": "string",
                "enum": qc_profile_names,
                "description": qc_profile_desc,
            },
            "loudnessMetrics": {
                "type": "object",
                "description": "ITU-R BS.1770-4 / EBU R128 loudness and signal statistics.",
                "properties": {
                    "integrated_lufs": {"type": ["number", "null"]},
                    "loudness_range_lu": {"type": ["number", "null"]},
                    "max_short_term_lufs": {"type": ["number", "null"]},
                    "max_momentary_lufs": {"type": ["number", "null"]},
                    "true_peak_dbtp": {"type": ["number", "null"]},
                    "dc_offset": {"type": ["number", "null"]},
                    "crest_factor_db": {"type": ["number", "null"]},
                },
                "required": [
                    "integrated_lufs",
                    "loudness_range_lu",
                    "max_short_term_lufs",
                    "max_momentary_lufs",
                    "true_peak_dbtp",
                    "dc_offset",
                    "crest_factor_db",
                ],
                "additionalProperties": False,
            },
            "limiterStats": {
                "type": "object",
                "description": "Brickwall true-peak limiter telemetry.",
                "properties": {
                    "true_peak_dbtp": {"type": ["number", "null"]},
                    "max_gain_reduction_db": {"type": ["number", "null"]},
                    "mean_gain_reduction_db": {"type": ["number", "null"]},
                },
                "required": [
                    "true_peak_dbtp",
                    "max_gain_reduction_db",
                    "mean_gain_reduction_db",
                ],
                "additionalProperties": False,
            },
            "qcCheckResult": {
                "type": "object",
                "description": "Single broadcast QC threshold check outcome.",
                "properties": {
                    "name": {"type": "string", "minLength": 1},
                    "passed": {"type": "boolean"},
                    "detail": {"type": "string"},
                },
                "required": ["name", "passed", "detail"],
                "additionalProperties": False,
            },
            "audioQCReport": {
                "type": "object",
                "description": "Broadcast quality-control evaluation report.",
                "properties": {
                    "profile": {"$ref": "#/$defs/qcProfileName"},
                    "passed": {"type": "boolean"},
                    "metrics": {"$ref": "#/$defs/loudnessMetrics"},
                    "limiter": {
                        "anyOf": [
                            {"$ref": "#/$defs/limiterStats"},
                            {"type": "null"},
                        ]
                    },
                    "speaker_lufs": {
                        "type": "object",
                        "additionalProperties": {"type": ["number", "null"]},
                    },
                    "checks": {
                        "type": "array",
                        "items": {"$ref": "#/$defs/qcCheckResult"},
                    },
                },
                "required": ["profile", "passed", "metrics", "limiter", "speaker_lufs", "checks"],
                "additionalProperties": False,
            },
        },
    }


def _build_lexicon_schema() -> dict[str, Any]:
    return {
        "$schema": SCHEMA_DRAFT_2020_12,
        "$id": f"{SCHEMA_BASE_ID}/lexicon.schema.json",
        "title": "PodGen Pronunciation Lexicon",
        "description": (
            "Schema for PodGen pronunciation lexicon YAML/JSON files. Accepts either a "
            "flat {term: spoken} mapping or an explicit {'pronunciations': {term: spoken}} "
            "wrapper."
        ),
        "type": "object",
        "oneOf": [
            {
                "type": "object",
                "description": "Wrapped pronunciation mapping under a top-level 'pronunciations' key.",
                "properties": {
                    "pronunciations": {"$ref": "#/$defs/pronunciationMap"},
                },
                "required": ["pronunciations"],
                "additionalProperties": False,
            },
            {
                "$ref": "#/$defs/pronunciationMap",
            },
        ],
        "$defs": {
            "pronunciationMap": _pronunciation_map_def(),
        },
    }


def _normalize_target(target: str) -> str:
    if not isinstance(target, str):
        raise ConfigurationError(
            f"Schema target must be a string, got {type(target).__name__}. "
            f"Supported targets: {', '.join(sorted(SUPPORTED_SCHEMA_TARGETS))}."
        )
    norm = target.strip().lower()
    if norm not in SUPPORTED_SCHEMA_TARGETS:
        raise ConfigurationError(
            f"Unsupported schema target {target!r}; expected one of "
            f"{', '.join(sorted(SUPPORTED_SCHEMA_TARGETS))}."
        )
    return norm


def generate_schema(target: str) -> dict[str, Any]:
    """Generate a Draft 2020-12 JSON Schema dictionary for ``target``.

    Supported targets (case-insensitive): ``script``, ``voices``, ``result``, ``lexicon``.
    """
    norm = _normalize_target(target)
    if norm == "script":
        return _build_script_schema()
    if norm == "voices":
        return _build_voices_schema()
    if norm == "result":
        return _build_result_schema()
    return _build_lexicon_schema()


def _atomic_write_text(path: Path | str, content: str) -> Path:
    if isinstance(path, str) and not path.strip():
        raise ConfigurationError("Schema output_path cannot be empty.")
    out = Path(path)
    if not str(out).strip():
        raise ConfigurationError("Schema output_path cannot be empty.")
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = out.parent / f".tmp_{os.getpid()}_{uuid.uuid4().hex}_{out.name}"
    try:
        tmp_path.write_text(content, encoding="utf-8")
        os.replace(tmp_path, out)
    except OSError:
        with contextlib.suppress(OSError):
            if tmp_path.exists():
                tmp_path.unlink()
        raise
    return out


def export_schema(target: str, output_path: Path | str | None = None) -> str:
    """Serialize ``generate_schema(target)`` to UTF-8 JSON and optionally write atomically."""
    schema = generate_schema(target)
    payload = json.dumps(schema, indent=2, ensure_ascii=False) + "\n"
    if output_path is not None:
        _atomic_write_text(output_path, payload)
    return payload


__all__ = [
    "SUPPORTED_SCHEMA_TARGETS",
    "export_schema",
    "generate_schema",
]
