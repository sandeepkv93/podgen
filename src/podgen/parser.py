"""Multi-format podcast script parser, lossless JSON exporter, and inline tag validator."""

from __future__ import annotations

import datetime
import json
import math
import re
import shlex
from collections.abc import Callable, Collection, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, TypeGuard, cast

import yaml

from podgen.config import (
    BUILTIN_PRESET_NAMES,
    parse_voice_dict,
    resolve_relative_path,
)
from podgen.exceptions import ConfigurationError, ScriptParseError, VoiceValidationError
from podgen.lexicon import normalize_lexicon
from podgen.models import (
    ChapterItem,
    EpisodeMetadata,
    ParsedScript,
    PauseItem,
    ScriptItem,
    ScriptTurn,
    SfxItem,
    SfxMode,
    ValidationIssue,
    ValidationReport,
    VoiceProfile,
)

COMMENT_RE = re.compile(r"^\s*#.*$")
HEADER_LINE_RE = re.compile(r"^([A-Za-z][A-Za-z ]*?)\s*:\s*(.*)$")
LEGACY_SEGMENT_RE = re.compile(r"^Segment\s+\d+\s*:\s*(.*)$", re.IGNORECASE)
SPEAKER_RE = re.compile(
    r"^([^\W\d_][\w.'\-]*(?: [\w.'\-]+){0,2}):(?:\s+(.*)|)$",
    re.UNICODE,
)
MAX_SPEAKER_NAME_LEN = 32
PAUSE_VALUE_RE = re.compile(r"^([0-9]+(?:\.[0-9]+)?|\.[0-9]+)\s*(ms|s)?$", re.IGNORECASE)

HEADER_KEY_MAP: dict[str, str] = {
    "episode title": "title",
    "title": "title",
    "show": "show",
    "podcast": "show",
    "author": "author",
    "host": "author",
    "description": "description",
    "language": "language",
    "intro music": "intro_music",
    "outro music": "outro_music",
    "background music": "background_music",
    "target lufs": "target_lufs",
}

_METADATA_KEYS: frozenset[str] = frozenset(
    {
        "title",
        "show",
        "author",
        "description",
        "language",
        "date",
        "intro_music",
        "outro_music",
        "background_music",
        "target_lufs",
        "speed",
        "pause_scale",
        "denoise",
        "pronunciations",
    }
)
_FRONTMATTER_KEYS: frozenset[str] = _METADATA_KEYS | {"voices"}
_STRUCTURED_TOP_KEYS: frozenset[str] = frozenset({"metadata", "voices", "items"})
_TURN_ITEM_KEYS: frozenset[str] = frozenset(
    {"type", "speaker", "text", "speed", "language", "seed", "line_no"}
)
_CHAPTER_ITEM_KEYS: frozenset[str] = frozenset({"type", "title", "line_no"})
_PAUSE_ITEM_KEYS: frozenset[str] = frozenset({"type", "duration_s", "line_no"})
_SFX_ITEM_KEYS: frozenset[str] = frozenset({"type", "path", "gain_db", "mode", "line_no"})

# Exact 13 OmniVoice inline non-verbal tags.
NONVERBAL_TAGS: frozenset[str] = frozenset(
    {
        "[laughter]",
        "[sigh]",
        "[confirmation-en]",
        "[question-en]",
        "[question-ah]",
        "[question-oh]",
        "[question-ei]",
        "[question-yi]",
        "[surprise-ah]",
        "[surprise-oh]",
        "[surprise-wa]",
        "[surprise-yo]",
        "[dissatisfaction-hnn]",
    }
)

# Genuine CMUdict / ARPAbet phoneme inventory (15 standard + 4 extended vowels; 24 consonants).
_ARPABET_VOWELS: frozenset[str] = frozenset(
    {
        "AA",
        "AE",
        "AH",
        "AO",
        "AW",
        "AX",
        "AXR",
        "AY",
        "EH",
        "ER",
        "EY",
        "IH",
        "IX",
        "IY",
        "OW",
        "OY",
        "UH",
        "UW",
        "UX",
    }
)
_ARPABET_CONSONANTS: frozenset[str] = frozenset(
    {
        "B",
        "CH",
        "D",
        "DH",
        "F",
        "G",
        "HH",
        "JH",
        "K",
        "L",
        "M",
        "N",
        "NG",
        "P",
        "R",
        "S",
        "SH",
        "T",
        "TH",
        "V",
        "W",
        "Y",
        "Z",
        "ZH",
    }
)

BRACKET_SPAN_RE = re.compile(r"\[[^\[\]]*\]")
CJK_RE = re.compile(r"[\u4e00-\u9fff\u3400-\u4dbf\u3040-\u30ff\uac00-\ud7af]")
SENTENCE_OR_CLAUSE_PUNCT_RE = re.compile(
    r"[.!?,;:\u2014\u3001\u3002\uff01\uff1f\uff0c\uff1b\uff1a]"
)


def _is_strict_int(value: object) -> TypeGuard[int]:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_real_number(value: object) -> TypeGuard[int | float]:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _is_valid_arpabet_token(token: str) -> bool:
    if not token or not token.isascii():
        return False
    if token in _ARPABET_CONSONANTS or token in _ARPABET_VOWELS:
        return True
    return len(token) >= 3 and token[-1] in "012" and token[:-1] in _ARPABET_VOWELS


def is_valid_cmu_bracket(span: str) -> bool:
    """Return True iff ``span`` is a genuine CMU ARPAbet pronunciation bracket like ``[B EY1 S]``."""
    if not (span.startswith("[") and span.endswith("]")):
        return False
    inner = span[1:-1]
    if not inner or inner != inner.strip():
        return False
    tokens = inner.split()
    if not tokens:
        return False
    if len(tokens) == 1:
        tok = tokens[0]
        return len(tok) >= 3 and tok[-1] in "012" and tok[:-1] in _ARPABET_VOWELS
    return all(_is_valid_arpabet_token(tok) for tok in tokens)


@dataclass
class _ActiveTurn:
    speaker: str
    start_line: int
    chunks: list[str]
    speed: float | None
    language: str | None
    seed: int | None = None


def _parse_optional_str(
    value: Any,
    *,
    field: str,
    line: int | None,
    path: Path | None,
) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        raise ScriptParseError(
            f"Metadata field '{field}' must be a string, got {type(value).__name__}.",
            line=line,
            path=path,
        )
    stripped = value.strip()
    return stripped or None


def _parse_optional_date(
    value: Any,
    *,
    line: int | None,
    path: Path | None,
) -> str | None:
    if value is None:
        return None
    if isinstance(value, (datetime.datetime, datetime.date)):
        return value.isoformat()
    if isinstance(value, str):
        stripped = value.strip()
        return stripped or None
    raise ScriptParseError(
        f"Metadata field 'date' must be a string or ISO date, got {type(value).__name__}.",
        line=line,
        path=path,
    )


def _parse_optional_path(
    value: Any,
    *,
    field: str,
    base_dir: Path | None,
    line: int | None,
    path: Path | None,
) -> Path | None:
    if value is None:
        return None
    if not isinstance(value, (str, Path)):
        raise ScriptParseError(
            f"Metadata field '{field}' must be a file path string, got {type(value).__name__}.",
            line=line,
            path=path,
        )
    raw = str(value).strip()
    if not raw:
        return None
    try:
        return resolve_relative_path(raw, base_dir)
    except ConfigurationError as exc:
        raise ScriptParseError(str(exc), line=line, path=path) from exc


def _parse_optional_float(
    value: Any,
    *,
    field: str,
    line: int | None,
    path: Path | None,
) -> float | None:
    if value is None:
        return None
    if not _is_real_number(value):
        raise ScriptParseError(
            f"Metadata field '{field}' must be a number, got {value!r}.",
            line=line,
            path=path,
        )
    numeric = float(value)
    if not math.isfinite(numeric):
        raise ScriptParseError(
            f"Metadata field '{field}' must be finite, got {value!r}.",
            line=line,
            path=path,
        )
    return numeric


def _parse_metadata_mapping(
    raw: Mapping[str, Any],
    *,
    base_dir: Path | None,
    line: int | None,
    path: Path | None,
    allowed_keys: frozenset[str] = _METADATA_KEYS,
) -> EpisodeMetadata:
    unknown = sorted(str(k) for k in raw if k not in allowed_keys)
    if unknown:
        raise ScriptParseError(
            f"Unknown metadata key(s): {', '.join(unknown)}. "
            f"Allowed keys: {', '.join(sorted(allowed_keys))}.",
            line=line,
            path=path,
        )

    raw_denoise = raw.get("denoise")
    if raw_denoise is not None and not isinstance(raw_denoise, bool):
        raise ScriptParseError(
            f"Metadata field 'denoise' must be a boolean, got {raw_denoise!r}.",
            line=line,
            path=path,
        )

    raw_pronunciations = raw.get("pronunciations")
    pronunciations_tuple: tuple[tuple[str, str], ...] = ()
    if raw_pronunciations is not None:
        if not isinstance(raw_pronunciations, Mapping):
            raise ScriptParseError(
                "Metadata field 'pronunciations' must be a mapping of terms to spoken text, "
                f"got {type(raw_pronunciations).__name__}.",
                line=line,
                path=path,
            )
        try:
            pronunciations_tuple = tuple(normalize_lexicon(raw_pronunciations).items())
        except ConfigurationError as exc:
            raise ScriptParseError(str(exc), line=line, path=path) from exc

    try:
        return EpisodeMetadata(
            title=_parse_optional_str(raw.get("title"), field="title", line=line, path=path),
            show=_parse_optional_str(raw.get("show"), field="show", line=line, path=path),
            author=_parse_optional_str(raw.get("author"), field="author", line=line, path=path),
            description=_parse_optional_str(
                raw.get("description"), field="description", line=line, path=path
            ),
            language=_parse_optional_str(
                raw.get("language"), field="language", line=line, path=path
            ),
            date=_parse_optional_date(raw.get("date"), line=line, path=path),
            intro_music=_parse_optional_path(
                raw.get("intro_music"),
                field="intro_music",
                base_dir=base_dir,
                line=line,
                path=path,
            ),
            outro_music=_parse_optional_path(
                raw.get("outro_music"),
                field="outro_music",
                base_dir=base_dir,
                line=line,
                path=path,
            ),
            background_music=_parse_optional_path(
                raw.get("background_music"),
                field="background_music",
                base_dir=base_dir,
                line=line,
                path=path,
            ),
            target_lufs=_parse_optional_float(
                raw.get("target_lufs"), field="target_lufs", line=line, path=path
            ),
            speed=_parse_optional_float(raw.get("speed"), field="speed", line=line, path=path),
            pause_scale=_parse_optional_float(
                raw.get("pause_scale"), field="pause_scale", line=line, path=path
            ),
            denoise=raw_denoise,
            pronunciations=pronunciations_tuple,
        )
    except ConfigurationError as exc:
        raise ScriptParseError(str(exc), line=line, path=path) from exc


def _parse_voices_mapping(
    raw_voices: Any,
    *,
    base_dir: Path | None,
    known_presets: Collection[str] | None,
    instruct_validator: Callable[[str], str] | None,
    default_denoise: bool,
    line: int | None,
    path: Path | None,
    defer_preset_validation: bool = False,
) -> dict[str, VoiceProfile]:
    if raw_voices is None:
        return {}
    if not isinstance(raw_voices, Mapping):
        raise ScriptParseError(
            f"'voices' section must be a mapping of speaker names to voice configs, "
            f"got {type(raw_voices).__name__}.",
            line=line,
            path=path,
        )
    voices: dict[str, VoiceProfile] = {}
    for raw_speaker, entry in raw_voices.items():
        if not isinstance(raw_speaker, str) or not raw_speaker.strip():
            raise ScriptParseError(
                f"Invalid speaker name {raw_speaker!r} in 'voices' section.",
                line=line,
                path=path,
            )
        speaker = raw_speaker.strip()
        voices[speaker] = parse_voice_dict(
            speaker,
            entry,
            base_dir=base_dir,
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            default_denoise=default_denoise,
            defer_preset_validation=defer_preset_validation,
        )
    return voices


def _is_existing_file(path: Path) -> bool:
    """Return True if path refers to an existing regular file, safely handling invalid paths."""
    try:
        return path.is_file()
    except (OSError, ValueError):
        return False


def _validate_script_assets(script: ParsedScript) -> None:
    """Fail-fast existence check for all music, @sfx, ref_audio, and profile_path assets."""
    src = script.source_path
    music_fields = (
        ("intro_music", script.metadata.intro_music),
        ("outro_music", script.metadata.outro_music),
        ("background_music", script.metadata.background_music),
    )
    for field_name, asset_path in music_fields:
        if asset_path is not None and not _is_existing_file(asset_path):
            raise ScriptParseError(
                f"Missing {field_name} audio file: {asset_path}",
                path=src,
            )

    for item in script.items:
        if isinstance(item, SfxItem) and not _is_existing_file(item.path):
            raise ScriptParseError(
                f"Missing @sfx audio file: {item.path}",
                line=item.line_no if item.line_no > 0 else None,
                path=src,
            )

    for speaker, profile in script.voices.items():
        if profile.ref_audio is not None and not _is_existing_file(profile.ref_audio):
            raise ScriptParseError(
                f"Missing reference audio file for speaker '{speaker}': {profile.ref_audio}",
                path=src,
            )
        if profile.profile_path is not None and not _is_existing_file(profile.profile_path):
            raise ScriptParseError(
                f"Missing voice profile file for speaker '{speaker}': {profile.profile_path}",
                path=src,
            )


class ScriptParser:
    """Parser for PodGen plain-text/Markdown (+ YAML frontmatter), YAML, and JSON scripts."""

    def parse_file(
        self,
        path: Path | str,
        *,
        validate_assets: bool = True,
        known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
        instruct_validator: Callable[[str], str] | None = None,
        defer_preset_validation: bool = False,
    ) -> ParsedScript:
        """Parse a podcast script file (.txt, .md, .yaml, .yml, .json)."""
        file_path = Path(path)
        try:
            resolved = file_path.resolve()
            is_file = file_path.is_file()
        except (OSError, ValueError) as exc:
            raise ScriptParseError(
                f"Invalid script path {file_path!r}: {exc}",
                path=file_path,
            ) from exc
        if not is_file:
            raise ScriptParseError(f"Script file not found: {resolved}", path=resolved)

        suffix = file_path.suffix.lower()
        if suffix not in {".txt", ".md", ".yaml", ".yml", ".json"}:
            raise ScriptParseError(
                f"Unsupported script format {file_path.suffix!r}; "
                "supported formats are .txt, .md, .yaml, .yml, and .json.",
                path=resolved,
            )

        base_dir = resolved.parent
        try:
            raw_text = file_path.read_text(encoding="utf-8-sig")
        except (UnicodeDecodeError, OSError) as exc:
            raise ScriptParseError(
                f"Failed to read script file as UTF-8: {exc}",
                path=resolved,
            ) from exc

        if suffix in {".txt", ".md"}:
            return self.parse_text(
                raw_text,
                base_dir=base_dir,
                source_path=resolved,
                validate_assets=validate_assets,
                known_presets=known_presets,
                instruct_validator=instruct_validator,
                defer_preset_validation=defer_preset_validation,
            )

        if suffix in {".yaml", ".yml"}:
            try:
                loaded = yaml.safe_load(raw_text)
            except yaml.YAMLError as exc:
                mark = getattr(exc, "problem_mark", None)
                err_line = int(mark.line) + 1 if mark is not None else None
                raise ScriptParseError(
                    f"Invalid YAML script: {exc}",
                    line=err_line,
                    path=resolved,
                ) from exc
            return self.parse_structured(
                loaded,
                base_dir=base_dir,
                source_path=resolved,
                validate_assets=validate_assets,
                known_presets=known_presets,
                instruct_validator=instruct_validator,
                defer_preset_validation=defer_preset_validation,
            )

        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ScriptParseError(
                f"Invalid JSON script: {exc.msg}",
                line=exc.lineno,
                path=resolved,
            ) from exc
        return self.parse_structured(
            loaded,
            base_dir=base_dir,
            source_path=resolved,
            validate_assets=validate_assets,
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            defer_preset_validation=defer_preset_validation,
        )

    def parse_text(
        self,
        content: str,
        *,
        base_dir: Path | None = None,
        source_path: Path | None = None,
        validate_assets: bool = True,
        known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
        instruct_validator: Callable[[str], str] | None = None,
        defer_preset_validation: bool = False,
    ) -> ParsedScript:
        """Parse plain-text or Markdown script content with optional YAML frontmatter."""
        normalized = content.lstrip("\ufeff").replace("\r\n", "\n").replace("\r", "\n")
        lines = normalized.split("\n")

        frontmatter_keys_set: set[str] = set()
        meta_values: dict[str, Any] = {}
        voices: dict[str, VoiceProfile] = {}

        body_lines: list[str]
        body_start_line: int

        if lines and lines[0].rstrip() == "---":
            close_idx: int | None = None
            for idx in range(1, len(lines)):
                if lines[idx].rstrip() == "---":
                    close_idx = idx
                    break
            if close_idx is None:
                raise ScriptParseError(
                    "Unterminated YAML frontmatter: missing closing '---'.",
                    line=1,
                    path=source_path,
                )
            fm_text = "\n".join(lines[1:close_idx])
            try:
                fm_loaded = yaml.safe_load(fm_text)
            except yaml.YAMLError as exc:
                mark = getattr(exc, "problem_mark", None)
                err_line = int(mark.line) + 2 if mark is not None else 1
                raise ScriptParseError(
                    f"Invalid YAML frontmatter: {exc}",
                    line=err_line,
                    path=source_path,
                ) from exc

            if fm_loaded is None:
                fm_dict: dict[str, Any] = {}
            elif isinstance(fm_loaded, dict):
                fm_dict = fm_loaded
            else:
                raise ScriptParseError(
                    "YAML frontmatter must be a mapping.",
                    line=1,
                    path=source_path,
                )

            unknown_fm = sorted(str(k) for k in fm_dict if k not in _FRONTMATTER_KEYS)
            if unknown_fm:
                raise ScriptParseError(
                    f"Unknown YAML frontmatter key(s): {', '.join(unknown_fm)}. "
                    f"Allowed keys: {', '.join(sorted(_FRONTMATTER_KEYS))}.",
                    line=1,
                    path=source_path,
                )

            fm_meta_dict = {k: v for k, v in fm_dict.items() if k in _METADATA_KEYS}
            fm_metadata = _parse_metadata_mapping(
                fm_meta_dict,
                base_dir=base_dir,
                line=1,
                path=source_path,
            )
            for field_name in _METADATA_KEYS:
                if field_name in fm_meta_dict and getattr(fm_metadata, field_name) is not None:
                    frontmatter_keys_set.add(field_name)
                meta_values[field_name] = getattr(fm_metadata, field_name)

            default_denoise = fm_metadata.denoise if fm_metadata.denoise is not None else True
            voices = _parse_voices_mapping(
                fm_dict.get("voices"),
                base_dir=base_dir,
                known_presets=known_presets,
                instruct_validator=instruct_validator,
                default_denoise=default_denoise,
                line=1,
                path=source_path,
                defer_preset_validation=defer_preset_validation,
            )
            body_lines = lines[close_idx + 1 :]
            body_start_line = close_idx + 2
        else:
            body_lines = lines
            body_start_line = 1

        items: list[ScriptItem] = []
        in_header_zone = True
        active_turn: _ActiveTurn | None = None
        active_speed: float | None = None
        active_lang: str | None = None
        active_seed: int | None = None

        def _flush_turn() -> None:
            nonlocal active_turn
            if active_turn is None:
                return
            joined = " ".join(chunk for chunk in active_turn.chunks if chunk).strip()
            if not joined:
                raise ScriptParseError(
                    f"Empty dialogue for speaker '{active_turn.speaker}'.",
                    line=active_turn.start_line,
                    path=source_path,
                )
            items.append(
                ScriptTurn(
                    speaker=active_turn.speaker,
                    text=joined,
                    line_no=active_turn.start_line,
                    speed=active_turn.speed,
                    language=active_turn.language,
                    seed=active_turn.seed,
                )
            )
            active_turn = None

        for offset, line in enumerate(body_lines):
            line_no = body_start_line + offset

            # Step 1: Blank line flushes active turn (does not exit header zone).
            if not line.strip():
                _flush_turn()
                continue

            # Step 2: Full-line # comments skip cleanly without terminating header zone or turns.
            if COMMENT_RE.match(line):
                continue

            # Step 3: Closed pre-body header zone allowlist.
            if in_header_zone:
                if line.lstrip().startswith("@") or LEGACY_SEGMENT_RE.match(line):
                    in_header_zone = False
                else:
                    hm = HEADER_LINE_RE.match(line)
                    if hm is not None:
                        raw_key = hm.group(1).strip()
                        mapped_field = HEADER_KEY_MAP.get(raw_key.lower())
                        if mapped_field is not None:
                            raw_val = hm.group(2).strip()
                            self._apply_header_line(
                                meta_values=meta_values,
                                frontmatter_keys_set=frontmatter_keys_set,
                                field=mapped_field,
                                raw_key=raw_key,
                                raw_val=raw_val,
                                base_dir=base_dir,
                                line_no=line_no,
                                source_path=source_path,
                            )
                            continue
                    in_header_zone = False

            # Step 4: Indented continuation attaches unconditionally to active turn.
            if active_turn is not None and line[0].isspace():
                active_turn.chunks.append(line.strip())
                continue

            # Step 5: Standalone directives (@pause, @sfx, @chapter, @speed, @lang, @seed).
            if line.lstrip().startswith("@"):
                _flush_turn()
                directive_item, active_speed, active_lang, active_seed = self._parse_directive(
                    line=line,
                    line_no=line_no,
                    base_dir=base_dir,
                    source_path=source_path,
                    active_speed=active_speed,
                    active_lang=active_lang,
                    active_seed=active_seed,
                )
                if directive_item is not None:
                    items.append(directive_item)
                continue

            # Step 6: Legacy Segment N: chapter header (checked BEFORE SPEAKER_RE).
            seg_match = LEGACY_SEGMENT_RE.match(line)
            if seg_match is not None:
                _flush_turn()
                title = seg_match.group(1).strip()
                if not title:
                    raise ScriptParseError(
                        "Empty chapter title in 'Segment' header.",
                        line=line_no,
                        path=source_path,
                    )
                items.append(ChapterItem(title=title, line_no=line_no))
                continue

            # Step 7: Tightened Unicode speaker line (1-3 tokens, max 32 chars).
            spk_match = SPEAKER_RE.match(line)
            if spk_match is not None and len(spk_match.group(1)) <= MAX_SPEAKER_NAME_LEN:
                _flush_turn()
                speaker = spk_match.group(1)
                first_chunk = (spk_match.group(2) or "").strip()
                active_turn = _ActiveTurn(
                    speaker=speaker,
                    start_line=line_no,
                    chunks=[first_chunk] if first_chunk else [],
                    speed=active_speed,
                    language=active_lang,
                    seed=active_seed,
                )
                continue

            # Step 8: Unindented non-matching line continues active turn or fails as stray line.
            if active_turn is not None:
                active_turn.chunks.append(line.strip())
                continue

            raise ScriptParseError(
                f"Unrecognized line outside of speaker turn: {line.strip()!r}",
                line=line_no,
                path=source_path,
            )

        _flush_turn()

        try:
            metadata = EpisodeMetadata(**meta_values)
        except ConfigurationError as exc:
            raise ScriptParseError(str(exc), path=source_path) from exc

        parsed = ParsedScript(
            metadata=metadata,
            voices=voices,
            items=tuple(items),
            source_path=source_path,
        )
        if validate_assets:
            _validate_script_assets(parsed)
        return parsed

    def parse_structured(
        self,
        data: Any,
        *,
        base_dir: Path | None = None,
        source_path: Path | None = None,
        validate_assets: bool = True,
        known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
        instruct_validator: Callable[[str], str] | None = None,
        defer_preset_validation: bool = False,
    ) -> ParsedScript:
        """Parse a structured YAML/JSON script dictionary into a ParsedScript AST."""
        if not isinstance(data, Mapping):
            raise ScriptParseError(
                f"Structured script must be a mapping with 'items', got {type(data).__name__}.",
                path=source_path,
            )

        unknown_top = sorted(str(k) for k in data if k not in _STRUCTURED_TOP_KEYS)
        if unknown_top:
            raise ScriptParseError(
                f"Unknown top-level key(s) in structured script: {', '.join(unknown_top)}. "
                f"Allowed keys: {', '.join(sorted(_STRUCTURED_TOP_KEYS))}.",
                path=source_path,
            )

        raw_meta = data.get("metadata")
        if raw_meta is None:
            metadata = EpisodeMetadata()
        elif isinstance(raw_meta, Mapping):
            metadata = _parse_metadata_mapping(
                raw_meta,
                base_dir=base_dir,
                line=None,
                path=source_path,
            )
        else:
            raise ScriptParseError(
                f"'metadata' must be a mapping, got {type(raw_meta).__name__}.",
                path=source_path,
            )

        default_denoise = metadata.denoise if metadata.denoise is not None else True
        voices = _parse_voices_mapping(
            data.get("voices"),
            base_dir=base_dir,
            known_presets=known_presets,
            instruct_validator=instruct_validator,
            default_denoise=default_denoise,
            line=None,
            path=source_path,
            defer_preset_validation=defer_preset_validation,
        )

        if "items" not in data:
            raise ScriptParseError(
                "Structured script is missing required 'items' list.",
                path=source_path,
            )
        raw_items = data["items"]
        if not isinstance(raw_items, list):
            raise ScriptParseError(
                f"'items' must be a list, got {type(raw_items).__name__}.",
                path=source_path,
            )

        items: list[ScriptItem] = []
        for idx, entry in enumerate(raw_items):
            if not isinstance(entry, Mapping):
                raise ScriptParseError(
                    f"Item at index {idx} must be a mapping, got {type(entry).__name__}.",
                    path=source_path,
                )
            item_type = entry.get("type")
            if not isinstance(item_type, str):
                raise ScriptParseError(
                    f"Item at index {idx} is missing string 'type'.",
                    path=source_path,
                )
            kind = item_type.strip().lower()
            raw_line = entry.get("line_no", 0)
            if not _is_strict_int(raw_line) or raw_line < 0:
                raise ScriptParseError(
                    f"Item at index {idx} has invalid 'line_no': {raw_line!r}.",
                    path=source_path,
                )
            err_line = raw_line if raw_line > 0 else None

            if kind == "chapter":
                unknown_keys = sorted(str(k) for k in entry if k not in _CHAPTER_ITEM_KEYS)
                if unknown_keys:
                    raise ScriptParseError(
                        f"Unknown key(s) in chapter item at index {idx}: "
                        f"{', '.join(unknown_keys)}.",
                        line=err_line,
                        path=source_path,
                    )
                title = entry.get("title")
                if not isinstance(title, str) or not title.strip():
                    raise ScriptParseError(
                        f"Chapter item at index {idx} requires non-empty string 'title'.",
                        line=err_line,
                        path=source_path,
                    )
                items.append(ChapterItem(title=title.strip(), line_no=raw_line))

            elif kind == "turn":
                unknown_keys = sorted(str(k) for k in entry if k not in _TURN_ITEM_KEYS)
                if unknown_keys:
                    raise ScriptParseError(
                        f"Unknown key(s) in turn item at index {idx}: {', '.join(unknown_keys)}.",
                        line=err_line,
                        path=source_path,
                    )
                speaker = entry.get("speaker")
                text = entry.get("text")
                if not isinstance(speaker, str) or not speaker.strip():
                    raise ScriptParseError(
                        f"Turn item at index {idx} requires non-empty string 'speaker'.",
                        line=err_line,
                        path=source_path,
                    )
                if not isinstance(text, str) or not text.strip():
                    raise ScriptParseError(
                        f"Turn item at index {idx} requires non-empty string 'text'.",
                        line=err_line,
                        path=source_path,
                    )
                raw_speed = entry.get("speed")
                speed: float | None = None
                if raw_speed is not None:
                    if not _is_real_number(raw_speed):
                        raise ScriptParseError(
                            f"Turn item at index {idx} has invalid 'speed': {raw_speed!r}.",
                            line=err_line,
                            path=source_path,
                        )
                    speed = float(raw_speed)
                raw_lang = entry.get("language")
                lang: str | None = None
                if raw_lang is not None:
                    if not isinstance(raw_lang, str) or not raw_lang.strip():
                        raise ScriptParseError(
                            f"Turn item at index {idx} has invalid 'language': {raw_lang!r}.",
                            line=err_line,
                            path=source_path,
                        )
                    lang = raw_lang.strip()
                raw_seed = entry.get("seed")
                seed: int | None = None
                if raw_seed is not None:
                    if not _is_strict_int(raw_seed) or raw_seed < 0:
                        raise ScriptParseError(
                            f"Turn item at index {idx} has invalid 'seed': {raw_seed!r}; "
                            "expected non-negative integer.",
                            line=err_line,
                            path=source_path,
                        )
                    seed = raw_seed
                try:
                    items.append(
                        ScriptTurn(
                            speaker=speaker.strip(),
                            text=text.strip(),
                            line_no=raw_line,
                            speed=speed,
                            language=lang,
                            seed=seed,
                        )
                    )
                except ScriptParseError as exc:
                    raise ScriptParseError(exc.message, line=exc.line, path=source_path) from exc

            elif kind == "pause":
                unknown_keys = sorted(str(k) for k in entry if k not in _PAUSE_ITEM_KEYS)
                if unknown_keys:
                    raise ScriptParseError(
                        f"Unknown key(s) in pause item at index {idx}: {', '.join(unknown_keys)}.",
                        line=err_line,
                        path=source_path,
                    )
                raw_dur = entry.get("duration_s")
                if not _is_real_number(raw_dur):
                    raise ScriptParseError(
                        f"Pause item at index {idx} requires numeric 'duration_s', "
                        f"got {raw_dur!r}.",
                        line=err_line,
                        path=source_path,
                    )
                try:
                    items.append(PauseItem(duration_s=float(raw_dur), line_no=raw_line))
                except ScriptParseError as exc:
                    raise ScriptParseError(exc.message, line=exc.line, path=source_path) from exc

            elif kind == "sfx":
                unknown_keys = sorted(str(k) for k in entry if k not in _SFX_ITEM_KEYS)
                if unknown_keys:
                    raise ScriptParseError(
                        f"Unknown key(s) in sfx item at index {idx}: {', '.join(unknown_keys)}.",
                        line=err_line,
                        path=source_path,
                    )
                raw_sfx_path = entry.get("path")
                if not isinstance(raw_sfx_path, (str, Path)) or not str(raw_sfx_path).strip():
                    raise ScriptParseError(
                        f"SFX item at index {idx} requires non-empty 'path'.",
                        line=err_line,
                        path=source_path,
                    )
                try:
                    sfx_path = resolve_relative_path(raw_sfx_path, base_dir)
                except ConfigurationError as exc:
                    raise ScriptParseError(str(exc), line=err_line, path=source_path) from exc
                raw_gain = entry.get("gain_db", -6.0)
                if not _is_real_number(raw_gain):
                    raise ScriptParseError(
                        f"SFX item at index {idx} has invalid 'gain_db': {raw_gain!r}.",
                        line=err_line,
                        path=source_path,
                    )
                raw_mode = entry.get("mode", "insert")
                if not isinstance(raw_mode, str) or raw_mode.strip().lower() not in {
                    "insert",
                    "overlay",
                }:
                    raise ScriptParseError(
                        f"SFX item at index {idx} has invalid 'mode': {raw_mode!r}; "
                        "expected 'insert' or 'overlay'.",
                        line=err_line,
                        path=source_path,
                    )
                sfx_mode = cast(SfxMode, raw_mode.strip().lower())
                try:
                    items.append(
                        SfxItem(
                            path=sfx_path,
                            gain_db=float(raw_gain),
                            mode=sfx_mode,
                            line_no=raw_line,
                        )
                    )
                except ScriptParseError as exc:
                    raise ScriptParseError(exc.message, line=exc.line, path=source_path) from exc

            else:
                raise ScriptParseError(
                    f"Unknown item type {item_type!r} at index {idx}; "
                    "expected 'chapter', 'turn', 'pause', or 'sfx'.",
                    line=err_line,
                    path=source_path,
                )

        parsed = ParsedScript(
            metadata=metadata,
            voices=voices,
            items=tuple(items),
            source_path=source_path,
        )
        if validate_assets:
            _validate_script_assets(parsed)
        return parsed

    def _apply_header_line(
        self,
        *,
        meta_values: dict[str, Any],
        frontmatter_keys_set: set[str],
        field: str,
        raw_key: str,
        raw_val: str,
        base_dir: Path | None,
        line_no: int,
        source_path: Path | None,
    ) -> None:
        if not raw_val:
            raise ScriptParseError(
                f"Header '{raw_key}' cannot be empty.",
                line=line_no,
                path=source_path,
            )

        if field == "target_lufs":
            try:
                parsed_lufs = float(raw_val)
            except ValueError as exc:
                raise ScriptParseError(
                    f"Invalid Target LUFS value {raw_val!r}; expected a number in [-30.0, -6.0].",
                    line=line_no,
                    path=source_path,
                ) from exc
            if not math.isfinite(parsed_lufs) or parsed_lufs < -30.0 or parsed_lufs > -6.0:
                raise ScriptParseError(
                    f"Target LUFS must be in [-30.0, -6.0], got {raw_val!r}.",
                    line=line_no,
                    path=source_path,
                )
            if field not in frontmatter_keys_set:
                meta_values[field] = parsed_lufs
            return

        if field in {"intro_music", "outro_music", "background_music"}:
            try:
                resolved_path = resolve_relative_path(raw_val, base_dir)
            except ConfigurationError as exc:
                raise ScriptParseError(str(exc), line=line_no, path=source_path) from exc
            if field not in frontmatter_keys_set:
                meta_values[field] = resolved_path
            return

        if field not in frontmatter_keys_set:
            meta_values[field] = raw_val

    def _parse_directive(
        self,
        *,
        line: str,
        line_no: int,
        base_dir: Path | None,
        source_path: Path | None,
        active_speed: float | None,
        active_lang: str | None,
        active_seed: int | None = None,
    ) -> tuple[ScriptItem | None, float | None, str | None, int | None]:
        stripped = line.strip()
        parts = stripped.split(None, 1)
        kw = parts[0].lower()
        arg = parts[1].strip() if len(parts) > 1 else ""

        if kw == "@pause":
            m = PAUSE_VALUE_RE.match(arg)
            if m is None:
                raise ScriptParseError(
                    f"Invalid @pause duration {arg!r}; expected '<float>[s|ms]' in (0, 30]s.",
                    line=line_no,
                    path=source_path,
                )
            duration_s = float(m.group(1))
            unit = (m.group(2) or "s").lower()
            if unit == "ms":
                duration_s /= 1000.0
            if not math.isfinite(duration_s) or duration_s <= 0.0 or duration_s > 30.0:
                raise ScriptParseError(
                    f"@pause duration must be in (0, 30] seconds, got {arg!r}.",
                    line=line_no,
                    path=source_path,
                )
            return (
                PauseItem(duration_s=duration_s, line_no=line_no),
                active_speed,
                active_lang,
                active_seed,
            )

        if kw == "@sfx":
            if not arg:
                raise ScriptParseError(
                    "Missing audio path in @sfx directive.",
                    line=line_no,
                    path=source_path,
                )
            try:
                tokens = shlex.split(arg)
            except ValueError as exc:
                raise ScriptParseError(
                    f"Invalid quoting in @sfx directive: {exc}",
                    line=line_no,
                    path=source_path,
                ) from exc
            if not tokens:
                raise ScriptParseError(
                    "Missing audio path in @sfx directive.",
                    line=line_no,
                    path=source_path,
                )
            raw_path = tokens[0].strip()
            if not raw_path or raw_path.lower().startswith(("gain=", "mode=")):
                raise ScriptParseError(
                    "Missing audio path as first argument in @sfx directive.",
                    line=line_no,
                    path=source_path,
                )
            gain_db = -6.0
            mode: SfxMode = "insert"
            seen_gain = False
            seen_mode = False
            for tok in tokens[1:]:
                if "=" not in tok:
                    raise ScriptParseError(
                        f"Unexpected token {tok!r} in @sfx directive; "
                        "expected 'gain=<float>' or 'mode=insert|overlay'.",
                        line=line_no,
                        path=source_path,
                    )
                opt_key, opt_val = tok.split("=", 1)
                opt_lower = opt_key.lower()
                if opt_lower == "gain":
                    if seen_gain:
                        raise ScriptParseError(
                            "Duplicate 'gain=' option in @sfx directive.",
                            line=line_no,
                            path=source_path,
                        )
                    try:
                        gain_db = float(opt_val)
                    except ValueError as exc:
                        raise ScriptParseError(
                            f"Invalid @sfx gain {opt_val!r}; expected float in [-60.0, 12.0].",
                            line=line_no,
                            path=source_path,
                        ) from exc
                    if not math.isfinite(gain_db) or gain_db < -60.0 or gain_db > 12.0:
                        raise ScriptParseError(
                            f"@sfx gain must be in [-60.0, 12.0] dB, got {opt_val!r}.",
                            line=line_no,
                            path=source_path,
                        )
                    seen_gain = True
                elif opt_lower == "mode":
                    if seen_mode:
                        raise ScriptParseError(
                            "Duplicate 'mode=' option in @sfx directive.",
                            line=line_no,
                            path=source_path,
                        )
                    mode_lower = opt_val.lower()
                    if mode_lower not in {"insert", "overlay"}:
                        raise ScriptParseError(
                            f"Invalid @sfx mode {opt_val!r}; expected 'insert' or 'overlay'.",
                            line=line_no,
                            path=source_path,
                        )
                    mode = cast(SfxMode, mode_lower)
                    seen_mode = True
                else:
                    raise ScriptParseError(
                        f"Unknown @sfx option {opt_key!r}; expected 'gain' or 'mode'.",
                        line=line_no,
                        path=source_path,
                    )
            try:
                sfx_path = resolve_relative_path(raw_path, base_dir)
            except ConfigurationError as exc:
                raise ScriptParseError(str(exc), line=line_no, path=source_path) from exc
            return (
                SfxItem(path=sfx_path, gain_db=gain_db, mode=mode, line_no=line_no),
                active_speed,
                active_lang,
                active_seed,
            )

        if kw == "@chapter":
            if not arg:
                raise ScriptParseError(
                    "Empty chapter title in @chapter directive.",
                    line=line_no,
                    path=source_path,
                )
            return ChapterItem(title=arg, line_no=line_no), active_speed, active_lang, active_seed

        if kw == "@speed":
            if not arg:
                raise ScriptParseError(
                    "Missing value in @speed directive; expected float in [0.25, 4.0] or 'reset'.",
                    line=line_no,
                    path=source_path,
                )
            if arg.lower() == "reset":
                return None, None, active_lang, active_seed
            try:
                new_speed = float(arg)
            except ValueError as exc:
                raise ScriptParseError(
                    f"Invalid @speed value {arg!r}; expected float in [0.25, 4.0] or 'reset'.",
                    line=line_no,
                    path=source_path,
                ) from exc
            if not math.isfinite(new_speed) or new_speed < 0.25 or new_speed > 4.0:
                raise ScriptParseError(
                    f"@speed must be in [0.25, 4.0], got {arg!r}.",
                    line=line_no,
                    path=source_path,
                )
            return None, new_speed, active_lang, active_seed

        if kw == "@lang":
            if not arg:
                raise ScriptParseError(
                    "Missing language in @lang directive; expected code/name or 'reset'.",
                    line=line_no,
                    path=source_path,
                )
            if arg.lower() == "reset":
                return None, active_speed, None, active_seed
            return None, active_speed, arg, active_seed

        if kw == "@seed":
            if not arg:
                raise ScriptParseError(
                    "Missing value in @seed directive; expected non-negative integer or 'reset'.",
                    line=line_no,
                    path=source_path,
                )
            if arg.lower() == "reset":
                return None, active_speed, active_lang, None
            if re.fullmatch(r"-?[0-9]+", arg) is None:
                raise ScriptParseError(
                    f"Invalid @seed value {arg!r}; expected non-negative integer or 'reset'.",
                    line=line_no,
                    path=source_path,
                )
            new_seed = int(arg)
            if new_seed < 0:
                raise ScriptParseError(
                    f"@seed must be a non-negative integer, got {arg!r}.",
                    line=line_no,
                    path=source_path,
                )
            return None, active_speed, active_lang, new_seed

        raise ScriptParseError(
            f"Unknown directive '{parts[0]}'. "
            "Supported directives: @pause, @sfx, @chapter, @speed, @lang, @seed.",
            line=line_no,
            path=source_path,
        )


def parse_script(
    path: Path | str,
    *,
    validate_assets: bool = True,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    defer_preset_validation: bool = False,
) -> ParsedScript:
    """Convenience wrapper around ``ScriptParser().parse_file(...)``."""
    return ScriptParser().parse_file(
        path,
        validate_assets=validate_assets,
        known_presets=known_presets,
        instruct_validator=instruct_validator,
        defer_preset_validation=defer_preset_validation,
    )


def validate_script(
    script: ParsedScript,
    *,
    voices: Mapping[str, VoiceProfile] | None = None,
    check_assets: bool = True,
    known_presets: Collection[str] | None = BUILTIN_PRESET_NAMES,
    instruct_validator: Callable[[str], str] | None = None,
    supported_modes: Collection[str] | None = None,
) -> ValidationReport:
    """Run structural, asset, voice, and OmniVoice inline-tag validation on a ParsedScript."""
    issues: list[ValidationIssue] = []
    merged_voices: dict[str, VoiceProfile] = dict(script.voices)
    if voices is not None:
        merged_voices.update(voices)

    turns = script.turns
    chapters = script.chapters

    if not turns:
        issues.append(
            ValidationIssue(
                severity="error",
                code="NO_TURNS",
                message="Script contains no dialogue turns.",
            )
        )

    if check_assets:
        for label, asset_path in (
            ("intro_music", script.metadata.intro_music),
            ("outro_music", script.metadata.outro_music),
            ("background_music", script.metadata.background_music),
        ):
            if asset_path is not None and not _is_existing_file(asset_path):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="MISSING_ASSET",
                        message=f"Missing {label} audio file: {asset_path}",
                    )
                )

        for item in script.items:
            if isinstance(item, SfxItem) and not _is_existing_file(item.path):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="MISSING_ASSET",
                        message=f"Missing @sfx audio file: {item.path}",
                        line=item.line_no if item.line_no > 0 else None,
                    )
                )

        for speaker, profile in merged_voices.items():
            if profile.ref_audio is not None and not _is_existing_file(profile.ref_audio):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="MISSING_ASSET",
                        message=(
                            f"Missing reference audio file for speaker '{speaker}': "
                            f"{profile.ref_audio}"
                        ),
                        speaker=speaker,
                    )
                )
            if profile.profile_path is not None and not _is_existing_file(profile.profile_path):
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="MISSING_ASSET",
                        message=(
                            f"Missing voice profile file for speaker '{speaker}': "
                            f"{profile.profile_path}"
                        ),
                        speaker=speaker,
                    )
                )

    for speaker, profile in merged_voices.items():
        if supported_modes is not None and profile.mode not in supported_modes:
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="UNSUPPORTED_VOICE_MODE",
                    message=(
                        f"Unsupported voice mode {profile.mode!r} for speaker '{speaker}'; "
                        f"supported modes: {', '.join(sorted(supported_modes))}."
                    ),
                    speaker=speaker,
                )
            )
        if (
            profile.preset is not None
            and known_presets is not None
            and profile.preset not in known_presets
        ):
            available = ", ".join(sorted(known_presets)) if known_presets else "(none)"
            issues.append(
                ValidationIssue(
                    severity="error",
                    code="UNKNOWN_PRESET",
                    message=(
                        f"Unknown voice preset {profile.preset!r} for speaker '{speaker}'. "
                        f"Available presets: {available}."
                    ),
                    speaker=speaker,
                )
            )
        if profile.instruct is not None and instruct_validator is not None:
            try:
                instruct_validator(profile.instruct)
            except VoiceValidationError as exc:
                issues.append(
                    ValidationIssue(
                        severity="error",
                        code="INVALID_INSTRUCT",
                        message=str(exc),
                        speaker=speaker,
                    )
                )

    for turn in turns:
        turn_line = turn.line_no if turn.line_no > 0 else None
        spans = BRACKET_SPAN_RE.findall(turn.text)
        has_nonverbal = False

        for span in spans:
            if span in NONVERBAL_TAGS:
                has_nonverbal = True
            elif is_valid_cmu_bracket(span):
                continue
            else:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="UNKNOWN_BRACKET_TAG",
                        message=(
                            f"Unrecognized bracket tag {span!r}; expected one of the 13 "
                            "OmniVoice non-verbal tags (e.g. [laughter], [sigh]) or valid "
                            "CMU ARPAbet phonemes (e.g. [B EY1 S])."
                        ),
                        line=turn_line,
                        speaker=turn.speaker,
                    )
                )

        plain_text = BRACKET_SPAN_RE.sub(" ", turn.text).strip()
        if "[" in plain_text or "]" in plain_text:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="UNKNOWN_BRACKET_TAG",
                    message=(
                        "Unmatched or nested bracket syntax in turn; brackets must be "
                        "non-nested OmniVoice non-verbal tags (e.g. [laughter], [sigh]) "
                        "or valid CMU ARPAbet phonemes (e.g. [B EY1 S])."
                    ),
                    line=turn_line,
                    speaker=turn.speaker,
                )
            )
        cjk_count = len(CJK_RE.findall(plain_text))
        non_ws_count = sum(1 for ch in plain_text if not ch.isspace())
        is_cjk = non_ws_count > 0 and (cjk_count / non_ws_count) >= 0.30
        word_count = sum(1 for tok in plain_text.split() if any(ch.isalnum() for ch in tok))

        if has_nonverbal:
            is_short = (cjk_count < 16) if is_cjk else (word_count < 8)
            if is_short:
                issues.append(
                    ValidationIssue(
                        severity="warning",
                        code="NONVERBAL_SHORT_TURN",
                        message=(
                            "Non-verbal tag in a short utterance (<8 words / <16 CJK chars) "
                            "can trigger an OmniVoice low-frequency drone artifact; add more "
                            "surrounding speech."
                        ),
                        line=turn_line,
                        speaker=turn.speaker,
                    )
                )

        leading_text = turn.text.lstrip()
        leading_match = BRACKET_SPAN_RE.match(leading_text)
        if leading_match is not None and is_valid_cmu_bracket(leading_match.group(0)):
            speaker_profile = merged_voices.get(turn.speaker)
            lock_voice = speaker_profile.lock_voice if speaker_profile is not None else True
            severity: Literal["warning", "info"] = "info" if lock_voice else "warning"
            detail = (
                "Automatic Anchor-and-Clone voice locking mitigates k2-fsa/OmniVoice#310."
                if lock_voice
                else "With lock_voice=False, a leading CMU bracket can drop its first phoneme "
                "(k2-fsa/OmniVoice#310)."
            )
            issues.append(
                ValidationIssue(
                    severity=severity,
                    code="LEADING_CMU_BRACKET",
                    message=f"Turn begins with CMU phoneme bracket {leading_match.group(0)!r}. {detail}",
                    line=turn_line,
                    speaker=turn.speaker,
                )
            )

        is_long = (cjk_count > 65) if is_cjk else (word_count > 35)
        if is_long and SENTENCE_OR_CLAUSE_PUNCT_RE.search(plain_text) is None:
            issues.append(
                ValidationIssue(
                    severity="warning",
                    code="LONG_UNPUNCTUATED_TURN",
                    message=(
                        "Long turn (>35 words / >65 CJK chars) has no sentence or clause "
                        "punctuation; automatic word-boundary chunking will be applied."
                    ),
                    line=turn_line,
                    speaker=turn.speaker,
                )
            )

    valid = not any(issue.severity == "error" for issue in issues)
    return ValidationReport(
        valid=valid,
        issues=tuple(issues),
        speakers=script.speakers,
        turn_count=len(turns),
        chapter_count=len(chapters),
    )


def _voice_profile_to_dict(profile: VoiceProfile) -> dict[str, Any]:
    return {
        "mode": profile.mode,
        "instruct": profile.instruct,
        "ref_audio": str(profile.ref_audio) if profile.ref_audio is not None else None,
        "ref_text": profile.ref_text,
        "profile_path": str(profile.profile_path) if profile.profile_path is not None else None,
        "preset": profile.preset,
        "voice_id": profile.voice_id,
        "provider_options": dict(profile.provider_options),
        "language": profile.language,
        "speed": profile.speed,
        "seed": profile.seed,
        "lock_voice": profile.lock_voice,
        "denoise": profile.denoise,
    }


def _item_to_dict(item: ScriptItem) -> dict[str, Any]:
    if isinstance(item, ChapterItem):
        return {
            "type": "chapter",
            "title": item.title,
            "line_no": item.line_no,
        }
    if isinstance(item, ScriptTurn):
        return {
            "type": "turn",
            "speaker": item.speaker,
            "text": item.text,
            "speed": item.speed,
            "language": item.language,
            "seed": item.seed,
            "line_no": item.line_no,
        }
    if isinstance(item, PauseItem):
        return {
            "type": "pause",
            "duration_s": item.duration_s,
            "line_no": item.line_no,
        }
    return {
        "type": "sfx",
        "path": str(item.path),
        "gain_db": item.gain_db,
        "mode": item.mode,
        "line_no": item.line_no,
    }


def script_to_dict(script: ParsedScript) -> dict[str, Any]:
    """Serialize a ParsedScript into a lossless JSON-compatible dictionary."""
    meta = script.metadata
    return {
        "metadata": {
            "title": meta.title,
            "show": meta.show,
            "author": meta.author,
            "description": meta.description,
            "language": meta.language,
            "date": meta.date,
            "intro_music": str(meta.intro_music) if meta.intro_music is not None else None,
            "outro_music": str(meta.outro_music) if meta.outro_music is not None else None,
            "background_music": (
                str(meta.background_music) if meta.background_music is not None else None
            ),
            "target_lufs": meta.target_lufs,
            "speed": meta.speed,
            "pause_scale": meta.pause_scale,
            "denoise": meta.denoise,
            "pronunciations": dict(meta.pronunciations),
        },
        "voices": {
            speaker: _voice_profile_to_dict(profile) for speaker, profile in script.voices.items()
        },
        "items": [_item_to_dict(item) for item in script.items],
    }


def export_script_json(script: ParsedScript, output_path: Path | None = None) -> str:
    """Serialize a ParsedScript to lossless UTF-8 JSON and optionally write it to disk."""
    payload = json.dumps(script_to_dict(script), indent=2, ensure_ascii=False) + "\n"
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(payload, encoding="utf-8")
    return payload


__all__ = [
    "BRACKET_SPAN_RE",
    "CJK_RE",
    "COMMENT_RE",
    "HEADER_KEY_MAP",
    "HEADER_LINE_RE",
    "LEGACY_SEGMENT_RE",
    "MAX_SPEAKER_NAME_LEN",
    "NONVERBAL_TAGS",
    "PAUSE_VALUE_RE",
    "SENTENCE_OR_CLAUSE_PUNCT_RE",
    "SPEAKER_RE",
    "ScriptParser",
    "export_script_json",
    "is_valid_cmu_bracket",
    "parse_script",
    "script_to_dict",
    "validate_script",
]
