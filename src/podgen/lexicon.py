"""Pronunciation lexicon loading, normalization, merging, and single-pass application."""

from __future__ import annotations

import json
import re
from collections.abc import Mapping, Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any

import yaml

from podgen.exceptions import ConfigurationError

_SUPPORTED_LEXICON_EXTENSIONS: frozenset[str] = frozenset({".yaml", ".yml", ".json"})
_WORD_CHAR_RE = re.compile(r"\w")


def _validate_lexicon_pair(raw_term: Any, raw_replacement: Any) -> tuple[str, str]:
    """Validate and normalize a single ``(term, replacement)`` lexicon entry."""
    if not isinstance(raw_term, str):
        raise ConfigurationError(
            f"Pronunciation lexicon key must be a string, got {type(raw_term).__name__} ({raw_term!r})."
        )
    if "\x00" in raw_term:
        raise ConfigurationError(f"Pronunciation lexicon key contains a NUL byte: {raw_term!r}.")
    term = raw_term.strip()
    if not term:
        raise ConfigurationError("Pronunciation lexicon key must be a non-empty string.")
    if "[" in term or "]" in term:
        raise ConfigurationError(
            f"Pronunciation lexicon key must not contain '[' or ']': {term!r}."
        )

    if not isinstance(raw_replacement, str):
        raise ConfigurationError(
            f"Pronunciation lexicon value for {term!r} must be a string, "
            f"got {type(raw_replacement).__name__} ({raw_replacement!r})."
        )
    if "\x00" in raw_replacement:
        raise ConfigurationError(
            f"Pronunciation lexicon value for {term!r} contains a NUL byte: {raw_replacement!r}."
        )
    replacement = raw_replacement.strip()
    if not replacement:
        raise ConfigurationError(
            f"Pronunciation lexicon value for {term!r} must be a non-empty string."
        )

    return term, replacement


def normalize_lexicon(
    raw: Mapping[str, Any] | Sequence[tuple[str, str]] | None,
) -> dict[str, str]:
    """Validate and normalize pronunciation ``term -> replacement`` entries.

    Accepts a mapping, a sequence of ``(term, replacement)`` pairs, or ``None``.
    Preserves insertion order while stripping leading/trailing whitespace and
    rejecting invalid keys (non-string, empty, NUL bytes, or brackets ``[``/``]``)
    and invalid values (non-string, empty, or NUL bytes) with :class:`ConfigurationError`.
    """
    if raw is None:
        return {}

    pairs: list[tuple[Any, Any]] = []
    if isinstance(raw, Mapping):
        pairs.extend(raw.items())
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        for idx, entry in enumerate(raw):
            if not isinstance(entry, (tuple, list)) or len(entry) != 2:
                raise ConfigurationError(
                    f"Pronunciation lexicon entry at index {idx} must be a (term, replacement) "
                    f"pair, got {entry!r}."
                )
            pairs.append((entry[0], entry[1]))
    else:
        raise ConfigurationError(
            "Pronunciation lexicon must be a mapping or sequence of (term, replacement) pairs, "
            f"got {type(raw).__name__}."
        )

    normalized: dict[str, str] = {}
    for raw_term, raw_replacement in pairs:
        term, replacement = _validate_lexicon_pair(raw_term, raw_replacement)
        normalized[term] = replacement
    return normalized


def load_lexicon_file(path: Path | str) -> dict[str, str]:
    """Load a ``.yaml``, ``.yml``, or ``.json`` pronunciation lexicon file (UTF-8-SIG).

    Supports both flat ``{term: replacement}`` mappings and an optional top-level
    ``{"pronunciations": {term: replacement}}`` wrapper. Empty YAML files return ``{}``.
    Raises :class:`ConfigurationError` on missing files, unsupported extensions,
    decode/parse failures, or invalid lexicon structure.
    """
    file_path = Path(path)
    try:
        resolved = file_path.resolve()
        is_file = file_path.is_file()
    except (OSError, ValueError) as exc:
        raise ConfigurationError(f"Invalid lexicon file path {file_path!r}: {exc}") from exc

    if not is_file:
        raise ConfigurationError(f"Lexicon file not found: {resolved}")

    suffix = file_path.suffix.lower()
    if suffix not in _SUPPORTED_LEXICON_EXTENSIONS:
        raise ConfigurationError(
            f"Unsupported lexicon file format {file_path.suffix!r}; expected .yaml, .yml, or .json."
        )

    try:
        raw_text = file_path.read_text(encoding="utf-8-sig")
    except (UnicodeDecodeError, OSError) as exc:
        raise ConfigurationError(
            f"Failed to read lexicon file {file_path} as UTF-8: {exc}"
        ) from exc

    loaded: Any
    if suffix in {".yaml", ".yml"}:
        try:
            loaded = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ConfigurationError(
                f"Failed to parse YAML lexicon file {file_path}: {exc}"
            ) from exc
        if loaded is None:
            return {}
    else:
        try:
            loaded = json.loads(raw_text)
        except json.JSONDecodeError as exc:
            raise ConfigurationError(
                f"Failed to parse JSON lexicon file {file_path}: {exc}"
            ) from exc

    if not isinstance(loaded, Mapping):
        raise ConfigurationError(
            f"Lexicon file {file_path} must contain a mapping of terms to pronunciations, "
            f"got {type(loaded).__name__}."
        )

    # Support optional top-level {"pronunciations": {term: replacement}} wrapper.
    mapping: Mapping[str, Any] = loaded
    if set(loaded.keys()) == {"pronunciations"} and isinstance(loaded["pronunciations"], Mapping):
        mapping = loaded["pronunciations"]

    return normalize_lexicon(mapping)


def merge_lexicons(
    *lexicons: Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> dict[str, str]:
    """Merge multiple pronunciation lexicons in order (later entries override earlier ones)."""
    merged: dict[str, str] = {}
    for lexicon in lexicons:
        if lexicon is None:
            continue
        merged.update(normalize_lexicon(lexicon))
    return merged


@lru_cache(maxsize=64)
def _compile_lexicon_pattern(sorted_terms: tuple[str, ...]) -> re.Pattern[str]:
    """Compile a single-pass alternation regex for lexicon terms sorted longest-first."""
    branches: list[str] = []
    for term in sorted_terms:
        prefix = r"(?<!\w)" if _WORD_CHAR_RE.fullmatch(term[0]) is not None else ""
        suffix = r"(?!\w)" if _WORD_CHAR_RE.fullmatch(term[-1]) is not None else ""
        branches.append(f"{prefix}{re.escape(term)}{suffix}")
    return re.compile("|".join(branches))


def apply_lexicon(
    text: str,
    lexicon: Mapping[str, str] | Sequence[tuple[str, str]] | None,
) -> str:
    """Apply pronunciation lexicon replacements to ``text`` in a single non-recursive pass.

    Existing ``[...]`` bracket spans (such as CMU ARPAbet overrides ``[B EY1 S]`` or
    OmniVoice inline tags ``[laughter]``) are strictly preserved untouched.
    Matching is case-sensitive and longest-match-first with word-character lookaround
    boundaries only on edges that start or end with a word character (``\\w``).
    """
    if not isinstance(text, str):
        raise ConfigurationError(f"apply_lexicon expected a string, got {type(text).__name__}.")
    if not text or not lexicon:
        return text

    normalized = normalize_lexicon(lexicon)
    if not normalized:
        return text

    sorted_terms = tuple(sorted(normalized, key=len, reverse=True))
    pattern = _compile_lexicon_pattern(sorted_terms)

    def _replace(match: re.Match[str]) -> str:
        return normalized[match.group(0)]

    # Import lazily to avoid any circular import if podgen.parser or podgen.models
    # imports podgen.lexicon at module load time.
    from podgen.parser import BRACKET_SPAN_RE

    if BRACKET_SPAN_RE.search(text) is None:
        return pattern.sub(_replace, text)

    parts: list[str] = []
    last_end = 0
    for span_match in BRACKET_SPAN_RE.finditer(text):
        if span_match.start() > last_end:
            parts.append(pattern.sub(_replace, text[last_end : span_match.start()]))
        parts.append(span_match.group(0))
        last_end = span_match.end()
    if last_end < len(text):
        parts.append(pattern.sub(_replace, text[last_end:]))
    return "".join(parts)


__all__ = [
    "apply_lexicon",
    "load_lexicon_file",
    "merge_lexicons",
    "normalize_lexicon",
]
