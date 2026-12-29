"""Timed transcript formatters (WebVTT, SubRip SRT, Podcasting 2.0 JSON, Markdown) and show notes."""

from __future__ import annotations

import contextlib
import json
import math
import os
import re
import textwrap
import uuid
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from podgen.exceptions import ConfigurationError
from podgen.models import ChapterMarker, EpisodeMetadata, TurnTiming
from podgen.parser import BRACKET_SPAN_RE, NONVERBAL_TAGS

SUPPORTED_TRANSCRIPT_FORMATS: frozenset[str] = frozenset({"vtt", "srt", "json", "md"})

_CLOSING_PUNCT_PREFIX_RE = re.compile(r"^[,.;:!?](?:$|\s|[\"\'\u2019\u201d)\]])")

_FORMAT_SUFFIXES: dict[str, str] = {
    "vtt": ".vtt",
    "srt": ".srt",
    "json": ".transcript.json",
    "md": ".transcript.md",
}


def normalize_transcript_formats(formats: Sequence[str] | str) -> tuple[str, ...]:
    """Normalize and validate requested transcript formats (comma-separated or sequence)."""
    raw_entries: Sequence[str]
    if isinstance(formats, str):
        raw_entries = (formats,)
    elif isinstance(formats, Sequence):
        raw_entries = formats
    else:
        raise ConfigurationError(
            f"Transcript formats must be a sequence of strings, got {type(formats).__name__}."
        )

    if not raw_entries:
        return ()

    normalized: list[str] = []
    seen: set[str] = set()
    for entry in raw_entries:
        if not isinstance(entry, str):
            raise ConfigurationError(
                f"Transcript format must be a string, got {type(entry).__name__}."
            )
        if not entry.strip():
            raise ConfigurationError(
                "Transcript format cannot be empty; expected one of "
                f"{sorted(SUPPORTED_TRANSCRIPT_FORMATS)}."
            )
        for token in entry.split(","):
            fmt = token.strip().lower()
            if not fmt:
                raise ConfigurationError(
                    f"Empty transcript format in {entry!r}; expected one of "
                    f"{sorted(SUPPORTED_TRANSCRIPT_FORMATS)}."
                )
            if fmt not in SUPPORTED_TRANSCRIPT_FORMATS:
                raise ConfigurationError(
                    f"Unsupported transcript format {fmt!r}; expected one of "
                    f"{sorted(SUPPORTED_TRANSCRIPT_FORMATS)}."
                )
            if fmt not in seen:
                seen.add(fmt)
                normalized.append(fmt)

    return tuple(normalized)


def clean_transcript_text(text: str, *, keep_nonverbal: bool = False) -> str:
    """Strip inline pronunciation/unknown bracket spans and normalize whitespace.

    Valid OmniVoice non-verbal tags (``NONVERBAL_TAGS``) are preserved only when
    ``keep_nonverbal=True``.
    """
    if not isinstance(text, str):
        raise ConfigurationError(
            f"clean_transcript_text expected a string, got {type(text).__name__}."
        )
    if not text.strip():
        return ""
    if not BRACKET_SPAN_RE.search(text):
        return " ".join(text.split())

    # Build a sequence of (is_stripped_gap, text_chunk) tokens so adjacent stripped tags
    # and trailing punctuation spacing are handled cleanly without sentinel characters.
    segments: list[tuple[bool, str]] = []
    last_end = 0
    for match in BRACKET_SPAN_RE.finditer(text):
        if match.start() > last_end:
            segments.append((False, text[last_end : match.start()]))
        span = match.group(0)
        if keep_nonverbal and span in NONVERBAL_TAGS:
            segments.append((False, span))
        else:
            segments.append((True, ""))
        last_end = match.end()
    if last_end < len(text):
        segments.append((False, text[last_end:]))

    # Collapse consecutive stripped markers separated only by whitespace into one marker.
    collapsed: list[tuple[bool, str]] = []
    for is_gap, chunk in segments:
        if is_gap:
            if collapsed and collapsed[-1][0]:
                continue
            if (
                len(collapsed) >= 2
                and collapsed[-2][0]
                and not collapsed[-1][0]
                and not collapsed[-1][1].strip()
            ):
                collapsed.pop()
                continue
            collapsed.append((True, ""))
        else:
            collapsed.append((False, chunk))

    out_parts: list[str] = []
    for idx, (is_gap, chunk) in enumerate(collapsed):
        if not is_gap:
            out_parts.append(chunk)
            continue

        next_text = collapsed[idx + 1][1] if idx + 1 < len(collapsed) else ""
        if next_text and _CLOSING_PUNCT_PREFIX_RE.match(next_text):
            if out_parts:
                out_parts[-1] = out_parts[-1].rstrip()
        else:
            out_parts.append(" ")

    return " ".join("".join(out_parts).split())


def _seconds_to_ms(seconds: float) -> int:
    return max(0, round(float(seconds) * 1000.0))


def _format_vtt_ts(total_ms: int) -> str:
    ms_clamped = max(0, total_ms)
    hours, rem = divmod(ms_clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}.{ms:03d}"


def _format_srt_ts(total_ms: int) -> str:
    ms_clamped = max(0, total_ms)
    hours, rem = divmod(ms_clamped, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1_000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


def _format_mmss(seconds: float, *, force_hours: bool = False) -> str:
    total_s = max(0, math.floor(float(seconds) + 1e-6))
    hours, rem = divmod(total_s, 3600)
    minutes, secs = divmod(rem, 60)
    if force_hours or hours > 0:
        return f"{hours:02d}:{minutes:02d}:{secs:02d}"
    return f"{minutes:02d}:{secs:02d}"


def _escape_vtt_text(value: str) -> str:
    return value.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def _wrap_srt_lines(text: str, *, max_line_chars: int) -> list[str]:
    lines = textwrap.wrap(
        text,
        width=max_line_chars,
        break_long_words=True,
        break_on_hyphens=False,
        drop_whitespace=True,
        replace_whitespace=True,
    )
    return [line for line in lines if line]


def format_vtt(
    turns: Sequence[TurnTiming],
    *,
    keep_nonverbal: bool = False,
) -> str:
    """Render timed turns as a valid WebVTT document with ``<v Speaker>`` voice spans."""
    cues: list[str] = []
    for turn in turns:
        cleaned = clean_transcript_text(turn.text, keep_nonverbal=keep_nonverbal)
        if not cleaned:
            continue
        start_ms = _seconds_to_ms(turn.start_s)
        end_ms = max(start_ms, _seconds_to_ms(turn.end_s))
        speaker = _escape_vtt_text(" ".join(turn.speaker.split()))
        body = _escape_vtt_text(cleaned)
        cues.append(f"{_format_vtt_ts(start_ms)} --> {_format_vtt_ts(end_ms)}\n<v {speaker}>{body}")

    if not cues:
        return "WEBVTT\n\n"
    return "WEBVTT\n\n" + "\n\n".join(cues) + "\n"


def format_srt(
    turns: Sequence[TurnTiming],
    *,
    max_line_chars: int = 42,
    max_lines: int = 2,
    keep_nonverbal: bool = False,
) -> str:
    """Render timed turns as a valid SubRip (SRT) document.

    Long turns are wrapped to ``<= max_line_chars`` per line and split proportionally
    by character count across sub-cues so every cue fits within ``<= max_lines`` with
    strictly monotonic timestamps.
    """
    if (
        isinstance(max_line_chars, bool)
        or not isinstance(max_line_chars, int)
        or max_line_chars < 1
    ):
        raise ConfigurationError(
            f"format_srt 'max_line_chars' must be a positive integer, got {max_line_chars!r}."
        )
    if isinstance(max_lines, bool) or not isinstance(max_lines, int) or max_lines < 1:
        raise ConfigurationError(
            f"format_srt 'max_lines' must be a positive integer, got {max_lines!r}."
        )

    cues: list[str] = []
    cue_number = 1
    prev_end_ms = 0

    for turn in turns:
        cleaned = clean_transcript_text(turn.text, keep_nonverbal=keep_nonverbal)
        if not cleaned:
            continue

        speaker = " ".join(turn.speaker.split())
        full_text = f"{speaker}: {cleaned}"
        wrapped_lines = _wrap_srt_lines(full_text, max_line_chars=max_line_chars)
        if not wrapped_lines:
            continue

        chunks: list[list[str]] = [
            wrapped_lines[i : i + max_lines] for i in range(0, len(wrapped_lines), max_lines)
        ]
        num_chunks = len(chunks)

        start_ms = max(prev_end_ms, _seconds_to_ms(turn.start_s))
        end_ms = max(start_ms, _seconds_to_ms(turn.end_s))
        dur_ms = end_ms - start_ms

        if num_chunks == 1:
            boundaries = [start_ms, end_ms]
        else:
            weights = [max(1, sum(len(line) for line in ch)) for ch in chunks]
            total_weight = sum(weights)
            boundaries = [start_ms]
            cum_weight = 0
            for idx in range(num_chunks - 1):
                cum_weight += weights[idx]
                raw_b = start_ms + round(dur_ms * (cum_weight / total_weight))
                if dur_ms >= num_chunks:
                    min_b = boundaries[-1] + 1
                    max_b = end_ms - (num_chunks - 1 - idx)
                    bounded = max(min_b, min(max_b, raw_b))
                else:
                    bounded = max(boundaries[-1], min(end_ms, raw_b))
                boundaries.append(bounded)
            boundaries.append(end_ms)

        for idx, chunk_lines in enumerate(chunks):
            c_start = boundaries[idx]
            c_end = boundaries[idx + 1]
            cues.append(
                f"{cue_number}\n"
                f"{_format_srt_ts(c_start)} --> {_format_srt_ts(c_end)}\n" + "\n".join(chunk_lines)
            )
            cue_number += 1

        prev_end_ms = end_ms

    if not cues:
        return ""
    return "\n\n".join(cues) + "\n"


def format_podcasting2_json(
    turns: Sequence[TurnTiming],
    *,
    chapters: Sequence[ChapterMarker] = (),
    metadata: EpisodeMetadata | None = None,
    keep_nonverbal: bool = False,
) -> str:
    """Render timed turns as a Podcasting 2.0 JSON transcript (``version: "1.0.0"``)."""
    segments: list[dict[str, Any]] = []
    for turn in turns:
        body = clean_transcript_text(turn.text, keep_nonverbal=keep_nonverbal)
        if not body:
            continue
        segments.append(
            {
                "speaker": turn.speaker,
                "startTime": round(float(turn.start_s), 3),
                "endTime": round(float(turn.end_s), 3),
                "body": body,
            }
        )

    payload: dict[str, Any] = {
        "version": "1.0.0",
        "segments": segments,
    }
    if metadata is not None:
        meta_dict: dict[str, str] = {}
        if metadata.title:
            meta_dict["title"] = metadata.title
        if metadata.show:
            meta_dict["show"] = metadata.show
        if metadata.author:
            meta_dict["author"] = metadata.author
        if metadata.language:
            meta_dict["language"] = metadata.language
        if metadata.date:
            meta_dict["date"] = metadata.date
        if meta_dict:
            payload["metadata"] = meta_dict

    if chapters:
        payload["chapters"] = [
            {
                "index": ch.index,
                "title": ch.title,
                "startTime": round(float(ch.start_s), 3),
                "endTime": round(float(ch.end_s), 3),
            }
            for ch in chapters
        ]

    return json.dumps(payload, indent=2, ensure_ascii=False) + "\n"


def format_markdown_transcript(
    turns: Sequence[TurnTiming],
    *,
    chapters: Sequence[ChapterMarker] = (),
    metadata: EpisodeMetadata | None = None,
    keep_nonverbal: bool = False,
) -> str:
    """Render timed turns as a readable Markdown transcript with chapter headings."""
    blocks: list[str] = []

    title = metadata.title if (metadata is not None and metadata.title) else "Transcript"
    blocks.append(f"# {title}")

    if metadata is not None:
        meta_lines: list[str] = []
        if metadata.show:
            meta_lines.append(f"- **Show:** {metadata.show}")
        if metadata.author:
            meta_lines.append(f"- **Author:** {metadata.author}")
        if metadata.date:
            meta_lines.append(f"- **Date:** {metadata.date}")
        if meta_lines:
            blocks.append("\n".join(meta_lines))

    max_ts = max(
        [
            *(float(t.end_s) for t in turns),
            *(float(ch.end_s) for ch in chapters),
            *(float(ch.start_s) for ch in chapters),
        ],
        default=0.0,
    )
    force_hours = max_ts >= 3600.0

    ordered_chapters = sorted(chapters, key=lambda c: (float(c.start_s), c.index))
    ch_cursor = 0

    for turn in turns:
        cleaned = clean_transcript_text(turn.text, keep_nonverbal=keep_nonverbal)
        if not cleaned:
            continue
        while ch_cursor < len(ordered_chapters) and (
            float(ordered_chapters[ch_cursor].start_s) <= float(turn.start_s) + 1e-6
        ):
            blocks.append(f"## {ordered_chapters[ch_cursor].title}")
            ch_cursor += 1
        ts = _format_mmss(turn.start_s, force_hours=force_hours)
        blocks.append(f"**[{ts}] {turn.speaker}:** {cleaned}")

    while ch_cursor < len(ordered_chapters):
        blocks.append(f"## {ordered_chapters[ch_cursor].title}")
        ch_cursor += 1

    return "\n\n".join(blocks) + "\n"


def format_show_notes(
    metadata: EpisodeMetadata | None,
    *,
    chapters: Sequence[ChapterMarker] = (),
    turns: Sequence[TurnTiming] = (),
    duration_s: float = 0.0,
    include_ai_disclosure: bool = True,
) -> str:
    """Render episode show notes Markdown with metadata, cast list, chapters, and disclosure."""
    if isinstance(duration_s, bool) or not isinstance(duration_s, (int, float)):
        raise ConfigurationError(
            f"format_show_notes 'duration_s' must be a finite non-negative number, got {duration_s!r}."
        )
    if not math.isfinite(float(duration_s)) or float(duration_s) < 0.0:
        raise ConfigurationError(
            f"format_show_notes 'duration_s' must be a finite non-negative number, got {duration_s!r}."
        )

    eff_duration = float(duration_s)
    if eff_duration <= 0.0 and turns:
        eff_duration = max(float(t.end_s) for t in turns)

    max_ts = max(
        [
            eff_duration,
            *(float(ch.start_s) for ch in chapters),
            *(float(ch.end_s) for ch in chapters),
            *(float(t.end_s) for t in turns),
        ],
        default=0.0,
    )
    force_hours = max_ts >= 3600.0

    blocks: list[str] = []

    title = metadata.title if (metadata is not None and metadata.title) else "Episode Show Notes"
    blocks.append(f"# {title}")

    meta_lines: list[str] = []
    if metadata is not None:
        if metadata.show:
            meta_lines.append(f"- **Show:** {metadata.show}")
        if metadata.author:
            meta_lines.append(f"- **Author:** {metadata.author}")
        if metadata.date:
            meta_lines.append(f"- **Date:** {metadata.date}")
    if eff_duration > 0.0:
        meta_lines.append(f"- **Duration:** {_format_mmss(eff_duration, force_hours=force_hours)}")
    if meta_lines:
        blocks.append("\n".join(meta_lines))

    if metadata is not None and metadata.description:
        blocks.append(metadata.description.strip())

    speakers = list(dict.fromkeys(turn.speaker for turn in turns))
    if speakers:
        cast_lines = ["## Cast", "", *(f"- {spk}" for spk in speakers)]
        blocks.append("\n".join(cast_lines))

    if chapters:
        ordered_chapters = sorted(chapters, key=lambda c: (float(c.start_s), c.index))
        chapter_lines = [
            "## Chapters",
            "",
            *(
                f"- {_format_mmss(ch.start_s, force_hours=force_hours)} - {ch.title}"
                for ch in ordered_chapters
            ),
        ]
        blocks.append("\n".join(chapter_lines))

    if include_ai_disclosure:
        blocks.append(
            "---\n\n*Disclosure: Voices in this episode were generated using AI text-to-speech synthesis.*"
        )

    return "\n\n".join(blocks) + "\n"


def _atomic_write_text(path: Path | str, content: str) -> Path:
    out = Path(path)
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


def export_transcripts(
    turns: Sequence[TurnTiming],
    output_audio_path: Path | str,
    formats: Sequence[str] | str,
    *,
    chapters: Sequence[ChapterMarker] = (),
    metadata: EpisodeMetadata | None = None,
    keep_nonverbal: bool = False,
) -> dict[str, Path]:
    """Atomically write requested transcript formats alongside ``output_audio_path``."""
    norm_formats = normalize_transcript_formats(formats)
    if not norm_formats:
        return {}

    audio_path = Path(output_audio_path)
    stem = audio_path.stem
    parent = audio_path.parent

    rendered: dict[str, tuple[Path, str]] = {}
    for fmt in norm_formats:
        target = parent / f"{stem}{_FORMAT_SUFFIXES[fmt]}"
        if fmt == "vtt":
            content = format_vtt(turns, keep_nonverbal=keep_nonverbal)
        elif fmt == "srt":
            content = format_srt(turns, keep_nonverbal=keep_nonverbal)
        elif fmt == "json":
            content = format_podcasting2_json(
                turns,
                chapters=chapters,
                metadata=metadata,
                keep_nonverbal=keep_nonverbal,
            )
        else:
            content = format_markdown_transcript(
                turns,
                chapters=chapters,
                metadata=metadata,
                keep_nonverbal=keep_nonverbal,
            )
        rendered[fmt] = (target, content)

    exported: dict[str, Path] = {}
    for fmt, (target, content) in rendered.items():
        exported[fmt] = _atomic_write_text(target, content)
    return exported


def export_show_notes(
    metadata: EpisodeMetadata | None,
    output_path: Path | str,
    *,
    chapters: Sequence[ChapterMarker] = (),
    turns: Sequence[TurnTiming] = (),
    duration_s: float = 0.0,
    include_ai_disclosure: bool = True,
) -> Path:
    """Atomically write episode show notes Markdown to ``output_path``."""
    content = format_show_notes(
        metadata,
        chapters=chapters,
        turns=turns,
        duration_s=duration_s,
        include_ai_disclosure=include_ai_disclosure,
    )
    return _atomic_write_text(output_path, content)


__all__ = [
    "SUPPORTED_TRANSCRIPT_FORMATS",
    "clean_transcript_text",
    "export_show_notes",
    "export_transcripts",
    "format_markdown_transcript",
    "format_podcasting2_json",
    "format_show_notes",
    "format_srt",
    "format_vtt",
    "normalize_transcript_formats",
]
