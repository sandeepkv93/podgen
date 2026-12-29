"""Unit tests for TurnTiming, timed transcript formatters, show notes, and atomic exporters."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

import podgen
from podgen.exceptions import ConfigurationError
from podgen.models import ChapterMarker, EpisodeMetadata, TurnTiming
from podgen.transcripts import (
    SUPPORTED_TRANSCRIPT_FORMATS,
    clean_transcript_text,
    export_show_notes,
    export_transcripts,
    format_markdown_transcript,
    format_podcasting2_json,
    format_show_notes,
    format_srt,
    format_vtt,
    normalize_transcript_formats,
)


class TestTurnTimingModel:
    def test_valid_turn_timing_and_to_dict(self) -> None:
        timing = TurnTiming(
            turn_index=2,
            line_no=14,
            speaker="Alex",
            text="Hello podcast world.",
            start_s=1.5,
            end_s=3.25,
            start_frame=36000,
            end_frame=78000,
        )
        assert timing.to_dict() == {
            "turn_index": 2,
            "line_no": 14,
            "speaker": "Alex",
            "text": "Hello podcast world.",
            "start_s": 1.5,
            "end_s": 3.25,
            "start_frame": 36000,
            "end_frame": 78000,
        }

    @pytest.mark.parametrize(
        "kwargs",
        [
            {"turn_index": -1},
            {"turn_index": True},
            {"line_no": -1},
            {"line_no": False},
            {"speaker": ""},
            {"speaker": "   "},
            {"start_s": -0.1},
            {"start_s": math.nan},
            {"start_s": math.inf},
            {"end_s": 0.5, "start_s": 1.0},
            {"end_s": math.nan},
            {"start_frame": -1},
            {"end_frame": 99, "start_frame": 100},
            {"start_frame": True},
        ],
    )
    def test_invalid_turn_timing_raises_configuration_error(
        self, kwargs: dict[str, object]
    ) -> None:
        base: dict[str, object] = {
            "turn_index": 0,
            "line_no": 1,
            "speaker": "Alex",
            "text": "Hello.",
            "start_s": 0.0,
            "end_s": 1.0,
            "start_frame": 0,
            "end_frame": 24000,
        }
        base.update(kwargs)
        with pytest.raises(ConfigurationError):
            TurnTiming(**base)  # type: ignore[arg-type]


class TestCleanTranscriptText:
    def test_strips_cmu_and_unknown_brackets_and_normalizes_whitespace(self) -> None:
        raw = "  We pronounce [B EY1 S] guitar [unknown note], right?  "
        assert clean_transcript_text(raw) == "We pronounce guitar, right?"

        assert clean_transcript_text("[B EY1 S] guitar") == "guitar"
        assert clean_transcript_text("Word[B EY1 S]next") == "Word next"
        assert clean_transcript_text("Check out .env [laughter] today.") == "Check out .env today."

    def test_nonverbal_tag_toggle(self) -> None:
        raw = "That was hilarious [laughter]! Wait [B EY1 S] [sigh] really?"
        assert (
            clean_transcript_text(raw, keep_nonverbal=False) == "That was hilarious! Wait really?"
        )
        assert (
            clean_transcript_text(raw, keep_nonverbal=True)
            == "That was hilarious [laughter]! Wait [sigh] really?"
        )

    def test_bracket_only_text_returns_empty(self) -> None:
        assert clean_transcript_text("[laughter]") == ""
        assert clean_transcript_text("[laughter]", keep_nonverbal=True) == "[laughter]"
        assert clean_transcript_text("[B EY1 S]", keep_nonverbal=True) == ""


class TestTranscriptFormatters:
    def test_format_vtt_structure_voice_spans_escaping_and_carry(self) -> None:
        turns = [
            TurnTiming(0, 1, "Alex", "Welcome [B EY1 S] to Q&A <live>!", 0.0, 2.345, 0, 56280),
            TurnTiming(1, 2, "Ben", "Great [laughter] to be here.", 59.9999, 3661.25, 1, 2),
            TurnTiming(2, 3, "Alex", "[laughter]", 3662.0, 3663.0, 3, 4),
        ]
        vtt = format_vtt(turns)
        assert vtt.startswith("WEBVTT\n\n")
        assert "00:00:00.000 --> 00:00:02.345\n<v Alex>Welcome to Q&amp;A &lt;live&gt;!" in vtt
        # Millisecond carry: 59.9999s rounds to 00:01:00.000 (never 00:00:60.000)
        assert "00:01:00.000 --> 01:01:01.250\n<v Ben>Great to be here." in vtt
        # Bracket-only turn omitted when keep_nonverbal=False
        assert "01:01:02.000" not in vtt

        vtt_nv = format_vtt(turns, keep_nonverbal=True)
        assert "<v Ben>Great [laughter] to be here." in vtt_nv
        assert "<v Alex>[laughter]" in vtt_nv

    def test_format_srt_wrapping_proportional_splitting_and_monotonic_timestamps(self) -> None:
        long_text = (
            "Welcome back everyone to a very long discussion about sample-accurate "
            "broadcast audio timelines, subtitle wrapping, and proportional cue durations "
            "across multiple caption blocks."
        )
        turns = [
            TurnTiming(0, 1, "Alex", long_text, 1.0, 11.0, 24000, 264000),
            TurnTiming(
                1, 2, "Ben", "Supercalifragilisticexpialidocious!", 11.8, 13.8, 283200, 331200
            ),
        ]
        srt = format_srt(turns, max_line_chars=36, max_lines=2)
        blocks = [b for b in srt.strip().split("\n\n") if b.strip()]
        assert len(blocks) >= 4

        def _parse_srt_ms(ts: str) -> int:
            hms, ms_s = ts.split(",")
            h, m, s = (int(part) for part in hms.split(":"))
            return ((h * 3600 + m * 60 + s) * 1000) + int(ms_s)

        prev_start = -1
        prev_end = 0
        alex_cues: list[tuple[int, int, int]] = []
        for expected_idx, block in enumerate(blocks, start=1):
            lines = block.splitlines()
            assert lines[0] == str(expected_idx)
            start_str, end_str = lines[1].split(" --> ")
            s_ms = _parse_srt_ms(start_str)
            e_ms = _parse_srt_ms(end_str)
            assert s_ms < e_ms
            assert s_ms > prev_start
            assert s_ms >= prev_end
            cue_text_lines = lines[2:]
            assert 1 <= len(cue_text_lines) <= 2
            assert all(len(line) <= 36 for line in cue_text_lines)
            if e_ms <= 11000:
                alex_cues.append((s_ms, e_ms, sum(len(line) for line in cue_text_lines)))
            prev_start = s_ms
            prev_end = e_ms

        assert alex_cues[0][0] == 1000
        assert alex_cues[-1][1] == 11000
        # Sub-cue durations are roughly proportional to their character counts.
        total_chars = sum(c for _, _, c in alex_cues)
        for s_ms, e_ms, chars in alex_cues:
            expected_ms = 10000.0 * (chars / total_chars)
            assert abs((e_ms - s_ms) - expected_ms) <= 50.0

        with pytest.raises(ConfigurationError):
            format_srt(turns, max_line_chars=0)
        with pytest.raises(ConfigurationError):
            format_srt(turns, max_lines=0)

    def test_format_podcasting2_json_schema(self) -> None:
        meta = EpisodeMetadata(
            title="Episode 42",
            show="PodGen Weekly",
            author="Jane Doe",
            date="2026-12-29",
        )
        chapters = (ChapterMarker(index=1, title="Intro", start_s=0.0, end_s=5.0),)
        turns = (
            TurnTiming(
                0, 1, "Alex", "Hello [B EY1 S] listeners [laughter]!", 0.25, 2.75, 6000, 66000
            ),
            TurnTiming(1, 2, "Ben", "Welcome aboard.", 3.55, 5.0, 85200, 120000),
        )
        raw = format_podcasting2_json(turns, chapters=chapters, metadata=meta)
        data = json.loads(raw)
        assert data["version"] == "1.0.0"
        assert len(data["segments"]) == 2
        assert data["segments"][0] == {
            "speaker": "Alex",
            "startTime": 0.25,
            "endTime": 2.75,
            "body": "Hello listeners!",
        }
        assert data["segments"][1] == {
            "speaker": "Ben",
            "startTime": 3.55,
            "endTime": 5.0,
            "body": "Welcome aboard.",
        }
        assert data["metadata"]["title"] == "Episode 42"
        assert data["chapters"][0]["title"] == "Intro"

    def test_format_markdown_transcript_inserts_chapters(self) -> None:
        meta = EpisodeMetadata(title="Audio Deep Dive", show="Sound Lab")
        chapters = (
            ChapterMarker(index=1, title="Warmup", start_s=0.0, end_s=10.0),
            ChapterMarker(index=2, title="Mastering", start_s=10.0, end_s=30.0),
        )
        turns = (
            TurnTiming(0, 1, "Alex", "Starting out.", 0.0, 4.0, 0, 96000),
            TurnTiming(1, 2, "Ben", "Now on loudness.", 10.0, 15.0, 240000, 360000),
        )
        md = format_markdown_transcript(turns, chapters=chapters, metadata=meta)
        assert "# Audio Deep Dive" in md
        assert "## Warmup" in md
        assert "**[00:00] Alex:** Starting out." in md
        assert "## Mastering" in md
        assert "**[00:10] Ben:** Now on loudness." in md
        assert md.index("## Warmup") < md.index("**[00:00] Alex:**")
        assert (
            md.index("**[00:00] Alex:**") < md.index("## Mastering") < md.index("**[00:10] Ben:**")
        )

    def test_format_show_notes_short_and_long_hours_and_disclosure(self) -> None:
        meta = EpisodeMetadata(
            title="Show Notes Test",
            show="PodGen FM",
            author="Host Team",
            date="2026-12-29",
            description="Covering transcripts and show notes.",
        )
        turns = (
            TurnTiming(0, 1, "Ben", "First line.", 0.0, 5.0, 0, 120000),
            TurnTiming(1, 2, "Alex", "Second line.", 6.0, 10.0, 144000, 240000),
            TurnTiming(2, 3, "Ben", "Third line.", 11.0, 15.0, 264000, 360000),
        )
        chapters_short = (
            ChapterMarker(index=1, title="Intro", start_s=0.0, end_s=65.0),
            ChapterMarker(index=2, title="Main Topic", start_s=65.0, end_s=180.0),
        )
        notes = format_show_notes(
            meta, chapters=chapters_short, turns=turns, duration_s=180.0, include_ai_disclosure=True
        )
        assert "# Show Notes Test" in notes
        assert "- **Show:** PodGen FM" in notes
        assert "- **Author:** Host Team" in notes
        assert "- **Date:** 2026-12-29" in notes
        assert "Covering transcripts and show notes." in notes
        # Cast in order of first appearance (Ben before Alex, deduplicated)
        assert "## Cast\n\n- Ben\n- Alex" in notes
        assert "- 00:00 - Intro" in notes
        assert "- 01:05 - Main Topic" in notes
        assert "AI text-to-speech" in notes

        # >= 3600s uses HH:MM:SS chapter timestamps and disclosure can be disabled
        chapters_long = (
            ChapterMarker(index=1, title="Start", start_s=0.0, end_s=3665.0),
            ChapterMarker(index=2, title="Hour Mark", start_s=3665.0, end_s=4200.0),
        )
        notes_long = format_show_notes(
            meta,
            chapters=chapters_long,
            turns=turns,
            duration_s=4200.0,
            include_ai_disclosure=False,
        )
        assert "- 00:00:00 - Start" in notes_long
        assert "- 01:01:05 - Hour Mark" in notes_long
        assert "AI text-to-speech" not in notes_long


class TestExportersAndPublicAPI:
    def test_export_transcripts_and_show_notes_atomic_writes(self, tmp_path: Path) -> None:
        audio_out = tmp_path / "episode_01.wav"
        turns = (
            TurnTiming(0, 1, "Alex", "Hello world.", 0.0, 2.0, 0, 48000),
            TurnTiming(1, 2, "Ben", "Goodbye world.", 2.8, 4.8, 67200, 115200),
        )
        meta = EpisodeMetadata(title="Episode 1")
        chapters = (ChapterMarker(index=1, title="Opening", start_s=0.0, end_s=4.8),)

        files = export_transcripts(
            turns,
            audio_out,
            ("VTT, srt", "json", "md", "vtt"),
            chapters=chapters,
            metadata=meta,
        )
        assert set(files.keys()) == SUPPORTED_TRANSCRIPT_FORMATS
        assert files["vtt"] == tmp_path / "episode_01.vtt"
        assert files["srt"] == tmp_path / "episode_01.srt"
        assert files["json"] == tmp_path / "episode_01.transcript.json"
        assert files["md"] == tmp_path / "episode_01.transcript.md"
        for p in files.values():
            assert p.is_file()
        assert not list(tmp_path.glob(".tmp_*"))

        notes_path = export_show_notes(
            meta,
            tmp_path / "notes" / "show_notes.md",
            chapters=chapters,
            turns=turns,
            duration_s=4.8,
        )
        assert notes_path.is_file()
        assert "# Episode 1" in notes_path.read_text(encoding="utf-8")

    def test_invalid_transcript_format_fails_before_writing_any_files(self, tmp_path: Path) -> None:
        audio_out = tmp_path / "bad.wav"
        turns = (TurnTiming(0, 1, "Alex", "Hello.", 0.0, 1.0, 0, 24000),)
        with pytest.raises(ConfigurationError, match="Unsupported transcript format"):
            export_transcripts(turns, audio_out, ("vtt", "pdf"))
        assert not (tmp_path / "bad.vtt").exists()

        with pytest.raises(ConfigurationError):
            normalize_transcript_formats("")
        with pytest.raises(ConfigurationError):
            normalize_transcript_formats("vtt,")

    def test_public_exports_present_on_podgen(self) -> None:
        for symbol in (
            "TurnTiming",
            "SUPPORTED_TRANSCRIPT_FORMATS",
            "clean_transcript_text",
            "export_transcripts",
            "export_show_notes",
            "format_vtt",
            "format_srt",
            "format_podcasting2_json",
            "format_markdown_transcript",
            "format_show_notes",
        ):
            assert hasattr(podgen, symbol), f"Missing export podgen.{symbol}"
