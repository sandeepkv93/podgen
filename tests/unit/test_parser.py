"""Unit tests for src/podgen/parser.py."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from podgen.exceptions import ScriptParseError, VoiceValidationError
from podgen.models import (
    ChapterItem,
    PauseItem,
    ScriptTurn,
    SfxItem,
    VoiceProfile,
)
from podgen.parser import (
    NONVERBAL_TAGS,
    ScriptParser,
    export_script_json,
    is_valid_cmu_bracket,
    parse_script,
    validate_script,
)
from tests.conftest import make_sine_wav


class TestPlainTextHeadersCommentsAndSpeakers:
    def test_headers_aliases_colon_in_title_and_author_in_body(
        self, tmp_path: Path, sample_wav_file: Path
    ) -> None:
        script_text = (
            "Episode Title: Building Systems: Part 1: Foundations\n"
            "Podcast: Tech Deep Dive\n"
            "# Comment inside header zone must NOT terminate header zone\n"
            "Host: Jane Doe\n"
            "Description: A thorough look at systems.\n"
            "Language: en\n"
            f"Intro Music: {sample_wav_file.name}\n"
            "Target LUFS: -16.5\n"
            "\n"
            "Alex: Welcome everyone!\n"
            "Author: Thanks Alex, excited to speak as a character named Author.\n"
        )
        script_file = tmp_path / "ep.txt"
        script_file.write_text(script_text, encoding="utf-8")

        parsed = parse_script(script_file)
        assert parsed.metadata.title == "Building Systems: Part 1: Foundations"
        assert parsed.metadata.show == "Tech Deep Dive"
        assert parsed.metadata.author == "Jane Doe"
        assert parsed.metadata.description == "A thorough look at systems."
        assert parsed.metadata.language == "en"
        assert parsed.metadata.intro_music == sample_wav_file.resolve()
        assert parsed.metadata.target_lufs == -16.5
        assert len(parsed.turns) == 2
        assert parsed.turns[0].speaker == "Alex"
        assert parsed.turns[1].speaker == "Author"
        assert parsed.turns[1].line_no == 11

    def test_comments_hash_and_double_hash_do_not_break_wrapped_turns(self) -> None:
        text = (
            "# Leading comment\n"
            "## Markdown-style heading treated as comment (zero ambiguity)\n"
            "Alex: First part of the sentence\n"
            "# Editorial note mid-turn\n"
            "second part continues cleanly.\n"
            "## Another comment between speakers\n"
            "Ben: Replies right after.\n"
        )
        parsed = ScriptParser().parse_text(text)
        assert len(parsed.chapters) == 0
        assert len(parsed.turns) == 2
        assert parsed.turns[0].text == "First part of the sentence second part continues cleanly."
        assert parsed.turns[0].line_no == 3
        assert parsed.turns[1].speaker == "Ben"
        assert parsed.turns[1].line_no == 7

    @pytest.mark.parametrize(
        "speaker",
        [
            "Alex",
            "Speaker1",
            "Speaker 2",
            "Dr. Jane Smith",
            "Mary-Jane",
            "Host_1",
            "O'Brien",
            "Café",
            "小明",
        ],
    )
    def test_tightened_unicode_speaker_regex_positive_cases(self, speaker: str) -> None:
        parsed = ScriptParser().parse_text(f"{speaker}: Hello there.\n")
        assert len(parsed.turns) == 1
        assert parsed.turns[0].speaker == speaker
        assert parsed.turns[0].text == "Hello there."

    def test_tightened_speaker_regex_rejects_prose_urls_times_and_over_32_chars(self) -> None:
        long_prefix = "A" * 33
        text = (
            "Alex: Starting my turn.\n"
            "Here is the key point: never trust unvalidated input.\n"
            "https://example.com/docs\n"
            "12:30 PM is when we ship.\n"
            f"{long_prefix}: still continuation prose because prefix exceeds 32 chars.\n"
            "  Note: indented line with short colon stays attached.\n"
            "  @mention: indented line starting with @ stays attached.\n"
        )
        parsed = ScriptParser().parse_text(text)
        assert len(parsed.turns) == 1
        assert parsed.turns[0].speaker == "Alex"
        assert "Here is the key point: never trust unvalidated input." in parsed.turns[0].text
        assert "https://example.com/docs" in parsed.turns[0].text
        assert "12:30 PM is when we ship." in parsed.turns[0].text
        assert f"{long_prefix}: still continuation prose" in parsed.turns[0].text
        assert "Note: indented line with short colon stays attached." in parsed.turns[0].text
        assert "@mention: indented line starting with @ stays attached." in parsed.turns[0].text

    def test_speaker_with_dialogue_on_next_line_and_empty_turn_and_stray_line_errors(self) -> None:
        ok = ScriptParser().parse_text("Alex:\n  Dialogue starts on the next line.\n")
        assert ok.turns[0].text == "Dialogue starts on the next line."
        assert ok.turns[0].line_no == 1

        with pytest.raises(ScriptParseError) as empty_exc:
            ScriptParser().parse_text("Alex: Hello.\nBen:\n\nAlex: Bye.\n")
        assert empty_exc.value.line == 2
        assert "Empty dialogue" in empty_exc.value.message

        with pytest.raises(ScriptParseError) as stray_exc:
            ScriptParser().parse_text("Alex: Hello.\n\nThis stray line has no speaker.\n")
        assert stray_exc.value.line == 3


class TestFrontmatterLineOffsetsAndEncoding:
    def test_frontmatter_exact_1_indexed_line_numbers_across_lf_crlf_and_bom(
        self, tmp_path: Path
    ) -> None:
        # Lines 1..10 are frontmatter (--- on line 1, --- on line 10); body starts at line 11!
        content = (
            "---\n"  # 1
            'title: "FM Title"\n'  # 2
            "date: 2026-12-11\n"  # 3
            "speed: 1.15\n"  # 4
            "denoise: false\n"  # 5
            "voices:\n"  # 6
            "  Alex:\n"  # 7
            "    mode: design\n"  # 8
            "    preset: host_male\n"  # 9
            "---\n"  # 10
            "Episode Title: Ignored Header Title\n"  # 11 (frontmatter wins!)
            "Show: Header Show\n"  # 12 (not in frontmatter -> applied!)
            "@chapter Opening\n"  # 13
            "Alex: First line of dialogue.\n"  # 14
            "@pause 1.5s\n"  # 15
            "Ben: Second line of dialogue.\n"  # 16
        )
        for name, raw_bytes in (
            ("lf.txt", content.encode("utf-8")),
            ("crlf.md", content.replace("\n", "\r\n").encode("utf-8")),
            ("bom_crlf.txt", b"\xef\xbb\xbf" + content.replace("\n", "\r\n").encode("utf-8")),
        ):
            file_path = tmp_path / name
            file_path.write_bytes(raw_bytes)
            parsed = parse_script(file_path)

            assert parsed.metadata.title == "FM Title"  # frontmatter > header
            assert parsed.metadata.show == "Header Show"
            assert parsed.metadata.date == "2026-12-11"  # YAML date coerced to ISO str!
            assert parsed.metadata.denoise is False
            assert parsed.voices["Alex"].denoise is False  # inherited from frontmatter!

            assert isinstance(parsed.items[0], ChapterItem)
            assert parsed.items[0].line_no == 13
            assert isinstance(parsed.items[1], ScriptTurn)
            assert parsed.items[1].line_no == 14
            assert isinstance(parsed.items[2], PauseItem)
            assert parsed.items[2].line_no == 15
            assert isinstance(parsed.items[3], ScriptTurn)
            assert parsed.items[3].line_no == 16

    def test_frontmatter_error_line_numbers_preserved(self) -> None:
        # Error on line 7 (after 5-line frontmatter).
        bad_script = "---\ntitle: Test\n---\n\nAlex: Hello.\n\nStray line here\n"
        with pytest.raises(ScriptParseError) as exc_info:
            ScriptParser().parse_text(bad_script)
        assert exc_info.value.line == 7

        with pytest.raises(ScriptParseError) as unterm_exc:
            ScriptParser().parse_text("---\ntitle: Unterminated\nAlex: Hi\n")
        assert unterm_exc.value.line == 1
        assert "Unterminated" in unterm_exc.value.message

        with pytest.raises(ScriptParseError, match="Unknown YAML frontmatter key"):
            ScriptParser().parse_text("---\nbogus_key: 1\n---\nAlex: Hi\n")


class TestDirectivesAndAssets:
    def test_all_5_standalone_directives_and_legacy_segment(self, tmp_path: Path) -> None:
        sfx_file = make_sine_wav(tmp_path / "sfx" / "my chime.wav", duration_s=0.3)
        script_file = tmp_path / "ep.txt"
        script_file.write_text(
            "@chapter Opening Beat\n"
            "Alex: Normal turn.\n"
            "@pause 750ms\n"
            "@pause 2.5s\n"
            "@pause 1\n"
            '@sfx "sfx/my chime.wav" gain=-9.5 mode=overlay\n'
            "@speed 1.3\n"
            "@lang es\n"
            "Ben: Hablando rápido en español.\n"
            "Segment 2: Legacy Segment Chapter\n"
            "Alex: Still sticky across chapters.\n"
            "@speed reset\n"
            "@lang reset\n"
            "Ben: Back to defaults.\n",
            encoding="utf-8",
        )
        parsed = parse_script(script_file)

        chapters = parsed.chapters
        assert [c.title for c in chapters] == ["Opening Beat", "Legacy Segment Chapter"]

        pauses = [i for i in parsed.items if isinstance(i, PauseItem)]
        assert [p.duration_s for p in pauses] == [0.75, 2.5, 1.0]

        sfx_items = [i for i in parsed.items if isinstance(i, SfxItem)]
        assert len(sfx_items) == 1
        assert sfx_items[0].path == sfx_file.resolve()
        assert sfx_items[0].gain_db == -9.5
        assert sfx_items[0].mode == "overlay"

        turns = parsed.turns
        assert turns[0].speed is None and turns[0].language is None
        assert turns[1].speed == 1.3 and turns[1].language == "es"
        assert turns[2].speed == 1.3 and turns[2].language == "es"  # sticky across chapter!
        assert turns[3].speed is None and turns[3].language is None  # reset worked!

    @pytest.mark.parametrize(
        "bad_line",
        [
            "@unknown foo",
            "@pause 0s",
            "@pause 31s",
            "@pause -1s",
            "@pause soon",
            "@sfx",
            "@sfx gain=-6.0",
            '@sfx "unterminated.wav',
            "@sfx chime.wav gain=20",
            "@sfx chime.wav mode=invalid",
            "@sfx chime.wav foo=bar",
            "@chapter",
            "@speed",
            "@speed 0.1",
            "@speed 5.0",
            "@lang",
            "Segment 1:",
        ],
    )
    def test_invalid_directives_raise_script_parse_error(self, bad_line: str) -> None:
        with pytest.raises(ScriptParseError) as exc_info:
            ScriptParser().parse_text(f"Alex: Hello.\n{bad_line}\n", validate_assets=False)
        assert exc_info.value.line == 2

    def test_fail_fast_missing_assets_and_validate_assets_false(self, tmp_path: Path) -> None:
        script_file = tmp_path / "missing.txt"
        script_file.write_text(
            "Intro Music: nonexistent_intro.wav\nAlex: Hello.\n@sfx missing_chime.wav\n",
            encoding="utf-8",
        )
        with pytest.raises(ScriptParseError) as exc_info:
            parse_script(script_file)
        assert str((tmp_path / "nonexistent_intro.wav").resolve()) in str(exc_info.value)

        # With validate_assets=False, parse succeeds and validate_script reports BOTH assets.
        parsed = parse_script(script_file, validate_assets=False)
        report = validate_script(parsed)
        assert report.valid is False
        missing_issues = [i for i in report.errors if i.code == "MISSING_ASSET"]
        assert len(missing_issues) == 2


class TestStructuredFormatsAndLosslessRoundTrip:
    def test_yaml_script_parsing(self, tmp_path: Path) -> None:
        sfx = make_sine_wav(tmp_path / "ding.wav", duration_s=0.2)
        yaml_path = tmp_path / "episode.yaml"
        yaml_path.write_text(
            "metadata:\n"
            '  title: "YAML Episode"\n'
            "  date: 2026-12-11\n"
            "  target_lufs: -16.0\n"
            "voices:\n"
            "  Alex:\n"
            "    mode: design\n"
            "    preset: host_male\n"
            "items:\n"
            "  - type: chapter\n"
            '    title: "Start"\n'
            "  - type: turn\n"
            '    speaker: "Alex"\n'
            '    text: "Hello from YAML."\n'
            "    speed: 1.1\n"
            '    language: "en"\n'
            "  - type: pause\n"
            "    duration_s: 1.25\n"
            "  - type: sfx\n"
            '    path: "ding.wav"\n'
            "    gain_db: -8.0\n"
            '    mode: "insert"\n',
            encoding="utf-8",
        )
        parsed = parse_script(yaml_path)
        assert parsed.metadata.title == "YAML Episode"
        assert parsed.metadata.date == "2026-12-11"
        assert parsed.turns[0].speed == 1.1
        assert parsed.turns[0].language == "en"
        assert isinstance(parsed.items[3], SfxItem)
        assert parsed.items[3].path == sfx.resolve()

    def test_lossless_plain_to_json_to_parse_round_trip(
        self, tmp_path: Path, sample_frontmatter_script_text: str
    ) -> None:
        sfx = make_sine_wav(tmp_path / "chime.wav", duration_s=0.25)
        intro = make_sine_wav(tmp_path / "intro.wav", duration_s=0.5)
        src_text = (
            sample_frontmatter_script_text.replace(
                "denoise: false\n",
                f"denoise: false\nintro_music: {intro.name}\n",
            )
            + f"@sfx {sfx.name} gain=-4.5 mode=overlay\n"
        )

        txt_path = tmp_path / "source.txt"
        txt_path.write_text(src_text, encoding="utf-8")

        parsed1 = parse_script(txt_path)
        json_path = tmp_path / "exported" / "script.json"
        json_text = export_script_json(parsed1, json_path)

        # Verify valid JSON output and exact schema fields.
        raw_obj = json.loads(json_text)
        assert set(raw_obj.keys()) == {"metadata", "voices", "items"}

        parsed2 = parse_script(json_path)
        assert parsed2.metadata == parsed1.metadata
        assert parsed2.voices == parsed1.voices
        assert parsed2.items == parsed1.items

    def test_unsupported_extension_and_invalid_json_error(self, tmp_path: Path) -> None:
        bad_ext = tmp_path / "script.csv"
        bad_ext.write_text("a,b\n", encoding="utf-8")
        with pytest.raises(ScriptParseError, match="Unsupported"):
            parse_script(bad_ext)

        bad_json = tmp_path / "broken.json"
        bad_json.write_text('{"items": [}', encoding="utf-8")
        with pytest.raises(ScriptParseError) as exc_info:
            parse_script(bad_json)
        assert exc_info.value.line == 1


class TestInlineTagsAndValidationReport:
    def test_cmu_arpabet_validation_accepts_genuine_phonemes_and_rejects_non_phonemes(self) -> None:
        assert is_valid_cmu_bracket("[B EY1 S]") is True
        assert is_valid_cmu_bracket("[R IY1 D]") is True
        assert is_valid_cmu_bracket("[HH EH0 L OW1]") is True
        assert is_valid_cmu_bracket("[EY1]") is True

        for bogus in (
            "[TODO]",
            "[OK]",
            "[laugh]",
            "[pause]",
            "[TO DO]",
            "[XX YY]",
            "[A]",
            "[B1 EY1 S]",
        ):
            assert is_valid_cmu_bracket(bogus) is False, f"Expected False for {bogus}"

    def test_inline_tags_preserved_and_all_validation_codes_emitted(self, tmp_path: Path) -> None:
        # 1. Empty turns -> NO_TURNS error.
        empty_parsed = ScriptParser().parse_text("@chapter Only A Chapter\n")
        empty_report = validate_script(empty_parsed)
        assert empty_report.valid is False
        assert [i.code for i in empty_report.errors] == ["NO_TURNS"]

        # 2. Inline tags preserved verbatim and targeted warnings emitted.
        assert len(NONVERBAL_TAGS) == 13
        long_unpunctuated = " ".join(f"word{i}" for i in range(40))
        script_text = (
            "Alex: I play [B EY1 S] guitar and say ZHE2 with my friends every Friday evening [laughter].\n"
            "Ben: Hello [laughter] hi.\n"
            "Alex: [B EY1 S] guitar starts this locked turn cleanly.\n"
            "Ben: [R EH1 D] starts this unlocked turn dangerously.\n"
            "Alex: This has [TODO] and [OK] and [laugh] tags.\n"
            f"Ben: {long_unpunctuated}\n"
        )
        parsed = ScriptParser().parse_text(script_text)

        # Inline tags NEVER stripped!
        assert "[B EY1 S]" in parsed.turns[0].text
        assert "ZHE2" in parsed.turns[0].text
        assert "[laughter]" in parsed.turns[0].text

        def _reject_warm(instruct: str) -> str:
            if "warm" in instruct:
                raise VoiceValidationError("Unsupported attribute 'warm'")
            return instruct

        report = validate_script(
            parsed,
            voices={
                "Alex": VoiceProfile(mode="design", preset="bogus_preset", lock_voice=True),
                "Ben": VoiceProfile(mode="design", instruct="male, warm", lock_voice=False),
                "Ghost": VoiceProfile(mode="profile", profile_path=tmp_path / "missing_ghost.pt"),
            },
            instruct_validator=_reject_warm,
        )
        assert report.valid is False

        error_codes = {i.code for i in report.errors}
        assert {"UNKNOWN_PRESET", "INVALID_INSTRUCT", "MISSING_ASSET"} <= error_codes

        # Turn 1 (long enough with [laughter] + [B EY1 S] + ZHE2) emits ZERO warnings!
        turn1_issues = [i for i in report.issues if i.line == 1]
        assert turn1_issues == []

        # Turn 2: short turn with [laughter] -> NONVERBAL_SHORT_TURN warning.
        t2_codes = [(i.severity, i.code) for i in report.issues if i.line == 2]
        assert ("warning", "NONVERBAL_SHORT_TURN") in t2_codes

        # Turn 3: leading CMU with lock_voice=True -> LEADING_CMU_BRACKET info.
        t3_codes = [(i.severity, i.code) for i in report.issues if i.line == 3]
        assert ("info", "LEADING_CMU_BRACKET") in t3_codes

        # Turn 4: leading CMU with lock_voice=False -> LEADING_CMU_BRACKET warning.
        t4_codes = [(i.severity, i.code) for i in report.issues if i.line == 4]
        assert ("warning", "LEADING_CMU_BRACKET") in t4_codes

        # Turn 5: [TODO], [OK], [laugh] -> 3 UNKNOWN_BRACKET_TAG warnings.
        t5_unknown = [i for i in report.issues if i.line == 5 and i.code == "UNKNOWN_BRACKET_TAG"]
        assert len(t5_unknown) == 3

        # Turn 6: 40 words with zero punctuation -> LONG_UNPUNCTUATED_TURN warning.
        t6_codes = [(i.severity, i.code) for i in report.issues if i.line == 6]
        assert ("warning", "LONG_UNPUNCTUATED_TURN") in t6_codes

    def test_cjk_short_nonverbal_and_long_unpunctuated_thresholds(self) -> None:
        short_zh = "小明: 你好[laughter]世界\n"
        long_zh = "小明: " + ("今天我们讨论人工智能语音合成系统的架构设计原理与实践" * 4) + "\n"
        parsed = ScriptParser().parse_text(short_zh + long_zh)
        report = validate_script(parsed)
        assert report.valid is True
        codes = {(i.line, i.code) for i in report.warnings}
        assert (1, "NONVERBAL_SHORT_TURN") in codes
        assert (2, "LONG_UNPUNCTUATED_TURN") in codes

    def test_repo_example_script_parses_and_validates_cleanly_out_of_the_box(
        self, repo_root: Path
    ) -> None:
        example_path = repo_root / "example_script.txt"
        parsed = parse_script(example_path)
        assert (
            parsed.metadata.title
            == "The Billion-User News Feed: Deconstructing Facebook's Engineering Marvel"
        )
        assert parsed.metadata.intro_music is None
        assert parsed.speakers == ("Alex", "Ben")
        assert len(parsed.chapters) == 3
        assert len(parsed.turns) == 18

        report = validate_script(parsed)
        assert report.valid is True
        assert report.issues == ()
        assert report.turn_count == 18
        assert report.chapter_count == 3

    def test_structured_validation_errors_and_bool_guards(
        self, tmp_path: Path, sample_plain_script_text: str
    ) -> None:
        parser = ScriptParser()
        # Sample fixture parses & validates cleanly.
        parsed_fixture = parser.parse_text(sample_plain_script_text)
        assert validate_script(parsed_fixture).valid is True

        # Missing script file raises ScriptParseError with resolved path.
        missing_script = tmp_path / "nope.txt"
        with pytest.raises(ScriptParseError) as exc_info:
            parse_script(missing_script)
        assert exc_info.value.path == missing_script.resolve()

        # Header validation errors report exact line numbers.
        with pytest.raises(ScriptParseError) as lufs_exc:
            parser.parse_text("Target LUFS: -3.0\nAlex: Hi.\n")
        assert lufs_exc.value.line == 1

        with pytest.raises(ScriptParseError) as empty_hdr_exc:
            parser.parse_text("Episode Title:\nAlex: Hi.\n")
        assert empty_hdr_exc.value.line == 1

        # Duplicate @sfx options fail fast.
        with pytest.raises(ScriptParseError) as dup_sfx_exc:
            parser.parse_text("Alex: Hi.\n@sfx a.wav gain=-6 gain=-3\n", validate_assets=False)
        assert dup_sfx_exc.value.line == 2

        # Structured bool-vs-int and schema rejections.
        for bad_structured in (
            {"unknown_top": 1, "items": []},
            {"metadata": {}},  # missing items
            {"items": [{"type": "bogus"}]},
            {"items": [{"type": "turn", "speaker": "Alex", "text": "Hi", "speed": True}]},
            {"items": [{"type": "pause", "duration_s": True}]},
            {"items": [{"type": "chapter", "title": "Ch", "line_no": True}]},
            {"items": [{"type": "turn", "speaker": "Alex", "text": "Hi", "extra": 1}]},
        ):
            with pytest.raises(ScriptParseError):
                parser.parse_structured(bad_structured, validate_assets=False)

        # Deferred preset validation: parse with known_presets=None -> validate_script catches UNKNOWN_PRESET.
        deferred = parser.parse_text(
            "---\nvoices:\n  Alex: preset:nonexistent_preset\n---\nAlex: Hello.\n",
            known_presets=None,
            validate_assets=False,
        )
        deferred_report = validate_script(deferred, check_assets=False)
        assert deferred_report.valid is False
        assert any(
            i.code == "UNKNOWN_PRESET" and i.speaker == "Alex" for i in deferred_report.errors
        )

        # Frontmatter clone/profile missing assets fail fast when validate_assets=True.
        with pytest.raises(ScriptParseError, match="reference audio"):
            parser.parse_text(
                "---\nvoices:\n  Alex:\n    mode: clone\n    ref_audio: missing.wav\n---\nAlex: Hi.\n",
                base_dir=tmp_path,
            )
        with pytest.raises(ScriptParseError, match="voice profile"):
            parser.parse_text(
                "---\nvoices:\n  Alex:\n    mode: profile\n    profile_path: missing.pt\n---\nAlex: Hi.\n",
                base_dir=tmp_path,
            )

    @pytest.mark.parametrize(
        "line",
        [
            "Alex: One two three four five six seven [laughter].",
            "Alex: One two three four five six seven [laughter]!",
            "Alex: One two three four five six seven [laughter]?",
            "Alex: [laughter], one two three four five six seven",
            "Alex: One two three four five six ([laughter])",
            "Alex: Oh, really [laughter]! No way [sigh]? Seriously [laughter].",
            "Alex: Yes [laughter], no [sigh], maybe [laughter], ok [sigh].",
            "Alex: [laughter]. [sigh]! [laughter]? [sigh]. [laughter]! [sigh]? [laughter]. [sigh]!",
            "Alex: I don't know well-known facts right now [laughter].",
            "Alex: One two three four five six[laughter]seven.",
        ],
    )
    def test_nonverbal_short_turn_not_masked_by_punctuation_tokens(self, line: str) -> None:
        parsed = ScriptParser().parse_text(line + "\n")
        report = validate_script(parsed)
        codes = [(i.severity, i.code) for i in report.issues]
        assert ("warning", "NONVERBAL_SHORT_TURN") in codes

    @pytest.mark.parametrize(
        "line",
        [
            "Alex: One two three four five six seven eight [laughter].",
            "Alex: I don't know these well-known facts right now [laughter].",
            "Alex: One two three four five six seven[laughter]eight.",
        ],
    )
    def test_nonverbal_eight_real_words_not_flagged_short(self, line: str) -> None:
        parsed = ScriptParser().parse_text(line + "\n")
        report = validate_script(parsed)
        assert [i for i in report.issues if i.code == "NONVERBAL_SHORT_TURN"] == []

    def test_long_unpunctuated_turn_ignores_standalone_punctuation_and_recognizes_cjk_enum_comma(
        self,
    ) -> None:
        line_35_dash = "Alex: " + " ".join(["word"] * 17) + " - " + " ".join(["word"] * 18)
        report_35 = validate_script(ScriptParser().parse_text(line_35_dash + "\n"))
        assert [i for i in report_35.issues if i.code == "LONG_UNPUNCTUATED_TURN"] == []

        line_36_dash = "Alex: " + " ".join(["word"] * 18) + " - " + " ".join(["word"] * 18)
        report_36 = validate_script(ScriptParser().parse_text(line_36_dash + "\n"))
        assert [i.code for i in report_36.warnings] == ["LONG_UNPUNCTUATED_TURN"]

        # CJK enumeration comma '、' (\u3001) counts as clause punctuation.
        cjk_with_enum = (
            "小明: "
            + "今天我们讨论语音合成系统架构设计原理、模型推理优化策略以及多说话人音色锁定方案" * 2
        )
        report_cjk_ok = validate_script(ScriptParser().parse_text(cjk_with_enum + "\n"))
        assert [i for i in report_cjk_ok.issues if i.code == "LONG_UNPUNCTUATED_TURN"] == []

    @pytest.mark.parametrize(
        "line",
        [
            "Alex: Hello [] world",
            "Alex: Hello [ ] world",
            "Alex: Hello [[laughter]] world",
            "Alex: [[B EY1 S]] test",
            "Alex: Hello [laughter",
            "Alex: Hello laughter]",
        ],
    )
    def test_empty_nested_and_unclosed_brackets_emit_unknown_bracket_tag(self, line: str) -> None:
        parsed = ScriptParser().parse_text(line + "\n")
        report = validate_script(parsed)
        unknown = [i for i in report.warnings if i.code == "UNKNOWN_BRACKET_TAG"]
        assert len(unknown) >= 1
        assert all(i.line == 1 and i.speaker == "Alex" for i in unknown)

    def test_nested_leading_cmu_does_not_emit_leading_cmu_while_valid_leading_cmu_still_does(
        self,
    ) -> None:
        nested = ScriptParser().parse_text("Alex: [[B EY1 S]] test\n")
        nested_report = validate_script(nested)
        assert any(i.code == "UNKNOWN_BRACKET_TAG" for i in nested_report.warnings)
        assert not any(i.code == "LEADING_CMU_BRACKET" for i in nested_report.issues)

        valid = ScriptParser().parse_text(
            "Alex: [B EY1 S] one two three four five six seven eight.\n"
        )
        valid_report = validate_script(valid)
        assert [(i.severity, i.code) for i in valid_report.issues] == [
            ("info", "LEADING_CMU_BRACKET")
        ]

    def test_parse_file_wraps_non_utf8_and_nul_byte_paths_into_script_parse_error(
        self, tmp_path: Path
    ) -> None:
        binary_script = tmp_path / "binary.txt"
        binary_script.write_bytes(b"\xff\xfe\x80\x81invalid_utf8")
        with pytest.raises(ScriptParseError) as decode_exc:
            parse_script(binary_script)
        assert decode_exc.value.path == binary_script.resolve()

        nul_path = tmp_path / "bad\x00script.txt"
        with pytest.raises(ScriptParseError) as nul_exc:
            parse_script(nul_path)
        assert nul_exc.value.path == nul_path

        # Asset path containing NUL byte in header or @sfx raises ScriptParseError.
        with pytest.raises(ScriptParseError) as hdr_nul_exc:
            ScriptParser().parse_text("Intro Music: bad\x00.wav\nAlex: Hi.\n", base_dir=tmp_path)
        assert hdr_nul_exc.value.line == 1

        with pytest.raises(ScriptParseError) as sfx_nul_exc:
            ScriptParser().parse_text("Alex: Hi.\n@sfx bad\x00.wav\n", base_dir=tmp_path)
        assert sfx_nul_exc.value.line == 2

        # Direct _validate_script_assets on a NUL-byte path raises ScriptParseError (never ValueError).
        from podgen.models import EpisodeMetadata, ParsedScript
        from podgen.parser import _validate_script_assets

        bad_script = ParsedScript(
            metadata=EpisodeMetadata(intro_music=Path("/tmp/bad\x00.wav")),
            voices={},
            items=(ScriptTurn(speaker="Alex", text="Hi.", line_no=1),),
            source_path=tmp_path / "script.txt",
        )
        with pytest.raises(ScriptParseError) as asset_nul_exc:
            _validate_script_assets(bad_script)
        assert asset_nul_exc.value.path == tmp_path / "script.txt"

        # Unused contradictory regex CMU_BRACKET_RE is not exported.
        import podgen.parser as parser_mod

        assert not hasattr(parser_mod, "CMU_BRACKET_RE")


class TestSeedDirectiveAndPronunciations:
    """Unit tests for v2.1 @seed sticky directive and pronunciations lexicon metadata."""

    def test_at_seed_sticky_reset_and_round_trip(self, tmp_path: Path) -> None:
        text = (
            "Alex: First turn uses default seed.\n"
            "@seed 42\n"
            "Ben: Second turn gets seed 42.\n"
            "Alex: Third turn stays sticky at seed 42.\n"
            "@seed 0\n"
            "Ben: Fourth turn gets zero seed.\n"
            "@seed reset\n"
            "Alex: Fifth turn resets back to None.\n"
        )
        parsed = ScriptParser().parse_text(text)
        assert [t.seed for t in parsed.turns] == [None, 42, 42, 0, None]

        # Lossless JSON round-trip preserves turn.seed.
        json_path = tmp_path / "seeds.json"
        payload = export_script_json(parsed, json_path)
        decoded = json.loads(payload)
        assert [item["seed"] for item in decoded["items"]] == [None, 42, 42, 0, None]

        reparsed = parse_script(json_path)
        assert [t.seed for t in reparsed.turns] == [None, 42, 42, 0, None]

    @pytest.mark.parametrize(
        "bad_directive",
        [
            "@seed",
            "@seed -1",
            "@seed 3.14",
            "@seed abc",
            "@seed 12 34",
            "@seed +5",
        ],
    )
    def test_at_seed_invalid_values_raise_script_parse_error(self, bad_directive: str) -> None:
        with pytest.raises(ScriptParseError) as exc_info:
            ScriptParser().parse_text(f"{bad_directive}\nAlex: Hello.\n")
        assert exc_info.value.line == 1

    def test_unknown_directive_error_lists_at_seed(self) -> None:
        with pytest.raises(ScriptParseError, match="@seed"):
            ScriptParser().parse_text("@bogus 123\nAlex: Hello.\n")

    def test_structured_turn_seed_validation(self) -> None:
        valid = ScriptParser().parse_structured(
            {
                "items": [
                    {"type": "turn", "speaker": "Alex", "text": "Hello.", "seed": 77},
                    {"type": "turn", "speaker": "Ben", "text": "World.", "seed": None},
                ]
            }
        )
        assert [t.seed for t in valid.turns] == [77, None]

        for bad_seed in (-1, True, False, 1.5, "42"):
            with pytest.raises(ScriptParseError, match="seed"):
                ScriptParser().parse_structured(
                    {
                        "items": [
                            {"type": "turn", "speaker": "Alex", "text": "Hi.", "seed": bad_seed}
                        ]
                    }
                )

    def test_script_turn_model_validates_seed(self) -> None:
        assert ScriptTurn(speaker="Alex", text="Hi.", line_no=1, seed=0).seed == 0
        for bad_seed in (-1, True, 2.5, "7"):
            with pytest.raises(ScriptParseError, match="seed"):
                ScriptTurn(speaker="Alex", text="Hi.", line_no=3, seed=bad_seed)  # type: ignore[arg-type]

    def test_pronunciations_frontmatter_and_structured_round_trip(self, tmp_path: Path) -> None:
        script_text = (
            "---\n"
            'title: "Lexicon Episode"\n'
            "pronunciations:\n"
            '  " Kubernetes ": " koo-ber-net-eez "\n'
            '  bass: "[B EY1 S]"\n'
            "---\n"
            "Alex: Deploying Kubernetes with heavy bass.\n"
        )
        parsed = ScriptParser().parse_text(script_text)
        assert parsed.metadata.pronunciations == (
            ("Kubernetes", "koo-ber-net-eez"),
            ("bass", "[B EY1 S]"),
        )

        # Export lossless JSON and re-parse.
        json_path = tmp_path / "lex.json"
        payload = export_script_json(parsed, json_path)
        decoded = json.loads(payload)
        assert decoded["metadata"]["pronunciations"] == {
            "Kubernetes": "koo-ber-net-eez",
            "bass": "[B EY1 S]",
        }

        reparsed = parse_script(json_path)
        assert reparsed.metadata.pronunciations == parsed.metadata.pronunciations

        # YAML structured script with pronunciations.
        yaml_path = tmp_path / "lex.yaml"
        yaml_path.write_text(
            "metadata:\n"
            "  title: Structured Lex\n"
            "  pronunciations:\n"
            "    SQL: sequel\n"
            "items:\n"
            "  - type: turn\n"
            "    speaker: Alex\n"
            "    text: Query SQL tables.\n",
            encoding="utf-8",
        )
        yaml_parsed = parse_script(yaml_path)
        assert yaml_parsed.metadata.pronunciations == (("SQL", "sequel"),)

    def test_pronunciations_invalid_frontmatter_raises_script_parse_error(self) -> None:
        # Non-mapping pronunciations
        with pytest.raises(ScriptParseError, match="pronunciations"):
            ScriptParser().parse_text("---\npronunciations:\n  - SQL\n---\nAlex: Hello.\n")
        # Bracket in key rejected by normalize_lexicon -> ScriptParseError
        with pytest.raises(ScriptParseError):
            ScriptParser().parse_text(
                '---\npronunciations:\n  "[bad]": "good"\n---\nAlex: Hello.\n'
            )
        # Empty value rejected -> ScriptParseError
        with pytest.raises(ScriptParseError):
            ScriptParser().parse_text('---\npronunciations:\n  SQL: "   "\n---\nAlex: Hello.\n')

    def test_episode_metadata_accepts_dict_and_tuple_pronunciations(self) -> None:
        from podgen.models import EpisodeMetadata

        meta_from_dict = EpisodeMetadata(pronunciations={" API ": " ay-pee-eye "})  # type: ignore[arg-type]
        assert meta_from_dict.pronunciations == (("API", "ay-pee-eye"),)

        meta_from_tuple = EpisodeMetadata(pronunciations=(("gRPC", "gee-are-pee-see"),))
        assert meta_from_tuple.pronunciations == (("gRPC", "gee-are-pee-see"),)
