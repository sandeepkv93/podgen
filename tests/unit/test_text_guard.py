"""Unit tests for text metrics, tag-safe chunking, 3-tier anchor selector, and seeds."""

from __future__ import annotations

import pytest

from podgen.models import ScriptTurn
from podgen.parser import NONVERBAL_TAGS
from podgen.tts.text_guard import (
    CALIBRATION_PHRASES,
    _tokenize_cjk_atomic,
    _tokenize_protected_whitespace,
    chunk_long_text,
    count_cjk_chars,
    count_words,
    derive_anchor_seed,
    derive_turn_seed,
    has_leading_cmu_bracket,
    has_short_nonverbal_tag,
    is_cjk_text,
    is_unpunctuated_long_text,
    normalize_language_code,
    select_anchor_for_speaker,
)


def test_word_and_cjk_metrics_ignore_brackets() -> None:
    text = "[laughter] Hello world [B EY1 S] --- welcome!"
    assert count_words(text) == 3
    assert is_cjk_text(text) is False

    zh = "[laughter] \u4eca\u5929\u5929\u6c14\u771f\u597d\uff0c\u6211\u4eec\u5f00\u59cb\u5427\u3002"
    assert is_cjk_text(zh) is True
    assert count_cjk_chars(zh) == 11


def test_calibration_phrases_12_languages_clean_and_in_bounds() -> None:
    expected_langs = {"en", "zh", "es", "fr", "de", "ja", "ko", "pt", "hi", "ar", "ru", "it"}
    assert set(CALIBRATION_PHRASES.keys()) == expected_langs
    for lang, phrase in CALIBRATION_PHRASES.items():
        assert "[" not in phrase and "]" not in phrase, f"{lang} has bracket"
        if is_cjk_text(phrase):
            cjk_len = count_cjk_chars(phrase)
            assert 18 <= cjk_len <= 65, f"{lang} CJK len={cjk_len}"
        else:
            wc = count_words(phrase)
            assert 10 <= wc <= 35, f"{lang} word count={wc}"


def test_normalize_language_code() -> None:
    assert normalize_language_code("en-US") == "en"
    assert normalize_language_code("English") == "en"
    assert normalize_language_code("zh_CN.UTF-8") == "zh"
    assert normalize_language_code("Mandarin") == "zh"
    assert normalize_language_code("Japanese") == "ja"
    assert normalize_language_code("sw") == "sw"
    assert normalize_language_code("  ") is None
    assert normalize_language_code(None) is None


def test_anchor_selector_tier1_tier2a_tier2b_tier3() -> None:
    # Tier 1: Turn 1 clean & 10..35 words
    t1 = ScriptTurn(
        speaker="Alex",
        text="Welcome everyone to our podcast episode where we explore modern audio synthesis pipelines.",
        line_no=1,
    )
    sel1 = select_anchor_for_speaker([t1], "en")
    assert sel1.tier == "tier1"
    assert sel1.is_calibration is False
    assert sel1.source_turn_index == 0
    assert sel1.text == t1.text

    # Tier 2a: Turn 1 has [laughter], Turn 2 is clean & in bounds
    tagged_t1 = ScriptTurn(
        speaker="Alex",
        text="[laughter] Welcome back everyone to our show today with lots of news.",
        line_no=1,
    )
    clean_t2 = ScriptTurn(
        speaker="Alex",
        text="Today we are discussing how deterministic caching makes audio workflows remarkably fast.",
        line_no=2,
    )
    sel2a = select_anchor_for_speaker([tagged_t1, clean_t2], "en")
    assert sel2a.tier == "tier2a"
    assert sel2a.is_calibration is False
    assert sel2a.source_turn_index == 1
    assert sel2a.text == clean_t2.text

    # Tier 2b: Turn 1 is > 35 words clean -> leading sentence prefix
    long_text = (
        "This first sentence introduces our topic clearly with plenty of natural spoken rhythm. "
        "However, the second sentence keeps going on and on for many more words so that the entire "
        "turn clearly exceeds thirty-five words and triggers prefix extraction for voice calibration "
        "across multiple episodes without dragging on."
    )
    sel2b = select_anchor_for_speaker([ScriptTurn(speaker="Alex", text=long_text, line_no=1)], "en")
    assert sel2b.tier == "tier2b"
    assert sel2b.is_calibration is True
    assert sel2b.source_turn_index is None
    assert 10 <= count_words(sel2b.text) <= 35

    # Tier 3 (known language): all turns tiny or bracketed
    tiny_turns = [
        ScriptTurn(speaker="Alex", text="[laughter] Hi!", line_no=1, language="es"),
        ScriptTurn(speaker="Alex", text="Claro.", line_no=2, language="es"),
    ]
    sel3_es = select_anchor_for_speaker(tiny_turns, "en")
    assert sel3_es.tier == "tier3"
    assert sel3_es.is_calibration is True
    assert sel3_es.text == CALIBRATION_PHRASES["es"]

    # Tier 3 (unsupported language among remaining 634): concatenates speaker's native turns
    sw_turns = [
        ScriptTurn(
            speaker="Amina", text="[laughter] Habari za asubuhi rafiki.", line_no=1, language="sw"
        ),
        ScriptTurn(
            speaker="Amina", text="Karibu sana kwenye kipindi chetu.", line_no=2, language="sw"
        ),
    ]
    sel3_sw = select_anchor_for_speaker(sw_turns, "sw")
    assert sel3_sw.tier == "tier3"
    assert sel3_sw.is_calibration is True
    assert "[laughter]" not in sel3_sw.text
    assert "Habari" in sel3_sw.text
    assert count_words(sel3_sw.text) >= 10


def test_chunk_long_text_protects_brackets_and_pinyin_and_handles_500_word_runon() -> None:
    # 500-word unpunctuated run-on (#199) with [laughter] and [B EY1 S]
    words = [f"word{i}" for i in range(250)]
    words.insert(34, "[laughter]")
    words.insert(105, "[B EY1 S]")
    runon = " ".join(words)
    assert is_unpunctuated_long_text(runon) is True

    chunks = chunk_long_text(runon, max_words=35)
    assert len(chunks) >= 7
    for chunk in chunks:
        assert count_words(chunk) <= 35
    joined = " ".join(chunks)
    assert "[laughter]" in joined
    assert "[B EY1 S]" in joined
    assert all(chunk.count("[") == chunk.count("]") for chunk in chunks)

    # CJK with ideographic comma (\u3001), pinyin [A-Z]+[1-5], and [sigh]
    zh_long = (
        "\u4eca\u5929\u6211\u4eec\u8ba8\u8bba\u97f3\u9891\u5de5\u7a0b\u3001"
        "\u8bed\u97f3\u5408\u6210[sigh]\u4ee5\u53caZHONG1guo2\u62fc\u97f3\u6807\u6ce8\uff0c"
        + "\u6d4b\u8bd5" * 40
        + "\u7ed3\u675f\u3002"
    )
    zh_chunks = chunk_long_text(zh_long, max_cjk_chars=65)
    assert len(zh_chunks) >= 2
    for ch in zh_chunks:
        assert count_cjk_chars(ch) <= 65
    rejoined_zh = "".join(zh_chunks)
    assert "[sigh]" in rejoined_zh
    assert "ZHONG1" in rejoined_zh
    assert "guo2" in rejoined_zh


def test_drone_and_leading_cmu_detectors() -> None:
    for tag in sorted(NONVERBAL_TAGS):
        assert has_short_nonverbal_tag(f"{tag} Hello there") is True
        assert (
            has_short_nonverbal_tag(f"{tag} One two three four five six seven eight nine") is False
        )
    assert has_short_nonverbal_tag("[laughter] \u4f60\u597d\u5417") is True
    assert has_short_nonverbal_tag("[unknown] Hello") is False

    assert has_leading_cmu_bracket("[B EY1 S] guitar") is True
    assert has_leading_cmu_bracket("   [HH EH1 L OW0] world") is True
    assert has_leading_cmu_bracket("guitar [B EY1 S]") is False
    assert has_leading_cmu_bracket("[laughter] hello") is False


def test_content_stable_seed_derivation() -> None:
    s1 = derive_anchor_seed(42, "Alex")
    s2 = derive_anchor_seed(42, "Alex")
    s3 = derive_anchor_seed(42, "Ben")
    assert s1 == s2
    assert s1 != s3
    assert 0 <= s1 <= 0x7FFFFFFF

    t_a = derive_turn_seed(42, "Alex", "Hello world", occurrence_index=0)
    t_b = derive_turn_seed(42, "Alex", "Hello world", occurrence_index=0)
    t_dup = derive_turn_seed(42, "Alex", "Hello world", occurrence_index=1)
    assert t_a == t_b
    assert t_a != t_dup
    assert 0 <= t_a <= 0x7FFFFFFF


@pytest.mark.parametrize(
    "lang", ["en", "zh", "es", "fr", "de", "ja", "ko", "pt", "hi", "ar", "ru", "it"]
)
def test_tier3_all_12_languages_selected(lang: str) -> None:
    sel = select_anchor_for_speaker(
        [ScriptTurn(speaker="Host", text="Ok.", line_no=1, language=lang)], lang
    )
    assert sel.tier == "tier3"
    assert sel.text == CALIBRATION_PHRASES[lang]


@pytest.mark.parametrize(
    "bracket_fragment",
    [
        "[unmatched",
        "[[laughter]",
        "[a[b]",
        "[",
        "[[",
        "[测试[unmatched",
        "[a[b[c]",
    ],
)
def test_tokenize_cjk_atomic_and_chunk_long_text_terminate_on_unmatched_brackets(
    bracket_fragment: str,
) -> None:
    tokens = _tokenize_cjk_atomic(bracket_fragment)
    assert tokens
    assert all(tok != "" for tok in tokens)

    ws_tokens = _tokenize_protected_whitespace(bracket_fragment)
    assert ws_tokens
    assert all(tok != "" for tok in ws_tokens)

    cjk_long = ("今天我们讨论声音工程" * 8) + bracket_fragment + ("技术细节" * 5)
    assert is_cjk_text(cjk_long) is True
    assert count_cjk_chars(cjk_long) > 65

    chunks = chunk_long_text(cjk_long, max_cjk_chars=65)
    assert len(chunks) >= 2
    assert all(chunk != "" for chunk in chunks)
    for chunk in chunks:
        assert count_cjk_chars(chunk) <= 65
    rejoined = "".join(chunks)
    if "[laughter]" in bracket_fragment:
        assert "[laughter]" in rejoined
    if "[b]" in bracket_fragment:
        assert "[b]" in rejoined


@pytest.mark.parametrize(
    "bracket_fragment",
    [
        "[unmatched",
        "[[laughter]",
        "[a[b]",
    ],
)
def test_tier3_rare_language_cjk_unmatched_brackets_terminates(
    bracket_fragment: str,
) -> None:
    turn_text = ("今天我们讨论声音工程" * 8) + bracket_fragment
    sel = select_anchor_for_speaker(
        [ScriptTurn(speaker="Ken", text=turn_text, line_no=1, language="yue")],
        language="yue",
        speaker="Ken",
    )
    assert sel.tier == "tier3"
    assert sel.is_calibration is True
    assert sel.language == "yue"
    assert 1 <= count_cjk_chars(sel.text) <= 65
    assert "[laughter]" not in sel.text


def test_chunk_long_text_ascii_unmatched_and_nested_brackets() -> None:
    words = [f"word{i}" for i in range(60)]
    words.insert(10, "[unmatched")
    words.insert(30, "[[laughter]")
    words.insert(45, "[a[b]")
    text = " ".join(words)
    chunks = chunk_long_text(text, max_words=35)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert count_words(chunk) <= 35
    joined = " ".join(chunks)
    assert "[unmatched" in joined
    assert "[[laughter]" in joined
    assert "[a[b]" in joined


def test_chunk_long_text_unmatched_and_long_bracketed_prose_en() -> None:
    # Unmatched '[' before '[laughter]' must never jump to distant ']'
    unmatched_then_tag = "Hello [typo " + " ".join(f"w{i}" for i in range(60)) + " [laughter] end."
    chunks_unmatched = chunk_long_text(unmatched_then_tag, max_words=35)
    assert len(chunks_unmatched) >= 2
    for chunk in chunks_unmatched:
        assert count_words(chunk) <= 35
    assert "[laughter]" in " ".join(chunks_unmatched)

    # Unmatched '[' before '[B EY1 S]' keeps CMU bracket atomic while splitting prose
    unmatched_then_cmu = "Hello [typo " + " ".join(f"w{i}" for i in range(60)) + " [B EY1 S] end."
    chunks_cmu = chunk_long_text(unmatched_then_cmu, max_words=35)
    assert len(chunks_cmu) >= 2
    for chunk in chunks_cmu:
        assert count_words(chunk) <= 35
    assert "[B EY1 S]" in " ".join(chunks_cmu)

    # Closed long bracketed prose splits cleanly instead of forming an oversized block
    closed_prose = "[typo " + " ".join(f"w{i}" for i in range(60)) + "] end."
    chunks_closed = chunk_long_text(closed_prose, max_words=35)
    assert len(chunks_closed) >= 2
    for chunk in chunks_closed:
        assert count_words(chunk) <= 35
    assert "w59]" in " ".join(chunks_closed)

    # Direct tokenizer check: valid atomic spans stay 1 token; prose splits
    ws_tokens = _tokenize_protected_whitespace(
        "Hello [typo w0 w1] [laughter] [dissatisfaction-hnn] [ZHONG1] [B EY1 S]"
    )
    assert "[laughter]" in ws_tokens
    assert "[dissatisfaction-hnn]" in ws_tokens
    assert "[ZHONG1]" in ws_tokens
    assert "[B EY1 S]" in ws_tokens
    assert "[typo" in ws_tokens
    assert "w0" in ws_tokens


def test_chunk_long_text_cjk_long_bracketed_prose_preserves_atomic_tags() -> None:
    cjk_prose = (
        "[typo " + "\u4eca\u5929" * 40 + "] [laughter] [B EY1 S] [ZHONG1] \u7ed3\u675f\u3002"
    )
    chunks = chunk_long_text(cjk_prose, max_cjk_chars=65)
    assert len(chunks) >= 2
    for chunk in chunks:
        assert count_cjk_chars(chunk) <= 65
    rejoined = "".join(chunks)
    assert "[laughter]" in rejoined
    assert "[B EY1 S]" in rejoined
    assert "[ZHONG1]" in rejoined

    cjk_tokens = _tokenize_cjk_atomic(cjk_prose)
    assert "[laughter]" in cjk_tokens
    assert "[B EY1 S]" in cjk_tokens
    assert "[ZHONG1]" in cjk_tokens
    assert "[" in cjk_tokens


def test_tier3_rare_language_short_turn_repeats_to_anchor_bounds() -> None:
    sel_sw = select_anchor_for_speaker(
        [ScriptTurn(speaker="Amina", text="Habari.", line_no=1, language="sw")],
        language="sw",
        speaker="Amina",
    )
    assert sel_sw.tier == "tier3"
    assert sel_sw.is_calibration is True
    assert 10 <= count_words(sel_sw.text) <= 35

    sel_yue = select_anchor_for_speaker(
        [ScriptTurn(speaker="Ken", text="你好", line_no=1, language="yue")],
        language="yue",
        speaker="Ken",
    )
    assert sel_yue.tier == "tier3"
    assert sel_yue.is_calibration is True
    assert 18 <= count_cjk_chars(sel_yue.text) <= 65
