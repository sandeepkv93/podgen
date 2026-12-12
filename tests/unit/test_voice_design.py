"""Unit tests for closed-vocabulary Voice Design validation and 17 built-in presets."""

from __future__ import annotations

import json
import subprocess
import sys

import pytest

from podgen.config import (
    BUILTIN_PRESET_NAMES,
    DEFAULT_AUTO_CYCLE,
    NEUTRAL_AUTO_CYCLE,
    SPECIALTY_PRESET_NAMES,
)
from podgen.exceptions import VoiceValidationError
from podgen.tts.voice_design import (
    ACCENTS_EN,
    AGE,
    CLOSED_VOCAB_CATEGORIES,
    DIALECTS_ZH,
    GENDER,
    NONVERBAL_TAGS,
    PITCH,
    STYLE,
    VOICE_PRESETS,
    adapt_instruct_for_language,
    validate_instruct,
)


def test_closed_vocabulary_exact_counts() -> None:
    assert len(GENDER) == 2
    assert len(AGE) == 5
    assert len(PITCH) == 5
    assert len(STYLE) == 1
    assert len(ACCENTS_EN) == 10
    assert len(DIALECTS_ZH) == 12
    assert len(NONVERBAL_TAGS) == 13
    serialized = json.dumps(CLOSED_VOCAB_CATEGORIES, ensure_ascii=False)
    assert "american accent" in serialized
    assert "\u56db\u5ddd\u8bdd" in serialized


def test_exact_17_presets_match_config_and_validate() -> None:
    assert len(VOICE_PRESETS) == 17
    assert frozenset(VOICE_PRESETS.keys()) == BUILTIN_PRESET_NAMES
    assert set(DEFAULT_AUTO_CYCLE) | set(NEUTRAL_AUTO_CYCLE) | set(SPECIALTY_PRESET_NAMES) == set(
        VOICE_PRESETS.keys()
    )

    for name, preset in VOICE_PRESETS.items():
        canonical = validate_instruct(preset.instruct)
        assert canonical == preset.instruct
        if name in DEFAULT_AUTO_CYCLE:
            assert preset.category == "en"
        elif name in NEUTRAL_AUTO_CYCLE:
            assert preset.category == "neutral"
            assert not any(acc in preset.instruct for acc in ACCENTS_EN)
            assert not any(dia in preset.instruct for dia in DIALECTS_ZH)
        else:
            assert preset.category == "specialty"


def test_validate_instruct_canonicalization_and_bilingual_unification() -> None:
    assert validate_instruct("  Male ,  Middle-Aged , American Accent ") == (
        "male, middle-aged, american accent"
    )
    assert validate_instruct("\u7537, \u4e2d\u5e74, \u4f4e\u97f3\u8c03") == (
        "\u7537\uff0c\u4e2d\u5e74\uff0c\u4f4e\u97f3\u8c03"
    )
    assert validate_instruct("male, \u4e2d\u5e74") == "male, middle-aged"
    assert validate_instruct("male, \u4e2d\u5e74", target_zh=True) == "\u7537\uff0c\u4e2d\u5e74"
    assert validate_instruct("female, \u56db\u5ddd\u8bdd") == "\u5973\uff0c\u56db\u5ddd\u8bdd"
    assert validate_instruct("\u5973, american accent") == "female, american accent"


@pytest.mark.parametrize("bad_instruct", ["", "   ", ", ,", "\uff0c"])
def test_validate_instruct_rejects_empty(bad_instruct: str) -> None:
    with pytest.raises(VoiceValidationError, match="empty"):
        validate_instruct(bad_instruct)


def test_validate_instruct_rejects_unknown_tokens_with_suggestions() -> None:
    with pytest.raises(VoiceValidationError, match="young adult"):
        validate_instruct("male, adult")

    for emotion in ("warm", "calm"):
        with pytest.raises(VoiceValidationError, match="no emotion adjectives"):
            validate_instruct(f"female, {emotion}")


def test_validate_instruct_rejects_accent_dialect_mix_and_category_duplicates() -> None:
    with pytest.raises(VoiceValidationError, match="mix"):
        validate_instruct("british accent, \u56db\u5ddd\u8bdd")

    with pytest.raises(VoiceValidationError, match="gender"):
        validate_instruct("male, female")

    with pytest.raises(VoiceValidationError, match="gender"):
        validate_instruct("male, \u7537")

    with pytest.raises(VoiceValidationError, match="pitch"):
        validate_instruct("low pitch, high pitch")

    with pytest.raises(VoiceValidationError, match="accent"):
        validate_instruct("american accent, british accent")

    with pytest.raises(VoiceValidationError, match="dialect"):
        validate_instruct("\u56db\u5ddd\u8bdd, \u4e1c\u5317\u8bdd")


def test_adapt_instruct_for_language() -> None:
    assert adapt_instruct_for_language(None, "en") is None
    assert (
        adapt_instruct_for_language("male, middle-aged, american accent", "en-US")
        == "male, middle-aged, american accent"
    )
    assert (
        adapt_instruct_for_language("male, middle-aged, american accent", "zh-CN")
        == "male, middle-aged"
    )
    assert (
        adapt_instruct_for_language("male, middle-aged, american accent", "es")
        == "male, middle-aged"
    )
    assert adapt_instruct_for_language("american accent", "ja") is None
    assert (
        adapt_instruct_for_language("\u5973\uff0c\u56db\u5ddd\u8bdd", "zh")
        == "\u5973\uff0c\u56db\u5ddd\u8bdd"
    )
    assert adapt_instruct_for_language("\u5973\uff0c\u56db\u5ddd\u8bdd", "en") == "\u5973"
    assert adapt_instruct_for_language("\u56db\u5ddd\u8bdd", "en") is None


def test_voice_design_import_purity() -> None:
    proc = subprocess.run(
        [
            sys.executable,
            "-c",
            (
                "import sys, podgen.tts.voice_design; "
                "assert 'torch' not in sys.modules; "
                "assert 'omnivoice' not in sys.modules; "
                "assert 'click' not in sys.modules"
            ),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
