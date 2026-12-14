"""Closed-vocabulary OmniVoice Voice Design validator and 17 built-in presets.

Zero ``torch`` or ``omnivoice`` imports are permitted in this module so script
validation and ``podgen voices`` execute instantaneously on CPU.
"""

from __future__ import annotations

import difflib
import re
from collections.abc import Mapping

from podgen.config import BUILTIN_PRESET_NAMES
from podgen.exceptions import VoiceValidationError
from podgen.models import VoicePreset
from podgen.parser import NONVERBAL_TAGS

_ZH_RE = re.compile(r"[\u4e00-\u9fff]")
_TOKEN_SPLIT_RE = re.compile(r"\s*[,\uff0c]\s*")

GENDER: dict[str, str] = {
    "male": "男",
    "female": "女",
}

AGE: dict[str, str] = {
    "child": "儿童",
    "teenager": "少年",
    "young adult": "青年",
    "middle-aged": "中年",
    "elderly": "老年",
}

PITCH: dict[str, str] = {
    "very low pitch": "极低音调",
    "low pitch": "低音调",
    "moderate pitch": "中音调",
    "high pitch": "高音调",
    "very high pitch": "极高音调",
}

STYLE: dict[str, str] = {
    "whisper": "耳语",
}

ACCENTS_EN: frozenset[str] = frozenset(
    {
        "american accent",
        "british accent",
        "australian accent",
        "chinese accent",
        "canadian accent",
        "indian accent",
        "korean accent",
        "portuguese accent",
        "russian accent",
        "japanese accent",
    }
)

DIALECTS_ZH: frozenset[str] = frozenset(
    {
        "河南话",
        "陕西话",
        "四川话",
        "贵州话",
        "云南话",
        "桂林话",
        "济南话",
        "石家庄话",
        "甘肃话",
        "宁夏话",
        "青岛话",
        "东北话",
    }
)

_EN_TO_ZH: dict[str, str] = {**GENDER, **AGE, **PITCH, **STYLE}
_ZH_TO_EN: dict[str, str] = {zh: en for en, zh in _EN_TO_ZH.items()}

_TOKEN_CATEGORY: dict[str, str] = {}
for _en, _zh in GENDER.items():
    _TOKEN_CATEGORY[_en] = "gender"
    _TOKEN_CATEGORY[_zh] = "gender"
for _en, _zh in AGE.items():
    _TOKEN_CATEGORY[_en] = "age"
    _TOKEN_CATEGORY[_zh] = "age"
for _en, _zh in PITCH.items():
    _TOKEN_CATEGORY[_en] = "pitch"
    _TOKEN_CATEGORY[_zh] = "pitch"
for _en, _zh in STYLE.items():
    _TOKEN_CATEGORY[_en] = "style"
    _TOKEN_CATEGORY[_zh] = "style"
for _acc in ACCENTS_EN:
    _TOKEN_CATEGORY[_acc] = "accent"
for _dia in DIALECTS_ZH:
    _TOKEN_CATEGORY[_dia] = "dialect"

ALL_VALID_TOKENS: frozenset[str] = frozenset(_TOKEN_CATEGORY.keys())
_SORTED_VALID_TOKENS: tuple[str, ...] = tuple(sorted(ALL_VALID_TOKENS))

CLOSED_VOCAB_CATEGORIES: dict[str, dict[str, tuple[str, ...]]] = {
    "gender": {"en": tuple(GENDER.keys()), "zh": tuple(GENDER.values())},
    "age": {"en": tuple(AGE.keys()), "zh": tuple(AGE.values())},
    "pitch": {"en": tuple(PITCH.keys()), "zh": tuple(PITCH.values())},
    "style": {"en": tuple(STYLE.keys()), "zh": tuple(STYLE.values())},
    "accent": {"en": tuple(sorted(ACCENTS_EN)), "zh": ()},
    "dialect": {"en": (), "zh": tuple(sorted(DIALECTS_ZH))},
}

_VALID_CATEGORIES_SUMMARY = (
    "Valid categories: "
    f"gender ({', '.join(GENDER)}), "
    f"age ({', '.join(AGE)}), "
    f"pitch ({', '.join(PITCH)}), "
    f"style ({', '.join(STYLE)}), "
    f"EN accents ({', '.join(sorted(ACCENTS_EN))}), "
    f"ZH dialects ({', '.join(sorted(DIALECTS_ZH))})."
)


def _normalize_token(raw: str) -> str:
    stripped = raw.strip()
    if _ZH_RE.search(stripped):
        return stripped
    return stripped.lower()


def validate_instruct(instruct: str, *, target_zh: bool | None = None) -> str:
    """Validate and canonicalize an OmniVoice closed-vocabulary instruct string."""
    if not isinstance(instruct, str):
        raise VoiceValidationError(
            f"Voice design instruct must be a string, got {type(instruct).__name__}."
        )

    parts = [part.strip() for part in _TOKEN_SPLIT_RE.split(instruct) if part.strip()]
    if not parts:
        raise VoiceValidationError("Voice design instruct cannot be empty.")

    tokens = [_normalize_token(part) for part in parts]

    unknown_msgs: list[str] = []
    for tok in tokens:
        if tok not in ALL_VALID_TOKENS:
            matches = difflib.get_close_matches(tok, _SORTED_VALID_TOKENS, n=1, cutoff=0.6)
            if matches:
                unknown_msgs.append(f"{tok!r} (did you mean {matches[0]!r}?)")
            else:
                unknown_msgs.append(
                    f"{tok!r} (unsupported; OmniVoice uses a closed vocabulary with no emotion adjectives)"
                )

    if unknown_msgs:
        raise VoiceValidationError(
            f"Invalid voice design token(s): {'; '.join(unknown_msgs)}. {_VALID_CATEGORIES_SUMMARY}"
        )

    found_accents = [tok for tok in tokens if tok in ACCENTS_EN]
    found_dialects = [tok for tok in tokens if tok in DIALECTS_ZH]
    if found_accents and found_dialects:
        raise VoiceValidationError(
            f"Cannot mix English accent ({', '.join(found_accents)}) with "
            f"Chinese dialect ({', '.join(found_dialects)})."
        )

    by_category: dict[str, list[str]] = {}
    for tok in tokens:
        cat = _TOKEN_CATEGORY[tok]
        by_category.setdefault(cat, []).append(tok)

    for cat, cat_tokens in by_category.items():
        if len(cat_tokens) > 1:
            raise VoiceValidationError(
                f"Conflicting tokens in '{cat}' category: {', '.join(repr(t) for t in cat_tokens)}. "
                f"Only one '{cat}' attribute is permitted."
            )

    if found_dialects:
        use_zh = True
    elif found_accents:
        use_zh = False
    elif target_zh is not None:
        use_zh = target_zh
    else:
        use_zh = all(_ZH_RE.search(tok) is not None for tok in tokens)

    if use_zh:
        unified = [_EN_TO_ZH.get(tok, tok) for tok in tokens]
        return "\uff0c".join(unified)

    unified = [_ZH_TO_EN.get(tok, tok) for tok in tokens]
    return ", ".join(unified)


def _is_english_language(language: str | None) -> bool | None:
    if language is None or not language.strip():
        return None
    norm = language.strip().lower().replace("_", "-")
    return norm in {"en", "eng", "english"} or norm.startswith("en-")


def _is_chinese_language(language: str | None) -> bool | None:
    if language is None or not language.strip():
        return None
    norm = language.strip().lower().replace("_", "-")
    return norm in {"zh", "zho", "chi", "chinese", "mandarin", "cmn"} or norm.startswith(
        ("zh-", "cmn-")
    )


def adapt_instruct_for_language(instruct: str | None, language: str | None) -> str | None:
    """Adapt a validated instruct string for ``language`` by stripping conflicting accent/dialect."""
    if instruct is None:
        return None

    canonical = validate_instruct(instruct)
    if language is None or not language.strip():
        return canonical

    is_en = _is_english_language(language)
    is_zh = _is_chinese_language(language)

    tokens = [_normalize_token(part) for part in _TOKEN_SPLIT_RE.split(canonical) if part.strip()]
    filtered: list[str] = []
    for tok in tokens:
        if tok in ACCENTS_EN and is_en is False:
            continue
        if tok in DIALECTS_ZH and is_zh is False:
            continue
        filtered.append(tok)

    if not filtered:
        return None

    return validate_instruct(", ".join(filtered))


_PRESET_SPECS: tuple[tuple[str, str, str, str], ...] = (
    # 8 EN Auto-Cycle Presets
    (
        "host_male",
        "male, middle-aged, moderate pitch, american accent",
        "en",
        "Warm conversational male host with American accent",
    ),
    (
        "cohost_female",
        "female, young adult, moderate pitch, british accent",
        "en",
        "Clear engaging female co-host with British accent",
    ),
    (
        "deep_male",
        "male, middle-aged, low pitch, british accent",
        "en",
        "Deep authoritative male voice with British accent",
    ),
    (
        "bright_female",
        "female, young adult, high pitch, american accent",
        "en",
        "Energetic bright female voice with American accent",
    ),
    (
        "australian_male",
        "male, young adult, low pitch, australian accent",
        "en",
        "Relaxed low-pitched male voice with Australian accent",
    ),
    (
        "canadian_female",
        "female, middle-aged, low pitch, canadian accent",
        "en",
        "Steady mature female voice with Canadian accent",
    ),
    (
        "elder_narrator",
        "male, elderly, very low pitch, british accent",
        "en",
        "Wise resonant elder narrator with British accent",
    ),
    (
        "indian_host",
        "female, young adult, moderate pitch, indian accent",
        "en",
        "Crisp articulate female host with Indian accent",
    ),
    # 6 Language-Neutral Auto-Cycle Presets (accent-free)
    (
        "neutral_male_1",
        "male, middle-aged, moderate pitch",
        "neutral",
        "Language-neutral middle-aged male voice (moderate pitch)",
    ),
    (
        "neutral_female_1",
        "female, young adult, moderate pitch",
        "neutral",
        "Language-neutral young adult female voice (moderate pitch)",
    ),
    (
        "neutral_male_2",
        "male, middle-aged, low pitch",
        "neutral",
        "Language-neutral middle-aged male voice (low pitch)",
    ),
    (
        "neutral_female_2",
        "female, young adult, high pitch",
        "neutral",
        "Language-neutral young adult female voice (high pitch)",
    ),
    (
        "neutral_male_3",
        "male, young adult, low pitch",
        "neutral",
        "Language-neutral young adult male voice (low pitch)",
    ),
    (
        "neutral_female_3",
        "female, middle-aged, low pitch",
        "neutral",
        "Language-neutral middle-aged female voice (low pitch)",
    ),
    # 3 Named Specialty Presets
    (
        "whisper_female",
        "female, young adult, whisper",
        "specialty",
        "Intimate whispered young adult female voice",
    ),
    (
        "zh_male",
        "\u7537\uff0c\u4e2d\u5e74\uff0c\u4f4e\u97f3\u8c03",
        "specialty",
        "Chinese middle-aged low-pitch male voice",
    ),
    (
        "zh_female",
        "\u5973\uff0c\u9752\u5e74\uff0c\u4e2d\u97f3\u8c03",
        "specialty",
        "Chinese young adult moderate-pitch female voice",
    ),
)

VOICE_PRESETS: Mapping[str, VoicePreset] = {
    name: VoicePreset(
        name=name,
        instruct=validate_instruct(instruct),
        category=category,  # type: ignore[arg-type]
        description=description,
    )
    for name, instruct, category, description in _PRESET_SPECS
}

if frozenset(VOICE_PRESETS.keys()) != BUILTIN_PRESET_NAMES:  # pragma: no cover
    raise RuntimeError("VOICE_PRESETS keys out of sync with config.BUILTIN_PRESET_NAMES")


__all__ = [
    "ACCENTS_EN",
    "AGE",
    "ALL_VALID_TOKENS",
    "CLOSED_VOCAB_CATEGORIES",
    "DIALECTS_ZH",
    "GENDER",
    "NONVERBAL_TAGS",
    "PITCH",
    "STYLE",
    "VOICE_PRESETS",
    "adapt_instruct_for_language",
    "validate_instruct",
]
