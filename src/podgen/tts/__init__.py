"""OmniVoice-first TTS provider package for PodGen v2.0.

Importing ``podgen.tts`` never imports ``torch``, ``omnivoice``, ``tn``, ``click``,
or ``dotenv``.
"""

from __future__ import annotations

from podgen.tts.base import ProviderCapabilities, TTSProvider, get_provider_capabilities
from podgen.tts.fake import FakeTTSProvider
from podgen.tts.omnivoice import (
    OmniVoiceModelProtocol,
    OmniVoiceProvider,
    resolve_device_and_dtype,
)
from podgen.tts.openai_compat import (
    DEFAULT_OPENAI_BASE_URL,
    DEFAULT_OPENAI_MODEL,
    OPENAI_AUTO_VOICES,
    OPENAI_VOICE_PRESETS,
    OpenAICompatTTSProvider,
)
from podgen.tts.registry import ENTRY_POINT_GROUP, ProviderRegistry
from podgen.tts.text_guard import (
    CALIBRATION_PHRASES,
    PINYIN_SPAN_RE,
    AnchorSelection,
    chunk_long_text,
    count_cjk_chars,
    count_words,
    derive_anchor_seed,
    derive_turn_seed,
    has_leading_cmu_bracket,
    has_short_nonverbal_tag,
    is_cjk_text,
    is_clean_anchor_text,
    is_unpunctuated_long_text,
    normalize_language_code,
    select_anchor_for_speaker,
    strip_bracket_tags,
)
from podgen.tts.voice_design import (
    ACCENTS_EN,
    AGE,
    ALL_VALID_TOKENS,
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

__all__ = [
    "ACCENTS_EN",
    "AGE",
    "ALL_VALID_TOKENS",
    "CALIBRATION_PHRASES",
    "CLOSED_VOCAB_CATEGORIES",
    "DEFAULT_OPENAI_BASE_URL",
    "DEFAULT_OPENAI_MODEL",
    "DIALECTS_ZH",
    "ENTRY_POINT_GROUP",
    "GENDER",
    "NONVERBAL_TAGS",
    "OPENAI_AUTO_VOICES",
    "OPENAI_VOICE_PRESETS",
    "PINYIN_SPAN_RE",
    "PITCH",
    "STYLE",
    "VOICE_PRESETS",
    "AnchorSelection",
    "FakeTTSProvider",
    "OmniVoiceModelProtocol",
    "OmniVoiceProvider",
    "OpenAICompatTTSProvider",
    "ProviderCapabilities",
    "ProviderRegistry",
    "TTSProvider",
    "adapt_instruct_for_language",
    "chunk_long_text",
    "count_cjk_chars",
    "count_words",
    "derive_anchor_seed",
    "derive_turn_seed",
    "get_provider_capabilities",
    "has_leading_cmu_bracket",
    "has_short_nonverbal_tag",
    "is_cjk_text",
    "is_clean_anchor_text",
    "is_unpunctuated_long_text",
    "normalize_language_code",
    "resolve_device_and_dtype",
    "select_anchor_for_speaker",
    "strip_bracket_tags",
    "validate_instruct",
]
