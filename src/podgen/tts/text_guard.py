"""Text metrics, tag-safe chunking, 3-tier anchor selection, and seed guards.

Zero ``torch`` or ``omnivoice`` imports are permitted in this module.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal

from podgen.models import ScriptTurn
from podgen.parser import (
    BRACKET_SPAN_RE,
    CJK_RE,
    NONVERBAL_TAGS,
    SENTENCE_OR_CLAUSE_PUNCT_RE,
    is_valid_cmu_bracket,
)

PINYIN_SPAN_RE = re.compile(r"[A-Za-z]+[1-5]")
_SENTENCE_SPLIT_RE = re.compile(
    r"(?:(?<=[\u3002\uff01\uff1f])|(?<=[.!?])(?=\s|$|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]))"
)
_CLAUSE_SPLIT_RE = re.compile(
    r"(?:(?<=[\uff0c\uff1b\uff1a\u3001\u2014])|(?<=[,;:])(?=\s|$|[\u4e00-\u9fff\u3040-\u30ff\uac00-\ud7af]))"
)

_LANG_ALIASES: dict[str, str] = {
    "en": "en",
    "eng": "en",
    "english": "en",
    "zh": "zh",
    "zho": "zh",
    "chi": "zh",
    "chinese": "zh",
    "mandarin": "zh",
    "cmn": "zh",
    "es": "es",
    "spa": "es",
    "spanish": "es",
    "fr": "fr",
    "fra": "fr",
    "fre": "fr",
    "french": "fr",
    "de": "de",
    "deu": "de",
    "ger": "de",
    "german": "de",
    "ja": "ja",
    "jp": "ja",
    "jpn": "ja",
    "japanese": "ja",
    "ko": "ko",
    "kr": "ko",
    "kor": "ko",
    "korean": "ko",
    "pt": "pt",
    "por": "pt",
    "portuguese": "pt",
    "hi": "hi",
    "hin": "hi",
    "hindi": "hi",
    "ar": "ar",
    "ara": "ar",
    "arabic": "ar",
    "ru": "ru",
    "rus": "ru",
    "russian": "ru",
    "it": "it",
    "ita": "it",
    "italian": "it",
}

CALIBRATION_PHRASES: dict[str, str] = {
    "en": (
        "Good afternoon everyone, and welcome back to today's discussion on "
        "clear sound engineering and storytelling."
    ),
    "zh": (
        "\u5927\u5bb6\u597d\uff0c\u6b22\u8fce\u6765\u5230\u4eca\u5929\u7684\u64ad\u5ba2\u8282\u76ee\uff0c"
        "\u6211\u4eec\u5c06\u4e00\u8d77\u63a2\u8ba8\u6e05\u6670\u7a33\u5b9a\u7684\u97f3\u9891\u5236\u4f5c\u4e0e\u6545\u4e8b\u8bb2\u8ff0\u6280\u5de7\u3002"
    ),
    "es": (
        "Muy buenas tardes a todos y bienvenidos a nuestra conversación sobre "
        "tecnología, sonido y buenas historias."
    ),
    "fr": (
        "Bonjour à tous et bienvenue dans notre émission consacrée à la "
        "création sonore et aux récits captivants."
    ),
    "de": (
        "Guten Tag zusammen und herzlich willkommen zu unserem heutigen Gespräch "
        "über klare Audioproduktion und spannende Themen."
    ),
    "ja": (
        "皆さんこんにちは、本日のポッドキャストへようこそ。"
        "本日は明瞭な音声制作と物語の魅力についてお話しします。"
    ),
    "ko": (
        "안녕하세요 여러분, 오늘 팟캐스트에 오신 것을 환영합니다. "
        "오늘은 선명한 오디오 제작과 흥미로운 이야기를 나누어 보겠습니다."
    ),
    "pt": (
        "Olá a todos e sejam muito bem-vindos ao nosso episódio de hoje "
        "sobre produção sonora e boas histórias."
    ),
    "hi": (
        "नमस्कार दोस्तों, आज के पॉडकास्ट में आपका स्वागत है जहाँ हम स्पष्ट ध्वनि और रोचक कहानियों पर चर्चा करेंगे।"
    ),
    "ar": (
        "مرحباً بكم جميعاً في حلقة اليوم، حيث نتحدث عن هندسة الصوت الواضحة وسرد القصص بأسلوب ممتع."
    ),
    "ru": (
        "Добрый день всем слушателям, добро пожаловать в наш сегодняшний "
        "выпуск о качественном звуке и интересных историях."  # noqa: RUF001
    ),
    "it": (
        "Buongiorno a tutti e benvenuti alla puntata di oggi dedicata alla "
        "produzione audio chiara e alle storie interessanti."
    ),
}


@dataclass(frozen=True)
class AnchorSelection:
    """Selected anchor text and provenance for speaker voice locking."""

    text: str
    language: str | None
    source_turn_index: int | None
    is_calibration: bool
    tier: Literal["tier1", "tier2a", "tier2b", "tier3"]


def normalize_language_code(language: str | None) -> str | None:
    """Normalize BCP-47/POSIX tags or language names to lowercase primary ISO codes."""
    if language is None:
        return None
    cleaned = language.strip()
    if not cleaned:
        return None
    base = cleaned.split(".", 1)[0].split("@", 1)[0].strip().lower()
    if base in _LANG_ALIASES:
        return _LANG_ALIASES[base]
    primary = base.replace("_", "-").split("-", 1)[0].strip()
    return _LANG_ALIASES.get(primary, primary or None)


def strip_bracket_tags(text: str) -> str:
    """Remove all ``[...]`` bracket spans and normalize surrounding whitespace."""
    return " ".join(BRACKET_SPAN_RE.sub(" ", text).split()).strip()


def _is_atomic_bracket_span(span: str) -> bool:
    """Return True if ``span`` is a whitespace/CJK-free tag or a valid CMU ARPAbet bracket."""
    if is_valid_cmu_bracket(span):
        return True
    return not any(ch.isspace() for ch in span) and CJK_RE.search(span) is None


def _plain_for_metrics(text: str) -> str:
    return BRACKET_SPAN_RE.sub(
        lambda m: " " if _is_atomic_bracket_span(m.group(0)) else m.group(0),
        text,
    ).strip()


def is_cjk_text(text: str) -> bool:
    """Return True if non-bracket text is >= 30% CJK characters."""
    plain = _plain_for_metrics(text)
    cjk_count = len(CJK_RE.findall(plain))
    non_ws_count = sum(1 for ch in plain if not ch.isspace())
    return non_ws_count > 0 and (cjk_count / non_ws_count) >= 0.30


def count_words(text: str) -> int:
    """Count alphanumeric words outside ``[...]`` spans (aligned with parser.py)."""
    plain = _plain_for_metrics(text)
    return sum(1 for tok in plain.split() if any(ch.isalnum() for ch in tok))


def count_cjk_chars(text: str) -> int:
    """Count CJK characters outside ``[...]`` spans (aligned with parser.py)."""
    plain = _plain_for_metrics(text)
    return len(CJK_RE.findall(plain))


def has_short_nonverbal_tag(text: str) -> bool:
    """Return True if a turn with a non-verbal tag has <8 non-tag words (<16 CJK chars)."""
    spans = BRACKET_SPAN_RE.findall(text)
    if not any(span in NONVERBAL_TAGS for span in spans):
        return False
    if is_cjk_text(text):
        return count_cjk_chars(text) < 16
    return count_words(text) < 8


def has_leading_cmu_bracket(text: str) -> bool:
    """Return True if ``text.lstrip()`` starts with a valid CMU ARPAbet bracket (k2-fsa/OmniVoice#310)."""
    leading = text.lstrip()
    match = BRACKET_SPAN_RE.match(leading)
    return match is not None and is_valid_cmu_bracket(match.group(0))


def is_unpunctuated_long_text(
    text: str,
    *,
    max_words: int = 35,
    max_cjk_chars: int = 65,
) -> bool:
    """Return True if ``text`` exceeds chunk bounds and lacks sentence/clause punctuation."""
    plain = _plain_for_metrics(text)
    is_long = (
        (count_cjk_chars(text) > max_cjk_chars)
        if is_cjk_text(text)
        else (count_words(text) > max_words)
    )
    return is_long and SENTENCE_OR_CLAUSE_PUNCT_RE.search(plain) is None


def is_clean_anchor_text(text: str) -> bool:
    """Return True iff ``text`` contains zero bracket spans or unmatched brackets."""
    return (
        bool(text.strip())
        and BRACKET_SPAN_RE.search(text) is None
        and "[" not in text
        and "]" not in text
    )


def _within_anchor_bounds(text: str) -> bool:
    if is_cjk_text(text):
        return 18 <= count_cjk_chars(text) <= 65
    return 10 <= count_words(text) <= 35


def _exceeds_anchor_bounds(text: str) -> bool:
    if is_cjk_text(text):
        return count_cjk_chars(text) > 65
    return count_words(text) > 35


def _protected_intervals(text: str) -> list[tuple[int, int]]:
    intervals: list[tuple[int, int]] = []
    for m in BRACKET_SPAN_RE.finditer(text):
        if _is_atomic_bracket_span(m.group(0)):
            intervals.append((m.start(), m.end()))
    for m in PINYIN_SPAN_RE.finditer(text):
        intervals.append((m.start(), m.end()))
    intervals.sort()
    return intervals


def _inside_protected(pos: int, intervals: Sequence[tuple[int, int]]) -> bool:
    for start, end in intervals:
        if start < pos < end:
            return True
        if start >= pos:
            break
    return False


def _split_outside_protected(text: str, pattern: re.Pattern[str]) -> list[str]:
    intervals = _protected_intervals(text)
    split_points: list[int] = []
    for match in pattern.finditer(text):
        pos = match.start()
        if 0 < pos < len(text) and not _inside_protected(pos, intervals):
            split_points.append(pos)

    if not split_points:
        stripped = text.strip()
        return [stripped] if stripped else []

    parts: list[str] = []
    last = 0
    for pos in split_points:
        seg = text[last:pos].strip()
        if seg:
            parts.append(seg)
        last = pos
    tail = text[last:].strip()
    if tail:
        parts.append(tail)
    return parts


def _fits_limit(text: str, *, use_cjk: bool, max_words: int, max_cjk_chars: int) -> bool:
    if use_cjk:
        return count_cjk_chars(text) <= max_cjk_chars
    return count_words(text) <= max_words


def _tokenize_protected_whitespace(text: str) -> list[str]:
    """Split on whitespace while keeping atomic ``[...]`` spans intact."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        while i < n and text[i].isspace():
            i += 1
        if i >= n:
            break
        start = i
        while i < n and not text[i].isspace():
            if text[i] == "[":
                m_br = BRACKET_SPAN_RE.match(text, i)
                if m_br is not None and _is_atomic_bracket_span(m_br.group(0)):
                    i = m_br.end()
                    continue
            i += 1
        tokens.append(text[start:i])
    return tokens


def _tokenize_cjk_atomic(text: str) -> list[str]:
    """Tokenize CJK-heavy text without splitting atomic ``[...]`` spans or ``[A-Za-z]+[1-5]`` pinyin."""
    tokens: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i].isspace():
            i += 1
            continue
        if text[i] == "[":
            m_br = BRACKET_SPAN_RE.match(text, i)
            if m_br is not None and _is_atomic_bracket_span(m_br.group(0)):
                tokens.append(m_br.group(0))
                i = m_br.end()
                continue
            tokens.append("[")
            i += 1
            continue
        m_py = PINYIN_SPAN_RE.match(text, i)
        if m_py is not None:
            tokens.append(m_py.group(0))
            i = m_py.end()
            continue
        if CJK_RE.match(text[i]):
            tok = text[i]
            i += 1
            while (
                i < n
                and text[i] in "\uff0c\u3002\uff01\uff1f\uff1b\uff1a\u3001,.!?;:\"'”\u2019\uff09)"
            ):
                tok += text[i]
                i += 1
            tokens.append(tok)
            continue
        start = i
        while i < n and not text[i].isspace() and text[i] != "[" and not CJK_RE.match(text[i]):
            if PINYIN_SPAN_RE.match(text, i) and i > start:
                break
            i += 1
        tokens.append(text[start:i])
    return tokens


def _join_segments(segments: Sequence[str], *, use_cjk: bool) -> str:
    if not segments:
        return ""
    if use_cjk:
        out = segments[0]
        for seg in segments[1:]:
            if not out or not seg:
                continue
            needs_space = (
                out[-1].isascii() and out[-1].isalnum() and seg[0].isascii() and seg[0].isalnum()
            )
            out += (" " + seg) if needs_space else seg
        return out
    return " ".join(segments)


def _split_atomic_to_fit(
    segment: str,
    *,
    use_cjk: bool,
    max_words: int,
    max_cjk_chars: int,
) -> list[str]:
    tokens = _tokenize_cjk_atomic(segment) if use_cjk else _tokenize_protected_whitespace(segment)
    if not tokens:
        return []
    chunks: list[str] = []
    current: list[str] = []
    for tok in tokens:
        candidate = _join_segments([*current, tok], use_cjk=use_cjk)
        if current and not _fits_limit(
            candidate, use_cjk=use_cjk, max_words=max_words, max_cjk_chars=max_cjk_chars
        ):
            chunks.append(_join_segments(current, use_cjk=use_cjk))
            current = [tok]
        else:
            current.append(tok)
    if current:
        chunks.append(_join_segments(current, use_cjk=use_cjk))
    return chunks


def _pack_segments(
    segments: Sequence[str],
    *,
    use_cjk: bool,
    max_words: int,
    max_cjk_chars: int,
    allow_clause_fallback: bool,
) -> list[str]:
    chunks: list[str] = []
    current: list[str] = []

    for seg in segments:
        if not seg:
            continue
        if not _fits_limit(seg, use_cjk=use_cjk, max_words=max_words, max_cjk_chars=max_cjk_chars):
            if current:
                chunks.append(_join_segments(current, use_cjk=use_cjk))
                current = []
            if allow_clause_fallback:
                clauses = _split_outside_protected(seg, _CLAUSE_SPLIT_RE)
                if len(clauses) > 1:
                    chunks.extend(
                        _pack_segments(
                            clauses,
                            use_cjk=use_cjk,
                            max_words=max_words,
                            max_cjk_chars=max_cjk_chars,
                            allow_clause_fallback=False,
                        )
                    )
                    continue
            chunks.extend(
                _split_atomic_to_fit(
                    seg,
                    use_cjk=use_cjk,
                    max_words=max_words,
                    max_cjk_chars=max_cjk_chars,
                )
            )
            continue

        candidate = _join_segments([*current, seg], use_cjk=use_cjk)
        if current and not _fits_limit(
            candidate, use_cjk=use_cjk, max_words=max_words, max_cjk_chars=max_cjk_chars
        ):
            chunks.append(_join_segments(current, use_cjk=use_cjk))
            current = [seg]
        else:
            current.append(seg)

    if current:
        chunks.append(_join_segments(current, use_cjk=use_cjk))
    return chunks


def chunk_long_text(
    text: str,
    *,
    max_words: int = 35,
    max_cjk_chars: int = 65,
) -> list[str]:
    """Split text exceeding chunk limits at sentence -> clause -> word/char boundaries.

    Never splits inside ``[...]`` tags/CMU brackets or ``[A-Za-z]+[1-5]`` pinyin tokens.
    """
    stripped = text.strip()
    if not stripped:
        return []

    use_cjk = is_cjk_text(stripped)
    if _fits_limit(stripped, use_cjk=use_cjk, max_words=max_words, max_cjk_chars=max_cjk_chars):
        return [stripped]

    sentences = _split_outside_protected(stripped, _SENTENCE_SPLIT_RE)
    return _pack_segments(
        sentences,
        use_cjk=use_cjk,
        max_words=max_words,
        max_cjk_chars=max_cjk_chars,
        allow_clause_fallback=True,
    )


def _extract_leading_anchor_prefix(text: str) -> str:
    """Extract a 10..35 word (or 18..65 CJK char) leading prefix from a long clean turn."""
    use_cjk = is_cjk_text(text)
    sentences = _split_outside_protected(text.strip(), _SENTENCE_SPLIT_RE)

    chosen: list[str] = []
    for sent in sentences[:2]:
        candidate = _join_segments([*chosen, sent], use_cjk=use_cjk)
        if _within_anchor_bounds(candidate):
            chosen.append(sent)
            continue
        if not chosen and _exceeds_anchor_bounds(candidate):
            clauses = _split_outside_protected(sent, _CLAUSE_SPLIT_RE)
            clause_buf: list[str] = []
            for cl in clauses:
                cl_cand = _join_segments([*clause_buf, cl], use_cjk=use_cjk)
                if _exceeds_anchor_bounds(cl_cand):
                    break
                clause_buf.append(cl)
            if clause_buf:
                cl_joined = _join_segments(clause_buf, use_cjk=use_cjk)
                if _within_anchor_bounds(cl_joined):
                    return cl_joined
            sub_chunks = chunk_long_text(sent, max_words=30, max_cjk_chars=55)
            if sub_chunks:
                return sub_chunks[0]
        if chosen:
            break
        chosen.append(sent)

    prefix = _join_segments(chosen, use_cjk=use_cjk)
    if _exceeds_anchor_bounds(prefix):
        sub_chunks = chunk_long_text(prefix, max_words=30, max_cjk_chars=55)
        if sub_chunks:
            return sub_chunks[0]
    return prefix


def _primary_language(
    speaker_turns: Sequence[tuple[int, ScriptTurn]],
    default_language: str | None,
) -> str | None:
    langs = [
        turn.language if turn.language is not None else default_language
        for _, turn in speaker_turns
    ]
    non_null = [lang for lang in langs if lang is not None]
    if not non_null:
        return default_language
    counts = Counter(non_null)
    return counts.most_common(1)[0][0]


def select_anchor_for_speaker(
    turns: Sequence[ScriptTurn],
    language: str | None = None,
    *,
    speaker: str | None = None,
) -> AnchorSelection:
    """Select a clean, language-native anchor text for speaker voice locking (3-tier)."""
    indexed_turns: list[tuple[int, ScriptTurn]] = [
        (idx, turn) for idx, turn in enumerate(turns) if speaker is None or turn.speaker == speaker
    ]

    if indexed_turns:
        first_idx, first_turn = indexed_turns[0]
        first_lang = first_turn.language if first_turn.language is not None else language
        # Tier 1: Turn 1 is clean and within ideal bounds.
        if is_clean_anchor_text(first_turn.text) and _within_anchor_bounds(first_turn.text):
            return AnchorSelection(
                text=first_turn.text,
                language=first_lang,
                source_turn_index=first_idx,
                is_calibration=False,
                tier="tier1",
            )

        primary_lang = _primary_language(indexed_turns, language)
        primary_norm = normalize_language_code(primary_lang)

        # Tier 2a: Lookahead first clean turn in bounds (preferring primary language).
        for idx, turn in indexed_turns[1:]:
            t_lang = turn.language if turn.language is not None else language
            if (
                normalize_language_code(t_lang) == primary_norm
                and is_clean_anchor_text(turn.text)
                and _within_anchor_bounds(turn.text)
            ):
                return AnchorSelection(
                    text=turn.text,
                    language=t_lang,
                    source_turn_index=idx,
                    is_calibration=False,
                    tier="tier2a",
                )
        for idx, turn in indexed_turns[1:]:
            t_lang = turn.language if turn.language is not None else language
            if is_clean_anchor_text(turn.text) and _within_anchor_bounds(turn.text):
                return AnchorSelection(
                    text=turn.text,
                    language=t_lang,
                    source_turn_index=idx,
                    is_calibration=False,
                    tier="tier2a",
                )

        # Tier 2b: Leading sentence/clause prefix of first clean turn that exceeds bounds.
        for _, turn in indexed_turns:
            if is_clean_anchor_text(turn.text) and _exceeds_anchor_bounds(turn.text):
                t_lang = turn.language if turn.language is not None else language
                prefix = _extract_leading_anchor_prefix(turn.text)
                if prefix and not _exceeds_anchor_bounds(prefix):
                    return AnchorSelection(
                        text=prefix,
                        language=t_lang,
                        source_turn_index=None,
                        is_calibration=True,
                        tier="tier2b",
                    )
    else:
        primary_lang = language

    # Tier 3: Multilingual calibration phrase table or native speaker-turn concatenation.
    eff_lang = primary_lang
    norm_lang = normalize_language_code(eff_lang)
    if norm_lang is None:
        # Infer zh if turns are predominantly CJK, else default to English calibration phrase.
        if indexed_turns and any(is_cjk_text(t.text) for _, t in indexed_turns):
            return AnchorSelection(
                text=CALIBRATION_PHRASES["zh"],
                language="zh",
                source_turn_index=None,
                is_calibration=True,
                tier="tier3",
            )
        return AnchorSelection(
            text=CALIBRATION_PHRASES["en"],
            language=eff_lang,
            source_turn_index=None,
            is_calibration=True,
            tier="tier3",
        )

    if norm_lang in CALIBRATION_PHRASES:
        return AnchorSelection(
            text=CALIBRATION_PHRASES[norm_lang],
            language=eff_lang,
            source_turn_index=None,
            is_calibration=True,
            tier="tier3",
        )

    # Unsupported language among the remaining 634 OmniVoice languages: concatenate native turns.
    cleaned_snippets = [strip_bracket_tags(turn.text) for _, turn in indexed_turns]
    cleaned_snippets = [s for s in cleaned_snippets if s]
    if cleaned_snippets:
        joined = ". ".join(cleaned_snippets)
        use_cjk = is_cjk_text(joined)
        base = joined
        if use_cjk:
            if count_cjk_chars(base) > 0:
                sep = (
                    "" if base.endswith(("\u3002", "\uff01", "\uff1f", ".", "!", "?")) else "\u3002"
                )
                while count_cjk_chars(joined) < 18:
                    joined = f"{joined}{sep}{base}"
        elif count_words(base) > 0:
            sep = " " if base.endswith((".", "!", "?", "\u3002", "\uff01", "\uff1f")) else ". "
            while count_words(joined) < 10:
                joined = f"{joined}{sep}{base}"
        if _exceeds_anchor_bounds(joined):
            chunks = chunk_long_text(joined, max_words=35, max_cjk_chars=65)
            joined = chunks[0] if chunks else joined
        return AnchorSelection(
            text=joined,
            language=eff_lang,
            source_turn_index=None,
            is_calibration=True,
            tier="tier3",
        )

    return AnchorSelection(
        text=CALIBRATION_PHRASES["en"],
        language=eff_lang,
        source_turn_index=None,
        is_calibration=True,
        tier="tier3",
    )


def derive_anchor_seed(base_seed: int, speaker: str) -> int:
    """Derive a content-stable, index-independent 31-bit anchor seed."""
    digest = hashlib.sha256(f"{base_seed}:{speaker}:anchor".encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


def derive_turn_seed(
    base_seed: int,
    speaker: str,
    text: str,
    occurrence_index: int = 0,
    *,
    attempt: int = 0,
) -> int:
    """Derive a content-stable 31-bit per-turn seed independent of absolute turn index.

    When ``attempt == 0`` (the default), hashes the exact v2.0 input
    ``"{base_seed}:{speaker}:{text}:{occurrence_index}"`` to preserve full cache and
    seed compatibility. Retry attempts (``attempt > 0``) append ``":attempt={attempt}"``.
    """
    if isinstance(attempt, bool) or not isinstance(attempt, int) or attempt < 0:
        raise ValueError(f"attempt must be a non-negative integer, got {attempt!r}.")
    key = (
        f"{base_seed}:{speaker}:{text}:{occurrence_index}"
        if attempt == 0
        else f"{base_seed}:{speaker}:{text}:{occurrence_index}:attempt={attempt}"
    )
    digest = hashlib.sha256(key.encode()).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


__all__ = [
    "CALIBRATION_PHRASES",
    "PINYIN_SPAN_RE",
    "AnchorSelection",
    "chunk_long_text",
    "count_cjk_chars",
    "count_words",
    "derive_anchor_seed",
    "derive_turn_seed",
    "has_leading_cmu_bracket",
    "has_short_nonverbal_tag",
    "is_cjk_text",
    "is_clean_anchor_text",
    "is_unpunctuated_long_text",
    "normalize_language_code",
    "select_anchor_for_speaker",
    "strip_bracket_tags",
]
