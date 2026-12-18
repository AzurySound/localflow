"""Deterministic anti-hallucination filter for Whisper ASR transcripts."""

from __future__ import annotations

import re
from collections import Counter

# Inline subtitle credit patterns often emitted by Whisper on silent/breath pauses
_INLINE_CREDIT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"(?:Субтитры\s+(?:сделал|создавал|подготовил|добавил|подогнал|перев[её]л|написал)\s+"
        r"(?:Dima\s*Torzok|DimaTorzok|Дима\s*Т[оа]рз[оа]к|Дима\s*Тромозок|Amara\.org|[\w.-]{2,32})"
        r"|(?:Dima\s*Torzok|DimaTorzok)\s+сделал\s+субтитры)"
        r"[.!?…,:;\s]*",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"(?:Редактор\s+субтитров|Корректор\s+субтитров)\s+[\w.-]+(?:\s+[\w.-]+)?[.!?…,:;\s]*",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"(?:А\.?\s*Семкин\s+)?Корректор\s+А\.?\s*Егорова[.!?…,:;\s]*",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"(?:^|\s)А\.?\s*(?:Егорова|Семкин)(?=$|[\s,.!?…])[.!?…,:;\s]*",
        re.IGNORECASE | re.UNICODE,
    ),
    re.compile(
        r"(?:Subtitles?\s+(?:by|made\s+by|prepared\s+by)|Captioned\s+by)\s+[\w.-]+(?:\s+[\w.-]+)?[.!?…,:;\s]*",
        re.IGNORECASE,
    ),
    re.compile(r"\bAmara\.org\b[.!?…,:;\s]*", re.IGNORECASE),
    re.compile(r"(?:\[|\b)ДИНАМИЧЕСКАЯ\s+МУЗЫКА(?:\]|\b)[.!?…,:;\s]*", re.IGNORECASE | re.UNICODE),
)

_QUOTE_CONTEXT_RE = re.compile(
    r"(?:например|example|вроде|скажем|пишет|цитата|типа|e\.g\.)\s*[:,]?\s*[\"«']?\s*$",
    re.IGNORECASE | re.UNICODE,
)

# Standalone noise / tag tokens
_NOISE_TAG_RE = re.compile(
    r"(?:^|\s)(?:"
    r"\[(?:музыка|смех|аплодисменты|тишина|динамическая\s+музыка|music|applause|laughter|silence|blank_audio)\]"
    r"|\((?:музыка|смех|кашель|вздох|music|cough|sigh|laughter|applause)\)"
    r"|(?:Cough|Sigh|Laughter|Applause|Music|Blank_audio)\."
    r")(?=\s|$|[,.!?])",
    re.IGNORECASE | re.UNICODE,
)

# Isolated interjection / boilerplate phrases (dropped only when they make up the entire segment/text)
_STANDALONE_FILLER_NOISE_RE = re.compile(
    r"^(?:"
    r"hmm+|mm-hmm+|uh+|um+|cough|sigh"
    r"|м+(?:-[мhm]+)+"
    r"|[аэуо]{3,}"
    r"|([а-яёa-z])\.(?:\s+\1\.){2,}"
    r"|продолжение\s+следует"
    r"|спасибо\s+за\s+просмотр|подписывайтесь\s+на\s+канал|ставьте\s+лайки"
    r"|thanks?\s+for\s+watching|thank\s+you\s+for\s+watching"
    r"|please\s+subscribe|like\s+and\s+subscribe|to\s+be\s+continued"
    r")[.!?…\s]*$",
    re.IGNORECASE | re.UNICODE,
)

_WORD_TOKEN_RE = re.compile(r"[a-zа-яё0-9']+", re.IGNORECASE | re.UNICODE)
_CYRILLIC_RE = re.compile(r"[А-ЯЁ]")
_LATIN_LOWER_RE = re.compile(r"[a-z]")

_COMMON_REPEAT_EXEMPT: frozenset[str] = frozenset(
    {
        "да",
        "нет",
        "ну",
        "вот",
        "там",
        "тут",
        "это",
        "так",
        "как",
        "что",
        "всё",
        "все",
        "уже",
        "просто",
        "давай",
        "yes",
        "no",
        "yeah",
        "ok",
        "okay",
    }
)


def _has_cyrillic_caps_spam(text: str) -> bool:
    """Detect gibberish Cyrillic ALL-CAPS bursts (e.g. 'ЗАПЕР, ПРОТЕК, ОРГ...')."""
    tokens = [w.strip(".,!?…:;()\"'«»") for w in text.split()]
    tokens = [w for w in tokens if w]
    if len(tokens) < 3:
        return False
    cyr_caps = [
        w
        for w in tokens
        if len(w) >= 3 and w.isupper() and _CYRILLIC_RE.search(w) and not _LATIN_LOWER_RE.search(w)
    ]
    if len(cyr_caps) < 3:
        return False
    long_caps = sum(1 for w in cyr_caps if len(w) >= 4)
    return long_caps >= 2 or (len(cyr_caps) / len(tokens)) >= 0.40


def _has_repetition_loop(text: str) -> bool:
    """Detect Whisper decoding loops across 1..4-grams."""
    words = _WORD_TOKEN_RE.findall(text.lower())
    n = len(words)
    if n < 4:
        return False

    # Short 1-gram / 2-gram loops (preserving 3-word emphasis like 'Красный, красный, красный.')
    word_counts = Counter(words)
    top_word, top_cnt = word_counts.most_common(1)[0]
    if (
        n >= 4
        and len(top_word) >= 3
        and top_word not in _COMMON_REPEAT_EXEMPT
        and (
            (top_cnt >= 4 and top_cnt / n >= 0.45)
            or (
                top_cnt >= 3
                and top_cnt / n >= 0.50
                and (text.count(",") >= 2 or "..." in text or "…" in text)
            )
        )
    ):
        return True

    if n >= 6:
        bigrams = [tuple(words[i : i + 2]) for i in range(n - 1)]
        bg_counts = Counter(bigrams)
        for bg, bg_cnt in bg_counts.most_common():
            if bg[0] == bg[1] and len(bg[0]) <= 3:
                continue
            if bg_cnt >= 3 and (2 * bg_cnt) / n >= 0.50:
                return True
            break

    if n < 16:
        return False

    covered = [False] * n
    max_3gram_count = 0
    for k in (4, 3):
        grams = [tuple(words[i : i + k]) for i in range(n - k + 1)]
        counts = Counter(grams)
        if k == 3 and counts:
            max_3gram_count = counts.most_common(1)[0][1]
        repeated = {g for g, c in counts.items() if c >= 3}
        for i, gram in enumerate(grams):
            if gram in repeated:
                for pos in range(i, i + k):
                    covered[pos] = True

    ratio = sum(covered) / n
    return ratio >= 0.40 or (max_3gram_count >= 5 and ratio >= 0.30)


def _is_prompt_bleed(text: str, initial_prompt: str, *, stripped_credit: bool = False) -> bool:
    """Detect short comma/ellipsis fragments hallucinated straight from initial_prompt."""
    if not initial_prompt or not initial_prompt.strip():
        return False
    words = _WORD_TOKEN_RE.findall(text.lower())
    if not words or len(words) > 10:
        return False
    prompt_stems = {w[:5] for w in _WORD_TOKEN_RE.findall(initial_prompt.lower()) if len(w) >= 4}
    if not prompt_stems:
        return False
    hits = sum(1 for w in words if len(w) >= 4 and w[:5] in prompt_stems)
    if len(words) == 1:
        return hits == 1 and (stripped_credit or "," in text)
    if hits < 2:
        return False
    has_list_punct = text.count(",") >= 1 or "..." in text or "…" in text
    return (hits / len(words)) >= 0.50 and has_list_punct


def clean_whisper_hallucinations(text: str, *, initial_prompt: str = "") -> str:
    """Strip known Whisper subtitle hallucinations, prompt bleed, and decoding loops."""
    if not text or not text.strip():
        return ""

    if "\ufffd" in text:
        return ""

    out = text.strip()
    if _STANDALONE_FILLER_NOISE_RE.match(out):
        return ""

    stripped_credit = False
    for pat in _INLINE_CREDIT_PATTERNS:
        # Walk matches right-to-left so indices remain valid; preserve explicit user examples ("например, ...")
        matches = list(pat.finditer(out))
        for m in reversed(matches):
            prefix = out[: m.start()]
            if _QUOTE_CONTEXT_RE.search(prefix) or prefix.endswith(('"', "«", "'")):
                continue
            out = (out[: m.start()] + " " + out[m.end() :]).strip()
            stripped_credit = True

    out = _NOISE_TAG_RE.sub(" ", out)
    out = re.sub(r"\s+([,.!?;:])", r"\1", out)
    out = re.sub(r"\s{2,}", " ", out).strip()
    out = re.sub(r"^[,\s]+", "", out).strip()
    if stripped_credit:
        out = re.sub(r"[,\s]+$", "", out).strip()

    if (
        not out
        or _STANDALONE_FILLER_NOISE_RE.match(out)
        or _has_cyrillic_caps_spam(out)
        or _has_repetition_loop(out)
        or _is_prompt_bleed(out, initial_prompt, stripped_credit=stripped_credit)
    ):
        return ""
    return out
