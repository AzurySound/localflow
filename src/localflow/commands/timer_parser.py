"""Deterministic voice command parser for timer commands (RU + EN)."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
import re
from typing import Literal

TimerAction = Literal[
    "set_duration",
    "set_until",
    "pause",
    "resume",
    "stop",
    "add",
    "set_note",
    "start_stopwatch",
    "close",
]


@dataclass(frozen=True, slots=True)
class TimerCommand:
    """Structured timer command parsed from raw ASR transcript."""

    action: TimerAction
    seconds: int | None = None
    hour: int | None = None
    minute: int | None = None
    second: int = 0
    target_time: str | None = None
    note: str | None = None
    new_window: bool = False
    target_note: str | None = None
    color: str | None = None
    raw_text: str = ""


_RU_UNITS: dict[str, int] = {
    "ноль": 0,
    "нуля": 0,
    "нулю": 0,
    "один": 1,
    "одна": 1,
    "одну": 1,
    "одно": 1,
    "одного": 1,
    "два": 2,
    "две": 2,
    "двух": 2,
    "три": 3,
    "трёх": 3,
    "трех": 3,
    "четыре": 4,
    "четырёх": 4,
    "четырех": 4,
    "пять": 5,
    "пяти": 5,
    "шесть": 6,
    "шести": 6,
    "семь": 7,
    "семи": 7,
    "восемь": 8,
    "восьми": 8,
    "девять": 9,
    "девяти": 9,
    "десять": 10,
    "десяти": 10,
    "одиннадцать": 11,
    "одиннадцати": 11,
    "двенадцать": 12,
    "двенадцати": 12,
    "тринадцать": 13,
    "тринадцати": 13,
    "четырнадцать": 14,
    "четырнадцати": 14,
    "пятнадцать": 15,
    "пятнадцати": 15,
    "шестнадцать": 16,
    "шестнадцати": 16,
    "семнадцать": 17,
    "семнадцати": 17,
    "восемнадцать": 18,
    "восемнадцати": 18,
    "девятнадцать": 19,
    "девятнадцати": 19,
}

_RU_TENS: dict[str, int] = {
    "двадцать": 20,
    "двадцати": 20,
    "тридцать": 30,
    "тридцати": 30,
    "сорок": 40,
    "сорока": 40,
    "пятьдесят": 50,
    "пятидесяти": 50,
    "шестьдесят": 60,
    "шестидесяти": 60,
    "семьдесят": 70,
    "семидесяти": 70,
    "восемьдесят": 80,
    "восьмидесяти": 80,
    "девяносто": 90,
    "девяноста": 90,
}

_RU_HUNDREDS: dict[str, int] = {
    "сто": 100,
    "ста": 100,
    "двести": 200,
    "триста": 300,
    "четыреста": 400,
    "пятьсот": 500,
}

_EN_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_EN_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_LEADING_FILLERS_RE = re.compile(
    r"^(?:(?:ну|ээ+|мм+|а|эй|окей|ок|пожалуйста|плиз|слушай|hey|ok|okay|please|um|uh)\b[\s,!.:;-]*)+",
    re.IGNORECASE,
)
_TRAILING_FILLERS_RE = re.compile(
    r"[\s,!.:;-]*(?:\b(?:пожалуйста|плиз|please|ровно)\b[\s,!.:;-]*)+$",
    re.IGNORECASE,
)

_TIMER_WORD_RE = re.compile(
    r"\b(?:таймер\w*|timer|секундомер\w*|stopwatch|помодоро|pomodoro)\b",
    re.IGNORECASE,
)
_PRESET_PHRASE_RE = re.compile(
    r"^(?:короткий\s+перерыв|длинный\s+перерыв|short\s+break|long\s+break)$",
    re.IGNORECASE,
)
_ZASEKI_RE = re.compile(r"^засеки(?:\s+на)?\s+(?P<body>.+)$", re.IGNORECASE)

_NEW_WINDOW_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:(?:открой|создай|добавь|сделай|поставь|запусти)\s+)?(?:новый|новая|новое|еще\s+(?:один|1)|второй|2|дополнительный)\s+"
    r"|"
    r"(?:(?:open|create|add|start|set)\s+)?(?:a\s+)?(?:new|another|second)\s+"
    r")(?=(?:таймер\w*|секундомер\w*|помодоро|timer|stopwatch|pomodoro)\b)",
    re.IGNORECASE,
)

_HOUR_UNIT_RE = r"(?:час(?:а|ов|ик(?:а|ов)?)?|ч|hours?|hrs?|hr|h)"
_MIN_UNIT_RE = r"(?:минут(?:у|ы|а|ок)?|мин|м|minutes?|mins?|min|m)"
_SEC_UNIT_RE = r"(?:секунд(?:у|ы|а)?|сек|с|seconds?|secs?|sec|s)"
_PERIOD_RE = r"(?:утра|дня|вечера|ночи|am|pm|a\.m\.|p\.m\.)"

_DURATION_PART_RE = re.compile(
    rf"(?:(?P<num>\d+)\s*)?(?P<unit>{_HOUR_UNIT_RE}|{_MIN_UNIT_RE}|{_SEC_UNIT_RE})\b",
    re.IGNORECASE,
)

_PAUSE_PATTERNS = (
    re.compile(
        r"^(?:(?:поставь|постави|переведи|нажми|сделай)\s+)?(?:таймер\w*|секундомер\w*)\s+(?:на\s+)?пауз\w*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:приостанови|запаузь|пауза(?:\s+на)?)\s+(?:таймер\w*|секундомер\w*)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:pause|hold)\s+(?:the\s+)?(?:timer|stopwatch)|(?:timer|stopwatch)\s+pause)$",
        re.IGNORECASE,
    ),
)

_PAUSE_TARGET_PATTERNS = (
    re.compile(
        r"^(?:(?:поставь|постави|переведи|нажми|сделай)\s+)?таймер\w*\s+(?P<target>.+?)\s+(?:на\s+)?пауз\w*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:приостанови|запаузь)\s+таймер\w*\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:pause|hold)\s+(?:the\s+)?timer\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
)

_RESUME_PATTERNS = (
    re.compile(
        r"^(?:(?:продолжи|возобнови|верни|запусти\s+снова|сними\s+с\s+паузы)\s+(?:таймер\w*|секундомер\w*)|"
        r"(?:сними\s+)?(?:таймер\w*|секундомер\w*)\s+с\s+паузы|"
        r"(?:таймер\w*|секундомер\w*)\s+(?:продолжи|возобнови|дальше))$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:resume|continue|unpause)\s+(?:the\s+)?(?:timer|stopwatch)|(?:timer|stopwatch)\s+(?:resume|continue))$",
        re.IGNORECASE,
    ),
)

_RESUME_TARGET_PATTERNS = (
    re.compile(
        r"^(?:продолжи|возобнови|верни)\s+таймер\w*\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:сними\s+)?таймер\w*\s+(?P<target>.+?)\s+с\s+паузы$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^таймер\w*\s+(?P<target>.+?)\s+(?:продолжи|возобнови|дальше)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:resume|continue|unpause)\s+(?:the\s+)?timer\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
)

_STOP_PATTERNS = (
    re.compile(
        r"^(?:(?:останови|сбрось|обнули|выключи|отключи|отмени|убери|стоп)\s+(?:таймер\w*|секундомер\w*)|"
        r"(?:таймер\w*|секундомер\w*)\s+(?:стоп|останови|сбрось|выключи|отмени))$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:stop|reset|cancel|clear|disable)\s+(?:the\s+)?(?:timer|stopwatch)|(?:timer|stopwatch)\s+(?:stop|reset|cancel))$",
        re.IGNORECASE,
    ),
)

_STOP_TARGET_PATTERNS = (
    re.compile(
        r"^(?:останови|сбрось|обнули|выключи|отключи|отмени|стоп)\s+таймер\w*\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^таймер\w*\s+(?P<target>.+?)\s+(?:стоп|останови|сбрось|выключи|отмени)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:stop|reset|cancel|clear)\s+(?:the\s+)?timer\s+(?P<target>.+)$",
        re.IGNORECASE,
    ),
)

_CLOSE_PATTERNS = (
    re.compile(
        r"^(?:закрой|удали|закрыть)\s+(?:(?:этот|текущий|активный)\s+)?(?:таймер\w*|секундомер\w*)(?:\s+(?P<target>.+))?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:close|remove)\s+(?:the\s+)?(?:(?:current|active)\s+)?(?:timer|stopwatch)(?:\s+(?P<target>.+))?$",
        re.IGNORECASE,
    ),
)

_STOPWATCH_START_PATTERNS = (
    re.compile(
        r"^(?:(?:включи|запусти|поставь|начни|старт)\s+)?секундомер\w*$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:(?:start|run)\s+)?(?:the\s+)?stopwatch$",
        re.IGNORECASE,
    ),
)

_ADD_PATTERNS = (
    re.compile(
        r"^(?:добавь|прибавь|плюс|продли|увеличь)\s+"
        r"(?:(?:к\s+таймер\w*|таймер\w*)\s+(?:на\s+)?)?"
        r"(?P<body>\d.+?|(?:час|минут|секунд|hour|min|sec)\w*)"
        r"(?:\s+(?:к\s+таймер\w*|на\s+таймер\w*|таймер\w*)(?:\s+(?P<t3>.+?))?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:добавь|прибавь|плюс|продли|увеличь)\s+"
        r"(?:к\s+)?таймер\w*\s+(?P<t1>(?!на\b)\D+?)\s+(?:на\s+)?(?P<body>\d.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^таймер\w*(?:\s+(?P<t1>.+?))?\s+(?:плюс|добавь|продли(?:\s+на)?)\s+(?P<body>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:add|extend)\s+(?:(?:the\s+)?timer(?:\s+(?P<t1>.+?))?\s+(?:by\s+)?)?(?P<body>.+?)"
        r"(?:\s+to\s+(?:the\s+)?timer(?:\s+(?P<t2>.+?))?)?$",
        re.IGNORECASE,
    ),
)

_SUBTRACT_PATTERNS = (
    re.compile(
        r"^(?:убавь|уменьши|отними|вычти|минус|сократи)\s+"
        r"(?:(?:у|из|с)\s+таймер\w*\s+|таймер\w*\s+(?:на\s+)?)?"
        r"(?P<body>\d.+?|(?:час|минут|секунд)\w*)"
        r"(?:\s+(?:у|из|с|на)\s+таймер\w*(?:\s+(?P<t3>.+?))?)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:убавь|уменьши|отними|вычти|минус|сократи)\s+"
        r"(?:(?:у|из|с)\s+)?таймер\w*\s+(?P<t1>(?!на\b)\D+?)\s+(?:на\s+)?(?P<body>\d.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^таймер\w*(?:\s+(?P<t1>(?!минус\b|убавь\b|уменьши\b|сократи\b)\D+?))?\s+(?:минус|убавь|уменьши(?:\s+на)?|сократи(?:\s+на)?)\s+(?P<body>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:subtract|remove|reduce|minus)\s+(?:(?:the\s+)?timer(?:\s+(?P<t1>(?!by\b)\D+?))?\s+(?:by\s+)?)?(?P<body>\d.+?)"
        r"(?:\s+from\s+(?:the\s+)?timer(?:\s+(?P<t2>.+?))?)?$",
        re.IGNORECASE,
    ),
)

_CLEAR_NOTE_PATTERNS = (
    re.compile(
        r"^(?:убери|очисти|удали|сотри|сбрось)\s+(?:подпись|название|метку|пометку|текст)"
        r"(?:\s+(?:у|с|для|из)\s+таймер\w*|\s+таймер\w*)?$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:clear|remove|delete)\s+(?:the\s+)?timer\s+(?:label|name|note)$",
        re.IGNORECASE,
    ),
)

_SET_NOTE_PATTERNS = (
    re.compile(
        r"^(?:подпиши|назови|переименуй)\s+таймер\w*(?:\s+(?:как|подписью))?\s+(?P<note>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:поставь|добавь|установи|измени|смени|задай)\s+(?:подпись|название|метку|пометку)\s+"
        r"(?:для\s+|к\s+|на\s+)?таймер\w*(?:\s+(?:на|как))?\s+(?P<note>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:подпись|название)\s+(?:для\s+)?таймер\w*(?:\s+на)?\s+(?P<note>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:label|name|rename)\s+(?:the\s+)?timer(?:\s+(?:as|to))?\s+(?P<note>.+)$",
        re.IGNORECASE,
    ),
    re.compile(
        r"^(?:set|change)\s+(?:the\s+)?timer\s+(?:label|name|note)(?:\s+to)?\s+(?P<note>.+)$",
        re.IGNORECASE,
    ),
)

_EXPLICIT_NOTE_TAIL_RE = re.compile(
    r"(?:^|\s+)(?:с\s+подписью|подписью|подпись|с\s+названием|названием|название|"
    r"с\s+меткой|с\s+пометкой|with\s+label|labeled|labelled|with\s+note|called|named)\s+(?P<note>.+)$",
    re.IGNORECASE,
)

_CLAUSE_CONNECTORS = frozenset(
    {"и", "а", "но", "чтобы", "потому", "если", "пока", "хотя", "and", "but", "so", "because", "if", "when"}
)

_SET_TIMER_RE = re.compile(
    r"^(?:(?:поставь|установи|включи|запусти|сделай|создай|заведи|обнови|поменяй|переставь)\s+)?таймер\w*"
    r"(?:\s+(?P<prep>на|до|к|в))?\s+(?P<body>.+)$",
    re.IGNORECASE,
)

_SET_TIMER_EN_RE = re.compile(
    r"^(?:(?:set|start|put|create)\s+)?(?:a\s+)?timer"
    r"(?:\s+(?P<prep>for|until|till|at|to))?\s+(?P<body>.+)$",
    re.IGNORECASE,
)

_CLOCK_COLON_RE = re.compile(
    rf"^(?P<h>\d{{1,2}})[:.](?P<m>\d{{2}})(?:\s*(?P<period>{_PERIOD_RE}))?$",
    re.IGNORECASE,
)

_CLOCK_SPACE_RE = re.compile(
    rf"^(?P<h>\d{{1,2}})\s+(?P<m>\d{{2}})(?:\s*(?P<period>{_PERIOD_RE}))?$",
    re.IGNORECASE,
)

_CLOCK_HOURS_RE = re.compile(
    rf"^(?P<h>\d{{1,2}})\s*(?:{_HOUR_UNIT_RE})?(?:\s+(?P<m>\d{{1,2}})\s*(?:{_MIN_UNIT_RE})?)?"
    rf"(?:\s*(?P<period>{_PERIOD_RE}))?$",
    re.IGNORECASE,
)


def _replace_number_words(text: str) -> str:
    """Convert Russian and English number words (including compound tens) into digits."""
    # Pre-handle common fraction phrases
    replacements = (
        (r"\bполчаса\b|\bпол\s+часа\b", "30 минут"),
        (r"\bполминуты\b|\bпол\s+минуты\b", "30 секунд"),
        (r"\bполтора\s+часа\b", "1 час 30 минут"),
        (r"\bполторы\s+минуты\b", "1 минута 30 секунд"),
        (r"\bчетверть\s+часа\b", "15 минут"),
        (r"\bhalf\s+an?\s+hour\b", "30 minutes"),
        (r"\bполночь\b|\bmidnight\b", "00:00"),
        (r"\bполдень\b|\bnoon\b", "12:00"),
    )
    out = text
    for pat, repl in replacements:
        out = re.sub(pat, repl, out, flags=re.IGNORECASE)

    # Normalize English hyphenated tens like twenty-five -> twenty five
    out = re.sub(
        r"\b(twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)-(one|two|three|four|five|six|seven|eight|nine)\b",
        r"\1 \2",
        out,
        flags=re.IGNORECASE,
    )

    tokens = out.split()
    result: list[str] = []
    i = 0
    while i < len(tokens):
        tok = tokens[i]
        # Russian hundreds + optional tens + optional unit
        if tok in _RU_HUNDREDS:
            val = _RU_HUNDREDS[tok]
            i += 1
            if i < len(tokens) and tokens[i] in _RU_TENS:
                val += _RU_TENS[tokens[i]]
                i += 1
                if i < len(tokens) and tokens[i] in _RU_UNITS and _RU_UNITS[tokens[i]] < 10:
                    val += _RU_UNITS[tokens[i]]
                    i += 1
            elif i < len(tokens) and tokens[i] in _RU_UNITS:
                val += _RU_UNITS[tokens[i]]
                i += 1
            result.append(str(val))
            continue

        if tok in _RU_TENS:
            val = _RU_TENS[tok]
            i += 1
            if i < len(tokens) and tokens[i] in _RU_UNITS and 1 <= _RU_UNITS[tokens[i]] <= 9:
                val += _RU_UNITS[tokens[i]]
                i += 1
            result.append(str(val))
            continue

        if tok in _RU_UNITS:
            result.append(str(_RU_UNITS[tok]))
            i += 1
            continue

        if tok in _EN_TENS:
            val = _EN_TENS[tok]
            i += 1
            if i < len(tokens) and tokens[i] in _EN_UNITS and 1 <= _EN_UNITS[tokens[i]] <= 9:
                val += _EN_UNITS[tokens[i]]
                i += 1
            result.append(str(val))
            continue

        if tok in _EN_UNITS:
            result.append(str(_EN_UNITS[tok]))
            i += 1
            continue

        if tok in ("a", "an") and i + 1 < len(tokens) and re.fullmatch(
            rf"(?:{_HOUR_UNIT_RE}|{_MIN_UNIT_RE}|{_SEC_UNIT_RE})", tokens[i + 1], re.IGNORECASE
        ):
            result.append("1")
            i += 1
            continue

        result.append(tok)
        i += 1

    return " ".join(result)


def _normalize_text(raw: str) -> str:
    text = raw.strip().lower().replace("ё", "е")
    # Preserve colons/dots inside HH:MM / HH.MM while removing stray commas/sentence punctuation
    text = re.sub(r"[!?\"'«»()\[\]{}—–]", " ", text)
    text = re.sub(r"(?<!\d)\.(?!\d)", " ", text)
    text = re.sub(r",", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    text = _LEADING_FILLERS_RE.sub("", text).strip()
    text = _TRAILING_FILLERS_RE.sub("", text).strip()
    text = _replace_number_words(text)
    # Remove connector words between duration parts ("1 час и 15 минут" -> "1 час 15 минут")
    text = re.sub(r"(?<=\S)\s+(?:и|and)\s+(?=\S)", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def _apply_day_period(hour: int, period: str | None) -> int | None:
    if hour < 0 or hour > 23:
        return None
    if not period:
        return hour
    p = period.lower().replace(".", "")
    if p in ("дня", "вечера", "pm"):
        if 1 <= hour <= 11:
            return hour + 12
        return hour
    if p in ("утра", "am"):
        if hour == 12:
            return 0
        return hour
    if p == "ночи":
        if hour == 12:
            return 0
        return hour
    return hour


def _compute_until_seconds(hour: int, minute: int, second: int, now: datetime) -> int:
    target = now.replace(hour=hour, minute=minute, second=second, microsecond=0)
    if target <= now:
        target += timedelta(days=1)
    return max(1, int((target - now).total_seconds()))


def _parse_clock_time(body: str, *, allow_bare_hour: bool) -> tuple[int, int] | None:
    text = body.strip()
    for pat in (_CLOCK_COLON_RE, _CLOCK_SPACE_RE):
        m = pat.fullmatch(text)
        if m:
            h = _apply_day_period(int(m.group("h")), m.group("period"))
            mm = int(m.group("m"))
            if h is not None and 0 <= mm <= 59:
                return h, mm

    m = _CLOCK_HOURS_RE.fullmatch(text)
    if m:
        has_hour_word = bool(re.search(_HOUR_UNIT_RE, text, re.IGNORECASE))
        has_min_part = m.group("m") is not None
        has_period = m.group("period") is not None
        if not (allow_bare_hour or has_hour_word or has_min_part or has_period):
            return None
        h = _apply_day_period(int(m.group("h")), m.group("period"))
        mm = int(m.group("m") or 0)
        if h is not None and 0 <= mm <= 59:
            return h, mm
    return None


def _parse_duration_seconds(body: str) -> int | None:
    text = body.strip()
    if not text:
        return None
    pos = 0
    total_seconds = 0
    matched_any = False
    for m in _DURATION_PART_RE.finditer(text):
        gap = text[pos : m.start()].strip()
        if gap:
            return None
        pos = m.end()
        matched_any = True
        num = int(m.group("num")) if m.group("num") is not None else 1
        unit = m.group("unit").lower()
        if re.fullmatch(_HOUR_UNIT_RE, unit, re.IGNORECASE):
            total_seconds += num * 3600
        elif re.fullmatch(_MIN_UNIT_RE, unit, re.IGNORECASE):
            total_seconds += num * 60
        elif re.fullmatch(_SEC_UNIT_RE, unit, re.IGNORECASE):
            total_seconds += num
    if not matched_any or text[pos:].strip():
        return None
    return total_seconds if total_seconds > 0 else None


def _is_hour_only_or_hm_with_hour_word(body: str) -> tuple[int, int, str | None] | None:
    """Match '<N> часов [M минут] [утра/вечера]' or '<N> <утра/вечера/am/pm>' without seconds."""
    pat = re.compile(
        rf"^(?P<h>\d{{1,2}})(?:\s+(?P<hw>{_HOUR_UNIT_RE}))?"
        rf"(?:\s+(?P<m>\d{{1,2}})\s+{_MIN_UNIT_RE})?"
        rf"(?:\s+(?P<period>{_PERIOD_RE}))?$",
        re.IGNORECASE,
    )
    m = pat.fullmatch(body.strip())
    if not m:
        return None
    if not m.group("hw") and not m.group("period"):
        return None
    h = int(m.group("h"))
    mm = int(m.group("m") or 0)
    if mm > 59:
        return None
    return h, mm, m.group("period")


def _clean_note(note: str) -> str:
    cleaned = re.sub(r"^[\s.,!?;:\-—–\"'«»]+|[\s.,!?;:\-—–\"'«»]+$", "", note).strip()
    if not cleaned:
        return ""
    return cleaned[0].upper() + cleaned[1:]


def _parse_set_body(
    prep: str | None,
    body: str,
    ref_now: datetime,
    raw_text: str,
    *,
    note: str | None = None,
    new_window: bool = False,
) -> TimerCommand | None:
    if not body:
        return None

    # 3a. Explicit target-time preposition ("до 12 часов", "к 15:30", "until 12:00", "at 9 am")
    if prep in ("до", "к", "в", "until", "till", "at", "to"):
        clock = _parse_clock_time(body, allow_bare_hour=True)
        if clock is not None:
            hh, mm = clock
            secs = _compute_until_seconds(hh, mm, 0, ref_now)
            return TimerCommand(
                action="set_until",
                seconds=secs,
                hour=hh,
                minute=mm,
                second=0,
                target_time=f"{hh:02d}:{mm:02d}",
                note=note,
                new_window=new_window,
                raw_text=raw_text,
            )
        return None

    # 3b. Colon or space-separated HH:MM / HH.MM / HH MM ("на 12:00", "на 15 30")
    for pat in (_CLOCK_COLON_RE, _CLOCK_SPACE_RE):
        m_clk = pat.fullmatch(body)
        if m_clk:
            hh = _apply_day_period(int(m_clk.group("h")), m_clk.group("period"))
            mm = int(m_clk.group("m"))
            if hh is not None and 0 <= mm <= 59:
                secs = _compute_until_seconds(hh, mm, 0, ref_now)
                return TimerCommand(
                    action="set_until",
                    seconds=secs,
                    hour=hh,
                    minute=mm,
                    second=0,
                    target_time=f"{hh:02d}:{mm:02d}",
                    note=note,
                    new_window=new_window,
                    raw_text=raw_text,
                )

    # 3c. Disambiguation rule for "на N часов [M минут] [утра/вечера/...]"
    hm_hours = _is_hour_only_or_hm_with_hour_word(body)
    if hm_hours is not None:
        raw_h, mm, period = hm_hours
        if period is not None or raw_h == 0 or (7 <= raw_h <= 23):
            hh = _apply_day_period(raw_h, period)
            if hh is not None:
                secs = _compute_until_seconds(hh, mm, 0, ref_now)
                return TimerCommand(
                    action="set_until",
                    seconds=secs,
                    hour=hh,
                    minute=mm,
                    second=0,
                    target_time=f"{hh:02d}:{mm:02d}",
                    note=note,
                    new_window=new_window,
                    raw_text=raw_text,
                )

    # 3d. Duration ("на 2 минуты", "на 2 часа", "на 1 час 15 минут", "for 5 minutes")
    secs = _parse_duration_seconds(body)
    if secs is not None:
        return TimerCommand(
            action="set_duration",
            seconds=secs,
            note=note,
            new_window=new_window,
            raw_text=raw_text,
        )

    return None


def _extract_target_note(m: re.Match[str]) -> str | None:
    gd = m.groupdict()
    for key in ("target", "t1", "t2", "t3"):
        val = gd.get(key)
        if val and val.strip():
            cleaned = _clean_note(val)
            if cleaned:
                return cleaned
    return None


def _parse_preset_command(norm: str, *, new_window: bool, raw_text: str) -> TimerCommand | None:
    if re.fullmatch(
        r"(?:(?:поставь|включи|запусти|начни|сделай)\s+)?(?:таймер\w*\s+)?помодоро|"
        r"(?:(?:start|set)\s+)?pomodoro(?:\s+timer)?",
        norm,
        re.IGNORECASE,
    ):
        return TimerCommand(
            action="set_duration",
            seconds=1500,
            note="Focus",
            color="red",
            new_window=new_window,
            raw_text=raw_text,
        )
    if re.fullmatch(
        r"(?:(?:поставь|включи|запусти|начни|сделай)\s+)?(?:таймер\w*\s+)?короткий\s+перерыв|"
        r"(?:(?:start|set)\s+)?short\s+break(?:\s+timer)?",
        norm,
        re.IGNORECASE,
    ):
        return TimerCommand(
            action="set_duration",
            seconds=300,
            note="Break",
            color="green",
            new_window=new_window,
            raw_text=raw_text,
        )
    if re.fullmatch(
        r"(?:(?:поставь|включи|запусти|начни|сделай)\s+)?(?:таймер\w*\s+)?длинный\s+перерыв|"
        r"(?:(?:start|set)\s+)?long\s+break(?:\s+timer)?",
        norm,
        re.IGNORECASE,
    ):
        return TimerCommand(
            action="set_duration",
            seconds=900,
            note="Long break",
            color="green",
            new_window=new_window,
            raw_text=raw_text,
        )
    return None


def parse_timer_command(raw_text: str, *, now: datetime | None = None) -> TimerCommand | None:
    """Parse a raw ASR utterance into a TimerCommand, or return None for normal dictation."""
    if not raw_text or not raw_text.strip():
        return None
    norm = _normalize_text(raw_text)
    if not norm:
        return None

    # Quick gate: phrase must mention timer/stopwatch/pomodoro (or 'засеки ...', or exact break preset)
    has_timer_word = bool(_TIMER_WORD_RE.search(norm))
    if not has_timer_word and not norm.startswith("засеки ") and not _PRESET_PHRASE_RE.fullmatch(norm):
        return None

    # Optional "новый таймер ..." / "ещё один таймер ..." prefix
    new_window = False
    m_new = _NEW_WINDOW_PREFIX_RE.match(norm)
    if m_new:
        new_window = True
        norm = norm[m_new.end() :].strip()

    # 0. Pomodoro / Break presets
    preset_cmd = _parse_preset_command(norm, new_window=new_window, raw_text=raw_text)
    if preset_cmd is not None:
        return preset_cmd

    # 0b. Start stopwatch
    for pat in _STOPWATCH_START_PATTERNS:
        if pat.fullmatch(norm):
            return TimerCommand(action="start_stopwatch", new_window=new_window, raw_text=raw_text)

    # 1. Note commands (check before targeted stop/pause so "clear timer label" isn't treated as stop)
    if has_timer_word:
        for pat in _CLEAR_NOTE_PATTERNS:
            if pat.fullmatch(norm):
                return TimerCommand(action="set_note", note="", raw_text=raw_text)

        for pat in _SET_NOTE_PATTERNS:
            m = pat.fullmatch(norm)
            if m:
                cleaned_note = _clean_note(m.group("note"))
                if cleaned_note:
                    return TimerCommand(action="set_note", note=cleaned_note, raw_text=raw_text)

    # 1b. Close, Pause, Resume, Stop (active or by target note)
    for pat in _CLOSE_PATTERNS:
        m = pat.fullmatch(norm)
        if m:
            target = _extract_target_note(m)
            return TimerCommand(action="close", target_note=target, raw_text=raw_text)

    for pat in _PAUSE_PATTERNS:
        if pat.fullmatch(norm):
            return TimerCommand(action="pause", raw_text=raw_text)
    for pat in _PAUSE_TARGET_PATTERNS:
        m = pat.fullmatch(norm)
        if m:
            target = _extract_target_note(m)
            if target:
                return TimerCommand(action="pause", target_note=target, raw_text=raw_text)

    for pat in _RESUME_PATTERNS:
        if pat.fullmatch(norm):
            return TimerCommand(action="resume", raw_text=raw_text)
    for pat in _RESUME_TARGET_PATTERNS:
        m = pat.fullmatch(norm)
        if m:
            target = _extract_target_note(m)
            if target:
                return TimerCommand(action="resume", target_note=target, raw_text=raw_text)

    for pat in _STOP_PATTERNS:
        if pat.fullmatch(norm):
            return TimerCommand(action="stop", raw_text=raw_text)
    for pat in _STOP_TARGET_PATTERNS:
        m = pat.fullmatch(norm)
        if m:
            target = _extract_target_note(m)
            if target:
                return TimerCommand(action="stop", target_note=target, raw_text=raw_text)

    # 2. Add & Subtract time commands (must contain timer word)
    if has_timer_word:
        for pat in _ADD_PATTERNS:
            m = pat.fullmatch(norm)
            if m:
                secs = _parse_duration_seconds(m.group("body"))
                if secs is not None:
                    return TimerCommand(
                        action="add",
                        seconds=secs,
                        target_note=_extract_target_note(m),
                        raw_text=raw_text,
                    )

        for pat in _SUBTRACT_PATTERNS:
            m = pat.fullmatch(norm)
            if m:
                secs = _parse_duration_seconds(m.group("body"))
                if secs is not None:
                    return TimerCommand(
                        action="add",
                        seconds=-secs,
                        target_note=_extract_target_note(m),
                        raw_text=raw_text,
                    )

    # 3. Set timer commands
    prep: str | None = None
    body: str | None = None

    m_ru = _SET_TIMER_RE.fullmatch(norm)
    if m_ru:
        prep = (m_ru.group("prep") or "").lower() or None
        body = m_ru.group("body").strip()
    else:
        m_en = _SET_TIMER_EN_RE.fullmatch(norm)
        if m_en:
            prep = (m_en.group("prep") or "").lower() or None
            body = m_en.group("body").strip()
        else:
            m_zas = _ZASEKI_RE.fullmatch(norm)
            if m_zas:
                prep = "на"
                body = m_zas.group("body").strip()

    if not body:
        return None

    ref_now = now or datetime.now()

    cmd = _parse_set_body(prep, body, ref_now, raw_text, new_window=new_window)
    if cmd is not None:
        return cmd

    # 3e. Try extracting explicit inline label ("... с подписью созвон", "... with label standup")
    m_note = _EXPLICIT_NOTE_TAIL_RE.search(body)
    if m_note:
        time_part = body[: m_note.start()].strip()
        note_text = _clean_note(m_note.group("note"))
        if time_part and note_text:
            cmd = _parse_set_body(prep, time_part, ref_now, raw_text, note=note_text, new_window=new_window)
            if cmd is not None:
                return cmd

    # 3f. Try extracting short trailing label ("поставь таймер на 10 минут созвон", "на 12 часов обед")
    tokens = body.split()
    for k in range(1, min(4, len(tokens) - 1) + 1):
        note_tokens = tokens[-k:]
        if note_tokens[0].lower() in _CLAUSE_CONNECTORS:
            continue
        time_part = " ".join(tokens[:-k])
        note_text = _clean_note(" ".join(note_tokens))
        if note_text:
            cmd = _parse_set_body(prep, time_part, ref_now, raw_text, note=note_text, new_window=new_window)
            if cmd is not None:
                return cmd

    return None


def _format_duration_compact(seconds: int, lang: str) -> str:
    total = max(1, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    parts: list[str] = []
    if lang == "ru":
        if h:
            parts.append(f"{h} ч")
        if m:
            parts.append(f"{m} мин")
        if s and not h:
            parts.append(f"{s} с")
    else:
        if h:
            parts.append(f"{h}h")
        if m:
            parts.append(f"{m}m")
        if s and not h:
            parts.append(f"{s}s")
    return " ".join(parts) or ("1 с" if lang == "ru" else "1s")


def format_timer_command_notice(cmd: TimerCommand, lang: str = "en") -> str:
    """Format a short pill confirmation string for a recognized TimerCommand."""
    is_ru = (lang or "").lower().startswith("ru")
    code = "ru" if is_ru else "en"
    prefix = f"{cmd.target_note}: " if cmd.target_note else ""
    if cmd.action == "set_duration" and cmd.seconds is not None:
        dur = _format_duration_compact(cmd.seconds, code)
        if cmd.new_window:
            base = f"⏱ +Таймер: {dur}" if is_ru else f"⏱ +Timer: {dur}"
        else:
            base = f"⏱ Таймер: {dur}" if is_ru else f"⏱ Timer: {dur}"
        return f"{base} · {cmd.note}" if cmd.note else base
    if cmd.action == "set_until" and cmd.target_time:
        if cmd.new_window:
            base = f"⏱ +Таймер до {cmd.target_time}" if is_ru else f"⏱ +Timer until {cmd.target_time}"
        else:
            base = f"⏱ Таймер до {cmd.target_time}" if is_ru else f"⏱ Timer until {cmd.target_time}"
        return f"{base} · {cmd.note}" if cmd.note else base
    if cmd.action == "start_stopwatch":
        return "⏱ Секундомер" if is_ru else "⏱ Stopwatch"
    if cmd.action == "close":
        if cmd.target_note:
            return f"⏱ Закрыт: {cmd.target_note}" if is_ru else f"⏱ Closed: {cmd.target_note}"
        return "⏱ Таймер закрыт" if is_ru else "⏱ Timer closed"
    if cmd.action == "set_note":
        if cmd.note:
            return f"⏱ Подпись: {cmd.note}" if is_ru else f"⏱ Label: {cmd.note}"
        return "⏱ Подпись убрана" if is_ru else "⏱ Label cleared"
    if cmd.action == "pause":
        if cmd.target_note:
            return f"⏱ {cmd.target_note} на паузе" if is_ru else f"⏱ {cmd.target_note} paused"
        return "⏱ Таймер на паузе" if is_ru else "⏱ Timer paused"
    if cmd.action == "resume":
        if cmd.target_note:
            return f"⏱ {cmd.target_note} продолжен" if is_ru else f"⏱ {cmd.target_note} resumed"
        return "⏱ Таймер продолжен" if is_ru else "⏱ Timer resumed"
    if cmd.action == "stop":
        if cmd.target_note:
            return f"⏱ {cmd.target_note} сброшен" if is_ru else f"⏱ {cmd.target_note} stopped"
        return "⏱ Таймер сброшен" if is_ru else "⏱ Timer stopped"
    if cmd.action == "add" and cmd.seconds is not None:
        sign = "-" if cmd.seconds < 0 else "+"
        dur = _format_duration_compact(abs(cmd.seconds), code)
        return f"⏱ {prefix}{sign}{dur}"
    return "⏱ Таймер обновлён" if is_ru else "⏱ Timer updated"
