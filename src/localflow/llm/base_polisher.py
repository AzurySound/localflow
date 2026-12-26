"""Shared LLM polishing, selection-transformation, and error-handling base logic."""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass
from typing import cast

import httpx

from localflow.config import is_builtin_llm_prompt
from localflow.injector.window_context import (
    ActiveWindowContext,
    WindowCategory,
    classify_window,
    format_window_context_line,
)
from localflow.styles import (
    AI_PROMPT_FEW_SHOT_EXAMPLES,
    BASE_CLEANUP_FEW_SHOT_EXAMPLES,
    DEFAULT_STYLE_INSTRUCTIONS,
    StyleProfile,
    apply_style_postprocessing,
    get_standalone_ai_prompt_system,
    is_builtin_style_instruction,
    strip_final_period,
)
from localflow.vocabulary import (
    ParsedVocabulary,
    apply_vocabulary_replacements,
    format_vocabulary_for_llm,
    parse_vocabulary,
)

_CATEGORY_INSTRUCTIONS: dict[WindowCategory, str] = {
    "ide_terminal": (
        "Format (IDE/terminal): strictly preserve camelCase, snake_case, filenames, "
        "CLI flags, and commands verbatim; do not translate technical terms."
    ),
    "messenger": (
        "Format (messenger): use a natural conversational tone without stiff formality, preserving lively speech and emotion."
    ),
    "mail_docs": (
        "Format (email/documents): structure text cleanly into paragraphs and bullet lists when items are listed."
    ),
    "ai_chat": (
        "Format (AI chat/prompt): package the dictation as a clear structured prompt without filler; "
        "keep all technical terms and never answer the prompt itself."
    ),
    "general": "Format (general): neutral, clean, natural style.",
}

_TRANSFORM_SYSTEM_PROMPT = (
    "You are a precise text editor. Transform <selected_text> strictly following the spoken instruction in <command>.\n"
    "Rules:\n"
    "1. Interpret minor voice-recognition typos in <command> by intent (e.g. 'на форме как промпт' = 'оформи как промпт'). "
    "A standalone language name in <command> (e.g. 'Английский', 'English', 'Русский') means translate <selected_text> into that language, NOT prepend a label.\n"
    "2. If asked to condense/tighten ('ужми', 'сократи', 'condense', 'for prompt'), actively remove fluff and filler while keeping all key facts.\n"
    "3. When asked to structure or summarize ('Структурируй', 'Суммируй'), fix obvious ASR slips from context and NEVER invent causal links absent from <selected_text>.\n"
    "4. Never use long dashes ('—' or '–'); use commas, colons, or a short hyphen '-' instead. Return plain Unicode symbols (e.g. ∞, →) instead of LaTeX ($\\infty$) unless LaTeX is explicitly requested.\n"
    "5. Keep original language unless translation is requested. Return ONLY the transformed text: no tags, quotes, or commentary."
)

_KNOWN_CATEGORIES: frozenset[str] = frozenset(
    {"ide_terminal", "messenger", "mail_docs", "ai_chat", "general"}
)
_CATEGORY_MARKER_RE = re.compile(r"\bcategory=(ide_terminal|messenger|mail_docs|ai_chat|general)\b")

_SYSTEM_LEAK_MARKERS: tuple[str, ...] = (
    "active window:",
    "активное окно:",
    "category=ide_terminal",
    "category=messenger",
    "category=mail_docs",
    "category=ai_chat",
    "category=general",
    "core rules:",
    "базовые правила:",
    "обязательные автозамены:",
    "style (ai prompt",
    "style (general):",
    "style (messenger",
    "стиль (общий):",
    "стиль (мессенджер",
    "стиль (запрос / промпт",
    "examples:\n",
    "примеры:\n",
)

_TRANSCRIPT_WRAPPER_RE = re.compile(
    r"^\s*<transcript>\s*(.*?)\s*</transcript>\s*$",
    re.DOTALL | re.IGNORECASE,
)


def format_polish_user_message(text: str) -> str:
    """Wrap raw ASR transcript in explicit tags so small LLMs edit instead of continuing."""
    return f"<transcript>\n{text}\n</transcript>"


def build_chat_messages(
    system_content: str,
    user_content: str,
    few_shot_examples: tuple[tuple[str, str], ...] = (),
) -> list[dict[str, str]]:
    """Build OpenAI/Ollama-style chat messages with optional multi-turn few-shot pairs."""
    messages: list[dict[str, str]] = [{"role": "system", "content": system_content}]
    for shot_user, shot_assistant in few_shot_examples:
        messages.append({"role": "user", "content": shot_user})
        messages.append({"role": "assistant", "content": shot_assistant})
    messages.append({"role": "user", "content": user_content})
    return messages


_LONG_DASH_CHARS = "—–―‒"
_COMMA_LONG_DASH_RE = re.compile(r",\s*[—–―‒]\s*")
_DIGIT_LONG_DASH_RE = re.compile(r"(?<=\d)[—–―‒](?=\d)")
_WORD_LONG_DASH_RE = re.compile(r"(?<=\w)[—―](?=\w)")
_ANY_LONG_DASH_RE = re.compile(r"[—–―‒]")


def strip_long_dashes(text: str) -> str:
    """Replace long typographic dashes (—, –, ―, ‒) with commas or short hyphens (-)."""
    if not text or not any(ch in text for ch in _LONG_DASH_CHARS):
        return text
    out = _COMMA_LONG_DASH_RE.sub(", ", text)
    out = _DIGIT_LONG_DASH_RE.sub("-", out)
    out = _WORD_LONG_DASH_RE.sub(" - ", out)
    out = _ANY_LONG_DASH_RE.sub("-", out)
    return out


def strip_transcript_wrapper(content: str) -> str:
    """Remove accidental <transcript>...</transcript> wrapper echoed by small models."""
    match = _TRANSCRIPT_WRAPPER_RE.match(content)
    if match:
        return match.group(1).strip()
    return content.strip()


_BYPASS_CUE_RE = re.compile(
    r"(?:^|\b)(?:"
    r"ну|типа|короче|в\s+общем|как\s+его|как\s+бы|то\s+есть|ой|ой\s+нет|а\s+нет|блин|стоп|подожди|хотя|точнее|вернее|"
    r"ээ+|мм+|um+|uh+|erm+|like|you\s+know|i\s+mean|actually|sorry|wait"
    r")(?:\b|$)",
    re.IGNORECASE,
)

_REPEATED_WORD_RE = re.compile(r"\b(\w{2,})[\s,.]+\1\b", re.IGNORECASE | re.UNICODE)

_RETRACTION_CUE_RE = re.compile(
    r"(?:^|\b)(?:"
    r"ой\s+нет|хотя\s+нет|а\s+нет|короче\s+нет|забудь|отбой|или\s+точнее|точнее|вернее|"
    r"wait\s+no|actually|never\s+mind|scratch\s+that"
    r")(?:\b|$)",
    re.IGNORECASE | re.UNICODE,
)

_BYPASS_BLOCK_RE = re.compile(
    r"\d{1,2}\.\d{2}\b|\bslash\s+\w+|[А-Яа-яЁё][A-Za-z]|[A-Za-z][А-Яа-яЁё]",
    re.IGNORECASE | re.UNICODE,
)

_LATIN_LETTER_RE = re.compile(r"[A-Za-z]")
_CYRILLIC_LETTER_RE = re.compile(r"[А-Яа-яЁё]")


def should_bypass_llm(text: str, style_profile: StyleProfile | None = None) -> bool:
    """Return True when a short, clean transcript needs zero LLM cleanup."""
    if style_profile is not None and not style_profile.use_llm:
        return True
    stripped = (text or "").strip()
    if not stripped:
        return True
    if stripped[0].islower():
        return False
    words = stripped.split()
    if len(words) > 3:
        return False
    if "..." in stripped or "…" in stripped:
        return False
    if (
        _BYPASS_CUE_RE.search(stripped)
        or _BYPASS_BLOCK_RE.search(stripped)
        or _REPEATED_WORD_RE.search(stripped)
    ):
        return False
    return True


def _detect_script_translation(src: str, out: str) -> str | None:
    """Reject outputs that accidentally translated a predominantly English or Russian input."""
    src_en = len(_LATIN_LETTER_RE.findall(src))
    src_ru = len(_CYRILLIC_LETTER_RE.findall(src))
    out_en = len(_LATIN_LETTER_RE.findall(out))
    out_ru = len(_CYRILLIC_LETTER_RE.findall(out))
    src_total = src_en + src_ru
    out_total = out_en + out_ru
    if src_total < 15 or out_total < 15:
        return None
    if src_en / src_total >= 0.80 and src_ru <= 2 and out_ru / out_total >= 0.80:
        return "LLM output unexpectedly translated English input"
    if src_ru / src_total >= 0.80 and src_en <= 2 and out_en / out_total >= 0.80:
        return "LLM output unexpectedly translated Russian input"
    return None


def validate_polish_output(
    content: str,
    prepared_text: str,
    *,
    finish_reason: str | None = None,
    style_key: str | None = None,
) -> str | None:
    """Return an error reason if LLM polish output leaked system prompt, truncated, translated, or hallucinated."""
    if finish_reason == "length":
        return "LLM output truncated (finish_reason=length)"

    low = content.lower()
    for marker in _SYSTEM_LEAK_MARKERS:
        if marker in low:
            return f"LLM output leaked system prompt ({marker})"

    src_len = len(prepared_text.strip())
    has_retraction = bool(_RETRACTION_CUE_RE.search(prepared_text))
    min_ratio = 0.25 if (style_key == "ai_prompt" or has_retraction) else 0.45
    if src_len >= 80 and len(content.strip()) < src_len * min_ratio:
        return "LLM output unexpectedly truncated input text"

    if src_len > 0 and len(content) > max(src_len * 2.5 + 48, 120):
        return "LLM output unexpectedly expanded input text"

    script_err = _detect_script_translation(prepared_text, content)
    if script_err is not None:
        return script_err
    return None


def _normalize_vocabulary(vocabulary: ParsedVocabulary | str | None) -> ParsedVocabulary:
    if vocabulary is None:
        return ParsedVocabulary(terms=(), replacements=())
    if isinstance(vocabulary, ParsedVocabulary):
        return vocabulary
    return parse_vocabulary(vocabulary)


def _resolve_window_context(
    window_context: ActiveWindowContext | str | None,
) -> tuple[str, WindowCategory | None]:
    if window_context is None:
        return ("", None)
    if isinstance(window_context, ActiveWindowContext):
        return (format_window_context_line(window_context), window_context.category)

    single_line = re.sub(r"[\r\n\t]+", " ", window_context)
    single_line = re.sub(r"\s+", " ", single_line).strip()
    if not single_line:
        return ("", None)

    low = single_line.lower()
    if low in _KNOWN_CATEGORIES:
        return (f"Активное окно: категория {low}", cast(WindowCategory, low))

    match = _CATEGORY_MARKER_RE.search(low)
    if match:
        category = cast(WindowCategory, match.group(1))
    else:
        category = classify_window("", single_line).category
    return (single_line, category)


def compute_polish_max_tokens(text_len: int, *, is_ai_prompt: bool = False) -> int:
    """Compute output token budget scaled to transcript length, expanding caps for long monologues."""
    cap = 4096 if text_len >= 1000 else 2048
    mult = 3 if is_ai_prompt else 2
    return max(256, min(cap, max(0, text_len) * mult))


def build_polish_system_prompt(
    base_prompt: str,
    *,
    window_context: ActiveWindowContext | str | None = None,
    vocabulary: ParsedVocabulary | str | None = None,
    style_profile: StyleProfile | None = None,
    lang: str | None = None,
    text_len: int = 0,
) -> str:
    """Build system prompt enriched with active window context, style profile, and personal vocabulary."""
    style_instruction = style_profile.instruction.strip() if style_profile is not None else ""
    if style_profile is not None and isinstance(window_context, ActiveWindowContext):
        app_name = (window_context.app_name or "").strip()
        ctx_line = f"Active window: {app_name}" if app_name else ""
        category = window_context.category
    else:
        ctx_line, category = _resolve_window_context(window_context)
    vocab = _normalize_vocabulary(vocabulary)
    vocab_block = format_vocabulary_for_llm(vocab, lang=lang).strip()
    long_hint = ""
    if text_len >= 400:
        is_ru = (lang or "").strip().lower().startswith("ru")
        long_hint = (
            "Для длинной речи обязательно разбивай текст на логические абзацы при смене темы."
            if is_ru
            else "For long speech, split the text into logical paragraphs on topic shifts."
        )

    use_standalone_ai_prompt = (
        style_profile is not None
        and style_profile.key == "ai_prompt"
        and is_builtin_style_instruction("ai_prompt", style_profile.instruction)
    )
    if use_standalone_ai_prompt:
        parts = [get_standalone_ai_prompt_system(lang).strip()]
        if ctx_line:
            parts.append(ctx_line)
        if vocab_block:
            parts.append(vocab_block)
        if long_hint:
            parts.append(long_hint)
        return "\n\n".join(parts)

    if not ctx_line and category is None and not vocab_block and not style_instruction and not long_hint:
        return base_prompt

    parts = []
    if base_prompt.strip():
        parts.append(base_prompt.strip())
    if ctx_line:
        parts.append(ctx_line)
    if style_instruction:
        parts.append(style_instruction)
    elif category is not None:
        parts.append(_CATEGORY_INSTRUCTIONS[category])
    if vocab_block:
        parts.append(vocab_block)
    if long_hint:
        parts.append(long_hint)
    return "\n\n".join(parts)


_TRANSFORM_WRAPPER_RE = re.compile(
    r"^\s*<(selected_text|result|output)>\s*(.*?)\s*</\1>\s*$",
    re.DOTALL | re.IGNORECASE,
)
_TRANSLATE_CMD_RE = re.compile(
    r"(?:\btranslate\b|\bперевед\w*|\bна\s+\w+\s+язык\w*|"
    r"^(?:english|russian|german|french|spanish|armenian|italian|chinese|japanese|"
    r"английск\w*|русск\w*|немецк\w*|французск\w*|испанск\w*|армянск\w*|итальянск\w*|китайск\w*|японск\w*)[.!?\s]*$)",
    re.IGNORECASE | re.UNICODE,
)


def strip_transform_wrapper(content: str) -> str:
    """Remove accidental <selected_text>/<result>/<output> wrapper tags echoed by small models."""
    match = _TRANSFORM_WRAPPER_RE.match(content)
    if match:
        return match.group(2)
    return content


def _is_translation_command(command: str) -> bool:
    return bool(_TRANSLATE_CMD_RE.search((command or "").strip()))


def _build_transform_system_prompt(
    *,
    window_context: ActiveWindowContext | str | None = None,
    vocabulary: ParsedVocabulary | str | None = None,
    lang: str | None = None,
) -> str:
    return build_polish_system_prompt(
        _TRANSFORM_SYSTEM_PROMPT,
        window_context=window_context,
        vocabulary=vocabulary,
        lang=lang,
    )


def raise_for_http_error(resp: object, *, provider: str = "LLM") -> None:
    """Raise RuntimeError with extracted JSON/text error details when HTTP status >= 400."""
    status_code = getattr(resp, "status_code", 200)
    if isinstance(status_code, int) and status_code >= 400:
        detail = ""
        try:
            err_data = resp.json()  # type: ignore[attr-defined]
            if isinstance(err_data, dict):
                raw_err = err_data.get("error")
                if isinstance(raw_err, dict):
                    raw_err = raw_err.get("message") or raw_err
                if raw_err:
                    detail = str(raw_err).strip()
        except Exception:
            detail = ""
        if not detail:
            raw_text = str(getattr(resp, "text", "") or "").strip()
            detail = raw_text[:300] or str(getattr(resp, "reason_phrase", "") or "Error")
        raise RuntimeError(f"{provider} HTTP {status_code}: {detail}")
    raise_fn = getattr(resp, "raise_for_status", None)
    if callable(raise_fn):
        raise_fn()


@dataclass(frozen=True, slots=True)
class PolishResult:
    text: str
    used_llm: bool
    error: str | None = None


class BasePolisher:
    """Shared dictation cleanup, selection transformation, and text generation pipeline."""

    def __init__(
        self,
        *,
        system_prompt: str = "",
        timeout_sec: float = 35.0,
        keep_alive: str = "10m",
        num_ctx: int = 4096,
        num_gpu: int | None = None,
        vocabulary: ParsedVocabulary | str | None = None,
        lang: str | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        self.system_prompt = system_prompt
        self.timeout_sec = timeout_sec
        self.keep_alive = keep_alive
        self.num_ctx = max(2048, int(num_ctx))
        self.num_gpu = num_gpu
        self.vocabulary = _normalize_vocabulary(vocabulary)
        self.lang = lang
        self._warmup_lock = threading.Lock()
        self._warming = False
        self._owns_client = client is None
        self._client = (
            client
            if client is not None
            else httpx.Client(timeout=self.timeout_sec, trust_env=False)
        )

    def close(self) -> None:
        """Close the internal HTTP connection pool if owned by this instance."""
        if self._owns_client:
            try:
                self._client.close()
            except Exception:
                pass

    def _complete_chat(
        self,
        *,
        system_content: str,
        user_content: str,
        temperature: float,
        max_tokens: int,
        raw_text: str | None = None,
        min_num_ctx: int | None = None,
        timeout: float | None = None,
        few_shot_examples: tuple[tuple[str, str], ...] = (),
    ) -> tuple[str, str | None]:
        """Backend-specific chat completion returning (raw_content, finish_reason)."""
        raise NotImplementedError

    def polish(
        self,
        raw_text: str,
        *,
        window_context: ActiveWindowContext | str | None = None,
        style_profile: StyleProfile | None = None,
    ) -> PolishResult:
        """Clean up raw ASR dictation using vocabulary, style profile, and leak guards."""
        stripped = raw_text.strip()
        if not stripped:
            return PolishResult(text="", used_llm=False)

        prepared_text = (
            apply_vocabulary_replacements(stripped, self.vocabulary.replacements)
            if self.vocabulary.replacements
            else stripped
        )
        if style_profile is not None and not style_profile.use_llm:
            return PolishResult(
                text=apply_style_postprocessing(prepared_text, style_profile),
                used_llm=False,
            )

        effective_style = style_profile
        is_short_prompt_guard = (
            style_profile is not None
            and style_profile.key == "ai_prompt"
            and len(prepared_text.split()) <= 2
        )
        if is_short_prompt_guard and style_profile is not None:
            effective_style = StyleProfile(
                key=style_profile.key,
                label=style_profile.label,
                pill_label=style_profile.pill_label,
                use_llm=style_profile.use_llm,
                temperature=style_profile.temperature,
                strip_trailing_period=style_profile.strip_trailing_period,
                instruction=DEFAULT_STYLE_INSTRUCTIONS["default"],
            )

        system_content = build_polish_system_prompt(
            self.system_prompt,
            window_context=window_context,
            vocabulary=self.vocabulary,
            style_profile=effective_style,
            lang=self.lang,
            text_len=len(prepared_text),
        )
        use_standalone_ai_prompt = (
            effective_style is not None
            and effective_style.key == "ai_prompt"
            and not is_short_prompt_guard
            and is_builtin_style_instruction("ai_prompt", effective_style.instruction)
        )
        if use_standalone_ai_prompt:
            few_shot_examples = AI_PROMPT_FEW_SHOT_EXAMPLES
        elif (
            not is_short_prompt_guard
            and bool(self.system_prompt.strip())
            and is_builtin_llm_prompt(self.system_prompt)
        ):
            few_shot_examples = BASE_CLEANUP_FEW_SHOT_EXAMPLES
        else:
            few_shot_examples = ()
        temperature = effective_style.temperature if effective_style is not None else 0.05
        is_ai_prompt_budget = (
            effective_style is not None
            and effective_style.key == "ai_prompt"
            and not is_short_prompt_guard
        )
        max_tokens = compute_polish_max_tokens(
            len(prepared_text), is_ai_prompt=is_ai_prompt_budget
        )

        try:
            raw_content, finish_reason = self._complete_chat(
                system_content=system_content,
                user_content=format_polish_user_message(prepared_text),
                temperature=temperature,
                max_tokens=max_tokens,
                raw_text=prepared_text,
                few_shot_examples=few_shot_examples,
            )
            content = strip_transcript_wrapper(raw_content)
            if not content:
                return PolishResult(text=prepared_text, used_llm=False, error="Empty LLM response")
            leak_err = validate_polish_output(
                content,
                prepared_text,
                finish_reason=finish_reason,
                style_key=effective_style.key if effective_style is not None else None,
            )
            if leak_err is not None:
                return PolishResult(text=prepared_text, used_llm=False, error=leak_err)
            if self.vocabulary.replacements:
                replaced = apply_vocabulary_replacements(
                    content, self.vocabulary.replacements
                ).strip()
                if replaced:
                    content = replaced
            if effective_style is not None:
                content = apply_style_postprocessing(content, effective_style)
            else:
                content = strip_final_period(content)
            content = strip_long_dashes(content)
            return PolishResult(text=content, used_llm=True)
        except Exception as exc:
            return PolishResult(text=prepared_text, used_llm=False, error=str(exc))

    def transform_selection(
        self,
        selected_text: str,
        command: str,
        *,
        window_context: ActiveWindowContext | str | None = None,
    ) -> PolishResult:
        """Transform selected_text according to a voice command; never falls back to command."""
        if not selected_text.strip():
            return PolishResult(text="", used_llm=False, error="Empty selected text")

        clean_command = command.strip()
        if not clean_command:
            return PolishResult(text="", used_llm=False, error="Empty command")

        max_tokens = max(256, min(2048, len(selected_text) * 3))
        system_content = _build_transform_system_prompt(
            window_context=window_context,
            vocabulary=self.vocabulary,
            lang=self.lang,
        )
        user_content = (
            f"<selected_text>\n{selected_text}\n</selected_text>\n\n"
            f"<command>\n{clean_command}\n</command>"
        )

        try:
            raw_content, finish_reason = self._complete_chat(
                system_content=system_content,
                user_content=user_content,
                temperature=0.05,
                max_tokens=max_tokens,
            )
            if finish_reason == "length":
                return PolishResult(
                    text="",
                    used_llm=False,
                    error="LLM output truncated (finish_reason=length)",
                )
            unwrapped = strip_transform_wrapper(raw_content)
            if not unwrapped.strip():
                return PolishResult(text="", used_llm=False, error="Empty LLM response")
            if "\n" in unwrapped or selected_text[:1] in {" ", "\t"}:
                content = unwrapped.strip("\r\n")
            else:
                content = unwrapped.strip()
            content = strip_long_dashes(content)
            if (
                _is_translation_command(clean_command)
                and len(selected_text.strip()) >= 12
                and content.strip().casefold() == selected_text.strip().casefold()
            ):
                return PolishResult(
                    text="",
                    used_llm=False,
                    error="LLM returned unchanged text for translation command",
                )
            return PolishResult(text=content, used_llm=True)
        except Exception as exc:
            return PolishResult(text="", used_llm=False, error=str(exc))

    def generate_text(
        self,
        system_prompt: str,
        user_prompt: str,
        *,
        temperature: float = 0.2,
        max_tokens: int = 1200,
    ) -> str:
        """Run a general-purpose chat completion (for Notetaker summary & Q&A)."""
        raw_content, _finish_reason = self._complete_chat(
            system_content=system_prompt,
            user_content=user_prompt,
            temperature=temperature,
            max_tokens=max_tokens,
            min_num_ctx=8192,
            timeout=max(self.timeout_sec, 60.0),
        )
        return strip_long_dashes(raw_content.strip())
