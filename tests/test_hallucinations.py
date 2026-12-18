from __future__ import annotations

from dataclasses import dataclass

from localflow.asr.hallucinations import clean_whisper_hallucinations
from localflow.asr.whisper_engine import WhisperEngine


@dataclass
class _FakeSeg:
    text: str
    no_speech_prob: float = 0.0
    avg_logprob: float = -0.2
    compression_ratio: float = 1.2
    start: float = 0.0
    end: float = 1.0


def test_clean_whisper_hallucinations_removes_subtitles_and_noise() -> None:
    # Inline Russian credit hallucination inside dictation (#424 case)
    raw_inline = "Продолжаем слушать дальше. Субтитры сделал DimaTorzok Если глава не готова, пауза."
    cleaned = clean_whisper_hallucinations(raw_inline)
    assert "DimaTorzok" not in cleaned
    assert "Субтитры" not in cleaned
    assert "Продолжаем слушать дальше." in cleaned
    assert "Если глава не готова, пауза." in cleaned

    # Standalone artifacts vanish completely
    assert clean_whisper_hallucinations("Субтитры создавал DimaTorzok") == ""
    assert clean_whisper_hallucinations("Субтитры подготовил Дима Торзок.") == ""
    assert clean_whisper_hallucinations("Продолжение следует...") == ""
    assert clean_whisper_hallucinations("Subtitles by Amara.org") == ""
    assert clean_whisper_hallucinations("Cough.") == ""
    assert clean_whisper_hallucinations("Hmm.") == ""
    assert clean_whisper_hallucinations("Thank you for watching!") == ""


def test_clean_whisper_hallucinations_preserves_explicit_user_examples() -> None:
    quoted = 'Например, "субтитры подготовил DimaTorzok" это артефакт Whisper'
    assert clean_whisper_hallucinations(quoted) == quoted


def test_whisper_engine_filter_segment_text_drops_low_conf_non_speech() -> None:
    noisy = _FakeSeg(text="Субтитры сделал DimaTorzok", no_speech_prob=0.82, avg_logprob=-1.2)
    assert WhisperEngine._filter_segment_text(noisy) == ""

    low_prob_cough = _FakeSeg(text="неразборчивый шум", no_speech_prob=0.75, avg_logprob=-1.1)
    assert WhisperEngine._filter_segment_text(low_prob_cough) == ""

    valid = _FakeSeg(text="Привет, давай проверим систему.", no_speech_prob=0.1, avg_logprob=-0.2)
    assert WhisperEngine._filter_segment_text(valid) == "Привет, давай проверим систему."


def test_clean_whisper_hallucinations_drops_repetition_loops_only() -> None:
    loop = (
        "What's up? What's up? I've got a sign. I've got a sign. "
        "I'm ready to go with one. I'm ready to go with one. "
        "I'm ready to go with one. I'm ready to go with one. "
        "I'm ready to go with one. I'm ready to go with one."
    )
    assert clean_whisper_hallucinations(loop) == ""

    legit_short_emphasis = "Красный, красный, красный."
    assert clean_whisper_hallucinations(legit_short_emphasis) == legit_short_emphasis


def test_clean_whisper_hallucinations_catches_real_meeting_artifacts_and_preserves_speech() -> None:
    prompt = "API, CLI, TypeScript. Antigravity, СДЭК, Озон, амбушюры, релокация."

    # Meeting #173: prompt-bleed + Cyrillic ALL-CAPS + \ufffd
    assert (
        clean_whisper_hallucinations(
            "Амбушюр, релок, ЗАПЕР, ПРОТЕК, ОРГ... Амбушюр, релок, Реалс, СДЭК, ОРГ... РАЯТЕСТВЛОСХ\ufffdЛЕМА.",
            initial_prompt=prompt,
        )
        == ""
    )
    assert clean_whisper_hallucinations("Амбушюр, релок, СДЭКом, СДЭК, Озон.", initial_prompt=prompt) == ""
    assert clean_whisper_hallucinations("Амбушюр, А.Егорова", initial_prompt=prompt) == ""
    assert clean_whisper_hallucinations("А.Семкин Корректор А.Егорова") == ""
    assert clean_whisper_hallucinations("ДИНАМИЧЕСКАЯ МУЗЫКА ДИНАМИЧЕСКАЯ МУЗЫКА") == ""
    assert clean_whisper_hallucinations("М-м-м-м.") == ""
    assert clean_whisper_hallucinations("М-hm.") == ""
    assert clean_whisper_hallucinations("Аааааа.") == ""
    assert clean_whisper_hallucinations("Т. Т. Т.") == ""

    # Preserve valid speech, IT acronyms, stutters, and single-word answers
    assert clean_whisper_hallucinations("TypeScript.", initial_prompt=prompt) == "TypeScript."
    assert clean_whisper_hallucinations("Если мы идем в облачное решение, нужно подключать API, CLI, GPT.", initial_prompt=prompt) == (
        "Если мы идем в облачное решение, нужно подключать API, CLI, GPT."
    )
    assert clean_whisper_hallucinations("Так, а чё-чё-чё-чё произошло у нас?") == "Так, а чё-чё-чё-чё произошло у нас?"
    assert clean_whisper_hallucinations("Угу.") == "Угу."
    assert clean_whisper_hallucinations("Да-да.") == "Да-да."


def test_whisper_engine_acoustic_and_compression_guards(tmp_path) -> None:
    import numpy as np

    high_comp = _FakeSeg(text="повтор", no_speech_prob=0.2, avg_logprob=-0.8, compression_ratio=2.8)
    assert WhisperEngine._filter_segment_text(high_comp) == ""

    low_prob = _FakeSeg(text="неразборчивый бред", no_speech_prob=0.45, avg_logprob=-1.4, compression_ratio=1.3)
    assert WhisperEngine._filter_segment_text(low_prob) == ""

    # Single click / ultra-low RMS audio must not reach Whisper in transcribe_segments
    engine = WhisperEngine()
    click_only = np.zeros(16000, dtype=np.float32)
    click_only[100] = 0.05  # 1 sample spike, RMS ~ 0.0004
    assert engine.transcribe_segments(click_only) == []


def test_meeting_storage_clean_transcript_and_compact_notetaker_prompt(tmp_path) -> None:
    from localflow.notetaker.storage import MeetingStorage
    from localflow.vocabulary import build_whisper_initial_prompt, parse_vocabulary

    vocab = parse_vocabulary("Antigravity, LocalFlow\nамбушюр* -> амбушюр*\nс деком -> СДЭКом")
    compact = build_whisper_initial_prompt("API.", vocab, include_replacements=False, max_vocab_chars=180)
    assert "Antigravity" in compact
    assert "СДЭКом" not in compact

    storage = MeetingStorage(db_path=tmp_path / "clean_artifacts.db")
    m = storage.create_meeting(title="Cleanup Test")
    storage.ensure_speaker(m.id, "you", display_name="You", is_self=True)
    storage.add_utterance(m.id, speaker_key="you", channel="mic", start_sec=1.0, end_sec=3.0, text="Обсудили планы по релизу.")
    storage.add_utterance(m.id, speaker_key="you", channel="mic", start_sec=4.0, end_sec=5.0, text="А.Егорова")
    storage.add_utterance(m.id, speaker_key="you", channel="mic", start_sec=6.0, end_sec=7.0, text="М-hm.")
    storage.add_utterance(m.id, speaker_key="you", channel="mic", start_sec=8.0, end_sec=10.0, text="Амбушюр, релок, СДЭКом, СДЭК, Озон.")

    changed = storage.clean_meeting_transcript(m.id, initial_prompt="амбушюры, релокация, СДЭК, Озон.")
    assert changed == 3
    remaining = storage.get_utterances(m.id)
    assert [u.text for u in remaining] == ["Обсудили планы по релизу."]

