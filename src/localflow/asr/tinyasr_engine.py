"""Optional CPU-only ASR engine backed by Telegram's TinyASR C API (tinyasr.dll)."""

from __future__ import annotations

import ctypes
import gc
import json
import logging
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

from localflow.asr.hallucinations import clean_whisper_hallucinations
from localflow.asr.whisper_engine import ASRStatus, TranscriptSegment
from localflow.audio.recorder import trim_edge_silence
from localflow.llm.downloader import download_tinyasr_bundle, get_tinyasr_pack_paths

logger = logging.getLogger("localflow.asr.tinyasr")

_SUPPORTED_LANGS: frozenset[str] = frozenset({"ru", "en", "uk"})
_ERR_BUF_SIZE = 512
_LID_LANG_BUF_SIZE = 32
_SENTENCE_END = (".", "!", "?", "…")


def _default_thread_count() -> int:
    cpu = os.cpu_count() or 4
    return max(1, min(8, cpu // 2))


def _bind_library(lib: Any) -> None:
    """Configure ctypes argtypes/restype for the verified TinyASR v10 / TinyLID C API."""
    c_float_ptr = ctypes.POINTER(ctypes.c_float)

    signatures: dict[str, tuple[list[Any], Any]] = {
        "tinyasr_load_file": (
            [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_size_t],
            ctypes.c_void_p,
        ),
        "tinyasr_set_threads": ([ctypes.c_void_p, ctypes.c_uint32], None),
        "tinyasr_free": ([ctypes.c_void_p], None),
        "tinyasr_file_new": (
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_uint32, ctypes.c_char_p, ctypes.c_size_t],
            ctypes.c_void_p,
        ),
        "tinyasr_file_set_context": (
            [ctypes.c_void_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p, ctypes.c_float],
            None,
        ),
        "tinyasr_file_push": ([ctypes.c_void_p, c_float_ptr, ctypes.c_size_t], None),
        "tinyasr_file_finish": ([ctypes.c_void_p], None),
        "tinyasr_file_next": ([ctypes.c_void_p], ctypes.c_char_p),
        "tinyasr_file_free": ([ctypes.c_void_p], None),
        "tinylid_load": ([ctypes.c_void_p, ctypes.c_size_t], ctypes.c_void_p),
        "tinylid_set_vad": ([ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t], ctypes.c_int32),
        "tinylid_set_threads": ([ctypes.c_void_p, ctypes.c_uint32], None),
        "tinylid_detect": (
            [
                ctypes.c_void_p,
                c_float_ptr,
                ctypes.c_size_t,
                ctypes.c_char_p,
                ctypes.c_char_p,
                ctypes.c_size_t,
                c_float_ptr,
            ],
            ctypes.c_int32,
        ),
        "tinylid_free": ([ctypes.c_void_p], None),
    }

    for fn_name, (argtypes, restype) in signatures.items():
        fn = getattr(lib, fn_name, None)
        if fn is not None:
            fn.argtypes = argtypes
            fn.restype = restype


def _decode_c_err(buf: ctypes.Array[ctypes.c_char]) -> str:
    raw = buf.value.decode("utf-8", errors="replace").strip()
    return raw or "unknown TinyASR error"


def _normalize_single_language(language: str | None) -> str | None:
    if not language:
        return None
    low = language.strip().lower().split("-", 1)[0].split("_", 1)[0]
    if low in _SUPPORTED_LANGS:
        return low
    return None


def _candidates_for_pack(model_pack: str) -> str:
    if "uk" in model_pack:
        return "ru,en,uk"
    return "ru,en"


def _group_words_to_segments(
    words: list[dict[str, Any]],
    *,
    offset_sec: float = 0.0,
    initial_prompt: str = "",
) -> list[TranscriptSegment]:
    """Group word-level TinyASR JSON items into sentence/pause-delimited segments."""
    segments: list[TranscriptSegment] = []
    cur_tokens: list[str] = []
    seg_start = 0.0
    seg_end = 0.0

    def _flush() -> None:
        nonlocal cur_tokens
        if not cur_tokens:
            return
        text = clean_whisper_hallucinations(
            " ".join(cur_tokens).strip(),
            initial_prompt=initial_prompt,
        )
        cur_tokens = []
        if text:
            start_val = max(0.0, seg_start + offset_sec)
            end_val = max(start_val, seg_end + offset_sec)
            segments.append(TranscriptSegment(start=start_val, end=end_val, text=text))

    for item in words:
        raw_text = str(item.get("text") or "").strip()
        if not raw_text:
            continue
        w_start = float(item.get("start", seg_end) or 0.0)
        w_end = max(w_start, float(item.get("end", w_start) or w_start))

        if cur_tokens:
            gap = w_start - seg_end
            prev_ended_sentence = cur_tokens[-1].endswith(_SENTENCE_END)
            if gap >= 0.8 or prev_ended_sentence:
                _flush()

        if not cur_tokens:
            seg_start = w_start
        seg_end = w_end
        cur_tokens.append(raw_text)

    _flush()
    return segments


class TinyASREngine:
    """Thread-safe wrapper around Telegram's TinyASR DLL matching WhisperEngine's interface."""

    def __init__(
        self,
        model_pack: str = "en-ru-uk",
        *,
        beam_size: int = 2,
        initial_prompt: str = "",
        threads: int = 0,
        base_dir: Path | None = None,
        _lib: Any | None = None,
    ) -> None:
        self.model_pack = model_pack or "en-ru-uk"
        self.model_name = f"tinyasr-{self.model_pack}"
        self.beam_size = max(1, int(beam_size))
        self.initial_prompt = initial_prompt
        self.threads = max(1, int(threads)) if threads > 0 else _default_thread_count()
        self._base_dir = base_dir
        self._injected_lib = _lib

        self._lock = threading.Lock()
        self._lib: Any | None = None
        self._model_ptr: Any | None = None
        self._lid_ptr: Any | None = None
        self._lid_bytes: bytes | None = None
        self._last_error: str | None = None
        self._last_detected_language: tuple[str, float] | None = None

    @property
    def cuda_fallback_active(self) -> bool:
        return False

    @property
    def last_detected_language(self) -> tuple[str, float] | None:
        return self._last_detected_language

    @property
    def status(self) -> ASRStatus:
        return ASRStatus(
            ready=self._model_ptr is not None,
            device="cpu",
            compute_type="tinyasr",
            model_name=self.model_name,
            error=self._last_error,
        )

    def set_initial_prompt(self, initial_prompt: str) -> None:
        """Update context-biasing prompt without blocking on load/transcribe."""
        self.initial_prompt = initial_prompt

    def load(
        self,
        *,
        on_progress=None,
        cancel_event: threading.Event | None = None,
        lang: str | None = None,
    ) -> ASRStatus:
        """Download (if missing), load tinyasr.dll + model pack + optional TinyLID."""
        if self._injected_lib is None:
            _dll_path, asr_path, vad_path, lid_path = download_tinyasr_bundle(
                self.model_pack,
                base_dir=self._base_dir,
                on_progress=on_progress,
                cancel_event=cancel_event,
                lang=lang,
            )
            if sys.platform == "win32":
                try:
                    os.add_dll_directory(str(_dll_path.parent))
                except Exception:
                    pass
            lib: Any = ctypes.CDLL(str(_dll_path))
        else:
            asr_path, vad_path, lid_path = get_tinyasr_pack_paths(self.model_pack, self._base_dir)
            lib = self._injected_lib

        _bind_library(lib)

        err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)
        with self._lock:
            self._unload_locked()
            try:
                model_ptr = lib.tinyasr_load_file(
                    str(asr_path).encode("utf-8"),
                    str(vad_path).encode("utf-8"),
                    err_buf,
                    _ERR_BUF_SIZE,
                )
                if not model_ptr:
                    msg = _decode_c_err(err_buf)
                    self._last_error = msg
                    raise RuntimeError(f"Failed to load TinyASR model: {msg}")

                if getattr(lib, "tinyasr_set_threads", None) is not None:
                    lib.tinyasr_set_threads(model_ptr, self.threads)

                lid_ptr = None
                lid_bytes: bytes | None = None
                if (
                    getattr(lib, "tinylid_load", None) is not None
                    and lid_path.is_file()
                    and lid_path.stat().st_size > 0
                ):
                    try:
                        lid_bytes = lid_path.read_bytes()
                        lid_buf = ctypes.create_string_buffer(lid_bytes, len(lid_bytes))
                        lid_ptr = lib.tinylid_load(ctypes.cast(lid_buf, ctypes.c_void_p), len(lid_bytes))
                        if lid_ptr:
                            if getattr(lib, "tinylid_set_threads", None) is not None:
                                lib.tinylid_set_threads(lid_ptr, self.threads)
                            if (
                                getattr(lib, "tinylid_set_vad", None) is not None
                                and vad_path.is_file()
                                and vad_path.stat().st_size > 0
                            ):
                                vad_bytes = vad_path.read_bytes()
                                vad_buf = ctypes.create_string_buffer(vad_bytes, len(vad_bytes))
                                lib.tinylid_set_vad(
                                    lid_ptr,
                                    ctypes.cast(vad_buf, ctypes.c_void_p),
                                    len(vad_bytes),
                                )
                    except Exception as exc:
                        logger.warning("TinyLID init failed (%s); defaulting language to ru", exc)
                        lid_ptr = None
                        lid_bytes = None

                self._lib = lib
                self._model_ptr = model_ptr
                self._lid_ptr = lid_ptr
                self._lid_bytes = lid_bytes
                self._last_error = None
                logger.info("TinyASR loaded pack=%s threads=%d lid=%s", self.model_pack, self.threads, bool(lid_ptr))
            except Exception as exc:
                self._last_error = str(exc)
                raise

        return self.status

    def _unload_locked(self) -> None:
        lib = self._lib
        if lib is not None:
            if self._lid_ptr is not None and getattr(lib, "tinylid_free", None) is not None:
                try:
                    lib.tinylid_free(self._lid_ptr)
                except Exception:
                    pass
            if self._model_ptr is not None and getattr(lib, "tinyasr_free", None) is not None:
                try:
                    lib.tinyasr_free(self._model_ptr)
                except Exception:
                    pass
        self._model_ptr = None
        self._lid_ptr = None
        self._lid_bytes = None
        self._lib = None

    def unload(self) -> None:
        """Release native TinyASR and TinyLID handles."""
        with self._lock:
            self._unload_locked()
        gc.collect()

    def _detect_language_locked(self, audio: np.ndarray, requested: str | None) -> str:
        explicit = _normalize_single_language(requested)
        if explicit is not None:
            self._last_detected_language = (explicit, 1.0)
            return explicit

        if self._lib is not None and self._lid_ptr is not None and audio.size > 0:
            try:
                lang_buf = ctypes.create_string_buffer(_LID_LANG_BUF_SIZE)
                prob_out = ctypes.c_float(0.0)
                cands = _candidates_for_pack(self.model_pack).encode("utf-8")
                pcm_ptr = audio.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
                rc = self._lib.tinylid_detect(
                    self._lid_ptr,
                    pcm_ptr,
                    int(audio.size),
                    cands,
                    lang_buf,
                    _LID_LANG_BUF_SIZE,
                    ctypes.byref(prob_out),
                )
                detected = _normalize_single_language(lang_buf.value.decode("utf-8", errors="replace"))
                if rc == 0 and detected is not None:
                    self._last_detected_language = (detected, float(prob_out.value))
                    return detected
            except Exception as exc:
                logger.debug("TinyLID detection failed (%s); falling back to ru", exc)

        self._last_detected_language = ("ru", 0.0)
        return "ru"

    def _decode_words_locked(
        self,
        audio: np.ndarray,
        *,
        initial_prompt: str,
        language: str | None,
        beam_size: int | None,
    ) -> list[dict[str, Any]]:
        if self._lib is None or self._model_ptr is None:
            raise RuntimeError("TinyASR model is not loaded yet.")

        pcm = np.ascontiguousarray(audio, dtype=np.float32).reshape(-1)
        if pcm.size == 0:
            return []

        lang_code = self._detect_language_locked(pcm, language)
        effective_beam = self.beam_size if beam_size is None else max(1, int(beam_size))
        err_buf = ctypes.create_string_buffer(_ERR_BUF_SIZE)

        file_ptr = self._lib.tinyasr_file_new(
            self._model_ptr,
            lang_code.encode("utf-8"),
            effective_beam,
            err_buf,
            _ERR_BUF_SIZE,
        )
        if not file_ptr:
            raise RuntimeError(f"tinyasr_file_new failed: {_decode_c_err(err_buf)}")

        words: list[dict[str, Any]] = []
        try:
            prompt_clean = (initial_prompt or "").strip()
            if prompt_clean and getattr(self._lib, "tinyasr_file_set_context", None) is not None:
                self._lib.tinyasr_file_set_context(
                    file_ptr,
                    None,
                    prompt_clean.encode("utf-8"),
                    None,
                    1.5,
                )

            pcm_ptr = pcm.ctypes.data_as(ctypes.POINTER(ctypes.c_float))
            self._lib.tinyasr_file_push(file_ptr, pcm_ptr, int(pcm.size))
            self._lib.tinyasr_file_finish(file_ptr)

            while True:
                raw_json = self._lib.tinyasr_file_next(file_ptr)
                if not raw_json:
                    break
                decoded = raw_json.decode("utf-8", errors="replace") if isinstance(raw_json, bytes) else str(raw_json)
                if not decoded.strip():
                    continue
                try:
                    payload = json.loads(decoded)
                except json.JSONDecodeError:
                    logger.warning("TinyASR returned invalid JSON chunk: %r", decoded[:120])
                    continue
                if isinstance(payload, list):
                    for entry in payload:
                        if isinstance(entry, dict):
                            words.append(entry)
                elif isinstance(payload, dict):
                    words.append(payload)
        finally:
            self._lib.tinyasr_file_free(file_ptr)

        return words

    def transcribe(
        self,
        audio: np.ndarray,
        *,
        initial_prompt: str | None = None,
        language: str | None = None,
        beam_size: int | None = None,
    ) -> str:
        """Transcribe a 16 kHz mono float32 numpy array."""
        trimmed = trim_edge_silence(audio)
        if trimmed.size == 0:
            return ""

        with self._lock:
            effective_prompt = self.initial_prompt if initial_prompt is None else initial_prompt
            words = self._decode_words_locked(
                trimmed,
                initial_prompt=effective_prompt,
                language=language,
                beam_size=beam_size,
            )
            tokens = [str(w.get("text") or "").strip() for w in words]
            raw_text = " ".join(tok for tok in tokens if tok).strip()
            if not raw_text:
                return ""
            return clean_whisper_hallucinations(raw_text, initial_prompt=effective_prompt)

    def transcribe_segments(
        self,
        audio: np.ndarray,
        *,
        initial_prompt: str | None = None,
        sample_rate: int = 16000,
        language: str | None = None,
    ) -> list[TranscriptSegment]:
        """Transcribe a 16 kHz mono float32 array and return timestamped segments."""
        if audio.size == 0:
            return []

        above = np.flatnonzero(np.abs(audio) >= 0.003)
        if above.size < max(1, int(sample_rate * 0.01)):
            return []
        pad_samples = int(sample_rate * 120 / 1000)
        trim_start = max(0, int(above[0]) - pad_samples)
        trim_end = min(len(audio), int(above[-1]) + 1 + pad_samples)
        trimmed = audio[trim_start:trim_end]
        if trimmed.size == 0:
            return []
        rms = float(np.sqrt(np.mean(np.square(trimmed, dtype=np.float32))))
        if rms < 0.0012:
            return []
        offset_sec = float(trim_start) / float(max(1, sample_rate))

        with self._lock:
            effective_prompt = self.initial_prompt if initial_prompt is None else initial_prompt
            words = self._decode_words_locked(
                trimmed,
                initial_prompt=effective_prompt,
                language=language,
                beam_size=None,
            )
            return _group_words_to_segments(
                words,
                offset_sec=offset_sec,
                initial_prompt=effective_prompt,
            )
