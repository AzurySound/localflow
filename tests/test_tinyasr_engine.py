"""Tests for Telegram TinyASR engine wrapper, downloader, config, and Settings UI."""

from __future__ import annotations

import ctypes
import gzip
import io
import json
import zipfile
from pathlib import Path

import httpx
import numpy as np
import pytest

from localflow.asr.tinyasr_engine import TinyASREngine
from localflow.config import AppConfig, load_config, save_config
from localflow.diagnostics import build_diagnostics_summary
from localflow.llm.downloader import (
    TINYASR_HF_BASE,
    TINYASR_RUNTIME_URL,
    download_tinyasr_bundle,
    get_models_disk_usage,
    get_tinyasr_pack_paths,
    is_tinyasr_downloaded,
)
from localflow.storage import HistoryStorage
from localflow.ui.settings_window import SettingsWindow


class _CFunc:
    """Plain callable allowing ctypes-style .argtypes / .restype assignment."""

    def __init__(self, fn) -> None:
        self._fn = fn
        self.argtypes = None
        self.restype = None

    def __call__(self, *args):
        return self._fn(*args)


class _FakeTinyASRLib:
    def __init__(
        self,
        *,
        load_ok: bool = True,
        detected_lang: bytes = b"ru",
        detected_prob: float = 0.94,
        chunks: list[list[dict]] | None = None,
    ) -> None:
        self.load_ok = load_ok
        self.detected_lang = detected_lang
        self.detected_prob = detected_prob
        self._chunks = list(chunks) if chunks is not None else []
        self._next_idx = 0

        self.threads_set: int | None = None
        self.lid_threads_set: int | None = None
        self.lid_vad_len: int | None = None
        self.lid_called = 0
        self.last_lang: str | None = None
        self.last_beam: int | None = None
        self.last_context: tuple[str | None, float] | None = None
        self.pushed_samples = 0
        self.finished = False
        self.file_freed = 0
        self.model_freed = 0
        self.lid_freed = 0

        self.tinyasr_load_file = _CFunc(self._load_file)
        self.tinyasr_set_threads = _CFunc(self._set_threads)
        self.tinyasr_free = _CFunc(self._free_model)
        self.tinyasr_file_new = _CFunc(self._file_new)
        self.tinyasr_file_set_context = _CFunc(self._file_set_context)
        self.tinyasr_file_push = _CFunc(self._file_push)
        self.tinyasr_file_finish = _CFunc(self._file_finish)
        self.tinyasr_file_next = _CFunc(self._file_next)
        self.tinyasr_file_free = _CFunc(self._file_free)
        self.tinylid_load = _CFunc(self._lid_load)
        self.tinylid_set_vad = _CFunc(self._lid_set_vad)
        self.tinylid_set_threads = _CFunc(self._lid_set_threads)
        self.tinylid_detect = _CFunc(self._lid_detect)
        self.tinylid_free = _CFunc(self._lid_free)

    def _load_file(self, asr_path, vad_path, err_buf, err_len):
        if not self.load_ok:
            msg = b"corrupt tzf header"
            ctypes.memmove(err_buf, msg, len(msg))
            return None
        return 101

    def _set_threads(self, model_ptr, threads):
        assert model_ptr == 101
        self.threads_set = int(threads)

    def _free_model(self, model_ptr):
        assert model_ptr == 101
        self.model_freed += 1

    def _file_new(self, model_ptr, lang_bytes, beam, err_buf, err_len):
        assert model_ptr == 101
        self.last_lang = lang_bytes.decode("utf-8")
        self.last_beam = int(beam)
        self._next_idx = 0
        self.finished = False
        return 202

    def _file_set_context(self, file_ptr, title, description, caption, score):
        assert file_ptr == 202
        desc = description.decode("utf-8") if description else None
        self.last_context = (desc, float(score))

    def _file_push(self, file_ptr, pcm_ptr, count):
        assert file_ptr == 202
        self.pushed_samples += int(count)

    def _file_finish(self, file_ptr):
        assert file_ptr == 202
        self.finished = True

    def _file_next(self, file_ptr):
        assert file_ptr == 202
        assert self.finished
        if self._next_idx >= len(self._chunks):
            return None
        chunk = self._chunks[self._next_idx]
        self._next_idx += 1
        return json.dumps(chunk).encode("utf-8")

    def _file_free(self, file_ptr):
        assert file_ptr == 202
        self.file_freed += 1

    def _lid_load(self, buf_ptr, length):
        return 303 if length > 0 else None

    def _lid_set_vad(self, lid_ptr, buf_ptr, length):
        assert lid_ptr == 303
        self.lid_vad_len = int(length)
        return 0

    def _lid_set_threads(self, lid_ptr, threads):
        assert lid_ptr == 303
        self.lid_threads_set = int(threads)

    def _lid_detect(self, lid_ptr, pcm_ptr, count, cands, lang_out, lang_len, prob_out):
        assert lid_ptr == 303
        self.lid_called += 1
        ctypes.memmove(lang_out, self.detected_lang, len(self.detected_lang))
        prob_out._obj.value = self.detected_prob
        return 0

    def _lid_free(self, lid_ptr):
        assert lid_ptr == 303
        self.lid_freed += 1


def _make_speech_audio(duration_sec: float = 0.5, sample_rate: int = 16000) -> np.ndarray:
    t = np.linspace(0.0, duration_sec, int(sample_rate * duration_sec), dtype=np.float32)
    return 0.2 * np.sin(2.0 * np.pi * 220.0 * t).astype(np.float32)


def test_tinyasr_engine_load_transcribe_and_unload(tmp_path: Path) -> None:
    asr_path, vad_path, lid_path = get_tinyasr_pack_paths("en-ru-uk", tmp_path)
    asr_path.write_bytes(b"tzf-data")
    vad_path.write_bytes(b"vad-data")
    lid_path.write_bytes(b"lid-data")

    fake_lib = _FakeTinyASRLib(
        detected_lang=b"ru",
        detected_prob=0.92,
        chunks=[
            [{"text": "Привет", "start": 0.0, "end": 0.3}, {"text": "мир.", "start": 0.35, "end": 0.7}],
            [{"text": "Новый", "start": 1.8, "end": 2.1}, {"text": "тест", "start": 2.15, "end": 2.5}],
        ],
    )
    engine = TinyASREngine(
        "en-ru-uk",
        beam_size=3,
        initial_prompt="API, Python",
        threads=4,
        base_dir=tmp_path,
        _lib=fake_lib,
    )
    assert not engine.status.ready
    assert engine.cuda_fallback_active is False

    status = engine.load()
    assert status.ready is True
    assert status.device == "cpu"
    assert status.compute_type == "tinyasr"
    assert status.model_name == "tinyasr-en-ru-uk"
    assert fake_lib.threads_set == 4
    assert fake_lib.lid_threads_set == 4
    assert fake_lib.lid_vad_len == len(b"vad-data")

    audio = _make_speech_audio()
    text = engine.transcribe(audio)
    assert text == "Привет мир. Новый тест"
    assert fake_lib.lid_called == 1
    assert fake_lib.last_lang == "ru"
    assert fake_lib.last_beam == 3
    assert fake_lib.last_context == ("API, Python", 1.5)
    assert engine.last_detected_language == ("ru", pytest.approx(0.92, abs=1e-4))
    assert fake_lib.file_freed == 1

    # Explicit language bypasses TinyLID
    text_en = engine.transcribe(audio, language="en")
    assert text_en == "Привет мир. Новый тест"
    assert fake_lib.lid_called == 1
    assert fake_lib.last_lang == "en"
    assert fake_lib.file_freed == 2

    # Silence returns empty without invoking C decoder
    assert engine.transcribe(np.zeros(4000, dtype=np.float32)) == ""
    assert fake_lib.file_freed == 2

    # Timestamped segments split on sentence boundary / pause gap
    padded = np.concatenate([np.zeros(3200, dtype=np.float32), audio])
    segs = engine.transcribe_segments(padded, sample_rate=16000)
    assert len(segs) == 2
    assert segs[0].text == "Привет мир."
    assert segs[1].text == "Новый тест"
    assert segs[0].start > 0.0
    assert segs[1].start > segs[0].end

    engine.unload()
    assert not engine.status.ready
    assert fake_lib.model_freed == 1
    assert fake_lib.lid_freed == 1


def test_tinyasr_engine_load_error(tmp_path: Path) -> None:
    fake_lib = _FakeTinyASRLib(load_ok=False)
    engine = TinyASREngine("en-ru-uk", base_dir=tmp_path, _lib=fake_lib)
    with pytest.raises(RuntimeError, match="corrupt tzf header"):
        engine.load()
    assert not engine.status.ready
    assert engine.status.error is not None and "corrupt tzf header" in engine.status.error


def test_download_tinyasr_bundle_and_disk_usage(tmp_path: Path) -> None:
    zip_buf = io.BytesIO()
    with zipfile.ZipFile(zip_buf, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        zf.writestr("tinyasr.dll", b"MZ-FAKE-DLL")
        zf.writestr("LICENSE", b"GPL-3.0")
    zip_bytes = zip_buf.getvalue()

    tzf_bytes = gzip.compress(b"FAKE-TZF-MODEL-CONTENT")
    vad_bytes = gzip.compress(b"FAKE-SILERO-VAD")
    lid_bytes = gzip.compress(b"FAKE-TINYLID-BIN")

    requests_seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        url = str(request.url)
        requests_seen.append(url)
        if url == TINYASR_RUNTIME_URL:
            return httpx.Response(200, content=zip_bytes, headers={"content-length": str(len(zip_bytes))})
        if url == f"{TINYASR_HF_BASE}/en-ru-uk.tzf.gz":
            return httpx.Response(200, content=tzf_bytes, headers={"content-length": str(len(tzf_bytes))})
        if url == f"{TINYASR_HF_BASE}/silero_vad.onnx.gz":
            return httpx.Response(200, content=vad_bytes, headers={"content-length": str(len(vad_bytes))})
        if url == f"{TINYASR_HF_BASE}/tinylid.bin.gz":
            return httpx.Response(200, content=lid_bytes, headers={"content-length": str(len(lid_bytes))})
        return httpx.Response(404)

    assert not is_tinyasr_downloaded("en-ru-uk", tmp_path)
    progress_events = []

    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        dll_path, asr_path, vad_path, lid_path = download_tinyasr_bundle(
            "en-ru-uk",
            base_dir=tmp_path,
            on_progress=progress_events.append,
            client=client,
            lang="en",
        )

    assert dll_path.read_bytes() == b"MZ-FAKE-DLL"
    assert (dll_path.parent / "LICENSE").read_bytes() == b"GPL-3.0"
    assert asr_path.read_bytes() == b"FAKE-TZF-MODEL-CONTENT"
    assert vad_path.read_bytes() == b"FAKE-SILERO-VAD"
    assert lid_path.read_bytes() == b"FAKE-TINYLID-BIN"
    assert not list(asr_path.parent.glob("*.gz"))
    assert not list(dll_path.parent.glob("*.zip"))
    assert is_tinyasr_downloaded("en-ru-uk", tmp_path)
    assert len(progress_events) >= 4

    total_bytes, _ggufs = get_models_disk_usage(tmp_path)
    expected_model_bytes = (
        len(b"FAKE-TZF-MODEL-CONTENT") + len(b"FAKE-SILERO-VAD") + len(b"FAKE-TINYLID-BIN")
    )
    assert total_bytes >= expected_model_bytes

    # Second call should skip all downloads
    requests_seen.clear()
    with httpx.Client(transport=httpx.MockTransport(handler)) as client:
        download_tinyasr_bundle("en-ru-uk", base_dir=tmp_path, client=client)
    assert requests_seen == []


def test_config_roundtrip_and_diagnostics(tmp_path: Path) -> None:
    cfg_path = tmp_path / "config.json"
    cfg = AppConfig(asr_backend="tinyasr", tinyasr_model="en-ru-uk")
    save_config(cfg, cfg_path)
    loaded = load_config(cfg_path)
    assert loaded.asr_backend == "tinyasr"
    assert loaded.tinyasr_model == "en-ru-uk"

    diag = build_diagnostics_summary(loaded, log_path=tmp_path / "missing.log")
    assert "backend=tinyasr" in diag
    assert "tinyasr=en-ru-uk" in diag


def test_settings_ui_tinyasr_toggle_save_and_overflow(qtbot, tmp_path: Path) -> None:
    storage = HistoryStorage(tmp_path / "history.db")
    win = SettingsWindow(AppConfig(), storage)
    qtbot.addWidget(win)
    win.resize(960, 630)
    win.show()
    win._navigate_to("settings")
    qtbot.wait(30)
    win._advanced_toggle_btn.setChecked(True)
    qtbot.wait(30)

    # Default is Whisper
    assert win._asr_backend_combo.currentData() == "whisper"
    assert win._whisper_panel.isVisible()
    assert not win._tinyasr_panel.isVisible()

    # Switch to TinyASR
    tiny_idx = win._asr_backend_combo.findData("tinyasr")
    assert tiny_idx >= 0
    win._asr_backend_combo.setCurrentIndex(tiny_idx)
    qtbot.wait(30)
    assert not win._whisper_panel.isVisible()
    assert not win._whisper_label.isVisible()
    assert win._tinyasr_panel.isVisible()
    assert win._tinyasr_label.isVisible()
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    # Language switch to RU preserves TinyASR selection and stays overflow-free
    win.apply_language("ru")
    qtbot.wait(20)
    assert win._asr_backend_combo.currentData() == "tinyasr"
    assert win._tinyasr_model_combo.currentData() == "en-ru-uk"
    assert win._tinyasr_model_combo.currentText().startswith("↓ ")
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    with qtbot.waitSignal(win.config_saved, timeout=1000) as blocker:
        win._save_btn.click()

    saved: AppConfig = blocker.args[0]
    assert saved.asr_backend == "tinyasr"
    assert saved.tinyasr_model == "en-ru-uk"


def test_asr_error_does_not_hang_in_warming_state() -> None:
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from localflow.app import LocalFlowController

    ctrl = SimpleNamespace(
        _config=AppConfig(asr_backend="tinyasr", tinyasr_model="en-ru-uk"),
        _lang="en",
        _asr=MagicMock(status=MagicMock(ready=False)),
        _asr_load_gen=1,
        _asr_downloading=True,
        _asr_download_pct=0,
        _asr_load_started_at=1.0,
        _asr_status_kind="loading",
        _asr_status_obj=None,
        _last_asr_error="",
        _start_recording_when_ready=True,
        _ollama_start_prompted=False,
        _warming_timer=MagicMock(),
        _hotkey=MagicMock(),
        _settings=MagicMock(),
        _pill=MagicMock(),
        _tray=MagicMock(),
        _refresh_asr_status_label=MagicMock(),
    )
    ctrl._asr_model_short = lambda: LocalFlowController._asr_model_short(ctrl)
    ctrl._asr_display_label = lambda: LocalFlowController._asr_display_label(ctrl)
    ctrl._format_asr_error_for_pill = lambda err: LocalFlowController._format_asr_error_for_pill(ctrl, err)

    LocalFlowController._on_asr_failed(ctrl, 1, "404 Client Error: Not Found")
    assert ctrl._asr_status_kind == "error"
    assert ctrl._start_recording_when_ready is False
    ctrl._warming_timer.stop.assert_called_once()
    shown_msg = ctrl._pill.show_notice.call_args.args[0]
    assert "TinyASR runtime not published yet (404)" in shown_msg
    assert ctrl._pill.show_notice.call_args.kwargs["duration_ms"] == 6000

    # Subsequent dictation attempt must NOT restart warming timer ("almost ready")
    ctrl._pill.show_notice.reset_mock()
    ctrl._warming_timer.start.reset_mock()
    LocalFlowController._start_recording(ctrl)
    ctrl._warming_timer.start.assert_not_called()
    assert ctrl._start_recording_when_ready is False
    assert "TinyASR runtime not published yet (404)" in ctrl._pill.show_notice.call_args.args[0]
