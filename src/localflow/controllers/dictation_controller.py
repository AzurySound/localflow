"""Dictation, command-mode, and pipeline processing mixin for LocalFlowController."""

from __future__ import annotations

import ctypes
import logging
import sys
import time

import numpy as np
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication, QMessageBox

from localflow.asr.chunked_session import ChunkedASRSession
from localflow.audio.sound_fx import play_cue
from localflow.commands import format_timer_command_notice, parse_timer_command
from localflow.config import COMMAND_WHISPER_PROMPT
from localflow.controllers.types import AppState, _FnWorker
from localflow.i18n import tr
from localflow.injector.window_context import ActiveWindowContext, get_active_window_context
from localflow.llm.ollama_polisher import (
    find_ollama_launch_command,
    is_local_ollama_url,
    launch_ollama_background,
    should_bypass_llm,
    strip_long_dashes,
)
from localflow.styles import apply_style_postprocessing, resolve_style_profile, strip_final_period
from localflow.ui.theme import resolve_theme
from localflow.vocabulary import apply_vocabulary_replacements_with_count, parse_vocabulary

logger = logging.getLogger("localflow")


def _app_attr(name: str, default):
    mod = sys.modules.get("localflow.app")
    return getattr(mod, name, default) if mod is not None else default


class _DictationControllerMixin:
    """Mixin handling CapsLock dictation, command mode, live preview, and paste/timer output."""

    def _set_state(self, state: AppState) -> None:
        self._state = state
        self._tray.set_state_icon(state.value)
        self._hotkey.set_recording_active(state == AppState.RECORDING)

    def _safe_get_active_window_context(self) -> ActiveWindowContext | None:
        try:
            return _app_attr('get_active_window_context', get_active_window_context)()
        except Exception:
            logger.exception("Failed to read active window context")
            return None

    def _on_partial_text_ready(self, session_gen: int, text: str) -> None:
        if session_gen != self._session_gen:
            return
        if self._state != AppState.RECORDING or self._is_command_mode:
            return
        if self._config.live_preview_enabled:
            self._pill.set_preview_text(text)

    def _on_auto_stop(self, session_gen: int) -> None:
        if session_gen != self._session_gen:
            return
        if self._state == AppState.RECORDING:
            self._stop_and_process()

    def _on_copy_last_dictation(self) -> None:
        text = self._last_dictation_text
        if not text:
            recent = self._storage.list_recent(limit=1)
            if recent:
                text = recent[0].final_text
                self._last_dictation_text = text
        if not text:
            self._pill.show_notice(tr("notice.no_last_dictation", self._lang), duration_ms=1600)
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._pill.show_notice(tr("notice.last_copied", self._lang), duration_ms=1600)

    def _capture_external_hwnd(self) -> int | None:
        if sys.platform != "win32":
            return None
        try:
            hwnd = int(ctypes.windll.user32.GetForegroundWindow())
            if not hwnd:
                return None
            own_hwnds: set[int] = set()
            for w in (self._pill, self._settings, self._meeting_window):
                try:
                    if w is not None and w.isVisible():
                        own_hwnds.add(int(w.winId()))
                except Exception:
                    pass
            return None if hwnd in own_hwnds else hwnd
        except Exception:
            return None

    def _on_paste_last_dictation(self) -> None:
        text = self._last_dictation_text
        if not text:
            recent = self._storage.list_recent(limit=1)
            if recent:
                text = recent[0].final_text
                self._last_dictation_text = text
        if not text:
            self._pill.show_notice(tr("notice.no_last_dictation", self._lang), duration_ms=1600)
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        target_hwnd = self._last_external_hwnd
        self._last_external_hwnd = None
        paste_delay_ms = self._config.paste_delay_ms
        injector = self._injector

        def _work() -> None:
            if sys.platform == "win32" and target_hwnd:
                try:
                    ctypes.windll.user32.SetForegroundWindow(target_hwnd)
                    time.sleep(0.04)
                except Exception:
                    pass
            injector.inject(
                text,
                auto_space=False,
                restore_clipboard=False,
                paste_delay_ms=paste_delay_ms,
            )

        self._pool.start(_app_attr("_FnWorker", _FnWorker)(_work))

    def _on_copy_last_raw(self) -> None:
        text = self._last_raw_text
        if not text:
            recent = self._storage.list_recent(limit=1)
            if recent:
                text = recent[0].raw_text
                self._last_raw_text = text
        if not text:
            self._pill.show_notice(tr("notice.no_last_dictation", self._lang), duration_ms=1600)
            return
        clipboard = QApplication.clipboard()
        if clipboard is not None:
            clipboard.setText(text)
        self._pill.show_notice(tr("notice.raw_copied", self._lang), duration_ms=1600)

    def _on_toggle(self) -> None:
        if self._state == AppState.IDLE:
            self._start_recording()
        elif self._state == AppState.RECORDING:
            self._stop_and_process()

    def _prompt_start_ollama(self, *, can_launch: bool) -> str:
        """Show a topmost modal prompt asking the user to start Ollama."""
        box = QMessageBox()
        from localflow.ui.theme import apply_windows_titlebar_theme, build_dialog_stylesheet

        resolved = resolve_theme(self._config.theme)
        box.setWindowTitle(tr("ollama_prompt.title", self._lang))
        box.setText(
            tr(
                "ollama_prompt.body",
                self._lang,
                model=self._config.ollama_model,
                url=self._config.ollama_url,
            )
        )
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowFlags(box.windowFlags() | Qt.WindowType.WindowStaysOnTopHint)
        box.setStyleSheet(build_dialog_stylesheet(resolved))
        apply_windows_titlebar_theme(box, resolved)
        start_btn = (
            box.addButton(tr("ollama_prompt.btn_start", self._lang), QMessageBox.ButtonRole.AcceptRole)
            if can_launch
            else None
        )
        continue_btn = box.addButton(
            tr("ollama_prompt.btn_continue", self._lang), QMessageBox.ButtonRole.ActionRole
        )
        box.addButton(tr("ollama_prompt.btn_cancel", self._lang), QMessageBox.ButtonRole.RejectRole)
        box.exec()
        clicked = box.clickedButton()
        if start_btn is not None and clicked == start_btn:
            return "start"
        if clicked == continue_btn:
            return "continue"
        return "cancel"

    def _on_ollama_start_status(self, ready_ok: bool, msg: str) -> None:
        if self._state == AppState.IDLE:
            self._pill.show_notice(msg, is_error=not ready_ok, duration_ms=2600)

    def _check_ollama_ready_on_first_dictation(self) -> bool:
        """On first dictation with Ollama selected, prompt to start Ollama if unreachable."""
        if self._ollama_start_prompted:
            return True
        if not self._config.llm_enabled or self._config.llm_backend != "ollama":
            return True
        if not self._config.ollama_model.strip():
            return True
        if not hasattr(self._polisher, "is_reachable"):
            return True

        if self._polisher.is_reachable(timeout=0.5):
            self._ollama_start_prompted = True
            return True

        launch_cmd = (
            _app_attr('find_ollama_launch_command', find_ollama_launch_command)()
            if is_local_ollama_url(self._config.ollama_url)
            else None
        )
        choice = self._prompt_start_ollama(can_launch=launch_cmd is not None)
        if choice == "continue":
            self._ollama_start_prompted = True
            return True
        if choice != "start" or launch_cmd is None:
            return False

        self._ollama_start_prompted = True
        if not _app_attr('launch_ollama_background', launch_ollama_background)(launch_cmd):
            self._pill.show_notice(
                tr("notice.ollama_start_failed", self._lang), is_error=True, duration_ms=2600
            )
            return False

        self._pill.show_notice(tr("notice.ollama_starting", self._lang), duration_ms=6000)
        polisher = self._polisher
        lang = self._lang

        def _wait_ready() -> None:
            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline and not self._shutting_down:
                if polisher.is_reachable(timeout=0.5):
                    try:
                        polisher.warmup()
                    except Exception:
                        pass
                    self._ollama_start_status.emit(True, tr("notice.ollama_ready", lang))
                    return
                time.sleep(0.5)
            if not self._shutting_down:
                self._ollama_start_status.emit(False, tr("notice.ollama_start_failed", lang))

        self._pool.start(_app_attr("_FnWorker", _FnWorker)(_wait_ready))
        return False

    def _on_command_toggle(self) -> None:
        if self._state != AppState.IDLE:
            return
        if not self._asr.status.ready:
            if self._asr_downloading:
                self._pill.show_downloading(
                    self._asr_display_label(), self._asr_download_pct
                )
            elif self._asr_status_kind == "error":
                pill_err = self._format_asr_error_for_pill(self._last_asr_error)
                self._pill.show_notice(
                    tr("notice.asr_error", self._lang, err=pill_err),
                    is_error=True,
                    duration_ms=5000,
                )
            else:
                self._pill.show_notice(
                    tr("notice.model_loading", self._lang), is_error=True, duration_ms=1800
                )
            return
        if not self._check_ollama_ready_on_first_dictation():
            return

        if hasattr(self, "_settings") and hasattr(self._settings, "_stop_mic_test"):
            self._settings._stop_mic_test()
        window_ctx = self._safe_get_active_window_context()
        selected = self._injector.capture_selected_text()
        if not selected or not selected.strip():
            logger.info(
                "Command mode aborted: no selected text captured (app=%s)",
                window_ctx.app_name if window_ctx is not None else "unknown",
            )
            self._pill.show_notice(tr("notice.select_text_cmd", self._lang), duration_ms=2000)
            return

        self._session_gen += 1
        session_gen = self._session_gen
        silence_sec = (
            self._config.silence_auto_stop_sec if self._config.silence_auto_stop_enabled else None
        )
        on_timeout = (
            (lambda gen=session_gen: self._auto_stop_requested.emit(gen))
            if silence_sec is not None
            else None
        )

        try:
            if self._meeting_session.is_active:
                self._meeting_recorder.start_dictation_tap()
                self._dictation_using_meeting_tap = True
            else:
                self._dictation_using_meeting_tap = False
                try:
                    self._recorder.start(
                        device_index=self._config.audio_device_index,
                        device_name=self._config.audio_device_name,
                        silence_auto_stop_sec=silence_sec,
                        on_silence_timeout=on_timeout,
                    )
                except TypeError:
                    self._recorder.start(
                        device_index=self._config.audio_device_index,
                        silence_auto_stop_sec=silence_sec,
                        on_silence_timeout=on_timeout,
                    )
        except Exception as exc:
            logger.exception("Microphone start error")
            self._pill.show_notice(
                tr("notice.mic_error", self._lang, err=str(exc)[:30]),
                is_error=True,
                duration_ms=2500,
            )
            return

        self._chunked_session = None
        self._pending_window_context = window_ctx
        self._pending_selected_text = selected
        self._is_command_mode = True
        self._set_state(AppState.RECORDING)
        self._pill.set_preview_text("")
        self._pill.show_recording(command_mode=True)
        if self._config.play_sounds:
            _app_attr('play_cue', play_cue)("start")
        self._pool.start(_app_attr("_FnWorker", _FnWorker)(self._polisher.warmup))

    def _on_cancel(self) -> None:
        if self._start_recording_when_ready and self._state == AppState.IDLE:
            self._start_recording_when_ready = False
            self._warming_timer.stop()
            self._hotkey.set_recording_active(False)
            self._restore_pill_idle()
            return
        if self._state != AppState.RECORDING:
            return
        self._session_gen += 1
        session = self._chunked_session
        self._chunked_session = None
        self._pending_window_context = None
        self._pending_selected_text = None
        self._is_command_mode = False
        if session is not None:
            session.cancel()
        if self._dictation_using_meeting_tap:
            self._dictation_using_meeting_tap = False
            self._meeting_recorder.stop_dictation_tap()
        else:
            self._recorder.stop()
        self._set_state(AppState.IDLE)
        self._pill.show_notice(tr("notice.cancelled", self._lang), duration_ms=1100)
        if self._config.play_sounds:
            _app_attr('play_cue', play_cue)("cancel")

    def _start_recording(self) -> None:
        if not self._asr.status.ready:
            if self._asr_downloading:
                self._pill.show_downloading(
                    self._asr_display_label(), self._asr_download_pct
                )
            elif self._asr_status_kind == "error":
                pill_err = self._format_asr_error_for_pill(self._last_asr_error)
                self._pill.show_notice(
                    tr("notice.asr_error", self._lang, err=pill_err),
                    is_error=True,
                    duration_ms=5000,
                )
            else:
                self._start_recording_when_ready = True
                self._hotkey.set_recording_active(True)
                self._warming_timer.start()
                self._update_warming_pill()
            return
        if not self._check_ollama_ready_on_first_dictation():
            return

        if hasattr(self, "_settings") and hasattr(self._settings, "_stop_mic_test"):
            self._settings._stop_mic_test()
        window_ctx = self._safe_get_active_window_context()
        self._session_gen += 1
        session_gen = self._session_gen
        session = ChunkedASRSession(
            self._asr,
            on_partial_text=lambda text, gen=session_gen: self._partial_text_ready.emit(gen, text),
            fallback_lang="ru" if self._lang.startswith("ru") else "en",
            base_prompt=str(getattr(self._asr, "initial_prompt", "") or ""),
        )
        silence_sec = (
            self._config.silence_auto_stop_sec if self._config.silence_auto_stop_enabled else None
        )
        on_timeout = (
            (lambda gen=session_gen: self._auto_stop_requested.emit(gen))
            if silence_sec is not None
            else None
        )

        try:
            if self._meeting_session.is_active:
                self._meeting_recorder.start_dictation_tap()
                self._dictation_using_meeting_tap = True
                session.cancel()
                session = None
            else:
                self._dictation_using_meeting_tap = False
                try:
                    self._recorder.start(
                        device_index=self._config.audio_device_index,
                        device_name=self._config.audio_device_name,
                        pause_ms=750,
                        silence_auto_stop_sec=silence_sec,
                        on_segment=session.submit,
                        on_silence_timeout=on_timeout,
                    )
                except TypeError:
                    self._recorder.start(
                        device_index=self._config.audio_device_index,
                        pause_ms=750,
                        silence_auto_stop_sec=silence_sec,
                        on_segment=session.submit,
                        on_silence_timeout=on_timeout,
                    )
        except Exception as exc:
            if session is not None:
                session.cancel()
            logger.exception("Microphone start error")
            self._pill.show_notice(
                tr("notice.mic_error", self._lang, err=str(exc)[:30]),
                is_error=True,
                duration_ms=2500,
            )
            return

        self._chunked_session = session
        self._pending_window_context = window_ctx
        self._pending_selected_text = None
        self._is_command_mode = False
        self._set_state(AppState.RECORDING)
        self._pill.set_preview_text("")
        self._pill.show_recording()
        if self._config.play_sounds:
            _app_attr('play_cue', play_cue)("start")
        if self._config.llm_enabled:
            self._pool.start(_app_attr("_FnWorker", _FnWorker)(self._polisher.warmup))

    def _stop_and_process(self) -> None:
        if self._state != AppState.RECORDING:
            return
        self._session_gen += 1

        session = self._chunked_session
        window_ctx = self._pending_window_context
        selected_text = self._pending_selected_text
        is_command = self._is_command_mode

        self._chunked_session = None
        self._pending_window_context = None
        self._pending_selected_text = None
        self._is_command_mode = False

        full_audio = np.zeros(0, dtype=np.float32)
        if self._dictation_using_meeting_tap:
            self._dictation_using_meeting_tap = False
            audio = self._meeting_recorder.stop_dictation_tap()
            duration_sec = float(audio.size) / 16000.0
            if session is not None:
                session.cancel()
                session = None
        elif session is not None:
            if hasattr(self._recorder, "stop_chunked_with_full_audio"):
                audio, full_audio, duration_sec = self._recorder.stop_chunked_with_full_audio()
            else:
                audio, duration_sec = self._recorder.stop_chunked()
        else:
            audio, duration_sec = self._recorder.stop()

        if self._config.play_sounds:
            _app_attr('play_cue', play_cue)("stop")

        if duration_sec < self._config.min_duration_sec or (session is None and audio.size == 0):
            if session is not None:
                session.cancel()
            self._set_state(AppState.IDLE)
            self._restore_pill_idle()
            return

        self._set_state(AppState.TRANSCRIBING)
        self._pill.show_transcribing()

        cfg = self._config
        lang = self._lang
        asr = self._asr
        polisher = self._polisher
        atc_client = self._atc_client
        injector = self._injector
        storage = self._storage

        def _work() -> None:
            try:
                if session is not None:
                    use_full_gpu_pass = (
                        asr.status.device == "cuda"
                        and full_audio.size > 0
                        and duration_sec <= 600.0
                    )
                    if use_full_gpu_pass:
                        session.cancel()
                        raw_text = asr.transcribe(full_audio)
                    else:
                        raw_text = session.finalize(audio)
                        if (not raw_text or not raw_text.strip()) and session.errors:
                            self._pipeline_error.emit(str(session.errors[0]))
                            return
                elif is_command:
                    raw_text = asr.transcribe(audio, initial_prompt=COMMAND_WHISPER_PROMPT)
                else:
                    raw_text = asr.transcribe(audio)

                if not raw_text or not raw_text.strip():
                    msg = (
                        tr("notice.cmd_not_recognized", lang)
                        if is_command
                        else tr("notice.speech_not_recognized", lang)
                    )
                    self._pipeline_empty.emit(msg)
                    return

                if is_command:
                    self._stage_polishing.emit(tr("pill.command", lang))
                    res = polisher.transform_selection(
                        selected_text or "",
                        raw_text,
                        window_context=window_ctx,
                    )
                    if not res.used_llm or not res.text or not res.text.strip():
                        self._pipeline_error.emit(
                            res.error or tr("notice.llm_cmd_unavailable", lang)
                        )
                        return
                    final_text = res.text
                    self._stage_injecting.emit()
                    injector.inject(
                        final_text,
                        auto_space=False,
                        restore_clipboard=cfg.paste_restore_clipboard,
                        paste_delay_ms=cfg.paste_delay_ms,
                    )
                    storage.add_entry(
                        duration_sec=duration_sec,
                        raw_text=raw_text,
                        final_text=final_text,
                        llm_model=self._active_llm_label(cfg),
                        used_llm=True,
                        app_category=window_ctx.category if window_ctx is not None else "general",
                        app_name=window_ctx.app_name if window_ctx is not None else "",
                        is_command=True,
                        dict_fixes=0,
                        style_profile="command",
                    )
                    self._pipeline_done.emit(False, "", final_text, raw_text)
                    return

                if cfg.timer_commands_enabled:
                    timer_cmd = parse_timer_command(raw_text)
                    if timer_cmd is not None:
                        res = atc_client.execute(timer_cmd)
                        if res.ok:
                            notice = format_timer_command_notice(timer_cmd, lang)
                        elif res.error == "no_active_timer":
                            notice = tr("notice.timer_no_active", lang)
                        elif res.error == "timer_not_paused":
                            notice = tr("notice.timer_not_paused", lang)
                        elif res.error == "timer_not_found":
                            notice = tr("notice.timer_not_found", lang)
                        elif res.error == "launch_not_configured":
                            notice = tr("notice.timer_launch_missing", lang)
                        else:
                            notice = tr("notice.timer_error", lang)
                        storage.add_entry(
                            duration_sec=duration_sec,
                            raw_text=raw_text,
                            final_text=notice,
                            llm_model=None,
                            used_llm=False,
                            app_category=window_ctx.category if window_ctx is not None else "general",
                            app_name=window_ctx.app_name if window_ctx is not None else "",
                            is_command=True,
                            dict_fixes=0,
                            style_profile="timer_command",
                        )
                        self._timer_command_done.emit(res.ok, notice, raw_text)
                        return

                final_text = raw_text
                used_llm = False
                llm_err = ""
                vocab = parse_vocabulary(cfg.custom_vocabulary)
                dict_fixes = 0
                active_style = resolve_style_profile(
                    window_ctx,
                    auto_style_by_app=cfg.auto_style_by_app,
                    category_styles=cfg.category_styles,
                    app_style_overrides=cfg.app_style_overrides,
                    custom_instructions=cfg.style_custom_instructions,
                    messenger_strip_trailing_period=cfg.messenger_strip_trailing_period,
                    lang=lang,
                )
                effective_style_key = active_style.key if cfg.llm_enabled else "raw"

                if cfg.llm_enabled and active_style.use_llm and not should_bypass_llm(raw_text, active_style):
                    self._stage_polishing.emit(active_style.pill_label)
                    res = polisher.polish(
                        raw_text,
                        window_context=window_ctx,
                        style_profile=active_style,
                    )
                    final_text = res.text
                    used_llm = res.used_llm
                    llm_err = res.error or ""
                    if vocab.replacements:
                        _post, dict_fixes = apply_vocabulary_replacements_with_count(
                            raw_text, vocab.replacements
                        )
                    if vocab.terms and final_text:
                        low_raw = raw_text.casefold()
                        low_final = final_text.casefold()
                        for term in vocab.terms:
                            t_low = term.casefold()
                            if t_low in low_final and term not in raw_text and t_low in low_raw:
                                dict_fixes += 1
                else:
                    if vocab.replacements:
                        replaced, dict_fixes = apply_vocabulary_replacements_with_count(
                            raw_text, vocab.replacements
                        )
                        if replaced.strip() and replaced != raw_text:
                            final_text = replaced
                    if cfg.llm_enabled and active_style.use_llm:
                        final_text = apply_style_postprocessing(final_text, active_style)
                        final_text = strip_long_dashes(final_text)

                final_text = strip_final_period(final_text)
                is_term = bool(
                    window_ctx is not None
                    and window_ctx.app_name in ("Terminal", "PowerShell", "Command Prompt")
                )
                self._stage_injecting.emit()
                try:
                    injector.inject(
                        final_text,
                        auto_space=True,
                        restore_clipboard=cfg.paste_restore_clipboard,
                        paste_delay_ms=cfg.paste_delay_ms,
                        is_terminal=is_term,
                        smart_inline_case=cfg.smart_inline_case_enabled,
                        preserve_words=vocab.terms,
                    )
                except TypeError:
                    injector.inject(
                        final_text,
                        auto_space=True,
                        restore_clipboard=cfg.paste_restore_clipboard,
                        paste_delay_ms=cfg.paste_delay_ms,
                    )
                storage.add_entry(
                    duration_sec=duration_sec,
                    raw_text=raw_text,
                    final_text=final_text,
                    llm_model=self._active_llm_label(cfg) if used_llm else None,
                    used_llm=used_llm,
                    app_category=window_ctx.category if window_ctx is not None else "general",
                    app_name=window_ctx.app_name if window_ctx is not None else "",
                    is_command=False,
                    dict_fixes=dict_fixes,
                    style_profile=effective_style_key,
                )
                self._pipeline_done.emit(
                    bool(llm_err and cfg.llm_enabled and active_style.use_llm),
                    llm_err,
                    final_text,
                    raw_text,
                )
            except Exception as exc:
                if session is not None:
                    session.cancel()
                logger.exception("Pipeline error")
                self._pipeline_error.emit(str(exc))

        self._pool.start(_app_attr("_FnWorker", _FnWorker)(_work))

    def _on_stage_polishing(self, label: str = "") -> None:
        if self._state == AppState.TRANSCRIBING:
            self._set_state(AppState.POLISHING)
            self._pill.show_polishing(label or tr("pill.polishing", self._lang))

    def _on_stage_injecting(self) -> None:
        self._pill.hide_pill()

    def _on_pipeline_empty(self, msg: str) -> None:
        self._set_state(AppState.IDLE)
        self._pill.show_notice(msg, duration_ms=1400)

    def _on_pipeline_error(self, err: str) -> None:
        self._set_state(AppState.IDLE)
        self._pill.show_notice(
            tr("notice.error", self._lang, err=err[:36]), is_error=True, duration_ms=2600
        )

    def _on_pipeline_done(
        self, llm_fallback: bool, llm_err: str, final_text: str, raw_text: str = ""
    ) -> None:
        self._set_state(AppState.IDLE)
        self._run_history_auto_cleanup()
        if final_text:
            self._last_dictation_text = final_text
            self._tray.set_last_dictation_preview(final_text)
            self._pill.set_has_last_dictation(True)
        if raw_text:
            self._last_raw_text = raw_text
            self._tray.set_last_raw_preview(raw_text)
        if llm_fallback:
            logger.warning("LLM polish fallback: %s", llm_err)
            if self._config.llm_backend == "embedded":
                low_err = llm_err.lower()
                is_missing = any(
                    tok in low_err
                    for tok in ("не загружена", "не установлен", "not downloaded", "not installed")
                )
                msg = (
                    tr("notice.download_llm_raw", self._lang)
                    if is_missing
                    else tr("notice.embedded_llm_raw", self._lang)
                )
            else:
                msg = tr("notice.ollama_raw", self._lang)
            self._pill.show_notice(msg, duration_ms=2200)
        else:
            self._restore_pill_idle()

    def _on_timer_command_done(self, ok: bool, notice_text: str, raw_text: str = "") -> None:
        self._set_state(AppState.IDLE)
        self._run_history_auto_cleanup()
        if raw_text:
            self._last_raw_text = raw_text
            self._tray.set_last_raw_preview(raw_text)
        self._pill.show_notice(notice_text, is_error=not ok, duration_ms=2400)

