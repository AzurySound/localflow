"""Main application controller and state machine for LocalFlow."""

from __future__ import annotations

import logging
import math
import threading
import time

from PySide6.QtCore import QObject, QPoint, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import QApplication

from localflow.asr.chunked_session import ChunkedASRSession
from localflow.asr.tinyasr_engine import TinyASREngine
from localflow.asr.whisper_engine import ASRStatus, WhisperEngine
from localflow.audio.loopback_recorder import MeetingAudioRecorder
from localflow.audio.recorder import AudioRecorder, list_input_devices
from localflow.audio.sound_fx import play_cue
from localflow.autostart import set_autostart_enabled
from localflow.commands import (
    AtcTimerClient,
)
from localflow.config import (
    AppConfig,
    apply_performance_profile,
    get_app_data_dir,
    is_portable_mode,
    load_config,
    save_config,
)
from localflow.controllers import _DictationControllerMixin, _MeetingControllerMixin
from localflow.controllers.types import AppState, _FnWorker
from localflow.diagnostics import UiFreezeWatchdog, configure_logging
from localflow.hotkey.capslock_hook import GlobalHotkeyListener
from localflow.i18n import LanguageCode, normalize_language, tr
from localflow.injector.win32_paste import Win32TextInjector
from localflow.injector.window_context import ActiveWindowContext, get_active_window_context
from localflow.llm.downloader import (
    DownloadCancelledError,
    DownloadProgress,
    find_local_whisper_model_path,
    get_tinyasr_models_dir,
    get_whisper_model_dir,
    is_tinyasr_downloaded,
)
from localflow.llm.embedded_polisher import EmbeddedLlamaPolisher
from localflow.llm.ollama_polisher import (
    OllamaPolisher,
    find_ollama_launch_command,
    launch_ollama_background,
)
from localflow.notetaker.session import MeetingSession
from localflow.notetaker.storage import MeetingStorage
from localflow.storage import HistoryStorage
from localflow.ui.context_menu import (
    QuickMenuCallbacks,
    QuickMenuState,
    build_pill_menu,
)
from localflow.ui.meeting_window import MeetingSideWindow, ShortMeetingModal
from localflow.ui.overlay_pill import FloatingPillWidget
from localflow.ui.settings_window import SettingsWindow
from localflow.ui.theme import resolve_theme
from localflow.ui.tray import LocalFlowTray
from localflow.vocabulary import (
    build_whisper_initial_prompt,
    parse_vocabulary,
)

logger = logging.getLogger("localflow")


def _setup_logging() -> None:
    configure_logging()


class LocalFlowController(_MeetingControllerMixin, _DictationControllerMixin, QObject):
    """Coordinates hotkey, audio capture, ASR, Ollama polishing, UI, and Win32 paste."""

    _asr_loaded = Signal(int, object)
    _asr_failed = Signal(int, str)
    _asr_download_progress = Signal(int, object)  # gen, DownloadProgress
    _stage_polishing = Signal(str)
    _stage_injecting = Signal()
    _pipeline_done = Signal(bool, str, str, str)  # llm_fallback_needed, llm_err, final_text, raw_text
    _timer_command_done = Signal(bool, str, str)  # ok, notice_text, raw_text
    _pipeline_empty = Signal(str)
    _pipeline_error = Signal(str)
    _profile_ready = Signal(str, object)  # profile, available_models (or None)
    _partial_text_ready = Signal(int, str)  # session_gen, partial_text
    _auto_stop_requested = Signal(int)  # session_gen
    _ollama_start_status = Signal(bool, str)  # ready_ok, notice_text
    _meeting_stopped_done = Signal(int)  # meeting_id
    _meeting_warning_signal = Signal(str)
    _meeting_summary_step = Signal(int, str, int, int)  # meeting_id, stage, step, total
    _meeting_summary_done = Signal(int, bool, str)  # meeting_id, too_short, err

    def __init__(self, app: QApplication) -> None:
        super().__init__()
        _setup_logging()
        self._app = app
        self._config = load_config()
        self._lang: LanguageCode = normalize_language(self._config.language)
        self._storage = HistoryStorage()
        self._meeting_storage = MeetingStorage()
        try:
            recovered = self._meeting_storage.recover_orphaned_recordings()
            if recovered:
                logger.info("Recovered %d orphaned recording meeting(s) on startup", recovered)
        except Exception:
            logger.debug("Orphaned meeting recovery failed", exc_info=True)
        self._state = AppState.IDLE
        self._asr_load_gen = 0
        self._session_gen = 0
        self._chunked_session: ChunkedASRSession | None = None
        self._dictation_using_meeting_tap = False
        self._pending_window_context: ActiveWindowContext | None = None
        self._pending_selected_text: str | None = None
        self._is_command_mode = False
        self._shutting_down = False
        self._summarizing_meeting_ids: set[int] = set()
        self._asr_status_kind = "loading"
        self._asr_status_obj: ASRStatus | None = None
        self._last_asr_error: str = ""
        self._asr_load_cancel: threading.Event = threading.Event()
        self._asr_downloading = False
        self._asr_download_pct = -1
        self._asr_load_started_at = 0.0
        self._start_recording_when_ready = False
        self._ollama_start_prompted = False
        self._asr_status_text = tr("menu.asr_loading_model", self._lang, model=self._asr_model_short())
        recent = self._storage.list_recent(limit=1)
        self._last_dictation_text: str = recent[0].final_text if recent else ""
        self._last_raw_text: str = recent[0].raw_text if recent else ""
        self._last_external_hwnd: int | None = None
        self._pool = QThreadPool.globalInstance()

        self._snooze_timer = QTimer(self)
        self._snooze_timer.setSingleShot(True)
        self._snooze_timer.timeout.connect(self._on_unsnooze)

        self._warming_timer = QTimer(self)
        self._warming_timer.setInterval(250)
        self._warming_timer.timeout.connect(self._update_warming_pill)

        self._history_cleanup_timer = QTimer(self)
        self._history_cleanup_timer.setInterval(60_000)
        self._history_cleanup_timer.timeout.connect(self._run_history_auto_cleanup)
        self._history_cleanup_timer.start()

        self._recorder = AudioRecorder()
        self._meeting_recorder = MeetingAudioRecorder()
        self._injector = Win32TextInjector()
        self._asr = self._build_asr(self._config)
        self._polisher = self._build_polisher(self._config)
        self._atc_client = self._build_atc_client(self._config)
        self._meeting_session = MeetingSession(
            storage=self._meeting_storage,
            whisper_engine=self._asr,
            recorder=self._meeting_recorder,
            vocabulary=parse_vocabulary(self._config.custom_vocabulary),
            whisper_prompt=self._config.whisper_initial_prompt,
            diarization_enabled=self._config.notetaker_diarization_enabled,
            expected_remote_speakers=self._config.notetaker_expected_speakers,
            lang=self._lang,
        )
        self._meeting_pill_timer = QTimer(self)
        self._meeting_pill_timer.setInterval(1000)
        self._meeting_pill_timer.timeout.connect(self._on_meeting_pill_tick)

        initial_pos = (
            (self._config.pill_x, self._config.pill_y)
            if self._config.pill_x is not None and self._config.pill_y is not None
            else None
        )
        resolved_theme = resolve_theme(self._config.theme)
        self._pill = FloatingPillWidget(initial_pos=initial_pos)
        self._pill.set_theme(resolved_theme)
        self._pill.set_language(self._lang)
        self._pill.set_level_provider(
            lambda: (
                self._meeting_recorder.mic_level
                if self._dictation_using_meeting_tap
                else self._recorder.latest_level
            )
        )
        self._pill.set_live_preview_enabled(self._config.live_preview_enabled)
        self._pill.set_idle_bar_enabled(self._config.show_idle_bar)
        self._pill.set_has_last_dictation(bool(self._last_dictation_text))
        self._tray = LocalFlowTray(
            llm_enabled=self._config.llm_enabled,
            profile=self._config.performance_profile,
            asr_backend=self._config.asr_backend,
            show_idle_bar=self._config.show_idle_bar,
            selected_mic_index=self._config.audio_device_index,
            theme=resolved_theme,
            lang=self._lang,
        )
        if self._last_dictation_text:
            self._tray.set_last_dictation_preview(self._last_dictation_text)
        if self._last_raw_text:
            self._tray.set_last_raw_preview(self._last_raw_text)
        self._settings = SettingsWindow(self._config, self._storage, self._meeting_storage)
        self._meeting_window = MeetingSideWindow(
            self._meeting_storage,
            llm_factory=lambda: self._polisher if self._config.llm_enabled else None,
            lang=self._lang,
            theme=resolved_theme,
        )
        nt = self._settings.notetaker_tab
        mw = self._meeting_window.workspace
        def llm_getter():
            return self._polisher if self._config.llm_enabled else None

        def lvl_getter():
            return (
                self._meeting_recorder.mic_level,
                self._meeting_recorder.system_level,
                self._meeting_recorder.elapsed_sec,
            )
        nt.set_llm_factory(llm_getter)
        nt.set_level_provider(lvl_getter)
        mw.set_llm_factory(llm_getter)
        mw.set_level_provider(lvl_getter)
        nt.set_expected_speakers(self._config.notetaker_expected_speakers)
        mw.set_expected_speakers(self._config.notetaker_expected_speakers)

        def _on_utt(utt, spk) -> None:
            nt.notify_utterance(utt.meeting_id, utt, spk)
            mw.notify_utterance(utt.meeting_id, utt, spk)

        def _on_interim(mid: int, ch: str, spk_key: str, txt: str) -> None:
            nt.notify_interim_text(mid, ch, spk_key, txt)
            mw.notify_interim_text(mid, ch, spk_key, txt)

        def _on_spks(mid: int) -> None:
            nt.notify_speakers_updated(mid)
            mw.notify_speakers_updated(mid)

        self._meeting_session.on_utterance = _on_utt
        self._meeting_session.on_interim_text = _on_interim
        self._meeting_session.on_speakers_updated = _on_spks
        self._meeting_session.on_warning = self._meeting_warning_signal.emit
        self._hotkey = GlobalHotkeyListener(threshold_ms=self._config.double_tap_ms)
        if hasattr(self._hotkey, "set_hotkey_mode"):
            self._hotkey.set_hotkey_mode(self._config.hotkey_mode)

        self._connect_signals()
        self._run_history_auto_cleanup()
        self._tray.show()
        self._restore_pill_idle()
        self._hotkey.start()
        self._freeze_watchdog = UiFreezeWatchdog(self, on_recovered=self._on_watchdog_recovered)
        self._freeze_watchdog.start()
        self._load_asr_async()

        if not self._config.first_run_completed:
            self._settings.show_settings()

    def show_hub(self) -> None:
        """Bring the Hub/Settings window to the foreground (also called on second instance launch)."""
        self._settings.show_and_focus()

    def _open_first_run_setup(self) -> None:
        self._settings.show_and_focus()
        self._settings._navigate_to("settings")

    def _refresh_asr_status_label(self) -> None:
        if self._asr_status_kind == "ready" and self._asr_status_obj is not None:
            st = self._asr_status_obj
            self._asr_status_text = f"ASR: {st.model_name} ({st.device}/{st.compute_type})"
        elif self._asr_status_kind == "error":
            self._asr_status_text = tr("menu.asr_load_error", self._lang)
        else:
            self._asr_status_text = tr(
                "menu.asr_loading_model", self._lang, model=self._asr_model_short()
            )
        self._tray.set_asr_status(self._asr_status_text)
        if hasattr(self._settings, "set_asr_live_state"):
            label = (
                self._asr_status_obj.model_name
                if self._asr_status_kind == "ready" and self._asr_status_obj is not None
                else self._asr_model_short()
            )
            self._settings.set_asr_live_state(
                self._asr_status_kind,
                label,
                self._last_asr_error if self._asr_status_kind == "error" else "",
            )

    def _apply_language(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self._pill.set_language(self._lang)
        self._tray.set_language(self._lang)
        self._meeting_window.retranslate(self._lang)
        self._refresh_asr_status_label()

    def _on_language_preview(self, lang: str) -> None:
        self._apply_language(lang)

    def _apply_resolved_theme(self, theme_mode: str | None = None) -> None:
        mode = theme_mode if theme_mode is not None else self._config.theme
        resolved = resolve_theme(mode)
        self._pill.set_theme(resolved)
        self._tray.set_theme(resolved)
        self._settings.apply_theme(mode)
        self._meeting_window.set_theme(resolved)

    def _on_theme_preview(self, mode: str) -> None:
        resolved = resolve_theme(mode)
        self._pill.set_theme(resolved)
        self._tray.set_theme(resolved)
        self._meeting_window.set_theme(resolved)

    def _on_system_theme_changed(self, *_args) -> None:
        if not self._shutting_down and self._config.theme == "system":
            self._apply_resolved_theme("system")

    @staticmethod
    def _active_llm_label(cfg: AppConfig) -> str:
        if cfg.llm_backend == "embedded":
            if cfg.embedded_llm_custom_path.strip():
                from pathlib import Path

                return Path(cfg.embedded_llm_custom_path.strip()).stem
            return cfg.embedded_llm_model_id
        return cfg.ollama_model

    def _asr_model_short(self) -> str:
        if self._config.asr_backend == "tinyasr":
            return f"tinyasr-{self._config.tinyasr_model}"
        return self._config.whisper_model

    def _asr_display_label(self) -> str:
        if self._config.asr_backend == "tinyasr":
            return f"TinyASR {self._config.tinyasr_model}"
        return f"Whisper {self._config.whisper_model}"

    def _asr_download_dir(self):
        if self._config.asr_backend == "tinyasr":
            return get_tinyasr_models_dir()
        return get_whisper_model_dir(self._config.whisper_model)

    def _build_asr(self, cfg: AppConfig) -> WhisperEngine | TinyASREngine:
        vocab = parse_vocabulary(cfg.custom_vocabulary)
        effective_prompt = build_whisper_initial_prompt(cfg.whisper_initial_prompt, vocab)
        if cfg.asr_backend == "tinyasr":
            return TinyASREngine(
                model_pack=cfg.tinyasr_model,
                beam_size=cfg.whisper_beam_size,
                initial_prompt=effective_prompt,
            )
        return WhisperEngine(
            model_name=cfg.whisper_model,
            device=cfg.whisper_device,
            compute_type=cfg.whisper_compute_type,
            beam_size=cfg.whisper_beam_size,
            initial_prompt=effective_prompt,
        )

    @staticmethod
    def _build_atc_client(cfg: AppConfig) -> AtcTimerClient:
        return AtcTimerClient(
            api_url=cfg.atc_api_url,
            launch_command=cfg.atc_launch_command,
        )

    def _build_polisher(self, cfg: AppConfig) -> OllamaPolisher | EmbeddedLlamaPolisher:
        vocab = parse_vocabulary(cfg.custom_vocabulary)
        if cfg.llm_backend == "embedded":
            return EmbeddedLlamaPolisher(
                model_id=cfg.embedded_llm_model_id,
                custom_model_path=cfg.embedded_llm_custom_path,
                system_prompt=cfg.llm_system_prompt,
                timeout_sec=cfg.ollama_timeout_sec,
                keep_alive=cfg.ollama_keep_alive,
                num_ctx=cfg.ollama_num_ctx,
                num_gpu=cfg.ollama_num_gpu,
                vocabulary=vocab,
                lang=cfg.language,
            )
        return OllamaPolisher(
            base_url=cfg.ollama_url,
            model=cfg.ollama_model,
            system_prompt=cfg.llm_system_prompt,
            timeout_sec=cfg.ollama_timeout_sec,
            keep_alive=cfg.ollama_keep_alive,
            num_ctx=cfg.ollama_num_ctx,
            num_gpu=cfg.ollama_num_gpu,
            vocabulary=vocab,
            lang=cfg.language,
        )

    def _connect_signals(self) -> None:
        self._hotkey.toggle_requested.connect(self._on_toggle)
        self._hotkey.command_requested.connect(self._on_command_toggle)
        self._hotkey.cancel_requested.connect(self._on_cancel)

        self._asr_loaded.connect(self._on_asr_loaded)
        self._asr_failed.connect(self._on_asr_failed)
        self._asr_download_progress.connect(
            self._on_asr_download_progress, Qt.ConnectionType.QueuedConnection
        )
        self._stage_polishing.connect(self._on_stage_polishing)
        self._stage_injecting.connect(self._on_stage_injecting)
        self._pipeline_done.connect(self._on_pipeline_done)
        self._timer_command_done.connect(self._on_timer_command_done)
        self._pipeline_empty.connect(self._on_pipeline_empty)
        self._pipeline_error.connect(self._on_pipeline_error)
        self._profile_ready.connect(self._apply_fetched_profile)
        self._partial_text_ready.connect(
            self._on_partial_text_ready, Qt.ConnectionType.QueuedConnection
        )
        self._auto_stop_requested.connect(
            self._on_auto_stop, Qt.ConnectionType.QueuedConnection
        )
        self._ollama_start_status.connect(
            self._on_ollama_start_status, Qt.ConnectionType.QueuedConnection
        )

        self._tray.open_settings_requested.connect(self._settings.show_settings)
        self._tray.toggle_llm_requested.connect(self._on_toggle_llm_from_tray)
        self._tray.profile_selected.connect(self._on_profile_selected)
        self._tray.asr_backend_selected.connect(self._on_asr_backend_selected)
        self._tray.mic_selected.connect(self._on_mic_selected)
        self._tray.toggle_idle_bar_requested.connect(self._on_toggle_idle_bar)
        self._tray.snooze_1h_requested.connect(self._on_snooze_1h)
        self._tray.unsnooze_requested.connect(self._on_unsnooze)
        self._tray.reset_position_requested.connect(self._on_reset_pill_position)
        self._tray.copy_last_dictation_requested.connect(self._on_copy_last_dictation)
        self._tray.copy_last_raw_requested.connect(self._on_copy_last_raw)
        self._tray.meeting_toggle_requested.connect(self._on_toggle_meeting_default)
        self._tray.reconnect_hotkey_requested.connect(self._on_reconnect_hotkey)
        self._tray.quit_requested.connect(self.shutdown)

        self._pill.position_changed.connect(self._on_pill_moved)
        self._pill.toggle_requested.connect(self._on_toggle)
        self._pill.cancel_requested.connect(self._on_cancel)
        self._pill.copy_last_requested.connect(self._on_copy_last_dictation)
        self._pill.download_clicked.connect(self._open_first_run_setup)
        self._pill.meeting_clicked.connect(self._open_active_or_hub_meeting)
        self._pill.context_menu_requested.connect(self._on_pill_context_menu)

        nt = self._settings.notetaker_tab
        mw = self._meeting_window.workspace
        nt.start_meeting_requested.connect(self.start_meeting)
        nt.stop_meeting_requested.connect(self.stop_meeting)
        nt.resume_meeting_requested.connect(self.resume_meeting)
        nt.regenerate_summary_requested.connect(self._run_meeting_summary_async)
        nt.open_side_window_requested.connect(
            lambda mid: self._meeting_window.open_for_meeting(
                mid, recording=(self._meeting_session.is_active and self._meeting_session.active_meeting is not None and self._meeting_session.active_meeting.id == mid)
            )
        )
        nt.meeting_updated.connect(self._sync_side_window_from_hub)
        nt.expected_speakers_changed.connect(self._on_notetaker_expected_speakers_changed)

        mw.start_meeting_requested.connect(self.start_meeting)
        mw.stop_meeting_requested.connect(self.stop_meeting)
        mw.resume_meeting_requested.connect(self.resume_meeting)
        mw.regenerate_summary_requested.connect(self._run_meeting_summary_async)
        mw.meeting_updated.connect(self._sync_hub_from_side_window)
        mw.expected_speakers_changed.connect(self._on_notetaker_expected_speakers_changed)
        mw.delete_meeting_requested.connect(lambda _mid: nt.refresh_meetings())
        self._meeting_window.back_to_hub_requested.connect(self._settings.show_notetaker)

        self._meeting_stopped_done.connect(self._on_meeting_stopped_ui)
        self._meeting_summary_step.connect(self._on_meeting_summary_step_ui, Qt.ConnectionType.QueuedConnection)
        self._meeting_summary_done.connect(self._on_meeting_summary_done_ui, Qt.ConnectionType.QueuedConnection)
        self._meeting_warning_signal.connect(
            lambda msg: self._pill.show_notice(msg[:48], is_error=True, duration_ms=2600)
        )

        self._settings.config_saved.connect(self._on_config_saved)
        self._settings.history_retention_changed.connect(self._on_history_retention_changed)
        self._settings.reset_pill_position_requested.connect(self._on_reset_pill_position)
        self._settings.theme_preview_requested.connect(self._on_theme_preview)
        self._settings.language_preview_requested.connect(self._on_language_preview)
        self._settings.llm_download_progress_changed.connect(self._on_llm_download_progress)
        self._settings.llm_download_ended.connect(self._on_llm_download_ended)
        self._settings.asr_retry_requested.connect(self._load_asr_async)
        self._settings.insights_accent_changed.connect(self._on_insights_accent_changed)
        try:
            self._app.styleHints().colorSchemeChanged.connect(self._on_system_theme_changed)
        except Exception:
            pass

    def _on_history_retention_changed(self, cfg: AppConfig) -> None:
        self._config = self._config.model_copy(
            update={
                "history_auto_delete_enabled": cfg.history_auto_delete_enabled,
                "history_auto_delete_value": cfg.history_auto_delete_value,
                "history_auto_delete_unit": cfg.history_auto_delete_unit,
                "history_hard_delete": cfg.history_hard_delete,
            }
        )
        self._run_history_auto_cleanup()

    def _run_history_auto_cleanup(self) -> None:
        if not self._config.history_auto_delete_enabled:
            return
        try:
            removed = self._storage.apply_auto_cleanup(
                enabled=self._config.history_auto_delete_enabled,
                value=self._config.history_auto_delete_value,
                unit=self._config.history_auto_delete_unit,
                hard=self._config.history_hard_delete,
            )
            if removed > 0 and self._settings.isVisible():
                self._settings.refresh_history()
                if self._config.history_hard_delete:
                    self._settings.refresh_insights()
        except Exception:
            logger.exception("Failed to run automatic history cleanup")

    def _load_asr_async(self) -> None:
        self._asr_load_cancel.set()
        cancel_ev = threading.Event()
        self._asr_load_cancel = cancel_ev
        self._asr_load_gen += 1
        gen = self._asr_load_gen
        asr_ref = self._asr
        model_label = self._asr_model_short()
        dl_lang = self._lang
        self._asr_status_kind = "loading"
        self._asr_status_obj = None
        self._last_asr_error = ""
        self._asr_load_started_at = time.monotonic()
        self._refresh_asr_status_label()

        if self._config.asr_backend == "tinyasr":
            needs_download = not is_tinyasr_downloaded(self._config.tinyasr_model)
        else:
            needs_download = find_local_whisper_model_path(self._config.whisper_model) is None
        if needs_download:
            self._asr_downloading = True
            self._asr_download_pct = 0
            dest_dir = self._asr_download_dir()
            label = self._asr_display_label()
            self._pill.show_downloading(label, 0)
            self._settings.set_external_download_progress(
                label,
                DownloadProgress(stage=label, downloaded_bytes=0, total_bytes=0),
                dest_dir,
            )
            try:
                msg_key = (
                    "onboarding.tray_whisper_portable"
                    if is_portable_mode()
                    else "onboarding.tray_whisper_installed"
                )
                self._tray.showMessage(
                    tr("onboarding.tray_title", dl_lang),
                    tr(msg_key, dl_lang, model=model_label, path=str(get_app_data_dir())),
                    self._tray.MessageIcon.Information,
                    6000,
                )
            except Exception:
                pass
        else:
            self._asr_downloading = False
            self._asr_download_pct = -1

        def _work() -> None:
            try:
                try:
                    status = asr_ref.load(
                        on_progress=lambda prog: self._asr_download_progress.emit(gen, prog),
                        cancel_event=cancel_ev,
                        lang=dl_lang,
                    )
                except TypeError:
                    status = asr_ref.load()
                if cancel_ev.is_set():
                    return
                self._asr_loaded.emit(gen, status)
            except DownloadCancelledError:
                logger.info("ASR download cancelled (gen=%d model=%s)", gen, model_label)
            except Exception as exc:
                if cancel_ev.is_set():
                    return
                self._asr_failed.emit(gen, str(exc))

        self._pool.start(_FnWorker(_work))

    def _on_asr_download_progress(self, gen: int, progress: object) -> None:
        if gen != self._asr_load_gen or not isinstance(progress, DownloadProgress):
            return
        self._asr_downloading = True
        pct = progress.percent if progress.total_bytes > 0 else -1
        self._asr_download_pct = pct
        label = self._asr_display_label()
        self._settings.set_external_download_progress(
            label, progress, self._asr_download_dir()
        )
        if self._state == AppState.IDLE:
            self._pill.show_downloading(label, pct)

    def _on_llm_download_progress(self, label: str, percent: int) -> None:
        if self._state == AppState.IDLE and not self._asr_downloading:
            self._pill.show_downloading(label, percent)

    def _on_llm_download_ended(self) -> None:
        if self._state == AppState.IDLE and not self._asr_downloading:
            self._restore_pill_idle()

    def _update_warming_pill(self) -> None:
        if self._shutting_down or self._asr.status.ready or self._asr_downloading:
            self._warming_timer.stop()
            return
        if self._state != AppState.IDLE:
            return
        elapsed = max(0.0, time.monotonic() - self._asr_load_started_at)
        remaining = max(0.0, float(self._config.last_asr_load_sec) - elapsed)
        sec = int(math.ceil(remaining))
        if sec >= 1:
            base = tr("pill.warming_queued" if self._start_recording_when_ready else "pill.warming", self._lang)
            text = tr("pill.warming_sec", self._lang, label=base, sec=sec)
        else:
            text = tr("pill.warming_almost", self._lang)
        self._pill.show_warming(text, queued=self._start_recording_when_ready)

    def _on_asr_loaded(self, gen: int, status: ASRStatus) -> None:
        if gen != self._asr_load_gen:
            return
        was_downloading = self._asr_downloading
        queued_start = self._start_recording_when_ready
        was_warming = self._warming_timer.isActive()
        self._warming_timer.stop()
        self._start_recording_when_ready = False

        if self._asr_load_started_at > 0 and not was_downloading:
            measured = max(1.5, min(30.0, time.monotonic() - self._asr_load_started_at))
            if abs(measured - self._config.last_asr_load_sec) >= 0.5:
                self._config = self._config.model_copy(update={"last_asr_load_sec": round(measured, 1)})
                try:
                    save_config(self._config)
                except Exception:
                    pass

        self._asr_downloading = False
        self._asr_download_pct = -1
        self._asr_load_started_at = 0.0
        self._ollama_start_prompted = False
        self._settings.clear_external_download()
        self._asr_status_kind = "ready"
        self._asr_status_obj = status
        self._last_asr_error = ""
        self._refresh_asr_status_label()
        if self._config.llm_enabled and self._config.ollama_warmup_on_start:
            self._pool.start(_FnWorker(self._polisher.warmup))

        if queued_start and self._state == AppState.IDLE:
            self._hotkey.set_recording_active(False)
            self._start_recording()
            return

        if was_downloading and self._state == AppState.IDLE:
            self._pill.show_notice(tr("onboarding.pill_ready", self._lang), duration_ms=3000)
        elif was_warming and self._state == AppState.IDLE:
            self._pill.show_notice(tr("pill.ready", self._lang), duration_ms=1400)

    def _format_asr_error_for_pill(self, err: str) -> str:
        text = (err or "").strip()
        if (
            self._config.asr_backend == "tinyasr"
            and ("404" in text or "not found" in text.lower())
        ):
            return "TinyASR runtime not published yet (404)"
        return text[:64]

    def _on_asr_failed(self, gen: int, err: str) -> None:
        if gen != self._asr_load_gen:
            return
        self._warming_timer.stop()
        self._start_recording_when_ready = False
        self._hotkey.set_recording_active(False)
        self._asr_downloading = False
        self._asr_download_pct = -1
        self._asr_load_started_at = 0.0
        self._ollama_start_prompted = False
        self._settings.clear_external_download()
        self._asr_status_kind = "error"
        self._asr_status_obj = None
        self._last_asr_error = err
        logger.error(
            "ASR load/download failed (backend=%s model=%s): %s",
            self._config.asr_backend,
            self._asr_model_short(),
            err,
        )
        self._refresh_asr_status_label()
        pill_err = self._format_asr_error_for_pill(err)
        self._pill.show_notice(
            tr("notice.asr_error", self._lang, err=pill_err),
            is_error=True,
            duration_ms=6000,
        )
        try:
            self._tray.showMessage(
                f"LocalFlow — {self._asr_display_label()}",
                pill_err if len(err) > 240 else err,
                self._tray.MessageIcon.Warning,
                8000,
            )
        except Exception:
            pass

    def _should_show_idle_bar(self) -> bool:
        return bool(self._config.show_idle_bar) and not self._snooze_timer.isActive()

    def _restore_pill_idle(self) -> None:
        show_idle = self._should_show_idle_bar()
        self._pill.set_idle_bar_enabled(show_idle)
        if self._state != AppState.IDLE:
            return
        if self._meeting_session.is_active:
            self._pill.show_meeting(self._meeting_recorder.elapsed_sec)
            return
        if show_idle:
            self._pill.show_idle_bar()
        else:
            self._pill.hide_pill()


    def _on_pill_context_menu(self, global_pos: QPoint) -> None:
        state = QuickMenuState(
            asr_status=self._asr_status_text,
            selected_mic_index=self._config.audio_device_index,
            profile=self._config.performance_profile,
            llm_enabled=self._config.llm_enabled,
            live_preview_enabled=self._config.live_preview_enabled,
            show_idle_bar=self._config.show_idle_bar,
            is_snoozed=self._snooze_timer.isActive(),
            last_dictation_preview=self._last_dictation_text,
            last_raw_preview=self._last_raw_text,
            is_meeting_active=self._meeting_session.is_active,
            asr_backend=self._config.asr_backend,
        )
        callbacks = QuickMenuCallbacks(
            on_select_mic=self._on_mic_selected,
            on_select_profile=self._on_profile_selected,
            on_select_asr_backend=self._on_asr_backend_selected,
            on_toggle_llm=self._on_toggle_llm_from_tray,
            on_toggle_live_preview=self._on_toggle_live_preview,
            on_toggle_idle_bar=self._on_toggle_idle_bar,
            on_snooze_1h=self._on_snooze_1h,
            on_unsnooze=self._on_unsnooze,
            on_reset_position=self._on_reset_pill_position,
            on_copy_last_dictation=self._on_copy_last_dictation,
            on_copy_last_raw=self._on_copy_last_raw,
            on_open_settings=self._settings.show_settings,
            on_toggle_meeting=self._on_toggle_meeting_default,
            on_open_history=self._settings.show_history,
            on_paste_last_dictation=self._on_paste_last_dictation,
            on_quit=self.shutdown,
        )
        self._last_external_hwnd = self._capture_external_hwnd()
        menu = build_pill_menu(
            state,
            callbacks,
            parent=self._pill,
            theme=resolve_theme(self._config.theme),
            lang=self._lang,
        )
        sz = menu.sizeHint()
        if self._pill.isVisible():
            anchor = self._pill.frameGeometry()
            popup_x = anchor.center().x() - sz.width() // 2
            popup_y = anchor.top() - sz.height() - 10
            screen = QGuiApplication.screenAt(anchor.center()) or QGuiApplication.primaryScreen()
        else:
            popup_x = global_pos.x() - sz.width() // 2
            popup_y = global_pos.y() - sz.height() - 10
            screen = QGuiApplication.screenAt(global_pos) or QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            popup_x = max(geo.x() + 6, min(popup_x, geo.x() + geo.width() - sz.width() - 6))
            popup_y = max(geo.y() + 6, min(popup_y, geo.y() + geo.height() - sz.height() - 6))

        self._pill.set_context_menu_open(True)
        try:
            menu.exec(QPoint(popup_x, popup_y))
        finally:
            self._pill.set_context_menu_open(False)

    def _on_mic_selected(self, device_index: object) -> None:
        idx = device_index if isinstance(device_index, int) else None
        mic_label = tr("notice.mic_system_short", self._lang)
        mic_name = ""
        if idx is not None:
            try:
                for dev in list_input_devices():
                    if dev.index == idx:
                        mic_name = dev.name
                        mic_label = dev.name[:24]
                        break
            except Exception:
                mic_label = f"#{idx}"
        self._config = self._config.model_copy(
            update={"audio_device_index": idx, "audio_device_name": mic_name}
        )
        save_config(self._config)
        self._tray.set_selected_mic(idx)
        self._settings.sync_from_config(self._config)
        self._pill.show_notice(
            tr("notice.mic_switched", self._lang, name=mic_label), duration_ms=1600
        )

    def _on_watchdog_recovered(self, stall_sec: float) -> None:
        if stall_sec >= 4.0 and not self._shutting_down:
            logger.info("Reinstalling CapsLock hook after %.2fs UI/system stall", stall_sec)
            self._hotkey.reinstall_hook()

    def _on_reconnect_hotkey(self) -> None:
        self._hotkey.reinstall_hook()
        self._pill.show_notice(tr("notice.hotkey_reconnected", self._lang), duration_ms=1600)

    def _on_toggle_live_preview(self, enabled: bool) -> None:
        self._config = self._config.model_copy(update={"live_preview_enabled": bool(enabled)})
        save_config(self._config)
        self._pill.set_live_preview_enabled(bool(enabled))
        self._settings.sync_from_config(self._config)

    def _on_toggle_idle_bar(self, enabled: bool) -> None:
        enabled = bool(enabled)
        if enabled and self._snooze_timer.isActive():
            self._snooze_timer.stop()
            self._tray.set_snoozed(False)
        self._config = self._config.model_copy(update={"show_idle_bar": enabled})
        save_config(self._config)
        self._tray.set_idle_bar_checked(enabled)
        self._settings.sync_from_config(self._config)
        self._restore_pill_idle()

    def _on_snooze_1h(self) -> None:
        self._snooze_timer.start(3600 * 1000)
        self._tray.set_snoozed(True)
        self._restore_pill_idle()

    def _on_unsnooze(self) -> None:
        self._snooze_timer.stop()
        self._tray.set_snoozed(False)
        self._restore_pill_idle()

    def _on_reset_pill_position(self) -> None:
        self._config = self._config.model_copy(update={"pill_x": None, "pill_y": None})
        save_config(self._config)
        self._pill.reset_position()
        self._restore_pill_idle()

    def _on_toggle_llm_from_tray(self, enabled: bool) -> None:
        if enabled:
            self._ollama_start_prompted = False
        self._config = self._config.model_copy(update={"llm_enabled": enabled})
        save_config(self._config)
        self._tray.set_llm_checked(enabled)
        self._settings.sync_from_config(self._config)

    def _on_pill_moved(self, x: int, y: int) -> None:
        self._config = self._config.model_copy(update={"pill_x": x, "pill_y": y})
        save_config(self._config)

    def _on_profile_selected(self, profile: str) -> None:
        polisher = self._polisher

        def _fetch() -> None:
            models: list[str] | None = None
            try:
                models = polisher.list_models()
            except Exception:
                pass
            self._profile_ready.emit(profile, models)

        self._pool.start(_FnWorker(_fetch))

    def _apply_fetched_profile(self, profile: str, models: object) -> None:
        avail = models if isinstance(models, list) else None
        new_cfg = apply_performance_profile(self._config, profile, available_ollama_models=avail)  # type: ignore[arg-type]
        self._apply_config(new_cfg)
        self._settings.sync_from_config(new_cfg)
        self._pill.show_notice(
            tr("notice.mode_switched", self._lang, profile=profile), duration_ms=1600
        )

    def _on_asr_backend_selected(self, backend: str) -> None:
        if backend not in ("whisper", "tinyasr") or backend == self._config.asr_backend:
            return
        new_cfg = self._config.model_copy(update={"asr_backend": backend})
        self._apply_config(new_cfg)
        self._settings.sync_from_config(new_cfg)
        engine_lbl = "TinyASR" if backend == "tinyasr" else "Whisper"
        self._pill.show_notice(
            tr("notice.asr_switched", self._lang, engine=engine_lbl), duration_ms=1600
        )

    def _on_insights_accent_changed(self, accent: str) -> None:
        if accent == self._config.insights_accent:
            return
        self._config = self._config.model_copy(update={"insights_accent": accent})
        save_config(self._config)

    def _on_config_saved(self, new_cfg: AppConfig) -> None:
        self._apply_config(new_cfg)

    def _apply_config(self, new_cfg: AppConfig) -> None:
        old_cfg = self._config
        old_polisher = self._polisher

        asr_changed = (
            new_cfg.asr_backend != old_cfg.asr_backend
            or new_cfg.tinyasr_model != old_cfg.tinyasr_model
            or new_cfg.whisper_model != old_cfg.whisper_model
            or new_cfg.whisper_device != old_cfg.whisper_device
            or new_cfg.whisper_compute_type != old_cfg.whisper_compute_type
            or new_cfg.whisper_beam_size != old_cfg.whisper_beam_size
        )
        should_evict_llm = (
            new_cfg.ollama_num_gpu == 0
            or new_cfg.llm_backend != old_cfg.llm_backend
            or new_cfg.ollama_model != old_cfg.ollama_model
            or new_cfg.embedded_llm_model_id != old_cfg.embedded_llm_model_id
            or new_cfg.embedded_llm_custom_path != old_cfg.embedded_llm_custom_path
            or not new_cfg.llm_enabled
        )

        self._config = new_cfg
        if (
            (new_cfg.llm_enabled and not old_cfg.llm_enabled)
            or new_cfg.llm_backend != old_cfg.llm_backend
            or new_cfg.ollama_url != old_cfg.ollama_url
        ):
            self._ollama_start_prompted = False
        save_config(new_cfg)
        if new_cfg.autostart_enabled != old_cfg.autostart_enabled:
            set_autostart_enabled(new_cfg.autostart_enabled)
        self._hotkey.set_threshold_ms(new_cfg.double_tap_ms)
        if hasattr(self._hotkey, "set_hotkey_mode"):
            self._hotkey.set_hotkey_mode(new_cfg.hotkey_mode)
        self._pill.set_live_preview_enabled(new_cfg.live_preview_enabled)
        self._polisher = self._build_polisher(new_cfg)
        self._atc_client = self._build_atc_client(new_cfg)
        self._tray.set_llm_checked(new_cfg.llm_enabled)
        self._tray.set_profile_checked(new_cfg.performance_profile)
        if hasattr(self._tray, "set_asr_backend_checked"):
            self._tray.set_asr_backend_checked(new_cfg.asr_backend)
        self._tray.set_selected_mic(new_cfg.audio_device_index)
        self._tray.set_idle_bar_checked(new_cfg.show_idle_bar)
        self._apply_language(new_cfg.language)
        self._apply_resolved_theme(new_cfg.theme)
        self._restore_pill_idle()

        def _cleanup_old_polisher() -> None:
            if should_evict_llm:
                old_polisher.unload()
            old_polisher.close()

        self._pool.start(_FnWorker(_cleanup_old_polisher))

        if not should_evict_llm and new_cfg.llm_enabled and new_cfg.ollama_warmup_on_start:
            self._pool.start(_FnWorker(self._polisher.warmup))

        vocab = parse_vocabulary(new_cfg.custom_vocabulary)
        self._meeting_session.vocabulary = vocab
        self._meeting_session.whisper_prompt = new_cfg.whisper_initial_prompt
        self._meeting_session.diarization_enabled = new_cfg.notetaker_diarization_enabled
        self._meeting_session.set_expected_remote_speakers(new_cfg.notetaker_expected_speakers)
        self._settings.notetaker_tab.set_expected_speakers(new_cfg.notetaker_expected_speakers)
        self._meeting_window.workspace.set_expected_speakers(new_cfg.notetaker_expected_speakers)
        self._meeting_session.lang = self._lang

        if asr_changed:
            old_asr = self._asr
            self._asr = self._build_asr(new_cfg)
            self._meeting_session.whisper_engine = self._asr
            old_asr.unload()
            self._load_asr_async()
        else:
            effective_prompt = build_whisper_initial_prompt(new_cfg.whisper_initial_prompt, vocab)
            self._asr.set_initial_prompt(effective_prompt)

    def shutdown(self) -> None:
        if self._shutting_down:
            return
        self._shutting_down = True
        self._asr_load_cancel.set()
        self._freeze_watchdog.stop()
        try:
            self._app.styleHints().colorSchemeChanged.disconnect(self._on_system_theme_changed)
        except Exception:
            pass
        self._session_gen += 1
        self._warming_timer.stop()
        self._start_recording_when_ready = False
        self._hotkey.stop()
        session = self._chunked_session
        self._chunked_session = None
        if session is not None:
            session.cancel()
        if self._recorder.is_recording:
            self._recorder.stop()
        if self._meeting_session.is_active:
            self._meeting_pill_timer.stop()
            self._meeting_session.stop()
        self._pending_window_context = None
        self._pending_selected_text = None
        self._is_command_mode = False
        self._polisher.close()
        self._tray.hide()
        self._pill.hide()
        self._meeting_window.hide()
        self._pool.waitForDone(1000)
        self._app.quit()

__all__ = [
    "AppState",
    "AudioRecorder",
    "HistoryStorage",
    "LocalFlowController",
    "OllamaPolisher",
    "ShortMeetingModal",
    "WhisperEngine",
    "Win32TextInjector",
    "_FnWorker",
    "_setup_logging",
    "find_ollama_launch_command",
    "get_active_window_context",
    "get_app_data_dir",
    "launch_ollama_background",
    "list_input_devices",
    "load_config",
    "play_cue",
    "save_config",
]
