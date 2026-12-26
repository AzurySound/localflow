"""Meeting & Notetaker recording/summary lifecycle mixin for LocalFlowController."""

from __future__ import annotations

import logging
import sys
import threading
import time

from localflow.audio.loopback_recorder import AudioMode
from localflow.audio.recorder import resolve_input_device
from localflow.config import save_config
from localflow.controllers.types import AppState, _FnWorker
from localflow.diagnostics import log_slow_op
from localflow.i18n import tr
from localflow.notetaker.summarizer import MeetingSummarizer
from localflow.ui.meeting_window import ShortMeetingModal
from localflow.ui.theme import resolve_theme
from localflow.vocabulary import parse_vocabulary

logger = logging.getLogger("localflow")


def _app_attr(name: str, default):
    mod = sys.modules.get("localflow.app")
    return getattr(mod, name, default) if mod is not None else default


class _MeetingControllerMixin:
    """Mixin handling meeting recording, pause/resume, stop, and async summary generation."""

    def _on_meeting_pill_tick(self) -> None:
        if self._meeting_session.is_active and self._state == AppState.IDLE:
            self._pill.show_meeting(self._meeting_recorder.elapsed_sec)

    def _on_toggle_meeting_default(self) -> None:
        if self._meeting_session.is_active:
            self.stop_meeting()
        else:
            self.start_meeting(self._config.notetaker_audio_mode)

    def start_meeting(self, audio_mode: str = "dual") -> None:
        if self._meeting_session.is_active:
            return
        if not self._asr.status.ready:
            self._pill.show_notice(tr("notice.model_loading", self._lang), is_error=True, duration_ms=2000)
            return
        mode: AudioMode = "mic_only" if audio_mode == "mic_only" else "dual"
        self._meeting_session.whisper_engine = self._asr
        self._meeting_session.vocabulary = parse_vocabulary(self._config.custom_vocabulary)
        self._meeting_session.whisper_prompt = self._config.whisper_initial_prompt
        self._meeting_session.diarization_enabled = self._config.notetaker_diarization_enabled
        self._meeting_session.set_expected_remote_speakers(self._config.notetaker_expected_speakers)
        self._meeting_session.lang = self._lang
        try:
            resolved_mic = resolve_input_device(
                self._config.audio_device_index, self._config.audio_device_name
            )
            meeting = self._meeting_session.start(
                audio_mode=mode,
                mic_device_index=resolved_mic,
                loopback_device_index=self._config.notetaker_loopback_device_index,
            )
        except Exception as exc:
            logger.exception("Failed to start meeting")
            self._pill.show_notice(
                tr("notice.mic_error", self._lang, err=str(exc)[:30]),
                is_error=True,
                duration_ms=2500,
            )
            return
        self._tray.set_meeting_active(True)
        self._settings.notetaker_tab.set_recording_state(True, meeting.id)
        self._meeting_window.open_for_meeting(meeting.id, recording=True)
        self._meeting_pill_timer.start()
        self._restore_pill_idle()

    def resume_meeting(self, meeting_id: int) -> None:
        if self._meeting_session.is_active:
            return
        if not self._asr.status.ready:
            self._pill.show_notice(tr("notice.model_loading", self._lang), is_error=True, duration_ms=2000)
            return
        self._meeting_session.whisper_engine = self._asr
        self._meeting_session.vocabulary = parse_vocabulary(self._config.custom_vocabulary)
        self._meeting_session.whisper_prompt = self._config.whisper_initial_prompt
        self._meeting_session.diarization_enabled = self._config.notetaker_diarization_enabled
        self._meeting_session.set_expected_remote_speakers(self._config.notetaker_expected_speakers)
        self._meeting_session.lang = self._lang
        try:
            resolved_mic = resolve_input_device(
                self._config.audio_device_index, self._config.audio_device_name
            )
            meeting = self._meeting_session.resume(
                meeting_id,
                mic_device_index=resolved_mic,
                loopback_device_index=self._config.notetaker_loopback_device_index,
            )
        except Exception as exc:
            logger.exception("Failed to resume meeting")
            self._pill.show_notice(
                tr("notice.mic_error", self._lang, err=str(exc)[:30]),
                is_error=True,
                duration_ms=2500,
            )
            return
        if meeting is None:
            return
        self._tray.set_meeting_active(True)
        self._settings.notetaker_tab.set_recording_state(True, meeting.id)
        self._meeting_window.open_for_meeting(meeting.id, recording=True)
        self._meeting_pill_timer.start()
        self._restore_pill_idle()

    def _on_notetaker_expected_speakers_changed(self, count: int) -> None:
        val = max(0, min(12, int(count)))
        if val != self._config.notetaker_expected_speakers:
            self._config = self._config.model_copy(update={"notetaker_expected_speakers": val})
            _app_attr('save_config', save_config)(self._config)
        self._meeting_session.set_expected_remote_speakers(val)
        self._settings.notetaker_tab.set_expected_speakers(val)
        self._meeting_window.workspace.set_expected_speakers(val)

    def _open_active_or_hub_meeting(self) -> None:
        active = self._meeting_session.active_meeting
        if active is not None:
            self._meeting_window.open_for_meeting(active.id, recording=True)
        else:
            self.start_meeting(self._config.notetaker_audio_mode)

    def _sync_hub_from_side_window(self, mid: int) -> None:
        nt = self._settings.notetaker_tab
        if nt.workspace.current_meeting_id == mid:
            if nt.workspace.isVisible():
                nt.workspace.set_meeting(mid)
            else:
                nt.workspace._dirty_while_hidden = True
        nt._refresh_list_labels_only()

    def _sync_side_window_from_hub(self, mid: int) -> None:
        mw = self._meeting_window.workspace
        if mw.current_meeting_id == mid:
            if mw.isVisible():
                mw.set_meeting(mid)
            else:
                mw._dirty_while_hidden = True

    def stop_meeting(self) -> None:
        if not self._meeting_session.is_active:
            return
        active = self._meeting_session.active_meeting
        mid = active.id if active is not None else None
        self._meeting_pill_timer.stop()
        self._tray.set_meeting_active(False)
        self._settings.notetaker_tab.set_recording_state(False, None)
        self._meeting_window.workspace.set_recording_state(False, None)
        if mid is not None:
            total_steps = 2 if (self._config.llm_enabled and self._config.notetaker_auto_summary) else 1
            self._settings.notetaker_tab.notify_summary_step(mid, "refine", 1, total_steps)
            self._meeting_window.workspace.set_summary_step(mid, "refine", 1, total_steps)
        self._restore_pill_idle()

        def _worker() -> None:
            rec = self._meeting_session.stop()
            if rec is not None:
                self._meeting_stopped_done.emit(rec.id)

        self._pool.start(_app_attr('_FnWorker', _FnWorker)(_worker))

    def _is_meeting_accidental(self, meeting_id: int) -> bool:
        meeting = self._meeting_storage.get_meeting(meeting_id)
        if meeting is None or (meeting.summary_md or "").strip():
            return False
        utterances = self._meeting_storage.get_utterances(meeting_id)
        word_count = sum(len(u.text.split()) for u in utterances)
        return word_count < 15 or (meeting.duration_sec < 12.0 and word_count < 25)

    def _confirm_short_meeting(self, meeting_id: int) -> str:
        dlg = _app_attr('ShortMeetingModal', ShortMeetingModal)(
            lang=self._lang,
            theme=resolve_theme(self._config.theme),
            anchor_widget=self._meeting_window if self._meeting_window.isVisible() else None,
        )
        dlg.exec()
        return dlg.choice

    def _on_meeting_stopped_ui(self, meeting_id: int) -> None:
        self._restore_pill_idle()
        if self._is_meeting_accidental(meeting_id):
            self._meeting_storage.update_meeting(meeting_id, status="done")
            self._settings.notetaker_tab.notify_summary_done(meeting_id, too_short=True)
            self._meeting_window.workspace.set_summary_done(meeting_id, too_short=True)
            if self._confirm_short_meeting(meeting_id) == "discard":
                self._meeting_storage.delete_meeting(meeting_id, hard=True)
                if self._meeting_window.workspace.current_meeting_id == meeting_id:
                    self._meeting_window.hide()
                self._settings.notetaker_tab.refresh_meetings()
                self._pill.show_notice(
                    tr("notetaker.discarded_notice", self._lang),
                    duration_ms=1600,
                )
                return

        self._settings.notetaker_tab.refresh_meetings(select_id=meeting_id)
        self._meeting_window.workspace.set_meeting(meeting_id)
        if self._config.llm_enabled and self._config.notetaker_auto_summary:
            self._run_meeting_summary_async(meeting_id, force=False)
        else:
            rec = self._meeting_storage.get_meeting(meeting_id)
            if rec is not None and rec.status in ("recording", "summarizing"):
                self._meeting_storage.update_meeting(meeting_id, status="ready")
            self._meeting_summary_done.emit(meeting_id, False, "")

    def _run_meeting_summary_async(self, meeting_id: int, force: bool = False) -> None:
        if meeting_id in self._summarizing_meeting_ids:
            return
        if not self._config.llm_enabled or self._polisher is None:
            self._meeting_summary_done.emit(meeting_id, False, tr("notetaker.llm_unavailable", self._lang))
            return
        target_lang = self._lang
        polisher = self._polisher
        storage = self._meeting_storage
        self._summarizing_meeting_ids.add(meeting_id)
        self._meeting_storage.update_meeting(meeting_id, status="summarizing")
        self._meeting_summary_step.emit(meeting_id, "analyze", 1, 2)

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                summarizer = MeetingSummarizer(polisher)  # type: ignore[arg-type]
                res = summarizer.summarize_meeting(
                    storage,
                    meeting_id,
                    lang=target_lang,
                    force=force,
                    on_step=lambda stage, step, total: self._meeting_summary_step.emit(
                        meeting_id, stage, step, total
                    ),
                )
                log_slow_op(
                    logger,
                    "meeting_summary",
                    time.monotonic() - t0,
                    warn_sec=30.0,
                    info_sec=1.0,
                    meeting_id=meeting_id,
                    force=force,
                    too_short=res.too_short,
                )
                self._meeting_summary_done.emit(meeting_id, res.too_short, "")
            except Exception as exc:
                log_slow_op(
                    logger,
                    "meeting_summary_error",
                    time.monotonic() - t0,
                    warn_sec=0.0,
                    meeting_id=meeting_id,
                    err=str(exc)[:120],
                )
                storage.update_meeting(meeting_id, status="error")
                self._meeting_summary_done.emit(meeting_id, False, str(exc))
            finally:
                self._summarizing_meeting_ids.discard(meeting_id)

        threading.Thread(target=_worker, name="LocalFlow-MeetingSummary", daemon=True).start()

    def _on_meeting_summary_step_ui(self, meeting_id: int, stage: str, step: int, total: int) -> None:
        self._settings.notetaker_tab.notify_summary_step(meeting_id, stage, step, total)
        self._meeting_window.workspace.set_summary_step(meeting_id, stage, step, total)

    def _on_meeting_summary_done_ui(self, meeting_id: int, too_short: bool, err: str) -> None:
        self._settings.notetaker_tab.notify_summary_done(meeting_id, too_short=too_short, error=err)
        self._meeting_window.workspace.set_summary_done(meeting_id, too_short=too_short, error=err)
        if err:
            self._pill.show_notice(tr("notetaker.summary_error", self._lang), duration_ms=3500)

