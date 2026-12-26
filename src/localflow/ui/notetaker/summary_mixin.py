"""Summary, action items, copy/regenerate, and diarization banner mixin for MeetingNoteWorkspace."""

from __future__ import annotations

import threading

from PySide6.QtCore import QMimeData, QRect, Qt
from PySide6.QtGui import QFontMetrics, QTextCursor
from PySide6.QtWidgets import (
    QApplication,
    QLabel,
    QMessageBox,
)

from localflow.i18n import tr
from localflow.llm.downloader import DownloadProgress, download_diarization_model
from localflow.llm.model_catalog import find_diarization_model_path
from localflow.notetaker.storage import (
    MeetingActionItem,
    format_timestamp,
)
from localflow.notetaker.summarizer import format_summary_markdown
from localflow.ui.icons import render_icon
from localflow.ui.notetaker.widgets import (
    _ActionItemRow,
)
from localflow.ui.theme import (
    apply_windows_titlebar_theme,
    build_dialog_stylesheet,
    get_theme_tokens,
)


class _WorkspaceSummaryMixin:
    """Mixin handling summary markdown, action items, copy actions, and diarization setup."""

    def _set_summary_markdown(self, md: str) -> None:
        normalized = format_summary_markdown(md)
        self._summary_view.setMarkdown(normalized)
        doc = self._summary_view.document()
        block = doc.firstBlock()
        while block.isValid():
            fmt = block.blockFormat()
            if fmt.headingLevel() > 0 and block.blockNumber() > 0:
                cursor = QTextCursor(block)
                new_fmt = block.blockFormat()
                new_fmt.setTopMargin(16.0)
                new_fmt.setBottomMargin(6.0)
                cursor.setBlockFormat(new_fmt)
            block = block.next()

    def _clear_action_items(self) -> None:
        while self._action_lay.count() > 0:
            item = self._action_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()

    def _render_action_items(self) -> None:
        self._clear_action_items()
        if self._current_meeting_id is None:
            self._update_action_scroll_height()
            return
        items: list[MeetingActionItem] = self._storage.get_action_items(self._current_meeting_id)
        if not items:
            empty = QLabel(tr("notetaker.no_action_items", self._lang))
            empty.setObjectName("FieldHint")
            self._action_lay.addWidget(empty)
            self._update_action_scroll_height()
            return
        for item in items:
            label = f"{item.text} ({item.owner})" if item.owner else item.text
            row = _ActionItemRow(
                label,
                checked=item.done,
                theme=self._theme,
                check_style=self._check_style,
            )
            row.toggled.connect(
                lambda checked, item_id=item.id: self._on_action_toggled(item_id, checked)
            )
            self._action_lay.addWidget(row)
        self._update_action_scroll_height()

    def _update_action_scroll_height(self) -> None:
        rows = self._action_container.findChildren(_ActionItemRow)
        if not rows:
            self._action_scroll.setFixedHeight(28)
            return
        vp_w = self._action_scroll.viewport().width()
        eff_w = vp_w if vp_w > 120 else max(300, self.width() - 40)
        lbl_w = max(180, eff_w - 36)
        total_h = 4
        for row in rows:
            lbl = row._lbl
            fm = QFontMetrics(lbl.font())
            text_h = fm.boundingRect(
                QRect(0, 0, lbl_w, 10000),
                Qt.TextFlag.TextWordWrap,
                lbl.text(),
            ).height()
            row_h = max(26, max(text_h, lbl.heightForWidth(lbl_w)) + 6)
            total_h += row_h + 4
        max_cap = max(110, int(max(420, self.height()) * 0.34))
        self._action_scroll.setFixedHeight(max(36, min(total_h, max_cap)))

    def _on_action_toggled(self, item_id: int, checked: bool) -> None:
        self._storage.set_action_item_done(item_id, checked)
        if self._current_meeting_id is not None:
            self.meeting_updated.emit(self._current_meeting_id)

    def _on_copy_transcript_clicked(self) -> None:
        if self._current_meeting_id is None:
            return
        speakers = {s.speaker_key: s.display_name for s in self._storage.get_speakers(self._current_meeting_id)}
        utterances = self._storage.get_utterances(self._current_meeting_id)
        txt = "\n".join(f"[{format_timestamp(u.start_sec)}] {speakers.get(u.speaker_key, u.speaker_key)}: {u.text}" for u in utterances)
        if txt:
            QApplication.clipboard().setText(txt)
            t = get_theme_tokens(self._theme)
            self._tr_copy_btn.setIcon(render_icon("check", t["accent"], 14))
            self._copy_reset_timer.start()

    def _on_copy_summary_clicked(self) -> None:
        if self._current_meeting_id is None:
            return
        meeting = self._storage.get_meeting(self._current_meeting_id)
        if meeting is None or not meeting.summary_md.strip():
            return
        formatted_md = format_summary_markdown(meeting.summary_md)
        mime = QMimeData()
        mime.setText(formatted_md)
        mime.setHtml(self._summary_view.toHtml())
        QApplication.clipboard().setMimeData(mime)
        t = get_theme_tokens(self._theme)
        self._copy_summary_btn.setIcon(render_icon("check", t["accent"], 13))
        self._copy_summary_reset_timer.start()

    def _on_regen_clicked(self) -> None:
        if self._current_meeting_id is None:
            return
        self._regen_btn.setEnabled(False)
        self._generate_summary_btn.setEnabled(False)
        self._retry_summary_btn.setEnabled(False)
        self._save_thoughts_now()
        self.regenerate_summary_requested.emit(self._current_meeting_id, False)

    def _on_force_summarize_clicked(self) -> None:
        if self._current_meeting_id is None:
            return
        self._regen_btn.setEnabled(False)
        self._generate_summary_btn.setEnabled(False)
        self._retry_summary_btn.setEnabled(False)
        self._save_thoughts_now()
        self.regenerate_summary_requested.emit(self._current_meeting_id, True)

    def _on_dock_state_clicked(self) -> None:
        if self._is_recording:
            self.stop_meeting_requested.emit()
        elif self._current_meeting_id is not None:
            self.resume_meeting_requested.emit(self._current_meeting_id)
        else:
            self.start_meeting_requested.emit("dual")

    def _refresh_diarization_banner(self) -> None:
        installed = find_diarization_model_path() is not None
        self._diar_banner.setVisible(not installed)

    def _on_download_diarization(self) -> None:
        self._diar_btn.setEnabled(False)
        self._diar_progress.setVisible(True)
        self._diar_progress.setValue(0)
        cancel = threading.Event()
        self._diar_cancel = cancel

        def _progress(p: DownloadProgress) -> None:
            self._diar_progress_signal.emit(p.percent, p.stage)

        def _worker() -> None:
            try:
                download_diarization_model(on_progress=_progress, cancel_event=cancel, lang=self._lang)
                self._diar_done_signal.emit(True, "")
            except Exception as exc:
                self._diar_done_signal.emit(False, str(exc))

        threading.Thread(target=_worker, name="LocalFlow-DiarDL", daemon=True).start()

    def _handle_diar_progress_ui(self, pct: int, _stage: str) -> None:
        self._diar_progress.setValue(pct)

    def _handle_diar_done_ui(self, ok: bool, err: str) -> None:
        self._diar_btn.setEnabled(True)
        self._diar_progress.setVisible(False)
        if ok:
            self._refresh_diarization_banner()
        elif err:
            box = QMessageBox(self)
            box.setIcon(QMessageBox.Icon.Warning)
            box.setWindowTitle(tr("notetaker.title", self._lang))
            box.setText(err)
            box.setStyleSheet(build_dialog_stylesheet(self._theme))
            apply_windows_titlebar_theme(box, self._theme)
            box.exec()

