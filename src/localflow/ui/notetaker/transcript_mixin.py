"""Speaker bar, transcript rendering, live updates, and context-menu mixin for MeetingNoteWorkspace."""

from __future__ import annotations

import html
import re
from collections.abc import Callable

from PySide6.QtCore import QEvent, QPoint, Qt, QTimer
from PySide6.QtGui import QTextBlockFormat, QTextCursor
from PySide6.QtWidgets import (
    QInputDialog,
    QLabel,
    QPushButton,
    QVBoxLayout,
)

from localflow.i18n import tr
from localflow.notetaker.storage import (
    MeetingSpeaker,
    MeetingUtterance,
    format_timestamp,
)
from localflow.ui.notetaker.widgets import (
    _SPEAKER_COLORS_DARK,
    _SPEAKER_COLORS_LIGHT,
    _bubble_colors,
    _SpeechBubble,
)
from localflow.ui.theme import (
    apply_windows_titlebar_theme,
    build_dialog_stylesheet,
    build_menu_stylesheet,
)


class _WorkspaceTranscriptMixin:
    """Mixin handling speakers, transcript HTML/bubbles, live updates, and scroll sync."""

    def _clear_speakers_bar(self) -> None:
        while self._speakers_lay.count() > 1:
            item = self._speakers_lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.deleteLater()
        self._rendered_speaker_sig = ()
        if self._current_meeting_id is None:
            self._live_speakers.clear()

    def _render_speakers_bar(self, speakers_list: list[MeetingSpeaker] | None = None) -> None:
        self._clear_speakers_bar()
        if self._current_meeting_id is None:
            return
        speakers = (
            speakers_list
            if speakers_list is not None
            else self._storage.get_speakers(self._current_meeting_id)
        )
        self._live_speakers = {s.speaker_key: s for s in speakers}
        self._rendered_speaker_sig = tuple((s.speaker_key, s.display_name) for s in speakers)
        colors = _SPEAKER_COLORS_LIGHT if self._theme == "light" else _SPEAKER_COLORS_DARK
        max_inline = 3
        for spk in speakers[:max_inline]:
            color = colors[spk.color_idx % len(colors)]
            btn = QPushButton(spk.display_name)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.setStyleSheet(
                f"QPushButton {{ background: transparent; border: 1px solid {color}; color: {color}; "
                "border-radius: 10px; padding: 1px 9px; font-size: 11px; }"
            )
            btn.clicked.connect(lambda _checked=False, s=spk: self._on_speaker_chip_clicked(s))
            self._speakers_lay.insertWidget(self._speakers_lay.count() - 1, btn)
        if len(speakers) > max_inline:
            extra_cnt = len(speakers) - max_inline
            more_btn = QPushButton(f"+{extra_cnt}")
            more_btn.setCursor(Qt.CursorShape.PointingHandCursor)
            more_btn.setObjectName("WisprMetaChip")
            more_btn.setStyleSheet(
                "QPushButton { background: transparent; border: 1px solid #52525b; color: #a1a1aa; "
                "border-radius: 10px; padding: 1px 8px; font-size: 11px; }"
            )
            more_btn.clicked.connect(self._on_speakers_menu_clicked)
            self._speakers_lay.insertWidget(self._speakers_lay.count() - 1, more_btn)

    def _prompt_speaker_name(self, initial: str = "") -> str | None:
        dlg = QInputDialog(self)
        dlg.setWindowTitle(tr("notetaker.speaker.rename", self._lang))
        dlg.setLabelText(tr("notetaker.speaker.rename_prompt", self._lang))
        dlg.setTextValue(initial)
        dlg.setStyleSheet(build_dialog_stylesheet(self._theme))
        apply_windows_titlebar_theme(dlg, self._theme)
        ok = dlg.exec() == int(QInputDialog.DialogCode.Accepted)
        new_name = dlg.textValue().strip()
        return new_name if (ok and new_name) else None

    def _on_speaker_chip_clicked(
        self,
        speaker: MeetingSpeaker,
        *,
        global_pos: QPoint | None = None,
    ) -> None:
        if self._current_meeting_id is None:
            return
        menu = self._create_menu()
        menu.setStyleSheet(build_menu_stylesheet(self._theme))
        rename_act = menu.addAction(tr("notetaker.speaker.rename", self._lang))
        merge_menu = menu.addMenu(tr("notetaker.speaker.merge", self._lang))
        others = [
            s for s in self._storage.get_speakers(self._current_meeting_id)
            if s.speaker_key != speaker.speaker_key
        ]
        merge_actions = {}
        for other in others:
            act = merge_menu.addAction(other.display_name)
            merge_actions[act] = other
        merge_menu.setEnabled(bool(others))

        chosen = menu.exec(global_pos if global_pos is not None else self.cursor().pos())
        if chosen is None:
            return
        if chosen == rename_act:
            new_name = self._prompt_speaker_name(speaker.display_name)
            if new_name:
                self._apply_speaker_change(
                    lambda mid: self._storage.rename_speaker(mid, speaker.speaker_key, new_name)
                )
        elif chosen in merge_actions:
            target = merge_actions[chosen]
            self._apply_speaker_change(
                lambda mid: self._storage.merge_speakers(mid, speaker.speaker_key, target.speaker_key)
            )

    def _apply_speaker_change(self, mutator: Callable[[int], None]) -> None:
        mid = self._current_meeting_id
        if mid is None:
            return
        sb = self._tr_view.verticalScrollBar()
        saved_val = sb.value()
        was_stick = self._stick_to_bottom
        mutator(mid)
        self._last_transcript_render_sig = None
        self._render_speakers_bar()
        self._render_transcript(force_rebuild=True)
        if not was_stick:
            QTimer.singleShot(0, lambda v=saved_val: self._restore_transcript_scroll(v))
        self.meeting_updated.emit(mid)

    def _restore_transcript_scroll(self, val: int) -> None:
        sb = self._tr_view.verticalScrollBar()
        self._programmatic_scroll = True
        try:
            sb.setValue(min(val, sb.maximum()))
        finally:
            self._programmatic_scroll = False

    def _on_transcript_speaker_context_menu(self, speaker_key: str, global_pos: QPoint) -> None:
        if self._current_meeting_id is None:
            return
        speakers = {s.speaker_key: s for s in self._storage.get_speakers(self._current_meeting_id)}
        spk = speakers.get(speaker_key)
        if spk is None:
            return
        self._on_speaker_chip_clicked(spk, global_pos=global_pos)

    def _on_utterance_context_menu(self, utt_id: int, spk_key: str, global_pos: QPoint) -> None:
        mid = self._current_meeting_id
        if mid is None:
            return
        speakers = self._storage.get_speakers(mid)
        menu = self._create_menu()
        menu.setStyleSheet(build_menu_stylesheet(self._theme))

        copy_act = None
        if self._tr_view.textCursor().hasSelection():
            copy_act = menu.addAction(tr("notetaker.btn.copy", self._lang))

        change_menu = menu.addMenu(tr("notetaker.utterance.change_speaker", self._lang))
        spk_actions: dict = {}
        for s in speakers:
            act = change_menu.addAction(s.display_name)
            act.setCheckable(True)
            act.setChecked(s.speaker_key == spk_key)
            spk_actions[act] = s
        change_menu.addSeparator()
        new_spk_act = change_menu.addAction(tr("notetaker.utterance.new_speaker", self._lang))

        menu.addSeparator()
        rename_act = menu.addAction(tr("notetaker.speaker.rename", self._lang))

        chosen = menu.exec(global_pos)
        if chosen is None:
            return
        if copy_act is not None and chosen == copy_act:
            self._tr_view.copy()
            return
        if chosen in spk_actions:
            target = spk_actions[chosen]
            if target.speaker_key != spk_key:
                self._apply_speaker_change(
                    lambda _m: self._storage.update_utterance_speaker(utt_id, target.speaker_key)
                )
        elif chosen == new_spk_act:
            new_name = self._prompt_speaker_name("")
            if new_name:
                existing_keys = {s.speaker_key for s in speakers}
                n = 1
                while f"spk_{n}" in existing_keys:
                    n += 1
                new_key = f"spk_{n}"
                self._storage.ensure_speaker(
                    mid,
                    new_key,
                    display_name=new_name,
                    color_idx=n,
                    is_self=False,
                )
                self._apply_speaker_change(
                    lambda _m: self._storage.update_utterance_speaker(utt_id, new_key)
                )
        elif chosen == rename_act:
            cur_spk = next((s for s in speakers if s.speaker_key == spk_key), None)
            if cur_spk is not None:
                new_name = self._prompt_speaker_name(cur_spk.display_name)
                if new_name:
                    self._apply_speaker_change(
                        lambda m_id: self._storage.rename_speaker(m_id, cur_spk.speaker_key, new_name)
                    )

    def _on_speakers_menu_clicked(self) -> None:
        if self._current_meeting_id is None:
            return
        speakers = self._storage.get_speakers(self._current_meeting_id)
        if not speakers:
            return
        menu = self._create_menu()
        menu.setStyleSheet(build_menu_stylesheet(self._theme))
        actions = {menu.addAction(s.display_name): s for s in speakers}
        chosen = menu.exec(self.cursor().pos())
        if chosen in actions:
            self._on_speaker_chip_clicked(actions[chosen])

    @staticmethod
    def _clear_layout(lay: QVBoxLayout) -> None:
        while lay.count() > 0:
            item = lay.takeAt(0)
            w = item.widget()
            if w is not None:
                w.hide()
                w.setParent(None)
                w.deleteLater()
            elif item.layout() is not None:
                _WorkspaceTranscriptMixin._clear_layout(item.layout())  # type: ignore[arg-type]

    def _render_transcript(self, *, force_rebuild: bool = False) -> None:
        mid = self._current_meeting_id
        if mid is None:
            self._tr_view.clear()
            self._tr_view.clear_utterance_map()
            self._last_transcript_render_sig = None
            self._clear_layout(self._interim_lay)
            self._interim_container.setVisible(False)
            return

        meeting = self._storage.get_meeting(mid)
        speakers = {s.speaker_key: s for s in self._storage.get_speakers(mid)}
        self._live_speakers.update(speakers)
        utterances = self._storage.get_utterances(mid)
        flt = self._tr_search_edit.text().strip().lower()
        is_live = self._is_recording and mid == self._recording_meeting_id

        # Card top timer & banner
        if is_live:
            elapsed = self._level_provider()[2] if self._level_provider is not None else 0.0
            self._tr_meta_lbl.setText(format_timestamp(elapsed))
        else:
            spk_count = max(1, len(speakers)) if utterances else len(speakers)
            spk_label = (
                tr("notetaker.speaker_single", self._lang)
                if spk_count == 1
                else tr("notetaker.speakers_count", self._lang, n=spk_count)
            )
            dur = meeting.duration_sec if meeting is not None else 0.0
            self._tr_meta_lbl.setText(f"{spk_label} · {format_timestamp(dur)}")
        self._live_banner_row.setVisible(is_live and not self._live_banner_dismissed)

        filtered = [
            u for u in utterances
            if not flt
            or flt in u.text.lower()
            or flt in (speakers[u.speaker_key].display_name.lower() if u.speaker_key in speakers else u.speaker_key.lower())
        ]

        # Incremental append during live recording when new utterance(s) arrived
        if (
            is_live
            and not force_rebuild
            and not flt
            and self._rendered_live_meeting_id == mid
            and len(filtered) >= self._rendered_live_count
        ):
            for u in filtered[self._rendered_live_count :]:
                self._append_live_utterance_to_browser(u, speakers)
            self._rendered_live_count = len(filtered)
            self._render_interim_bubbles(speakers)
            self._last_transcript_render_sig = (
                mid,
                is_live,
                flt,
                self._theme,
                self._lang,
                len(filtered),
                filtered[-1].id if filtered else 0,
                self._rendered_speaker_sig,
            )
            self._scroll_transcript_to_bottom()
            return

        render_sig = (
            mid,
            is_live,
            flt,
            self._theme,
            self._lang,
            len(filtered),
            filtered[-1].id if filtered else 0,
            self._rendered_speaker_sig,
        )
        if not force_rebuild and render_sig == self._last_transcript_render_sig:
            if is_live:
                self._render_interim_bubbles(speakers)
            return

        self._last_live_speaker_key = None
        if is_live:
            self._render_full_transcript_to_browser(filtered, speakers, is_live=True, search_filter=flt)
            self._rendered_live_meeting_id = mid
            self._rendered_live_count = len(filtered)
            self._render_interim_bubbles(speakers)
            self._scroll_transcript_to_bottom()
        else:
            self._rendered_live_meeting_id = None
            self._rendered_live_count = 0
            self._clear_layout(self._interim_lay)
            self._interim_container.setVisible(False)
            self._render_full_transcript_to_browser(filtered, speakers, is_live=False, search_filter=flt)
        self._last_transcript_render_sig = render_sig

    def _bubble_max_width(self) -> int:
        vp_w = self._tr_view.viewport().width()
        if vp_w > 120:
            return max(220, vp_w - 32)
        return 390

    def _sync_bubble_widths(self) -> None:
        max_w = self._bubble_max_width()
        for b in self._interim_container.findChildren(_SpeechBubble):
            b.sync_max_width(max_w)

    def eventFilter(self, watched, event) -> bool:  # type: ignore[override]
        if watched is self._tr_view.viewport() and event.type() == QEvent.Type.Resize:
            self._resize_sync_timer.start()
        return super().eventFilter(watched, event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._resize_sync_timer.start()
        self._update_action_scroll_height()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        if self._dirty_while_hidden:
            self._dirty_while_hidden = False
            self._last_transcript_render_sig = None
            self._render_current_meeting(force_transcript_rebuild=True)
        is_rec_this = self._is_recording and self._current_meeting_id == self._recording_meeting_id
        self._live_wave.set_active(is_rec_this)
        self._update_action_scroll_height()

    def hideEvent(self, event) -> None:  # type: ignore[override]
        super().hideEvent(event)
        self._live_wave.set_active(False)

    def _make_speaker_header_label(
        self,
        speaker_key: str,
        display_name: str,
        color: str,
        *,
        timestamp_text: str = "",
        margin_top: int = 6,
    ) -> QLabel:
        if timestamp_text:
            ts_color = "#9ca3af" if self._theme == "light" else "#6e6e78"
            hdr = QLabel(
                f"<b style='color:{color};'>{html.escape(display_name)}</b> "
                f"<span style='color:{ts_color};font-size:11px;margin-left:6px;'>{timestamp_text}</span>"
            )
            hdr.setTextFormat(Qt.TextFormat.RichText)
            hdr.setStyleSheet("QLabel { font-size: 13px; margin-top: 10px; margin-bottom: 2px; }")
        else:
            hdr = QLabel(display_name)
            hdr.setStyleSheet(
                f"QLabel {{ color: {color}; font-size: 13px; font-weight: 600; margin-top: {margin_top}px; }}"
            )
        hdr.setProperty("speaker_key", speaker_key)
        hdr.setCursor(Qt.CursorShape.PointingHandCursor)
        hdr.setToolTip(tr("notetaker.speaker.rename", self._lang))
        hdr.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        hdr.customContextMenuRequested.connect(
            lambda pos, sk=speaker_key, w=hdr: self._on_transcript_speaker_context_menu(sk, w.mapToGlobal(pos))
        )
        return hdr

    def _format_speaker_header_html(
        self,
        speaker_key: str,
        display_name: str,
        color: str,
        *,
        timestamp_text: str = "",
        margin_top: int = 10,
    ) -> str:
        esc_key = html.escape(speaker_key, quote=True)
        esc_name = html.escape(display_name)
        ts_html = ""
        if timestamp_text:
            ts_color = "#9ca3af" if self._theme == "light" else "#6e6e78"
            ts_html = (
                f" <span style='color:{ts_color};font-size:11px;'>"
                f"{html.escape(timestamp_text)}</span>"
            )
        return (
            f"<p style='margin-top:{margin_top}px;margin-bottom:2px;font-size:13px;'>"
            f"<a href='spk:{esc_key}' style='color:{color};font-weight:600;text-decoration:none;'>"
            f"{esc_name}</a>{ts_html}</p>"
        )

    @staticmethod
    def _format_utterance_inner_html(text: str, *, search_filter: str = "") -> str:
        single_line = " ".join(text.splitlines())
        escaped = html.escape(single_line)
        if search_filter:
            pat = re.compile(re.escape(html.escape(search_filter)), re.IGNORECASE)
            escaped = pat.sub(
                lambda m: f"<span style='background-color:#facc15;color:#111113;'>{m.group(0)}</span>",
                escaped,
            )
        return escaped

    def _render_full_transcript_to_browser(
        self,
        utterances: list[MeetingUtterance],
        speakers: dict[str, MeetingSpeaker],
        *,
        is_live: bool,
        search_filter: str = "",
    ) -> None:
        self._tr_view.clear_utterance_map()
        if not utterances:
            if is_live:
                self._tr_view.clear()
            else:
                muted = "#6b7280" if self._theme == "light" else "#8e8e98"
                self._tr_view.setHtml(f"<p style='color:{muted};font-size:13px;'>...</p>")
            self._last_live_speaker_key = None
            return

        colors = _SPEAKER_COLORS_LIGHT if self._theme == "light" else _SPEAKER_COLORS_DARK
        body_color = "#1f2937" if self._theme == "light" else "#e4e4e7"

        parts: list[str] = []
        block_map: list[tuple[int, int, str]] = []
        block_idx = 0
        prev_spk: str | None = None

        for u in utterances:
            spk = speakers.get(u.speaker_key)
            spk_name = spk.display_name if spk is not None else u.speaker_key
            is_self = spk.is_self if spk is not None else (u.speaker_key == "you")
            color = colors[(spk.color_idx if spk is not None else 1) % len(colors)]

            if u.speaker_key != prev_spk:
                ts = "" if is_live else format_timestamp(u.start_sec)
                parts.append(
                    self._format_speaker_header_html(
                        u.speaker_key,
                        spk_name,
                        color,
                        timestamp_text=ts,
                        margin_top=(6 if is_live else 10),
                    )
                )
                block_idx += 1
                prev_spk = u.speaker_key

            inner = self._format_utterance_inner_html(u.text, search_filter=search_filter)
            if is_live:
                _, fg = _bubble_colors(is_self=is_self, is_interim=False, theme=self._theme)
                parts.append(f"<p style='margin-top:2px;margin-bottom:5px;color:{fg};font-size:13px;'>{inner}</p>")
            else:
                parts.append(
                    f"<p style='margin-top:0px;margin-bottom:6px;color:{body_color};"
                    f"font-size:13.5px;line-height:1.45;'>{inner}</p>"
                )
            block_map.append((block_idx, u.id, u.speaker_key))
            block_idx += 1

        self._tr_view.setHtml("".join(parts))
        for b_idx, uid, skey in block_map:
            self._tr_view.set_block_utterance(b_idx, uid, skey)
        self._last_live_speaker_key = prev_spk

    def _append_live_utterance_to_browser(
        self,
        utt: MeetingUtterance,
        speakers: dict[str, MeetingSpeaker],
    ) -> None:
        spk = speakers.get(utt.speaker_key)
        spk_name = spk.display_name if spk is not None else utt.speaker_key
        is_self = spk.is_self if spk is not None else (utt.speaker_key == "you")
        colors = _SPEAKER_COLORS_LIGHT if self._theme == "light" else _SPEAKER_COLORS_DARK
        color = colors[(spk.color_idx if spk is not None else 1) % len(colors)]
        _, fg = _bubble_colors(is_self=is_self, is_interim=False, theme=self._theme)

        need_hdr = utt.speaker_key != self._last_live_speaker_key
        utt_inner = self._format_utterance_inner_html(utt.text)
        doc = self._tr_view.document()

        if doc.isEmpty():
            hdr_html = (
                self._format_speaker_header_html(
                    utt.speaker_key, spk_name, color, timestamp_text="", margin_top=6
                )
                if need_hdr
                else ""
            )
            self._tr_view.setHtml(
                hdr_html + f"<p style='margin-top:2px;margin-bottom:5px;color:{fg};font-size:13px;'>{utt_inner}</p>"
            )
            self._tr_view.set_block_utterance(1 if need_hdr else 0, utt.id, utt.speaker_key)
        else:
            cursor = QTextCursor(doc)
            cursor.movePosition(QTextCursor.MoveOperation.End)
            if need_hdr:
                hdr_fmt = QTextBlockFormat()
                hdr_fmt.setTopMargin(6.0)
                hdr_fmt.setBottomMargin(2.0)
                cursor.insertBlock(hdr_fmt)
                esc_key = html.escape(utt.speaker_key, quote=True)
                cursor.insertHtml(
                    f"<a href='spk:{esc_key}' style='color:{color};font-weight:600;"
                    f"text-decoration:none;font-size:13px;'>{html.escape(spk_name)}</a>"
                )
            utt_fmt = QTextBlockFormat()
            utt_fmt.setTopMargin(2.0)
            utt_fmt.setBottomMargin(5.0)
            cursor.insertBlock(utt_fmt)
            cursor.insertHtml(f"<span style='color:{fg};font-size:13px;'>{utt_inner}</span>")
            self._tr_view.set_block_utterance(cursor.block().blockNumber(), utt.id, utt.speaker_key)

        self._last_live_speaker_key = utt.speaker_key

    def _render_interim_bubbles(self, speakers: dict[str, MeetingSpeaker]) -> None:
        self._clear_layout(self._interim_lay)
        if not self._is_recording or self._current_meeting_id != self._recording_meeting_id:
            self._interim_container.setVisible(False)
            return
        colors = _SPEAKER_COLORS_LIGHT if self._theme == "light" else _SPEAKER_COLORS_DARK
        for _ch, (spk_key, text) in self._interim_texts.items():
            if not text.strip():
                continue
            spk = speakers.get(spk_key)
            spk_name = spk.display_name if spk is not None else spk_key
            is_self = (spk.is_self if spk is not None else spk_key == "you")
            if spk_key != self._last_live_speaker_key:
                color = colors[(spk.color_idx if spk is not None else 1) % len(colors)]
                hdr = self._make_speaker_header_label(spk_key, spk_name, color, margin_top=0)
                self._interim_lay.addWidget(hdr)
            bubble = _SpeechBubble(
                text,
                is_self=is_self,
                is_interim=True,
                theme=self._theme,
                max_width=self._bubble_max_width(),
            )
            self._interim_lay.addWidget(bubble)
        self._interim_container.setVisible(self._interim_lay.count() > 0)

    def _on_transcript_scrolled(self, value: int) -> None:
        if self._programmatic_scroll:
            return
        sb = self._tr_view.verticalScrollBar()
        self._stick_to_bottom = (sb.maximum() - value) <= 80

    def _scroll_transcript_to_bottom(self, *, force: bool = False) -> None:
        if force:
            self._stick_to_bottom = True
        if self._stick_to_bottom:
            self._scroll_timer.start()

    def _apply_scroll_to_bottom(self) -> None:
        if not self._stick_to_bottom:
            return
        sb = self._tr_view.verticalScrollBar()
        self._programmatic_scroll = True
        try:
            sb.setValue(sb.maximum())
        finally:
            self._programmatic_scroll = False

    def _handle_utterance_ui(self, meeting_id: int, utt: object, spk: object) -> None:
        if self._current_meeting_id != meeting_id:
            return
        if isinstance(spk, MeetingSpeaker):
            self._live_speakers[spk.speaker_key] = spk
        if not self.isVisible():
            self._dirty_while_hidden = True
            return

        flt = self._tr_search_edit.text().strip()
        is_live = self._is_recording and self._current_meeting_id == self._recording_meeting_id
        if (
            is_live
            and not flt
            and isinstance(utt, MeetingUtterance)
            and self._rendered_live_meeting_id == meeting_id
            and utt.speaker_key in self._live_speakers
        ):
            if isinstance(spk, MeetingSpeaker) and (spk.speaker_key, spk.display_name) not in self._rendered_speaker_sig:
                self._render_speakers_bar()
            self._append_live_utterance_to_browser(utt, self._live_speakers)
            self._rendered_live_count += 1
            self._render_interim_bubbles(self._live_speakers)
            self._last_transcript_render_sig = (
                meeting_id,
                True,
                "",
                self._theme,
                self._lang,
                self._rendered_live_count,
                utt.id,
                self._rendered_speaker_sig,
            )
            self._scroll_transcript_to_bottom()
            return

        self._render_speakers_bar()
        self._render_transcript(force_rebuild=False)

    def _handle_interim_ui(self, meeting_id: int, channel: str, speaker_key: str, text: str) -> None:
        if self._current_meeting_id != meeting_id or not self._is_recording:
            return
        if text.strip():
            self._interim_texts[channel] = (speaker_key, text)
        else:
            self._interim_texts.pop(channel, None)
        if not self.isVisible():
            self._dirty_while_hidden = True
            return
        if speaker_key and speaker_key not in self._live_speakers:
            self._live_speakers = {s.speaker_key: s for s in self._storage.get_speakers(meeting_id)}
        self._render_interim_bubbles(self._live_speakers)
        self._scroll_transcript_to_bottom()

    def _handle_speakers_updated_ui(self, meeting_id: int) -> None:
        if self._current_meeting_id == meeting_id:
            if not self.isVisible():
                self._dirty_while_hidden = True
                return
            self._render_speakers_bar()
            self._render_transcript(force_rebuild=True)

