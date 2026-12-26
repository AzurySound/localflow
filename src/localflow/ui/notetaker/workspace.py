"""Shared Wispr Flow-style single-meeting note workspace used in Hub & Side Window."""

from __future__ import annotations

import sys
import threading
from collections.abc import Callable
from datetime import date

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMenu,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QStackedWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from localflow.i18n import DEFAULT_LANGUAGE, LanguageCode, normalize_language, tr
from localflow.notetaker.storage import (
    MeetingSpeaker,
    MeetingStorage,
    MeetingUtterance,
    format_timestamp,
)
from localflow.ui.icons import render_icon
from localflow.ui.notetaker.qa_mixin import _WorkspaceQaMixin
from localflow.ui.notetaker.summary_mixin import _WorkspaceSummaryMixin
from localflow.ui.notetaker.transcript_browser import _TranscriptBrowser
from localflow.ui.notetaker.transcript_mixin import _WorkspaceTranscriptMixin
from localflow.ui.notetaker.widgets import (
    LiveWaveIcon,
    SummaryProgressCard,
    _ActionItemRow,
)
from localflow.ui.theme import (
    ResolvedTheme,
    build_menu_stylesheet,
    get_theme_tokens,
)
from localflow.ui.widgets import CheckmarkProxyStyle


class MeetingNoteWorkspace(
    _WorkspaceTranscriptMixin,
    _WorkspaceSummaryMixin,
    _WorkspaceQaMixin,
    QWidget,
):
    """Shared Wispr Flow-style single-meeting note workspace used in Hub & Side Window."""

    start_meeting_requested = Signal(str)  # audio_mode
    stop_meeting_requested = Signal()
    resume_meeting_requested = Signal(int)  # meeting_id
    regenerate_summary_requested = Signal(int, bool)  # meeting_id, force
    expected_speakers_changed = Signal(int)
    meeting_updated = Signal(int)  # title/thoughts/speakers/actions changed
    delete_meeting_requested = Signal(int)

    _utterance_signal = Signal(int, object, object)  # meeting_id, utterance, speaker
    _interim_signal = Signal(int, str, str, str)  # meeting_id, channel, speaker_key, text
    _speakers_updated_signal = Signal(int)
    _qa_done_signal = Signal(object, str)  # QAResult | None, error_msg
    _diar_progress_signal = Signal(int, str)
    _diar_done_signal = Signal(bool, str)

    def __init__(
        self,
        storage: MeetingStorage,
        *,
        llm_factory: Callable[[], object | None] | None = None,
        lang: LanguageCode = DEFAULT_LANGUAGE,
        theme: ResolvedTheme = "dark",
        show_bottom_start_when_idle: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._storage = storage
        self._llm_factory = llm_factory
        self._lang: LanguageCode = normalize_language(lang)
        self._theme: ResolvedTheme = theme
        self._show_bottom_start = show_bottom_start_when_idle

        self._current_meeting_id: int | None = None
        self._recording_meeting_id: int | None = None
        self._is_recording = False
        self._expected_speakers: int = 0
        self._summarizing_meeting_id: int | None = None
        self._too_short_meeting_id: int | None = None
        self._summary_error_by_meeting: dict[int, str] = {}
        self._loading_ui = False
        self._live_banner_dismissed = False
        self._qa_scope: str = "current"
        self._diar_cancel: threading.Event | None = None
        self._level_provider: Callable[[], tuple[float, float, float]] | None = None
        self._check_style = CheckmarkProxyStyle(self._theme)

        # Incremental live-transcript rendering state
        self._rendered_live_meeting_id: int | None = None
        self._rendered_live_count: int = 0
        self._last_live_speaker_key: str | None = None
        self._interim_texts: dict[str, tuple[str, str]] = {}  # channel -> (speaker_key, text)
        self._dirty_while_hidden: bool = False
        self._live_speakers: dict[str, MeetingSpeaker] = {}
        self._rendered_speaker_sig: tuple[tuple[str, str], ...] = ()
        self._last_transcript_render_sig: tuple | None = None

        self._thoughts_timer = QTimer(self)
        self._thoughts_timer.setSingleShot(True)
        self._thoughts_timer.setInterval(450)
        self._thoughts_timer.timeout.connect(self._save_thoughts_now)

        self._meter_timer = QTimer(self)
        self._meter_timer.setInterval(200)
        self._meter_timer.timeout.connect(self._poll_live_meters)

        self._resize_sync_timer = QTimer(self)
        self._resize_sync_timer.setSingleShot(True)
        self._resize_sync_timer.setInterval(40)
        self._resize_sync_timer.timeout.connect(self._sync_bubble_widths)

        self._scroll_timer = QTimer(self)
        self._scroll_timer.setSingleShot(True)
        self._scroll_timer.setInterval(10)
        self._scroll_timer.timeout.connect(self._apply_scroll_to_bottom)
        self._stick_to_bottom = True
        self._programmatic_scroll = False

        self._copy_reset_timer = QTimer(self)
        self._copy_reset_timer.setSingleShot(True)
        self._copy_reset_timer.setInterval(1200)
        self._copy_reset_timer.timeout.connect(self._reset_copy_icon)

        self._copy_summary_reset_timer = QTimer(self)
        self._copy_summary_reset_timer.setSingleShot(True)
        self._copy_summary_reset_timer.setInterval(1200)
        self._copy_summary_reset_timer.timeout.connect(self._reset_copy_summary_icon)

        self._build_ui()
        self._connect_signals()
        self._apply_theme_styles()
        self.retranslate(self._lang)
        self._refresh_diarization_banner()

    @property
    def current_meeting_id(self) -> int | None:
        return self._current_meeting_id

    @property
    def thoughts_edit(self) -> QTextEdit:
        return self._thoughts_edit

    @property
    def title_edit(self) -> QLineEdit:
        return self._title_edit

    @property
    def summary_view(self) -> QTextEdit:
        return self._summary_view

    @property
    def action_container(self) -> QWidget:
        return self._action_container

    def set_llm_factory(self, factory: Callable[[], object | None] | None) -> None:
        self._llm_factory = factory

    def set_level_provider(self, provider: Callable[[], tuple[float, float, float]] | None) -> None:
        self._level_provider = provider

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self._check_style.set_theme(theme)
        self._live_wave.set_theme(theme)
        self._progress_card.set_theme(theme)
        self._apply_theme_styles()
        self._refresh_workspace_icons()
        for row in self._action_container.findChildren(_ActionItemRow):
            row.set_theme(theme)
        self._last_transcript_render_sig = None
        self._render_current_meeting(force_transcript_rebuild=True)

    def retranslate(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self._title_edit.setPlaceholderText(tr("notetaker.title_placeholder", self._lang))
        self._tab_thoughts_btn.setText(tr("notetaker.tab.thoughts", self._lang))
        self._tab_transcript_btn.setText(tr("notetaker.tab.transcript", self._lang))
        self._tab_summary_btn.setText(tr("notetaker.tab.summary", self._lang))
        self._thoughts_edit.setPlaceholderText(tr("notetaker.thoughts_placeholder", self._lang))
        self._tr_search_edit.setPlaceholderText(tr("notetaker.transcript_search", self._lang))
        self._live_banner_lbl.setText(tr("notetaker.live_banner", self._lang))
        self._privacy_lbl.setText(tr("notetaker.privacy_footer", self._lang))
        self._too_short_lbl.setText(tr("notetaker.summary.too_short", self._lang))
        self._force_sum_btn.setText(tr("notetaker.summary.force", self._lang))
        self._manual_summary_lbl.setText(tr("notetaker.summary.manual_hint", self._lang))
        self._generate_summary_btn.setText(tr("notetaker.btn.generate_summary", self._lang))
        self._retry_summary_btn.setText(tr("notetaker.btn.retry_summary", self._lang))
        self._copy_summary_btn.setText(tr("notetaker.btn.copy", self._lang))
        self._regen_btn.setText(tr("notetaker.btn.regenerate", self._lang))
        self._action_header.setText(tr("notetaker.action_items", self._lang))
        self._diar_label.setText(tr("notetaker.diar.banner", self._lang))
        self._diar_btn.setText(tr("notetaker.diar.download", self._lang))
        self._qa_input.setPlaceholderText(tr("notetaker.qa.placeholder", self._lang))
        self._qa_missed_btn.setText(tr("notetaker.qa.what_missed", self._lang))
        self._update_speakers_mode_btn()
        self._update_qa_scope_button()
        self._update_dock_controls()
        self._last_transcript_render_sig = None
        self._render_current_meeting(force_transcript_rebuild=True)

    def set_expected_speakers(self, count: int) -> None:
        self._expected_speakers = max(0, int(count))
        self._update_speakers_mode_btn()

    def _speakers_mode_chip_label(self, count: int) -> str:
        if count <= 0:
            return tr("notetaker.speakers_chip.auto", self._lang)
        if count == 1:
            return tr("notetaker.speakers_chip.one", self._lang)
        return tr("notetaker.speakers_chip.n", self._lang, n=count)

    def _speakers_mode_menu_label(self, count: int) -> str:
        if count <= 0:
            return tr("notetaker.speakers.auto", self._lang)
        if count == 1:
            return tr("notetaker.speakers.one", self._lang)
        return tr("notetaker.speakers.n", self._lang, n=count)

    def _update_speakers_mode_btn(self) -> None:
        self._speakers_mode_btn.setText(self._speakers_mode_chip_label(self._expected_speakers))

    def _create_menu(self) -> QMenu:
        mw_mod = sys.modules.get("localflow.ui.meeting_window")
        menu_cls = getattr(mw_mod, "QMenu", QMenu) if mw_mod is not None else QMenu
        return menu_cls(self)

    def _on_speakers_mode_clicked(self) -> None:
        menu = self._create_menu()
        menu.setStyleSheet(build_menu_stylesheet(self._theme))
        actions: dict = {}
        for cnt in (0, 1, 2, 3, 4, 5):
            act = menu.addAction(self._speakers_mode_menu_label(cnt))
            act.setCheckable(True)
            act.setChecked(cnt == self._expected_speakers)
            actions[act] = cnt
        chosen = menu.exec(self.cursor().pos())
        if chosen in actions:
            val = actions[chosen]
            self.set_expected_speakers(val)
            self.expected_speakers_changed.emit(val)

    def set_meeting(self, meeting_id: int | None, *, select_tab: int | None = None) -> None:
        if self._current_meeting_id != meeting_id:
            self._save_thoughts_now()
            self._interim_texts.clear()
            self._rendered_live_meeting_id = None
            self._rendered_live_count = 0
            self._dirty_while_hidden = False
            self._live_speakers.clear()
            self._rendered_speaker_sig = ()
            self._last_transcript_render_sig = None
            self._qa_card.setVisible(False)
            self._stick_to_bottom = True
        self._current_meeting_id = meeting_id
        if select_tab is not None:
            self._set_active_tab(select_tab)
        self._render_current_meeting(force_transcript_rebuild=(self._last_transcript_render_sig is None))

    def set_recording_state(self, active: bool, meeting_id: int | None = None) -> None:
        was_recording = self._is_recording
        self._is_recording = active
        self._recording_meeting_id = meeting_id if active else None
        if active:
            self._live_banner_dismissed = False
            self._too_short_meeting_id = None
            self._stick_to_bottom = True
            self._interim_texts.clear()
            if meeting_id is not None and self._current_meeting_id != meeting_id:
                self._current_meeting_id = meeting_id
            if meeting_id is not None and meeting_id == self._current_meeting_id:
                self._set_active_tab(1)  # Live Transcript tab
            if not self._meter_timer.isActive():
                self._meter_timer.start()
        else:
            self._meter_timer.stop()
            self._mic_bar.setValue(0)
            self._sys_bar.setValue(0)
            self._interim_texts.clear()
            if was_recording:
                # Immediately prepare editorial post-meeting transition
                self._rendered_live_meeting_id = None
                self._rendered_live_count = 0

        is_rec_this = active and self._current_meeting_id == self._recording_meeting_id
        self._live_wave.set_active(is_rec_this and self.isVisible())
        self._update_dock_controls()
        self._last_transcript_render_sig = None
        self._render_current_meeting(force_transcript_rebuild=True)

    def set_summary_step(self, meeting_id: int, stage: str, step: int, total: int) -> None:
        self._summarizing_meeting_id = meeting_id
        self._too_short_meeting_id = None
        self._summary_error_by_meeting.pop(meeting_id, None)
        if self._current_meeting_id == meeting_id:
            key = {
                "refine": "notetaker.summary.step_refine",
                "analyze": "notetaker.summary.step_analyze",
                "write": "notetaker.summary.step_write",
            }.get(stage, "notetaker.summarizing")
            title = tr(key, self._lang)
            subtitle = tr("notetaker.summary.step_of", self._lang, step=step, total=total)
            self._progress_card.set_progress(title, subtitle)
            self._progress_card.set_active(True)
            self._summary_error_card.setVisible(False)
            self._too_short_card.setVisible(False)
            self._manual_summary_card.setVisible(False)
            self._regen_btn.setEnabled(False)
            self._generate_summary_btn.setEnabled(False)
            self._retry_summary_btn.setEnabled(False)

    def set_summary_done(self, meeting_id: int, *, too_short: bool = False, error: str = "") -> None:
        if self._summarizing_meeting_id == meeting_id:
            self._summarizing_meeting_id = None
        self._too_short_meeting_id = meeting_id if too_short else None
        if error:
            self._summary_error_by_meeting[meeting_id] = error
        else:
            self._summary_error_by_meeting.pop(meeting_id, None)
        if self._current_meeting_id == meeting_id:
            self._progress_card.set_active(False)
            self._render_current_meeting(force_transcript_rebuild=False)

    def notify_utterance(self, meeting_id: int, utt: MeetingUtterance, speaker: MeetingSpeaker) -> None:
        self._utterance_signal.emit(meeting_id, utt, speaker)

    def notify_interim_text(self, meeting_id: int, channel: str, speaker_key: str, text: str) -> None:
        self._interim_signal.emit(meeting_id, channel, speaker_key, text)

    def notify_speakers_updated(self, meeting_id: int) -> None:
        self._speakers_updated_signal.emit(meeting_id)

    def flush_pending_saves(self) -> None:
        self._save_thoughts_now()

    # ---- UI Construction ----

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(20, 10, 20, 14)
        root.setSpacing(10)

        # Optional diarization download banner
        self._diar_banner = QFrame()
        self._diar_banner.setObjectName("WisprSubtleCard")
        diar_lay = QHBoxLayout(self._diar_banner)
        diar_lay.setContentsMargins(12, 8, 12, 8)
        diar_lay.setSpacing(10)
        self._diar_label = QLabel()
        self._diar_label.setWordWrap(True)
        self._diar_progress = QProgressBar()
        self._diar_progress.setRange(0, 100)
        self._diar_progress.setFixedWidth(100)
        self._diar_progress.setVisible(False)
        self._diar_btn = QPushButton()
        self._diar_btn.setObjectName("WisprPillBtn")
        self._diar_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        diar_lay.addWidget(self._diar_label, 1)
        diar_lay.addWidget(self._diar_progress)
        diar_lay.addWidget(self._diar_btn)
        root.addWidget(self._diar_banner)

        # Editorial serif title
        self._title_edit = QLineEdit()
        self._title_edit.setObjectName("WisprTitleEdit")
        self._title_edit.setMinimumWidth(0)
        root.addWidget(self._title_edit)

        # Row 1: Date chip + mode chip + live mini meters
        meta_row = QHBoxLayout()
        meta_row.setContentsMargins(0, 0, 0, 0)
        meta_row.setSpacing(6)
        self._date_chip = QLabel("Today")
        self._date_chip.setObjectName("WisprMetaChip")
        self._mode_chip = QLabel("Mic + System")
        self._mode_chip.setObjectName("WisprMetaChip")
        self._speakers_mode_btn = QPushButton()
        self._speakers_mode_btn.setObjectName("WisprMetaChip")
        self._speakers_mode_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        meta_row.addWidget(self._date_chip)
        meta_row.addWidget(self._mode_chip)
        meta_row.addWidget(self._speakers_mode_btn)
        meta_row.addStretch(1)

        self._meters_widget = QWidget()
        m_lay = QHBoxLayout(self._meters_widget)
        m_lay.setContentsMargins(0, 0, 0, 0)
        m_lay.setSpacing(5)
        self._mic_bar = QProgressBar()
        self._mic_bar.setRange(0, 100)
        self._mic_bar.setTextVisible(False)
        self._mic_bar.setFixedSize(36, 5)
        self._sys_bar = QProgressBar()
        self._sys_bar.setRange(0, 100)
        self._sys_bar.setTextVisible(False)
        self._sys_bar.setFixedSize(36, 5)
        m_lay.addWidget(self._mic_bar)
        m_lay.addWidget(self._sys_bar)
        self._meters_widget.setVisible(False)
        meta_row.addWidget(self._meters_widget)
        root.addLayout(meta_row)

        # Row 2: Dedicated speaker chips row so chips never clip when side window narrows
        self._speakers_bar = QWidget()
        self._speakers_lay = QHBoxLayout(self._speakers_bar)
        self._speakers_lay.setContentsMargins(0, 0, 0, 2)
        self._speakers_lay.setSpacing(6)
        self._speakers_lay.addStretch(1)
        root.addWidget(self._speakers_bar)

        # Underline Tab Bar: My thoughts | [wave] Transcript | ✦ Summary
        tab_bar_wrap = QWidget()
        tab_bar_lay = QVBoxLayout(tab_bar_wrap)
        tab_bar_lay.setContentsMargins(0, 6, 0, 0)
        tab_bar_lay.setSpacing(0)

        tab_row = QHBoxLayout()
        tab_row.setContentsMargins(0, 0, 0, 0)
        tab_row.setSpacing(18)

        self._tab_thoughts_btn = QPushButton("My thoughts")
        self._tab_thoughts_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        tr_btn_wrap = QWidget()
        tr_btn_lay = QHBoxLayout(tr_btn_wrap)
        tr_btn_lay.setContentsMargins(0, 0, 0, 0)
        tr_btn_lay.setSpacing(5)
        self._live_wave = LiveWaveIcon()
        self._tab_transcript_btn = QPushButton("Transcript")
        self._tab_transcript_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        tr_btn_lay.addWidget(self._live_wave, 0, Qt.AlignmentFlag.AlignVCenter)
        tr_btn_lay.addWidget(self._tab_transcript_btn)

        self._tab_summary_btn = QPushButton("Summary")
        self._tab_summary_btn.setIconSize(QSize(13, 13))
        self._tab_summary_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        tab_row.addWidget(self._tab_thoughts_btn)
        tab_row.addWidget(tr_btn_wrap)
        tab_row.addWidget(self._tab_summary_btn)
        tab_row.addStretch(1)
        tab_bar_lay.addLayout(tab_row)

        self._tab_divider = QFrame()
        self._tab_divider.setFrameShape(QFrame.Shape.HLine)
        self._tab_divider.setFixedHeight(1)
        tab_bar_lay.addWidget(self._tab_divider)
        root.addWidget(tab_bar_wrap)

        # 3-tab content stack
        self._tabs = QStackedWidget()

        # Page 0: My thoughts
        thoughts_page = QWidget()
        th_lay = QVBoxLayout(thoughts_page)
        th_lay.setContentsMargins(0, 12, 0, 0)
        self._thoughts_edit = QTextEdit()
        self._thoughts_edit.setObjectName("WisprPlainEditor")
        th_lay.addWidget(self._thoughts_edit, 1)
        self._tabs.addWidget(thoughts_page)

        # Page 1: Transcript
        tr_page = QWidget()
        tr_lay = QVBoxLayout(tr_page)
        tr_lay.setContentsMargins(0, 12, 0, 0)
        tr_lay.setSpacing(12)

        self._tr_card = QFrame()
        self._tr_card.setObjectName("WisprSubtleCard")
        self._tr_card.setMinimumWidth(0)
        tr_card_lay = QVBoxLayout(self._tr_card)
        tr_card_lay.setContentsMargins(14, 10, 14, 10)
        tr_card_lay.setSpacing(8)

        tr_top = QHBoxLayout()
        tr_top.setSpacing(6)
        self._tr_clock_lbl = QLabel()
        self._tr_clock_lbl.setFixedSize(14, 14)
        self._tr_meta_lbl = QLabel("0:00")
        self._tr_meta_lbl.setObjectName("FieldHint")
        self._tr_meta_lbl.setMinimumWidth(0)
        tr_top.addWidget(self._tr_clock_lbl)
        tr_top.addWidget(self._tr_meta_lbl)
        tr_top.addStretch(1)

        self._tr_search_edit = QLineEdit()
        self._tr_search_edit.setObjectName("WisprInlineSearch")
        self._tr_search_edit.setClearButtonEnabled(True)
        self._tr_search_edit.setMinimumWidth(0)
        self._tr_search_edit.setVisible(False)
        tr_top.addWidget(self._tr_search_edit, 2)

        self._tr_search_btn = QPushButton()
        self._tr_search_btn.setObjectName("WisprIconBtn")
        self._tr_search_btn.setFixedSize(26, 26)
        self._tr_search_btn.setIconSize(QSize(14, 14))
        self._tr_search_btn.setCheckable(True)
        self._tr_search_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._tr_speakers_btn = QPushButton()
        self._tr_speakers_btn.setObjectName("WisprIconBtn")
        self._tr_speakers_btn.setFixedSize(26, 26)
        self._tr_speakers_btn.setIconSize(QSize(14, 14))
        self._tr_speakers_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._tr_copy_btn = QPushButton()
        self._tr_copy_btn.setObjectName("WisprIconBtn")
        self._tr_copy_btn.setFixedSize(26, 26)
        self._tr_copy_btn.setIconSize(QSize(14, 14))
        self._tr_copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        tr_top.addWidget(self._tr_search_btn)
        tr_top.addWidget(self._tr_speakers_btn)
        tr_top.addWidget(self._tr_copy_btn)
        tr_card_lay.addLayout(tr_top)

        self._live_banner_row = QWidget()
        lb_lay = QHBoxLayout(self._live_banner_row)
        lb_lay.setContentsMargins(0, 4, 0, 0)
        lb_lay.setSpacing(8)
        self._live_banner_lbl = QLabel()
        self._live_banner_lbl.setObjectName("FieldHint")
        self._live_banner_lbl.setWordWrap(True)
        self._live_banner_close = QPushButton()
        self._live_banner_close.setObjectName("WisprIconBtn")
        self._live_banner_close.setFixedSize(22, 22)
        self._live_banner_close.setIconSize(QSize(11, 11))
        self._live_banner_close.setCursor(Qt.CursorShape.PointingHandCursor)
        lb_lay.addWidget(self._live_banner_lbl, 1)
        lb_lay.addWidget(self._live_banner_close)
        self._live_banner_row.setVisible(False)
        tr_card_lay.addWidget(self._live_banner_row)
        tr_lay.addWidget(self._tr_card)

        # Fast single-document transcript viewer + transient live interim bubbles container
        self._tr_view = _TranscriptBrowser()
        self._tr_view.viewport().installEventFilter(self)
        self._tr_view.verticalScrollBar().valueChanged.connect(self._on_transcript_scrolled)
        tr_lay.addWidget(self._tr_view, 1)

        self._interim_container = QWidget()
        self._interim_container.setStyleSheet("background: transparent;")
        self._interim_lay = QVBoxLayout(self._interim_container)
        self._interim_lay.setContentsMargins(4, 2, 4, 4)
        self._interim_lay.setSpacing(6)
        self._interim_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._interim_container.setVisible(False)
        tr_lay.addWidget(self._interim_container, 0)
        self._tabs.addWidget(tr_page)

        # Page 2: Summary
        sum_page = QWidget()
        sum_lay = QVBoxLayout(sum_page)
        sum_lay.setContentsMargins(0, 12, 0, 0)
        sum_lay.setSpacing(10)

        self._progress_card = SummaryProgressCard()
        sum_lay.addWidget(self._progress_card)

        self._too_short_card = QFrame()
        self._too_short_card.setObjectName("WisprSubtleCard")
        ts_lay = QHBoxLayout(self._too_short_card)
        ts_lay.setContentsMargins(14, 12, 14, 12)
        ts_lay.setSpacing(10)
        self._too_short_lbl = QLabel("THE MEETING WAS TOO SHORT TO SUMMARIZE.")
        self._too_short_lbl.setObjectName("TooShortLabel")
        self._too_short_lbl.setWordWrap(True)
        self._force_sum_btn = QPushButton("Summarize anyway")
        self._force_sum_btn.setObjectName("WisprPillBtn")
        self._force_sum_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ts_lay.addWidget(self._too_short_lbl, 1)
        ts_lay.addWidget(self._force_sum_btn)
        self._too_short_card.setVisible(False)
        sum_lay.addWidget(self._too_short_card)

        self._summary_error_card = QFrame()
        self._summary_error_card.setObjectName("SummaryErrorCard")
        err_lay = QHBoxLayout(self._summary_error_card)
        err_lay.setContentsMargins(14, 12, 14, 12)
        err_lay.setSpacing(10)
        self._summary_error_lbl = QLabel()
        self._summary_error_lbl.setObjectName("SummaryErrorLabel")
        self._summary_error_lbl.setWordWrap(True)
        self._retry_summary_btn = QPushButton(tr("notetaker.btn.retry_summary", self._lang))
        self._retry_summary_btn.setObjectName("WisprPillBtn")
        self._retry_summary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        err_lay.addWidget(self._summary_error_lbl, 1)
        err_lay.addWidget(self._retry_summary_btn)
        self._summary_error_card.setVisible(False)
        sum_lay.addWidget(self._summary_error_card)

        self._manual_summary_card = QFrame()
        self._manual_summary_card.setObjectName("WisprSubtleCard")
        ms_lay = QHBoxLayout(self._manual_summary_card)
        ms_lay.setContentsMargins(14, 12, 14, 12)
        ms_lay.setSpacing(10)
        self._manual_summary_lbl = QLabel(tr("notetaker.summary.manual_hint", self._lang))
        self._manual_summary_lbl.setObjectName("FieldHint")
        self._manual_summary_lbl.setWordWrap(True)
        self._generate_summary_btn = QPushButton(tr("notetaker.btn.generate_summary", self._lang))
        self._generate_summary_btn.setObjectName("WisprPillBtn")
        self._generate_summary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        ms_lay.addWidget(self._manual_summary_lbl, 1)
        ms_lay.addWidget(self._generate_summary_btn)
        self._manual_summary_card.setVisible(False)
        sum_lay.addWidget(self._manual_summary_card)

        sum_hdr_row = QHBoxLayout()
        sum_hdr_row.setSpacing(8)
        sum_hdr_row.addStretch(1)
        self._copy_summary_btn = QPushButton("Copy")
        self._copy_summary_btn.setObjectName("WisprPillBtn")
        self._copy_summary_btn.setIconSize(QSize(13, 13))
        self._copy_summary_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sum_hdr_row.addWidget(self._copy_summary_btn)
        self._regen_btn = QPushButton("Summarize")
        self._regen_btn.setObjectName("WisprPillBtn")
        self._regen_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        sum_hdr_row.addWidget(self._regen_btn)
        sum_lay.addLayout(sum_hdr_row)

        self._summary_view = QTextEdit()
        self._summary_view.setObjectName("WisprPlainEditor")
        self._summary_view.setReadOnly(True)
        sum_lay.addWidget(self._summary_view, 1)

        self._action_header = QLabel("Action Items")
        self._action_header.setObjectName("SectionHeader")
        sum_lay.addWidget(self._action_header)

        self._action_scroll = QScrollArea()
        self._action_scroll.setWidgetResizable(True)
        self._action_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._action_scroll.setFrameShape(QFrame.Shape.NoFrame)
        self._action_scroll.setStyleSheet("QScrollArea { background: transparent; border: none; }")
        self._action_container = QWidget()
        self._action_container.setStyleSheet("background: transparent;")
        self._action_lay = QVBoxLayout(self._action_container)
        self._action_lay.setContentsMargins(0, 2, 0, 2)
        self._action_lay.setSpacing(4)
        self._action_lay.setAlignment(Qt.AlignmentFlag.AlignTop)
        self._action_scroll.setWidget(self._action_container)
        self._action_scroll.setFixedHeight(28)
        sum_lay.addWidget(self._action_scroll, 0)
        self._tabs.addWidget(sum_page)

        root.addWidget(self._tabs, 1)

        # Collapsible Ask AI Answer Card
        self._qa_card = QFrame()
        self._qa_card.setObjectName("WisprSubtleCard")
        self._qa_card.setVisible(False)
        qa_card_lay = QVBoxLayout(self._qa_card)
        qa_card_lay.setContentsMargins(14, 10, 14, 10)
        qa_card_lay.setSpacing(6)
        qa_hdr = QHBoxLayout()
        self._qa_title_lbl = QLabel("✦ Ask AI")
        self._qa_title_lbl.setObjectName("SectionHeader")
        self._qa_close_btn = QPushButton("×")
        self._qa_close_btn.setObjectName("WisprIconBtn")
        self._qa_close_btn.setFixedSize(22, 22)
        self._qa_close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        qa_hdr.addWidget(self._qa_title_lbl)
        qa_hdr.addStretch(1)
        qa_hdr.addWidget(self._qa_close_btn)
        qa_card_lay.addLayout(qa_hdr)

        self._qa_answer = QTextEdit()
        self._qa_answer.setObjectName("WisprPlainEditor")
        self._qa_answer.setReadOnly(True)
        self._qa_answer.setMaximumHeight(150)
        qa_card_lay.addWidget(self._qa_answer)
        root.addWidget(self._qa_card)

        # Bottom Privacy Notice + Floating Dock
        self._privacy_lbl = QLabel("All transcription & AI stay 100% local on your PC.")
        self._privacy_lbl.setObjectName("PrivacyNotice")
        self._privacy_lbl.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._privacy_lbl.setVisible(False)
        root.addWidget(self._privacy_lbl)

        dock_row = QHBoxLayout()
        dock_row.setSpacing(10)

        self._dock_state_btn = QPushButton("● Start Meeting")
        self._dock_state_btn.setObjectName("WisprDockBtn")
        self._dock_state_btn.setFixedHeight(40)
        self._dock_state_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        dock_row.addWidget(self._dock_state_btn)

        self._qa_bar = QFrame()
        self._qa_bar.setObjectName("WisprAskBar")
        self._qa_bar.setFixedHeight(40)
        qa_bar_lay = QHBoxLayout(self._qa_bar)
        qa_bar_lay.setContentsMargins(8, 4, 6, 4)
        qa_bar_lay.setSpacing(6)

        self._qa_scope_btn = QPushButton("This")
        self._qa_scope_btn.setObjectName("WisprScopeChip")
        self._qa_scope_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        qa_bar_lay.addWidget(self._qa_scope_btn)

        self._qa_input = QLineEdit()
        self._qa_input.setObjectName("WisprAskInput")
        qa_bar_lay.addWidget(self._qa_input, 1)

        self._qa_missed_btn = QPushButton("What did I miss?")
        self._qa_missed_btn.setObjectName("WisprMissedChip")
        self._qa_missed_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        qa_bar_lay.addWidget(self._qa_missed_btn)

        dock_row.addWidget(self._qa_bar, 1)
        root.addLayout(dock_row)

        self._active_tab_idx = 2
        self._set_active_tab(2)

    def _connect_signals(self) -> None:
        self._tab_thoughts_btn.clicked.connect(lambda: self._set_active_tab(0))
        self._tab_transcript_btn.clicked.connect(lambda: self._set_active_tab(1))
        self._tab_summary_btn.clicked.connect(lambda: self._set_active_tab(2))

        self._title_edit.editingFinished.connect(self._on_title_edited)
        self._thoughts_edit.textChanged.connect(self._on_thoughts_changed)
        self._tr_search_btn.toggled.connect(self._on_search_toggled)
        self._tr_search_edit.textChanged.connect(lambda _t: self._render_transcript(force_rebuild=True))
        self._tr_speakers_btn.clicked.connect(self._on_speakers_menu_clicked)
        self._tr_copy_btn.clicked.connect(self._on_copy_transcript_clicked)
        self._live_banner_close.clicked.connect(self._dismiss_live_banner)

        self._copy_summary_btn.clicked.connect(self._on_copy_summary_clicked)
        self._regen_btn.clicked.connect(self._on_regen_clicked)
        self._generate_summary_btn.clicked.connect(self._on_regen_clicked)
        self._retry_summary_btn.clicked.connect(self._on_regen_clicked)
        self._force_sum_btn.clicked.connect(self._on_force_summarize_clicked)
        self._dock_state_btn.clicked.connect(self._on_dock_state_clicked)
        self._speakers_mode_btn.clicked.connect(self._on_speakers_mode_clicked)
        self._qa_scope_btn.clicked.connect(self._toggle_qa_scope)
        self._qa_input.returnPressed.connect(self._on_ask_ai_submit)
        self._qa_missed_btn.clicked.connect(self._on_what_missed_clicked)
        self._qa_close_btn.clicked.connect(lambda: self._qa_card.setVisible(False))
        self._diar_btn.clicked.connect(self._on_download_diarization)

        self._tr_view.speaker_context_requested.connect(self._on_transcript_speaker_context_menu)
        self._tr_view.utterance_context_requested.connect(self._on_utterance_context_menu)
        self._utterance_signal.connect(self._handle_utterance_ui)
        self._interim_signal.connect(self._handle_interim_ui)
        self._speakers_updated_signal.connect(self._handle_speakers_updated_ui)
        self._qa_done_signal.connect(self._handle_qa_done_ui)
        self._diar_progress_signal.connect(self._handle_diar_progress_ui)
        self._diar_done_signal.connect(self._handle_diar_done_ui)

    def _apply_theme_styles(self) -> None:
        t = get_theme_tokens(self._theme)
        bg = t["canvas_bg"]
        card_bg = t["subtle_card_bg"]
        card_border = t["subtle_card_border"]
        text = t["text_strong"]
        muted = t["text_muted"]
        chip_bg = t["chip_bg"]
        chip_border = t["chip_border"]
        hover_bg = t["hover_bg"]
        divider = t["divider"]
        err_card_bg = "#fef2f2" if self._theme == "light" else "#291619"
        err_card_border = "#fecaca" if self._theme == "light" else "#7f1d1d"
        err_fg = "#b91c1c" if self._theme == "light" else "#fca5a5"

        self.setStyleSheet(
            f"""
            QLineEdit#WisprTitleEdit {{
                font-family: Georgia, "Times New Roman", serif;
                font-size: 22px;
                font-weight: 500;
                color: {text};
                background: transparent;
                border: none;
                padding: 2px 0;
            }}
            QLabel#WisprMetaChip, QPushButton#WisprMetaChip {{
                background-color: {chip_bg};
                border: 1px solid {chip_border};
                border-radius: 6px;
                padding: 2px 8px;
                font-size: 11px;
                color: {muted};
            }}
            QPushButton#WisprMetaChip:hover {{
                background-color: {hover_bg};
                color: {text};
            }}
            QFrame#WisprSubtleCard, QFrame#SummaryProgressCard {{
                background-color: {card_bg};
                border: 1px solid {card_border};
                border-radius: 12px;
            }}
            QFrame#SummaryErrorCard {{
                background-color: {err_card_bg};
                border: 1px solid {err_card_border};
                border-radius: 12px;
            }}
            QLabel#SummaryErrorLabel {{
                font-size: 12px;
                color: {err_fg};
            }}
            QLabel#SummaryProgressTitle {{
                font-size: 14px;
                font-weight: 600;
                color: {text};
            }}
            QLabel#TooShortLabel {{
                font-size: 11px;
                font-weight: 600;
                letter-spacing: 0.5px;
                color: {muted};
            }}
            QLabel#SectionHeader {{
                font-size: 11px;
                font-weight: 700;
                letter-spacing: 0.6px;
                color: {t["section_hdr"]};
            }}
            QLabel#FieldHint {{
                font-size: 12px;
                color: {muted};
            }}
            QLabel#PrivacyNotice {{
                font-size: 11px;
                color: {muted};
            }}
            QTextEdit#WisprPlainEditor {{
                background: transparent;
                border: none;
                color: {text};
                font-size: 13.5px;
            }}
            QLineEdit#WisprInlineSearch {{
                background: transparent;
                border: none;
                border-bottom: 1px solid {chip_border};
                color: {text};
                font-size: 13px;
                padding: 2px 4px;
            }}
            QPushButton#WisprIconBtn {{
                background: transparent;
                border: none;
                border-radius: 6px;
                color: {muted};
                padding: 3px;
                font-size: 13px;
            }}
            QPushButton#WisprIconBtn:hover, QPushButton#WisprIconBtn:checked {{
                background-color: {hover_bg};
                color: {text};
            }}
            QPushButton#WisprPillBtn {{
                background-color: {chip_bg};
                border: 1px solid {chip_border};
                border-radius: 8px;
                color: {text};
                padding: 4px 10px;
                font-size: 12px;
            }}
            QPushButton#WisprPillBtn:hover {{
                background-color: {hover_bg};
            }}
            QPushButton#WisprDockBtn {{
                background-color: {card_bg};
                border: 1px solid {chip_border};
                border-radius: 20px;
                color: {text};
                padding: 0 16px;
                font-size: 13px;
                font-weight: 600;
            }}
            QPushButton#WisprDockBtn:hover {{
                background-color: {hover_bg};
            }}
            QFrame#WisprAskBar {{
                background-color: {bg};
                border: 1px solid {chip_border};
                border-radius: 20px;
            }}
            QLineEdit#WisprAskInput {{
                background: transparent;
                border: none;
                color: {text};
                font-size: 13px;
            }}
            QPushButton#WisprScopeChip, QPushButton#WisprMissedChip {{
                background-color: {chip_bg};
                border: 1px solid {chip_border};
                border-radius: 12px;
                color: {text};
                padding: 3px 10px;
                font-size: 11.5px;
                font-weight: 500;
            }}
            QPushButton#WisprScopeChip:hover, QPushButton#WisprMissedChip:hover {{
                background-color: {hover_bg};
            }}
            """
        )
        self._tab_divider.setStyleSheet(f"background-color: {divider}; border: none;")
        self._refresh_tab_styles()
        self._refresh_workspace_icons()

    def _refresh_workspace_icons(self) -> None:
        t = get_theme_tokens(self._theme)
        muted = t["text_muted"]
        self._tr_clock_lbl.setPixmap(render_icon("clock", muted, 13).pixmap(13, 13))
        self._tr_search_btn.setIcon(render_icon("search", muted, 14))
        self._tr_speakers_btn.setIcon(render_icon("speakers", muted, 14))
        self._tr_copy_btn.setIcon(render_icon("copy", muted, 14))
        self._copy_summary_btn.setIcon(render_icon("copy", t["text_secondary"], 13))
        self._live_banner_close.setIcon(render_icon("close", muted, 11))
        self._update_dock_controls()

    def _reset_copy_icon(self) -> None:
        t = get_theme_tokens(self._theme)
        self._tr_copy_btn.setIcon(render_icon("copy", t["text_muted"], 14))

    def _reset_copy_summary_icon(self) -> None:
        t = get_theme_tokens(self._theme)
        self._copy_summary_btn.setIcon(render_icon("copy", t["text_secondary"], 13))

    def _set_active_tab(self, idx: int) -> None:
        self._active_tab_idx = idx
        self._tabs.setCurrentIndex(idx)
        self._refresh_tab_styles()

    def _refresh_tab_styles(self) -> None:
        t = get_theme_tokens(self._theme)
        active_fg = t["tab_active_fg"]
        inactive_fg = t["tab_fg"]
        buttons = (self._tab_thoughts_btn, self._tab_transcript_btn, self._tab_summary_btn)
        for i, btn in enumerate(buttons):
            if i == self._active_tab_idx:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; border: none; "
                    f"border-bottom: 2px solid {active_fg}; color: {active_fg}; "
                    "font-size: 13px; font-weight: 600; padding: 6px 2px 8px 2px; }"
                )
            else:
                btn.setStyleSheet(
                    f"QPushButton {{ background: transparent; border: none; "
                    f"border-bottom: 2px solid transparent; color: {inactive_fg}; "
                    "font-size: 13px; font-weight: 500; padding: 6px 2px 8px 2px; }"
                )
        self._tab_summary_btn.setIcon(
            render_icon(
                "sparkles",
                active_fg if self._active_tab_idx == 2 else inactive_fg,
                13,
            )
        )

    def _update_dock_controls(self) -> None:
        t = get_theme_tokens(self._theme)
        is_current_recording = self._is_recording and self._current_meeting_id == self._recording_meeting_id
        self._privacy_lbl.setVisible(is_current_recording)
        self._qa_missed_btn.setVisible(is_current_recording and self._current_meeting_id is not None)
        self._meters_widget.setVisible(is_current_recording)

        self._dock_state_btn.setIconSize(QSize(12, 12))
        if self._is_recording:
            self._dock_state_btn.setVisible(True)
            self._dock_state_btn.setIcon(render_icon("stop_square", t["accent"], 12))
            self._dock_state_btn.setText(tr("notetaker.btn.stop_short", self._lang))
        elif self._current_meeting_id is not None:
            self._dock_state_btn.setVisible(True)
            self._dock_state_btn.setIcon(render_icon("record_dot", t["accent"], 12))
            self._dock_state_btn.setText(tr("notetaker.btn.resume", self._lang))
        else:
            self._dock_state_btn.setVisible(self._show_bottom_start)
            self._dock_state_btn.setIcon(render_icon("record_dot", t["accent"], 12))
            self._dock_state_btn.setText(tr("notetaker.btn.start", self._lang))

    def _poll_live_meters(self) -> None:
        if not self._is_recording or self._level_provider is None or not self.isVisible():
            return
        mic_lvl, sys_lvl, elapsed = self._level_provider()
        self._mic_bar.setValue(max(0, min(100, int(round(mic_lvl * 100)))))
        self._sys_bar.setValue(max(0, min(100, int(round(sys_lvl * 100)))))
        if self._current_meeting_id == self._recording_meeting_id:
            self._tr_meta_lbl.setText(format_timestamp(elapsed))

    def _render_current_meeting(self, *, force_transcript_rebuild: bool = False) -> None:
        mid = self._current_meeting_id
        meeting = self._storage.get_meeting(mid) if mid is not None else None
        has_meeting = meeting is not None
        is_rec_this = self._is_recording and mid is not None and mid == self._recording_meeting_id

        self._title_edit.setEnabled(has_meeting)
        self._thoughts_edit.setEnabled(has_meeting)
        self._copy_summary_btn.setEnabled(has_meeting and meeting is not None and bool(meeting.summary_md.strip()))
        can_gen_summary = has_meeting and not self._is_recording and self._summarizing_meeting_id != mid
        self._regen_btn.setEnabled(can_gen_summary)
        self._generate_summary_btn.setEnabled(can_gen_summary)
        self._retry_summary_btn.setEnabled(can_gen_summary)
        self._live_wave.set_active(is_rec_this and self.isVisible())
        self._update_dock_controls()

        self._loading_ui = True
        try:
            if meeting is None:
                self._title_edit.setText("")
                self._date_chip.setText(tr("notetaker.today", self._lang))
                self._mode_chip.setVisible(False)
                self._thoughts_edit.setPlainText("")
                self._summary_view.setPlainText(tr("notetaker.empty_hint", self._lang))
                self._summary_view.setVisible(True)
                self._summary_error_card.setVisible(False)
                self._too_short_card.setVisible(False)
                self._manual_summary_card.setVisible(False)
                self._progress_card.set_active(False)
                self._clear_speakers_bar()
                self._clear_action_items()
                self._tr_view.clear()
                self._tr_view.clear_utterance_map()
                self._last_transcript_render_sig = None
                self._clear_layout(self._interim_lay)
                self._interim_container.setVisible(False)
                return

            self._title_edit.setText(meeting.title)
            self._title_edit.setCursorPosition(0)
            today_str = date.today().isoformat()
            self._date_chip.setText(
                tr("notetaker.today", self._lang) if meeting.created_at[:10] == today_str else meeting.created_at[:10]
            )
            self._mode_chip.setVisible(True)
            mode_key = "notetaker.mode_chip.mic_only" if meeting.audio_mode == "mic_only" else "notetaker.mode_chip.dual"
            self._mode_chip.setText(tr(mode_key, self._lang))
            if self._thoughts_edit.toPlainText() != meeting.my_thoughts:
                self._thoughts_edit.setPlainText(meeting.my_thoughts)

            assert mid is not None
            is_sum_active = self._summarizing_meeting_id == mid
            self._progress_card.set_active(is_sum_active)
            summary_error = self._summary_error_by_meeting.get(mid, "")
            show_error_card = has_meeting and not is_sum_active and bool(summary_error)
            has_summary = bool(meeting.summary_md.strip())
            show_too_short = (
                not is_sum_active
                and not is_rec_this
                and not has_summary
                and not show_error_card
                and self._too_short_meeting_id == mid
            )
            show_manual_cta = (
                has_meeting
                and not is_sum_active
                and not is_rec_this
                and not show_too_short
                and not show_error_card
                and not has_summary
            )
            self._summary_error_card.setVisible(show_error_card)
            if show_error_card:
                self._summary_error_lbl.setText(f"{tr('notetaker.summary_error', self._lang)}: {summary_error}")
            self._too_short_card.setVisible(show_too_short)
            self._manual_summary_card.setVisible(show_manual_cta)
            self._summary_view.setVisible(
                has_summary or (not show_too_short and not show_manual_cta and not show_error_card)
            )
            if has_summary:
                self._set_summary_markdown(meeting.summary_md)
            else:
                self._summary_view.setPlainText(
                    ""
                    if (show_too_short or show_manual_cta or show_error_card or is_sum_active)
                    else tr("notetaker.no_summary", self._lang)
                )
        finally:
            self._loading_ui = False

        self._render_speakers_bar()
        self._render_action_items()
        self._render_transcript(force_rebuild=force_transcript_rebuild)
































    # ---- Slots & Background Actions ----




    def _on_title_edited(self) -> None:
        if self._loading_ui or self._current_meeting_id is None:
            return
        new_title = self._title_edit.text().strip()
        if not new_title:
            return
        self._storage.update_meeting(self._current_meeting_id, title=new_title)
        self.meeting_updated.emit(self._current_meeting_id)

    def _on_thoughts_changed(self) -> None:
        if self._loading_ui or self._current_meeting_id is None:
            return
        self._thoughts_timer.start()

    def _save_thoughts_now(self) -> None:
        if self._current_meeting_id is None:
            return
        if self._thoughts_timer.isActive():
            self._thoughts_timer.stop()
        self._storage.update_meeting(self._current_meeting_id, my_thoughts=self._thoughts_edit.toPlainText())
        self.meeting_updated.emit(self._current_meeting_id)

    def _on_search_toggled(self, checked: bool) -> None:
        self._tr_search_edit.setVisible(checked)
        if checked:
            self._tr_search_edit.setFocus()
        else:
            self._tr_search_edit.clear()

    def _dismiss_live_banner(self) -> None:
        self._live_banner_dismissed = True
        self._live_banner_row.setVisible(False)

















