"""Right-docked Wispr Flow-style companion side window for Notetaker."""

from __future__ import annotations

from collections.abc import Callable

from PySide6.QtCore import QSize, Qt, QTimer, Signal
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMenu,
    QPushButton,
    QSizeGrip,
    QVBoxLayout,
    QWidget,
)

from localflow.i18n import DEFAULT_LANGUAGE, LanguageCode, normalize_language, tr
from localflow.notetaker.storage import MeetingStorage
from localflow.ui.icons import render_icon
from localflow.ui.notetaker.workspace import MeetingNoteWorkspace
from localflow.ui.theme import ResolvedTheme, build_menu_stylesheet, get_theme_tokens
from localflow.ui.widgets import FramelessWindowHelper


class MeetingSideWindow(QWidget):
    """Right-docked Wispr Flow-style companion window opened automatically when a meeting runs."""

    back_to_hub_requested = Signal()

    def __init__(
        self,
        storage: MeetingStorage,
        *,
        llm_factory: Callable[[], object | None] | None = None,
        lang: LanguageCode = DEFAULT_LANGUAGE,
        theme: ResolvedTheme = "dark",
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._storage = storage
        self._lang: LanguageCode = normalize_language(lang)
        self._theme: ResolvedTheme = theme
        self._has_positioned = False

        outer_lay = QVBoxLayout(self)
        outer_lay.setContentsMargins(0, 0, 0, 0)

        self._shell = QFrame()
        self._shell.setObjectName("WisprSideShell")
        outer_lay.addWidget(self._shell)

        shell_lay = QVBoxLayout(self._shell)
        shell_lay.setContentsMargins(0, 0, 0, 0)
        shell_lay.setSpacing(0)

        # Custom draggable top bar
        self._topbar = QWidget()
        self._topbar.setFixedHeight(44)
        top_lay = QHBoxLayout(self._topbar)
        top_lay.setContentsMargins(14, 8, 10, 4)
        top_lay.setSpacing(6)

        self._back_btn = QPushButton()
        self._back_btn.setObjectName("WisprChromeBtn")
        self._back_btn.setFixedSize(28, 28)
        self._back_btn.setIconSize(QSize(14, 14))
        self._back_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._more_btn = QPushButton()
        self._more_btn.setObjectName("WisprChromeBtn")
        self._more_btn.setFixedSize(28, 28)
        self._more_btn.setIconSize(QSize(14, 14))
        self._more_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._export_btn = QPushButton("Export")
        self._export_btn.setObjectName("WisprPillBtn")
        self._export_btn.setFixedHeight(28)
        self._export_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._copy_md_btn = QPushButton()
        self._copy_md_btn.setObjectName("WisprChromeBtn")
        self._copy_md_btn.setFixedSize(28, 28)
        self._copy_md_btn.setIconSize(QSize(14, 14))
        self._copy_md_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._min_btn = QPushButton()
        self._min_btn.setObjectName("windowChromeBtn")
        self._min_btn.setFixedSize(28, 28)
        self._min_btn.setIconSize(QSize(14, 14))
        self._min_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._max_btn = QPushButton()
        self._max_btn.setObjectName("windowChromeBtn")
        self._max_btn.setFixedSize(28, 28)
        self._max_btn.setIconSize(QSize(14, 14))
        self._max_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        self._close_btn = QPushButton()
        self._close_btn.setObjectName("windowCloseBtn")
        self._close_btn.setFixedSize(28, 28)
        self._close_btn.setIconSize(QSize(14, 14))
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)

        top_lay.addWidget(self._back_btn)
        top_lay.addStretch(1)
        top_lay.addWidget(self._more_btn)
        top_lay.addWidget(self._export_btn)
        top_lay.addWidget(self._copy_md_btn)
        top_lay.addSpacing(2)
        top_lay.addWidget(self._min_btn)
        top_lay.addWidget(self._max_btn)
        top_lay.addWidget(self._close_btn)
        shell_lay.addWidget(self._topbar)

        self.workspace = MeetingNoteWorkspace(
            storage,
            llm_factory=llm_factory,
            lang=self._lang,
            theme=self._theme,
            show_bottom_start_when_idle=False,
        )
        shell_lay.addWidget(self.workspace, 1)

        grip_row = QHBoxLayout()
        grip_row.setContentsMargins(0, 0, 4, 2)
        grip_row.addStretch(1)
        grip_row.addWidget(QSizeGrip(self))
        shell_lay.addLayout(grip_row)

        self._copy_md_reset_timer = QTimer(self)
        self._copy_md_reset_timer.setSingleShot(True)
        self._copy_md_reset_timer.setInterval(1200)
        self._copy_md_reset_timer.timeout.connect(self._reset_copy_md_icon)

        self._back_btn.clicked.connect(self.back_to_hub_requested.emit)
        self._more_btn.clicked.connect(self._on_more_clicked)
        self._export_btn.clicked.connect(self._on_export_clicked)
        self._copy_md_btn.clicked.connect(self._on_copy_md_clicked)
        self._min_btn.clicked.connect(self.showMinimized)
        self._max_btn.clicked.connect(self._toggle_maximize)
        self._close_btn.clicked.connect(self.hide)

        self._frameless_helper = FramelessWindowHelper(
            self,
            self._shell,
            titlebar_height=46,
            on_maximized_changed=self._on_maximized_changed,
        )

        self.resize(500, 820)
        self.setMinimumSize(400, 560)
        self.set_theme(self._theme)
        self.retranslate(self._lang)

    def _refresh_chrome_icons(self) -> None:
        t = get_theme_tokens(self._theme)
        fg = t["text_secondary"]
        self._back_btn.setIcon(render_icon("back", fg, 14))
        self._more_btn.setIcon(render_icon("more", fg, 14))
        self._copy_md_btn.setIcon(render_icon("copy", fg, 14))
        self._min_btn.setIcon(render_icon("minimize", fg, 14))
        self._max_btn.setIcon(render_icon("restore" if self.isMaximized() else "maximize", fg, 14))
        self._close_btn.setIcon(render_icon("close", fg, 14))

    def _reset_copy_md_icon(self) -> None:
        t = get_theme_tokens(self._theme)
        self._copy_md_btn.setIcon(render_icon("copy", t["text_secondary"], 14))

    def _on_maximized_changed(self, is_max: bool) -> None:
        t = get_theme_tokens(self._theme)
        self._max_btn.setIcon(render_icon("restore" if is_max else "maximize", t["text_secondary"], 14))

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        t = get_theme_tokens(theme)

        self._shell.setStyleSheet(
            f"""
            QFrame#WisprSideShell {{
                background-color: {t["shell_bg"]};
                border: 1px solid {t["shell_border"]};
                border-radius: 14px;
                color: {t["text"]};
            }}
            QFrame#WisprSideShell[windowMaximized="true"] {{
                border: none;
                border-radius: 0px;
            }}
            QPushButton#WisprChromeBtn {{
                background-color: {t["chrome_bg"]};
                border: 1px solid {t["shell_border"]};
                border-radius: 7px;
                color: {t["text"]};
            }}
            QPushButton#WisprChromeBtn:hover {{
                background-color: {t["chrome_hover"]};
            }}
            QPushButton#WisprPillBtn {{
                background-color: {t["chip_bg"]};
                border: 1px solid {t["chip_border"]};
                border-radius: 8px;
                color: {t["text_strong"]};
                padding: 4px 10px;
                font-size: 12px;
            }}
            QPushButton#WisprPillBtn:hover {{
                background-color: {t["hover_bg"]};
            }}
            QPushButton#windowChromeBtn, QPushButton#windowCloseBtn {{
                background-color: transparent;
                border: none;
                border-radius: 7px;
                color: {t["text_secondary"]};
            }}
            QPushButton#windowChromeBtn:hover {{
                background-color: {t["chrome_hover"]};
            }}
            QPushButton#windowCloseBtn:hover {{
                background-color: {t["close_hover_bg"]};
                color: {t["close_hover_fg"]};
            }}
            """
        )
        self._refresh_chrome_icons()
        self.workspace.set_theme(theme)

    def retranslate(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self._export_btn.setText(tr("notetaker.btn.export", self._lang))
        self.workspace.retranslate(self._lang)

    def dock_right_side(self) -> None:
        screen = QGuiApplication.primaryScreen()
        if screen is None:
            return
        avail = screen.availableGeometry()
        w = min(500, max(420, avail.width() - 40))
        h = min(840, max(580, avail.height() - 44))
        self.resize(w, h)
        x = avail.right() - w - 16
        y = avail.top() + max(12, (avail.height() - h) // 2)
        self.move(x, y)
        self._has_positioned = True

    def open_for_meeting(self, meeting_id: int, *, recording: bool = False) -> None:
        self.workspace.set_recording_state(recording, meeting_id if recording else None)
        self.workspace.set_meeting(meeting_id, select_tab=(1 if recording else None))
        if not self._has_positioned:
            self.dock_right_side()
        self.showNormal()
        self._frameless_helper.sync_maximized_state()
        self.raise_()
        self.activateWindow()

    def closeEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()
        self.hide()

    def _toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self._frameless_helper.sync_maximized_state()

    def _on_export_clicked(self) -> None:
        mid = self.workspace.current_meeting_id
        if mid is None:
            return
        self.workspace.flush_pending_saves()
        md = self._storage.export_markdown(mid)
        if not md:
            return
        QApplication.clipboard().setText(md)
        meeting = self._storage.get_meeting(mid)
        safe_name = (meeting.title if meeting else "meeting").replace("/", "-").replace("\\", "-")[:48]
        path, _ = QFileDialog.getSaveFileName(
            self,
            tr("notetaker.btn.export", self._lang),
            f"{safe_name}.md",
            "Markdown (*.md)",
        )
        if path:
            with open(path, "w", encoding="utf-8") as fh:
                fh.write(md)

    def _on_copy_md_clicked(self) -> None:
        mid = self.workspace.current_meeting_id
        if mid is None:
            return
        self.workspace.flush_pending_saves()
        md = self._storage.export_markdown(mid)
        if md:
            QApplication.clipboard().setText(md)
            t = get_theme_tokens(self._theme)
            self._copy_md_btn.setIcon(render_icon("check", t["accent"], 14))
            self._copy_md_reset_timer.start()

    def _on_more_clicked(self) -> None:
        mid = self.workspace.current_meeting_id
        if mid is None:
            return
        menu = QMenu(self)
        menu.setStyleSheet(build_menu_stylesheet(self._theme))
        regen_act = menu.addAction(tr("notetaker.btn.regenerate", self._lang))
        force_act = menu.addAction(tr("notetaker.summary.force", self._lang))
        clean_act = menu.addAction(tr("notetaker.btn.clean_artifacts", self._lang))
        clean_act.setEnabled(not self.workspace._is_recording)
        menu.addSeparator()
        del_act = menu.addAction(tr("notetaker.btn.delete", self._lang))
        del_act.setEnabled(not self.workspace._is_recording)

        chosen = menu.exec(self.cursor().pos())
        if chosen == regen_act:
            self.workspace.regenerate_summary_requested.emit(mid, False)
        elif chosen == force_act:
            self.workspace.regenerate_summary_requested.emit(mid, True)
        elif chosen == clean_act:
            self._on_clean_artifacts_clicked(mid)
        elif chosen == del_act:
            self._storage.delete_meeting(mid, hard=False)
            self.workspace.delete_meeting_requested.emit(mid)
            self.hide()

    def _on_clean_artifacts_clicked(self, meeting_id: int) -> None:
        prompt = ""
        try:
            from localflow.config import load_config
            from localflow.vocabulary import build_whisper_initial_prompt, parse_vocabulary

            cfg = load_config()
            prompt = build_whisper_initial_prompt(
                cfg.whisper_initial_prompt,
                parse_vocabulary(cfg.custom_vocabulary),
            )
        except Exception:
            prompt = ""
        if self._storage.clean_meeting_transcript(meeting_id, initial_prompt=prompt) > 0:
            self.workspace._last_transcript_render_sig = None
            self.workspace.set_meeting(meeting_id)
            self.workspace.meeting_updated.emit(meeting_id)
