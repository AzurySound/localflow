"""Modal dialogs for LocalFlow Notetaker."""

from __future__ import annotations

from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QGuiApplication
from PySide6.QtWidgets import (
    QDialog,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from localflow.i18n import DEFAULT_LANGUAGE, LanguageCode, normalize_language, tr
from localflow.ui.icons import render_icon
from localflow.ui.theme import ResolvedTheme


class ShortMeetingModal(QDialog):
    """Wispr Flow-style 'Started by mistake?' floating modal for ultra-short/empty meetings."""

    def __init__(
        self,
        *,
        lang: LanguageCode = DEFAULT_LANGUAGE,
        theme: ResolvedTheme = "dark",
        anchor_widget: QWidget | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(
            parent,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Dialog,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setModal(True)
        self._lang: LanguageCode = normalize_language(lang)
        self._theme: ResolvedTheme = theme
        self.choice: str = "keep"

        self.setFixedWidth(400)

        outer = QVBoxLayout(self)
        outer.setContentsMargins(0, 0, 0, 0)

        self._card = QFrame()
        self._card.setObjectName("ShortMeetingCard")
        outer.addWidget(self._card)

        card_lay = QVBoxLayout(self._card)
        card_lay.setContentsMargins(20, 18, 20, 18)
        card_lay.setSpacing(12)

        # Header row: warning icon + title + circular close button
        hdr = QHBoxLayout()
        hdr.setSpacing(10)

        self._warn_lbl = QLabel()
        self._warn_lbl.setFixedSize(20, 20)
        hdr.addWidget(self._warn_lbl, 0, Qt.AlignmentFlag.AlignVCenter)

        self._title_lbl = QLabel(tr("notetaker.short_modal.title", self._lang))
        self._title_lbl.setObjectName("ShortModalTitle")
        hdr.addWidget(self._title_lbl, 1)

        self._close_btn = QPushButton()
        self._close_btn.setObjectName("ShortModalClose")
        self._close_btn.setFixedSize(28, 28)
        self._close_btn.setIconSize(QSize(12, 12))
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.reject)
        hdr.addWidget(self._close_btn, 0, Qt.AlignmentFlag.AlignVCenter)
        card_lay.addLayout(hdr)

        # Body message
        self._body_lbl = QLabel(tr("notetaker.short_modal.body", self._lang))
        self._body_lbl.setObjectName("ShortModalBody")
        self._body_lbl.setWordWrap(True)
        card_lay.addWidget(self._body_lbl)

        # Action buttons row
        btn_row = QHBoxLayout()
        btn_row.setContentsMargins(0, 4, 0, 0)
        btn_row.setSpacing(8)
        btn_row.addStretch(1)

        self._discard_btn = QPushButton(tr("notetaker.short_modal.discard", self._lang))
        self._discard_btn.setObjectName("ShortModalDiscard")
        self._discard_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._discard_btn.clicked.connect(self._on_discard)

        self._keep_btn = QPushButton(tr("notetaker.short_modal.keep", self._lang))
        self._keep_btn.setObjectName("ShortModalKeep")
        self._keep_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._keep_btn.clicked.connect(self._on_keep)
        self._keep_btn.setDefault(True)

        btn_row.addWidget(self._discard_btn)
        btn_row.addWidget(self._keep_btn)
        card_lay.addLayout(btn_row)

        self._apply_styles()
        self.adjustSize()
        self._position_near(anchor_widget)

    def _on_discard(self) -> None:
        self.choice = "discard"
        self.accept()

    def _on_keep(self) -> None:
        self.choice = "keep"
        self.accept()

    def _apply_styles(self) -> None:
        is_light = self._theme == "light"
        bg = "#ffffff" if is_light else "#0c0c0e"
        border = "#d4d4d8" if is_light else "#26262b"
        title_fg = "#111113" if is_light else "#fafafa"
        body_fg = "#52525b" if is_light else "#a1a1aa"
        close_bg = "#f4f4f6" if is_light else "#141417"
        close_border = "#d4d4d8" if is_light else "#303036"
        close_hover = "#e4e4e7" if is_light else "#25252b"
        discard_bg = "#f4f4f6" if is_light else "#1d1d21"
        discard_hover = "#e4e4e7" if is_light else "#2a2a30"
        discard_fg = "#18181b" if is_light else "#fafafa"
        keep_bg = "#18181b" if is_light else "#efeee9"
        keep_hover = "#27272a" if is_light else "#ffffff"
        keep_fg = "#ffffff" if is_light else "#111113"

        self._warn_lbl.setPixmap(render_icon("warning", "#d97706" if is_light else "#f5c542", 20).pixmap(20, 20))
        self._close_btn.setIcon(render_icon("close", title_fg, 12))

        self._card.setStyleSheet(
            f"""
            QFrame#ShortMeetingCard {{
                background-color: {bg};
                border: 1px solid {border};
                border-radius: 18px;
            }}
            QLabel#ShortModalTitle {{
                color: {title_fg};
                font-size: 14.5px;
                font-weight: 700;
                background: transparent;
                border: none;
            }}
            QLabel#ShortModalBody {{
                color: {body_fg};
                font-size: 13px;
                line-height: 1.4;
                background: transparent;
                border: none;
            }}
            QPushButton#ShortModalClose {{
                background-color: {close_bg};
                border: 1px solid {close_border};
                border-radius: 14px;
            }}
            QPushButton#ShortModalClose:hover {{
                background-color: {close_hover};
            }}
            QPushButton#ShortModalDiscard {{
                background-color: {discard_bg};
                color: {discard_fg};
                border: none;
                border-radius: 10px;
                padding: 8px 18px;
                font-size: 12.5px;
                font-weight: 600;
            }}
            QPushButton#ShortModalDiscard:hover {{
                background-color: {discard_hover};
            }}
            QPushButton#ShortModalKeep {{
                background-color: {keep_bg};
                color: {keep_fg};
                border: none;
                border-radius: 10px;
                padding: 8px 18px;
                font-size: 12.5px;
                font-weight: 600;
            }}
            QPushButton#ShortModalKeep:hover {{
                background-color: {keep_hover};
            }}
            """
        )

    def _position_near(self, anchor: QWidget | None) -> None:
        sz = self.sizeHint()
        w = max(self.width(), sz.width())
        h = max(self.height(), sz.height())
        screen = (
            QGuiApplication.screenAt(anchor.frameGeometry().center())
            if anchor is not None and anchor.isVisible()
            else None
        ) or QGuiApplication.primaryScreen()
        if screen is not None:
            avail = screen.availableGeometry()
            x = avail.x() + (avail.width() - w) // 2
            y = avail.y() + avail.height() - h - 68
            self.move(x, y)
