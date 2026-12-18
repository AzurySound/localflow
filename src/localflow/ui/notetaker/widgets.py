"""Reusable UI widgets for the LocalFlow Notetaker workspace."""

from __future__ import annotations

import math

from PySide6.QtCore import QRect, QRectF, QSize, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QFontMetrics, QPainter
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from localflow.ui.theme import ResolvedTheme, get_theme_tokens
from localflow.ui.widgets import CheckmarkProxyStyle

_SPEAKER_COLORS_DARK = (
    "#fafafa",  # you (clean crisp label in editorial view; plum bubble during live)
    "#fb923c",  # spk_1 (warm Wispr amber/orange)
    "#60a5fa",  # spk_2 (sky blue)
    "#f472b6",  # spk_3 (rose)
    "#a78bfa",  # spk_4 (violet)
    "#34d399",  # spk_5 (emerald)
)
_SPEAKER_COLORS_LIGHT = (
    "#18181b",
    "#c2410c",
    "#1d4ed8",
    "#be185d",
    "#6d28d9",
    "#047857",
)


class LiveWaveIcon(QWidget):
    """Compact 3-bar emerald animated audio wave glyph shown on the live Transcript tab."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(16, 14)
        self._phase = 0.0
        self._theme: ResolvedTheme = "dark"
        self._active = False
        self._timer = QTimer(self)
        self._timer.setInterval(90)
        self._timer.timeout.connect(self._tick)
        self.setVisible(False)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def set_active(self, active: bool) -> None:
        self._active = active
        self.setVisible(active)
        if active:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()
        self.update()

    def _tick(self) -> None:
        self._phase += 0.45
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        if not self._active:
            return
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            color = QColor("#059669") if self._theme == "light" else QColor("#34d399")
            painter.setBrush(color)
            offsets = (0.0, 1.3, 2.5)
            for idx, off in enumerate(offsets):
                h = 4.0 + 7.5 * (0.5 + 0.5 * math.sin(self._phase + off))
                x = 2.0 + idx * 4.5
                y = (self.height() - h) / 2.0
                painter.drawRoundedRect(QRectF(x, y, 2.5, h), 1.25, 1.25)
        finally:
            painter.end()


class _SkeletonBarsWidget(QWidget):
    """Animated shimmering horizontal skeleton bars (matching Wispr Flow summary loader)."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFixedSize(136, 48)
        self._phase = 0.0
        self._theme: ResolvedTheme = "dark"
        self._timer = QTimer(self)
        self._timer.setInterval(55)
        self._timer.timeout.connect(self._tick)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def set_animating(self, running: bool) -> None:
        if running:
            if not self._timer.isActive():
                self._timer.start()
        else:
            self._timer.stop()

    def _tick(self) -> None:
        self._phase += 0.16
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        try:
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            rows = (
                ((0.0, 44.0), (50.0, 56.0)),
                ((0.0, 74.0), (80.0, 44.0)),
                ((0.0, 32.0), (38.0, 46.0), (90.0, 38.0)),
                ((0.0, 62.0), (68.0, 34.0)),
            )
            base_rgb = (24, 24, 27) if self._theme == "light" else (244, 244, 246)
            for r_idx, segments in enumerate(rows):
                y = 4.0 + r_idx * 11.5
                for s_idx, (x, w) in enumerate(segments):
                    wave = 0.5 + 0.5 * math.sin(self._phase - r_idx * 0.65 - s_idx * 0.45)
                    alpha = int(round(55 + 175 * wave))
                    painter.setBrush(QColor(base_rgb[0], base_rgb[1], base_rgb[2], alpha))
                    painter.drawRoundedRect(QRectF(x, y, w, 6.0), 3.0, 3.0)
        finally:
            painter.end()


class SummaryProgressCard(QFrame):
    """Multi-step Wispr-style summary progress banner with shimmering skeleton lines."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("SummaryProgressCard")
        self.setFixedHeight(92)
        lay = QHBoxLayout(self)
        lay.setContentsMargins(18, 16, 18, 16)
        lay.setSpacing(14)

        left = QVBoxLayout()
        left.setSpacing(4)
        self._title_lbl = QLabel("Generating summary...")
        self._title_lbl.setObjectName("SummaryProgressTitle")
        self._step_lbl = QLabel("Step 1 of 2")
        self._step_lbl.setObjectName("FieldHint")
        left.addStretch(1)
        left.addWidget(self._title_lbl)
        left.addWidget(self._step_lbl)
        left.addStretch(1)

        self._skeleton = _SkeletonBarsWidget()
        lay.addLayout(left, 1)
        lay.addWidget(self._skeleton, 0, Qt.AlignmentFlag.AlignVCenter)
        self.setVisible(False)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._skeleton.set_theme(theme)

    def set_progress(self, title: str, step_text: str) -> None:
        self._title_lbl.setText(title)
        self._step_lbl.setText(step_text)

    def set_active(self, active: bool) -> None:
        self.setVisible(active)
        self._skeleton.set_animating(active)


def _bubble_colors(is_self: bool, is_interim: bool, theme: ResolvedTheme) -> tuple[str, str]:
    t = get_theme_tokens(theme)
    if is_self:
        return (
            t["bubble_self_interim_bg"] if is_interim else t["bubble_self_bg"],
            t["bubble_self_interim_fg"] if is_interim else t["bubble_self_fg"],
        )
    return (
        t["bubble_other_interim_bg"] if is_interim else t["bubble_other_bg"],
        t["bubble_other_interim_fg"] if is_interim else t["bubble_other_fg"],
    )


class _SpeechBubble(QFrame):
    """Rounded chat bubble container whose inner QLabel wraps cleanly without vertical clipping."""

    def __init__(
        self,
        text: str,
        *,
        is_self: bool,
        is_interim: bool,
        theme: ResolvedTheme,
        max_width: int = 410,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        bg, fg = _bubble_colors(is_self=is_self, is_interim=is_interim, theme=theme)
        self.setObjectName("WisprSpeechBubble")
        self.setSizePolicy(QSizePolicy.Policy.Maximum, QSizePolicy.Policy.Minimum)
        self.setMaximumWidth(max(220, max_width))
        self.setStyleSheet(
            f"QFrame#WisprSpeechBubble {{ background-color: {bg}; border-radius: 12px; }}"
        )
        lay = QVBoxLayout(self)
        lay.setContentsMargins(13, 9, 13, 10)
        lay.setSpacing(0)

        self._lbl = QLabel(text)
        lbl_font = QFont(self._lbl.font())
        lbl_font.setPixelSize(13)
        self._lbl.setFont(lbl_font)
        self._lbl.setWordWrap(True)
        self._lbl.setMinimumWidth(0)
        self._lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        self._lbl.setStyleSheet(
            f"QLabel {{ background: transparent; color: {fg}; font-size: 13px; border: none; }}"
        )
        lay.addWidget(self._lbl)

    def sync_max_width(self, max_width: int) -> None:
        self.setMaximumWidth(max(220, max_width))
        self.updateGeometry()

    def hasHeightForWidth(self) -> bool:  # type: ignore[override]
        return True

    def heightForWidth(self, width: int) -> int:  # type: ignore[override]
        m = self.layout().contentsMargins()
        eff_w = min(max(120, width), self.maximumWidth())
        inner_w = max(80, eff_w - m.left() - m.right())
        fm = QFontMetrics(self._lbl.font())
        fm_h = fm.boundingRect(
            QRect(0, 0, inner_w, 10000),
            Qt.TextFlag.TextWordWrap,
            self._lbl.text(),
        ).height()
        lbl_h = self._lbl.heightForWidth(inner_w)
        return max(lbl_h, fm_h) + m.top() + m.bottom()

    def sizeHint(self) -> QSize:  # type: ignore[override]
        m = self.layout().contentsMargins()
        fm = QFontMetrics(self._lbl.font())
        text_w = fm.horizontalAdvance(self._lbl.text())
        w = min(self.maximumWidth(), max(100, text_w + m.left() + m.right() + 10))
        return QSize(w, self.heightForWidth(w))

    def minimumSizeHint(self) -> QSize:  # type: ignore[override]
        return self.sizeHint()


class _ActionItemRow(QWidget):
    """Wrapped Action Item row: checkbox + clickable word-wrapped label."""

    toggled = Signal(bool)

    def __init__(
        self,
        label: str,
        *,
        checked: bool,
        theme: ResolvedTheme = "dark",
        check_style: CheckmarkProxyStyle | None = None,
        parent: QWidget | None = None,
    ) -> None:
        super().__init__(parent)
        self._theme: ResolvedTheme = theme
        lay = QHBoxLayout(self)
        lay.setContentsMargins(0, 3, 0, 3)
        lay.setSpacing(8)

        self._cb = QCheckBox("")
        if check_style is not None:
            self._cb.setStyle(check_style)
        self._cb.setChecked(checked)
        self._cb.setFixedSize(20, 20)
        self._cb.toggled.connect(self._on_cb_toggled)

        self._lbl = QLabel(label)
        self._lbl.setWordWrap(True)
        self._lbl.setMinimumWidth(0)
        self._lbl.setCursor(Qt.CursorShape.PointingHandCursor)
        self._sync_label_style(checked)

        lay.addWidget(self._cb, 0, Qt.AlignmentFlag.AlignTop)
        lay.addWidget(self._lbl, 1)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self._sync_label_style(self._cb.isChecked())

    def _on_cb_toggled(self, checked: bool) -> None:
        self._sync_label_style(checked)
        self.toggled.emit(checked)

    def _sync_label_style(self, checked: bool) -> None:
        t = get_theme_tokens(self._theme)
        font = self._lbl.font()
        font.setStrikeOut(checked)
        self._lbl.setFont(font)
        col = t["text_muted"] if checked else t["text"]
        self._lbl.setStyleSheet(
            f"QLabel {{ font-size: 13px; color: {col}; background: transparent; border: none; }}"
        )

    def mouseReleaseEvent(self, event) -> None:  # type: ignore[override]
        if event.button() == Qt.MouseButton.LeftButton:
            self._cb.toggle()
            event.accept()
            return
        super().mouseReleaseEvent(event)
