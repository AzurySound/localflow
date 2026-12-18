"""Small reusable helper widgets for the LocalFlow Hub / Settings window."""

from __future__ import annotations

from PySide6.QtCore import QRectF, Qt
from PySide6.QtGui import QColor, QPainter
from PySide6.QtWidgets import QDoubleSpinBox, QSpinBox, QWidget

from localflow.ui.theme import ResolvedTheme


class _NoWheelSpinBox(QSpinBox):
    """QSpinBox that ignores mouse wheel so scrolling the Settings page never mutates values."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()


class _NoWheelDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that ignores mouse wheel so scrolling the Settings page never mutates values."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event) -> None:  # type: ignore[override]
        event.ignore()


class _FlowLogoGlyph(QWidget):
    """Minimalist vertical-bars brand mark inspired by Wispr Flow."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._theme: ResolvedTheme = "dark"
        self.setFixedSize(20, 18)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(QColor("#111113") if self._theme == "light" else QColor("#fafafa"))
        heights = (8, 15, 11, 16, 7)
        for i, h in enumerate(heights):
            x = 1.0 + i * 3.8
            y = (self.height() - h) / 2.0
            p.drawRoundedRect(QRectF(x, y, 2.2, float(h)), 1.1, 1.1)
