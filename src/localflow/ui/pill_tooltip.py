"""Floating non-activating tooltip capsule for the LocalFlow Flow Bar."""

from __future__ import annotations

from PySide6.QtCore import QRect, QRectF, Qt
from PySide6.QtGui import QColor, QFont, QFontMetrics, QGuiApplication, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import QWidget

from localflow.ui.theme import ResolvedTheme


class _PillTooltipPopup(QWidget):
    """Floating non-activating obsidian/light capsule tooltip shown above the Flow Bar."""

    HEIGHT = 30

    def __init__(self) -> None:
        super().__init__(
            None,
            Qt.WindowType.FramelessWindowHint
            | Qt.WindowType.WindowStaysOnTopHint
            | Qt.WindowType.Tool
            | Qt.WindowType.WindowDoesNotAcceptFocus
            | Qt.WindowType.WindowTransparentForInput,
        )
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_ShowWithoutActivating, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self._text = ""
        self._bold_suffix = ""
        self._theme: ResolvedTheme = "dark"
        self._font_reg = QFont("Segoe UI", 9, QFont.Weight.Normal)
        self._font_bold = QFont("Segoe UI", 9, QFont.Weight.Bold)
        self._fm_reg = QFontMetrics(self._font_reg)
        self._fm_bold = QFontMetrics(self._font_bold)

    def show_above(
        self,
        anchor_rect: QRect,
        text: str,
        bold_suffix: str = "",
        theme: ResolvedTheme = "dark",
    ) -> None:
        self._text = text.strip()
        self._bold_suffix = bold_suffix.strip()
        self._theme = theme
        if not self._text:
            self.hide()
            return

        reg_w = self._fm_reg.horizontalAdvance(self._text)
        bold_w = (
            self._fm_reg.horizontalAdvance(" ") + self._fm_bold.horizontalAdvance(self._bold_suffix)
            if self._bold_suffix
            else 0
        )
        w = max(72, reg_w + bold_w + 26)
        h = self.HEIGHT
        self.setFixedSize(w, h)

        x = anchor_rect.center().x() - w // 2
        y = anchor_rect.top() - h - 8
        screen = QGuiApplication.screenAt(anchor_rect.center()) or QGuiApplication.primaryScreen()
        if screen is not None:
            geo = screen.availableGeometry()
            x = max(geo.x() + 4, min(x, geo.x() + geo.width() - w - 4))
            y = max(geo.y() + 4, y)
        self.move(x, y)
        if not self.isVisible():
            self.show()
        self.raise_()
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        try:
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = QRectF(0.75, 0.75, float(self.width()) - 1.5, float(self.height()) - 1.5)
            radius = rect.height() / 2.0
            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)

            is_light = self._theme == "light"
            bg = QColor(255, 255, 255, 248) if is_light else QColor(12, 12, 15, 245)
            border = QColor(24, 24, 27, 45) if is_light else QColor(255, 255, 255, 42)
            fg_reg = QColor(39, 39, 42) if is_light else QColor(228, 228, 231)
            fg_bold = QColor(17, 17, 19) if is_light else QColor(250, 250, 250)

            p.fillPath(path, bg)
            p.setPen(QPen(border, 1.0))
            p.drawPath(path)

            reg_w = self._fm_reg.horizontalAdvance(self._text)
            space_w = self._fm_reg.horizontalAdvance(" ") if self._bold_suffix else 0
            bold_w = self._fm_bold.horizontalAdvance(self._bold_suffix) if self._bold_suffix else 0
            total_w = reg_w + space_w + bold_w
            start_x = (float(self.width()) - total_w) / 2.0

            p.setFont(self._font_reg)
            p.setPen(fg_reg)
            p.drawText(
                QRectF(start_x, 0.0, float(reg_w) + 2.0, float(self.height())),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                self._text,
            )
            if self._bold_suffix:
                p.setFont(self._font_bold)
                p.setPen(fg_bold)
                p.drawText(
                    QRectF(start_x + reg_w + space_w, 0.0, float(bold_w) + 2.0, float(self.height())),
                    Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                    self._bold_suffix,
                )
        finally:
            p.end()


