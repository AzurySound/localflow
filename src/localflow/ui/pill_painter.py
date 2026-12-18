"""QPainter rendering mixin for FloatingPillWidget states."""

from __future__ import annotations

import math
from enum import StrEnum

from PySide6.QtCore import QPointF, QRectF, Qt
from PySide6.QtGui import QColor, QLinearGradient, QPainter, QPainterPath, QPen

from localflow.i18n import tr

COMPACT_WIDTH = 136
PILL_HEIGHT = 32
PREVIEW_WIDTH = 280
PREVIEW_HEIGHT = 22
PREVIEW_GAP = 6

IDLE_HITBOX_WIDTH = 68
IDLE_HITBOX_HEIGHT = 14
IDLE_BAR_WIDTH = 54
IDLE_BAR_HEIGHT = 7
HOVER_WIDTH = 86
HOVER_RIGHT_EXTRA = 32


class PillMode(StrEnum):
    HIDDEN = "hidden"
    IDLE_BAR = "idle_bar"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    POLISHING = "polishing"
    DOWNLOADING = "downloading"
    WARMING = "warming"
    NOTICE = "notice"
    MEETING = "meeting"


class _PillPaintMixin:
    """Mixin implementing QPainter rendering for all Flow Bar visual states."""

    def paintEvent(self, event) -> None:  # type: ignore[override]
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        if self._mode == PillMode.IDLE_BAR:
            self._paint_idle_bar(painter)
            return

        top_offset = self._top_offset()
        if top_offset > 0:
            self._paint_preview(painter)

        pill_x = 0.0 if self._mode in (PillMode.NOTICE, PillMode.WARMING) else float(self._pill_offset_x)
        pill_w = float(self.width() if self._mode in (PillMode.NOTICE, PillMode.WARMING) else COMPACT_WIDTH)

        painter.save()
        try:
            painter.translate(pill_x, float(top_offset))

            rect = QRectF(0.75, 0.75, pill_w - 1.5, PILL_HEIGHT - 1.5)
            radius = rect.height() / 2.0

            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)

            # Glass surface with subtle vertical tint
            is_light = self._resolved_theme == "light"
            bg_grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
            if is_light:
                bg_grad.setColorAt(0.0, QColor(255, 255, 255, 246))
                bg_grad.setColorAt(1.0, QColor(242, 243, 247, 248))
            else:
                bg_grad.setColorAt(0.0, QColor(24, 27, 36, 242))
                bg_grad.setColorAt(1.0, QColor(12, 14, 19, 246))
            painter.fillPath(path, bg_grad)

            # Gradient 1px edge stroke
            border_grad = QLinearGradient(0.0, rect.top(), 0.0, rect.bottom())
            if self._mode == PillMode.POLISHING or (self._mode == PillMode.RECORDING and self._command_mode):
                if is_light:
                    border_grad.setColorAt(0.0, QColor(124, 58, 237, 175))
                    border_grad.setColorAt(1.0, QColor(99, 102, 241, 90))
                else:
                    border_grad.setColorAt(0.0, QColor(167, 139, 250, 175))
                    border_grad.setColorAt(1.0, QColor(99, 102, 241, 80))
            elif self._mode in (PillMode.TRANSCRIBING, PillMode.WARMING):
                if is_light:
                    border_grad.setColorAt(0.0, QColor(13, 148, 136, 165))
                    border_grad.setColorAt(1.0, QColor(99, 102, 241, 80))
                else:
                    border_grad.setColorAt(0.0, QColor(45, 212, 191, 165))
                    border_grad.setColorAt(1.0, QColor(167, 139, 250, 75))
            elif self._mode == PillMode.RECORDING:
                if is_light:
                    border_grad.setColorAt(0.0, QColor(24, 24, 27, 48))
                    border_grad.setColorAt(1.0, QColor(24, 24, 27, 28))
                else:
                    border_grad.setColorAt(0.0, QColor(255, 255, 255, 68))
                    border_grad.setColorAt(1.0, QColor(255, 255, 255, 18))
            else:
                if is_light:
                    border_grad.setColorAt(0.0, QColor(24, 24, 27, 42))
                    border_grad.setColorAt(1.0, QColor(24, 24, 27, 24))
                else:
                    border_grad.setColorAt(0.0, QColor(255, 255, 255, 48))
                    border_grad.setColorAt(1.0, QColor(255, 255, 255, 14))
            painter.setPen(QPen(border_grad, 1.0))
            painter.drawPath(path)

            if self._mode == PillMode.RECORDING:
                self._paint_recording(painter)
            elif self._mode in (PillMode.TRANSCRIBING, PillMode.POLISHING):
                self._paint_processing(painter)
            elif self._mode == PillMode.DOWNLOADING:
                self._paint_downloading(painter)
            elif self._mode == PillMode.WARMING:
                self._paint_warming(painter)
            elif self._mode == PillMode.NOTICE:
                self._paint_notice(painter)
            elif self._mode == PillMode.MEETING:
                self._paint_meeting(painter)
        finally:
            painter.restore()


    def _paint_meeting(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        total = max(0, int(self._meeting_elapsed_sec))
        mins, secs = divmod(total, 60)
        hrs, mins = divmod(mins, 60)
        ts = f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"

        pulse = 0.55 + 0.45 * math.sin(self._phase * 0.30)
        dot_color = QColor(239, 68, 68, int(round(255 * pulse)))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(dot_color)
        painter.drawEllipse(QRectF(14.0, (PILL_HEIGHT - 8.0) / 2.0, 8.0, 8.0))

        painter.setPen(QColor(24, 24, 27) if is_light else QColor(248, 250, 252))
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(28.0, 0.0, COMPACT_WIDTH - 36.0, float(PILL_HEIGHT)),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            f"Rec {ts}",
        )

    def _paint_idle_bar(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        t = 1.0 - (1.0 - self._hover_progress) ** 3
        r = 1.0 - (1.0 - self._right_expand_progress) ** 3
        if t < 0.05:
            # Thin ambient resting bar centered inside the bottom hitbox
            bx = (self.width() - IDLE_BAR_WIDTH) / 2.0
            by = self.height() - IDLE_BAR_HEIGHT - 1.5
            rect = QRectF(bx, by, IDLE_BAR_WIDTH, IDLE_BAR_HEIGHT)
            radius = rect.height() / 2.0
            path = QPainterPath()
            path.addRoundedRect(rect, radius, radius)
            if is_light:
                painter.fillPath(path, QColor(248, 249, 252, 232))
                painter.setPen(QPen(QColor(24, 24, 27, 52), 0.9))
            else:
                painter.fillPath(path, QColor(16, 19, 26, 205))
                painter.setPen(QPen(QColor(255, 255, 255, 62), 0.9))
            painter.drawPath(path)

            # Subtle center accent pill dot
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(
                QColor(82, 82, 91, 175) if is_light else QColor(148, 163, 184, 150)
            )
            painter.drawRoundedRect(QRectF(rect.center().x() - 7.0, rect.center().y() - 1.0, 14.0, 2.0), 1.0, 1.0)
            return

        # Expanded dual-button bar: [mic] + (◉) in resting hover, expanding to [mic] + [◉ | ^] on right hover
        content_alpha = int(255 * max(0.0, min(1.0, (t - 0.15) / 0.85)))
        h = float(self.height())
        w = float(self.width())
        # Nearly invisible hit-test bridge across the full expanded rect so Windows
        # layered hit-testing never drops hover in the 4px transparent gap between capsules.
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(QColor(0, 0, 0, 1))
        painter.drawRect(QRectF(0.0, 0.0, w, h))
        gap = 4.0
        base_w = IDLE_HITBOX_WIDTH + (HOVER_WIDTH - IDLE_HITBOX_WIDTH) * t
        left_w = min(47.0, max(24.0, (base_w - gap) * 0.57))
        left_rect = QRectF(0.75, 0.75, left_w, h - 1.5)
        right_x = left_rect.right() + gap
        right_w = max(22.0, w - right_x - 0.75)
        right_rect = QRectF(right_x, 0.75, right_w, h - 1.5)

        if is_light:
            cap_base = QColor(255, 255, 255, int(235 + 15 * t))
            cap_hover = QColor(238, 238, 243, 245)
            cap_border = QColor(24, 24, 27, int(42 * t + 18))
            fg_bright = QColor(24, 24, 27, max(40, content_alpha))
            circle_hover = QColor(24, 24, 27, 26)
        else:
            cap_base = QColor(22, 22, 26, int(230 + 20 * t))
            cap_hover = QColor(48, 48, 54, 245)
            cap_border = QColor(255, 255, 255, int(44 * t + 14))
            fg_bright = QColor(248, 250, 252, max(40, content_alpha))
            circle_hover = QColor(255, 255, 255, 42)

        # Left capsule (Dictate microphone)
        left_path = QPainterPath()
        left_path.addRoundedRect(left_rect, left_rect.height() / 2.0, left_rect.height() / 2.0)
        painter.fillPath(
            left_path,
            cap_hover if self._idle_hover_zone == "mic" else cap_base,
        )
        painter.setPen(QPen(cap_border, 1.0))
        painter.drawPath(left_path)

        # Right capsule (Notetaker circle at rest; expands rightward to reveal menu chevron on hover)
        right_path = QPainterPath()
        right_path.addRoundedRect(right_rect, right_rect.height() / 2.0, right_rect.height() / 2.0)
        painter.fillPath(right_path, cap_base)

        nt_cx = right_rect.left() + min(16.0, right_w / 2.0)
        cy = h / 2.0
        if content_alpha > 0 and self._idle_hover_zone in ("notetaker", "menu"):
            painter.save()
            try:
                painter.setClipPath(right_path)
                painter.setPen(Qt.PenStyle.NoPen)
                painter.setBrush(circle_hover)
                if self._idle_hover_zone == "notetaker":
                    painter.drawEllipse(QPointF(nt_cx, cy), 13.0, 13.0)
                elif self._idle_hover_zone == "menu" and r > 0.35:
                    painter.drawEllipse(QPointF(right_rect.right() - 16.0, cy), 13.0, 13.0)
            finally:
                painter.restore()

        painter.setPen(QPen(cap_border, 1.0))
        painter.drawPath(right_path)

        if content_alpha <= 0:
            return

        # Mic icon inside left capsule
        mx = left_rect.center().x()
        my = h / 2.0
        painter.setPen(QPen(fg_bright, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawRoundedRect(QRectF(mx - 2.3, my - 6.0, 4.6, 7.6), 2.3, 2.3)
        painter.drawArc(QRectF(mx - 4.7, my - 3.0, 9.4, 7.4), 190 * 16, 160 * 16)
        painter.drawLine(QPointF(mx, my + 4.5), QPointF(mx, my + 6.7))
        painter.drawLine(QPointF(mx - 2.2, my + 6.7), QPointF(mx + 2.2, my + 6.7))

        # Concentric Notetaker record glyph inside right circle
        painter.setPen(QPen(fg_bright, 1.45))
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.drawEllipse(QPointF(nt_cx, my), 6.0, 6.0)
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(fg_bright)
        painter.drawEllipse(QPointF(nt_cx, my), 2.7, 2.7)

        # Up-chevron fades/slides in only while hovering the right button (r > 0.25)
        chevron_alpha = int(255 * max(0.0, min(1.0, (r - 0.25) / 0.75)) * (content_alpha / 255.0))
        if chevron_alpha > 0 and right_w >= 46.0:
            ch_color = QColor(82, 82, 91, chevron_alpha) if is_light else QColor(212, 212, 216, chevron_alpha)
            ch_cx = right_rect.right() - 16.0
            painter.setPen(
                QPen(ch_color, 1.45, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap, Qt.PenJoinStyle.RoundJoin)
            )
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawPolyline([QPointF(ch_cx - 3.6, my + 1.6), QPointF(ch_cx, my - 2.0), QPointF(ch_cx + 3.6, my + 1.6)])

    def _paint_preview(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        text_advance = self._preview_metrics.horizontalAdvance(self._preview_text)
        capsule_w = min(self.width() - 1.5, max(float(COMPACT_WIDTH), float(text_advance + 22)))
        pill_center = self._pill_offset_x + COMPACT_WIDTH / 2.0
        capsule_x = pill_center - capsule_w / 2.0
        capsule_x = max(0.75, min(float(self.width()) - capsule_w - 0.75, capsule_x))

        rect = QRectF(capsule_x, 0.75, capsule_w, PREVIEW_HEIGHT - 1.5)
        radius = rect.height() / 2.0

        path = QPainterPath()
        path.addRoundedRect(rect, radius, radius)
        if is_light:
            painter.fillPath(path, QColor(252, 252, 254, 236))
            painter.setPen(QPen(QColor(24, 24, 27, 36), 1.0))
        else:
            painter.fillPath(path, QColor(14, 16, 21, 185))
            painter.setPen(QPen(QColor(255, 255, 255, 36), 1.0))
        painter.drawPath(path)

        text_rect = QRectF(rect.x() + 10.0, rect.y(), rect.width() - 20.0, rect.height())
        elided = self._elided_preview_text(int(text_rect.width()))
        painter.setPen(
            QColor(24, 24, 27, 240) if is_light else QColor(229, 231, 235, 235)
        )
        painter.setFont(self._font_preview)
        painter.drawText(
            text_rect,
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine,
            elided,
        )

    def _paint_recording(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        # Left interactive cancel ('×') button
        btn_rect = QRectF(6.0, 6.0, 20.0, 20.0)
        painter.setPen(Qt.PenStyle.NoPen)
        if is_light:
            cancel_bg = QColor(239, 68, 68, 42) if self._cancel_hovered else QColor(24, 24, 27, 14)
            x_color = QColor(220, 38, 38) if self._cancel_hovered else QColor(82, 82, 91, 220)
        else:
            cancel_bg = QColor(239, 68, 68, 70) if self._cancel_hovered else QColor(255, 255, 255, 16)
            x_color = QColor(252, 165, 165) if self._cancel_hovered else QColor(156, 163, 175, 220)
        painter.setBrush(cancel_bg)
        painter.drawEllipse(btn_rect)

        painter.setPen(QPen(x_color, 1.4, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        painter.drawLine(QPointF(13.0, 13.0), QPointF(19.0, 19.0))
        painter.drawLine(QPointF(19.0, 13.0), QPointF(13.0, 19.0))

        # 9 crisp waveform bars (violet accent in command mode, dark/silver in dictation)
        bar_w = 2.4
        gap = 3.0
        start_x = 32.0
        max_h = 19.0
        center_y = PILL_HEIGHT / 2.0

        painter.setPen(Qt.PenStyle.NoPen)
        if is_light:
            bar_color = QColor(124, 58, 237, 235) if self._command_mode else QColor(24, 24, 27, 225)
        else:
            bar_color = QColor(196, 181, 253, 245) if self._command_mode else QColor(245, 246, 250, 242)
        painter.setBrush(bar_color)
        for i, val in enumerate(self._bars):
            h = max(3.0, val * max_h)
            x = start_x + i * (bar_w + gap)
            y = center_y - h / 2.0
            painter.drawRoundedRect(QRectF(x, y, bar_w, h), 1.2, 1.2)

        # Pulsing active dot + compact timer on the right
        pulse = 0.55 + 0.45 * math.sin(self._phase * 0.28)
        dot_rgb = (124, 58, 237) if (self._command_mode and is_light) else (
            (167, 139, 250) if self._command_mode else (239, 68, 68)
        )
        painter.setBrush(QColor(dot_rgb[0], dot_rgb[1], dot_rgb[2], int(255 * pulse)))
        painter.drawEllipse(QRectF(83.5, 13.0, 6.0, 6.0))

        total = int(self._elapsed_sec)
        mins, secs = divmod(total, 60)
        painter.setPen(QColor(82, 82, 91, 230) if is_light else QColor(156, 163, 175, 225))
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(92.0, 0.0, 35.0, float(PILL_HEIGHT)),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignRight,
            f"{mins}:{secs:02d}",
        )

    def _paint_processing(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        is_polish = self._mode == PillMode.POLISHING
        if is_light:
            accent = QColor(124, 58, 237) if is_polish else QColor(2, 132, 199)
            text_color = QColor(24, 24, 27)
        else:
            accent = QColor(167, 139, 250) if is_polish else QColor(56, 189, 248)
            text_color = QColor(243, 244, 246)
        label = self._processing_label if is_polish else tr("pill.transcribing", self._lang)

        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(3):
            alpha = int(95 + 160 * (0.5 + 0.5 * math.sin(self._phase * 1.15 - i * 0.9)))
            c = QColor(accent)
            c.setAlpha(alpha)
            painter.setBrush(c)
            painter.drawEllipse(QRectF(14 + i * 8, 13.5, 5, 5))

        painter.setPen(text_color)
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(44, 0, COMPACT_WIDTH - 52, PILL_HEIGHT),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
            label,
        )

    def _paint_downloading(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        w = float(self.width())
        h = float(PILL_HEIGHT)

        # Clip progress bar inside the rounded pill body
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(1.0, 1.0, w - 2.0, h - 2.0), (h - 2.0) / 2.0, (h - 2.0) / 2.0)
        painter.save()
        painter.setClipPath(clip_path)

        # Track + fill bar along bottom edge
        bar_h = 3.0
        bar_y = h - bar_h - 1.0
        track_color = QColor(24, 24, 27, 24) if is_light else QColor(255, 255, 255, 22)
        painter.fillRect(QRectF(0.0, bar_y, w, bar_h), track_color)

        fill_grad = QLinearGradient(0.0, 0.0, w, 0.0)
        if is_light:
            fill_grad.setColorAt(0.0, QColor(13, 148, 136))
            fill_grad.setColorAt(1.0, QColor(124, 58, 237))
        else:
            fill_grad.setColorAt(0.0, QColor(45, 212, 191))
            fill_grad.setColorAt(1.0, QColor(167, 139, 250))

        if self._download_percent >= 0:
            fill_w = w * (self._download_percent / 100.0)
            painter.fillRect(QRectF(0.0, bar_y, fill_w, bar_h), fill_grad)
        else:
            # Smooth indeterminate sliding bar
            seg_w = w * 0.34
            pos = ((math.sin(self._phase * 0.7) + 1.0) / 2.0) * (w - seg_w)
            painter.fillRect(QRectF(pos, bar_y, seg_w, bar_h), fill_grad)
        painter.restore()

        display = (
            f"↓ {self._download_label} · {self._download_percent}%"
            if self._download_percent >= 0
            else f"↓ {self._download_label}..."
        )
        text_color = QColor(24, 24, 27) if is_light else QColor(243, 244, 246)
        painter.setPen(text_color)
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(12.0, 0.0, w - 24.0, h - 2.0),
            Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextSingleLine,
            display,
        )

    def _paint_warming(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        w = float(self.width())
        h = float(PILL_HEIGHT)

        # Soft animated shimmer bar along bottom edge inside rounded clip
        clip_path = QPainterPath()
        clip_path.addRoundedRect(QRectF(1.0, 1.0, w - 2.0, h - 2.0), (h - 2.0) / 2.0, (h - 2.0) / 2.0)
        painter.save()
        try:
            painter.setClipPath(clip_path)
            bar_h = 2.5
            bar_y = h - bar_h - 1.0
            track_color = QColor(24, 24, 27, 20) if is_light else QColor(255, 255, 255, 18)
            painter.fillRect(QRectF(0.0, bar_y, w, bar_h), track_color)
            fill_grad = QLinearGradient(0.0, 0.0, w, 0.0)
            if is_light:
                fill_grad.setColorAt(0.0, QColor(13, 148, 136))
                fill_grad.setColorAt(1.0, QColor(99, 102, 241))
            else:
                fill_grad.setColorAt(0.0, QColor(45, 212, 191))
                fill_grad.setColorAt(1.0, QColor(167, 139, 250))
            seg_w = w * 0.36
            pos = ((math.sin(self._phase * 0.65) + 1.0) / 2.0) * (w - seg_w)
            painter.fillRect(QRectF(pos, bar_y, seg_w, bar_h), fill_grad)
        finally:
            painter.restore()

        dot_color = QColor(13, 148, 136) if is_light else QColor(45, 212, 191)
        painter.setPen(Qt.PenStyle.NoPen)
        for i in range(3):
            alpha = int(90 + 165 * (0.5 + 0.5 * math.sin(self._phase * 1.1 - i * 0.85)))
            c = QColor(dot_color)
            c.setAlpha(alpha)
            painter.setBrush(c)
            painter.drawEllipse(QRectF(13.0 + i * 7.0, 13.5, 4.5, 4.5))

        text_color = QColor(24, 24, 27) if is_light else QColor(243, 244, 246)
        painter.setPen(text_color)
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(36.0, 0.0, w - 46.0, h - 2.0),
            Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft | Qt.TextFlag.TextSingleLine,
            self._warming_text,
        )

    def _paint_notice(self, painter: QPainter) -> None:
        is_light = self._resolved_theme == "light"
        if is_light:
            color = QColor(220, 38, 38) if self._notice_is_error else QColor(5, 150, 105)
        else:
            color = QColor(248, 113, 113) if self._notice_is_error else QColor(167, 243, 208)
        painter.setPen(color)
        painter.setFont(self._font_label)
        painter.drawText(
            QRectF(12, 0, self.width() - 24, PILL_HEIGHT),
            Qt.AlignmentFlag.AlignCenter,
            self._notice_text,
        )
