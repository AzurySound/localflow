"""Usage Insights page with custom QPainter gauges, bars, heatmap, and accent selector."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date, timedelta

from PySide6.QtCore import QPointF, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPainterPath, QPen
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from localflow.i18n import (
    DEFAULT_LANGUAGE,
    LanguageCode,
    get_months,
    get_weekdays,
    normalize_language,
    plural_streak_days,
    tr,
)
from localflow.insights import CategoryStat, DailyActivity, UsageInsights, compute_usage_insights
from localflow.storage import TranscriptionEntry
from localflow.ui.theme import ResolvedTheme


@dataclass(frozen=True, slots=True)
class InsightsAccentPalette:
    key: str
    label_en: str
    label_ru: str
    swatch: str
    gauge_dark: str
    gauge_light: str
    heatmap_dark: tuple[str, str, str, str]
    heatmap_light: tuple[str, str, str, str]
    bars_dark: tuple[str, str, str, str, str]
    bars_light: tuple[str, str, str, str, str]


# Curated saturated accent palettes — max heatmap level always uses the rich key accent color
# (never washed-out near-white).
INSIGHTS_ACCENTS: dict[str, InsightsAccentPalette] = {
    "teal": InsightsAccentPalette(
        key="teal",
        label_en="Teal",
        label_ru="Бирюзовый",
        swatch="#14b8a6",
        gauge_dark="#14b8a6",
        gauge_light="#0d9488",
        heatmap_dark=("#134e4a", "#0f766e", "#0d9488", "#14b8a6"),
        heatmap_light=("#99f6e4", "#2dd4bf", "#0d9488", "#0f766e"),
        bars_dark=("#0f766e", "#0d9488", "#14b8a6", "#2dd4bf", "#0e7490"),
        bars_light=("#0f766e", "#0d9488", "#14b8a6", "#0891b2", "#115e59"),
    ),
    "indigo": InsightsAccentPalette(
        key="indigo",
        label_en="Indigo",
        label_ru="Индиго",
        swatch="#6366f1",
        gauge_dark="#6366f1",
        gauge_light="#4f46e5",
        heatmap_dark=("#312e81", "#3730a3", "#4f46e5", "#6366f1"),
        heatmap_light=("#c7d2fe", "#818cf8", "#4f46e5", "#3730a3"),
        bars_dark=("#3730a3", "#4338ca", "#4f46e5", "#6366f1", "#4f46e5"),
        bars_light=("#312e81", "#3730a3", "#4338ca", "#4f46e5", "#6366f1"),
    ),
    "violet": InsightsAccentPalette(
        key="violet",
        label_en="Violet",
        label_ru="Фиолетовый",
        swatch="#8b5cf6",
        gauge_dark="#8b5cf6",
        gauge_light="#7c3aed",
        heatmap_dark=("#4c1d95", "#5b21b6", "#7c3aed", "#8b5cf6"),
        heatmap_light=("#ddd6fe", "#a78bfa", "#7c3aed", "#5b21b6"),
        bars_dark=("#5b21b6", "#6d28d9", "#7c3aed", "#8b5cf6", "#9333ea"),
        bars_light=("#4c1d95", "#5b21b6", "#6d28d9", "#7c3aed", "#8b5cf6"),
    ),
    "emerald": InsightsAccentPalette(
        key="emerald",
        label_en="Emerald",
        label_ru="Изумрудный",
        swatch="#10b981",
        gauge_dark="#10b981",
        gauge_light="#059669",
        heatmap_dark=("#064e3b", "#047857", "#059669", "#10b981"),
        heatmap_light=("#a7f3d0", "#34d399", "#059669", "#047857"),
        bars_dark=("#047857", "#059669", "#10b981", "#16a34a", "#0f766e"),
        bars_light=("#065f46", "#047857", "#059669", "#10b981", "#15803d"),
    ),
    "amber": InsightsAccentPalette(
        key="amber",
        label_en="Amber",
        label_ru="Янтарный",
        swatch="#f59e0b",
        gauge_dark="#f59e0b",
        gauge_light="#d97706",
        heatmap_dark=("#78350f", "#b45309", "#d97706", "#f59e0b"),
        heatmap_light=("#fde68a", "#fbbf24", "#d97706", "#b45309"),
        bars_dark=("#b45309", "#c2410c", "#d97706", "#f59e0b", "#ea580c"),
        bars_light=("#92400e", "#b45309", "#d97706", "#c2410c", "#a16207"),
    ),
    "rose": InsightsAccentPalette(
        key="rose",
        label_en="Rose",
        label_ru="Розовый",
        swatch="#f43f5e",
        gauge_dark="#f43f5e",
        gauge_light="#e11d48",
        heatmap_dark=("#881337", "#be123c", "#e11d48", "#f43f5e"),
        heatmap_light=("#fecdd3", "#fb7185", "#e11d48", "#be123c"),
        bars_dark=("#9f1239", "#be123c", "#e11d48", "#f43f5e", "#db2777"),
        bars_light=("#881337", "#9f1239", "#be123c", "#e11d48", "#db2777"),
    ),
}
INSIGHTS_ACCENT_ORDER: tuple[str, ...] = ("teal", "indigo", "violet", "emerald", "amber", "rose")

_HEATMAP_EMPTY_DARK = QColor("#2a2a30")
_HEATMAP_FUTURE_DARK = QColor("#202025")
_HEATMAP_EMPTY_LIGHT = QColor("#e4e4ea")
_HEATMAP_FUTURE_LIGHT = QColor("#efeff4")


def get_accent_palette(key: str | None) -> InsightsAccentPalette:
    return INSIGHTS_ACCENTS.get((key or "teal").lower(), INSIGHTS_ACCENTS["teal"])


def _contrast_text_for(bg: QColor) -> QColor:
    lum = 0.299 * bg.red() + 0.587 * bg.green() + 0.114 * bg.blue()
    return QColor("#111113") if lum > 165 else QColor("#fafafa")


class _ArcGaugeWidget(QWidget):
    """Semi-circular accent-colored WPM speed gauge."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._wpm = 0
        self._top_percent = 100
        self._theme: ResolvedTheme = "dark"
        self._accent: str = "teal"
        self._lang: LanguageCode = DEFAULT_LANGUAGE
        self.setFixedHeight(86)
        self.setMinimumWidth(144)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def set_accent(self, accent: str) -> None:
        self._accent = get_accent_palette(accent).key
        self.update()

    def set_language(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self.update()

    def set_metrics(self, wpm: int, top_percent: int) -> None:
        self._wpm = max(0, wpm)
        self._top_percent = max(1, min(100, top_percent))
        self.update()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_light = self._theme == "light"
        pal = get_accent_palette(self._accent)

        stroke = 8.0
        diam = min(self.width() - stroke * 2 - 16.0, 96.0)
        diam = max(70.0, diam)
        x = (self.width() - diam) / 2.0
        y = 6.0
        arc_rect = QRectF(x, y, diam, diam)

        track_color = QColor("#e4e4ea") if is_light else QColor("#323238")
        p.setPen(QPen(track_color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
        p.drawArc(arc_rect, 190 * 16, -200 * 16)

        ratio = 0.0 if self._wpm <= 0 else max(0.12, min(0.95, (100.0 - self._top_percent + 10.0) / 100.0))
        if ratio > 0.0:
            arc_color = QColor(pal.gauge_light if is_light else pal.gauge_dark)
            p.setPen(QPen(arc_color, stroke, Qt.PenStyle.SolidLine, Qt.PenCapStyle.RoundCap))
            p.drawArc(arc_rect, 190 * 16, int(-200 * ratio * 16))

        if self._wpm > 0:
            p.setPen(QColor("#63636e") if is_light else QColor("#a1a1aa"))
            p.setFont(QFont("Segoe UI", 8, QFont.Weight.Medium))
            p.drawText(QRectF(x, y + diam * 0.20, diam, 15), Qt.AlignmentFlag.AlignCenter, "Top")

            p.setPen(QColor("#111113") if is_light else QColor("#fafafa"))
            p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
            p.drawText(
                QRectF(x, y + diam * 0.38, diam, 22),
                Qt.AlignmentFlag.AlignCenter,
                f"{self._top_percent}%",
            )
        else:
            p.setPen(QColor("#71717a"))
            p.setFont(QFont("Segoe UI", 8.5, QFont.Weight.Medium))
            p.drawText(
                QRectF(x, y + diam * 0.28, diam, 20),
                Qt.AlignmentFlag.AlignCenter,
                tr("insights.no_data", self._lang),
            )


class _UsageBarsWidget(QWidget):
    """Horizontal accent-tinted percentage bars with subtle background rails."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._categories: list[CategoryStat] = []
        self._items: list[tuple[str, int, str]] = []
        self._theme: ResolvedTheme = "dark"
        self._accent: str = "teal"
        self._lang: LanguageCode = DEFAULT_LANGUAGE
        self.setMinimumHeight(186)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def set_accent(self, accent: str) -> None:
        self._accent = get_accent_palette(accent).key
        self.update()

    def set_language(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self._rebuild_items()

    def _rebuild_items(self) -> None:
        icon_map = {
            "messenger": "💬",
            "ide": "⌨",
            "docs": "📄",
            "command": "✦",
            "general": "∞",
        }
        self._items = [
            (
                icon_map.get(c.key, "●"),
                c.percent,
                f"{c.count}  {tr(f'insights.cat.{c.key}', self._lang)}",
            )
            for c in self._categories
        ]
        self.setMinimumHeight(max(146, len(self._items) * 35 + 8))
        self.update()

    def set_categories(self, categories: list[CategoryStat]) -> None:
        self._categories = list(categories)
        self._rebuild_items()

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_light = self._theme == "light"
        pal = get_accent_palette(self._accent)
        bar_hexes = pal.bars_light if is_light else pal.bars_dark
        rail_color = QColor("#ececf1") if is_light else QColor("#26262c")

        if not self._items:
            p.setPen(QColor("#71717a"))
            p.setFont(QFont("Segoe UI", 9))
            p.drawText(self.rect(), Qt.AlignmentFlag.AlignCenter, tr("insights.no_data_yet", self._lang))
            return

        row_h = 35.0
        bar_h = 22.0
        icon_w = 24.0
        bar_start_x = icon_w + 6.0
        max_bar_w = max(84.0, (self.width() - bar_start_x) * 0.48)
        min_pill_w = 38.0

        icon_font = QFont("Segoe UI Symbol", 10)
        pct_font = QFont("Segoe UI", 8.2, QFont.Weight.Bold)
        lbl_font = QFont("Segoe UI", 8, QFont.Weight.DemiBold)

        for idx, (icon, pct, right_label) in enumerate(self._items):
            y = idx * row_h + (row_h - bar_h) / 2.0

            p.setPen(QColor("#52525b") if is_light else QColor("#a1a1aa"))
            p.setFont(icon_font)
            p.drawText(QRectF(0.0, y, icon_w, bar_h), Qt.AlignmentFlag.AlignCenter, icon)

            # Subtle background track rail
            rail_rect = QRectF(bar_start_x, y, max_bar_w, bar_h)
            rail_path = QPainterPath()
            rail_path.addRoundedRect(rail_rect, 6.0, 6.0)
            p.fillPath(rail_path, rail_color)

            # Active bar fill
            frac = max(0.0, min(1.0, pct / 100.0))
            bar_w = min_pill_w if pct <= 0 else max(min_pill_w + 6.0, max_bar_w * frac)
            color = QColor(bar_hexes[min(idx, len(bar_hexes) - 1)]) if pct > 0 else rail_color
            bar_rect = QRectF(bar_start_x, y, bar_w, bar_h)

            bar_path = QPainterPath()
            bar_path.addRoundedRect(bar_rect, 6.0, 6.0)
            p.fillPath(bar_path, color)

            text_color = _contrast_text_for(color) if pct > 0 else (QColor("#52525b") if is_light else QColor("#a1a1aa"))
            p.setPen(text_color)
            p.setFont(pct_font)
            p.drawText(bar_rect, Qt.AlignmentFlag.AlignCenter, f"{pct}%")

            # Right label aligned consistently past the track rail
            label_x = bar_start_x + max_bar_w + 12.0
            label_w = max(20.0, self.width() - label_x)
            lbl_color = (
                (QColor("#27272a") if pct > 0 else QColor("#71717a"))
                if is_light
                else (QColor("#e4e4e7") if pct > 0 else QColor("#8a8a93"))
            )
            p.setPen(lbl_color)
            p.setFont(lbl_font)
            elided = p.fontMetrics().elidedText(right_label, Qt.TextElideMode.ElideRight, int(label_w))
            p.drawText(
                QRectF(label_x, y, label_w, bar_h),
                Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft,
                elided,
            )


class _ActivityHeatmapWidget(QWidget):
    """7xN daily activity heatmap using saturated accent ramps and hover highlights."""

    WEEKS = 18

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._daily: dict[date, DailyActivity] = {}
        self._end_date: date = date.today()
        self._week_offset: int = 0
        self._cell_rects: list[tuple[QRectF, date]] = []
        self._hover_day: date | None = None
        self._theme: ResolvedTheme = "dark"
        self._accent: str = "teal"
        self._lang: LanguageCode = DEFAULT_LANGUAGE
        self.setMouseTracking(True)
        self.setMinimumHeight(172)

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._theme = theme
        self.update()

    def set_accent(self, accent: str) -> None:
        self._accent = get_accent_palette(accent).key
        self.update()

    def set_language(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self.update()

    def set_data(self, daily: dict[date, DailyActivity], end_date: date | None = None) -> None:
        self._daily = daily
        self._end_date = end_date or date.today()
        self.update()

    def shift_weeks(self, delta: int) -> None:
        self._week_offset = min(0, self._week_offset + delta)
        self.update()

    def _heatmap_levels(self) -> tuple[QColor, QColor, QColor, QColor]:
        pal = get_accent_palette(self._accent)
        hexes = pal.heatmap_light if self._theme == "light" else pal.heatmap_dark
        return tuple(QColor(h) for h in hexes)  # type: ignore[return-value]

    def _grid_start_sunday(self) -> date:
        anchor = self._end_date + timedelta(weeks=self._week_offset)
        sun_offset = (anchor.weekday() + 1) % 7
        current_week_sunday = anchor - timedelta(days=sun_offset)
        return current_week_sunday - timedelta(weeks=self.WEEKS - 1)

    def _color_for_words(self, words: int, max_words: int) -> QColor:
        is_light = self._theme == "light"
        levels = self._heatmap_levels()
        empty_color = _HEATMAP_EMPTY_LIGHT if is_light else _HEATMAP_EMPTY_DARK
        if words <= 0:
            return empty_color
        if max_words <= 20:
            return levels[3]
        ratio = words / float(max_words)
        if ratio >= 0.75:
            return levels[3]
        if ratio >= 0.45:
            return levels[2]
        if ratio >= 0.20:
            return levels[1]
        return levels[0]

    def leaveEvent(self, event) -> None:  # type: ignore[override]
        if self._hover_day is not None:
            self._hover_day = None
            self.update()
        super().leaveEvent(event)

    def paintEvent(self, event) -> None:  # type: ignore[override]
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        is_light = self._theme == "light"
        muted_color = QColor("#63636e") if is_light else QColor("#8a8a93")
        future_color = _HEATMAP_FUTURE_LIGHT if is_light else _HEATMAP_FUTURE_DARK
        levels = self._heatmap_levels()
        months = get_months(self._lang)
        days = get_weekdays(self._lang)

        left_margin = 30.0
        top_margin = 24.0
        bottom_margin = 26.0
        avail_w = max(120.0, self.width() - left_margin - 6.0)
        avail_h = max(90.0, self.height() - top_margin - bottom_margin)

        gap = 3.5
        cell_w = (avail_w - gap * (self.WEEKS - 1)) / self.WEEKS
        cell_h = (avail_h - gap * 6) / 7.0
        cell = max(7.0, min(14.5, cell_w, cell_h))
        step = cell + gap

        grid_w = self.WEEKS * cell + (self.WEEKS - 1) * gap
        grid_x = left_margin + max(0.0, (avail_w - grid_w) / 2.0)

        start_sun = self._grid_start_sunday()
        max_words = max((a.words for a in self._daily.values()), default=0)

        p.setPen(muted_color)
        p.setFont(QFont("Segoe UI", 8))
        month_positions: list[tuple[float, str]] = []
        last_month = -1
        for col in range(self.WEEKS):
            col_end_day = start_sun + timedelta(days=col * 7 + 6)
            if col_end_day.month != last_month:
                last_month = col_end_day.month
                mx = grid_x + col * step
                if month_positions and (mx - month_positions[-1][0]) < 34.0:
                    month_positions[-1] = (mx, months[col_end_day.month - 1])
                else:
                    month_positions.append((mx, months[col_end_day.month - 1]))

        for mx, mlabel in month_positions:
            p.drawText(
                QRectF(mx, 2.0, 40.0, 16.0),
                Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
                mlabel,
            )

        p.setFont(QFont("Segoe UI", 7.5))
        for row, label in enumerate(days):
            ry = top_margin + row * step
            p.drawText(
                QRectF(grid_x - left_margin, ry, left_margin - 5.0, cell),
                Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                label,
            )

        self._cell_rects = []
        hover_pen = QPen(QColor("#111113") if is_light else QColor("#fafafa"), 1.5)
        for col in range(self.WEEKS):
            for row in range(7):
                day = start_sun + timedelta(days=col * 7 + row)
                rect = QRectF(grid_x + col * step, top_margin + row * step, cell, cell)
                if day > self._end_date:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(future_color)
                else:
                    act = self._daily.get(day)
                    words = act.words if act else 0
                    p.setPen(hover_pen if day == self._hover_day else Qt.PenStyle.NoPen)
                    p.setBrush(self._color_for_words(words, max_words))
                    self._cell_rects.append((rect, day))
                p.drawRoundedRect(rect, 3.0, 3.0)

        # Bottom legend measured dynamically so EN & RU labels always align cleanly
        leg_y = top_margin + 7 * step + 8.0
        leg_font = QFont("Segoe UI", 8)
        p.setFont(leg_font)
        fm = p.fontMetrics()
        less_lbl = tr("insights.less", self._lang)
        more_lbl = tr("insights.more", self._lang)
        less_w = fm.horizontalAdvance(less_lbl) + 6.0
        more_w = fm.horizontalAdvance(more_lbl) + 4.0
        swatch_sz = 10.0
        swatch_gap = 4.0
        swatches_total_w = 4 * swatch_sz + 3 * swatch_gap
        total_leg_w = less_w + swatches_total_w + 6.0 + more_w
        leg_x = max(0.0, grid_x + grid_w - total_leg_w)

        p.setPen(muted_color)
        p.drawText(QRectF(leg_x, leg_y - 2.0, less_w, 15.0), Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter, less_lbl)

        swatch_x = leg_x + less_w
        p.setPen(Qt.PenStyle.NoPen)
        for idx, col_c in enumerate(levels):
            p.setBrush(col_c)
            p.drawRoundedRect(QRectF(swatch_x + idx * (swatch_sz + swatch_gap), leg_y, swatch_sz, swatch_sz), 2.5, 2.5)

        p.setPen(muted_color)
        p.drawText(
            QRectF(swatch_x + swatches_total_w + 6.0, leg_y - 2.0, more_w, 15.0),
            Qt.AlignmentFlag.AlignLeft | Qt.AlignmentFlag.AlignVCenter,
            more_lbl,
        )

    def mouseMoveEvent(self, event) -> None:  # type: ignore[override]
        pt = QPointF(event.position())
        months = get_months(self._lang)
        for rect, day in self._cell_rects:
            if rect.contains(pt):
                if self._hover_day != day:
                    self._hover_day = day
                    self.update()
                act = self._daily.get(day)
                d_str = f"{day.day} {months[day.month - 1]} {day.year}"
                if act and act.dictations > 0:
                    tip = tr(
                        "insights.tooltip_active",
                        self._lang,
                        date=d_str,
                        dictations=act.dictations,
                        words=act.words,
                    )
                else:
                    tip = tr("insights.tooltip_empty", self._lang, date=d_str)
                QToolTip.showText(event.globalPosition().toPoint(), tip, self)
                return
        if self._hover_day is not None:
            self._hover_day = None
            self.update()
        QToolTip.hideText()
        super().mouseMoveEvent(event)


class InsightsPage(QWidget):
    """Usage Insights page with aligned KPI cards, usage bars, heatmap, and accent picker."""

    accent_changed = Signal(str)

    def __init__(self, parent: QWidget | None = None, *, accent: str = "teal") -> None:
        super().__init__(parent)
        self._insights: UsageInsights | None = None
        self._resolved_theme: ResolvedTheme = "dark"
        self._accent: str = get_accent_palette(accent).key
        self._lang: LanguageCode = DEFAULT_LANGUAGE
        self._accent_btns: dict[str, QPushButton] = {}

        outer = QVBoxLayout(self)
        outer.setContentsMargins(24, 20, 24, 18)
        outer.setSpacing(12)

        # Header row: title left, compact circular accent selector right
        hdr_row = QHBoxLayout()
        hdr_row.setContentsMargins(0, 0, 0, 0)
        hdr_row.setSpacing(6)
        self._title_lbl = QLabel(tr("insights.title", self._lang))
        self._title_lbl.setObjectName("pageTitle")
        hdr_row.addWidget(self._title_lbl)
        hdr_row.addStretch()

        for key in INSIGHTS_ACCENT_ORDER:
            btn = QPushButton()
            btn.setFixedSize(16, 16)
            btn.setCheckable(True)
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            btn.clicked.connect(lambda _checked=False, k=key: self._on_accent_clicked(k))
            self._accent_btns[key] = btn
            hdr_row.addWidget(btn)
        outer.addLayout(hdr_row)

        div = QFrame()
        div.setObjectName("divider")
        outer.addWidget(div)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        self._usage_view = self._build_usage_view()
        scroll.setWidget(self._usage_view)
        outer.addWidget(scroll, stretch=1)
        self.set_theme("dark")
        self.set_accent(self._accent, emit_signal=False)
        self.set_language(DEFAULT_LANGUAGE)

    @property
    def accent(self) -> str:
        return self._accent

    def _on_accent_clicked(self, key: str) -> None:
        self.set_accent(key, emit_signal=True)

    def set_accent(self, accent: str, *, emit_signal: bool = False) -> None:
        new_key = get_accent_palette(accent).key
        changed = new_key != self._accent
        self._accent = new_key
        self._update_accent_buttons()
        self._apply_accent_styles()
        self._wpm_gauge.set_accent(new_key)
        self._usage_bars.set_accent(new_key)
        self._heatmap.set_accent(new_key)
        if emit_signal and changed:
            self.accent_changed.emit(new_key)

    def _update_accent_buttons(self) -> None:
        is_light = self._resolved_theme == "light"
        ring_color = "#18181b" if is_light else "#fafafa"
        for key, btn in self._accent_btns.items():
            pal = INSIGHTS_ACCENTS[key]
            active = key == self._accent
            btn.setChecked(active)
            border = f"2px solid {ring_color}" if active else "1px solid transparent"
            btn.setStyleSheet(
                f"QPushButton {{ background-color: {pal.swatch}; border: {border}; "
                "border-radius: 8px; padding: 0px; }}"
                f"QPushButton:hover {{ border: 2px solid {ring_color}; }}"
            )
            name = pal.label_ru if self._lang == "ru" else pal.label_en
            btn.setToolTip(tr("insights.accent_tooltip", self._lang, name=name))

    def _apply_accent_styles(self) -> None:
        is_light = self._resolved_theme == "light"
        pal = get_accent_palette(self._accent)
        c = QColor(pal.gauge_light if is_light else pal.gauge_dark)
        bg_rgba = f"rgba({c.red()}, {c.green()}, {c.blue()}, {30 if is_light else 38})"
        bd_rgba = f"rgba({c.red()}, {c.green()}, {c.blue()}, {95 if is_light else 115})"
        fg_hex = pal.gauge_light if is_light else pal.swatch
        self._time_saved_badge.setStyleSheet(
            f"background-color:{bg_rgba}; color:{fg_hex}; "
            f"border:1px solid {bd_rgba}; border-radius:8px; padding:5px 10px; "
            "font-size:8.5pt; font-weight:700;"
        )

    def set_language(self, lang: str) -> None:
        self._lang = normalize_language(lang)
        self._title_lbl.setText(tr("insights.title", self._lang))
        self._wpm_sub.setText(tr("insights.wpm_hdr", self._lang))
        self._fixes_sub.setText(tr("insights.ai_fixes_hdr", self._lang))
        self._words_sub.setText(tr("insights.total_words_hdr", self._lang))
        self._desk_lbl.setText(tr("insights.desktop", self._lang))
        self._usage_title.setText(tr("insights.usage_title", self._lang))
        self._prev_btn.setToolTip(tr("insights.prev_period", self._lang))
        self._next_btn.setToolTip(tr("insights.next_period", self._lang))
        self._update_accent_buttons()
        self._wpm_gauge.set_language(self._lang)
        self._usage_bars.set_language(self._lang)
        self._heatmap.set_language(self._lang)
        self._render_metrics()

    def set_theme(self, theme: ResolvedTheme) -> None:
        self._resolved_theme = theme
        from localflow.ui.theme import get_theme_tokens

        t = get_theme_tokens(theme)
        strong = t["text_strong"]
        body = t["text_secondary"]
        desk = t["text"]

        kpi_css = f"color:{strong}; font-size:21pt; font-weight:700;"
        self._wpm_val.setStyleSheet(kpi_css)
        self._fixes_val.setStyleSheet(kpi_css)
        self._total_words_val.setStyleSheet(kpi_css)

        sub_css = f"color:{body}; font-size:9pt;"
        self._words_corrected_lbl.setStyleSheet(sub_css)
        self._dict_fixes_lbl.setStyleSheet(sub_css)
        self._desk_lbl.setStyleSheet(f"color:{desk}; font-weight:600; font-size:9pt;")

        card_title_css = f"color:{strong}; font-size:13pt; font-weight:700;"
        self._usage_title.setStyleSheet(card_title_css)
        self._streak_title.setStyleSheet(card_title_css)

        self._update_accent_buttons()
        self._apply_accent_styles()
        self._wpm_gauge.set_theme(theme)
        self._usage_bars.set_theme(theme)
        self._heatmap.set_theme(theme)

    def _make_card(self) -> QFrame:
        card = QFrame()
        card.setObjectName("sectionCard")
        return card

    def _build_usage_view(self) -> QWidget:
        w = QWidget()
        root = QVBoxLayout(w)
        root.setContentsMargins(0, 6, 4, 6)
        root.setSpacing(14)

        # Top row: 3 aligned KPI cards
        top_row = QHBoxLayout()
        top_row.setSpacing(14)

        # Card 1: WPM + Semi-circle Gauge
        wpm_card = self._make_card()
        wpm_card.setMinimumHeight(156)
        wpm_l = QVBoxLayout(wpm_card)
        wpm_l.setContentsMargins(18, 16, 18, 12)
        wpm_l.setSpacing(4)
        self._wpm_val = QLabel("0")
        wpm_l.addWidget(self._wpm_val)
        self._wpm_sub = QLabel(tr("insights.wpm_hdr", self._lang))
        self._wpm_sub.setObjectName("sectionHeader")
        wpm_l.addWidget(self._wpm_sub)
        self._wpm_gauge = _ArcGaugeWidget()
        wpm_l.addWidget(self._wpm_gauge, stretch=1)
        top_row.addWidget(wpm_card, stretch=2)

        # Card 2: Fixes made by LocalFlow
        fixes_card = self._make_card()
        fixes_card.setMinimumHeight(156)
        fixes_l = QVBoxLayout(fixes_card)
        fixes_l.setContentsMargins(18, 16, 18, 14)
        fixes_l.setSpacing(4)
        self._fixes_val = QLabel("0")
        fixes_l.addWidget(self._fixes_val)
        self._fixes_sub = QLabel(tr("insights.ai_fixes_hdr", self._lang))
        self._fixes_sub.setObjectName("sectionHeader")
        fixes_l.addWidget(self._fixes_sub)

        fixes_l.addSpacing(4)
        f_div = QFrame()
        f_div.setObjectName("divider")
        fixes_l.addWidget(f_div)
        fixes_l.addSpacing(6)

        self._words_corrected_lbl = QLabel(tr("insights.words_corrected", self._lang, count=0))
        fixes_l.addWidget(self._words_corrected_lbl)

        self._dict_fixes_lbl = QLabel(tr("insights.dict_fixes", self._lang, count=0))
        fixes_l.addWidget(self._dict_fixes_lbl)
        fixes_l.addStretch()
        top_row.addWidget(fixes_card, stretch=2)

        # Card 3: Total Words Dictated
        words_card = self._make_card()
        words_card.setMinimumHeight(156)
        words_l = QVBoxLayout(words_card)
        words_l.setContentsMargins(18, 16, 18, 14)
        words_l.setSpacing(4)
        self._total_words_val = QLabel("0")
        words_l.addWidget(self._total_words_val)
        self._words_sub = QLabel(tr("insights.total_words_hdr", self._lang))
        self._words_sub.setObjectName("sectionHeader")
        words_l.addWidget(self._words_sub)

        words_l.addSpacing(4)
        w_div = QFrame()
        w_div.setObjectName("divider")
        words_l.addWidget(w_div)
        words_l.addSpacing(6)

        foot_row = QHBoxLayout()
        left_foot = QVBoxLayout()
        left_foot.setSpacing(2)
        self._desk_lbl = QLabel(tr("insights.desktop", self._lang))
        left_foot.addWidget(self._desk_lbl)
        self._desktop_sub_lbl = QLabel(tr("insights.desktop_sub", self._lang, count=0, mins=0.0))
        self._desktop_sub_lbl.setObjectName("mutedMeta")
        left_foot.addWidget(self._desktop_sub_lbl)
        foot_row.addLayout(left_foot)
        foot_row.addStretch()

        self._time_saved_badge = QLabel(tr("insights.time_saved_min", self._lang, mins=0.0))
        foot_row.addWidget(self._time_saved_badge, alignment=Qt.AlignmentFlag.AlignVCenter)
        words_l.addLayout(foot_row)
        words_l.addStretch()
        top_row.addWidget(words_card, stretch=3)

        root.addLayout(top_row)

        # Bottom row: Desktop Usage + Streak Heatmap
        bottom_row = QHBoxLayout()
        bottom_row.setSpacing(14)

        usage_card = self._make_card()
        usage_l = QVBoxLayout(usage_card)
        usage_l.setContentsMargins(18, 16, 18, 14)
        usage_l.setSpacing(10)

        u_hdr = QHBoxLayout()
        self._usage_title = QLabel(tr("insights.usage_title", self._lang))
        u_hdr.addWidget(self._usage_title)
        u_hdr.addStretch()
        self._apps_used_lbl = QLabel(tr("insights.apps_count", self._lang, count=0))
        self._apps_used_lbl.setObjectName("sectionHeader")
        u_hdr.addWidget(self._apps_used_lbl)
        usage_l.addLayout(u_hdr)

        self._usage_bars = _UsageBarsWidget()
        usage_l.addWidget(self._usage_bars, stretch=1)
        bottom_row.addWidget(usage_card, stretch=1)

        streak_card = self._make_card()
        streak_l = QVBoxLayout(streak_card)
        streak_l.setContentsMargins(18, 16, 18, 14)
        streak_l.setSpacing(8)

        s_hdr = QHBoxLayout()
        self._streak_title = QLabel(plural_streak_days(0, self._lang))
        s_hdr.addWidget(self._streak_title)
        s_hdr.addStretch()
        self._longest_streak_lbl = QLabel(tr("insights.best_streak", self._lang, days=0))
        self._longest_streak_lbl.setObjectName("sectionHeader")
        s_hdr.addWidget(self._longest_streak_lbl)
        s_hdr.addSpacing(6)

        self._prev_btn = QPushButton("‹")
        self._prev_btn.setObjectName("ghostBtn")
        self._prev_btn.setFixedSize(22, 22)
        self._prev_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._prev_btn.setToolTip(tr("insights.prev_period", self._lang))
        self._prev_btn.clicked.connect(lambda: self._heatmap.shift_weeks(-4))
        self._next_btn = QPushButton("›")
        self._next_btn.setObjectName("ghostBtn")
        self._next_btn.setFixedSize(22, 22)
        self._next_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._next_btn.setToolTip(tr("insights.next_period", self._lang))
        self._next_btn.clicked.connect(lambda: self._heatmap.shift_weeks(4))
        s_hdr.addWidget(self._prev_btn)
        s_hdr.addWidget(self._next_btn)
        streak_l.addLayout(s_hdr)

        self._heatmap = _ActivityHeatmapWidget()
        streak_l.addWidget(self._heatmap, stretch=1)
        bottom_row.addWidget(streak_card, stretch=1)

        root.addLayout(bottom_row, stretch=1)
        return w

    def _render_metrics(self) -> None:
        ins = self._insights
        if ins is None:
            self._words_corrected_lbl.setText(tr("insights.words_corrected", self._lang, count=0))
            self._dict_fixes_lbl.setText(tr("insights.dict_fixes", self._lang, count=0))
            self._desktop_sub_lbl.setText(tr("insights.desktop_sub", self._lang, count=0, mins=0.0))
            self._time_saved_badge.setText(tr("insights.time_saved_min", self._lang, mins=0.0))
            self._apps_used_lbl.setText(tr("insights.apps_count", self._lang, count=0))
            self._streak_title.setText(plural_streak_days(0, self._lang))
            self._longest_streak_lbl.setText(tr("insights.best_streak", self._lang, days=0))
            return

        self._wpm_val.setText(str(ins.wpm))
        self._wpm_gauge.set_metrics(ins.wpm, ins.top_percent)

        self._fixes_val.setText(str(ins.total_fixes))
        self._words_corrected_lbl.setText(
            tr("insights.words_corrected", self._lang, count=ins.words_corrected)
        )
        self._dict_fixes_lbl.setText(
            tr("insights.dict_fixes", self._lang, count=ins.dictionary_fixes)
        )

        self._total_words_val.setText(f"{ins.total_words:,}".replace(",", " "))
        total_min = ins.total_duration_sec / 60.0
        self._desktop_sub_lbl.setText(
            tr("insights.desktop_sub", self._lang, count=ins.total_dictations, mins=total_min)
        )
        if ins.time_saved_min >= 1.0:
            self._time_saved_badge.setText(
                tr("insights.time_saved_min", self._lang, mins=ins.time_saved_min)
            )
        else:
            saved_sec = int(round(ins.time_saved_min * 60.0))
            self._time_saved_badge.setText(
                tr("insights.time_saved_sec", self._lang, secs=saved_sec)
            )

        self._apps_used_lbl.setText(
            tr("insights.apps_count", self._lang, count=ins.unique_apps_count)
        )
        self._usage_bars.set_categories(ins.categories)

        self._streak_title.setText(plural_streak_days(ins.current_streak_days, self._lang))
        self._longest_streak_lbl.setText(
            tr("insights.best_streak", self._lang, days=ins.longest_streak_days)
        )

    def refresh(self, entries: list[TranscriptionEntry], *, today: date | None = None) -> UsageInsights:
        ins = compute_usage_insights(entries, today=today, lang=self._lang)
        self._insights = ins
        self._render_metrics()
        self._heatmap.set_data(ins.daily_activity, end_date=today)
        return ins
