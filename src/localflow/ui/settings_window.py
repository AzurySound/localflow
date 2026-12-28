"""Wispr Flow-inspired dark monochrome Hub window (History + Settings) for LocalFlow."""

from __future__ import annotations

import threading
from pathlib import Path

from PySide6.QtCore import QRectF, QSize, Qt, Signal
from PySide6.QtGui import QColor, QIcon, QKeySequence, QPainter, QPixmap, QShortcut
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QSizePolicy,
    QStackedWidget,
    QVBoxLayout,
    QWidget,
)

from localflow import __version__
from localflow.audio.recorder import list_input_devices
from localflow.audio.sound_fx import play_cue
from localflow.config import (
    AppConfig,
    apply_performance_profile,
    get_default_llm_prompt,
    is_builtin_llm_prompt,
    save_config,
)
from localflow.hardware import format_hardware_summary
from localflow.i18n import (
    DEFAULT_LANGUAGE,
    LanguageCode,
    normalize_language,
    tr,
)
from localflow.llm.downloader import download_embedded_llm_model
from localflow.llm.model_catalog import (
    get_model_spec,
)
from localflow.notetaker.storage import MeetingStorage
from localflow.storage import HistoryStorage
from localflow.styles import (
    DEFAULT_CATEGORY_STYLES,
    format_app_style_overrides,
    get_style_choice_items,
    parse_app_style_overrides,
)
from localflow.ui.hub_widgets import _FlowLogoGlyph
from localflow.ui.icons import render_icon
from localflow.ui.insights_page import InsightsPage
from localflow.ui.notetaker_page import NotetakerPage
from localflow.ui.pages import _HistoryTabMixin, _SettingsTabMixin, _VocabStyleTabsMixin
from localflow.ui.theme import (
    ResolvedTheme,
    build_hub_stylesheet,
    get_theme_choice_items,
    get_theme_tokens,
    resolve_theme,
)
from localflow.ui.widgets import CheckmarkProxyStyle, DropdownCombo, FramelessWindowHelper

STYLE_CATEGORY_ROWS: tuple[tuple[str, str], ...] = (
    ("messenger", "style.cat.messenger"),
    ("ai_chat", "style.cat.ai_chat"),
    ("browser", "style.cat.browser"),
    ("ide_terminal", "style.cat.ide_terminal"),
    ("mail_docs", "style.cat.mail_docs"),
)


def get_profile_items(lang: str | None = None) -> list[tuple[str, str]]:
    return [
        (tr("profile.light_gpu.long", lang), "light_gpu"),
        (tr("profile.quality.long", lang), "quality"),
        (tr("profile.zero_vram.long", lang), "zero_vram"),
        (tr("profile.custom.long", lang), "custom"),
    ]


PROFILE_ITEMS = get_profile_items(DEFAULT_LANGUAGE)

PROFILE_BADGE_MAP = {
    "light_gpu": "LIGHT GPU",
    "quality": "QUALITY",
    "zero_vram": "0 VRAM",
    "custom": "CUSTOM",
}

__all__ = [
    "PROFILE_BADGE_MAP",
    "PROFILE_ITEMS",
    "SettingsWindow",
    "WISPR_STYLESHEET",
    "download_embedded_llm_model",
    "get_profile_items",
    "list_input_devices",
    "play_cue",
    "save_config",
]

WISPR_STYLESHEET = build_hub_stylesheet("dark")


def _build_window_icon() -> QIcon:
    pix = QPixmap(64, 64)
    pix.fill(Qt.GlobalColor.transparent)
    p = QPainter(pix)
    p.setRenderHint(QPainter.RenderHint.Antialiasing)
    p.setPen(Qt.PenStyle.NoPen)
    p.setBrush(QColor("#181a22"))
    p.drawRoundedRect(4, 4, 56, 56, 14, 14)
    p.setBrush(QColor("#fafafa"))
    heights = (16, 30, 22, 34, 14)
    for i, h in enumerate(heights):
        x = 13.0 + i * 8.4
        y = (64.0 - h) / 2.0
        p.drawRoundedRect(QRectF(x, y, 4.4, float(h)), 2.2, 2.2)
    p.end()
    return QIcon(pix)


_DropdownCombo = DropdownCombo



class SettingsWindow(_HistoryTabMixin, _VocabStyleTabsMixin, _SettingsTabMixin, QWidget):
    """Wispr Flow-styled Hub window with left sidebar, History + Inspector, and Settings cards."""

    config_saved = Signal(AppConfig)
    reset_pill_position_requested = Signal()
    theme_preview_requested = Signal(str)
    language_preview_requested = Signal(str)
    history_retention_changed = Signal(AppConfig)
    llm_download_progress_changed = Signal(str, int)  # label, percent (-1 indeterminate)
    llm_download_ended = Signal()
    asr_retry_requested = Signal()
    insights_accent_changed = Signal(str)
    _hw_detected = Signal(object)
    _models_loaded = Signal(list)
    _models_failed = Signal(str)
    _download_progress = Signal(object)
    _download_finished = Signal(str, bool)  # model_id, also_switch_whisper
    _download_failed = Signal(str)
    _rerun_finished = Signal(int, object)  # entry_id, PolishResult
    _rerun_failed = Signal(int, str)  # entry_id, error

    def __init__(
        self,
        config: AppConfig,
        storage: HistoryStorage,
        meeting_storage: MeetingStorage | None = None,
    ) -> None:
        super().__init__()
        self._config = config
        self._storage = storage
        self._meeting_storage = meeting_storage or MeetingStorage()
        self._lang: LanguageCode = normalize_language(config.language)
        self._resolved_theme: ResolvedTheme = resolve_theme(config.theme)
        self._i18n_texts: list[tuple[QWidget, str]] = []
        self._i18n_placeholders: list[tuple[QWidget, str]] = []
        self._i18n_tooltips: list[tuple[QWidget, str]] = []
        self._cached_models: list[str] = []
        self._history_entries = []
        self._history_filter_mode = "all"  # "all" | "llm" | "raw"
        self._pending_style_instructions: dict[str, str] = dict(config.style_custom_instructions)
        self._editing_style_key: str = "messenger_alive"
        self._download_cancel_event: threading.Event | None = None
        self._download_active = False
        self._dirty = False
        self._hw_profile = None
        self._mic_test_stream = None
        self._mic_test_timer = None
        self._mic_test_level = 0.0
        self._asr_live_kind = "loading"
        self._asr_live_label = ""
        self._asr_live_error = ""
        self._destroyed = False
        self.destroyed.connect(lambda: setattr(self, "_destroyed", True))
        self._download_label_short = ""
        self._active_dl_dest: Path | None = None
        self._check_style = CheckmarkProxyStyle(self._resolved_theme)
        self._nav_items: list[tuple[QPushButton, str]] = []
        self._hw_detected.connect(self._on_hardware_detected)
        self._models_loaded.connect(self._on_models_loaded)
        self._models_failed.connect(self._on_models_failed)
        self._download_progress.connect(self._on_download_progress)
        self._download_finished.connect(self._on_download_finished)
        self._download_failed.connect(self._on_download_failed)
        self._rerun_finished.connect(self._on_rerun_cleanup_finished)
        self._rerun_failed.connect(self._on_rerun_cleanup_failed)

        self.setWindowTitle(tr("window.title", self._lang))
        self.setWindowIcon(_build_window_icon())
        self.resize(980, 660)
        self.setMinimumSize(680, 380)

        outer_root = QVBoxLayout(self)
        outer_root.setContentsMargins(0, 0, 0, 0)
        outer_root.setSpacing(0)

        self._shell = QFrame()
        self._shell.setObjectName("appShell")
        outer_root.addWidget(self._shell)

        shell_vbox = QVBoxLayout(self._shell)
        shell_vbox.setContentsMargins(0, 0, 0, 0)
        shell_vbox.setSpacing(0)

        # Embedded frameless window title bar matching MeetingSideWindow
        self._topbar = QFrame()
        self._topbar.setObjectName("topTitleBar")
        self._topbar.setFixedHeight(38)
        top_lay = QHBoxLayout(self._topbar)
        top_lay.setContentsMargins(16, 6, 10, 0)
        top_lay.setSpacing(8)

        self._logo_glyph = _FlowLogoGlyph()
        top_lay.addWidget(self._logo_glyph)
        brand_title = QLabel("LocalFlow")
        brand_title.setObjectName("brandTitle")
        top_lay.addWidget(brand_title)
        version_badge = QLabel(f"v{__version__}")
        version_badge.setObjectName("windowVersionBadge")
        top_lay.addWidget(version_badge)
        top_lay.addStretch(1)

        self._min_btn = QPushButton()
        self._min_btn.setObjectName("windowChromeBtn")
        self._min_btn.setFixedSize(28, 28)
        self._min_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._min_btn.clicked.connect(self.showMinimized)

        self._max_btn = QPushButton()
        self._max_btn.setObjectName("windowChromeBtn")
        self._max_btn.setFixedSize(28, 28)
        self._max_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._max_btn.clicked.connect(self._toggle_maximize)

        self._close_btn = QPushButton()
        self._close_btn.setObjectName("windowCloseBtn")
        self._close_btn.setFixedSize(28, 28)
        self._close_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._close_btn.clicked.connect(self.close)

        top_lay.addWidget(self._min_btn)
        top_lay.addWidget(self._max_btn)
        top_lay.addWidget(self._close_btn)
        shell_vbox.addWidget(self._topbar)

        body_wrap = QWidget()
        root = QHBoxLayout(body_wrap)
        root.setContentsMargins(10, 6, 10, 10)
        root.setSpacing(10)

        self._sidebar = self._build_sidebar()
        root.addWidget(self._sidebar)

        # Elevated rounded main workspace canvas (Wispr Flow style)
        canvas = QFrame()
        canvas.setObjectName("contentCanvas")
        canvas_layout = QVBoxLayout(canvas)
        canvas_layout.setContentsMargins(0, 0, 0, 0)
        canvas_layout.setSpacing(0)

        self._tabs = QStackedWidget()
        self._history_tab = self._build_history_tab()
        self._notetaker_tab = NotetakerPage(
            self._meeting_storage,
            lang=self._lang,
            theme=self._resolved_theme,
        )
        self._insights_tab = InsightsPage(accent=self._config.insights_accent)
        self._insights_tab.accent_changed.connect(self._on_insights_accent_selected)
        self._vocab_tab = self._build_vocab_tab()
        self._style_tab = self._build_style_tab()
        self._settings_tab = self._build_settings_tab()
        self._tabs.addWidget(self._history_tab)
        self._tabs.addWidget(self._notetaker_tab)
        self._tabs.addWidget(self._insights_tab)
        self._tabs.addWidget(self._vocab_tab)
        self._tabs.addWidget(self._style_tab)
        self._tabs.addWidget(self._settings_tab)
        self._tabs.currentChanged.connect(self._sync_sidebar_for_stack_index)
        canvas_layout.addWidget(self._tabs, stretch=1)

        self._config_footer = self._build_config_footer()
        self._config_footer.setVisible(False)
        canvas_layout.addWidget(self._config_footer)

        root.addWidget(canvas, stretch=1)
        shell_vbox.addWidget(body_wrap, stretch=1)

        self._frameless_helper = FramelessWindowHelper(
            self,
            self._shell,
            titlebar_height=42,
            on_maximized_changed=self._on_maximized_changed,
        )
        self.apply_theme(self._config.theme)
        self.apply_language(self._config.language)
        self._install_checkbox_styles()
        self._wire_dirty_tracking()

        save_sc = QShortcut(QKeySequence("Ctrl+S"), self)
        save_sc.activated.connect(self._save_clicked)

    def _bind_text(self, widget: QWidget, key: str) -> None:
        self._i18n_texts.append((widget, key))

    def _bind_placeholder(self, widget: QWidget, key: str) -> None:
        self._i18n_placeholders.append((widget, key))

    def _bind_tooltip(self, widget: QWidget, key: str) -> None:
        self._i18n_tooltips.append((widget, key))

    def _add_form_row(self, form: QFormLayout, label_key: str, field) -> QLabel:
        lbl = QLabel(tr(label_key, self._lang))
        self._bind_text(lbl, label_key)
        form.addRow(lbl, field)
        return lbl

    @staticmethod
    def _repopulate_data_combo(combo: QComboBox, items: list[tuple[str, str]] | tuple[tuple[str, str], ...]) -> None:
        current = combo.currentData()
        combo.blockSignals(True)
        combo.clear()
        for label, key in items:
            combo.addItem(label, key)
        idx = combo.findData(current)
        if idx >= 0:
            combo.setCurrentIndex(idx)
        combo.blockSignals(False)

    def _install_checkbox_styles(self) -> None:
        for cb in self.findChildren(QCheckBox):
            cb.setStyle(self._check_style)

    def _toggle_maximize(self) -> None:
        if self.isMaximized():
            self.showNormal()
        else:
            self.showMaximized()
        self._frameless_helper.sync_maximized_state()

    def _on_maximized_changed(self, is_max: bool) -> None:
        t = get_theme_tokens(self._resolved_theme)
        self._max_btn.setIcon(render_icon("restore" if is_max else "maximize", t["text_secondary"], 14))

    def _refresh_chrome_and_nav_icons(self) -> None:
        t = get_theme_tokens(self._resolved_theme)
        chrome_color = t["text_secondary"]
        self._min_btn.setIcon(render_icon("minimize", chrome_color, 14))
        self._max_btn.setIcon(
            render_icon("restore" if self.isMaximized() else "maximize", chrome_color, 14)
        )
        self._close_btn.setIcon(render_icon("close", chrome_color, 14))
        for btn, icon_name in self._nav_items:
            col = t["nav_active_fg"] if btn.isChecked() else t["nav_fg"]
            btn.setIcon(render_icon(icon_name, col, 16))

    def hideEvent(self, event) -> None:  # type: ignore[override]
        self._stop_mic_test()
        super().hideEvent(event)

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._frameless_helper.sync_maximized_state()

    def apply_theme(self, theme_mode: str | None = None) -> ResolvedTheme:
        resolved = resolve_theme(theme_mode if theme_mode is not None else self._config.theme)
        self._resolved_theme = resolved
        self._check_style.set_theme(resolved)
        self.setStyleSheet(build_hub_stylesheet(resolved))
        self._logo_glyph.set_theme(resolved)
        self._notetaker_tab.set_theme(resolved)
        self._insights_tab.set_theme(resolved)
        self._update_status_card(self._config)
        self._refresh_chrome_and_nav_icons()
        for combo in self.findChildren(_DropdownCombo):
            combo.update()
        self._install_checkbox_styles()
        return resolved

    def apply_language(self, lang: str | None = None) -> LanguageCode:
        new_lang = normalize_language(lang if lang is not None else self._config.language)
        prev_lang = self._lang
        self._lang = new_lang
        self.setWindowTitle(tr("window.title", new_lang))

        for widget, key in self._i18n_texts:
            widget.setText(tr(key, new_lang))  # type: ignore[attr-defined]
        for widget, key in self._i18n_placeholders:
            widget.setPlaceholderText(tr(key, new_lang))  # type: ignore[attr-defined]
        for widget, key in self._i18n_tooltips:
            widget.setToolTip(tr(key, new_lang))

        # Repopulate localized dropdowns preserving selected data values
        self._repopulate_data_combo(self._profile_combo, get_profile_items(new_lang))
        self._repopulate_data_combo(
            self._asr_backend_combo,
            [
                (tr("settings.asr_backend_whisper", new_lang), "whisper"),
                (tr("settings.asr_backend_tinyasr", new_lang), "tinyasr"),
            ],
        )
        self._refresh_tinyasr_pack_items()
        self._repopulate_data_combo(
            self._hotkey_mode_combo,
            [
                (tr("settings.hotkey_mode_capslock", new_lang), "double_capslock"),
                (tr("settings.hotkey_mode_ralt", new_lang), "hold_ralt"),
            ],
        )
        self._advanced_toggle_btn.setText(
            tr("settings.advanced_hide" if self._advanced_toggle_btn.isChecked() else "settings.advanced_show", new_lang)
        )
        self._style_advanced_toggle_btn.setText(
            tr("style.advanced_hide" if self._style_advanced_toggle_btn.isChecked() else "style.advanced_show", new_lang)
        )
        self._mic_test_btn.setText(
            tr("settings.mic_test_stop" if getattr(self, "_mic_test_stream", None) is not None else "settings.mic_test_start", new_lang)
        )
        if self._hw_profile is not None:
            self._hw_banner_lbl.setText(format_hardware_summary(self._hw_profile, new_lang))
        else:
            self._hw_banner_lbl.setText(tr("settings.hw_detecting", new_lang))
        self._repopulate_data_combo(
            self._llm_backend_combo,
            [
                (tr("settings.llm_backend_embedded", new_lang), "embedded"),
                (tr("settings.llm_backend_ollama", new_lang), "ollama"),
            ],
        )
        self._repopulate_data_combo(self._theme_combo, get_theme_choice_items(new_lang))
        self._repopulate_data_combo(
            self._auto_delete_unit_combo,
            self._get_auto_delete_unit_items(new_lang),
        )

        style_items = get_style_choice_items(new_lang)
        for combo in self._cat_style_combos.values():
            self._repopulate_data_combo(combo, style_items)
        self._repopulate_data_combo(
            self._edit_style_combo,
            [(lbl, key) for lbl, key in style_items if key != "raw"],
        )

        # Update spinbox suffixes & dynamic lists
        self._double_tap_spin.setSuffix(tr("settings.ms_suffix", new_lang))
        self._silence_auto_stop_spin.setSuffix(tr("settings.sec_suffix", new_lang))

        selected_mic = self._mic_combo.currentData()
        self._populate_mics(select_data=selected_mic)
        self._refresh_embedded_model_items()

        # Swap default LLM prompt / style instruction if not customized by user
        if prev_lang != new_lang and is_builtin_llm_prompt(self._prompt_edit.toPlainText()):
            self._prompt_edit.setPlainText(get_default_llm_prompt(new_lang))
        if self._editing_style_key not in self._pending_style_instructions:
            self._load_style_instruction_editor(self._editing_style_key)

        self._notetaker_tab.retranslate(new_lang)
        self._insights_tab.set_language(new_lang)
        self._update_status_card(self._config)
        self._update_history_stats_label()
        if self._history_entries:
            self._apply_history_filter(self._history_search.text())
        else:
            self._inspector_title.setText(tr("history.inspector_title", new_lang))
            self._inspector_meta.setText(tr("history.inspector_empty_meta", new_lang))
            self._delete_selected_btn.setText(tr("history.delete", new_lang))
        return new_lang

    # ------------------------------------------------------------------
    # Left Navigation Sidebar (Wispr Flow Hub aesthetic)
    # ------------------------------------------------------------------
    def _build_sidebar(self) -> QFrame:
        sb = QFrame()
        sb.setObjectName("sidebar")
        sb.setFixedWidth(212)
        layout = QVBoxLayout(sb)
        layout.setContentsMargins(6, 4, 6, 6)
        layout.setSpacing(4)

        # Navigation buttons
        self._nav_group = QButtonGroup(self)
        self._nav_group.setExclusive(True)

        self._nav_history = self._make_nav_button(tr("nav.history", self._lang), checked=True, icon_name="history")
        self._nav_notetaker = self._make_nav_button(tr("nav.notetaker", self._lang), icon_name="notetaker")
        self._nav_insights = self._make_nav_button(tr("nav.insights", self._lang), icon_name="insights")
        self._nav_vocab = self._make_nav_button(tr("nav.vocab", self._lang), icon_name="dictionary")
        self._nav_style = self._make_nav_button(tr("nav.style", self._lang), icon_name="style")
        self._nav_settings = self._make_nav_button(tr("nav.settings", self._lang), icon_name="settings")
        self._bind_text(self._nav_history, "nav.history")
        self._bind_text(self._nav_notetaker, "nav.notetaker")
        self._bind_text(self._nav_insights, "nav.insights")
        self._bind_text(self._nav_vocab, "nav.vocab")
        self._bind_text(self._nav_style, "nav.style")
        self._bind_text(self._nav_settings, "nav.settings")

        self._nav_history.clicked.connect(lambda: self._navigate_to("history"))
        self._nav_notetaker.clicked.connect(lambda: self._navigate_to("notetaker"))
        self._nav_insights.clicked.connect(lambda: self._navigate_to("insights"))
        self._nav_vocab.clicked.connect(lambda: self._navigate_to("vocab"))
        self._nav_style.clicked.connect(lambda: self._navigate_to("style"))
        self._nav_settings.clicked.connect(lambda: self._navigate_to("settings"))

        for btn in (
            self._nav_history,
            self._nav_notetaker,
            self._nav_insights,
            self._nav_vocab,
            self._nav_style,
            self._nav_settings,
        ):
            self._nav_group.addButton(btn)
            layout.addWidget(btn)

        layout.addStretch()

        # Block 1: Active Profile card
        self._profile_status_card = QFrame()
        self._profile_status_card.setObjectName("statusCard")
        sc_layout = QVBoxLayout(self._profile_status_card)
        sc_layout.setContentsMargins(12, 10, 12, 10)
        sc_layout.setSpacing(5)

        sc_hdr_row = QHBoxLayout()
        sc_hdr_row.setContentsMargins(0, 0, 0, 2)
        sc_title = QLabel(tr("sidebar.profile_hdr", self._lang))
        sc_title.setObjectName("sectionHeader")
        self._bind_text(sc_title, "sidebar.profile_hdr")
        sc_hdr_row.addWidget(sc_title)
        sc_hdr_row.addStretch()
        self._brand_badge = QLabel(PROFILE_BADGE_MAP.get(self._config.performance_profile, "LOCAL"))
        self._brand_badge.setObjectName("brandBadge")
        sc_hdr_row.addWidget(self._brand_badge)
        sc_layout.addLayout(sc_hdr_row)

        self._status_asr_lbl = QLabel("")
        self._status_asr_lbl.setObjectName("statusItem")
        sc_layout.addWidget(self._status_asr_lbl)

        self._status_llm_lbl = QLabel("")
        self._status_llm_lbl.setObjectName("statusItem")
        sc_layout.addWidget(self._status_llm_lbl)
        layout.addWidget(self._profile_status_card)

        layout.addSpacing(4)

        # Block 2: Hotkeys card (all shortcuts)
        self._hotkeys_card = QFrame()
        self._hotkeys_card.setObjectName("statusCard")
        hk_layout = QVBoxLayout(self._hotkeys_card)
        hk_layout.setContentsMargins(12, 10, 12, 10)
        hk_layout.setSpacing(4)

        hk_title = QLabel(tr("sidebar.hotkeys_hdr", self._lang))
        hk_title.setObjectName("sectionHeader")
        self._bind_text(hk_title, "sidebar.hotkeys_hdr")
        hk_layout.addWidget(hk_title)

        for shortcut_key in (
            "sidebar.hk_start",
            "sidebar.hk_stop",
            "sidebar.hk_cancel",
            "sidebar.hk_command",
        ):
            lbl = QLabel(tr(shortcut_key, self._lang))
            lbl.setObjectName("mutedMeta")
            self._bind_text(lbl, shortcut_key)
            hk_layout.addWidget(lbl)

        layout.addWidget(self._hotkeys_card)
        return sb

    def _make_nav_button(
        self,
        text: str,
        *,
        checked: bool = False,
        icon_name: str = "history",
    ) -> QPushButton:
        btn = QPushButton(text)
        btn.setObjectName("navBtn")
        btn.setCheckable(True)
        btn.setChecked(checked)
        btn.setIconSize(QSize(16, 16))
        btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._nav_items.append((btn, icon_name))
        return btn

    def _navigate_to(self, target: str) -> None:
        if target == "history":
            self._tabs.setCurrentWidget(self._history_tab)
        elif target == "notetaker":
            self._notetaker_tab.refresh_meetings()
            self._tabs.setCurrentWidget(self._notetaker_tab)
        elif target == "insights":
            self.refresh_insights()
            self._tabs.setCurrentWidget(self._insights_tab)
        elif target == "vocab":
            self._tabs.setCurrentWidget(self._vocab_tab)
        elif target == "style":
            self._tabs.setCurrentWidget(self._style_tab)
        else:
            self._tabs.setCurrentWidget(self._settings_tab)

    @property
    def notetaker_tab(self) -> NotetakerPage:
        return self._notetaker_tab

    def show_notetaker(self) -> None:
        self._navigate_to("notetaker")
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def show_history(self) -> None:
        self.refresh_history()
        self._navigate_to("history")
        self.showNormal()
        self.raise_()
        self.activateWindow()

    def show_settings(self) -> None:
        self._navigate_to("settings")
        self.show_and_focus()

    def _sync_sidebar_for_stack_index(self, index: int) -> None:
        w = self._tabs.widget(index)
        if w is self._history_tab:
            self._nav_history.setChecked(True)
        elif w is self._notetaker_tab:
            self._nav_notetaker.setChecked(True)
        elif w is self._insights_tab:
            self._nav_insights.setChecked(True)
        elif w is self._vocab_tab:
            self._nav_vocab.setChecked(True)
        elif w is self._style_tab:
            self._nav_style.setChecked(True)
        else:
            self._nav_settings.setChecked(True)
        self._config_footer.setVisible(
            w in (self._vocab_tab, self._style_tab, self._settings_tab)
        )
        self._refresh_chrome_and_nav_icons()

    def _on_insights_accent_selected(self, accent: str) -> None:
        self._config = self._config.model_copy(update={"insights_accent": accent})
        self.insights_accent_changed.emit(accent)

    def refresh_insights(self) -> None:
        self._insights_tab.refresh(self._storage.list_all(include_deleted=True))

    def set_asr_live_state(self, kind: str, label: str, error: str = "") -> None:
        """Update sidebar status dot and inline ASR error/retry row with true runtime state."""
        self._asr_live_kind = kind
        self._asr_live_label = label
        self._asr_live_error = error
        self._update_status_card(self._config)
        self.set_asr_error_inline(error if kind == "error" else "")

    def _update_status_card(self, cfg: AppConfig) -> None:
        is_light = self._resolved_theme == "light"
        if self._asr_live_kind == "ready":
            asr_dot = "#059669" if is_light else "#10b981"
        elif self._asr_live_kind == "error":
            asr_dot = "#dc2626" if is_light else "#ef4444"
        else:
            asr_dot = "#d97706" if is_light else "#f59e0b"

        llm_dot = "#7c3aed" if is_light else "#a78bfa"
        self._brand_badge.setText(PROFILE_BADGE_MAP.get(cfg.performance_profile, "LOCAL"))

        model_name = (
            self._asr_live_label
            or (f"tinyasr-{cfg.tinyasr_model}" if cfg.asr_backend == "tinyasr" else cfg.whisper_model)
        )
        if self._asr_live_kind == "error":
            asr_txt = tr("settings.sidebar_asr_error", self._lang, model=model_name)
        elif self._asr_live_kind == "loading":
            asr_txt = tr("settings.sidebar_asr_loading", self._lang, model=model_name)
        else:
            asr_txt = tr("sidebar.asr_status", self._lang, model=model_name)
        self._status_asr_lbl.setText(f"<span style='color:{asr_dot};'>●</span>  {asr_txt}")
        self._status_asr_lbl.setToolTip(self._asr_live_error if self._asr_live_kind == "error" else "")
        if cfg.llm_enabled:
            if cfg.llm_backend == "embedded":
                spec = get_model_spec(cfg.embedded_llm_model_id)
                llm_label = spec.id if spec is not None else cfg.embedded_llm_model_id
                self._status_llm_lbl.setText(
                    f"<span style='color:{llm_dot};'>●</span>  {tr('sidebar.llm_local', self._lang, model=llm_label)}"
                )
            else:
                self._status_llm_lbl.setText(
                    f"<span style='color:{llm_dot};'>●</span>  {tr('sidebar.llm_ollama', self._lang, model=cfg.ollama_model)}"
                )
        else:
            self._status_llm_lbl.setText(
                f"<span style='color:#71717a;'>○</span>  {tr('sidebar.llm_off', self._lang)}"
            )

    # ------------------------------------------------------------------
    # History Page (Main List + Right Detail Inspector like Wispr Flow)
    # ------------------------------------------------------------------

    # ------------------------------------------------------------------
    # Shared Configuration Page Helpers & Pinned Save Footer
    # ------------------------------------------------------------------
    def _configure_fluid_combo(self, combo: QComboBox, *, min_chars: int = 8) -> None:
        combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        combo.setSizeAdjustPolicy(QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon)
        combo.setMinimumContentsLength(min_chars)
        combo.setMinimumWidth(0)
        combo.setCursor(Qt.CursorShape.PointingHandCursor)

    @staticmethod
    def _set_combo_text(combo: QComboBox, text: str) -> None:
        val = (text or "").strip()
        if not val:
            return
        idx = combo.findText(val)
        if idx < 0:
            combo.addItem(val)
            idx = combo.count() - 1
        combo.setCurrentIndex(idx)

    def _make_section_card(self, title_key: str) -> tuple[QFrame, QFormLayout]:
        card = QFrame()
        card.setObjectName("sectionCard")
        card.setMinimumWidth(0)
        vbox = QVBoxLayout(card)
        vbox.setContentsMargins(16, 14, 16, 14)
        vbox.setSpacing(10)

        hdr = QLabel(tr(title_key, self._lang))
        hdr.setObjectName("sectionHeader")
        self._bind_text(hdr, title_key)
        vbox.addWidget(hdr)

        form = QFormLayout()
        form.setLabelAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        form.setFieldGrowthPolicy(QFormLayout.FieldGrowthPolicy.ExpandingFieldsGrow)
        form.setHorizontalSpacing(12)
        form.setVerticalSpacing(9)
        vbox.addLayout(form)
        return card, form

    def _make_scroll_page(
        self, title_key: str, subtitle_key: str = ""
    ) -> tuple[QWidget, QScrollArea, QVBoxLayout]:
        page = QWidget()
        outer = QVBoxLayout(page)
        outer.setContentsMargins(24, 20, 24, 12)
        outer.setSpacing(10)

        title = QLabel(tr(title_key, self._lang))
        title.setObjectName("pageTitle")
        self._bind_text(title, title_key)
        outer.addWidget(title)

        if subtitle_key:
            subtitle = QLabel(tr(subtitle_key, self._lang))
            subtitle.setObjectName("mutedMeta")
            subtitle.setWordWrap(True)
            self._bind_text(subtitle, subtitle_key)
            outer.addWidget(subtitle)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setFrameShape(QFrame.Shape.NoFrame)

        cards_container = QWidget()
        cards_container.setMinimumWidth(0)
        cards_layout = QVBoxLayout(cards_container)
        cards_layout.setContentsMargins(0, 4, 10, 8)
        cards_layout.setSpacing(12)

        scroll.setWidget(cards_container)
        outer.addWidget(scroll, stretch=1)
        return page, scroll, cards_layout

    def _build_config_footer(self) -> QFrame:
        footer = QFrame()
        footer.setObjectName("configFooter")
        vbox = QVBoxLayout(footer)
        vbox.setContentsMargins(24, 0, 24, 14)
        vbox.setSpacing(10)

        footer_div = QFrame()
        footer_div.setObjectName("divider")
        vbox.addWidget(footer_div)

        self._save_status = QLabel("")
        self._save_status.setObjectName("mutedMeta")
        self._save_btn = QPushButton(tr("settings.save_btn", self._lang))
        self._save_btn.setObjectName("primaryBtn")
        self._save_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._save_btn, "settings.save_btn")
        self._save_btn.clicked.connect(self._save_clicked)

        bottom = QHBoxLayout()
        bottom.setContentsMargins(0, 0, 0, 0)
        bottom.addWidget(self._save_status, stretch=1)
        bottom.addWidget(self._save_btn)
        vbox.addLayout(bottom)
        return footer

    # ------------------------------------------------------------------
    # Dictionary Page (Personal Vocabulary & Replacements)
    # ------------------------------------------------------------------

    def sync_from_config(self, cfg: AppConfig) -> None:
        self._syncing = True
        try:
            self._sync_from_config_inner(cfg)
        finally:
            self._syncing = False
            self._dirty = False
            if hasattr(self, "_save_status"):
                self._save_status.setText("")

    def _sync_from_config_inner(self, cfg: AppConfig) -> None:
        self._config = cfg
        self._language_combo.blockSignals(True)
        l_idx = self._language_combo.findData(normalize_language(cfg.language))
        self._language_combo.setCurrentIndex(l_idx if l_idx >= 0 else 0)
        self._language_combo.blockSignals(False)
        self.apply_language(cfg.language)

        self._profile_combo.blockSignals(True)
        idx = self._profile_combo.findData(cfg.performance_profile)
        if idx < 0:
            idx = self._profile_combo.findData("custom")
        if idx >= 0:
            self._profile_combo.setCurrentIndex(idx)
        self._profile_combo.blockSignals(False)

        mic_idx = self._mic_combo.findData(cfg.audio_device_index)
        self._mic_combo.setCurrentIndex(mic_idx if mic_idx >= 0 else 0)
        hm_idx = self._hotkey_mode_combo.findData(cfg.hotkey_mode)
        self._hotkey_mode_combo.setCurrentIndex(hm_idx if hm_idx >= 0 else 0)
        self._welcome_card.setVisible(not cfg.first_run_completed)
        self._double_tap_spin.setValue(cfg.double_tap_ms)

        self._whisper_combo.setCurrentText(cfg.whisper_model)
        self._whisper_dev_combo.setCurrentText(cfg.whisper_device)
        self._whisper_ct_combo.setCurrentText(cfg.whisper_compute_type)
        asr_b_idx = self._asr_backend_combo.findData(cfg.asr_backend)
        self._asr_backend_combo.setCurrentIndex(asr_b_idx if asr_b_idx >= 0 else 0)
        self._refresh_tinyasr_pack_items(select_id=cfg.tinyasr_model)
        self._update_asr_backend_visibility()

        self._auto_style_check.setChecked(cfg.auto_style_by_app)
        self._messenger_strip_period_check.setChecked(cfg.messenger_strip_trailing_period)
        for cat_key, combo in self._cat_style_combos.items():
            target_style = cfg.category_styles.get(cat_key, DEFAULT_CATEGORY_STYLES[cat_key])
            cidx = combo.findData(target_style)
            if cidx >= 0:
                combo.setCurrentIndex(cidx)
        self._app_overrides_edit.setPlainText(format_app_style_overrides(cfg.app_style_overrides))
        self._pending_style_instructions = dict(cfg.style_custom_instructions)
        self._load_style_instruction_editor(self._editing_style_key)
        self._update_auto_style_controls_enabled(cfg.auto_style_by_app)

        self._llm_check.setChecked(cfg.llm_enabled)
        b_idx = self._llm_backend_combo.findData(cfg.llm_backend)
        if b_idx >= 0:
            self._llm_backend_combo.setCurrentIndex(b_idx)
        self._refresh_embedded_model_items(select_id=cfg.embedded_llm_model_id)
        self._custom_gguf_edit.setText(cfg.embedded_llm_custom_path)
        self._custom_gguf_edit.setVisible(bool(cfg.embedded_llm_custom_path.strip()))
        self._update_llm_backend_visibility()

        self._ollama_url_edit.setText(cfg.ollama_url)
        self._set_combo_text(self._ollama_model_combo, cfg.ollama_model)
        self._keep_alive_combo.setCurrentText(cfg.ollama_keep_alive)
        self._prompt_edit.setPlainText(cfg.llm_system_prompt)
        self._vocab_edit.setPlainText(cfg.custom_vocabulary)

        self._restore_cb_check.setChecked(cfg.paste_restore_clipboard)
        self._sounds_check.setChecked(cfg.play_sounds)
        self._autostart_check.setChecked(cfg.autostart_enabled)
        self._timer_cmd_check.setChecked(cfg.timer_commands_enabled)
        self._atc_url_edit.setText(cfg.atc_api_url)
        self._atc_path_edit.setText(cfg.atc_launch_command)
        self._atc_url_edit.setEnabled(cfg.timer_commands_enabled)
        self._atc_path_edit.setEnabled(cfg.timer_commands_enabled)
        self._atc_browse_btn.setEnabled(cfg.timer_commands_enabled)
        self._show_idle_bar_check.setChecked(cfg.show_idle_bar)
        self._live_preview_check.setChecked(cfg.live_preview_enabled)
        self._notetaker_auto_summary_check.setChecked(cfg.notetaker_auto_summary)

        self._theme_combo.blockSignals(True)
        t_idx = self._theme_combo.findData(cfg.theme)
        self._theme_combo.setCurrentIndex(t_idx if t_idx >= 0 else 0)
        self._theme_combo.blockSignals(False)
        self._insights_tab.set_accent(cfg.insights_accent, emit_signal=False)

        self._silence_auto_stop_check.setChecked(cfg.silence_auto_stop_enabled)
        self._silence_auto_stop_spin.setValue(cfg.silence_auto_stop_sec)
        self._silence_auto_stop_spin.setEnabled(cfg.silence_auto_stop_enabled)

        self._auto_delete_check.blockSignals(True)
        self._auto_delete_spin.blockSignals(True)
        self._auto_delete_unit_combo.blockSignals(True)
        self._hard_delete_check.blockSignals(True)
        self._auto_delete_check.setChecked(cfg.history_auto_delete_enabled)
        self._auto_delete_spin.setValue(cfg.history_auto_delete_value)
        u_idx = self._auto_delete_unit_combo.findData(cfg.history_auto_delete_unit)
        self._auto_delete_unit_combo.setCurrentIndex(u_idx if u_idx >= 0 else 2)
        self._hard_delete_check.setChecked(cfg.history_hard_delete)
        self._auto_delete_check.blockSignals(False)
        self._auto_delete_spin.blockSignals(False)
        self._auto_delete_unit_combo.blockSignals(False)
        self._hard_delete_check.blockSignals(False)

        self.apply_theme(cfg.theme)

    def _save_clicked(self) -> None:
        self._flush_current_style_instruction()
        category_styles = dict(DEFAULT_CATEGORY_STYLES)
        category_styles.update(self._config.category_styles)
        for cat_key, combo in self._cat_style_combos.items():
            chosen = combo.currentData()
            if chosen:
                category_styles[cat_key] = str(chosen)

        profile = self._profile_combo.currentData() or "custom"
        base = (
            apply_performance_profile(self._config, profile)
            if profile in ("quality", "light_gpu", "zero_vram")
            else self._config
        )
        llm_backend = str(self._llm_backend_combo.currentData() or "embedded")
        embedded_model_id = str(
            self._embedded_model_combo.currentData() or self._config.embedded_llm_model_id
        )
        language = normalize_language(str(self._language_combo.currentData() or DEFAULT_LANGUAGE))
        updated = base.model_copy(
            update={
                "performance_profile": profile,
                "audio_device_index": self._mic_combo.currentData(),
                "audio_device_name": (
                    self._mic_combo.currentText().strip()
                    if self._mic_combo.currentData() is not None
                    else ""
                ),
                "hotkey_mode": str(self._hotkey_mode_combo.currentData() or "double_capslock"),
                "double_tap_ms": self._double_tap_spin.value(),
                "asr_backend": str(self._asr_backend_combo.currentData() or "whisper"),
                "tinyasr_model": str(self._tinyasr_model_combo.currentData() or "en-ru-uk"),
                "whisper_model": self._whisper_combo.currentText().strip() or "small",
                "whisper_device": self._whisper_dev_combo.currentText(),
                "whisper_compute_type": self._whisper_ct_combo.currentText(),
                "auto_style_by_app": self._auto_style_check.isChecked(),
                "messenger_strip_trailing_period": self._messenger_strip_period_check.isChecked(),
                "category_styles": category_styles,
                "app_style_overrides": parse_app_style_overrides(
                    self._app_overrides_edit.toPlainText()
                ),
                "style_custom_instructions": dict(self._pending_style_instructions),
                "llm_enabled": self._llm_check.isChecked(),
                "llm_backend": llm_backend,
                "embedded_llm_model_id": embedded_model_id,
                "embedded_llm_custom_path": self._custom_gguf_edit.text().strip(),
                "ollama_url": self._ollama_url_edit.text().strip() or "http://127.0.0.1:11434",
                "ollama_model": self._ollama_model_combo.currentText().strip() or "gemma4:e4b",
                "ollama_keep_alive": self._keep_alive_combo.currentText().strip() or "2m",
                "llm_system_prompt": self._prompt_edit.toPlainText().strip(),
                "custom_vocabulary": self._vocab_edit.toPlainText().strip(),
                "auto_space_before_paste": True,
                "paste_restore_clipboard": self._restore_cb_check.isChecked(),
                "play_sounds": self._sounds_check.isChecked(),
                "autostart_enabled": self._autostart_check.isChecked(),
                "timer_commands_enabled": self._timer_cmd_check.isChecked(),
                "atc_api_url": self._atc_url_edit.text().strip() or "http://127.0.0.1:17823",
                "atc_launch_command": self._atc_path_edit.text().strip(),
                "show_idle_bar": self._show_idle_bar_check.isChecked(),
                "live_preview_enabled": self._live_preview_check.isChecked(),
                "notetaker_auto_summary": self._notetaker_auto_summary_check.isChecked(),
                "language": language,
                "theme": str(self._theme_combo.currentData() or "system"),
                "silence_auto_stop_enabled": self._silence_auto_stop_check.isChecked(),
                "silence_auto_stop_sec": round(self._silence_auto_stop_spin.value(), 1),
                "history_auto_delete_enabled": self._auto_delete_check.isChecked(),
                "history_auto_delete_value": int(self._auto_delete_spin.value()),
                "history_auto_delete_unit": str(
                    self._auto_delete_unit_combo.currentData() or "days"
                ),
                "history_hard_delete": self._hard_delete_check.isChecked(),
            }
        )
        self._config = updated
        self._syncing = True
        try:
            self.apply_language(updated.language)
            self.apply_theme(updated.theme)
        finally:
            self._syncing = False
            self._dirty = False
        self.config_saved.emit(updated)
        self._save_status.setText(tr("settings.saved_ok", self._lang))

    def _mark_dirty(self) -> None:
        if getattr(self, "_syncing", False):
            return
        self._dirty = True
        if hasattr(self, "_save_status"):
            self._save_status.setText(tr("settings.unsaved_changes", self._lang))

    def _wire_dirty_tracking(self) -> None:
        for cb in (
            self._mic_combo,
            self._hotkey_mode_combo,
            self._profile_combo,
            self._asr_backend_combo,
            self._tinyasr_model_combo,
            self._llm_backend_combo,
            self._embedded_model_combo,
        ):
            cb.currentIndexChanged.connect(lambda *_: self._mark_dirty())
        for chk in (
            self._llm_check,
            self._silence_auto_stop_check,
            self._show_idle_bar_check,
            self._live_preview_check,
            self._sounds_check,
            self._autostart_check,
            self._restore_cb_check,
            self._notetaker_auto_summary_check,
            self._timer_cmd_check,
            self._auto_style_check,
            self._messenger_strip_period_check,
        ):
            chk.toggled.connect(lambda *_: self._mark_dirty())
        for te in (self._vocab_edit, self._app_overrides_edit, self._prompt_edit):
            te.textChanged.connect(self._mark_dirty)

    def show_and_focus(self) -> None:
        self._populate_mics()
        self._refresh_embedded_model_items(select_id=self._config.embedded_llm_model_id)
        self.refresh_history()
        self.refresh_insights()
        if self._config.llm_backend == "ollama" and not self._cached_models:
            self._refresh_ollama_models()
        self.show()
        self.raise_()
        self.activateWindow()
