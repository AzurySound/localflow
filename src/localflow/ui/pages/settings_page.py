"""Settings tab & model-management mixin for LocalFlow Hub SettingsWindow."""

from __future__ import annotations

import sys
import threading
from pathlib import Path

from PySide6.QtCore import Qt, QTimer
from PySide6.QtWidgets import (
    QApplication,
    QCheckBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)
from shiboken6 import isValid

from localflow.audio.recorder import list_input_devices
from localflow.audio.sound_fx import play_cue
from localflow.config import apply_performance_profile, get_app_data_dir, is_portable_mode, save_config
from localflow.diagnostics import build_diagnostics_summary, get_log_path
from localflow.hardware import HardwareProfile, detect_hardware, format_hardware_summary, recommend_setup
from localflow.i18n import (
    DEFAULT_LANGUAGE,
    LANGUAGE_CHOICE_ITEMS,
    tr,
)
from localflow.llm.downloader import (
    DownloadCancelledError,
    DownloadProgress,
    download_embedded_llm_model,
    get_models_disk_usage,
    is_tinyasr_downloaded,
)
from localflow.llm.model_catalog import (
    EMBEDDED_LLM_MODELS,
    RECOMMENDED_EMBEDDED_MODEL_ID,
    delete_model_file,
    get_model_badge,
    get_model_description,
    get_model_spec,
    is_llama_runtime_installed,
    is_model_downloaded,
)
from localflow.llm.ollama_polisher import OllamaPolisher
from localflow.ui.hub_widgets import _NoWheelDoubleSpinBox, _NoWheelSpinBox
from localflow.ui.theme import (
    get_theme_choice_items,
)
from localflow.ui.widgets import DropdownCombo as _DropdownCombo


def get_profile_items(lang: str | None = None) -> list[tuple[str, str]]:
    return [
        (tr("profile.light_gpu.long", lang), "light_gpu"),
        (tr("profile.quality.long", lang), "quality"),
        (tr("profile.zero_vram.long", lang), "zero_vram"),
        (tr("profile.custom.long", lang), "custom"),
    ]


class _SettingsTabMixin:
    """Mixin providing Settings tab UI, Ollama/Embedded model management, and downloads."""

    def _build_settings_tab(self) -> QWidget:
        page, self._settings_scroll, cards_layout = self._make_scroll_page(
            "settings.title",
            "settings.subtitle",
        )

        # Welcome card (shown on first run until dismissed)
        self._welcome_card, welcome_form = self._make_section_card("settings.welcome_hdr")
        self._welcome_card.setVisible(not self._config.first_run_completed)
        welcome_v = QVBoxLayout()
        welcome_v.setContentsMargins(0, 0, 0, 0)
        welcome_v.setSpacing(8)
        welcome_body = QLabel(tr("settings.welcome_body", self._lang))
        welcome_body.setWordWrap(True)
        self._bind_text(welcome_body, "settings.welcome_body")
        welcome_v.addWidget(welcome_body)
        welcome_btn_row = QHBoxLayout()
        welcome_btn_row.addStretch()
        self._welcome_dismiss_btn = QPushButton(tr("settings.welcome_dismiss", self._lang))
        self._welcome_dismiss_btn.setObjectName("primaryBtn")
        self._welcome_dismiss_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._welcome_dismiss_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._welcome_dismiss_btn, "settings.welcome_dismiss")
        self._welcome_dismiss_btn.clicked.connect(self._dismiss_welcome_card)
        welcome_btn_row.addWidget(self._welcome_dismiss_btn)
        welcome_v.addLayout(welcome_btn_row)
        welcome_form.addRow(welcome_v)
        cards_layout.addWidget(self._welcome_card)

        # Card 0: Active Download Status (visible only while Whisper or LLM is downloading)
        self._active_dl_card, active_dl_form = self._make_section_card("settings.active_dl_hdr")
        self._active_dl_card.setVisible(False)
        dl_card_v = QVBoxLayout()
        dl_card_v.setContentsMargins(0, 0, 0, 0)
        dl_card_v.setSpacing(6)

        self._active_dl_status_lbl = QLabel("")
        self._active_dl_status_lbl.setWordWrap(True)
        dl_card_v.addWidget(self._active_dl_status_lbl)

        self._active_dl_bar = QProgressBar()
        self._active_dl_bar.setRange(0, 100)
        self._active_dl_bar.setValue(0)
        self._active_dl_bar.setTextVisible(False)
        self._active_dl_bar.setFixedHeight(8)
        dl_card_v.addWidget(self._active_dl_bar)

        dl_path_row = QHBoxLayout()
        dl_path_row.setSpacing(8)
        self._active_dl_path_lbl = QLabel("")
        self._active_dl_path_lbl.setObjectName("mutedMeta")
        self._active_dl_path_lbl.setWordWrap(True)
        dl_path_row.addWidget(self._active_dl_path_lbl, stretch=1)

        self._active_dl_open_btn = QPushButton(tr("settings.open_folder", self._lang))
        self._active_dl_open_btn.setObjectName("ghostBtn")
        self._active_dl_open_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._active_dl_open_btn, "settings.open_folder")
        self._active_dl_open_btn.clicked.connect(self._open_active_download_folder)
        dl_path_row.addWidget(self._active_dl_open_btn)
        dl_card_v.addLayout(dl_path_row)

        active_dl_form.addRow(dl_card_v)
        cards_layout.addWidget(self._active_dl_card)

        # Card 1: Performance & Hardware Auto-Config (Basic)
        perf_card, perf_form = self._make_section_card("settings.perf_hdr")

        hw_row = QHBoxLayout()
        hw_row.setSpacing(8)
        self._hw_banner_lbl = QLabel(tr("settings.hw_detecting", self._lang))
        self._hw_banner_lbl.setObjectName("mutedMeta")
        self._hw_banner_lbl.setMinimumWidth(0)
        self._hw_banner_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._hw_banner_lbl.setWordWrap(True)
        hw_row.addWidget(self._hw_banner_lbl, stretch=1)

        self._auto_detect_hw_btn = QPushButton(tr("settings.hw_auto_btn", self._lang))
        self._auto_detect_hw_btn.setObjectName("secondary")
        self._auto_detect_hw_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._auto_detect_hw_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._auto_detect_hw_btn, "settings.hw_auto_btn")
        self._auto_detect_hw_btn.clicked.connect(self._apply_hardware_recommendation)
        hw_row.addWidget(self._auto_detect_hw_btn)
        perf_form.addRow(hw_row)

        self._profile_combo = _DropdownCombo()
        self._configure_fluid_combo(self._profile_combo, min_chars=12)
        for label, key in get_profile_items(self._lang):
            self._profile_combo.addItem(label, key)
        idx = self._profile_combo.findData(self._config.performance_profile)
        if idx >= 0:
            self._profile_combo.setCurrentIndex(idx)
        self._profile_combo.currentIndexChanged.connect(self._on_profile_combo_changed)
        self._add_form_row(perf_form, "settings.vram_label", self._profile_combo)

        self._asr_backend_combo = _DropdownCombo()
        self._configure_fluid_combo(self._asr_backend_combo, min_chars=12)
        self._asr_backend_combo.addItem(tr("settings.asr_backend_whisper", self._lang), "whisper")
        self._asr_backend_combo.addItem(tr("settings.asr_backend_tinyasr", self._lang), "tinyasr")
        asr_b_idx = self._asr_backend_combo.findData(self._config.asr_backend)
        if asr_b_idx >= 0:
            self._asr_backend_combo.setCurrentIndex(asr_b_idx)
        self._asr_backend_combo.currentIndexChanged.connect(self._update_asr_backend_visibility)
        self._add_form_row(perf_form, "settings.asr_engine_label", self._asr_backend_combo)

        self._tinyasr_panel = QWidget()
        self._tinyasr_panel.setMinimumWidth(0)
        tiny_panel_v = QVBoxLayout(self._tinyasr_panel)
        tiny_panel_v.setContentsMargins(0, 0, 0, 0)
        tiny_panel_v.setSpacing(6)

        self._tinyasr_model_combo = _DropdownCombo()
        self._configure_fluid_combo(self._tinyasr_model_combo, min_chars=12)
        self._refresh_tinyasr_pack_items(select_id=self._config.tinyasr_model)
        tiny_panel_v.addWidget(self._tinyasr_model_combo)

        self._tinyasr_hint = QLabel(tr("settings.tinyasr_hint", self._lang))
        self._tinyasr_hint.setObjectName("mutedMeta")
        self._tinyasr_hint.setWordWrap(True)
        self._bind_text(self._tinyasr_hint, "settings.tinyasr_hint")
        tiny_panel_v.addWidget(self._tinyasr_hint)
        self._tinyasr_label = self._add_form_row(perf_form, "settings.tinyasr_pack_label", self._tinyasr_panel)

        self._asr_retry_row = QWidget()
        self._asr_retry_row.setVisible(False)
        retry_h = QHBoxLayout(self._asr_retry_row)
        retry_h.setContentsMargins(0, 0, 0, 0)
        retry_h.setSpacing(8)
        self._asr_error_inline_lbl = QLabel("")
        self._asr_error_inline_lbl.setObjectName("mutedMeta")
        self._asr_error_inline_lbl.setMinimumWidth(0)
        self._asr_error_inline_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._asr_error_inline_lbl.setWordWrap(True)
        retry_h.addWidget(self._asr_error_inline_lbl, stretch=1)
        self._asr_retry_btn = QPushButton(tr("settings.asr_retry_btn", self._lang))
        self._asr_retry_btn.setObjectName("secondary")
        self._asr_retry_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._asr_retry_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._asr_retry_btn, "settings.asr_retry_btn")
        self._asr_retry_btn.clicked.connect(self.asr_retry_requested.emit)
        retry_h.addWidget(self._asr_retry_btn)
        perf_form.addRow(self._asr_retry_row)
        cards_layout.addWidget(perf_card)

        # Card 2: Microphone & Activation (Basic)
        audio_card, audio_form = self._make_section_card("settings.audio_hdr")

        self._mic_combo = _DropdownCombo()
        self._configure_fluid_combo(self._mic_combo, min_chars=12)
        self._populate_mics()
        self._add_form_row(audio_form, "settings.mic_label", self._mic_combo)

        mic_test_row = QHBoxLayout()
        mic_test_row.setSpacing(8)
        self._mic_level_bar = QProgressBar()
        self._mic_level_bar.setRange(0, 100)
        self._mic_level_bar.setValue(0)
        self._mic_level_bar.setTextVisible(False)
        self._mic_level_bar.setFixedHeight(8)
        self._mic_level_bar.setMinimumWidth(0)
        mic_test_row.addWidget(self._mic_level_bar, stretch=1)

        self._mic_test_btn = QPushButton(tr("settings.mic_test_start", self._lang))
        self._mic_test_btn.setObjectName("secondary")
        self._mic_test_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._mic_test_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._mic_test_btn.clicked.connect(self._toggle_mic_test)
        mic_test_row.addWidget(self._mic_test_btn)
        audio_form.addRow("", mic_test_row)

        self._hotkey_mode_combo = _DropdownCombo()
        self._configure_fluid_combo(self._hotkey_mode_combo, min_chars=12)
        self._hotkey_mode_combo.addItem(tr("settings.hotkey_mode_capslock", self._lang), "double_capslock")
        self._hotkey_mode_combo.addItem(tr("settings.hotkey_mode_ralt", self._lang), "hold_ralt")
        hm_idx = self._hotkey_mode_combo.findData(self._config.hotkey_mode)
        self._hotkey_mode_combo.setCurrentIndex(hm_idx if hm_idx >= 0 else 0)
        self._add_form_row(audio_form, "settings.hotkey_mode_label", self._hotkey_mode_combo)

        silence_row = QHBoxLayout()
        silence_row.setSpacing(10)
        self._silence_auto_stop_check = QCheckBox(tr("settings.silence_check", self._lang))
        self._silence_auto_stop_check.setChecked(self._config.silence_auto_stop_enabled)
        self._bind_text(self._silence_auto_stop_check, "settings.silence_check")
        self._silence_auto_stop_spin = _NoWheelDoubleSpinBox()
        self._silence_auto_stop_spin.setRange(0.5, 15.0)
        self._silence_auto_stop_spin.setSingleStep(0.5)
        self._silence_auto_stop_spin.setDecimals(1)
        self._silence_auto_stop_spin.setSuffix(tr("settings.sec_suffix", self._lang))
        self._silence_auto_stop_spin.setFixedWidth(92)
        self._silence_auto_stop_spin.setValue(self._config.silence_auto_stop_sec)
        self._silence_auto_stop_spin.setEnabled(self._config.silence_auto_stop_enabled)
        self._silence_auto_stop_check.toggled.connect(self._silence_auto_stop_spin.setEnabled)
        silence_row.addWidget(self._silence_auto_stop_check)
        silence_row.addWidget(self._silence_auto_stop_spin)
        silence_row.addStretch()
        self._add_form_row(audio_form, "settings.silence_label", silence_row)

        self._sandbox_edit = QLineEdit()
        self._sandbox_edit.setMinimumWidth(0)
        self._sandbox_edit.setPlaceholderText(tr("settings.sandbox_placeholder", self._lang))
        self._bind_placeholder(self._sandbox_edit, "settings.sandbox_placeholder")
        self._add_form_row(audio_form, "settings.sandbox_label", self._sandbox_edit)
        cards_layout.addWidget(audio_card)

        # Card 3: Smart Cleanup (Basic)
        self._llm_card, llm_form = self._make_section_card("settings.llm_hdr")

        self._llm_check = QCheckBox(tr("settings.llm_enable", self._lang))
        self._llm_check.setChecked(self._config.llm_enabled)
        self._bind_text(self._llm_check, "settings.llm_enable")
        llm_form.addRow(self._llm_check)

        # --- Embedded llama.cpp controls ---
        self._embedded_panel = QWidget()
        self._embedded_panel.setMinimumWidth(0)
        emb_layout = QVBoxLayout(self._embedded_panel)
        emb_layout.setContentsMargins(0, 2, 0, 2)
        emb_layout.setSpacing(7)

        emb_model_row = QHBoxLayout()
        emb_model_row.setSpacing(8)
        self._embedded_model_combo = _DropdownCombo()
        self._configure_fluid_combo(self._embedded_model_combo, min_chars=12)
        self._embedded_model_combo.currentIndexChanged.connect(self._on_embedded_model_changed)
        emb_model_row.addWidget(self._embedded_model_combo, stretch=1)

        self._download_model_btn = QPushButton(tr("settings.download_model", self._lang))
        self._download_model_btn.setObjectName("secondary")
        self._download_model_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._download_model_btn.clicked.connect(self._download_selected_model_clicked)
        emb_model_row.addWidget(self._download_model_btn)

        self._delete_model_btn = QPushButton(tr("history.delete", self._lang))
        self._delete_model_btn.setObjectName("ghostBtn")
        self._delete_model_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._delete_model_btn, "history.delete")
        self._delete_model_btn.clicked.connect(self._delete_selected_model_clicked)
        emb_model_row.addWidget(self._delete_model_btn)
        emb_layout.addLayout(emb_model_row)

        self._embedded_model_desc = QLabel("")
        self._embedded_model_desc.setObjectName("mutedMeta")
        self._embedded_model_desc.setWordWrap(True)
        emb_layout.addWidget(self._embedded_model_desc)

        rec_row = QHBoxLayout()
        rec_row.setSpacing(8)
        self._download_recommended_btn = QPushButton(tr("settings.download_recommended", self._lang))
        self._download_recommended_btn.setObjectName("secondary")
        self._download_recommended_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._download_recommended_btn.setSizePolicy(
            QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed
        )
        self._bind_text(self._download_recommended_btn, "settings.download_recommended")
        self._download_recommended_btn.setToolTip(tr("settings.download_recommended_tip", self._lang))
        self._bind_tooltip(self._download_recommended_btn, "settings.download_recommended_tip")
        self._download_recommended_btn.clicked.connect(self._download_recommended_clicked)
        rec_row.addWidget(self._download_recommended_btn)

        self._browse_gguf_btn = QPushButton(tr("settings.browse_gguf", self._lang))
        self._browse_gguf_btn.setObjectName("ghostBtn")
        self._browse_gguf_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._browse_gguf_btn, "settings.browse_gguf")
        self._browse_gguf_btn.clicked.connect(self._browse_custom_gguf)
        rec_row.addWidget(self._browse_gguf_btn)
        rec_row.addStretch()
        emb_layout.addLayout(rec_row)

        self._custom_gguf_edit = QLineEdit(self._config.embedded_llm_custom_path)
        self._custom_gguf_edit.setMinimumWidth(0)
        self._custom_gguf_edit.setPlaceholderText(tr("settings.custom_gguf_placeholder", self._lang))
        self._bind_placeholder(self._custom_gguf_edit, "settings.custom_gguf_placeholder")
        self._custom_gguf_edit.setVisible(bool(self._config.embedded_llm_custom_path.strip()))
        emb_layout.addWidget(self._custom_gguf_edit)

        self._download_box = QWidget()
        self._download_box.setVisible(False)
        dl_v = QVBoxLayout(self._download_box)
        dl_v.setContentsMargins(0, 2, 0, 2)
        dl_v.setSpacing(4)
        dl_top = QHBoxLayout()
        self._download_status_lbl = QLabel("")
        self._download_status_lbl.setObjectName("mutedMeta")
        dl_top.addWidget(self._download_status_lbl, stretch=1)
        self._download_cancel_btn = QPushButton(tr("common.cancel", self._lang))
        self._download_cancel_btn.setObjectName("ghostBtn")
        self._download_cancel_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._download_cancel_btn, "common.cancel")
        self._download_cancel_btn.clicked.connect(self._cancel_model_download)
        dl_top.addWidget(self._download_cancel_btn)
        dl_v.addLayout(dl_top)

        self._download_bar = QProgressBar()
        self._download_bar.setRange(0, 100)
        self._download_bar.setTextVisible(False)
        dl_v.addWidget(self._download_bar)
        emb_layout.addWidget(self._download_box)

        self._embedded_label = self._add_form_row(llm_form, "settings.model_gguf_label", self._embedded_panel)

        # --- External Ollama model selector (kept visible when Ollama is active) ---
        self._ollama_model_row_widget = QWidget()
        self._ollama_model_row_widget.setMinimumWidth(0)
        model_row = QHBoxLayout(self._ollama_model_row_widget)
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(8)
        self._ollama_model_combo = _DropdownCombo()
        self._configure_fluid_combo(self._ollama_model_combo, min_chars=10)
        self._set_combo_text(self._ollama_model_combo, self._config.ollama_model)
        model_row.addWidget(self._ollama_model_combo, stretch=1)

        refresh_models_btn = QPushButton(tr("settings.refresh_models", self._lang))
        refresh_models_btn.setObjectName("secondary")
        refresh_models_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(refresh_models_btn, "settings.refresh_models")
        refresh_models_btn.clicked.connect(self._refresh_ollama_models)
        model_row.addWidget(refresh_models_btn)
        self._ollama_model_label = self._add_form_row(
            llm_form, "settings.ollama_model_label", self._ollama_model_row_widget
        )
        cards_layout.addWidget(self._llm_card)

        # Card 4: Appearance, Flow Bar & Behavior
        ux_card, ux_form = self._make_section_card("settings.ux_hdr")

        self._language_combo = _DropdownCombo()
        self._configure_fluid_combo(self._language_combo, min_chars=10)
        for lang_label, lang_code in LANGUAGE_CHOICE_ITEMS:
            self._language_combo.addItem(lang_label, lang_code)
        l_idx = self._language_combo.findData(self._lang)
        self._language_combo.setCurrentIndex(l_idx if l_idx >= 0 else 0)
        self._language_combo.currentIndexChanged.connect(self._on_language_combo_changed)
        self._add_form_row(ux_form, "settings.language_label", self._language_combo)

        self._theme_combo = _DropdownCombo()
        self._configure_fluid_combo(self._theme_combo, min_chars=10)
        for theme_label, theme_key in get_theme_choice_items(self._lang):
            self._theme_combo.addItem(theme_label, theme_key)
        t_idx = self._theme_combo.findData(self._config.theme)
        self._theme_combo.setCurrentIndex(t_idx if t_idx >= 0 else 0)
        self._theme_combo.currentIndexChanged.connect(self._on_theme_combo_changed)
        self._add_form_row(ux_form, "settings.theme_label", self._theme_combo)

        bar_row = QHBoxLayout()
        bar_row.setSpacing(8)
        self._show_idle_bar_check = QCheckBox(tr("settings.show_idle_bar", self._lang))
        self._show_idle_bar_check.setChecked(self._config.show_idle_bar)
        self._bind_text(self._show_idle_bar_check, "settings.show_idle_bar")
        bar_row.addWidget(self._show_idle_bar_check)
        bar_row.addStretch()
        self._reset_pill_pos_btn = QPushButton(tr("settings.reset_pos", self._lang))
        self._reset_pill_pos_btn.setObjectName("secondary")
        self._reset_pill_pos_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._reset_pill_pos_btn, "settings.reset_pos")
        self._reset_pill_pos_btn.clicked.connect(self.reset_pill_position_requested.emit)
        bar_row.addWidget(self._reset_pill_pos_btn)
        ux_form.addRow(bar_row)

        self._live_preview_check = QCheckBox(tr("settings.live_preview", self._lang))
        self._live_preview_check.setChecked(self._config.live_preview_enabled)
        self._bind_text(self._live_preview_check, "settings.live_preview")
        ux_form.addRow(self._live_preview_check)

        sounds_row = QHBoxLayout()
        sounds_row.setSpacing(8)
        self._sounds_check = QCheckBox(tr("settings.sounds_check", self._lang))
        self._sounds_check.setChecked(self._config.play_sounds)
        self._bind_text(self._sounds_check, "settings.sounds_check")
        sounds_row.addWidget(self._sounds_check)
        sounds_row.addStretch()
        self._test_sound_btn = QPushButton(tr("settings.test_sound", self._lang))
        self._test_sound_btn.setObjectName("secondary")
        self._test_sound_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._test_sound_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._test_sound_btn, "settings.test_sound")
        def _play_test_sound() -> None:
            sw_mod = sys.modules.get("localflow.ui.settings_window")
            cue_fn = getattr(sw_mod, "play_cue", play_cue) if sw_mod is not None else play_cue
            cue_fn("start")

        self._test_sound_btn.clicked.connect(_play_test_sound)
        sounds_row.addWidget(self._test_sound_btn)
        ux_form.addRow(sounds_row)

        self._autostart_check = QCheckBox(tr("settings.autostart", self._lang))
        self._autostart_check.setChecked(self._config.autostart_enabled)
        self._bind_text(self._autostart_check, "settings.autostart")
        ux_form.addRow(self._autostart_check)
        cards_layout.addWidget(ux_card)

        # Collapsible Advanced Settings Toggle
        adv_toggle_row = QHBoxLayout()
        adv_toggle_row.setContentsMargins(0, 4, 0, 0)
        self._advanced_toggle_btn = QPushButton(tr("settings.advanced_show", self._lang))
        self._advanced_toggle_btn.setObjectName("ghostBtn")
        self._advanced_toggle_btn.setCheckable(True)
        self._advanced_toggle_btn.setChecked(False)
        self._advanced_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._advanced_toggle_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._advanced_toggle_btn.toggled.connect(self._on_advanced_toggled)
        adv_toggle_row.addWidget(self._advanced_toggle_btn)
        adv_toggle_row.addStretch()
        cards_layout.addLayout(adv_toggle_row)

        self._advanced_panel = QWidget()
        self._advanced_panel.setMinimumWidth(0)
        self._advanced_panel.setVisible(False)
        adv_vbox = QVBoxLayout(self._advanced_panel)
        adv_vbox.setContentsMargins(0, 0, 0, 0)
        adv_vbox.setSpacing(12)

        # Advanced Card A: Expert Engines, Timing & Behavior
        adv_card, adv_form = self._make_section_card("settings.advanced_hdr")

        self._whisper_panel = QWidget()
        self._whisper_panel.setMinimumWidth(0)
        whisper_panel_v = QVBoxLayout(self._whisper_panel)
        whisper_panel_v.setContentsMargins(0, 0, 0, 0)
        whisper_panel_v.setSpacing(6)

        whisper_row = QHBoxLayout()
        whisper_row.setContentsMargins(0, 0, 0, 0)
        whisper_row.setSpacing(8)
        self._whisper_combo = _DropdownCombo()
        self._whisper_combo.setEditable(True)
        self._configure_fluid_combo(self._whisper_combo, min_chars=8)
        for m in ("large-v3-turbo", "large-v3", "medium", "small"):
            self._whisper_combo.addItem(m)
        self._whisper_combo.setCurrentText(self._config.whisper_model)
        whisper_row.addWidget(self._whisper_combo, stretch=2)

        self._whisper_dev_combo = _DropdownCombo()
        self._configure_fluid_combo(self._whisper_dev_combo, min_chars=4)
        for dev in ("auto", "cuda", "cpu"):
            self._whisper_dev_combo.addItem(dev)
        self._whisper_dev_combo.setCurrentText(self._config.whisper_device)
        whisper_row.addWidget(self._whisper_dev_combo, stretch=1)

        self._whisper_ct_combo = _DropdownCombo()
        self._configure_fluid_combo(self._whisper_ct_combo, min_chars=6)
        for ct in ("int8_float16", "float16", "int8", "auto"):
            self._whisper_ct_combo.addItem(ct)
        self._whisper_ct_combo.setCurrentText(self._config.whisper_compute_type)
        whisper_row.addWidget(self._whisper_ct_combo, stretch=1)
        whisper_panel_v.addLayout(whisper_row)

        whisper_hint = QLabel(tr("settings.whisper_hint", self._lang))
        whisper_hint.setObjectName("mutedMeta")
        whisper_hint.setWordWrap(True)
        self._bind_text(whisper_hint, "settings.whisper_hint")
        whisper_panel_v.addWidget(whisper_hint)
        self._whisper_label = self._add_form_row(adv_form, "settings.whisper_label", self._whisper_panel)
        self._update_asr_backend_visibility()

        self._double_tap_spin = _NoWheelSpinBox()
        self._double_tap_spin.setRange(150, 800)
        self._double_tap_spin.setSuffix(tr("settings.ms_suffix", self._lang))
        self._double_tap_spin.setFixedWidth(110)
        self._double_tap_spin.setValue(self._config.double_tap_ms)
        self._add_form_row(adv_form, "settings.double_tap_label", self._double_tap_spin)

        self._llm_backend_combo = _DropdownCombo()
        self._configure_fluid_combo(self._llm_backend_combo, min_chars=12)
        self._llm_backend_combo.addItem(tr("settings.llm_backend_embedded", self._lang), "embedded")
        self._llm_backend_combo.addItem(tr("settings.llm_backend_ollama", self._lang), "ollama")
        b_idx = self._llm_backend_combo.findData(self._config.llm_backend)
        if b_idx >= 0:
            self._llm_backend_combo.setCurrentIndex(b_idx)
        self._llm_backend_combo.currentIndexChanged.connect(self._update_llm_backend_visibility)
        self._add_form_row(adv_form, "settings.llm_engine_label", self._llm_backend_combo)

        self._ollama_url_edit = QLineEdit(self._config.ollama_url)
        self._ollama_url_edit.setMinimumWidth(0)
        self._ollama_url_label = self._add_form_row(adv_form, "settings.ollama_url_label", self._ollama_url_edit)

        self._keep_alive_combo = _DropdownCombo()
        self._keep_alive_combo.setEditable(True)
        self._keep_alive_combo.setFixedWidth(110)
        for ka in ("0", "60s", "2m", "5m", "10m", "30m"):
            self._keep_alive_combo.addItem(ka)
        self._keep_alive_combo.setCurrentText(self._config.ollama_keep_alive)
        self._add_form_row(adv_form, "settings.keep_alive_label", self._keep_alive_combo)

        self._notetaker_auto_summary_check = QCheckBox(
            tr("settings.notetaker_auto_summary", self._lang)
        )
        self._notetaker_auto_summary_check.setChecked(self._config.notetaker_auto_summary)
        self._bind_text(self._notetaker_auto_summary_check, "settings.notetaker_auto_summary")
        adv_form.addRow(self._notetaker_auto_summary_check)

        self._restore_cb_check = QCheckBox(tr("settings.restore_cb", self._lang))
        self._restore_cb_check.setChecked(self._config.paste_restore_clipboard)
        self._bind_text(self._restore_cb_check, "settings.restore_cb")
        adv_form.addRow(self._restore_cb_check)

        adv_vbox.addWidget(adv_card)
        cards_layout.addWidget(self._advanced_panel)

        self._refresh_embedded_model_items(select_id=self._config.embedded_llm_model_id)
        self._update_llm_backend_visibility()

        # Card 4.5: Voice Commands (ATC Timer) — placed in Advanced
        timer_card, timer_form = self._make_section_card("settings.timer_hdr")
        self._timer_cmd_check = QCheckBox(tr("settings.timer_enable", self._lang))
        self._timer_cmd_check.setChecked(self._config.timer_commands_enabled)
        self._bind_text(self._timer_cmd_check, "settings.timer_enable")
        timer_form.addRow(self._timer_cmd_check)

        self._atc_url_edit = QLineEdit(self._config.atc_api_url)
        self._atc_url_edit.setPlaceholderText("http://127.0.0.1:17823")
        self._add_form_row(timer_form, "settings.timer_url_label", self._atc_url_edit)

        atc_path_row = QHBoxLayout()
        atc_path_row.setSpacing(8)
        self._atc_path_edit = QLineEdit(self._config.atc_launch_command)
        self._atc_path_edit.setPlaceholderText(tr("settings.timer_path_placeholder", self._lang))
        self._bind_placeholder(self._atc_path_edit, "settings.timer_path_placeholder")
        atc_path_row.addWidget(self._atc_path_edit, stretch=1)
        self._atc_browse_btn = QPushButton(tr("settings.timer_browse", self._lang))
        self._atc_browse_btn.setObjectName("secondary")
        self._atc_browse_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._atc_browse_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._atc_browse_btn, "settings.timer_browse")
        self._atc_browse_btn.clicked.connect(self._browse_atc_exe)
        atc_path_row.addWidget(self._atc_browse_btn)
        self._add_form_row(timer_form, "settings.timer_path_label", atc_path_row)

        def _sync_timer_fields_enabled(enabled: bool) -> None:
            self._atc_url_edit.setEnabled(enabled)
            self._atc_path_edit.setEnabled(enabled)
            self._atc_browse_btn.setEnabled(enabled)

        self._timer_cmd_check.toggled.connect(_sync_timer_fields_enabled)
        _sync_timer_fields_enabled(self._config.timer_commands_enabled)
        adv_vbox.addWidget(timer_card)

        # Card 5: Data & Models Storage Folder
        storage_card, storage_form = self._make_section_card("settings.storage_hdr")
        storage_row = QHBoxLayout()
        storage_row.setSpacing(8)
        if is_portable_mode():
            self._portable_badge = QLabel(tr("settings.storage_portable_badge", self._lang))
            self._portable_badge.setObjectName("profileBadge")
            self._portable_badge.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
            storage_row.addWidget(self._portable_badge)
        self._storage_path_lbl = QLabel(str(get_app_data_dir()))
        self._storage_path_lbl.setObjectName("mutedMeta")
        self._storage_path_lbl.setMinimumWidth(0)
        self._storage_path_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._storage_path_lbl.setWordWrap(True)
        self._storage_path_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        storage_row.addWidget(self._storage_path_lbl, stretch=1)

        self._open_storage_btn = QPushButton(tr("settings.open_folder", self._lang))
        self._open_storage_btn.setObjectName("secondary")
        self._open_storage_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._open_storage_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._open_storage_btn, "settings.open_folder")
        self._open_storage_btn.clicked.connect(lambda: self._open_folder_in_explorer(get_app_data_dir()))
        storage_row.addWidget(self._open_storage_btn)
        self._add_form_row(storage_form, "settings.storage_folder_lbl", storage_row)

        log_row = QHBoxLayout()
        log_row.setSpacing(8)
        self._log_path_lbl = QLabel(str(get_log_path()))
        self._log_path_lbl.setObjectName("mutedMeta")
        self._log_path_lbl.setMinimumWidth(0)
        self._log_path_lbl.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self._log_path_lbl.setWordWrap(True)
        self._log_path_lbl.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        log_row.addWidget(self._log_path_lbl, stretch=1)

        self._open_log_btn = QPushButton(tr("settings.open_log", self._lang))
        self._open_log_btn.setObjectName("secondary")
        self._open_log_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._open_log_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._open_log_btn, "settings.open_log")
        self._open_log_btn.clicked.connect(
            lambda: self._open_file_or_dir(get_log_path(), get_app_data_dir())
        )
        log_row.addWidget(self._open_log_btn)

        self._copy_diag_btn = QPushButton(tr("settings.copy_diagnostics", self._lang))
        self._copy_diag_btn.setObjectName("secondary")
        self._copy_diag_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._copy_diag_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._copy_diag_btn, "settings.copy_diagnostics")
        self._copy_diag_btn.clicked.connect(self._copy_diagnostics_clicked)
        log_row.addWidget(self._copy_diag_btn)
        self._add_form_row(storage_form, "settings.log_file_lbl", log_row)

        models_disk_row = QHBoxLayout()
        models_disk_row.setSpacing(8)
        self._models_disk_lbl = QLabel("")
        self._models_disk_lbl.setObjectName("mutedMeta")
        self._models_disk_lbl.setMinimumWidth(0)
        self._models_disk_lbl.setWordWrap(True)
        models_disk_row.addWidget(self._models_disk_lbl, stretch=1)

        self._clean_gguf_btn = QPushButton(tr("settings.clean_gguf", self._lang))
        self._clean_gguf_btn.setObjectName("secondary")
        self._clean_gguf_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._clean_gguf_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._clean_gguf_btn, "settings.clean_gguf")
        self._clean_gguf_btn.clicked.connect(self._clean_unused_gguf_clicked)
        models_disk_row.addWidget(self._clean_gguf_btn)
        self._add_form_row(storage_form, "settings.models_disk_lbl", models_disk_row)
        self._refresh_models_disk_usage()
        adv_vbox.addWidget(storage_card)

        self._refresh_hardware_banner_async()
        cards_layout.addStretch()
        return page

    def _refresh_models_disk_usage(self) -> None:
        total_bytes, gguf_files = get_models_disk_usage()
        size_gb = f"{total_bytes / (1024 ** 3):.2f}"
        self._models_disk_lbl.setText(
            tr("settings.models_disk_value", self._lang, size=size_gb, count=len(gguf_files))
        )
        self._clean_gguf_btn.setEnabled(bool(gguf_files))

    def _clean_unused_gguf_clicked(self) -> None:
        _total_bytes, gguf_files = get_models_disk_usage()
        if not gguf_files:
            self._refresh_models_disk_usage()
            return
        active_stem = ""
        if self._config.llm_backend == "embedded":
            active_stem = (self._config.embedded_llm_model_id or "").lower()
            custom_p = (self._config.embedded_llm_custom_path or "").strip()
            if custom_p:
                active_stem = Path(custom_p).name.lower()
        removable = [
            f
            for f in gguf_files
            if not (active_stem and (active_stem in f.name.lower() or f.name.lower() == active_stem))
        ]
        if not removable:
            return
        rem_bytes = sum(f.stat().st_size for f in removable if f.exists())
        size_gb = f"{rem_bytes / (1024 ** 3):.2f}"
        ans = QMessageBox.question(
            self,
            tr("settings.clean_gguf_title", self._lang),
            tr("settings.clean_gguf_body", self._lang, count=len(removable), size=size_gb),
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            QMessageBox.StandardButton.No,
        )
        if ans != QMessageBox.StandardButton.Yes:
            return
        removed = 0
        for f in removable:
            try:
                f.unlink(missing_ok=True)
                removed += 1
            except OSError:
                pass
        self._refresh_models_disk_usage()
        self._refresh_embedded_model_items(select_id=self._config.embedded_llm_model_id)
        self._save_status.setText(tr("settings.clean_gguf_done", self._lang, count=removed))

    def _copy_diagnostics_clicked(self) -> None:
        summary = build_diagnostics_summary(self._config)
        cb = QApplication.clipboard()
        if cb is not None:
            cb.setText(summary)
        self._save_status.setText(tr("settings.diagnostics_copied", self._lang))

    def _populate_mics(self, *, select_data: object = None) -> None:
        target = select_data if select_data is not None else self._config.audio_device_index
        self._mic_combo.clear()
        self._mic_combo.addItem(tr("settings.mic_default", self._lang), None)
        try:
            sw_mod = sys.modules.get("localflow.ui.settings_window")
            list_devs_fn = getattr(sw_mod, "list_input_devices", list_input_devices) if sw_mod is not None else list_input_devices
            for dev in list_devs_fn():
                suffix = tr("settings.mic_default_suffix", self._lang) if dev.is_default else ""
                self._mic_combo.addItem(f"{dev.name}{suffix}", dev.index)
        except Exception:
            pass
        if target is not None:
            idx = self._mic_combo.findData(target)
            if idx >= 0:
                self._mic_combo.setCurrentIndex(idx)

    def _refresh_ollama_models(self) -> None:
        url = self._ollama_url_edit.text().strip()
        self._save_status.setText(tr("settings.loading_ollama", self._lang))

        def _safe_emit(sig, payload) -> None:
            if getattr(self, "_destroyed", False) or not isValid(self):
                return
            try:
                sig.emit(payload)
            except RuntimeError:
                pass

        def _fetch() -> None:
            polisher = OllamaPolisher(base_url=url, timeout_sec=3.0)
            try:
                models = polisher.list_models()
                _safe_emit(self._models_loaded, models)
            except Exception as exc:
                _safe_emit(self._models_failed, str(exc))
            finally:
                polisher.close()

        threading.Thread(target=_fetch, name="OllamaModelsFetch", daemon=True).start()

    def _on_models_loaded(self, models: list) -> None:
        self._cached_models = [str(m) for m in models]
        current = self._ollama_model_combo.currentText()
        self._ollama_model_combo.clear()
        for m in self._cached_models:
            self._ollama_model_combo.addItem(m)
        if current:
            self._set_combo_text(self._ollama_model_combo, current)
        self._save_status.setText(
            tr("settings.found_ollama", self._lang, count=len(self._cached_models))
        )

    def _on_models_failed(self, err: str) -> None:
        self._save_status.setText(tr("settings.ollama_err", self._lang, err=err))

    def _on_language_combo_changed(self) -> None:
        lang = str(self._language_combo.currentData() or DEFAULT_LANGUAGE)
        self.apply_language(lang)
        self.language_preview_requested.emit(lang)

    def _on_theme_combo_changed(self) -> None:
        mode = str(self._theme_combo.currentData() or "system")
        self.apply_theme(mode)
        self.theme_preview_requested.emit(mode)

    def _on_profile_combo_changed(self) -> None:
        profile = self._profile_combo.currentData()
        if profile == "custom" or not profile:
            return
        preview = apply_performance_profile(
            self._config,
            profile,
            available_ollama_models=self._cached_models or None,
        )
        self._whisper_combo.setCurrentText(preview.whisper_model)
        self._whisper_dev_combo.setCurrentText(preview.whisper_device)
        self._whisper_ct_combo.setCurrentText(preview.whisper_compute_type)
        self._set_combo_text(self._ollama_model_combo, preview.ollama_model)
        self._keep_alive_combo.setCurrentText(preview.ollama_keep_alive)
        self._save_status.setText(
            tr("settings.preset_applied", self._lang, name=self._profile_combo.currentText())
        )


    def _on_advanced_toggled(self, expanded: bool) -> None:
        self._advanced_panel.setVisible(bool(expanded))
        self._advanced_toggle_btn.setText(
            tr("settings.advanced_hide" if expanded else "settings.advanced_show", self._lang)
        )

    def _dismiss_welcome_card(self) -> None:
        self._welcome_card.setVisible(False)
        if not self._config.first_run_completed:
            self._config = self._config.model_copy(update={"first_run_completed": True})
            try:
                save_config(self._config)
            except Exception:
                pass

    def _refresh_hardware_banner_async(self) -> None:
        def _probe() -> None:
            hw = detect_hardware(probe_ollama=False)
            if getattr(self, "_destroyed", False) or not isValid(self):
                return
            try:
                self._hw_detected.emit(hw)
            except RuntimeError:
                pass

        threading.Thread(target=_probe, name="HardwareProbe", daemon=True).start()

    def _on_hardware_detected(self, hw: object) -> None:
        if not isinstance(hw, HardwareProfile):
            return
        self._hw_profile = hw
        self._hw_banner_lbl.setText(format_hardware_summary(hw, self._lang))

    def _apply_hardware_recommendation(self) -> None:
        hw = getattr(self, "_hw_profile", None) or detect_hardware(probe_ollama=False)
        self._hw_profile = hw
        self._hw_banner_lbl.setText(format_hardware_summary(hw, self._lang))
        rec = recommend_setup(hw)
        p_idx = self._profile_combo.findData(rec.performance_profile)
        if p_idx >= 0:
            self._profile_combo.blockSignals(True)
            self._profile_combo.setCurrentIndex(p_idx)
            self._profile_combo.blockSignals(False)
        ab_idx = self._asr_backend_combo.findData(rec.asr_backend)
        if ab_idx >= 0:
            self._asr_backend_combo.setCurrentIndex(ab_idx)
        self._refresh_tinyasr_pack_items(select_id=rec.tinyasr_model)
        self._whisper_combo.setCurrentText(rec.whisper_model)
        self._whisper_dev_combo.setCurrentText(rec.whisper_device)
        self._whisper_ct_combo.setCurrentText(rec.whisper_compute_type)
        self._llm_check.setChecked(rec.llm_enabled)
        lb_idx = self._llm_backend_combo.findData(rec.llm_backend)
        if lb_idx >= 0:
            self._llm_backend_combo.setCurrentIndex(lb_idx)
        self._refresh_embedded_model_items(select_id=rec.embedded_llm_model_id)
        self._update_asr_backend_visibility()
        self._update_llm_backend_visibility()
        summary = rec.summary_ru if self._lang == "ru" else rec.summary_en
        self._save_status.setText(tr("settings.hw_applied", self._lang, summary=summary))
        self._mark_dirty()

    def _toggle_mic_test(self) -> None:
        if getattr(self, "_mic_test_stream", None) is not None:
            self._stop_mic_test()
            return
        try:
            import numpy as np
            import sounddevice as sd

            from localflow.audio.recorder import SAMPLE_RATE, resolve_input_device

            dev_idx = resolve_input_device(
                self._mic_combo.currentData(),
                self._mic_combo.currentText().strip() if self._mic_combo.currentData() is not None else "",
            )
            self._mic_test_level = 0.0

            def _cb(indata, frames, time_info, status) -> None:
                if indata.size:
                    rms = float(np.sqrt(np.mean(np.square(indata, dtype=np.float32))))
                    self._mic_test_level = min(1.0, rms * 8.0)

            stream = sd.InputStream(
                samplerate=SAMPLE_RATE,
                channels=1,
                dtype="float32",
                device=dev_idx,
                blocksize=512,
                callback=_cb,
            )
            stream.start()
            self._mic_test_stream = stream
            if getattr(self, "_mic_test_timer", None) is None:
                timer = QTimer(self)
                timer.setInterval(60)
                timer.timeout.connect(self._on_mic_test_tick)
                self._mic_test_timer = timer
            self._mic_test_timer.start()
            self._mic_test_btn.setText(tr("settings.mic_test_stop", self._lang))
        except Exception as exc:
            self._stop_mic_test()
            self._save_status.setText(tr("settings.mic_test_error", self._lang, err=str(exc)[:60]))

    def _on_mic_test_tick(self) -> None:
        lvl = float(getattr(self, "_mic_test_level", 0.0) or 0.0)
        self._mic_level_bar.setValue(int(round(max(0.0, min(1.0, lvl)) * 100)))

    def _stop_mic_test(self) -> None:
        timer = getattr(self, "_mic_test_timer", None)
        if timer is not None:
            timer.stop()
        stream = getattr(self, "_mic_test_stream", None)
        self._mic_test_stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass
        self._mic_test_level = 0.0
        if hasattr(self, "_mic_level_bar"):
            self._mic_level_bar.setValue(0)
        if hasattr(self, "_mic_test_btn"):
            self._mic_test_btn.setText(tr("settings.mic_test_start", self._lang))

    def set_asr_error_inline(self, error_text: str = "") -> None:
        cleaned = (error_text or "").strip()
        self._asr_error_inline_lbl.setText(cleaned[:120])
        self._asr_retry_row.setVisible(bool(cleaned))

    def _refresh_tinyasr_pack_items(self, *, select_id: str | None = None) -> None:
        target_id = select_id or str(self._tinyasr_model_combo.currentData() or self._config.tinyasr_model)
        self._tinyasr_model_combo.blockSignals(True)
        self._tinyasr_model_combo.clear()
        status = "✓" if is_tinyasr_downloaded("en-ru-uk") else "↓"
        label = tr("settings.tinyasr_pack_en_ru_uk", self._lang)
        self._tinyasr_model_combo.addItem(f"{status} {label}", "en-ru-uk")
        idx = self._tinyasr_model_combo.findData(target_id)
        self._tinyasr_model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._tinyasr_model_combo.blockSignals(False)

    def _update_asr_backend_visibility(self) -> None:
        is_tiny = self._asr_backend_combo.currentData() == "tinyasr"
        self._whisper_label.setVisible(not is_tiny)
        self._whisper_panel.setVisible(not is_tiny)
        self._tinyasr_label.setVisible(is_tiny)
        self._tinyasr_panel.setVisible(is_tiny)

    def _update_llm_backend_visibility(self) -> None:
        is_embedded = self._llm_backend_combo.currentData() == "embedded"
        self._embedded_label.setVisible(is_embedded)
        self._embedded_panel.setVisible(is_embedded)
        self._ollama_url_label.setVisible(not is_embedded)
        self._ollama_url_edit.setVisible(not is_embedded)
        self._ollama_model_label.setVisible(not is_embedded)
        self._ollama_model_row_widget.setVisible(not is_embedded)

    def _refresh_embedded_model_items(self, *, select_id: str | None = None) -> None:
        target_id = select_id or self._embedded_model_combo.currentData() or self._config.embedded_llm_model_id
        self._embedded_model_combo.blockSignals(True)
        self._embedded_model_combo.clear()
        for spec in EMBEDDED_LLM_MODELS:
            status = "✓" if is_model_downloaded(spec.id) else "↓"
            short_name = spec.name.replace(" (Q4_K_M)", "")
            badge = get_model_badge(spec, self._lang)
            self._embedded_model_combo.addItem(f"{status} {short_name} · {badge}", spec.id)
        idx = self._embedded_model_combo.findData(target_id)
        self._embedded_model_combo.setCurrentIndex(idx if idx >= 0 else 0)
        self._embedded_model_combo.blockSignals(False)
        self._on_embedded_model_changed()

    def _on_embedded_model_changed(self) -> None:
        model_id = str(self._embedded_model_combo.currentData() or "")
        spec = get_model_spec(model_id)
        if spec is None:
            return
        downloaded = is_model_downloaded(spec.id)
        runtime_ok = is_llama_runtime_installed()
        status_note = (
            tr("settings.model_ready", self._lang)
            if (downloaded and runtime_ok)
            else (
                tr("settings.model_no_runtime", self._lang)
                if downloaded
                else tr("settings.model_not_downloaded", self._lang)
            )
        )
        desc = get_model_description(spec, self._lang)
        self._embedded_model_desc.setText(f"{desc}\n{status_note}")
        self._download_model_btn.setText(
            tr("settings.downloaded_ok", self._lang)
            if (downloaded and runtime_ok)
            else tr("settings.download_model", self._lang)
        )
        self._download_model_btn.setEnabled(not self._download_active and not (downloaded and runtime_ok))
        self._delete_model_btn.setEnabled(not self._download_active and downloaded)
        self._download_recommended_btn.setEnabled(not self._download_active)

    def _browse_atc_exe(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("settings.timer_browse_title", self._lang),
            "",
            "Executables (*.exe *.cmd *.bat);;All Files (*)",
        )
        if path:
            self._atc_path_edit.setText(path)

    def _browse_custom_gguf(self) -> None:
        path, _ = QFileDialog.getOpenFileName(
            self,
            tr("settings.browse_gguf_title", self._lang),
            "",
            "GGUF Models (*.gguf);;All Files (*)",
        )
        if path:
            self._custom_gguf_edit.setText(path)
            self._custom_gguf_edit.setVisible(True)
            self._save_status.setText(tr("settings.gguf_selected", self._lang))

    def _start_embedded_download(self, model_id: str, *, also_switch_whisper: bool = False) -> None:
        if self._download_active:
            return
        spec = get_model_spec(model_id)
        if spec is None:
            return
        self._download_active = True
        self._download_label_short = spec.name.replace(" (Q4_K_M)", "")
        self._download_cancel_event = threading.Event()
        cancel_ev = self._download_cancel_event
        dl_lang = self._lang

        self._download_box.setVisible(True)
        self._download_bar.setRange(0, 0)  # Indeterminate until size is known
        self._download_status_lbl.setText(tr("settings.dl_preparing", dl_lang, name=spec.name))
        self.llm_download_progress_changed.emit(self._download_label_short, -1)
        self._on_embedded_model_changed()

        def _worker() -> None:
            try:
                sw_mod = sys.modules.get("localflow.ui.settings_window")
                dl_fn = (
                    getattr(sw_mod, "download_embedded_llm_model", download_embedded_llm_model)
                    if sw_mod is not None
                    else download_embedded_llm_model
                )
                dl_fn(
                    spec,
                    on_progress=lambda prog: self._download_progress.emit(prog),
                    cancel_event=cancel_ev,
                    lang=dl_lang,
                )
                self._download_finished.emit(spec.id, also_switch_whisper)
            except DownloadCancelledError:
                self._download_failed.emit(tr("settings.dl_cancelled", dl_lang))
            except Exception as exc:
                self._download_failed.emit(tr("settings.dl_error", dl_lang, err=exc))

        threading.Thread(target=_worker, name="EmbeddedModelDownload", daemon=True).start()

    def _download_selected_model_clicked(self) -> None:
        model_id = str(self._embedded_model_combo.currentData() or "")
        if model_id:
            self._start_embedded_download(model_id, also_switch_whisper=False)

    def _download_recommended_clicked(self) -> None:
        self._start_embedded_download(RECOMMENDED_EMBEDDED_MODEL_ID, also_switch_whisper=True)

    def _delete_selected_model_clicked(self) -> None:
        model_id = str(self._embedded_model_combo.currentData() or "")
        spec = get_model_spec(model_id)
        if spec is None or not is_model_downloaded(spec.id):
            return
        if not self._confirm_delete_dialog(
            tr("settings.delete_model_title", self._lang),
            tr("settings.delete_model_text", self._lang, name=spec.name),
            tr("settings.delete_model_info", self._lang),
            tr("history.delete", self._lang),
        ):
            return
        delete_model_file(spec.id)
        self._refresh_embedded_model_items(select_id=spec.id)
        self._save_status.setText(tr("settings.model_deleted", self._lang, name=spec.name))

    def _cancel_model_download(self) -> None:
        if self._download_cancel_event is not None:
            self._download_cancel_event.set()
            self._download_status_lbl.setText(tr("settings.dl_cancelling", self._lang))

    @staticmethod
    def _open_folder_in_explorer(folder: Path) -> None:
        try:
            folder.mkdir(parents=True, exist_ok=True)
            import os

            if hasattr(os, "startfile"):
                os.startfile(str(folder))  # type: ignore[attr-defined]
        except Exception:
            pass

    @classmethod
    def _open_file_or_dir(cls, target: Path, fallback_dir: Path) -> None:
        try:
            import os

            if target.exists() and hasattr(os, "startfile"):
                os.startfile(str(target))  # type: ignore[attr-defined]
                return
        except Exception:
            pass
        cls._open_folder_in_explorer(fallback_dir)

    def _open_active_download_folder(self) -> None:
        target = self._active_dl_dest or get_app_data_dir()
        self._open_folder_in_explorer(target)

    def set_external_download_progress(
        self,
        label: str,
        progress: DownloadProgress,
        dest_dir: Path,
    ) -> None:
        """Display an active background download (e.g. Whisper model) in the top Settings card."""
        self._active_dl_dest = dest_dir
        self._active_dl_card.setVisible(True)
        self._active_dl_path_lbl.setText(tr("settings.dl_dest_path", self._lang, path=str(dest_dir)))
        if progress.total_bytes > 0:
            if self._active_dl_bar.maximum() == 0:
                self._active_dl_bar.setRange(0, 100)
            self._active_dl_bar.setValue(progress.percent)
            dl_mb = progress.downloaded_bytes / (1024 * 1024)
            tot_mb = progress.total_bytes / (1024 * 1024)
            spd = f" · {progress.speed_mb_s:.1f} MB/s" if progress.speed_mb_s > 0.05 else ""
            self._active_dl_status_lbl.setText(
                f"{label}: {progress.percent}% ({dl_mb:.0f} / {tot_mb:.0f} MB{spd})"
            )
        else:
            self._active_dl_bar.setRange(0, 0)
            self._active_dl_status_lbl.setText(f"{label}...")

    def clear_external_download(self) -> None:
        """Hide the top active download card once the background download finishes."""
        self._active_dl_dest = None
        self._active_dl_card.setVisible(False)

    def _on_download_progress(self, progress: object) -> None:
        if not isinstance(progress, DownloadProgress):
            return
        if progress.total_bytes > 0:
            if self._download_bar.maximum() == 0:
                self._download_bar.setRange(0, 100)
            self._download_bar.setValue(progress.percent)
            dl_mb = progress.downloaded_bytes / (1024 * 1024)
            tot_mb = progress.total_bytes / (1024 * 1024)
            spd = f" · {progress.speed_mb_s:.1f} MB/s" if progress.speed_mb_s > 0.05 else ""
            self._download_status_lbl.setText(
                f"{progress.stage}: {progress.percent}% ({dl_mb:.0f} / {tot_mb:.0f} MB{spd})"
            )
            self.llm_download_progress_changed.emit(self._download_label_short, progress.percent)
        else:
            self._download_bar.setRange(0, 0)
            self._download_status_lbl.setText(progress.stage)
            self.llm_download_progress_changed.emit(self._download_label_short, -1)

    def _on_download_finished(self, model_id: str, also_switch_whisper: bool) -> None:
        self._download_active = False
        self._download_cancel_event = None
        self._download_box.setVisible(False)
        self.llm_download_ended.emit()
        self._refresh_embedded_model_items(select_id=model_id)
        b_idx = self._llm_backend_combo.findData("embedded")
        if b_idx >= 0:
            self._llm_backend_combo.setCurrentIndex(b_idx)
        self._custom_gguf_edit.clear()
        self._custom_gguf_edit.setVisible(False)
        if also_switch_whisper:
            self._whisper_combo.setCurrentText("large-v3-turbo")
        self._save_clicked()
        spec = get_model_spec(model_id)
        label = spec.name if spec is not None else model_id
        self._save_status.setText(
            tr("settings.dl_rec_done", self._lang, label=label)
            if also_switch_whisper
            else tr("settings.dl_one_done", self._lang, label=label)
        )

    def _on_download_failed(self, err: str) -> None:
        self._download_active = False
        self._download_cancel_event = None
        self._download_box.setVisible(False)
        self.llm_download_ended.emit()
        self._on_embedded_model_changed()
        self._save_status.setText(err)

