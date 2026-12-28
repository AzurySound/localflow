"""Vocabulary & Styles tab mixin for LocalFlow Hub SettingsWindow."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from localflow.config import get_default_llm_prompt
from localflow.i18n import tr
from localflow.styles import (
    DEFAULT_CATEGORY_STYLES,
    format_app_style_overrides,
    get_default_style_instruction,
    get_style_choice_items,
    is_builtin_style_instruction,
)
from localflow.ui.widgets import DropdownCombo as _DropdownCombo

STYLE_CATEGORY_ROWS: tuple[tuple[str, str], ...] = (
    ("messenger", "style.cat.messenger"),
    ("ai_chat", "style.cat.ai_chat"),
    ("browser", "style.cat.browser"),
    ("ide_terminal", "style.cat.ide_terminal"),
    ("mail_docs", "style.cat.mail_docs"),
)


class _VocabStyleTabsMixin:
    """Mixin providing Vocabulary and Styles/Base-Prompt tabs."""

    def _build_vocab_tab(self) -> QWidget:
        page, self._vocab_scroll, cards_layout = self._make_scroll_page(
            "vocab.title",
            "vocab.subtitle",
        )

        self._vocab_card, vocab_form = self._make_section_card("vocab.card_hdr")

        quick_row = QHBoxLayout()
        quick_row.setSpacing(8)
        self._vocab_wrong_edit = QLineEdit()
        self._vocab_wrong_edit.setMinimumWidth(0)
        self._vocab_wrong_edit.setPlaceholderText(tr("vocab.quick_wrong", self._lang))
        self._bind_placeholder(self._vocab_wrong_edit, "vocab.quick_wrong")
        quick_row.addWidget(self._vocab_wrong_edit, stretch=1)

        arrow_lbl = QLabel("→")
        arrow_lbl.setObjectName("mutedMeta")
        quick_row.addWidget(arrow_lbl)

        self._vocab_right_edit = QLineEdit()
        self._vocab_right_edit.setMinimumWidth(0)
        self._vocab_right_edit.setPlaceholderText(tr("vocab.quick_right", self._lang))
        self._bind_placeholder(self._vocab_right_edit, "vocab.quick_right")
        self._vocab_right_edit.returnPressed.connect(self._on_quick_add_vocab)
        quick_row.addWidget(self._vocab_right_edit, stretch=1)

        self._vocab_add_btn = QPushButton(tr("vocab.quick_add", self._lang))
        self._vocab_add_btn.setObjectName("secondary")
        self._vocab_add_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._vocab_add_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._vocab_add_btn, "vocab.quick_add")
        self._vocab_add_btn.clicked.connect(self._on_quick_add_vocab)
        quick_row.addWidget(self._vocab_add_btn)
        vocab_form.addRow(quick_row)

        vocab_box = QVBoxLayout()
        vocab_box.setSpacing(6)
        self._vocab_edit = QTextEdit()
        self._vocab_edit.setMinimumWidth(0)
        self._vocab_edit.setPlainText(self._config.custom_vocabulary)
        self._vocab_edit.setMinimumHeight(230)
        self._vocab_edit.setPlaceholderText(tr("vocab.placeholder", self._lang))
        self._bind_placeholder(self._vocab_edit, "vocab.placeholder")
        vocab_box.addWidget(self._vocab_edit)

        vocab_hint = QLabel(tr("vocab.hint", self._lang))
        vocab_hint.setObjectName("mutedMeta")
        vocab_hint.setWordWrap(True)
        self._bind_text(vocab_hint, "vocab.hint")
        vocab_box.addWidget(vocab_hint)

        self._add_form_row(vocab_form, "vocab.label", vocab_box)
        cards_layout.addWidget(self._vocab_card)
        cards_layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Style & Prompt Page (App-Aware Styles + Base System Prompt)
    # ------------------------------------------------------------------
    def _build_style_tab(self) -> QWidget:
        page, self._style_scroll, cards_layout = self._make_scroll_page(
            "style.title",
            "style.subtitle",
        )

        # Card 1: App-Aware Style Profiles
        self._styles_card, styles_form = self._make_section_card("style.card_hdr")

        self._auto_style_check = QCheckBox(tr("style.auto_check", self._lang))
        self._auto_style_check.setChecked(self._config.auto_style_by_app)
        self._bind_text(self._auto_style_check, "style.auto_check")
        self._auto_style_check.toggled.connect(self._update_auto_style_controls_enabled)
        styles_form.addRow(self._auto_style_check)

        self._messenger_strip_period_check = QCheckBox(
            tr("style.strip_period_check", self._lang)
        )
        self._messenger_strip_period_check.setChecked(self._config.messenger_strip_trailing_period)
        self._bind_text(self._messenger_strip_period_check, "style.strip_period_check")
        styles_form.addRow(self._messenger_strip_period_check)

        self._cat_style_combos: dict[str, QComboBox] = {}
        style_items = get_style_choice_items(self._lang)
        for cat_key, cat_label_key in STYLE_CATEGORY_ROWS:
            combo = _DropdownCombo()
            self._configure_fluid_combo(combo, min_chars=10)
            for style_label, style_key in style_items:
                combo.addItem(style_label, style_key)
            current_style = self._config.category_styles.get(
                cat_key, DEFAULT_CATEGORY_STYLES[cat_key]
            )
            cidx = combo.findData(current_style)
            if cidx >= 0:
                combo.setCurrentIndex(cidx)
            self._cat_style_combos[cat_key] = combo
            self._add_form_row(styles_form, cat_label_key, combo)

        overrides_box = QVBoxLayout()
        overrides_box.setSpacing(4)
        self._app_overrides_edit = QTextEdit()
        self._app_overrides_edit.setMinimumWidth(0)
        self._app_overrides_edit.setMinimumHeight(74)
        self._app_overrides_edit.setMaximumHeight(110)
        self._app_overrides_edit.setPlaceholderText(
            "Antigravity = ai_prompt\nCursor = ai_prompt\nTerminal = raw"
        )
        self._app_overrides_edit.setPlainText(
            format_app_style_overrides(self._config.app_style_overrides)
        )
        overrides_box.addWidget(self._app_overrides_edit)
        overrides_hint = QLabel(tr("style.overrides_hint", self._lang))
        overrides_hint.setObjectName("mutedMeta")
        overrides_hint.setWordWrap(True)
        self._bind_text(overrides_hint, "style.overrides_hint")
        overrides_box.addWidget(overrides_hint)
        style_editor_box = QVBoxLayout()
        style_editor_box.setSpacing(6)
        style_sel_row = QHBoxLayout()
        style_sel_row.setSpacing(8)
        self._edit_style_combo = _DropdownCombo()
        self._configure_fluid_combo(self._edit_style_combo, min_chars=10)
        for style_label, style_key in style_items:
            if style_key != "raw":
                self._edit_style_combo.addItem(style_label, style_key)
        self._edit_style_combo.currentIndexChanged.connect(self._on_edit_style_changed)
        style_sel_row.addWidget(self._edit_style_combo, stretch=1)

        self._reset_style_btn = QPushButton(tr("style.reset_btn", self._lang))
        self._reset_style_btn.setObjectName("secondary")
        self._reset_style_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(self._reset_style_btn, "style.reset_btn")
        self._reset_style_btn.clicked.connect(self._reset_current_style_instruction)
        style_sel_row.addWidget(self._reset_style_btn)
        style_editor_box.addLayout(style_sel_row)

        self._style_instruction_edit = QTextEdit()
        self._style_instruction_edit.setMinimumWidth(0)
        self._style_instruction_edit.setMinimumHeight(88)
        self._style_instruction_edit.setMaximumHeight(130)
        self._load_style_instruction_editor(self._editing_style_key)
        style_editor_box.addWidget(self._style_instruction_edit)

        self._update_auto_style_controls_enabled(self._config.auto_style_by_app)
        cards_layout.addWidget(self._styles_card)

        # Collapsible Advanced Styles & Base LLM Prompt
        style_adv_row = QHBoxLayout()
        style_adv_row.setContentsMargins(0, 4, 0, 0)
        self._style_advanced_toggle_btn = QPushButton(tr("style.advanced_show", self._lang))
        self._style_advanced_toggle_btn.setObjectName("ghostBtn")
        self._style_advanced_toggle_btn.setCheckable(True)
        self._style_advanced_toggle_btn.setChecked(False)
        self._style_advanced_toggle_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._style_advanced_toggle_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._style_advanced_toggle_btn.toggled.connect(self._on_style_advanced_toggled)
        style_adv_row.addWidget(self._style_advanced_toggle_btn)
        style_adv_row.addStretch()
        cards_layout.addLayout(style_adv_row)

        self._style_advanced_panel = QWidget()
        self._style_advanced_panel.setMinimumWidth(0)
        self._style_advanced_panel.setVisible(False)
        style_adv_v = QVBoxLayout(self._style_advanced_panel)
        style_adv_v.setContentsMargins(0, 0, 0, 0)
        style_adv_v.setSpacing(12)

        # Move overrides & instruction editor into Advanced card
        style_rules_card, style_rules_form = self._make_section_card("style.card_hdr")
        self._add_form_row(style_rules_form, "style.overrides_label", overrides_box)
        self._add_form_row(style_rules_form, "style.instruction_label", style_editor_box)
        style_adv_v.addWidget(style_rules_card)

        # Card 2: Base System Prompt (inside Advanced)
        self._base_prompt_card, prompt_form = self._make_section_card("style.base_prompt_hdr")
        prompt_box = QVBoxLayout()
        prompt_box.setSpacing(6)
        self._prompt_edit = QTextEdit()
        self._prompt_edit.setMinimumWidth(0)
        self._prompt_edit.setPlainText(self._config.llm_system_prompt)
        self._prompt_edit.setMinimumHeight(130)
        prompt_box.addWidget(self._prompt_edit)

        reset_prompt_btn = QPushButton(tr("style.reset_prompt_btn", self._lang))
        reset_prompt_btn.setObjectName("secondary")
        reset_prompt_btn.setSizePolicy(QSizePolicy.Policy.Fixed, QSizePolicy.Policy.Fixed)
        self._bind_text(reset_prompt_btn, "style.reset_prompt_btn")
        reset_prompt_btn.clicked.connect(
            lambda: self._prompt_edit.setPlainText(get_default_llm_prompt(self._lang))
        )
        prompt_box.addWidget(reset_prompt_btn, alignment=Qt.AlignmentFlag.AlignRight)
        self._add_form_row(prompt_form, "style.prompt_label", prompt_box)
        style_adv_v.addWidget(self._base_prompt_card)
        cards_layout.addWidget(self._style_advanced_panel)

        cards_layout.addStretch()
        return page

    # ------------------------------------------------------------------
    # Settings Page (ASR, Microphone, LLM Engine & Flow Bar Behavior)
    # ------------------------------------------------------------------

    def _update_auto_style_controls_enabled(self, enabled: bool) -> None:
        enabled = bool(enabled)
        self._messenger_strip_period_check.setEnabled(enabled)
        for combo in self._cat_style_combos.values():
            combo.setEnabled(enabled)
        self._app_overrides_edit.setEnabled(enabled)

    def _load_style_instruction_editor(self, style_key: str) -> None:
        self._editing_style_key = style_key
        text = self._pending_style_instructions.get(style_key) or get_default_style_instruction(
            style_key, self._lang
        )
        self._style_instruction_edit.setPlainText(text)

    def _flush_current_style_instruction(self) -> None:
        key = self._editing_style_key
        if not key or key == "raw":
            return
        text = self._style_instruction_edit.toPlainText().strip()
        if not text or is_builtin_style_instruction(key, text):
            self._pending_style_instructions.pop(key, None)
        else:
            self._pending_style_instructions[key] = text

    def _on_edit_style_changed(self) -> None:
        new_key = self._edit_style_combo.currentData()
        if not new_key or new_key == self._editing_style_key:
            return
        self._flush_current_style_instruction()
        self._load_style_instruction_editor(str(new_key))

    def _on_quick_add_vocab(self) -> None:
        wrong = self._vocab_wrong_edit.text().strip()
        right = self._vocab_right_edit.text().strip()
        if not right:
            return
        entry = f"{wrong} -> {right}" if wrong else right
        existing = self._vocab_edit.toPlainText().rstrip()
        updated = f"{existing}\n{entry}" if existing else entry
        self._vocab_edit.setPlainText(updated)
        self._vocab_wrong_edit.clear()
        self._vocab_right_edit.clear()
        self._save_status.setText(tr("vocab.quick_added", self._lang))
        if hasattr(self, "_mark_dirty"):
            self._mark_dirty()

    def _on_style_advanced_toggled(self, expanded: bool) -> None:
        self._style_advanced_panel.setVisible(bool(expanded))
        self._style_advanced_toggle_btn.setText(
            tr("style.advanced_hide" if expanded else "style.advanced_show", self._lang)
        )

    def _reset_current_style_instruction(self) -> None:
        key = self._editing_style_key
        self._pending_style_instructions.pop(key, None)
        self._style_instruction_edit.setPlainText(
            get_default_style_instruction(key, self._lang)
        )

