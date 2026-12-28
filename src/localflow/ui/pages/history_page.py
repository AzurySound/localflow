"""History tab & inspector mixin for LocalFlow Hub SettingsWindow."""

from __future__ import annotations

import difflib
import html
import sys
import threading
from datetime import datetime

from PySide6.QtCore import Qt
from PySide6.QtGui import QKeySequence, QShortcut
from PySide6.QtWidgets import (
    QAbstractItemView,
    QApplication,
    QButtonGroup,
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QListWidget,
    QListWidgetItem,
    QMenu,
    QMessageBox,
    QPushButton,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from localflow.config import save_config
from localflow.i18n import tr
from localflow.insights import tokenize_words
from localflow.llm.embedded_polisher import EmbeddedLlamaPolisher
from localflow.llm.ollama_polisher import OllamaPolisher
from localflow.styles import STYLE_PROFILES, get_style_label
from localflow.ui.hub_widgets import _NoWheelSpinBox
from localflow.ui.theme import (
    apply_windows_titlebar_theme,
    build_dialog_stylesheet,
    build_menu_stylesheet,
)
from localflow.ui.widgets import DropdownCombo as _DropdownCombo
from localflow.vocabulary import parse_vocabulary


class _HistoryTabMixin:
    """Mixin providing History tab UI, filtering, retention, diff, and re-polishing."""

    def _build_history_tab(self) -> QWidget:
        w = QWidget()
        root = QHBoxLayout(w)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Left/center column: feed
        feed = QWidget()
        feed.setMinimumWidth(370)
        layout = QVBoxLayout(feed)
        layout.setContentsMargins(18, 20, 16, 18)
        layout.setSpacing(10)

        header = QHBoxLayout()
        title = QLabel(tr("history.title", self._lang))
        title.setObjectName("pageTitle")
        self._bind_text(title, "history.title")
        header.addWidget(title)
        header.addStretch()

        refresh_btn = QPushButton(tr("history.refresh", self._lang))
        refresh_btn.setObjectName("secondary")
        self._bind_text(refresh_btn, "history.refresh")
        refresh_btn.clicked.connect(self.refresh_history)
        header.addWidget(refresh_btn)

        self._delete_selected_btn = QPushButton(tr("history.delete", self._lang))
        self._delete_selected_btn.setObjectName("secondary")
        self._delete_selected_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._delete_selected_btn.setEnabled(False)
        self._delete_selected_btn.setToolTip(tr("history.delete_tooltip", self._lang))
        self._bind_tooltip(self._delete_selected_btn, "history.delete_tooltip")
        self._delete_selected_btn.clicked.connect(self._delete_selected_history)
        header.addWidget(self._delete_selected_btn)

        self._clear_history_btn = QPushButton(tr("history.clear", self._lang))
        self._clear_history_btn.setObjectName("ghostBtn")
        self._clear_history_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._clear_history_btn, "history.clear")
        self._clear_history_btn.clicked.connect(self._clear_history)
        header.addWidget(self._clear_history_btn)
        layout.addLayout(header)

        # Underline filter bar + inline search (mirroring Past notes | Shared | Search)
        filter_row = QHBoxLayout()
        filter_row.setSpacing(0)
        self._filter_group = QButtonGroup(self)
        self._filter_group.setExclusive(True)

        for key, label_key in (
            ("all", "history.filter_all"),
            ("llm", "history.filter_llm"),
            ("raw", "history.filter_raw"),
        ):
            btn = QPushButton(tr(label_key, self._lang))
            btn.setObjectName("filterTab")
            btn.setCheckable(True)
            btn.setChecked(key == "all")
            btn.setCursor(Qt.CursorShape.PointingHandCursor)
            self._bind_text(btn, label_key)
            btn.clicked.connect(lambda checked, m=key: checked and self._set_history_filter_mode(m))
            self._filter_group.addButton(btn)
            filter_row.addWidget(btn)

        filter_row.addStretch()

        self._history_search = QLineEdit()
        self._history_search.setPlaceholderText(tr("history.search_placeholder", self._lang))
        self._bind_placeholder(self._history_search, "history.search_placeholder")
        self._history_search.setClearButtonEnabled(True)
        self._history_search.setMinimumWidth(96)
        self._history_search.setMaximumWidth(185)
        self._history_search.textChanged.connect(self._apply_history_filter)
        filter_row.addWidget(self._history_search)
        layout.addLayout(filter_row)

        # Auto-delete rule (Minutes / Hours / Days) + Soft/Hard delete toggle (stacked cleanly for narrow windows)
        retention_box = QVBoxLayout()
        retention_box.setContentsMargins(0, 0, 0, 0)
        retention_box.setSpacing(6)

        retention_row = QHBoxLayout()
        retention_row.setContentsMargins(0, 0, 0, 0)
        retention_row.setSpacing(8)
        self._auto_delete_check = QCheckBox(tr("history.auto_delete_check", self._lang))
        self._auto_delete_check.setChecked(self._config.history_auto_delete_enabled)
        self._bind_text(self._auto_delete_check, "history.auto_delete_check")
        self._auto_delete_check.toggled.connect(self._on_history_retention_controls_changed)
        retention_row.addWidget(self._auto_delete_check)

        self._auto_delete_spin = _NoWheelSpinBox()
        self._auto_delete_spin.setRange(1, 36500)
        self._auto_delete_spin.setFixedWidth(68)
        self._auto_delete_spin.setValue(self._config.history_auto_delete_value)
        self._auto_delete_spin.valueChanged.connect(self._on_history_retention_controls_changed)
        retention_row.addWidget(self._auto_delete_spin)

        self._auto_delete_unit_combo = _DropdownCombo()
        self._auto_delete_unit_combo.setFixedWidth(104)
        for lbl, key in self._get_auto_delete_unit_items(self._lang):
            self._auto_delete_unit_combo.addItem(lbl, key)
        u_idx = self._auto_delete_unit_combo.findData(self._config.history_auto_delete_unit)
        self._auto_delete_unit_combo.setCurrentIndex(u_idx if u_idx >= 0 else 2)
        self._auto_delete_unit_combo.currentIndexChanged.connect(
            self._on_history_retention_controls_changed
        )
        retention_row.addWidget(self._auto_delete_unit_combo)
        retention_row.addStretch()
        retention_box.addLayout(retention_row)

        hard_row = QHBoxLayout()
        hard_row.setContentsMargins(0, 0, 0, 0)
        hard_row.setSpacing(8)
        self._hard_delete_check = QCheckBox(tr("history.hard_delete_check", self._lang))
        self._hard_delete_check.setChecked(self._config.history_hard_delete)
        self._hard_delete_check.setToolTip(tr("history.hard_delete_tooltip", self._lang))
        self._bind_text(self._hard_delete_check, "history.hard_delete_check")
        self._bind_tooltip(self._hard_delete_check, "history.hard_delete_tooltip")
        self._hard_delete_check.toggled.connect(self._on_history_retention_controls_changed)
        hard_row.addWidget(self._hard_delete_check)
        hard_row.addStretch()
        retention_box.addLayout(hard_row)

        layout.addLayout(retention_box)

        divider = QFrame()
        divider.setObjectName("divider")
        layout.addWidget(divider)

        self._history_stats_label = QLabel(tr("history.stats", self._lang, count=0, words=0))
        self._history_stats_label.setObjectName("sectionHeader")
        layout.addWidget(self._history_stats_label)

        self._history_list = QListWidget()
        self._history_list.setObjectName("historyList")
        self._history_list.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
        self._history_list.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self._history_list.setWordWrap(True)
        self._history_list.setTextElideMode(Qt.TextElideMode.ElideRight)
        self._history_list.setSpacing(2)
        self._history_list.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
        self._history_list.customContextMenuRequested.connect(self._on_history_context_menu)
        self._history_list.itemDoubleClicked.connect(self._copy_selected_history)
        self._history_list.currentItemChanged.connect(self._on_history_selected)
        self._history_list.itemSelectionChanged.connect(self._on_history_selection_changed)
        del_shortcut = QShortcut(QKeySequence.StandardKey.Delete, self._history_list)
        del_shortcut.setContext(Qt.ShortcutContext.WidgetWithChildrenShortcut)
        del_shortcut.activated.connect(self._delete_selected_history)
        layout.addWidget(self._history_list, stretch=1)

        root.addWidget(feed, stretch=3)

        # Right inspector panel (matching Wispr Flow right column)
        inspector = QFrame()
        inspector.setObjectName("inspectorPane")
        inspector.setMinimumWidth(185)
        inspector.setMaximumWidth(268)
        ins_layout = QVBoxLayout(inspector)
        ins_layout.setContentsMargins(18, 22, 18, 18)
        ins_layout.setSpacing(10)

        self._inspector_title = QLabel(tr("history.inspector_title", self._lang))
        self._inspector_title.setObjectName("inspectorTitle")
        ins_layout.addWidget(self._inspector_title)

        self._inspector_meta = QLabel(tr("history.inspector_empty_meta", self._lang))
        self._inspector_meta.setObjectName("mutedMeta")
        self._inspector_meta.setWordWrap(True)
        ins_layout.addWidget(self._inspector_meta)

        ins_div = QFrame()
        ins_div.setObjectName("divider")
        ins_layout.addWidget(ins_div)

        overview_hdr = QLabel(tr("history.inspector_overview", self._lang))
        overview_hdr.setObjectName("sectionHeader")
        self._bind_text(overview_hdr, "history.inspector_overview")
        ins_layout.addWidget(overview_hdr)

        self._raw_preview = QTextEdit()
        self._raw_preview.setObjectName("inspectorText")
        self._raw_preview.setReadOnly(True)
        self._raw_preview.setPlaceholderText(tr("history.inspector_placeholder", self._lang))
        self._bind_placeholder(self._raw_preview, "history.inspector_placeholder")
        ins_layout.addWidget(self._raw_preview, stretch=1)

        copy_btn = QPushButton(tr("history.copy_text", self._lang))
        copy_btn.setObjectName("primaryBtn")
        copy_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(copy_btn, "history.copy_text")
        copy_btn.clicked.connect(self._copy_selected_history)
        ins_layout.addWidget(copy_btn)

        self._rerun_cleanup_btn = QPushButton(tr("history.rerun_cleanup", self._lang))
        self._rerun_cleanup_btn.setObjectName("secondaryBtn")
        self._rerun_cleanup_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._rerun_cleanup_btn.setEnabled(False)
        self._bind_text(self._rerun_cleanup_btn, "history.rerun_cleanup")
        self._rerun_cleanup_btn.clicked.connect(self._rerun_selected_cleanup)
        ins_layout.addWidget(self._rerun_cleanup_btn)

        self._add_to_vocab_btn = QPushButton(tr("history.add_to_vocab", self._lang))
        self._add_to_vocab_btn.setObjectName("ghostBtn")
        self._add_to_vocab_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self._bind_text(self._add_to_vocab_btn, "history.add_to_vocab")
        self._add_to_vocab_btn.clicked.connect(self._send_selection_to_vocab)
        ins_layout.addWidget(self._add_to_vocab_btn)

        root.addWidget(inspector)
        return w

    def _send_selection_to_vocab(self) -> None:
        cursor = self._raw_preview.textCursor()
        selected = cursor.selectedText().replace("\u2029", " ").strip()
        self._navigate_to("vocab")
        if selected:
            self._vocab_wrong_edit.setText(selected)
            self._vocab_right_edit.setFocus()
        else:
            self._vocab_right_edit.setFocus()

    @staticmethod
    def _get_auto_delete_unit_items(lang: str | None = None) -> list[tuple[str, str]]:
        return [
            (tr("history.unit_minutes", lang), "minutes"),
            (tr("history.unit_hours", lang), "hours"),
            (tr("history.unit_days", lang), "days"),
        ]

    def _confirm_auto_delete_enable(self, count: int, *, hard: bool = False) -> bool:
        info_key = (
            "history.confirm_delete_info_hard"
            if hard
            else "history.confirm_delete_info_soft"
        )
        return self._confirm_delete_dialog(
            tr("history.confirm_autodelete_title", self._lang),
            tr("history.confirm_autodelete_text", self._lang, count=count),
            tr(info_key, self._lang),
            tr("history.delete", self._lang),
        )

    def _on_history_retention_controls_changed(self, *_args) -> None:
        was_enabled = self._config.history_auto_delete_enabled
        enabled = self._auto_delete_check.isChecked()
        val = int(self._auto_delete_spin.value())
        unit = str(self._auto_delete_unit_combo.currentData() or "days")
        if unit not in ("minutes", "hours", "days"):
            unit = "days"
        hard = self._hard_delete_check.isChecked()

        # When turning auto-delete ON, warn if existing records will be deleted immediately
        if enabled and not was_enabled:
            pending = self._storage.count_auto_cleanup(
                enabled=True,
                value=val,
                unit=unit,
                hard=hard,
            )
            if pending > 0 and not self._confirm_auto_delete_enable(pending, hard=hard):
                self._auto_delete_check.blockSignals(True)
                self._auto_delete_check.setChecked(False)
                self._auto_delete_check.blockSignals(False)
                return

        self._config = self._config.model_copy(
            update={
                "history_auto_delete_enabled": enabled,
                "history_auto_delete_value": val,
                "history_auto_delete_unit": unit,  # type: ignore[typeddict-item]
                "history_hard_delete": hard,
            }
        )
        try:
            sw_mod = sys.modules.get("localflow.ui.settings_window")
            save_fn = getattr(sw_mod, "save_config", save_config) if sw_mod is not None else save_config
            save_fn(self._config)
        except Exception:
            pass
        self.history_retention_changed.emit(self._config)
        if enabled:
            self.refresh_history()
            if self._config.history_hard_delete:
                self.refresh_insights()

    def _set_history_filter_mode(self, mode: str) -> None:
        self._history_filter_mode = mode
        self._apply_history_filter(self._history_search.text())

    def _update_history_stats_label(self) -> None:
        total_words = sum(len(tokenize_words(e.final_text)) for e in self._history_entries)
        self._history_stats_label.setText(
            tr("history.stats", self._lang, count=len(self._history_entries), words=total_words)
        )

    def refresh_history(self) -> None:
        if self._config.history_auto_delete_enabled:
            removed = self._storage.apply_auto_cleanup(
                enabled=self._config.history_auto_delete_enabled,
                value=self._config.history_auto_delete_value,
                unit=self._config.history_auto_delete_unit,
                hard=self._config.history_hard_delete,
            )
            if removed > 0 and self._config.history_hard_delete:
                self.refresh_insights()
        self._history_entries = self._storage.list_recent(limit=200)
        self._clear_history_btn.setEnabled(bool(self._history_entries))
        self._update_history_stats_label()
        self._apply_history_filter(self._history_search.text())

    def _apply_history_filter(self, query: str) -> None:
        self._history_list.clear()
        self._raw_preview.clear()
        self._inspector_title.setText(tr("history.inspector_title", self._lang))
        self._inspector_meta.setText(tr("history.inspector_empty_meta", self._lang))
        self._delete_selected_btn.setEnabled(False)
        self._delete_selected_btn.setText(tr("history.delete", self._lang))
        needle = query.strip().lower()
        for entry in self._history_entries:
            if self._history_filter_mode == "llm" and not entry.used_llm:
                continue
            if self._history_filter_mode == "raw" and entry.used_llm:
                continue
            if needle and needle not in entry.final_text.lower() and needle not in entry.raw_text.lower():
                continue
            try:
                dt = datetime.fromisoformat(entry.created_at).astimezone()
                ts = dt.strftime("%d.%m %H:%M")
            except Exception:
                ts = entry.created_at[:16]
            badge = "✨ LLM" if entry.used_llm else "RAW"
            style_lbl = get_style_label(entry.style_profile, self._lang)
            meta_parts = [ts, f"{entry.duration_sec:.1f}s", badge]
            if style_lbl and entry.style_profile not in ("default", "raw"):
                meta_parts.append(style_lbl)
            elif entry.app_name:
                meta_parts.append(entry.app_name)
            preview = " ".join(entry.final_text.split())
            if len(preview) > 84:
                preview = preview[:83].rstrip() + "…"
            item = QListWidgetItem(f"{preview}\n" + "  ·  ".join(meta_parts))
            item.setData(Qt.ItemDataRole.UserRole, entry)
            self._history_list.addItem(item)
        if self._history_list.count() > 0:
            self._history_list.setCurrentRow(0)

    def _on_history_selection_changed(self) -> None:
        selected = self._history_list.selectedItems()
        count = len(selected)
        self._delete_selected_btn.setEnabled(count > 0)
        self._delete_selected_btn.setText(
            tr("history.delete_count", self._lang, count=count)
            if count > 1
            else tr("history.delete", self._lang)
        )

        if count == 0:
            self._raw_preview.clear()
            self._rerun_cleanup_btn.setEnabled(False)
            self._inspector_title.setText(tr("history.inspector_title", self._lang))
            self._inspector_meta.setText(tr("history.inspector_empty_meta", self._lang))
            return

        if count > 1:
            entries = [item.data(Qt.ItemDataRole.UserRole) for item in selected]
            total_sec = sum(e.duration_sec for e in entries)
            total_words = sum(len(tokenize_words(e.final_text)) for e in entries)
            self._rerun_cleanup_btn.setEnabled(False)
            self._inspector_title.setText(tr("history.multi_title", self._lang, count=count))
            self._inspector_meta.setText(
                tr("history.multi_meta", self._lang, words=total_words, sec=total_sec)
            )
            self._raw_preview.setPlainText(tr("history.multi_hint", self._lang))
            return

        self._on_history_selected(selected[0])

    def _on_history_selected(self, current: QListWidgetItem | None) -> None:
        if len(self._history_list.selectedItems()) > 1:
            return
        if current is None:
            self._raw_preview.clear()
            self._rerun_cleanup_btn.setEnabled(False)
            self._inspector_title.setText(tr("history.inspector_title", self._lang))
            self._inspector_meta.setText(tr("history.inspector_empty_meta", self._lang))
            return
        entry = current.data(Qt.ItemDataRole.UserRole)
        self._rerun_cleanup_btn.setEnabled(bool(not entry.is_command and entry.raw_text.strip()))
        try:
            dt = datetime.fromisoformat(entry.created_at).astimezone()
            ts = dt.strftime("%d.%m.%Y · %H:%M")
        except Exception:
            ts = entry.created_at[:16]
        model_info = entry.llm_model if entry.used_llm and entry.llm_model else "RAW ASR"
        self._inspector_title.setText(
            tr("history.type_command", self._lang)
            if entry.is_command
            else (
                tr("history.type_dictation", self._lang)
                if entry.used_llm
                else tr("history.type_raw", self._lang)
            )
        )
        meta_bits = [ts, f"{entry.duration_sec:.1f}s", model_info]
        if entry.app_name:
            meta_bits.append(entry.app_name)
        style_lbl = get_style_label(entry.style_profile, self._lang)
        if style_lbl:
            meta_bits.append(tr("history.meta_style", self._lang, label=style_lbl))
        self._inspector_meta.setText(" · ".join(meta_bits))
        if not entry.is_command and entry.raw_text.strip() != entry.final_text.strip():
            self._raw_preview.setHtml(
                self.format_history_inspector_html(
                    entry.raw_text,
                    entry.final_text,
                    lang=self._lang,
                    theme=self._resolved_theme,
                )
            )
        else:
            self._raw_preview.setPlainText(
                tr("history.preview_body", self._lang, final=entry.final_text, raw=entry.raw_text)
            )

    @staticmethod
    def format_history_inspector_html(
        raw_text: str,
        final_text: str,
        *,
        lang: str,
        theme: str,
    ) -> str:
        """Render Final text, inline word-level diff, and Raw ASR as clean themed HTML."""
        is_light = theme == "light"
        hdr_color = "#52525b" if is_light else "#a1a1aa"
        body_color = "#111113" if is_light else "#f4f4f5"
        del_bg = "#fee2e2" if is_light else "#451a1a"
        del_fg = "#b91c1c" if is_light else "#fca5a5"
        ins_bg = "#dcfce7" if is_light else "#143322"
        ins_fg = "#15803d" if is_light else "#86efac"

        raw_tokens = raw_text.split()
        final_tokens = final_text.split()
        matcher = difflib.SequenceMatcher(None, raw_tokens, final_tokens, autojunk=False)
        diff_parts: list[str] = []
        for tag, i1, i2, j1, j2 in matcher.get_opcodes():
            if tag == "equal":
                diff_parts.append(html.escape(" ".join(final_tokens[j1:j2])))
            elif tag in ("replace", "delete"):
                removed = html.escape(" ".join(raw_tokens[i1:i2]))
                diff_parts.append(
                    f'<span style="background:{del_bg};color:{del_fg};text-decoration:line-through;">'
                    f"{removed}</span>"
                )
                if tag == "replace":
                    added = html.escape(" ".join(final_tokens[j1:j2]))
                    diff_parts.append(
                        f'<span style="background:{ins_bg};color:{ins_fg};">{added}</span>'
                    )
            elif tag == "insert":
                added = html.escape(" ".join(final_tokens[j1:j2]))
                diff_parts.append(
                    f'<span style="background:{ins_bg};color:{ins_fg};">{added}</span>'
                )

        diff_html = " ".join(p for p in diff_parts if p)
        final_label = "Итоговый текст:" if lang == "ru" else "Final text:"
        raw_label = "Сырой ASR:" if lang == "ru" else "Raw ASR:"
        diff_label = tr("history.diff_label", lang) + ":"

        return (
            f'<div style="color:{body_color};font-size:12.5px;line-height:1.45;">'
            f'<div style="color:{hdr_color};font-weight:600;margin-bottom:2px;">{html.escape(final_label)}</div>'
            f'<div style="margin-bottom:10px;">{html.escape(final_text)}</div>'
            f'<div style="color:{hdr_color};font-weight:600;margin-bottom:2px;">{html.escape(diff_label)}</div>'
            f'<div style="margin-bottom:10px;">{diff_html}</div>'
            f'<div style="color:{hdr_color};font-weight:600;margin-bottom:2px;">{html.escape(raw_label)}</div>'
            f"<div>{html.escape(raw_text)}</div>"
            f"</div>"
        )

    def _rerun_selected_cleanup(self) -> None:
        item = self._history_list.currentItem()
        if item is None:
            return
        entry = item.data(Qt.ItemDataRole.UserRole)
        if entry is None or entry.is_command or not entry.raw_text.strip():
            return

        self._rerun_cleanup_btn.setEnabled(False)
        self._rerun_cleanup_btn.setText(tr("history.rerun_busy", self._lang))
        cfg = self._config
        lang = self._lang
        entry_id = int(entry.id)
        raw_text = entry.raw_text
        style_key = entry.style_profile if entry.style_profile in STYLE_PROFILES else "default"
        base_profile = STYLE_PROFILES[style_key]  # type: ignore[index]
        custom_instr = (cfg.style_custom_instructions or {}).get(style_key, "").strip()
        if custom_instr:
            from localflow.styles import StyleProfile

            style_profile = StyleProfile(
                key=base_profile.key,
                label=base_profile.label,
                pill_label=base_profile.pill_label,
                use_llm=True,
                temperature=base_profile.temperature,
                strip_trailing_period=base_profile.strip_trailing_period,
                instruction=custom_instr,
            )
        elif not base_profile.use_llm:
            style_profile = STYLE_PROFILES["default"]
        else:
            style_profile = base_profile

        def _work() -> None:
            vocab = parse_vocabulary(cfg.custom_vocabulary)
            if cfg.llm_backend == "embedded":
                polisher = EmbeddedLlamaPolisher(
                    model_id=cfg.embedded_llm_model_id,
                    custom_model_path=cfg.embedded_llm_custom_path,
                    system_prompt=cfg.llm_system_prompt,
                    timeout_sec=cfg.ollama_timeout_sec,
                    keep_alive=cfg.ollama_keep_alive,
                    num_ctx=cfg.ollama_num_ctx,
                    num_gpu=cfg.ollama_num_gpu,
                    vocabulary=vocab,
                    lang=lang,
                )
            else:
                polisher = OllamaPolisher(
                    base_url=cfg.ollama_url,
                    model=cfg.ollama_model,
                    system_prompt=cfg.llm_system_prompt,
                    timeout_sec=cfg.ollama_timeout_sec,
                    keep_alive=cfg.ollama_keep_alive,
                    num_ctx=cfg.ollama_num_ctx,
                    num_gpu=cfg.ollama_num_gpu,
                    vocabulary=vocab,
                    lang=lang,
                )
            try:
                res = polisher.polish(raw_text, style_profile=style_profile)
                if res.error and not res.used_llm:
                    self._rerun_failed.emit(entry_id, res.error)
                else:
                    self._rerun_finished.emit(entry_id, res)
            except Exception as exc:
                self._rerun_failed.emit(entry_id, str(exc))
            finally:
                polisher.close()

        threading.Thread(target=_work, daemon=True).start()

    def _on_rerun_cleanup_finished(self, entry_id: int, res: object) -> None:
        self._rerun_cleanup_btn.setText(tr("history.rerun_cleanup", self._lang))
        from localflow.llm.ollama_polisher import PolishResult

        if isinstance(res, PolishResult):
            model_name = (
                self._config.embedded_llm_model_id
                if self._config.llm_backend == "embedded"
                else self._config.ollama_model
            )
            self._storage.update_entry_cleanup(
                entry_id,
                final_text=res.text,
                llm_model=model_name if res.used_llm else None,
                used_llm=res.used_llm,
            )
            self.refresh_history()
            for row in range(self._history_list.count()):
                it = self._history_list.item(row)
                ent = it.data(Qt.ItemDataRole.UserRole) if it is not None else None
                if ent is not None and int(ent.id) == entry_id:
                    self._history_list.setCurrentRow(row)
                    break
        self._rerun_cleanup_btn.setEnabled(True)

    def _on_rerun_cleanup_failed(self, _entry_id: int, err: str) -> None:
        self._rerun_cleanup_btn.setText(tr("history.rerun_cleanup", self._lang))
        self._rerun_cleanup_btn.setEnabled(True)
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setWindowTitle(tr("history.rerun_cleanup", self._lang))
        box.setText(err)
        box.setStyleSheet(build_dialog_stylesheet(self._resolved_theme))
        apply_windows_titlebar_theme(box, self._resolved_theme)
        box.exec()

    def _on_history_context_menu(self, pos) -> None:
        item = self._history_list.itemAt(pos)
        if item is not None and not item.isSelected():
            self._history_list.setCurrentItem(item)
        selected = self._history_list.selectedItems()
        if not selected:
            return
        menu = QMenu(self)
        menu.setStyleSheet(build_menu_stylesheet(self._resolved_theme))
        if len(selected) == 1:
            copy_act = menu.addAction(tr("history.ctx_copy", self._lang))
            copy_act.triggered.connect(self._copy_selected_history)
        del_label = (
            tr("history.ctx_delete_many", self._lang, count=len(selected))
            if len(selected) > 1
            else tr("history.ctx_delete_one", self._lang)
        )
        del_act = menu.addAction(del_label)
        del_act.triggered.connect(self._delete_selected_history)
        menu.exec(self._history_list.viewport().mapToGlobal(pos))

    def _copy_selected_history(self) -> None:
        item = self._history_list.currentItem()
        if item is None:
            return
        entry = item.data(Qt.ItemDataRole.UserRole)
        QApplication.clipboard().setText(entry.final_text)

    def _confirm_delete_dialog(
        self, title: str, text: str, info_text: str, confirm_label: str
    ) -> bool:
        box = QMessageBox(self)
        box.setWindowTitle(title)
        box.setIcon(QMessageBox.Icon.Warning)
        box.setText(text)
        box.setInformativeText(info_text)
        cancel_btn = box.addButton(tr("common.cancel", self._lang), QMessageBox.ButtonRole.RejectRole)
        confirm_btn = box.addButton(confirm_label, QMessageBox.ButtonRole.DestructiveRole)
        cancel_btn.setObjectName("secondary")
        confirm_btn.setObjectName("dangerBtn")
        cancel_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        confirm_btn.setCursor(Qt.CursorShape.PointingHandCursor)
        box.setDefaultButton(cancel_btn)
        box.setEscapeButton(cancel_btn)
        box.setStyleSheet(build_dialog_stylesheet(self._resolved_theme))
        apply_windows_titlebar_theme(box, self._resolved_theme)
        box.exec()
        return box.clickedButton() is confirm_btn

    def _confirm_delete_entries(self, count: int, *, hard: bool | None = None) -> bool:
        use_hard = self._hard_delete_check.isChecked() if hard is None else bool(hard)
        text = (
            tr("history.confirm_delete_one", self._lang)
            if count == 1
            else tr("history.confirm_delete_many", self._lang, count=count)
        )
        info_key = (
            "history.confirm_delete_info_hard"
            if use_hard
            else "history.confirm_delete_info_soft"
        )
        return self._confirm_delete_dialog(
            tr("history.confirm_delete_title", self._lang),
            text,
            tr(info_key, self._lang),
            tr("history.delete", self._lang),
        )

    def _delete_selected_history(self) -> None:
        selected = self._history_list.selectedItems()
        if not selected:
            return
        rows = sorted(self._history_list.row(item) for item in selected)
        entry_ids = [item.data(Qt.ItemDataRole.UserRole).id for item in selected]
        hard = self._hard_delete_check.isChecked()
        if not self._confirm_delete_entries(len(entry_ids)):
            return
        self._storage.delete_entries(entry_ids, hard=hard)
        self.refresh_history()
        self.refresh_insights()
        if self._history_list.count() > 0:
            target_row = min(rows[0], self._history_list.count() - 1)
            self._history_list.setCurrentRow(target_row)

    def _confirm_clear_history(self, count: int, *, hard: bool | None = None) -> bool:
        use_hard = self._hard_delete_check.isChecked() if hard is None else bool(hard)
        info_key = (
            "history.confirm_clear_info_hard"
            if use_hard
            else "history.confirm_clear_info_soft"
        )
        return self._confirm_delete_dialog(
            tr("history.confirm_clear_title", self._lang),
            tr("history.confirm_clear_text", self._lang, count=count),
            tr(info_key, self._lang),
            tr("history.clear", self._lang),
        )

    def _clear_history(self) -> None:
        hard = self._hard_delete_check.isChecked()
        count = len(self._history_entries) or (
            len(self._storage.list_all(include_deleted=True))
            if hard
            else len(self._storage.list_recent(limit=2000))
        )
        if count == 0:
            return
        if not self._confirm_clear_history(count):
            return
        self._storage.clear(hard=hard)
        self.refresh_history()
        self.refresh_insights()

