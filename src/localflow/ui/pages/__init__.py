"""Modular page mixins for the LocalFlow Hub SettingsWindow."""

from __future__ import annotations

from localflow.ui.pages.history_page import _HistoryTabMixin
from localflow.ui.pages.settings_page import _SettingsTabMixin
from localflow.ui.pages.vocab_style_pages import _VocabStyleTabsMixin

__all__ = [
    "_HistoryTabMixin",
    "_SettingsTabMixin",
    "_VocabStyleTabsMixin",
]
