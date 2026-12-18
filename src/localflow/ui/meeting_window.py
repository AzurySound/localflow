"""Backward-compatible re-exports for the modularized Notetaker UI package."""

from __future__ import annotations

from PySide6.QtWidgets import QMenu

from localflow.ui.notetaker import (
    LiveWaveIcon,
    MeetingNoteWorkspace,
    MeetingSideWindow,
    ShortMeetingModal,
    SummaryProgressCard,
    _ActionItemRow,
    _SpeechBubble,
    _TranscriptBrowser,
)

__all__ = [
    "LiveWaveIcon",
    "MeetingNoteWorkspace",
    "MeetingSideWindow",
    "QMenu",
    "ShortMeetingModal",
    "SummaryProgressCard",
    "_ActionItemRow",
    "_SpeechBubble",
    "_TranscriptBrowser",
]
