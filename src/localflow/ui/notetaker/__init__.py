"""Modular Notetaker UI components for LocalFlow."""

from __future__ import annotations

from localflow.ui.notetaker.dialogs import ShortMeetingModal
from localflow.ui.notetaker.side_window import MeetingSideWindow
from localflow.ui.notetaker.transcript_browser import _TranscriptBrowser
from localflow.ui.notetaker.widgets import (
    LiveWaveIcon,
    SummaryProgressCard,
    _ActionItemRow,
    _SpeechBubble,
)
from localflow.ui.notetaker.workspace import MeetingNoteWorkspace

__all__ = [
    "LiveWaveIcon",
    "MeetingNoteWorkspace",
    "MeetingSideWindow",
    "ShortMeetingModal",
    "SummaryProgressCard",
    "_ActionItemRow",
    "_SpeechBubble",
    "_TranscriptBrowser",
]
