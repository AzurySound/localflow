"""Shared state enum and Qt worker helper for LocalFlow controllers."""

from __future__ import annotations

from enum import StrEnum

from PySide6.QtCore import QRunnable


class AppState(StrEnum):
    IDLE = "idle"
    RECORDING = "recording"
    TRANSCRIBING = "transcribing"
    POLISHING = "polishing"


class _FnWorker(QRunnable):
    def __init__(self, fn) -> None:
        super().__init__()
        self._fn = fn

    def run(self) -> None:
        self._fn()
