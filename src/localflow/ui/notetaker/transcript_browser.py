"""Virtualized single-document transcript browser for LocalFlow Notetaker."""

from __future__ import annotations

from PySide6.QtCore import QPoint, Qt, Signal
from PySide6.QtGui import QCursor
from PySide6.QtWidgets import QFrame, QTextBrowser, QWidget


class _TranscriptBrowser(QTextBrowser):
    """Single-document transcript view supporting fast 1000+ utterance rendering & right-click editing."""

    speaker_context_requested = Signal(str, QPoint)  # speaker_key, global_pos
    utterance_context_requested = Signal(int, str, QPoint)  # utterance_id, speaker_key, global_pos

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setReadOnly(True)
        self.setOpenLinks(False)
        self.setOpenExternalLinks(False)
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        self.setStyleSheet("QTextBrowser { background: transparent; border: none; }")
        self.document().setDocumentMargin(4.0)
        self._block_utterance_map: dict[int, tuple[int, str]] = {}
        self.anchorClicked.connect(self._on_anchor_clicked)

    def clear_utterance_map(self) -> None:
        self._block_utterance_map.clear()

    def set_block_utterance(self, block_num: int, utt_id: int, speaker_key: str) -> None:
        self._block_utterance_map[block_num] = (utt_id, speaker_key)

    def _on_anchor_clicked(self, url) -> None:  # noqa: ANN001
        raw = url.toString()
        if raw.startswith("spk:"):
            self.speaker_context_requested.emit(raw[4:], QCursor.pos())

    def contextMenuEvent(self, event) -> None:  # type: ignore[override]
        anchor = self.anchorAt(event.pos())
        if anchor.startswith("spk:"):
            self.speaker_context_requested.emit(anchor[4:], event.globalPos())
            event.accept()
            return
        block_num = self.cursorForPosition(event.pos()).blockNumber()
        hit = self._block_utterance_map.get(block_num)
        if hit is not None:
            utt_id, spk_key = hit
            self.utterance_context_requested.emit(utt_id, spk_key, event.globalPos())
            event.accept()
            return
        super().contextMenuEvent(event)
