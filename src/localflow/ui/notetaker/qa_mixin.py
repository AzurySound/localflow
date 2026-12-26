"""AI Q&A chat panel mixin for MeetingNoteWorkspace."""

from __future__ import annotations

import threading

from localflow.i18n import tr
from localflow.notetaker.qa_engine import MeetingQAEngine, QAResult


class _WorkspaceQaMixin:
    """Mixin handling Q&A scope toggle, question submission, and response rendering."""

    def _toggle_qa_scope(self) -> None:
        self._qa_scope = "all" if self._qa_scope == "current" else "current"
        self._update_qa_scope_button()

    def _update_qa_scope_button(self) -> None:
        key = "notetaker.qa.scope_all_short" if self._qa_scope == "all" else "notetaker.qa.scope_this_short"
        self._qa_scope_btn.setText(tr(key, self._lang))

    def _on_what_missed_clicked(self) -> None:
        self._ask_question_text(
            tr("notetaker.qa.what_missed_prompt", self._lang),
            force_current=True,
            plain_bullets=True,
        )

    def _on_ask_ai_submit(self) -> None:
        q = self._qa_input.text().strip()
        if not q:
            return
        self._ask_question_text(q, force_current=False, plain_bullets=False)

    def _ask_question_text(
        self,
        question: str,
        *,
        force_current: bool,
        plain_bullets: bool = False,
    ) -> None:
        llm = self._llm_factory() if self._llm_factory is not None else None
        if llm is None:
            self._qa_card.setVisible(True)
            self._qa_answer.setPlainText(tr("notetaker.llm_unavailable", self._lang))
            return
        target_mid = self._current_meeting_id if (force_current or self._qa_scope == "current") else None
        if (force_current or self._qa_scope == "current") and target_mid is None:
            return

        self._qa_card.setVisible(True)
        self._qa_answer.setPlainText(tr("notetaker.qa.thinking", self._lang))
        self._qa_input.setEnabled(False)
        self._qa_missed_btn.setEnabled(False)
        lang_code = self._lang
        self._qa_plain_mode = plain_bullets

        def _worker() -> None:
            try:
                engine = MeetingQAEngine(self._storage, llm)  # type: ignore[arg-type]
                res = engine.answer_question(
                    question,
                    meeting_id=target_mid,
                    lang=lang_code,
                    plain_bullets=plain_bullets,
                )
                self._qa_done_signal.emit(res, "")
            except Exception as exc:
                self._qa_done_signal.emit(None, str(exc))

        threading.Thread(target=_worker, name="LocalFlow-AskAI", daemon=True).start()

    def _handle_qa_done_ui(self, result: object, err: str) -> None:
        self._qa_input.setEnabled(True)
        self._qa_missed_btn.setEnabled(True)
        if err:
            self._qa_answer.setPlainText(err)
            return
        if isinstance(result, QAResult):
            text = result.answer
            if not getattr(self, "_qa_plain_mode", False):
                cites = ", ".join(f"[{c.title} · {c.date_label}]" for c in result.citations)
                if cites:
                    text += f"\n\nSources: {cites}"
            self._qa_answer.setPlainText(text)
            self._qa_input.clear()

