"""Standalone embedded LLM polisher backed by a managed llama-server.exe process."""

from __future__ import annotations

import threading
from pathlib import Path

import httpx

from localflow.llm.base_polisher import (
    BasePolisher,
    build_chat_messages,
    raise_for_http_error,
)
from localflow.llm.llama_server import LlamaServerManager
from localflow.llm.model_catalog import (
    EMBEDDED_LLM_MODELS,
    find_llama_server_binary,
    get_model_path,
)
from localflow.vocabulary import ParsedVocabulary


class EmbeddedLlamaPolisher(BasePolisher):
    """Drop-in polisher matching OllamaPolisher's API using local llama-server + GGUF."""

    def __init__(
        self,
        *,
        model_id: str = "qwen25-1.5b",
        custom_model_path: str = "",
        system_prompt: str = "",
        timeout_sec: float = 45.0,
        keep_alive: str = "10m",
        num_ctx: int = 4096,
        num_gpu: int | None = None,
        vocabulary: ParsedVocabulary | str | None = None,
        lang: str | None = None,
        base_dir: Path | None = None,
        server_manager: LlamaServerManager | None = None,
        client: httpx.Client | None = None,
    ) -> None:
        super().__init__(
            system_prompt=system_prompt,
            timeout_sec=timeout_sec,
            keep_alive=keep_alive,
            num_ctx=num_ctx,
            num_gpu=num_gpu,
            vocabulary=vocabulary,
            lang=lang,
            client=client,
        )
        self.model_id = model_id
        self.custom_model_path = custom_model_path
        self._base_dir = base_dir
        self._lock = threading.Lock()
        self._manager = server_manager
        self._owns_manager = server_manager is None

    def _get_or_create_manager(self) -> LlamaServerManager:
        with self._lock:
            if self._manager is not None:
                return self._manager
            binary = find_llama_server_binary(self._base_dir)
            if binary is None:
                raise FileNotFoundError(
                    "Embedded LLM engine is not installed — open Settings"
                )
            model_path = get_model_path(
                self.model_id,
                custom_path=self.custom_model_path,
                base_dir=self._base_dir,
            )
            if model_path is None or not model_path.is_file():
                raise FileNotFoundError(
                    "Embedded model is not downloaded — download a model in Settings"
                )
            self._manager = LlamaServerManager(
                binary_path=binary,
                model_path=model_path,
                num_ctx=self.num_ctx,
                num_gpu=self.num_gpu,
                keep_alive=self.keep_alive,
            )
            return self._manager

    def list_models(self) -> list[str]:
        return [m.id for m in EMBEDDED_LLM_MODELS]

    def warmup(self) -> None:
        with self._warmup_lock:
            if self._warming:
                return
            self._warming = True
        try:
            mgr = self._get_or_create_manager()
            mgr.ensure_started()
            mgr.touch_activity()
        except Exception:
            pass
        finally:
            with self._warmup_lock:
                self._warming = False

    def unload(self) -> None:
        with self._lock:
            mgr = self._manager
        if mgr is not None:
            mgr.stop()

    def close(self) -> None:
        with self._lock:
            mgr = self._manager
            self._manager = None
        if mgr is not None and self._owns_manager:
            mgr.close()
        super().close()

    def _chat_completion_with_meta(
        self,
        *,
        system_content: str,
        user_content: str,
        temperature: float,
        max_tokens: int,
        timeout: float | None = None,
        few_shot_examples: tuple[tuple[str, str], ...] = (),
    ) -> tuple[str, str | None]:
        mgr = self._get_or_create_manager()
        base_url = mgr.ensure_started()
        try:
            payload = {
                "model": self.model_id,
                "stream": False,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "chat_template_kwargs": {"enable_thinking": False},
                "messages": build_chat_messages(system_content, user_content, few_shot_examples),
            }
            post_kwargs: dict[str, object] = {"json": payload}
            if timeout is not None:
                post_kwargs["timeout"] = timeout
            resp = self._client.post(f"{base_url}/v1/chat/completions", **post_kwargs)  # type: ignore[arg-type]
            raise_for_http_error(resp, provider="llama-server")
            data = resp.json()
            choices = data.get("choices") if isinstance(data, dict) else None
            if not isinstance(choices, list) or not choices:
                return ("", None)
            first = choices[0] if isinstance(choices[0], dict) else {}
            msg = first.get("message")
            content = msg.get("content") if isinstance(msg, dict) else None
            finish_reason = first.get("finish_reason")
            return (
                content if isinstance(content, str) else "",
                finish_reason if isinstance(finish_reason, str) else None,
            )
        finally:
            mgr.touch_activity()

    def _complete_chat(
        self,
        *,
        system_content: str,
        user_content: str,
        temperature: float,
        max_tokens: int,
        raw_text: str | None = None,
        min_num_ctx: int | None = None,
        timeout: float | None = None,
        few_shot_examples: tuple[tuple[str, str], ...] = (),
    ) -> tuple[str, str | None]:
        return self._chat_completion_with_meta(
            system_content=system_content,
            user_content=user_content,
            temperature=temperature,
            max_tokens=max_tokens,
            timeout=timeout,
            few_shot_examples=few_shot_examples,
        )
