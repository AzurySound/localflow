"""Local LLM post-processing via Ollama HTTP API."""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
from pathlib import Path
from urllib.parse import urlparse

import httpx

from localflow.llm.base_polisher import (
    BasePolisher,
    PolishResult,
    _build_transform_system_prompt,
    _normalize_vocabulary,
    build_chat_messages,
    build_polish_system_prompt,
    compute_polish_max_tokens,
    format_polish_user_message,
    raise_for_http_error,
    should_bypass_llm,
    strip_long_dashes,
    strip_transcript_wrapper,
    validate_polish_output,
)
from localflow.vocabulary import ParsedVocabulary

__all__ = [
    "OllamaPolisher",
    "PolishResult",
    "_build_transform_system_prompt",
    "_normalize_vocabulary",
    "build_polish_system_prompt",
    "compute_polish_max_tokens",
    "find_ollama_launch_command",
    "format_polish_user_message",
    "is_local_ollama_url",
    "launch_ollama_background",
    "should_bypass_llm",
    "strip_long_dashes",
    "strip_transcript_wrapper",
    "validate_polish_output",
]


def is_local_ollama_url(url: str) -> bool:
    """Return True when url points to localhost / loopback."""
    try:
        host = (urlparse(url).hostname or "").strip().lower()
    except Exception:
        return False
    return host in {"127.0.0.1", "localhost", "::1"}


def find_ollama_launch_command() -> list[str] | None:
    """Locate the Ollama desktop app or CLI binary to start Ollama locally."""
    if sys.platform == "win32":
        local_app_data = os.environ.get("LOCALAPPDATA", "").strip()
        if local_app_data:
            app_exe = Path(local_app_data) / "Programs" / "Ollama" / "ollama app.exe"
            if app_exe.is_file():
                return [str(app_exe)]
            cli_exe = Path(local_app_data) / "Programs" / "Ollama" / "ollama.exe"
            if cli_exe.is_file():
                return [str(cli_exe), "serve"]
    which = shutil.which("ollama")
    if which:
        return [which, "serve"]
    return None


def launch_ollama_background(cmd: list[str] | None = None) -> bool:
    """Start Ollama detached in the background; returns True if spawn succeeded."""
    launch_cmd = cmd if cmd is not None else find_ollama_launch_command()
    if not launch_cmd:
        return False
    kwargs: dict[str, object] = {
        "stdin": subprocess.DEVNULL,
        "stdout": subprocess.DEVNULL,
        "stderr": subprocess.DEVNULL,
        "close_fds": True,
    }
    if sys.platform == "win32":
        flags = getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200) | getattr(
            subprocess, "DETACHED_PROCESS", 0x00000008
        )
        if len(launch_cmd) > 1 and launch_cmd[1] == "serve":
            flags |= getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
        kwargs["creationflags"] = flags
    try:
        subprocess.Popen(launch_cmd, **kwargs)  # type: ignore[arg-type]
        return True
    except Exception:
        return False


class OllamaPolisher(BasePolisher):
    """Cleans up raw ASR transcripts using a local Ollama model with keep-alive pooling."""

    def __init__(
        self,
        base_url: str = "http://127.0.0.1:11434",
        model: str = "qwen2.5:14b",
        system_prompt: str = "",
        timeout_sec: float = 35.0,
        keep_alive: str = "10m",
        num_ctx: int = 4096,
        num_gpu: int | None = None,
        client: httpx.Client | None = None,
        vocabulary: ParsedVocabulary | str | None = None,
        lang: str | None = None,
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
        self.base_url = base_url.rstrip("/")
        self.model = model

    def list_models(self) -> list[str]:
        """Query /api/tags to list locally installed Ollama models."""
        resp = self._client.get(f"{self.base_url}/api/tags")
        resp.raise_for_status()
        data = resp.json()
        models = data.get("models", [])
        return [str(m["name"]) for m in models if "name" in m]

    def is_reachable(self, timeout: float = 0.5) -> bool:
        """Return True if the Ollama HTTP server responds cleanly within timeout seconds."""
        try:
            resp = self._client.get(f"{self.base_url}/api/version", timeout=timeout)
            return resp.status_code == 200
        except Exception:
            return False

    def _build_options(
        self,
        raw_text: str | None = None,
        *,
        num_predict: int | None = None,
        temperature: float = 0.05,
    ) -> dict[str, object]:
        is_long = raw_text is not None and len(raw_text) >= 1000
        opts: dict[str, object] = {
            "temperature": temperature,
            "num_ctx": max(self.num_ctx, 8192) if is_long else self.num_ctx,
        }
        if num_predict is not None:
            opts["num_predict"] = num_predict
        elif raw_text is not None:
            opts["num_predict"] = compute_polish_max_tokens(len(raw_text), is_ai_prompt=False)
        if self.num_gpu is not None:
            opts["num_gpu"] = self.num_gpu
        return opts

    def warmup(self) -> None:
        """Pre-load the model into memory so the first dictation is instant."""
        with self._warmup_lock:
            if self._warming:
                return
            self._warming = True
        try:
            self._client.post(
                f"{self.base_url}/api/generate",
                json={
                    "model": self.model,
                    "prompt": "",
                    "keep_alive": self.keep_alive,
                    "options": self._build_options(),
                },
                timeout=60.0,
            )
        except Exception:
            pass
        finally:
            with self._warmup_lock:
                self._warming = False

    def unload(self) -> None:
        """Ask Ollama to immediately evict the current model from VRAM."""
        try:
            self._client.post(
                f"{self.base_url}/api/generate",
                json={"model": self.model, "prompt": "", "keep_alive": 0},
                timeout=5.0,
            )
        except Exception:
            pass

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
        opts = self._build_options(raw_text, num_predict=max_tokens, temperature=temperature)
        if min_num_ctx is not None:
            opts["num_ctx"] = max(int(opts.get("num_ctx", self.num_ctx)), min_num_ctx)
        payload = {
            "model": self.model,
            "stream": False,
            "think": False,
            "keep_alive": self.keep_alive,
            "options": opts,
            "messages": build_chat_messages(system_content, user_content, few_shot_examples),
        }
        post_kwargs: dict[str, object] = {"json": payload}
        if timeout is not None:
            post_kwargs["timeout"] = timeout
        resp = self._client.post(f"{self.base_url}/api/chat", **post_kwargs)  # type: ignore[arg-type]
        raise_for_http_error(resp, provider="Ollama")
        data = resp.json()
        msg = data.get("message") if isinstance(data, dict) else None
        raw_content = msg.get("content") if isinstance(msg, dict) else None
        done_reason = data.get("done_reason") if isinstance(data, dict) else None
        return (
            raw_content if isinstance(raw_content, str) else "",
            done_reason if isinstance(done_reason, str) else None,
        )
