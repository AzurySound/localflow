"""HTTP IPC client for sending timer commands to the ATC timer application."""

from __future__ import annotations

from dataclasses import dataclass
import logging
from pathlib import Path
import shlex
import subprocess
import sys
import time
from typing import Any

import httpx

from localflow.commands.timer_parser import TimerCommand

logger = logging.getLogger("localflow")


@dataclass(frozen=True, slots=True)
class AtcCommandResult:
    ok: bool
    launched: bool = False
    error: str = ""


def _default_atc_candidates() -> list[Path]:
    home = Path.home()
    docs = home / "Documents"
    return [
        docs / "atc_x64.exe",
        docs / "atc.exe",
        docs / "projects" / "atc" / "atc" / "bin" / "Release" / "net10.0-windows" / "win-x64" / "publish" / "atc.exe",
        docs / "projects" / "atc" / "atc" / "bin" / "Release" / "net10.0-windows" / "atc.exe",
        docs / "projects" / "atc" / "atc" / "bin" / "Debug" / "net10.0-windows" / "atc.exe",
    ]


def resolve_atc_launch_command(
    configured_command: str = "",
    *,
    candidates: list[Path] | None = None,
) -> list[str] | None:
    """Resolve executable + args used to auto-launch ATC when not running."""
    raw = (configured_command or "").strip()
    if raw:
        unquoted = raw.strip('"')
        direct = Path(unquoted)
        if direct.exists() and direct.is_file():
            return [str(direct)]
        try:
            parts = shlex.split(raw, posix=False)
            cleaned = [p.strip('"') for p in parts if p.strip('"')]
            if cleaned:
                return cleaned
        except ValueError:
            return [unquoted]

    for cand in candidates if candidates is not None else _default_atc_candidates():
        if cand.exists() and cand.is_file():
            return [str(cand)]
    return None


def build_command_payload(cmd: TimerCommand) -> dict[str, Any]:
    """Serialize a TimerCommand into the JSON body expected by ATC POST /api/command."""
    payload: dict[str, Any] = {"action": cmd.action}
    if cmd.seconds is not None:
        payload["seconds"] = int(cmd.seconds)
    if cmd.hour is not None:
        payload["hour"] = int(cmd.hour)
    if cmd.minute is not None:
        payload["minute"] = int(cmd.minute)
    if cmd.action == "set_until":
        payload["second"] = int(cmd.second)
    if cmd.target_time is not None:
        payload["target_time"] = cmd.target_time
    if cmd.note is not None:
        payload["note"] = cmd.note
    if cmd.new_window:
        payload["new_window"] = True
    if cmd.target_note is not None:
        payload["target_note"] = cmd.target_note
    if cmd.color is not None:
        payload["color"] = cmd.color
    return payload


class AtcTimerClient:
    """Sends timer commands over localhost HTTP and auto-launches ATC when needed."""

    def __init__(
        self,
        api_url: str = "http://127.0.0.1:17823",
        launch_command: str = "",
        *,
        request_timeout_sec: float = 1.5,
        startup_wait_sec: float = 4.5,
        poll_interval_sec: float = 0.15,
        http_client: httpx.Client | None = None,
    ) -> None:
        self.api_url = (api_url or "http://127.0.0.1:17823").strip().rstrip("/")
        self.launch_command = launch_command
        self.request_timeout_sec = request_timeout_sec
        self.startup_wait_sec = startup_wait_sec
        self.poll_interval_sec = poll_interval_sec
        self._external_client = http_client

    def _post_command(self, client: httpx.Client, payload: dict[str, Any]) -> AtcCommandResult:
        resp = client.post(
            f"{self.api_url}/api/command",
            json=payload,
            timeout=self.request_timeout_sec,
        )
        try:
            data = resp.json()
        except Exception:
            data = {}
        if resp.status_code == 200 and isinstance(data, dict) and data.get("ok"):
            return AtcCommandResult(ok=True)
        err = ""
        if isinstance(data, dict):
            err = str(data.get("error") or "")
        return AtcCommandResult(ok=False, error=err or f"http_{resp.status_code}")

    def _is_healthy(self, client: httpx.Client) -> bool:
        try:
            resp = client.get(f"{self.api_url}/health", timeout=0.4)
            if resp.status_code != 200:
                return False
            data = resp.json()
            return isinstance(data, dict) and bool(data.get("ok"))
        except Exception:
            return False

    def _spawn_atc(self) -> bool:
        cmd = resolve_atc_launch_command(self.launch_command)
        if not cmd:
            return False
        try:
            cwd = str(Path(cmd[0]).parent) if Path(cmd[0]).exists() else None
            kwargs: dict[str, Any] = {
                "stdin": subprocess.DEVNULL,
                "stdout": subprocess.DEVNULL,
                "stderr": subprocess.DEVNULL,
            }
            if cwd:
                kwargs["cwd"] = cwd
            if sys.platform == "win32":
                kwargs["creationflags"] = (
                    getattr(subprocess, "DETACHED_PROCESS", 0)
                    | getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0)
                    | getattr(subprocess, "CREATE_NO_WINDOW", 0)
                )
            else:
                kwargs["start_new_session"] = True
            subprocess.Popen(cmd, **kwargs)
            return True
        except Exception:
            logger.exception("Failed to launch ATC executable: %s", cmd)
            return False

    def execute(self, cmd: TimerCommand) -> AtcCommandResult:
        payload = build_command_payload(cmd)
        own_client = self._external_client is None
        client = self._external_client or httpx.Client()
        try:
            try:
                return self._post_command(client, payload)
            except (httpx.ConnectError, httpx.ConnectTimeout, httpx.ReadTimeout):
                pass

            if not self._spawn_atc():
                return AtcCommandResult(ok=False, error="launch_not_configured")

            deadline = time.monotonic() + self.startup_wait_sec
            while time.monotonic() < deadline:
                if self._is_healthy(client):
                    try:
                        res = self._post_command(client, payload)
                        return AtcCommandResult(ok=res.ok, launched=True, error=res.error)
                    except httpx.HTTPError as exc:
                        return AtcCommandResult(ok=False, launched=True, error=str(exc))
                time.sleep(self.poll_interval_sec)

            return AtcCommandResult(ok=False, launched=True, error="startup_timeout")
        except Exception as exc:
            logger.exception("ATC command execution failed")
            return AtcCommandResult(ok=False, error=str(exc))
        finally:
            if own_client:
                client.close()
