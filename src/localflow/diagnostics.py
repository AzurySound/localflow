"""Diagnostics, rotating file logging, slow-operation telemetry, and UI freeze watchdog."""

from __future__ import annotations

import logging
import sys
import threading
import time
import traceback
from collections.abc import Callable
from logging.handlers import RotatingFileHandler
from pathlib import Path

from PySide6.QtCore import QCoreApplication, QObject, QTimer

from localflow.config import get_app_data_dir

_LOG_FORMAT = "%(asctime)s [%(levelname)s] [%(threadName)s] %(name)s: %(message)s"
_HANDLER_ATTR = "_localflow_rotating_handler"
_DEFAULT_LOGGER_NAME = "localflow"


def get_log_path(data_dir: Path | None = None) -> Path:
    """Return the active rotating diagnostic log file path."""
    return (data_dir or get_app_data_dir()) / "localflow.log"


def configure_logging(
    log_path: Path | None = None,
    *,
    max_bytes: int = 5 * 1024 * 1024,
    backup_count: int = 3,
    level: int = logging.INFO,
) -> Path:
    """Configure idempotent UTF-8 rotating file logging for the `localflow` logger hierarchy."""
    root_log = logging.getLogger(_DEFAULT_LOGGER_NAME)
    root_log.setLevel(level)

    resolved = (log_path or get_log_path()).resolve()
    existing = next(
        (h for h in root_log.handlers if getattr(h, _HANDLER_ATTR, False)),
        None,
    )
    if existing is not None:
        try:
            existing_path = Path(existing.baseFilename).resolve()
        except Exception:
            existing_path = None
        if log_path is None or existing_path == resolved:
            existing.setLevel(level)
            return existing_path or resolved
        root_log.removeHandler(existing)
        try:
            existing.close()
        except Exception:
            pass

    resolved.parent.mkdir(parents=True, exist_ok=True)
    handler = RotatingFileHandler(
        resolved,
        maxBytes=max(1024, int(max_bytes)),
        backupCount=max(1, int(backup_count)),
        encoding="utf-8",
    )
    setattr(handler, _HANDLER_ATTR, True)
    handler.setFormatter(logging.Formatter(_LOG_FORMAT))
    handler.setLevel(level)
    root_log.addHandler(handler)
    return resolved


def format_thread_stacks(
    main_thread_id: int | None = None,
    *,
    max_frames: int = 12,
    exclude_thread_id: int | None = None,
) -> str:
    """Return concise formatted Python call stacks across active threads for freeze analysis."""
    frames = sys._current_frames()
    thread_names = {t.ident: t.name for t in threading.enumerate() if t.ident is not None}

    def _sort_key(item: tuple[int, object]) -> tuple[int, str]:
        tid = item[0]
        name = thread_names.get(tid, f"Thread-{tid}")
        if main_thread_id is not None and tid == main_thread_id:
            return (0, name)
        if name.startswith("LocalFlow-") or "ThreadPool" in name or "PoolThread" in name:
            return (1, name)
        return (2, name)

    lines: list[str] = []
    limit = max(1, int(max_frames))
    for tid, frame in sorted(frames.items(), key=_sort_key):
        if exclude_thread_id is not None and tid == exclude_thread_id:
            continue
        name = thread_names.get(tid, f"Thread-{tid}")
        tag = " [MAIN]" if (main_thread_id is not None and tid == main_thread_id) else ""
        lines.append(f"Thread {tid} ({name}){tag}:")
        stack = traceback.extract_stack(frame, limit=limit)
        for formatted in traceback.format_list(stack):
            for sub in formatted.rstrip().splitlines():
                lines.append(f"  {sub}")
    return "\n".join(lines)


def log_slow_op(
    log: logging.Logger,
    op: str,
    elapsed_sec: float,
    *,
    warn_sec: float,
    info_sec: float | None = None,
    **fields: object,
) -> None:
    """Log operation latency with structured key=value context based on configured thresholds."""
    if elapsed_sec >= warn_sec:
        lvl = logging.WARNING
    elif info_sec is not None and elapsed_sec >= info_sec:
        lvl = logging.INFO
    elif log.isEnabledFor(logging.DEBUG):
        lvl = logging.DEBUG
    else:
        return

    extra = " ".join(f"{k}={v}" for k, v in fields.items())
    msg = f"perf op={op} dur={elapsed_sec:.2f}s"
    if extra:
        msg = f"{msg} {extra}"
    log.log(lvl, msg)


class UiFreezeWatchdog:
    """Monitors Qt main-thread event loop responsiveness and dumps thread stacks on stalls."""

    def __init__(
        self,
        parent: QObject | None = None,
        *,
        heartbeat_ms: int = 500,
        stall_threshold_sec: float = 2.0,
        poll_sec: float = 0.5,
        min_dump_interval_sec: float = 10.0,
        log: logging.Logger | None = None,
        on_recovered: Callable[[float], None] | None = None,
    ) -> None:
        self._log = log or logging.getLogger("localflow.watchdog")
        self._on_recovered = on_recovered
        self._main_thread_id = threading.get_ident()
        self._stall_threshold_sec = max(0.05, float(stall_threshold_sec))
        self._poll_sec = max(0.02, float(poll_sec))
        self._min_dump_interval_sec = max(0.1, float(min_dump_interval_sec))

        self._last_heartbeat = time.monotonic()
        self._stall_active = False
        self._stall_started_at = 0.0
        self._last_dump_at = 0.0
        self._state_lock = threading.Lock()
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._timer: QTimer | None = None
        if QCoreApplication.instance() is not None or parent is not None:
            timer = QTimer(parent)
            timer.setInterval(max(50, int(heartbeat_ms)))
            timer.timeout.connect(self.record_heartbeat)
            self._timer = timer

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def record_heartbeat(self) -> None:
        """Called on the Qt main thread timer to prove the event loop is responsive."""
        now = time.monotonic()
        recovered_dur: float | None = None
        with self._state_lock:
            self._last_heartbeat = now
            if self._stall_active:
                recovered_dur = max(0.0, now - self._stall_started_at)
                self._stall_active = False
                self._stall_started_at = 0.0
        if recovered_dur is not None:
            self._log.info("UI main thread responsive again after %.2fs stall", recovered_dur)
            if self._on_recovered is not None:
                try:
                    self._on_recovered(recovered_dur)
                except Exception:
                    self._log.debug("Freeze watchdog on_recovered callback failed", exc_info=True)

    def start(self) -> None:
        """Start the Qt heartbeat timer and background monitor thread (idempotent)."""
        if self.is_running:
            return
        with self._state_lock:
            self._last_heartbeat = time.monotonic()
            self._stall_active = False
            self._stall_started_at = 0.0
        self._stop_event.clear()
        if self._timer is not None and not self._timer.isActive():
            self._timer.start()
        self._thread = threading.Thread(
            target=self._monitor_loop,
            name="LocalFlow-FreezeWatchdog",
            daemon=True,
        )
        self._thread.start()

    def stop(self) -> None:
        """Stop the heartbeat timer and background monitor thread cleanly."""
        if self._timer is not None and self._timer.isActive():
            self._timer.stop()
        self._stop_event.set()
        thread = self._thread
        if thread is not None and thread.is_alive():
            thread.join(timeout=1.5)
        self._thread = None

    def _check_once(self, now: float) -> bool:
        """Inspect heartbeat age once; return True if a freeze stack dump was emitted."""
        should_dump = False
        stall_sec = 0.0
        with self._state_lock:
            gap = now - self._last_heartbeat
            if gap < self._stall_threshold_sec:
                return False
            if not self._stall_active:
                self._stall_active = True
                self._stall_started_at = self._last_heartbeat
            stall_sec = now - self._stall_started_at
            if self._last_dump_at <= 0.0 or (now - self._last_dump_at) >= self._min_dump_interval_sec:
                self._last_dump_at = now
                should_dump = True

        if not should_dump:
            return False

        caller_tid = threading.get_ident()
        stacks = format_thread_stacks(
            self._main_thread_id,
            exclude_thread_id=None if caller_tid == self._main_thread_id else caller_tid,
        )
        self._log.warning(
            "UI freeze detected: main thread unresponsive for %.2fs\n%s",
            stall_sec,
            stacks,
        )
        return True

    def _monitor_loop(self) -> None:
        while not self._stop_event.wait(timeout=self._poll_sec):
            try:
                self._check_once(time.monotonic())
            except Exception:
                self._log.debug("Freeze watchdog check failed", exc_info=True)


def build_diagnostics_summary(
    config: object,
    *,
    asr_status: object | None = None,
    log_path: Path | None = None,
    max_error_lines: int = 15,
) -> str:
    """Build a concise plain-text diagnostic report for troubleshooting and bug reports."""
    import platform

    from localflow import __version__

    resolved_log = log_path or get_log_path()
    lines = [
        f"LocalFlow v{__version__}",
        f"OS: {platform.platform()}",
        f"Python: {platform.python_version()}",
        f"ASR: backend={getattr(config, 'asr_backend', 'whisper')} tinyasr={getattr(config, 'tinyasr_model', 'en-ru-uk')}",
        f"Whisper: {getattr(config, 'whisper_model', '?')} (device={getattr(config, 'whisper_device', '?')}, compute={getattr(config, 'whisper_compute_type', '?')})",
        f"LLM: enabled={getattr(config, 'llm_enabled', '?')} backend={getattr(config, 'llm_backend', '?')} ollama={getattr(config, 'ollama_model', '?')} embedded={getattr(config, 'embedded_llm_model_id', '?')}",
        f"Mic: index={getattr(config, 'audio_device_index', None)} name={getattr(config, 'audio_device_name', '')!r}",
    ]
    if asr_status is not None:
        lines.append(
            f"ASR Runtime: ready={getattr(asr_status, 'ready', '?')} device={getattr(asr_status, 'device', '?')} compute={getattr(asr_status, 'compute_type', '?')}"
        )
    if resolved_log.is_file():
        try:
            raw_lines = resolved_log.read_text(encoding="utf-8", errors="replace").splitlines()
            err_lines = [
                ln[:240]
                for ln in raw_lines
                if any(tag in ln for tag in ("[WARNING]", "[ERROR]", "[CRITICAL]"))
            ][-max(1, int(max_error_lines)) :]
            if err_lines:
                lines.append("")
                lines.append(f"Recent warnings/errors ({len(err_lines)}):")
                lines.extend(err_lines)
        except OSError:
            pass
    return "\n".join(lines)
