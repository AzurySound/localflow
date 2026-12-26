from __future__ import annotations

import logging
import time
from logging.handlers import RotatingFileHandler
from pathlib import Path

from localflow.diagnostics import (
    _HANDLER_ATTR,
    UiFreezeWatchdog,
    configure_logging,
    format_thread_stacks,
    log_slow_op,
)


def _cleanup_rotating_handlers() -> None:
    root_log = logging.getLogger("localflow")
    for handler in list(root_log.handlers):
        if getattr(handler, _HANDLER_ATTR, False):
            root_log.removeHandler(handler)
            try:
                handler.close()
            except Exception:
                pass


def test_configure_logging_rotating_idempotent_and_thread_name(tmp_path: Path) -> None:
    log_file = tmp_path / "logs" / "localflow.log"
    _cleanup_rotating_handlers()
    try:
        p1 = configure_logging(log_file, max_bytes=1024, backup_count=2, level=logging.INFO)
        p2 = configure_logging(log_file, max_bytes=1024, backup_count=2, level=logging.INFO)
        assert p1 == log_file.resolve()
        assert p2 == p1

        root_log = logging.getLogger("localflow")
        rotating = [h for h in root_log.handlers if getattr(h, _HANDLER_ATTR, False)]
        assert len(rotating) == 1
        assert isinstance(rotating[0], RotatingFileHandler)

        child = logging.getLogger("localflow.test_child")
        for idx in range(40):
            child.info("Diagnostic line %02d payload=%s", idx, "x" * 60)
        for h in rotating:
            h.flush()

        text = log_file.read_text(encoding="utf-8")
        assert "[MainThread]" in text
        assert (tmp_path / "logs" / "localflow.log.1").exists()
    finally:
        _cleanup_rotating_handlers()


def test_format_thread_stacks_includes_main_and_caller() -> None:
    import threading

    dump = format_thread_stacks(main_thread_id=threading.get_ident(), max_frames=8)
    assert "[MAIN]" in dump
    assert "test_format_thread_stacks_includes_main_and_caller" in dump


def test_ui_freeze_watchdog_detects_stall_rate_limits_and_recovers(caplog) -> None:
    test_log = logging.getLogger("localflow.test_watchdog")
    wd = UiFreezeWatchdog(
        stall_threshold_sec=1.0,
        poll_sec=0.05,
        min_dump_interval_sec=5.0,
        log=test_log,
    )
    caplog.set_level(logging.INFO, logger="localflow.test_watchdog")

    base = wd._last_heartbeat
    # Below threshold: no warning
    assert wd._check_once(base + 0.4) is False
    # Above threshold: emits freeze warning + thread stacks
    assert wd._check_once(base + 1.5) is True
    # Within min_dump_interval_sec: rate-limited
    assert wd._check_once(base + 2.5) is False
    # After min_dump_interval_sec: dumps again
    assert wd._check_once(base + 7.0) is True

    wd.record_heartbeat()
    warnings = [r for r in caplog.records if r.levelno == logging.WARNING]
    infos = [r for r in caplog.records if r.levelno == logging.INFO]
    assert len(warnings) == 2
    assert "UI freeze detected" in warnings[0].message
    assert "Thread " in warnings[0].message
    assert any("responsive again" in r.message for r in infos)

    # Real background thread lifecycle starts and stops cleanly
    wd.start()
    assert wd.is_running is True
    time.sleep(0.02)
    wd.stop()
    assert wd.is_running is False


def test_log_slow_op_thresholds(caplog) -> None:
    perf_log = logging.getLogger("localflow.test_perf")
    caplog.set_level(logging.DEBUG, logger="localflow.test_perf")

    log_slow_op(perf_log, "fast_op", 0.05, warn_sec=2.0, info_sec=0.5, count=1)
    log_slow_op(perf_log, "med_op", 0.80, warn_sec=2.0, info_sec=0.5, count=2)
    log_slow_op(perf_log, "slow_op", 2.40, warn_sec=2.0, info_sec=0.5, count=3)

    by_op = {r.message.split()[1]: r.levelno for r in caplog.records}
    assert by_op["op=fast_op"] == logging.DEBUG
    assert by_op["op=med_op"] == logging.INFO
    assert by_op["op=slow_op"] == logging.WARNING


def test_build_diagnostics_summary_includes_runtime_and_recent_errors(tmp_path: Path) -> None:
    from types import SimpleNamespace

    from localflow.diagnostics import build_diagnostics_summary

    log_file = tmp_path / "localflow.log"
    log_file.write_text(
        "2026-12-26 10:00:00 [INFO] ok\n"
        "2026-12-26 10:01:00 [WARNING] sample warning\n"
        "2026-12-26 10:02:00 [ERROR] sample error\n",
        encoding="utf-8",
    )
    cfg = SimpleNamespace(
        whisper_model="large-v3-turbo",
        whisper_device="auto",
        whisper_compute_type="int8_float16",
        llm_enabled=True,
        llm_backend="ollama",
        ollama_model="gemma4:e4b",
        embedded_llm_model_id="gemma3-4b",
        audio_device_index=2,
        audio_device_name="USB Mic",
    )
    summary = build_diagnostics_summary(cfg, log_path=log_file)
    assert "LocalFlow v" in summary
    assert "large-v3-turbo" in summary
    assert "USB Mic" in summary
    assert "sample warning" in summary
    assert "sample error" in summary
    assert "[INFO] ok" not in summary
