"""Tests for v0.4.0 UX & Quality-of-Life upgrades (Phases 1-4)."""

from __future__ import annotations

from pathlib import Path

from localflow.config import AppConfig, create_first_run_config
from localflow.hardware import HardwareProfile, format_hardware_summary, recommend_setup
from localflow.hotkey.capslock_hook import VK_CAPITAL, VK_ESCAPE, VK_RMENU, WM_KEYDOWN, WM_KEYUP, GlobalHotkeyListener
from localflow.storage import HistoryStorage
from localflow.ui.settings_window import SettingsWindow


def test_hardware_recommendations_and_summary() -> None:
    cpu_low = HardwareProfile(gpu_name="", vram_gb=0.0, has_cuda=False, ram_gb=4.0, cpu_cores=4)
    rec_low = recommend_setup(cpu_low)
    assert rec_low.tier == "cpu_light"
    assert rec_low.whisper_device == "cpu"
    assert rec_low.llm_enabled is False

    cpu_ok = HardwareProfile(gpu_name="", vram_gb=0.0, has_cuda=False, ram_gb=16.0, cpu_cores=8)
    rec_cpu = recommend_setup(cpu_ok)
    assert rec_cpu.tier == "cpu_light"
    assert rec_cpu.llm_enabled is True
    assert rec_cpu.embedded_llm_model_id == "qwen25-1.5b"

    gpu_mid = HardwareProfile(gpu_name="GTX 1650", vram_gb=4.0, has_cuda=True, ram_gb=16.0, cpu_cores=8)
    rec_mid = recommend_setup(gpu_mid)
    assert rec_mid.tier == "gpu_mid"
    assert rec_mid.whisper_model == "small"

    gpu_high = HardwareProfile(gpu_name="RTX 3070", vram_gb=8.0, has_cuda=True, ram_gb=32.0, cpu_cores=12)
    rec_high = recommend_setup(gpu_high)
    assert rec_high.tier == "gpu_high"
    assert rec_high.whisper_model == "large-v3-turbo"
    assert rec_high.embedded_llm_model_id == "gemma3-4b"

    gpu_ultra = HardwareProfile(gpu_name="RTX 4090", vram_gb=24.0, has_cuda=True, ram_gb=64.0, cpu_cores=24)
    rec_ultra = recommend_setup(gpu_ultra)
    assert rec_ultra.tier == "gpu_ultra"
    assert rec_ultra.whisper_compute_type == "float16"
    assert rec_ultra.embedded_llm_model_id == "gemma4-e4b"

    cfg_ultra = create_first_run_config(hardware=gpu_ultra)
    assert cfg_ultra.whisper_model == "large-v3-turbo"
    assert cfg_ultra.embedded_llm_model_id == "gemma4-e4b"
    assert cfg_ultra.first_run_completed is False

    summary_en = format_hardware_summary(gpu_high, "en")
    assert "RTX 3070 (8 GB VRAM)" in summary_en
    assert "32 GB RAM" in summary_en
    assert "12 cores" in summary_en
    assert "ядер" in format_hardware_summary(gpu_high, "ru")


def test_hotkey_hold_ralt_push_to_talk() -> None:
    listener = GlobalHotkeyListener(hotkey_mode="hold_ralt")
    toggles: list[str] = []
    cancels: list[str] = []
    listener.toggle_requested.connect(lambda: toggles.append("toggle"))
    listener.cancel_requested.connect(lambda: cancels.append("cancel"))

    # CapsLock must pass through untouched in hold_ralt mode
    assert listener._handle_key_event(WM_KEYDOWN, VK_CAPITAL) is False
    assert toggles == []

    # Initial Right Alt press starts dictation; key-repeat press is ignored; release stops
    assert listener._handle_key_event(WM_KEYDOWN, VK_RMENU) is True
    assert listener._handle_key_event(WM_KEYDOWN, VK_RMENU) is True
    assert len(toggles) == 1
    assert listener._handle_key_event(WM_KEYUP, VK_RMENU) is True
    assert len(toggles) == 2

    # Esc cancels while active
    listener.set_cancel_enabled(True)
    assert listener._handle_key_event(WM_KEYDOWN, VK_ESCAPE) is True
    assert cancels == ["cancel"]


def test_settings_progressive_disclosure_and_qol(qtbot, tmp_path: Path) -> None:
    storage = HistoryStorage(tmp_path / "history.db")
    storage.add_entry(
        raw_text="привет курс",
        final_text="Привет, курс!",
        duration_sec=1.2,
        used_llm=True,
        llm_model="test",
        app_name="Telegram",
    )
    cfg = AppConfig(first_run_completed=False)
    win = SettingsWindow(cfg, storage)
    qtbot.addWidget(win)
    win.resize(960, 630)
    win.show()

    # Welcome banner visible on first run, dismiss persists cleanly
    win._navigate_to("settings")
    qtbot.wait(30)
    assert win._welcome_card.isVisible()
    assert not win._advanced_panel.isVisible()
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    # Expand Advanced in EN & RU — still zero horizontal overflow
    win._advanced_toggle_btn.setChecked(True)
    qtbot.wait(30)
    assert win._advanced_panel.isVisible()
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    win.apply_language("ru")
    qtbot.wait(30)
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    # Collapse back and verify RU also has zero overflow
    win._advanced_toggle_btn.setChecked(False)
    qtbot.wait(20)
    assert not win._advanced_panel.isVisible()
    assert win._settings_scroll.horizontalScrollBar().maximum() == 0

    # Hardware recommendation applies cleanly and marks dirty
    hw = HardwareProfile(gpu_name="RTX 4080", vram_gb=16.0, has_cuda=True, ram_gb=32.0, cpu_cores=16)
    win._hw_profile = hw
    win._apply_hardware_recommendation()
    assert win._whisper_combo.currentText() == "large-v3-turbo"
    assert win._dirty is True

    # Sidebar honest ASR status
    win.set_asr_live_state("error", "tinyasr-en-ru-uk", "404 Not Found")
    assert "tinyasr-en-ru-uk" in win._status_asr_lbl.text()
    assert win._asr_retry_row.isVisible()
    win.set_asr_live_state("ready", "large-v3-turbo", "")
    assert not win._asr_retry_row.isVisible()

    # Styles tab advanced panel collapsed by default
    win._navigate_to("style")
    qtbot.wait(20)
    assert not win._style_advanced_panel.isVisible()
    assert win._style_scroll.horizontalScrollBar().maximum() == 0
    win._style_advanced_toggle_btn.setChecked(True)
    qtbot.wait(20)
    assert win._style_advanced_panel.isVisible()
    assert win._style_scroll.horizontalScrollBar().maximum() == 0

    # Dictionary quick-add bar
    win._navigate_to("vocab")
    win._vocab_wrong_edit.setText("курс")
    win._vocab_right_edit.setText("курсор")
    win._vocab_add_btn.click()
    assert "курс -> курсор" in win._vocab_edit.toPlainText()

    # History -> Dictionary 1-click flow
    win._navigate_to("history")
    win.refresh_history()
    win._raw_preview.setPlainText("вайп кожу")
    win._raw_preview.selectAll()
    win._add_to_vocab_btn.click()
    assert win._tabs.currentWidget() is win._vocab_tab
    assert win._vocab_wrong_edit.text() == "вайп кожу"

    # Saving emits hotkey_mode cleanly
    win._hotkey_mode_combo.setCurrentIndex(win._hotkey_mode_combo.findData("hold_ralt"))
    with qtbot.waitSignal(win.config_saved, timeout=1000) as blocker:
        win._save_btn.click()
    saved: AppConfig = blocker.args[0]
    assert saved.hotkey_mode == "hold_ralt"
    assert win._dirty is False
