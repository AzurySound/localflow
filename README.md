# LocalFlow

<p align="center">
  <strong>Local, privacy-first, open-source Wispr Flow alternative for Windows.</strong><br>
  Offline voice dictation, smart LLM text cleanup &amp; local meeting Notetaker. 100% private, zero cloud dependencies.
</p>

<p align="center">
  <a href="https://github.com/AzurySound/localflow/releases/latest">
    <img src="https://img.shields.io/badge/Download-LocalFlow%20Setup%20(v0.4.0)-2563eb?style=for-the-badge&logo=windows&logoColor=white" alt="Download">
  </a>
</p>

<p align="center">
  <img src="docs/screenshots/flow_bar_recording.gif" alt="LocalFlow Flow Bar" width="260" style="border-radius: 10px;">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Platform-Windows%2010%20%2F%2011-blue?logo=windows" alt="Platform">
  <img src="https://img.shields.io/badge/License-MIT-green" alt="MIT License">
  <img src="https://img.shields.io/badge/ASR-Whisper%20%C2%B7%20TinyASR-0d9488" alt="ASR Engines">
  <img src="https://img.shields.io/badge/LLM-llama.cpp%20%C2%B7%20Ollama-violet" alt="LLM Engines">
  <img src="https://img.shields.io/badge/Tests-432%20passing-brightgreen" alt="Tests">
</p>

---

## How It Works

| Hotkey | Action |
|---|---|
| `2× CapsLock` | **Start dictating** anywhere in Windows *(default mode)*. |
| `CapsLock` | **Finish & Paste**: transcribes, cleans up speech, and pastes into the active field. |
| `Hold Right Alt` | **Push-to-Talk** *(optional activation mode in Settings, leaves CapsLock completely free)*. |
| `Ctrl + 2× CapsLock` | **Command on Selection**: highlight text and tell LocalFlow what to do (*"summarize"*, *"translate"*, *"make a list"*). |
| `Esc` | **Cancel** without pasting. |

<p align="center">
  <img src="docs/screenshots/flow_bar_showcase.png" alt="LocalFlow Flow Bar States" width="540">&nbsp;&nbsp;
  <img src="docs/screenshots/pill_menu.png" alt="LocalFlow Flow Bar Quick Menu" width="190">
</p>

---

## Key Features

- **100% Local & Private**: Audio and text never leave your computer. No accounts, API keys, or subscriptions.
- **Dual ASR Engines (Whisper + TinyASR)**:
  - **Whisper (`faster-whisper`)**: Best multilingual accuracy on GPU (`CUDA`) or CPU — `small` (~460 MB) or `large-v3-turbo` (~1.6 GB).
  - **Telegram TinyASR *(optional, ~38 MB, 0 VRAM)***: Ultra-lightweight CPU-only engine (`EN / RU / UK`) with automatic on-demand download (`tinyasr.dll` + model pack), TinyLID language auto-detection, and context biasing. Switch instantly between **Whisper** and **TinyASR (0 VRAM)** right from the **Flow Bar pill** or **system tray** menu.
- **Hardware Auto-Configuration**: Automatically detects your GPU/VRAM, system RAM, and CPU cores to pick the best ASR and LLM setup on first launch (recommends **TinyASR** on CPU-only / low-VRAM PCs) — plus an **Auto-configure for this PC** button in Settings.
- **Smart Speech Cleanup**: Removes filler words (*"um"*, *"uh"*, *"you know"*, *"ну то есть"*), fixes stutters, glues awkward pause breaks, and resolves mid-sentence corrections (*"let's add a button, actually let's finish for today"* &rarr; keeps only the final thought).
- **IT & Technical Terms**: Preserves English programming terms, CLI flags, camelCase, and snake_case in Latin script without weird transliteration.
- **App-Aware Styles**: Automatically formats text to match what you are doing:
  - **AI Chats & IDEs** (Antigravity, Cursor, ChatGPT): crisp prompts condensed into clean plain-text lists without bold noise.
  - **Messengers** (Telegram, Slack, Discord): natural conversational tone.
  - **Docs & Email** (Word, Notion, Outlook): clean paragraphs and bullet points.
  - **Raw Mode**: direct transcript without LLM edits.
- **Standalone LLM Engine**: Embedded `llama.cpp` runtime with Vulkan GPU acceleration & 1-click model downloads (`Qwen 2.5 1.5B`, `Gemma 3 4B`, `Gemma 4 E4B`). External **Ollama** is also supported.
- **Clean, Friendly Settings & QoL**: Basic controls stay uncluttered while expert parameters live under a collapsible **Advanced settings** panel. Includes a live microphone level meter, inline dictation test sandbox, quick-add `misheard → correct` bar in Dictionary, 1-click **+ Add to Dictionary** from History, and a `Ctrl+S` unsaved-changes guard.
- **Refreshed Insights Dashboard**: WPM gauge, AI fixes, category usage bars, daily activity heatmap with a **6-color accent selector** (`Teal`, `Indigo`, `Violet`, `Emerald`, `Amber`, `Rose`) and rich saturated peak colors.
- **ATC Timer Voice Commands** *(optional)*: Control timers, stopwatches, and Pomodoro presets by voice when paired with [ATC](https://github.com/YoloAsh/atc).
- **Bilingual & Themed**: English and Russian UI with Dark, Light, and System themes.

---

## Notetaker (Local Meeting Notes)

Record and summarize online or in-person calls locally — no bots joining your call, and no calendar connection required.

- **Dual-Stream Capture (`Mic + System Audio`)**: Records your microphone together with Windows system audio via WASAPI loopback, with echo-bleed suppression.
- **Speaker Diarization**: Distinguishes `You` from remote participants (`Speaker 1`, `Speaker 2`, …) using ONNX speaker embeddings, optional deterministic remote speaker limits (`Auto`, `1`, `2–5`), click-to-rename/merge chips, and right-click per-utterance reassignment.
- **Meeting Side Window**: Live streaming transcript bubbles, fast virtualized multi-hour transcript viewer, transcript search, manual *My thoughts* notes, **Pause / Resume**, and parallel voice dictation while a meeting is active.
- **On-Demand AI Summary & Q&A**: Generates structured summaries (**TL;DR**, **Key Points**, **Action Items**) via hierarchical Map-Reduce for multi-hour calls in your configured UI language, plus an interactive *Ask anything about this meeting* Q&A bar.

<p align="center">
  <img src="docs/screenshots/notetaker_transcript.png" alt="LocalFlow Notetaker Live Transcript" width="380">&nbsp;&nbsp;
  <img src="docs/screenshots/notetaker_summary.png" alt="LocalFlow Notetaker Summary & Action Items" width="380">
</p>

<p align="center">
  <img src="docs/screenshots/notetaker_hub.png" alt="LocalFlow Notetaker Hub" width="780">
</p>

---

## Screenshots

<p align="center">
  <img src="docs/screenshots/settings_window.png" alt="LocalFlow v0.4.0 Settings" width="740">
</p>

<p align="center">
  <img src="docs/screenshots/insights_window.png" alt="LocalFlow v0.4.0 Usage Insights" width="740">
</p>

---

## Quick Install

1. Download **[LocalFlow-Setup-0.4.0.exe](https://github.com/AzurySound/localflow/releases/latest)** *(or the zero-install `LocalFlow-0.4.0-portable.zip`)*.
2. Run the installer (installs per-user, no admin rights required).
3. On first launch, LocalFlow detects your hardware (GPU/VRAM, RAM, CPU) and recommends the optimal setup:
   - **Speech Recognition**: **TinyASR** (`~38 MB`, `0 VRAM`, CPU-only — auto-recommended on CPU/low-VRAM PCs), Whisper `small` (`~460 MB`), or Whisper `large-v3-turbo` (`~1.6 GB`).
   - **Smart Cleanup**: Embedded `Qwen 2.5 1.5B` (`~1.0 GB`), `Gemma 3 4B` (`~2.5 GB`), or `Gemma 4 E4B` (`~5.3 GB` for 12+ GB VRAM).

*(Optional: switch to external Ollama in Advanced Settings if you already run models locally).*

---

## Architecture

```mermaid
flowchart LR
    subgraph Input["1. Activation & Capture"]
        HK["Win32 Hook<br/>2x CapsLock / Hold Right Alt / Esc"]
        MIC["Audio Capture + Silero VAD<br/>16 kHz Mono (sounddevice)"]
        LOOP["WASAPI Loopback<br/>System Audio (Meetings)"]
        CTX["Active Window Context<br/>App-Aware Style Resolver"]
        HW["Hardware Auto-Config<br/>GPU/VRAM, RAM, CPU"]
    end

    subgraph Engines["2. Local ASR & LLM Engines"]
        ASR["Dual ASR Backend<br/>faster-whisper (CUDA/CPU)<br/>or TinyASR + TinyLID (0 VRAM)"]
        DIAR["ONNX Diarization<br/>Speaker Embeddings"]
        LLM["Smart Cleanup & Summary<br/>llama.cpp (Qwen 2.5 / Gemma 3 / 4)<br/>or External Ollama"]
    end

    subgraph Output["3. Injection, UI & Storage"]
        PASTE["Win32 SendInput<br/>Clipboard-Safe Paste"]
        UI["PySide6 Hub, Flow Bar & Tray<br/>Quick-Switch ASR · Insights"]
        DB["Local SQLite (WAL)<br/>history.db · meetings.db"]
    end

    HK --> MIC
    MIC --> ASR
    LOOP --> DIAR
    DIAR --> ASR
    HW -.recommends.-> ASR
    HW -.recommends.-> LLM
    CTX -.style profile.-> LLM
    ASR --> LLM
    LLM --> PASTE
    LLM --> DB
    UI <--> DB
    UI <--> ASR
```

---

<details>
<summary><strong>For Developers: Building & Running from Source</strong></summary>

### Prerequisites
- Windows 10 / 11 (x64)
- Python 3.12
- [uv](https://github.com/astral-sh/uv) (recommended)

### Run Locally
```powershell
git clone https://github.com/AzurySound/localflow.git
cd localflow
uv sync --python 3.12
uv run localflow
```

### Run Tests
```powershell
uv run pytest -q
# 432 passed, 41 subtests passed
```

### Build Installer
```powershell
# Requires Inno Setup 6 (winget install JRSoftware.InnoSetup)
.\packaging\build_release.ps1
```
Output binaries will be placed in `release\`.

</details>

---

## License

LocalFlow is licensed under the **MIT License** — see [LICENSE](LICENSE) for details.
The optional on-demand **TinyASR** Windows runtime (`tinyasr.dll`) is compiled from [dkaraush/tinyasr](https://github.com/dkaraush/tinyasr) and is licensed under **GPL-3.0-or-later**.
