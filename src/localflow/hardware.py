"""Lightweight hardware detection and automatic ASR/LLM recommendation."""

from __future__ import annotations

import ctypes
import logging
import os
import subprocess
import sys
from dataclasses import dataclass
from typing import Literal

from localflow.i18n import normalize_language

logger = logging.getLogger("localflow.hardware")

HardwareTier = Literal["cpu_light", "gpu_mid", "gpu_high", "gpu_ultra"]


@dataclass(frozen=True, slots=True)
class HardwareProfile:
    gpu_name: str = ""
    vram_gb: float = 0.0
    has_cuda: bool = False
    ram_gb: float = 8.0
    cpu_cores: int = 4
    ollama_installed: bool = False


@dataclass(frozen=True, slots=True)
class RecommendedSetup:
    tier: HardwareTier
    performance_profile: Literal["quality", "light_gpu", "zero_vram", "custom"]
    asr_backend: Literal["whisper", "tinyasr"]
    whisper_model: str
    whisper_device: Literal["auto", "cuda", "cpu"]
    whisper_compute_type: Literal["auto", "float16", "int8_float16", "int8"]
    whisper_beam_size: int
    llm_enabled: bool
    llm_backend: Literal["embedded", "ollama"]
    embedded_llm_model_id: str
    summary_en: str
    summary_ru: str


class _MEMORYSTATUSEX(ctypes.Structure):
    _fields_ = [
        ("dwLength", ctypes.c_ulong),
        ("dwMemoryLoad", ctypes.c_ulong),
        ("ullTotalPhys", ctypes.c_ulonglong),
        ("ullAvailPhys", ctypes.c_ulonglong),
        ("ullTotalPageFile", ctypes.c_ulonglong),
        ("ullAvailPageFile", ctypes.c_ulonglong),
        ("ullTotalVirtual", ctypes.c_ulonglong),
        ("ullAvailVirtual", ctypes.c_ulonglong),
        ("sullAvailExtendedVirtual", ctypes.c_ulonglong),
    ]


def _detect_ram_gb() -> float:
    if sys.platform == "win32":
        try:
            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return round(stat.ullTotalPhys / (1024.0 ** 3), 1)
        except Exception:
            pass
    try:
        pages = os.sysconf("SC_PHYS_PAGES")
        page_size = os.sysconf("SC_PAGE_SIZE")
        if pages > 0 and page_size > 0:
            return round((pages * page_size) / (1024.0 ** 3), 1)
    except Exception:
        pass
    return 8.0


def _detect_nvidia_gpu() -> tuple[str, float]:
    """Query nvidia-smi quickly for (gpu_name, vram_gb) without flashing a console window."""
    kwargs: dict[str, object] = {
        "capture_output": True,
        "text": True,
        "timeout": 1.5,
    }
    if sys.platform == "win32":
        kwargs["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0x08000000)
    try:
        proc = subprocess.run(
            ["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            **kwargs,  # type: ignore[arg-type]
        )
        if proc.returncode != 0 or not proc.stdout:
            return "", 0.0
        first_line = proc.stdout.strip().splitlines()[0]
        parts = [p.strip() for p in first_line.split(",", 1)]
        name = parts[0] if parts else ""
        vram_mb = float(parts[1]) if len(parts) > 1 else 0.0
        return name, round(max(0.0, vram_mb) / 1024.0, 1)
    except Exception:
        return "", 0.0


def _detect_ctranslate2_cuda() -> bool:
    try:
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count()) > 0
    except Exception:
        return False


def detect_hardware(*, probe_ollama: bool = False) -> HardwareProfile:
    """Inspect local GPU/VRAM, system RAM, CPU cores, and optionally Ollama availability."""
    ram_gb = _detect_ram_gb()
    cpu_cores = max(1, os.cpu_count() or 4)
    gpu_name, vram_gb = _detect_nvidia_gpu()
    has_cuda = bool(gpu_name and vram_gb > 0) or _detect_ctranslate2_cuda()
    ollama_installed = False
    if probe_ollama:
        try:
            from localflow.llm.ollama_polisher import find_ollama_launch_command

            ollama_installed = find_ollama_launch_command() is not None
        except Exception:
            ollama_installed = False
    return HardwareProfile(
        gpu_name=gpu_name,
        vram_gb=vram_gb,
        has_cuda=has_cuda,
        ram_gb=ram_gb,
        cpu_cores=cpu_cores,
        ollama_installed=ollama_installed,
    )


def recommend_setup(hw: HardwareProfile) -> RecommendedSetup:
    """Choose the best balanced ASR + embedded LLM setup for detected hardware."""
    if hw.vram_gb >= 11.0:
        return RecommendedSetup(
            tier="gpu_ultra",
            performance_profile="quality",
            asr_backend="whisper",
            whisper_model="large-v3-turbo",
            whisper_device="auto",
            whisper_compute_type="float16",
            whisper_beam_size=2,
            llm_enabled=True,
            llm_backend="embedded",
            embedded_llm_model_id="gemma4-e4b",
            summary_en="Whisper large-v3-turbo (fp16) + Gemma 4 E4B",
            summary_ru="Whisper large-v3-turbo (fp16) + Gemma 4 E4B",
        )
    if hw.vram_gb >= 7.0:
        return RecommendedSetup(
            tier="gpu_high",
            performance_profile="light_gpu",
            asr_backend="whisper",
            whisper_model="large-v3-turbo",
            whisper_device="auto",
            whisper_compute_type="int8_float16",
            whisper_beam_size=2,
            llm_enabled=True,
            llm_backend="embedded",
            embedded_llm_model_id="gemma3-4b",
            summary_en="Whisper large-v3-turbo + Gemma 3 4B",
            summary_ru="Whisper large-v3-turbo + Gemma 3 4B",
        )
    if hw.vram_gb >= 3.5 or (hw.has_cuda and hw.vram_gb == 0.0):
        return RecommendedSetup(
            tier="gpu_mid",
            performance_profile="light_gpu",
            asr_backend="whisper",
            whisper_model="small",
            whisper_device="auto",
            whisper_compute_type="int8_float16",
            whisper_beam_size=2,
            llm_enabled=True,
            llm_backend="embedded",
            embedded_llm_model_id="qwen25-1.5b",
            summary_en="Whisper small (GPU) + Qwen 2.5 1.5B",
            summary_ru="Whisper small (GPU) + Qwen 2.5 1.5B",
        )
    llm_ok = hw.ram_gb >= 7.0
    if llm_ok:
        en_sum = "Whisper small (CPU) + Qwen 2.5 1.5B (optional TinyASR 0 VRAM in Advanced)"
        ru_sum = "Whisper small (CPU) + Qwen 2.5 1.5B (опционально TinyASR 0 VRAM в Расширенных)"
    else:
        en_sum = "Whisper small (CPU), LLM off (low RAM)"
        ru_sum = "Whisper small (CPU), LLM выкл (мало ОЗУ)"
    return RecommendedSetup(
        tier="cpu_light",
        performance_profile="zero_vram",
        asr_backend="whisper",
        whisper_model="small",
        whisper_device="cpu",
        whisper_compute_type="int8",
        whisper_beam_size=2,
        llm_enabled=llm_ok,
        llm_backend="embedded",
        embedded_llm_model_id="qwen25-1.5b",
        summary_en=en_sum,
        summary_ru=ru_sum,
    )


def format_hardware_summary(hw: HardwareProfile, lang: str | None = None) -> str:
    """Format a concise single-line summary of detected PC hardware."""
    is_ru = normalize_language(lang) == "ru"
    parts: list[str] = []
    if hw.gpu_name:
        vram_txt = f"{hw.vram_gb:.0f}" if hw.vram_gb >= 1 else f"{hw.vram_gb:.1f}"
        parts.append(f"{hw.gpu_name} ({vram_txt} GB VRAM)" if hw.vram_gb > 0 else hw.gpu_name)
    elif hw.has_cuda:
        parts.append("CUDA GPU")
    else:
        parts.append("CPU (без GPU)" if is_ru else "CPU only")
    ram_txt = f"{hw.ram_gb:.0f}" if hw.ram_gb >= 1 else f"{hw.ram_gb:.1f}"
    parts.append(f"{ram_txt} GB RAM")
    parts.append(f"{hw.cpu_cores} {'ядер' if is_ru else 'cores'}")
    return " · ".join(parts)
