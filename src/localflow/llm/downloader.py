"""Resumable HTTP downloader for llama.cpp runtime and GGUF LLM models."""

from __future__ import annotations

import gzip
import os
import sys
import threading
import time
import zipfile
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import httpx

from localflow import __version__
from localflow.i18n import tr
from localflow.llm.model_catalog import (
    DIARIZATION_MODEL_FILENAME,
    DIARIZATION_MODEL_URL,
    EmbeddedModelSpec,
    find_diarization_model_path,
    find_llama_server_binary,
    get_diarization_models_dir,
    get_llama_runtime_dir,
    get_llm_models_dir,
)

LLAMA_CPP_LATEST_RELEASE_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases/latest"
LLAMA_CPP_RELEASES_LIST_API = "https://api.github.com/repos/ggml-org/llama.cpp/releases?per_page=8"


class DownloadCancelledError(RuntimeError):
    """Raised when the user cancels an active download."""


@dataclass(frozen=True, slots=True)
class DownloadProgress:
    stage: str
    downloaded_bytes: int
    total_bytes: int
    speed_mb_s: float = 0.0

    @property
    def percent(self) -> int:
        if self.total_bytes <= 0:
            return 0
        return max(0, min(100, int(round(self.downloaded_bytes * 100.0 / self.total_bytes))))


ProgressCallback = Callable[[DownloadProgress], None]


def download_file(
    url: str,
    dest_path: Path,
    *,
    stage: str = "Downloading",
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    chunk_size: int = 262_144,
) -> Path:
    """Download a file with .part resume support, progress reporting, and cancellation."""
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest_path.with_name(dest_path.name + ".part")

    existing = part_path.stat().st_size if part_path.is_file() else 0
    headers = {"User-Agent": f"LocalFlow/{__version__}"}
    if existing > 0:
        headers["Range"] = f"bytes={existing}-"

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
        follow_redirects=True,
        trust_env=True,
    )

    try:
        with http.stream("GET", url, headers=headers) as resp:
            if resp.status_code == 416 and existing > 0:
                # Stale partial file larger than remote: restart from byte 0
                part_path.unlink(missing_ok=True)
                existing = 0
                headers.pop("Range", None)
                return download_file(
                    url,
                    dest_path,
                    stage=stage,
                    on_progress=on_progress,
                    cancel_event=cancel_event,
                    client=http,
                    chunk_size=chunk_size,
                )

            resp.raise_for_status()

            is_resumed = resp.status_code == 206 and existing > 0
            if not is_resumed:
                existing = 0

            content_len_hdr = resp.headers.get("content-length")
            remaining_len = int(content_len_hdr) if content_len_hdr and content_len_hdr.isdigit() else 0
            total_bytes = (existing + remaining_len) if remaining_len > 0 else 0

            mode = "ab" if is_resumed else "wb"
            downloaded = existing
            started_at = time.monotonic()
            session_bytes = 0
            last_emit = 0.0

            if on_progress is not None:
                on_progress(DownloadProgress(stage=stage, downloaded_bytes=downloaded, total_bytes=total_bytes))

            with part_path.open(mode) as fh:
                for chunk in resp.iter_bytes(chunk_size=chunk_size):
                    if cancel_event is not None and cancel_event.is_set():
                        raise DownloadCancelledError("Загрузка отменена пользователем")
                    if not chunk:
                        continue
                    fh.write(chunk)
                    downloaded += len(chunk)
                    session_bytes += len(chunk)

                    now = time.monotonic()
                    if on_progress is not None and (now - last_emit >= 0.12 or (total_bytes and downloaded >= total_bytes)):
                        elapsed = max(0.001, now - started_at)
                        speed = (session_bytes / (1024 * 1024)) / elapsed
                        on_progress(
                            DownloadProgress(
                                stage=stage,
                                downloaded_bytes=downloaded,
                                total_bytes=total_bytes,
                                speed_mb_s=speed,
                            )
                        )
                        last_emit = now

            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Загрузка отменена пользователем")

        part_path.replace(dest_path)
        if on_progress is not None:
            final_size = dest_path.stat().st_size
            on_progress(
                DownloadProgress(
                    stage=stage,
                    downloaded_bytes=final_size,
                    total_bytes=final_size,
                    speed_mb_s=0.0,
                )
            )
        return dest_path
    finally:
        if owns_client:
            http.close()


def _select_llama_windows_asset(assets: list[dict[str, object]]) -> tuple[str, str] | None:
    """Pick the best official Windows x64 llama.cpp asset (preferring Vulkan, fallback to CPU)."""
    preferred_patterns = (
        ("win-vulkan-x64.zip",),
        ("win-cpu-x64.zip",),
        ("win-avx2-x64.zip",),
    )
    for patterns in preferred_patterns:
        for asset in assets:
            name = str(asset.get("name") or "")
            url = str(asset.get("browser_download_url") or "")
            low = name.lower()
            if url and all(p in low for p in patterns):
                return name, url
    return None


def download_llama_runtime(
    *,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> Path:
    """Download and extract llama-server.exe (+ DLLs) from official ggml-org/llama.cpp releases."""
    existing = find_llama_server_binary(base_dir)
    if existing is not None:
        return existing

    runtime_dir = get_llama_runtime_dir(base_dir)
    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
        follow_redirects=True,
        trust_env=True,
    )

    try:
        if on_progress is not None:
            on_progress(DownloadProgress(stage=tr("dl.stage_search_llama", lang), downloaded_bytes=0, total_bytes=0))

        gh_headers = {"User-Agent": f"LocalFlow/{__version__}", "Accept": "application/vnd.github+json"}
        picked: tuple[str, str] | None = None

        rel_resp = http.get(LLAMA_CPP_LATEST_RELEASE_API, headers=gh_headers)
        rel_resp.raise_for_status()
        release_data = rel_resp.json()
        assets = release_data.get("assets") if isinstance(release_data, dict) else None
        if isinstance(assets, list):
            picked = _select_llama_windows_asset(assets)

        # Fallback: latest release may still be uploading CI binaries; check recent releases
        if picked is None:
            list_resp = http.get(LLAMA_CPP_RELEASES_LIST_API, headers=gh_headers)
            list_resp.raise_for_status()
            releases = list_resp.json()
            if isinstance(releases, list):
                for rel in releases:
                    if not isinstance(rel, dict) or rel.get("draft"):
                        continue
                    rel_assets = rel.get("assets")
                    if isinstance(rel_assets, list):
                        picked = _select_llama_windows_asset(rel_assets)
                        if picked is not None:
                            break

        if picked is None:
            raise RuntimeError("Windows x64 llama.cpp release archive (Vulkan/CPU) not found")

        asset_name, asset_url = picked
        archive_path = runtime_dir / asset_name
        try:
            download_file(
                asset_url,
                archive_path,
                stage=tr("dl.stage_llama", lang),
                on_progress=on_progress,
                cancel_event=cancel_event,
                client=http,
            )

            if on_progress is not None:
                on_progress(DownloadProgress(stage=tr("dl.stage_extract_llama", lang), downloaded_bytes=0, total_bytes=0))

            extracted_server: Path | None = None
            with zipfile.ZipFile(archive_path, "r") as zf:
                for member in zf.infolist():
                    if member.is_dir():
                        continue
                    fname = Path(member.filename).name
                    low = fname.lower()
                    if low == "llama-server.exe" or low.endswith(".dll"):
                        target = runtime_dir / fname
                        with zf.open(member, "r") as src, target.open("wb") as dst:
                            while True:
                                buf = src.read(262_144)
                                if not buf:
                                    break
                                dst.write(buf)
                        if low == "llama-server.exe":
                            extracted_server = target
            if extracted_server is None or not extracted_server.is_file():
                raise RuntimeError("llama-server.exe was not found in the llama.cpp archive")
            return extracted_server
        finally:
            archive_path.unlink(missing_ok=True)
    finally:
        if owns_client:
            http.close()


def download_embedded_llm_model(
    spec: EmbeddedModelSpec,
    *,
    base_dir: Path | None = None,
    ensure_runtime: bool = True,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> Path:
    """Ensure llama-server runtime is installed, then download the selected GGUF model."""
    if ensure_runtime and find_llama_server_binary(base_dir) is None:
        download_llama_runtime(
            base_dir=base_dir,
            on_progress=on_progress,
            cancel_event=cancel_event,
            client=client,
            lang=lang,
        )

    dest = get_llm_models_dir(base_dir) / spec.filename
    if dest.is_file() and dest.stat().st_size > 1_000_000:
        return dest

    return download_file(
        spec.url,
        dest,
        stage=tr("dl.stage_model", lang, name=spec.name),
        on_progress=on_progress,
        cancel_event=cancel_event,
        client=client,
    )


_WHISPER_FALLBACK_REPOS: dict[str, str] = {
    "tiny": "Systran/faster-whisper-tiny",
    "tiny.en": "Systran/faster-whisper-tiny.en",
    "base": "Systran/faster-whisper-base",
    "base.en": "Systran/faster-whisper-base.en",
    "small": "Systran/faster-whisper-small",
    "small.en": "Systran/faster-whisper-small.en",
    "medium": "Systran/faster-whisper-medium",
    "medium.en": "Systran/faster-whisper-medium.en",
    "large-v1": "Systran/faster-whisper-large-v1",
    "large-v2": "Systran/faster-whisper-large-v2",
    "large-v3": "Systran/faster-whisper-large-v3",
    "distil-large-v2": "Systran/faster-distil-whisper-large-v2",
    "distil-large-v3": "Systran/faster-distil-whisper-large-v3",
    "large-v3-turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
    "turbo": "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
}

_WHISPER_ALLOWED_EXACT: frozenset[str] = frozenset(
    {"config.json", "preprocessor_config.json", "model.bin", "tokenizer.json"}
)


def resolve_whisper_repo_id(model_name: str) -> str:
    """Resolve a faster-whisper model name (e.g. 'small') to its Hugging Face repo_id."""
    cleaned = (model_name or "").strip()
    if "/" in cleaned:
        return cleaned
    if cleaned in _WHISPER_FALLBACK_REPOS:
        return _WHISPER_FALLBACK_REPOS[cleaned]
    try:
        import faster_whisper.utils as fw_utils

        repo = getattr(fw_utils, "_MODELS", {}).get(cleaned)
        if repo:
            return str(repo)
    except Exception:
        pass
    raise ValueError(f"Unknown Whisper model: {model_name!r}")


def _find_hf_cached_whisper_dir(model_name: str) -> Path | None:
    """Inspect local Hugging Face hub cache without importing faster_whisper/ctranslate2."""
    try:
        repo_id = resolve_whisper_repo_id(model_name)
    except ValueError:
        return None
    cache_roots: list[Path] = []
    for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
        raw = (os.environ.get(env_key) or "").strip()
        if raw:
            cache_roots.append(Path(raw))
    hf_home = (os.environ.get("HF_HOME") or "").strip()
    if hf_home:
        cache_roots.append(Path(hf_home) / "hub")
    cache_roots.append(Path.home() / ".cache" / "huggingface" / "hub")

    repo_folder = f"models--{repo_id.replace('/', '--')}"
    seen: set[Path] = set()
    for root in cache_roots:
        if root in seen:
            continue
        seen.add(root)
        snapshots_dir = root / repo_folder / "snapshots"
        if not snapshots_dir.is_dir():
            continue
        try:
            candidates = sorted(
                (p for p in snapshots_dir.iterdir() if p.is_dir()),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
        except OSError:
            continue
        for snap in candidates:
            model_bin = snap / "model.bin"
            if model_bin.is_file():
                return snap
    return None


def get_whisper_model_dir(model_name: str, base_dir: Path | None = None) -> Path:
    """Return local directory for a Whisper model inside <data_dir>/models/whisper/<name>."""
    from localflow.config import get_whisper_models_dir

    safe = (model_name or "small").strip().replace("/", "--").replace("\\", "--")
    return get_whisper_models_dir(base_dir) / safe


def is_whisper_model_downloaded(model_name: str, base_dir: Path | None = None) -> bool:
    """Return True if model.bin and config.json exist locally inside our managed whisper dir."""
    model_dir = get_whisper_model_dir(model_name, base_dir=base_dir)
    model_bin = model_dir / "model.bin"
    config_json = model_dir / "config.json"
    return model_bin.is_file() and model_bin.stat().st_size > 1_000_000 and config_json.is_file()


def find_local_whisper_model_path(
    model_name: str,
    *,
    base_dir: Path | None = None,
    allow_global_cache: bool | None = None,
) -> Path | None:
    """Return local directory path if Whisper model is already available without downloading."""
    from localflow.config import is_portable_mode

    candidate = Path(model_name)
    if candidate.is_dir() and (candidate / "model.bin").is_file():
        return candidate

    if is_whisper_model_downloaded(model_name, base_dir=base_dir):
        return get_whisper_model_dir(model_name, base_dir=base_dir)

    use_global = (not is_portable_mode()) if allow_global_cache is None else bool(allow_global_cache)
    if use_global and base_dir is None:
        cached = _find_hf_cached_whisper_dir(model_name)
        if cached is not None:
            return cached
    return None


def _is_whisper_required_file(filename: str) -> bool:
    return filename in _WHISPER_ALLOWED_EXACT or filename.startswith("vocabulary.")


def download_whisper_model(
    model_name: str,
    *,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> Path:
    """Download faster-whisper CTranslate2 model files into <data_dir>/models/whisper/<name> with progress."""
    model_dir = get_whisper_model_dir(model_name, base_dir=base_dir)
    if is_whisper_model_downloaded(model_name, base_dir=base_dir):
        return model_dir

    repo_id = resolve_whisper_repo_id(model_name)
    stage_label = f"Whisper {model_name}"
    if on_progress is not None:
        on_progress(DownloadProgress(stage=stage_label, downloaded_bytes=0, total_bytes=0))

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
        follow_redirects=True,
        trust_env=True,
    )
    try:
        api_url = f"https://huggingface.co/api/models/{repo_id}?blobs=true"
        resp = http.get(api_url, headers={"User-Agent": f"LocalFlow/{__version__}"})
        resp.raise_for_status()
        meta = resp.json()
        siblings = meta.get("siblings") if isinstance(meta, dict) else None

        files: list[tuple[str, int]] = []
        if isinstance(siblings, list):
            for item in siblings:
                if not isinstance(item, dict):
                    continue
                fname = str(item.get("rfilename") or "")
                if not fname or "/" in fname or not _is_whisper_required_file(fname):
                    continue
                size = int(item.get("size") or 0)
                if size <= 0 and isinstance(item.get("lfs"), dict):
                    size = int(item["lfs"].get("size") or 0)
                files.append((fname, size))

        if not files:
            files = [
                ("config.json", 0),
                ("tokenizer.json", 0),
                ("vocabulary.txt", 0),
                ("model.bin", 0),
            ]

        # Download small metadata files first, then model.bin so progress is smooth
        files.sort(key=lambda pair: (pair[0] == "model.bin", pair[0]))
        total_all = sum(sz for _, sz in files if sz > 0)
        completed_bytes = 0
        model_dir.mkdir(parents=True, exist_ok=True)

        for fname, expected_size in files:
            if cancel_event is not None and cancel_event.is_set():
                raise DownloadCancelledError("Download cancelled")
            dest = model_dir / fname
            if dest.is_file() and (expected_size <= 0 or dest.stat().st_size == expected_size):
                completed_bytes += dest.stat().st_size
                continue

            file_url = f"https://huggingface.co/{repo_id}/resolve/main/{fname}"

            def _file_progress(
                fp: DownloadProgress,
                base_done: int = completed_bytes,
                known_total: int = total_all,
            ) -> None:
                if on_progress is None:
                    return
                agg_done = base_done + fp.downloaded_bytes
                agg_total = max(known_total, base_done + fp.total_bytes) if fp.total_bytes > 0 else known_total
                on_progress(
                    DownloadProgress(
                        stage=stage_label,
                        downloaded_bytes=agg_done,
                        total_bytes=agg_total,
                        speed_mb_s=fp.speed_mb_s,
                    )
                )

            download_file(
                file_url,
                dest,
                stage=stage_label,
                on_progress=_file_progress,
                cancel_event=cancel_event,
                client=http,
            )
            completed_bytes += dest.stat().st_size

        return model_dir
    finally:
        if owns_client:
            http.close()


def download_diarization_model(
    *,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> Path:
    """Download the lightweight ONNX speaker-embedding model (~26 MB) into models/diarization."""
    existing = find_diarization_model_path(base_dir)
    if existing is not None:
        return existing

    dest_path = get_diarization_models_dir(base_dir) / DIARIZATION_MODEL_FILENAME
    return download_file(
        DIARIZATION_MODEL_URL,
        dest_path,
        stage=tr("download.stage.diarization", lang),
        on_progress=on_progress,
        cancel_event=cancel_event,
        client=client,
    )


def get_models_disk_usage(base_dir: Path | None = None) -> tuple[int, list[Path]]:
    """Return (total_bytes, gguf_files) across local LLM, Whisper, and TinyASR model directories."""
    from localflow.config import get_app_data_dir, get_whisper_models_dir

    root = base_dir or get_app_data_dir()
    llm_dir = root / "models" / "llm"
    whisper_dir = get_whisper_models_dir(root)
    tinyasr_dir = root / "models" / "tinyasr"
    total_bytes = 0
    gguf_files: list[Path] = []
    if llm_dir.is_dir():
        for f in sorted(llm_dir.rglob("*.gguf")):
            if f.is_file():
                gguf_files.append(f)
                try:
                    total_bytes += f.stat().st_size
                except OSError:
                    pass
    for extra_dir in (whisper_dir, tinyasr_dir):
        if extra_dir.is_dir():
            for f in extra_dir.rglob("*"):
                if f.is_file():
                    try:
                        total_bytes += f.stat().st_size
                    except OSError:
                        pass
    return total_bytes, gguf_files


# ---------------------------------------------------------------------------
# Telegram TinyASR runtime (tinyasr.dll) & quantized model packs
# ---------------------------------------------------------------------------

TINYASR_RUNTIME_URL = (
    "https://github.com/AzurySound/localflow/releases/download/tinyasr-runtime-v1/tinyasr-win-x64.zip"
)
TINYASR_HF_BASE = "https://huggingface.co/TelegramMessenger/TinyASR/resolve/main/models"
TINYASR_MODEL_PACKS: dict[str, tuple[str, str, int]] = {
    "en-ru-uk": ("en-ru-uk.tzf.gz", "en-ru-uk.tzf", 34),
}
TINYASR_VAD_FILES = ("silero_vad.onnx.gz", "silero_vad.onnx")
TINYASR_LID_FILES = ("tinylid.bin.gz", "tinylid.bin")


def get_tinyasr_models_dir(base_dir: Path | None = None) -> Path:
    """Return directory where TinyASR model files are stored locally."""
    from localflow.config import get_app_data_dir

    root = base_dir or get_app_data_dir()
    path = root / "models" / "tinyasr"
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_tinyasr_runtime_dir(base_dir: Path | None = None) -> Path:
    """Return directory where optional TinyASR runtime DLL is stored."""
    from localflow.config import get_app_data_dir

    root = base_dir or get_app_data_dir()
    path = root / "runtime" / "tinyasr"
    path.mkdir(parents=True, exist_ok=True)
    return path


def find_tinyasr_runtime_path(base_dir: Path | None = None) -> Path | None:
    """Locate tinyasr.dll in local data dir or beside frozen executable."""
    from localflow.config import get_app_data_dir

    root = base_dir or get_app_data_dir()
    candidates = [root / "runtime" / "tinyasr" / "tinyasr.dll"]
    if base_dir is None and getattr(sys, "frozen", False):
        candidates.append(Path(sys.executable).resolve().parent / "runtime" / "tinyasr" / "tinyasr.dll")
    for candidate in candidates:
        if candidate.is_file() and candidate.stat().st_size > 0:
            return candidate
    return None


def get_tinyasr_pack_paths(
    model_pack: str = "en-ru-uk",
    base_dir: Path | None = None,
) -> tuple[Path, Path, Path]:
    """Return expected local paths for (asr_tzf, vad_onnx, lid_bin)."""
    pack_key = model_pack if model_pack in TINYASR_MODEL_PACKS else "en-ru-uk"
    _gz_name, local_name, _approx_mb = TINYASR_MODEL_PACKS[pack_key]
    models_dir = get_tinyasr_models_dir(base_dir)
    return (
        models_dir / local_name,
        models_dir / TINYASR_VAD_FILES[1],
        models_dir / TINYASR_LID_FILES[1],
    )


def is_tinyasr_downloaded(
    model_pack: str = "en-ru-uk",
    base_dir: Path | None = None,
) -> bool:
    """Return True when tinyasr.dll and all required model files are present and non-empty."""
    if find_tinyasr_runtime_path(base_dir) is None:
        return False
    asr_path, vad_path, lid_path = get_tinyasr_pack_paths(model_pack, base_dir)
    return all(p.is_file() and p.stat().st_size > 0 for p in (asr_path, vad_path, lid_path))


def _download_and_gunzip(
    url: str,
    dest_path: Path,
    *,
    stage: str,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
) -> Path:
    """Download a .gz asset, stream-decompress into a temp file, atomically replace dest_path."""
    gz_path = dest_path.with_name(dest_path.name + ".gz")
    tmp_path = dest_path.with_name(dest_path.name + ".tmp")
    try:
        download_file(
            url,
            gz_path,
            stage=stage,
            on_progress=on_progress,
            cancel_event=cancel_event,
            client=client,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled")
        dest_path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(gz_path, "rb") as src, tmp_path.open("wb") as dst:
            while True:
                if cancel_event is not None and cancel_event.is_set():
                    raise DownloadCancelledError("Download cancelled")
                buf = src.read(262_144)
                if not buf:
                    break
                dst.write(buf)
        tmp_path.replace(dest_path)
        return dest_path
    finally:
        gz_path.unlink(missing_ok=True)
        tmp_path.unlink(missing_ok=True)


def download_tinyasr_runtime(
    *,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> Path:
    """Download and extract tinyasr.dll (+ LICENSE) from the optional GitHub Release asset."""
    existing = find_tinyasr_runtime_path(base_dir)
    if existing is not None:
        return existing

    runtime_dir = get_tinyasr_runtime_dir(base_dir)
    archive_path = runtime_dir / "tinyasr-win-x64.zip"
    try:
        download_file(
            TINYASR_RUNTIME_URL,
            archive_path,
            stage=tr("dl.stage_tinyasr_runtime", lang),
            on_progress=on_progress,
            cancel_event=cancel_event,
            client=client,
        )
        if cancel_event is not None and cancel_event.is_set():
            raise DownloadCancelledError("Download cancelled")

        extracted_dll: Path | None = None
        with zipfile.ZipFile(archive_path, "r") as zf:
            for member in zf.infolist():
                if member.is_dir():
                    continue
                fname = Path(member.filename).name
                low = fname.lower()
                if low == "tinyasr.dll" or low == "license":
                    target = runtime_dir / fname
                    tmp = runtime_dir / (fname + ".tmp")
                    try:
                        with zf.open(member, "r") as src, tmp.open("wb") as dst:
                            while True:
                                buf = src.read(262_144)
                                if not buf:
                                    break
                                dst.write(buf)
                        tmp.replace(target)
                    finally:
                        tmp.unlink(missing_ok=True)
                    if low == "tinyasr.dll":
                        extracted_dll = target
        if extracted_dll is None or not extracted_dll.is_file():
            raise RuntimeError("tinyasr.dll not found inside downloaded TinyASR archive")
        return extracted_dll
    finally:
        archive_path.unlink(missing_ok=True)


def download_tinyasr_bundle(
    model_pack: str = "en-ru-uk",
    *,
    base_dir: Path | None = None,
    on_progress: ProgressCallback | None = None,
    cancel_event: threading.Event | None = None,
    client: httpx.Client | None = None,
    lang: str | None = None,
) -> tuple[Path, Path, Path, Path]:
    """Download missing TinyASR runtime DLL and model files, returning (dll, asr, vad, lid)."""
    pack_key = model_pack if model_pack in TINYASR_MODEL_PACKS else "en-ru-uk"
    gz_name, _local_name, _approx_mb = TINYASR_MODEL_PACKS[pack_key]
    asr_path, vad_path, lid_path = get_tinyasr_pack_paths(pack_key, base_dir)

    owns_client = client is None
    http = client or httpx.Client(
        timeout=httpx.Timeout(connect=20.0, read=60.0, write=30.0, pool=20.0),
        follow_redirects=True,
        trust_env=True,
    )
    try:
        dll_path = find_tinyasr_runtime_path(base_dir)
        if dll_path is None:
            dll_path = download_tinyasr_runtime(
                base_dir=base_dir,
                on_progress=on_progress,
                cancel_event=cancel_event,
                client=http,
                lang=lang,
            )

        if not (asr_path.is_file() and asr_path.stat().st_size > 0):
            _download_and_gunzip(
                f"{TINYASR_HF_BASE}/{gz_name}",
                asr_path,
                stage=tr("dl.stage_tinyasr_model", lang, name=pack_key),
                on_progress=on_progress,
                cancel_event=cancel_event,
                client=http,
            )

        if not (vad_path.is_file() and vad_path.stat().st_size > 0):
            _download_and_gunzip(
                f"{TINYASR_HF_BASE}/{TINYASR_VAD_FILES[0]}",
                vad_path,
                stage=tr("dl.stage_tinyasr_vad", lang),
                on_progress=on_progress,
                cancel_event=cancel_event,
                client=http,
            )

        if not (lid_path.is_file() and lid_path.stat().st_size > 0):
            _download_and_gunzip(
                f"{TINYASR_HF_BASE}/{TINYASR_LID_FILES[0]}",
                lid_path,
                stage=tr("dl.stage_tinyasr_lid", lang),
                on_progress=on_progress,
                cancel_event=cancel_event,
                client=http,
            )

        return dll_path, asr_path, vad_path, lid_path
    finally:
        if owns_client:
            http.close()
