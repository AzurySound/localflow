from __future__ import annotations

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

from localflow.asr.whisper_engine import WhisperEngine


def _speech_audio() -> np.ndarray:
    t = np.linspace(0, 0.5, 8000, dtype=np.float32)
    return 0.25 * np.sin(2 * np.pi * 440.0 * t)


def test_transcribe_recovers_from_cuda_error_and_lazy_generator(tmp_path) -> None:
    calls: list[tuple[str, str]] = []
    transcribe_count = 0

    class _FakeWhisperModel:
        def __init__(self, model_source: str, device: str, compute_type: str, local_files_only: bool = True) -> None:
            calls.append((device, compute_type))
            self.device = device

        def transcribe(self, audio: np.ndarray, **kwargs):
            nonlocal transcribe_count
            if audio.size == 3200:
                return iter([]), SimpleNamespace(language="en", language_probability=0.99)
            transcribe_count += 1
            if transcribe_count == 1:
                # Simulate lazy generator failing mid-iteration on CUDA encode()
                def _failing_gen():
                    raise RuntimeError("CUDA failed with error unknown error")
                    yield  # pragma: no cover

                return _failing_gen(), SimpleNamespace(language="en", language_probability=0.99)
            return iter([SimpleNamespace(text="Recovered text", no_speech_prob=0.05, avg_logprob=-0.2)]), SimpleNamespace(
                language="en",
                language_probability=0.99,
            )

    fake_mod = SimpleNamespace(WhisperModel=_FakeWhisperModel)
    with (
        patch.dict(sys.modules, {"faster_whisper": fake_mod}),
        patch("localflow.llm.downloader.find_local_whisper_model_path", return_value=tmp_path),
    ):
        engine = WhisperEngine(model_name="large-v3-turbo", device="auto", compute_type="float16")
        status = engine.load()
        assert status.device == "cuda"

        text = engine.transcribe(_speech_audio())
        assert text == "Recovered text"
        assert calls == [("cuda", "float16"), ("cuda", "float16")]
        assert transcribe_count == 2


def test_transcribe_segments_falls_back_to_cpu_when_cuda_reload_fails(tmp_path) -> None:
    load_attempts: list[tuple[str, str]] = []
    cuda_loads = 0

    class _FakeWhisperModel:
        def __init__(self, model_source: str, device: str, compute_type: str, local_files_only: bool = True) -> None:
            nonlocal cuda_loads
            load_attempts.append((device, compute_type))
            if device == "cuda":
                cuda_loads += 1
                if cuda_loads >= 2:
                    raise RuntimeError("CUDA driver version is insufficient")
            self.device = device

        def transcribe(self, audio: np.ndarray, **kwargs):
            if audio.size == 3200:
                return iter([]), SimpleNamespace(language="ru", language_probability=0.95)
            if self.device == "cuda":
                raise RuntimeError("CUDA failed with error unknown error")
            return iter(
                [SimpleNamespace(start=0.0, end=0.5, text="Привет мир", no_speech_prob=0.05, avg_logprob=-0.2)]
            ), SimpleNamespace(language="ru", language_probability=0.95)

    fake_mod = SimpleNamespace(WhisperModel=_FakeWhisperModel)
    with (
        patch.dict(sys.modules, {"faster_whisper": fake_mod}),
        patch("localflow.llm.downloader.find_local_whisper_model_path", return_value=tmp_path),
    ):
        engine = WhisperEngine(model_name="large-v3-turbo", device="cuda", compute_type="float16")
        assert engine.load().device == "cuda"

        segs = engine.transcribe_segments(_speech_audio())
        assert len(segs) == 1
        assert segs[0].text == "Привет мир"
        assert engine.status.device == "cpu"
        assert engine.status.compute_type == "int8"
        assert load_attempts == [("cuda", "float16"), ("cuda", "float16"), ("cpu", "int8")]


def test_transcribe_does_not_retry_infinitely_or_on_non_cuda_errors(tmp_path) -> None:
    recover_calls = 0

    class _FakeWhisperModel:
        def __init__(self, model_source: str, device: str, compute_type: str, local_files_only: bool = True) -> None:
            nonlocal recover_calls
            recover_calls += 1

        def transcribe(self, audio: np.ndarray, **kwargs):
            if audio.size == 3200:
                return iter([]), SimpleNamespace(language="en", language_probability=0.99)
            raise RuntimeError("Invalid audio buffer")

    fake_mod = SimpleNamespace(WhisperModel=_FakeWhisperModel)
    with (
        patch.dict(sys.modules, {"faster_whisper": fake_mod}),
        patch("localflow.llm.downloader.find_local_whisper_model_path", return_value=tmp_path),
    ):
        engine = WhisperEngine(model_name="large-v3-turbo", device="auto", compute_type="float16")
        engine.load()
        with pytest.raises(RuntimeError, match="Invalid audio buffer"):
            engine.transcribe(_speech_audio())
        assert recover_calls == 1

    # Also verify CUDA error recovers only once if retry still fails
    cuda_recover_calls = 0

    class _AlwaysFailCudaModel:
        def __init__(self, model_source: str, device: str, compute_type: str, local_files_only: bool = True) -> None:
            nonlocal cuda_recover_calls
            cuda_recover_calls += 1

        def transcribe(self, audio: np.ndarray, **kwargs):
            if audio.size == 3200:
                return iter([]), SimpleNamespace(language="en", language_probability=0.99)
            raise RuntimeError("CUDA failed with error unknown error")

    fake_mod2 = SimpleNamespace(WhisperModel=_AlwaysFailCudaModel)
    with (
        patch.dict(sys.modules, {"faster_whisper": fake_mod2}),
        patch("localflow.llm.downloader.find_local_whisper_model_path", return_value=tmp_path),
    ):
        engine2 = WhisperEngine(model_name="large-v3-turbo", device="auto", compute_type="float16")
        engine2.load()
        with pytest.raises(RuntimeError, match="CUDA failed"):
            engine2.transcribe(_speech_audio())
        assert cuda_recover_calls == 2  # initial load + 1 recovery load
