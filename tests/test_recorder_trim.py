import unittest

import numpy as np

from localflow.audio.recorder import trim_edge_silence
from localflow.audio.sound_fx import get_sound_buffer


class TestAudioAndSoundFx(unittest.TestCase):
    def test_trim_edge_silence_all_silence_returns_empty(self) -> None:
        audio = np.zeros(16000, dtype=np.float32)
        trimmed = trim_edge_silence(audio)
        self.assertEqual(trimmed.size, 0)

    def test_trim_edge_silence_preserves_speech_with_padding(self) -> None:
        audio = np.zeros(16000, dtype=np.float32)
        audio[8000:8800] = 0.25  # 50 ms speech burst in the middle
        trimmed = trim_edge_silence(audio, sample_rate=16000, pad_ms=100)
        # 100ms before + 800 samples + 100ms after = 1600 + 800 + 1600 = 4000
        self.assertEqual(len(trimmed), 4000)
        self.assertGreater(float(np.max(np.abs(trimmed))), 0.2)

    def test_sound_cues_are_valid_wav_headers(self) -> None:
        for kind in ("start", "stop", "cancel"):
            buf = get_sound_buffer(kind)
            self.assertIsNotNone(buf)
            assert buf is not None
            self.assertTrue(buf.startswith(b"RIFF"))
            self.assertIn(b"WAVE", buf[:16])

    def test_resolve_input_device_by_name_and_stale_index_fallback(self) -> None:
        from unittest.mock import patch

        from localflow.audio.recorder import AudioDeviceInfo, resolve_input_device

        devs = [
            AudioDeviceInfo(index=2, name="USB Condenser Mic", max_input_channels=1, is_default=False),
            AudioDeviceInfo(index=5, name="Headset Mic", max_input_channels=1, is_default=True),
        ]
        with patch("localflow.audio.recorder.list_input_devices", return_value=devs):
            # Shifted index (was 7, now 2): resolved stably by name
            self.assertEqual(resolve_input_device(7, "USB Condenser Mic"), 2)
            # Valid index without name stays intact
            self.assertEqual(resolve_input_device(5, ""), 5)
            # Stale index (99) without matching name falls back to system default (None)
            self.assertIsNone(resolve_input_device(99, "Disconnected BT"))

    def test_audio_recorder_falls_back_to_default_on_portaudio_error(self) -> None:
        from unittest.mock import patch

        import sounddevice as sd

        from localflow.audio.recorder import AudioDeviceInfo, AudioRecorder

        calls: list[int | None] = []

        class _FakeStream:
            def __init__(self, *, device=None, **_kwargs):
                calls.append(device)
                if device is not None:
                    raise sd.PortAudioError("Invalid number of channels", -9998)

            def start(self) -> None:
                pass

            def stop(self) -> None:
                pass

            def close(self) -> None:
                pass

        devs = [AudioDeviceInfo(index=3, name="Broken Mic", max_input_channels=1, is_default=False)]
        rec = AudioRecorder()
        with (
            patch("localflow.audio.recorder.list_input_devices", return_value=devs),
            patch("localflow.audio.recorder.sd.InputStream", _FakeStream),
        ):
            rec.start(device_index=3, device_name="Broken Mic")
            self.assertTrue(rec.is_recording)
            self.assertTrue(rec.last_fallback_used)
            self.assertEqual(calls, [3, None])
            rec.stop()

    def test_find_local_whisper_model_path_does_not_import_faster_whisper(self) -> None:
        import sys
        from unittest.mock import patch

        from localflow.llm.downloader import find_local_whisper_model_path, resolve_whisper_repo_id

        self.assertEqual(resolve_whisper_repo_id("large-v3-turbo"), "mobiuslabsgmbh/faster-whisper-large-v3-turbo")
        with patch.dict(sys.modules, {"faster_whisper": None, "faster_whisper.utils": None}):
            # Should not attempt to import faster_whisper/ctranslate2 at all
            res = find_local_whisper_model_path("small", allow_global_cache=True)
            self.assertTrue(res is None or res.is_dir())


if __name__ == "__main__":
    unittest.main()
