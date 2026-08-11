from __future__ import annotations

import tempfile
import unittest
import wave
from pathlib import Path

import numpy as np

from reference_audio import analyze_reference_audio, load_reference_audio_for_codec


class ReferenceAudioTests(unittest.TestCase):
    def _write_wave(self, path: Path, *, sample_rate: int = 16_000, seconds: float = 4.0) -> None:
        samples = int(sample_rate * seconds)
        time_axis = np.arange(samples, dtype=np.float64) / sample_rate
        waveform = (0.2 * np.sin(2.0 * np.pi * 220.0 * time_axis)).astype(np.float32)
        pcm = np.round(waveform * 32767.0).astype("<i2")
        with wave.open(str(path), "wb") as stream:
            stream.setnchannels(1)
            stream.setsampwidth(2)
            stream.setframerate(sample_rate)
            stream.writeframes(pcm.tobytes())

    def test_clean_reference_report(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "reference.wav"
            self._write_wave(path)
            report = analyze_reference_audio(path)
            self.assertAlmostEqual(report.duration_seconds, 4.0, places=2)
            self.assertEqual(report.sample_rate, 16_000)
            self.assertEqual(report.channels, 1)
            self.assertLess(report.clipping_ratio, 0.001)
            self.assertLess(abs(report.dc_offset), 0.01)

    def test_codec_loader_resamples_and_converts_channels(self) -> None:
        with tempfile.TemporaryDirectory() as temporary_dir:
            path = Path(temporary_dir) / "reference.wav"
            self._write_wave(path, sample_rate=16_000, seconds=1.0)
            waveform = load_reference_audio_for_codec(path, target_sample_rate=24_000, target_channels=2)
            self.assertEqual(waveform.shape, (1, 2, 24_000))


if __name__ == "__main__":
    unittest.main()

