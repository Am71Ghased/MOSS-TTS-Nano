"""Reference-audio validation and light format conversion for ONNX inference."""

from __future__ import annotations

import math
import wave
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np


@dataclass(frozen=True)
class ReferenceAudioReport:
    path: str
    duration_seconds: float
    sample_rate: int
    channels: int
    peak_dbfs: float
    rms_dbfs: float
    clipping_ratio: float
    dc_offset: float
    silence_ratio: float
    noise_floor_dbfs: float
    snr_proxy_db: float
    suitable: bool
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def _dbfs(value: float) -> float:
    return 20.0 * math.log10(max(float(value), 1e-12))


def _read_pcm_wave(path: Path) -> tuple[np.ndarray, int]:
    with wave.open(str(path), "rb") as stream:
        channels = int(stream.getnchannels())
        sample_rate = int(stream.getframerate())
        width = int(stream.getsampwidth())
        frames = int(stream.getnframes())
        payload = stream.readframes(frames)
    if width == 1:
        data = (np.frombuffer(payload, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    elif width == 2:
        data = np.frombuffer(payload, dtype="<i2").astype(np.float32) / 32768.0
    elif width == 3:
        raw = np.frombuffer(payload, dtype=np.uint8).reshape(-1, 3)
        values = raw[:, 0].astype(np.int32) | (raw[:, 1].astype(np.int32) << 8) | (raw[:, 2].astype(np.int32) << 16)
        values = np.where(values & 0x800000, values - 0x1000000, values)
        data = values.astype(np.float32) / 8_388_608.0
    elif width == 4:
        data = np.frombuffer(payload, dtype="<i4").astype(np.float32) / 2_147_483_648.0
    else:
        raise ValueError(f"Unsupported WAV sample width: {width} bytes")
    return data.reshape(-1, channels), sample_rate


def read_audio_float32(path: str | Path) -> tuple[np.ndarray, int]:
    resolved = Path(path).expanduser().resolve()
    try:
        import soundfile as sf

        data, sample_rate = sf.read(str(resolved), dtype="float32", always_2d=True)
        return np.asarray(data, dtype=np.float32), int(sample_rate)
    except ImportError:
        if resolved.suffix.lower() != ".wav":
            raise RuntimeError("soundfile is required for non-WAV reference audio.")
        return _read_pcm_wave(resolved)


def analyze_reference_audio(path: str | Path) -> ReferenceAudioReport:
    resolved = Path(path).expanduser().resolve()
    data, sample_rate = read_audio_float32(resolved)
    if data.size == 0 or data.shape[0] == 0:
        raise ValueError(f"Reference audio is empty: {resolved}")
    mono = np.mean(data.astype(np.float64), axis=1)
    duration = float(data.shape[0]) / float(sample_rate)
    peak = float(np.max(np.abs(mono)))
    rms = float(np.sqrt(np.mean(np.square(mono))))
    clipping_ratio = float(np.mean(np.abs(data) >= 0.999))
    dc_offset = float(np.mean(mono))

    frame_length = max(1, int(round(sample_rate * 0.020)))
    frame_count = max(1, int(math.ceil(mono.shape[0] / frame_length)))
    padded = np.pad(mono, (0, frame_count * frame_length - mono.shape[0]))
    frames = padded.reshape(frame_count, frame_length)
    frame_rms = np.sqrt(np.mean(np.square(frames), axis=1))
    silence_threshold = 10.0 ** (-50.0 / 20.0)
    silence_ratio = float(np.mean(frame_rms < silence_threshold))
    active = frame_rms[frame_rms >= silence_threshold]
    noise_rms = float(np.percentile(active, 10)) if active.size else 1e-12
    noise_floor_dbfs = _dbfs(noise_rms)
    snr_proxy = max(0.0, _dbfs(rms) - noise_floor_dbfs)

    warnings: list[str] = []
    if duration < 3.0:
        warnings.append("Reference is shorter than 3 seconds; speaker conditioning may be unstable.")
    if duration > 20.0:
        warnings.append("Reference is longer than 20 seconds; encoding latency and irrelevant context may increase.")
    if clipping_ratio > 0.001:
        warnings.append(f"Clipping ratio is high ({clipping_ratio:.3%}).")
    if abs(dc_offset) > 0.01:
        warnings.append(f"DC offset is high ({dc_offset:.4f}).")
    if _dbfs(rms) < -35.0:
        warnings.append(f"Reference RMS is too quiet ({_dbfs(rms):.1f} dBFS).")
    if _dbfs(rms) > -6.0:
        warnings.append(f"Reference RMS is very hot ({_dbfs(rms):.1f} dBFS).")
    if silence_ratio > 0.35:
        warnings.append(f"Reference contains too much silence ({silence_ratio:.1%}).")
    if active.size and snr_proxy < 6.0:
        warnings.append(f"Basic SNR proxy is low ({snr_proxy:.1f} dB); check background noise manually.")
    return ReferenceAudioReport(
        path=str(resolved),
        duration_seconds=duration,
        sample_rate=int(sample_rate),
        channels=int(data.shape[1]),
        peak_dbfs=_dbfs(peak),
        rms_dbfs=_dbfs(rms),
        clipping_ratio=clipping_ratio,
        dc_offset=dc_offset,
        silence_ratio=silence_ratio,
        noise_floor_dbfs=noise_floor_dbfs,
        snr_proxy_db=snr_proxy,
        suitable=not warnings,
        warnings=tuple(warnings),
    )


def _resample_linear(audio: np.ndarray, source_rate: int, target_rate: int) -> np.ndarray:
    if int(source_rate) == int(target_rate):
        return np.asarray(audio, dtype=np.float32)
    source_samples = int(audio.shape[0])
    target_samples = max(1, int(round(source_samples * float(target_rate) / float(source_rate))))
    source_positions = np.arange(source_samples, dtype=np.float64) / float(source_rate)
    target_positions = np.arange(target_samples, dtype=np.float64) / float(target_rate)
    channels = [np.interp(target_positions, source_positions, audio[:, index]) for index in range(audio.shape[1])]
    return np.stack(channels, axis=1).astype(np.float32)


def load_reference_audio_for_codec(
    path: str | Path,
    *,
    target_sample_rate: int,
    target_channels: int,
) -> np.ndarray:
    """Load/resample without denoising, returning ``[batch, channel, sample]``."""

    audio, sample_rate = read_audio_float32(path)
    audio = _resample_linear(audio, sample_rate, int(target_sample_rate))
    if audio.shape[1] == int(target_channels):
        pass
    elif int(target_channels) == 1:
        audio = np.mean(audio, axis=1, keepdims=True)
    elif audio.shape[1] == 1:
        audio = np.repeat(audio, int(target_channels), axis=1)
    else:
        raise ValueError(f"Unsupported reference audio channel conversion: {audio.shape[1]} -> {target_channels}")
    return np.asarray(audio.T[None, :, :], dtype=np.float32)

