"""Small audio helpers built on numpy + the standard library.

Only ``wave`` is used for encoding, which keeps the runtime free of native
audio dependencies. Anything that needs a real codec (mp3, ogg) is delegated to
ffmpeg when it happens to be installed.
"""

from __future__ import annotations

import io
import shutil
import subprocess
import wave
from pathlib import Path

import numpy as np

SILENCE_FLOOR = 1e-4


def as_float32(audio: np.ndarray) -> np.ndarray:
    """Coerce any real-valued array to contiguous mono float32 in [-1, 1]."""
    array = np.asarray(audio, dtype=np.float32)
    if array.ndim > 1:
        array = array.reshape(-1)
    array = np.nan_to_num(array, nan=0.0, posinf=0.0, neginf=0.0)
    peak = float(np.max(np.abs(array))) if array.size else 0.0
    if peak > 1.0:
        array = array / peak
    return np.ascontiguousarray(array, dtype=np.float32)


def normalize(audio: np.ndarray, peak: float = 0.95) -> np.ndarray:
    """Scale audio so its loudest sample sits at ``peak``.

    Near-silent buffers are returned untouched to avoid amplifying noise floor.
    """
    array = as_float32(audio)
    current = float(np.max(np.abs(array))) if array.size else 0.0
    if current < SILENCE_FLOOR:
        return array
    return as_float32(array * (peak / current))


def apply_gain(audio: np.ndarray, volume: float) -> np.ndarray:
    if volume == 1.0:
        return as_float32(audio)
    return np.clip(as_float32(audio) * float(volume), -1.0, 1.0).astype(np.float32)


def silence(duration_ms: float, sample_rate: int) -> np.ndarray:
    samples = max(0, int(sample_rate * duration_ms / 1000.0))
    return np.zeros(samples, dtype=np.float32)


def resample_linear(audio: np.ndarray, src_rate: int, dst_rate: int) -> np.ndarray:
    """Cheap linear resampler, good enough for speech previews."""
    array = as_float32(audio)
    if src_rate == dst_rate or array.size == 0:
        return array
    duration = array.size / float(src_rate)
    target = max(1, int(round(duration * dst_rate)))
    source_positions = np.linspace(0.0, array.size - 1, num=target, dtype=np.float64)
    resampled = np.interp(source_positions, np.arange(array.size), array)
    return as_float32(resampled)


def fade_edges(audio: np.ndarray, sample_rate: int, ms: float = 8.0) -> np.ndarray:
    """Apply a short fade in/out to avoid clicks at chunk boundaries."""
    array = as_float32(audio)
    ramp = min(int(sample_rate * ms / 1000.0), array.size // 2)
    if ramp <= 1:
        return array
    window = np.linspace(0.0, 1.0, ramp, dtype=np.float32)
    array = array.copy()
    array[:ramp] *= window
    array[-ramp:] *= window[::-1]
    return array


def concatenate(chunks: list[np.ndarray], sample_rate: int, gap_ms: float = 90.0) -> np.ndarray:
    """Join synthesis chunks with a short pause, trimming each chunk's edges."""
    usable = [fade_edges(chunk, sample_rate) for chunk in chunks if chunk is not None and chunk.size]
    if not usable:
        return np.zeros(0, dtype=np.float32)
    gap = silence(gap_ms, sample_rate)
    parts: list[np.ndarray] = []
    for index, chunk in enumerate(usable):
        if index:
            parts.append(gap)
        parts.append(chunk)
    return as_float32(np.concatenate(parts))


def encode_wav(audio: np.ndarray, sample_rate: int, *, path: Path | None = None) -> bytes:
    """Encode mono float audio as 16-bit PCM WAV, optionally writing to disk."""
    array = as_float32(audio)
    pcm = np.clip(array * 32767.0, -32768.0, 32767.0).astype("<i2")
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(int(sample_rate))
        handle.writeframes(pcm.tobytes())
    payload = buffer.getvalue()
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_bytes(payload)
    return payload


def wav_duration(payload: bytes) -> float:
    with wave.open(io.BytesIO(payload), "rb") as handle:
        frames = handle.getnframes()
        rate = handle.getframerate() or 1
    return frames / float(rate)


def ffmpeg_path() -> str | None:
    return shutil.which("ffmpeg")


def transcode_with_ffmpeg(wav_payload: bytes, target_format: str) -> bytes:
    """Convert a WAV payload using ffmpeg. Raises RuntimeError if unavailable."""
    binary = ffmpeg_path()
    if binary is None:
        raise RuntimeError("ffmpeg is not installed; only 'wav' output is available")
    codecs = {
        "mp3": ["-codec:a", "libmp3lame", "-qscale:a", "4"],
        "ogg": ["-codec:a", "libvorbis", "-qscale:a", "5"],
    }
    if target_format not in codecs:
        raise RuntimeError(f"unsupported target format: {target_format}")
    process = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-f",
            target_format,
            *codecs[target_format],
            "pipe:1",
        ],
        input=wav_payload,
        capture_output=True,
        check=False,
    )
    if process.returncode != 0:
        detail = process.stderr.decode("utf-8", "replace").strip() or "unknown ffmpeg error"
        raise RuntimeError(f"ffmpeg failed: {detail}")
    return process.stdout


def duration_of(audio: np.ndarray, sample_rate: int) -> float:
    if sample_rate <= 0:
        return 0.0
    return float(np.asarray(audio).size) / float(sample_rate)
