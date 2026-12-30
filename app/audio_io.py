"""Audio decoding and level utilities.

Uploaded voice samples arrive in whatever format the user's phone produced, so
decoding has three tiers:

1. the standard library :mod:`wave` module (PCM WAV, no dependencies),
2. ``soundfile``/libsndfile when it is installed (FLAC, OGG, MP3, ...),
3. an ``ffmpeg`` subprocess as the universal fallback.

Whatever the path, the result is always mono ``float32`` plus a sample rate.
"""

from __future__ import annotations

import io
import logging
import shutil
import struct
import subprocess
import wave
from pathlib import Path

import numpy as np

from app.audio import as_float32

logger = logging.getLogger(__name__)

#: Extensions we accept on upload.
SUPPORTED_EXTENSIONS = {
    ".wav",
    ".wave",
    ".mp3",
    ".ogg",
    ".oga",
    ".opus",
    ".flac",
    ".m4a",
    ".mp4",
    ".aac",
    ".webm",
    ".wma",
    ".aiff",
    ".aif",
}

#: Formats libsndfile can usually read; used for nicer error messages.
_FFMPEG_TIMEOUT = 120


class AudioDecodeError(RuntimeError):
    """Raised when an uploaded file cannot be turned into samples."""


def ffmpeg_available() -> bool:
    return shutil.which("ffmpeg") is not None


def _pcm_bytes_to_float(raw: bytes, width: int) -> np.ndarray:
    """Convert interleaved PCM of 1/2/3/4 bytes per sample to float32."""
    if width == 1:
        # 8-bit WAV is unsigned.
        return (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
    if width == 2:
        return np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if width == 4:
        return np.frombuffer(raw, dtype="<i4").astype(np.float32) / 2147483648.0
    if width == 3:
        bytes_array = np.frombuffer(raw, dtype=np.uint8)
        usable = (bytes_array.size // 3) * 3
        triples = bytes_array[:usable].reshape(-1, 3).astype(np.int32)
        values = triples[:, 0] | (triples[:, 1] << 8) | (triples[:, 2] << 16)
        values = np.where(values >= 0x800000, values - 0x1000000, values)
        return values.astype(np.float32) / 8388608.0
    raise AudioDecodeError(f"unsupported PCM sample width: {width} bytes")


def _decode_with_wave(data: bytes) -> tuple[np.ndarray, int]:
    with wave.open(io.BytesIO(data), "rb") as handle:
        channels = handle.getnchannels()
        width = handle.getsampwidth()
        rate = handle.getframerate()
        frames = handle.readframes(handle.getnframes())
        if handle.getcomptype() != "NONE":
            raise AudioDecodeError("compressed WAV is not supported by the built-in decoder")
    samples = _pcm_bytes_to_float(frames, width)
    if channels > 1:
        samples = samples.reshape(-1, channels).mean(axis=1)
    return as_float32(samples), int(rate)


def _decode_with_soundfile(data: bytes) -> tuple[np.ndarray, int]:
    import soundfile  # type: ignore

    with soundfile.SoundFile(io.BytesIO(data)) as handle:
        rate = int(handle.samplerate)
        samples = handle.read(dtype="float32", always_2d=True)
    if samples.size == 0:
        raise AudioDecodeError("file contains no audio frames")
    mono = samples.mean(axis=1)
    return as_float32(mono), rate


def _decode_with_ffmpeg(data: bytes) -> tuple[np.ndarray, int]:
    binary = shutil.which("ffmpeg")
    if binary is None:
        raise AudioDecodeError("ffmpeg is not installed")
    process = subprocess.run(
        [
            binary,
            "-hide_banner",
            "-loglevel",
            "error",
            "-i",
            "pipe:0",
            "-vn",  # ignore cover art / video streams
            "-f",
            "wav",
            "-acodec",
            "pcm_s16le",
            "-ac",
            "1",
            "pipe:1",
        ],
        input=data,
        capture_output=True,
        check=False,
        timeout=_FFMPEG_TIMEOUT,
    )
    if process.returncode != 0 or not process.stdout:
        detail = process.stderr.decode("utf-8", "replace").strip().splitlines()
        message = detail[-1] if detail else "unknown ffmpeg error"
        raise AudioDecodeError(f"ffmpeg could not decode the file: {message}")
    return _decode_with_wave(process.stdout)


def decode_audio(data: bytes, filename: str | None = None) -> tuple[np.ndarray, int]:
    """Decode ``data`` to ``(mono float32 samples, sample_rate)``.

    Tiers are attempted in order and the first success wins; the final error
    message names the file so the user can tell which upload failed.
    """
    if not data:
        raise AudioDecodeError("file is empty")

    label = filename or "audio"
    suffix = Path(label).suffix.lower()
    if suffix and suffix not in SUPPORTED_EXTENSIONS:
        raise AudioDecodeError(
            f"format '{suffix}' is not supported " f"(accepted: {', '.join(sorted(SUPPORTED_EXTENSIONS))})"
        )

    errors: list[str] = []
    looks_like_wav = data[:4] == b"RIFF" and data[8:12] == b"WAVE"

    if looks_like_wav or suffix in {".wav", ".wave"}:
        try:
            return _decode_with_wave(data)
        except Exception as exc:
            errors.append(f"wav: {exc}")

    try:
        return _decode_with_soundfile(data)
    except ImportError:
        errors.append("soundfile: not installed")
    except Exception as exc:
        errors.append(f"soundfile: {exc}")

    try:
        return _decode_with_ffmpeg(data)
    except FileNotFoundError:
        errors.append("ffmpeg: not installed")
    except subprocess.TimeoutExpired:
        errors.append("ffmpeg: timed out")
    except Exception as exc:
        errors.append(str(exc))

    detail = "; ".join(errors) if errors else "no decoder available"
    raise AudioDecodeError(f"could not decode '{label}' ({detail})")


# --------------------------------------------------------------------- levels
def rms(samples: np.ndarray) -> float:
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0:
        return 0.0
    return float(np.sqrt(np.mean(np.square(array))))


def peak(samples: np.ndarray) -> float:
    array = np.asarray(samples, dtype=np.float32)
    return float(np.max(np.abs(array))) if array.size else 0.0


def dbfs(samples: np.ndarray) -> float:
    level = rms(samples)
    if level <= 1e-9:
        return -120.0
    return float(20.0 * np.log10(level))


def trim_silence(
    samples: np.ndarray,
    sample_rate: int,
    *,
    threshold_db: float = -42.0,
    padding_ms: float = 60.0,
) -> np.ndarray:
    """Drop leading/trailing near-silence, keeping a little padding.

    Leading silence hurts F0 tracking, and trailing silence wastes training
    time, so both are removed before feature extraction.
    """
    array = np.asarray(samples, dtype=np.float32)
    if array.size == 0 or sample_rate <= 0:
        return array

    frame = max(1, int(sample_rate * 0.02))
    usable = (array.size // frame) * frame
    if usable < frame * 2:
        return array

    frames = array[:usable].reshape(-1, frame)
    levels = 20.0 * np.log10(np.maximum(np.abs(frames).max(axis=1), 1e-9))
    loud = np.flatnonzero(levels >= threshold_db)
    if loud.size == 0:
        return array

    padding = int(sample_rate * padding_ms / 1000.0)
    start = max(0, int(loud[0]) * frame - padding)
    end = min(array.size, (int(loud[-1]) + 1) * frame + padding)
    return as_float32(array[start:end])


def duration_seconds(samples: np.ndarray, sample_rate: int) -> float:
    if sample_rate <= 0:
        return 0.0
    return float(np.asarray(samples).size) / float(sample_rate)


def wav_header_info(data: bytes) -> dict[str, int] | None:
    """Read basic WAV header fields without decoding, for fast validation."""
    if len(data) < 44 or data[:4] != b"RIFF" or data[8:12] != b"WAVE":
        return None
    try:
        channels, width, rate, _, _, _ = struct.unpack("<HHIIHH", data[22:36])
    except struct.error:  # pragma: no cover - malformed header
        return None
    return {"channels": channels, "sample_width": width, "sample_rate": rate}
