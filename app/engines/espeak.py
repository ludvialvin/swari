"""Offline engine backed by the espeak-ng / pyttsx3 command line tools.

Useful when no ONNX voice has been downloaded yet but the machine has a system
speech synthesiser. Both backends are probed lazily so their binaries are only
invoked when a request actually arrives.
"""

from __future__ import annotations

import logging
import shutil
import subprocess
import tempfile
import wave
from pathlib import Path

import numpy as np

from app.audio import as_float32
from app.config import Settings
from app.config import settings as default_settings
from app.engines.base import (
    EngineUnavailable,
    SynthesisError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    Voice,
)
from app.text import normalize_text

logger = logging.getLogger(__name__)

#: Subset of espeak-ng voices; the binary knows many more.
_ESPEAK_VOICES: list[tuple[str, str, str]] = [
    ("en", "English (espeak-ng)", "en-us"),
    ("id", "Bahasa Indonesia (espeak-ng)", "id"),
    ("de", "German (espeak-ng)", "de"),
    ("fr", "French (espeak-ng)", "fr"),
    ("es", "Spanish (espeak-ng)", "es"),
]


class EspeakEngine(TTSEngine):
    """Wraps ``espeak-ng`` (preferred) or ``espeak``."""

    id = "espeak"
    label = "System synthesiser (espeak-ng)"
    description = "Offline robotic-voice fallback via the espeak-ng CLI."
    kind = "system"

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self._binary = self._find_binary()

    @staticmethod
    def _find_binary() -> str | None:
        for name in ("espeak-ng", "espeak"):
            found = shutil.which(name)
            if found:
                return found
        return None

    def is_available(self) -> bool:
        return self._binary is not None

    def list_voices(self) -> list[Voice]:
        if self._binary is None:
            return []
        voices: list[Voice] = []
        for code, label, espeak_code in _ESPEAK_VOICES:
            voices.append(
                Voice(
                    id=f"espeak-{code}",
                    name=label,
                    language=code,
                    engine=self.id,
                    quality="low",
                    sample_rate=22050,
                    description=f"espeak-ng voice '{espeak_code}'",
                    extra={"espeak_voice": espeak_code},
                )
            )
        return voices

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if self._binary is None:
            raise EngineUnavailable("espeak-ng / espeak binary not found on PATH")
        text = normalize_text(request.text)
        if not text:
            raise SynthesisError("text is empty after normalisation")

        espeak_voice = request.voice.extra.get("espeak_voice", "en-us") if request.voice.extra else "en-us"
        speed_wpm = int(max(80, min(450, 175 * max(0.3, request.speed))))
        with tempfile.TemporaryDirectory(prefix="tts-espeak-") as tmp_dir:
            wav_path = Path(tmp_dir) / "out.wav"
            command = [
                self._binary,
                "-v",
                espeak_voice,
                "-s",
                str(speed_wpm),
                "-w",
                str(wav_path),
                "--stdin",
            ]
            try:
                process = subprocess.run(
                    command,
                    input=text.encode("utf-8"),
                    capture_output=True,
                    timeout=60,
                    check=False,
                )
            except subprocess.TimeoutExpired as exc:
                raise SynthesisError("espeak-ng timed out") from exc
            if process.returncode != 0 or not wav_path.exists():
                detail = process.stderr.decode("utf-8", "replace").strip()
                raise SynthesisError(f"espeak-ng failed: {detail or 'unknown error'}")
            with wave.open(str(wav_path), "rb") as handle:
                sample_rate = handle.getframerate()
                frames = handle.readframes(handle.getnframes())
                channels = handle.getnchannels()
                width = handle.getsampwidth()
        if width != 2:
            raise SynthesisError("espeak-ng produced an unsupported sample width")
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return SynthesisResult(
            audio=as_float32(samples),
            sample_rate=sample_rate,
            engine=self.id,
            voice_id=request.voice.id,
        )
