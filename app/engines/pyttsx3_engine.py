"""Cross-platform system voices via ``pyttsx3`` (Windows SAPI5, macOS NSSpeech, espeak).

``pyttsx3`` is the one library that reaches the OS speech engines on Windows and
macOS, where ``espeak-ng`` is not installed. This engine mirrors
:mod:`app.engines.espeak` but is only registered when the package is importable,
and it prefers SAPI/NSSpeech drivers so it does not simply duplicate espeak on
Linux.

pyttsx3 cannot seek a buffer: it writes to a file, which is why this engine
synthesises to a temporary WAV and reads it back - the same approach the espeak
engine uses.
"""

from __future__ import annotations

import logging
import os
import platform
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

#: Driver name per platform; "auto" would pick espeak on Linux and shadow our
#: dedicated espeak engine, so the choice is explicit.
_DRIVERS = {"Darwin": "nsss", "Windows": "sapi5", "Linux": "espeak"}


class Pyttsx3Engine(TTSEngine):
    """System speech through pyttsx3, for platforms without espeak-ng on PATH."""

    id = "pyttsx3"
    label = "System voices (pyttsx3)"
    description = (
        "Voice sistem lintas platform lewat pyttsx3 (SAPI5 di Windows, NSSpeech "
        "di macOS). Berguna saat espeak-ng tidak terpasang."
    )
    kind = "system"

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self._module = self._import_module()
        self._driver = _DRIVERS.get(platform.system(), "espeak")

    @staticmethod
    def _import_module():
        try:
            import pyttsx3  # type: ignore

            return pyttsx3
        except Exception:  # pragma: no cover - optional dependency
            return None

    def is_available(self) -> bool:
        if self._module is None:
            return False
        # espeak-ng is preferred on Linux; do not claim availability twice.
        if platform.system() == "Linux" and os.path.exists("/usr/bin/espeak-ng"):
            return False
        try:
            engine = self._module.init(driverName=self._driver)
            engine.stop()
            return True
        except Exception:  # pragma: no cover - driver missing
            logger.info("pyttsx3 driver '%s' unavailable", self._driver, exc_info=True)
            return False

    def list_voices(self) -> list[Voice]:
        if self._module is None:
            return []
        voices: list[Voice] = []
        try:
            engine = self._module.init(driverName=self._driver)
            for item in engine.getProperty("voices") or []:
                identifier = str(getattr(item, "id", ""))
                name = str(getattr(item, "name", identifier) or identifier)
                languages = getattr(item, "languages", None) or []
                language = "und"
                if languages:
                    first = languages[0]
                    language = first.decode("utf-8", "replace") if isinstance(first, bytes) else str(first)
                voices.append(
                    Voice(
                        id=f"pyttsx3-{abs(hash(identifier)) % 100000:05d}",
                        name=name[:60] or "System voice",
                        language=language.lower()[:8] or "und",
                        engine=self.id,
                        quality="low",
                        sample_rate=22050,
                        description=f"pyttsx3 · driver {self._driver}",
                        extra={"native_id": identifier, "driver": self._driver},
                    )
                )
            engine.stop()
        except Exception:  # pragma: no cover - driver failure
            logger.warning("could not enumerate pyttsx3 voices", exc_info=True)
        return voices

    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if self._module is None:
            raise EngineUnavailable("pyttsx3 tidak terpasang")
        text = normalize_text(request.text)
        if not text:
            raise SynthesisError("text is empty after normalisation")

        native_id = None
        if request.voice.extra:
            native_id = request.voice.extra.get("native_id")

        with tempfile.TemporaryDirectory(prefix="swari-pyttsx3-") as tmp_dir:
            target = Path(tmp_dir) / "out.wav"
            engine = None
            try:
                engine = self._module.init(driverName=self._driver)
                rate = int(max(80, min(400, 175 * max(0.3, request.speed))))
                engine.setProperty("rate", rate)
                if native_id:
                    engine.setProperty("voice", native_id)
                engine.save_to_file(text, str(target))
                engine.runAndWait()
            except Exception as exc:  # pragma: no cover - driver failure
                raise SynthesisError(f"pyttsx3 gagal: {exc}") from exc
            finally:
                try:
                    if engine is not None:
                        engine.stop()
                except Exception:  # pragma: no cover - best effort
                    pass

            if not target.exists() or target.stat().st_size <= 44:
                raise SynthesisError("pyttsx3 tidak menghasilkan audio")

            with wave.open(str(target), "rb") as handle:
                sample_rate = handle.getframerate()
                channels = handle.getnchannels()
                width = handle.getsampwidth()
                frames = handle.readframes(handle.getnframes())

        if width != 2:
            raise SynthesisError("pyttsx3 menghasilkan lebar sampel yang tidak didukung")
        samples = np.frombuffer(frames, dtype="<i2").astype(np.float32) / 32768.0
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1)
        return SynthesisResult(
            audio=as_float32(samples * float(request.volume)),
            sample_rate=sample_rate,
            engine=self.id,
            voice_id=request.voice.id,
        )
