"""Engine contract and shared data types.

An engine is anything that can turn text into mono float audio. Keeping the
interface this narrow is what makes the ONNX model, the system synthesiser and
the offline fallback interchangeable from the API's point of view.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Iterable
from dataclasses import dataclass, field
from typing import Any, ClassVar

import numpy as np


@dataclass(frozen=True)
class Voice:
    """A selectable voice exposed to the client."""

    id: str
    name: str
    language: str = "en"
    engine: str = ""
    quality: str = "medium"
    sample_rate: int = 22050
    description: str = ""
    speakers: dict[str, str] = field(default_factory=dict)
    model_path: str | None = None
    config_path: str | None = None
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "name": self.name,
            "language": self.language,
            "engine": self.engine,
            "quality": self.quality,
            "sample_rate": self.sample_rate,
            "description": self.description,
            "speakers": dict(self.speakers),
            "multi_speaker": len(self.speakers) > 1,
        }


@dataclass
class SynthesisRequest:
    text: str
    voice: Voice
    speed: float = 1.0
    pitch: float = 0.0
    volume: float = 1.0
    speaker: str | None = None


@dataclass
class SynthesisResult:
    audio: np.ndarray
    sample_rate: int
    engine: str
    voice_id: str
    notes: list[str] = field(default_factory=list)
    #: How many text chunks the engine actually rendered. When 0 the caller
    #: falls back to counting chunks itself.
    chunks_rendered: int = 0

    @property
    def duration(self) -> float:
        if self.sample_rate <= 0:
            return 0.0
        return float(np.asarray(self.audio).size) / float(self.sample_rate)


class EngineUnavailable(RuntimeError):
    """Raised when an engine cannot run in this environment."""


class SynthesisError(RuntimeError):
    """Raised when an engine is usable but failed on a specific request."""


class TTSEngine(ABC):
    """Base class every synthesiser implements."""

    id: ClassVar[str] = "base"
    label: ClassVar[str] = "Base engine"
    description: ClassVar[str] = ""
    kind: ClassVar[str] = "unknown"  # "neural" | "system" | "offline"

    @abstractmethod
    def is_available(self) -> bool:
        """Return True when this engine can actually synthesise right now."""

    @abstractmethod
    def list_voices(self) -> list[Voice]:
        """Return the voices this engine can serve."""

    @abstractmethod
    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        """Render ``request.text`` to mono float audio."""

    def warmup(self) -> None:
        """Optional hook to load models ahead of the first request.

        Deliberately a no-op: engines that need it override this. Keeping it
        concrete means callers never need to guard the call with hasattr().
        """
        return None

    def resolve_voice(self, voice_id: str | None) -> Voice:
        voices = self.list_voices()
        if not voices:
            raise EngineUnavailable(f"engine '{self.id}' exposes no voices")
        if voice_id:
            for voice in voices:
                if voice.id == voice_id:
                    return voice
            known = ", ".join(voice.id for voice in voices[:6])
            raise SynthesisError(f"unknown voice '{voice_id}' for engine '{self.id}' (known: {known})")
        return voices[0]

    def describe(self) -> dict[str, Any]:
        available = self.is_available()
        voices: Iterable[dict[str, Any]] = ()
        if available:
            try:
                voices = (voice.to_dict() for voice in self.list_voices())
            except Exception:  # pragma: no cover - defensive
                voices = ()
        return {
            "id": self.id,
            "label": self.label,
            "description": self.description,
            "kind": self.kind,
            "available": available,
            "voices": list(voices),
        }
