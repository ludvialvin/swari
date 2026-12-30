"""Engine registry.

The registry is the only place that knows the concrete engine classes. It picks
the best available engine using :data:`app.config.ENGINE_PRIORITY`, which is why
the service still answers requests (with the offline fallback) on a machine that
has neither a downloaded model nor a system speech synthesiser.
"""

from __future__ import annotations

import logging
from collections.abc import Iterable
from typing import Any

from app.config import ENGINE_PRIORITY, Settings, settings
from app.engines.base import (
    EngineUnavailable,
    SynthesisError,
    SynthesisRequest,
    SynthesisResult,
    TTSEngine,
    Voice,
)

logger = logging.getLogger(__name__)

__all__ = [
    "EngineRegistry",
    "EngineUnavailable",
    "SynthesisError",
    "SynthesisRequest",
    "SynthesisResult",
    "TTSEngine",
    "Voice",
    "build_registry",
]


class EngineRegistry:
    """Ordered collection of engines with availability-aware lookup."""

    def __init__(self, priority: Iterable[str] = ENGINE_PRIORITY) -> None:
        self._engines: dict[str, TTSEngine] = {}
        self._priority: tuple[str, ...] = tuple(priority)

    def register(self, engine: TTSEngine) -> TTSEngine:
        self._engines[engine.id] = engine
        return engine

    def all(self) -> list[TTSEngine]:
        return list(self._engines.values())

    def get(self, engine_id: str) -> TTSEngine | None:
        return self._engines.get(engine_id)

    def available(self) -> list[TTSEngine]:
        ready: list[TTSEngine] = []
        for engine in self._engines.values():
            try:
                if engine.is_available():
                    ready.append(engine)
            except Exception:  # pragma: no cover - defensive
                logger.exception("engine '%s' failed its availability check", engine.id)
        return ready

    def default_engine(self) -> TTSEngine:
        """First available engine in priority order."""
        ready = {engine.id: engine for engine in self.available()}
        for engine_id in self._priority:
            if engine_id in ready:
                return ready[engine_id]
        if ready:
            return next(iter(ready.values()))
        raise EngineUnavailable(
            "no TTS engine is available; install onnxruntime plus a downloaded voice, "
            "or ensure espeak-ng is on PATH"
        )

    def resolve(self, engine_id: str | None = None) -> TTSEngine:
        """Pick an engine explicitly, or fall back to the default chain."""
        if not engine_id:
            return self.default_engine()
        engine = self._engines.get(engine_id)
        if engine is None:
            known = ", ".join(sorted(self._engines)) or "none"
            raise EngineUnavailable(f"unknown engine '{engine_id}' (known: {known})")
        if not engine.is_available():
            raise EngineUnavailable(
                f"engine '{engine_id}' is registered but not available in this environment"
            )
        return engine

    def find_voice(self, voice_id: str) -> tuple[TTSEngine, Voice]:
        """Locate a voice across every registered engine.

        Unlike :meth:`resolve`, this also looks inside engines that currently
        report themselves unavailable. That matters for cloned voices: a clone
        engine with no trained profiles would otherwise be invisible, and the
        caller would get "unknown voice" instead of a useful explanation.
        """
        available = {engine.id for engine in self.available()}
        ordered = sorted(self._engines.values(), key=lambda item: item.id not in available)
        for engine in ordered:
            try:
                voices = engine.list_voices()
            except Exception:  # pragma: no cover - defensive
                logger.exception("engine '%s' failed to list voices", engine.id)
                continue
            for voice in voices:
                if voice.id == voice_id:
                    return engine, voice
        raise SynthesisError(f"unknown voice '{voice_id}'")

    def describe(self) -> list[dict]:
        return [engine.describe() for engine in self.all()]


def build_registry(config: Settings | None = None, clone_store: Any | None = None) -> EngineRegistry:
    """Instantiate every known engine and register it.

    Imports are local so a missing optional dependency only disables its own
    engine instead of breaking the whole application.
    """
    config = config or settings
    registry = EngineRegistry(priority=config.engine_priority)

    try:
        from app.engines.onnx_tts import OnnxVitsEngine

        registry.register(OnnxVitsEngine(config))
    except Exception:  # pragma: no cover - optional dependency
        logger.warning("ONNX engine unavailable", exc_info=True)

    try:
        from app.engines.espeak import EspeakEngine

        registry.register(EspeakEngine(config))
    except Exception:  # pragma: no cover - optional dependency
        logger.warning("espeak engine unavailable", exc_info=True)

    try:
        from app.engines.pyttsx3_engine import Pyttsx3Engine

        registry.register(Pyttsx3Engine(config))
    except Exception:  # pragma: no cover - optional dependency
        logger.warning("pyttsx3 engine unavailable", exc_info=True)

    try:
        from app.engines.clone import VoiceCloneEngine

        registry.register(VoiceCloneEngine(config, store=clone_store))
    except Exception:  # pragma: no cover - optional dependency
        logger.warning("voice clone engine unavailable", exc_info=True)

    try:
        from app.engines.fallback import FallbackEngine

        registry.register(FallbackEngine(config))
    except Exception:  # pragma: no cover - should never happen
        logger.error("fallback engine failed to load", exc_info=True)

    return registry
