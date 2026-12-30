"""Tests for the engine registry and the always-available engines."""

from __future__ import annotations

import numpy as np
import pytest

from app.config import Settings
from app.engines import EngineRegistry, EngineUnavailable, SynthesisError, SynthesisRequest, build_registry
from app.engines.base import TTSEngine, Voice
from app.engines.fallback import FallbackEngine


class _StubEngine(TTSEngine):
    """Minimal engine used to exercise registry behaviour."""

    def __init__(self, engine_id: str, available: bool = True, voice_id: str = "stub-voice") -> None:
        self.id = engine_id  # type: ignore[misc]
        self.label = f"Stub {engine_id}"  # type: ignore[misc]
        self._available = available
        self._voice_id = voice_id

    def is_available(self) -> bool:
        return self._available

    def list_voices(self) -> list[Voice]:
        return [Voice(id=self._voice_id, name="Stub", engine=self.id)]

    def synthesize(self, request: SynthesisRequest):
        raise NotImplementedError


class TestRegistry:
    def test_default_prefers_priority_order(self):
        registry = EngineRegistry(priority=("a", "b"))
        registry.register(_StubEngine("b"))
        registry.register(_StubEngine("a"))
        assert registry.default_engine().id == "a"

    def test_default_skips_unavailable_engines(self):
        registry = EngineRegistry(priority=("a", "b"))
        registry.register(_StubEngine("a", available=False))
        registry.register(_StubEngine("b"))
        assert registry.default_engine().id == "b"

    def test_default_raises_when_nothing_is_available(self):
        registry = EngineRegistry(priority=("a",))
        registry.register(_StubEngine("a", available=False))
        with pytest.raises(EngineUnavailable):
            registry.default_engine()

    def test_resolve_rejects_unknown_engine(self):
        registry = EngineRegistry()
        with pytest.raises(EngineUnavailable, match="unknown engine"):
            registry.resolve("nope")

    def test_resolve_rejects_unavailable_engine(self):
        registry = EngineRegistry()
        registry.register(_StubEngine("a", available=False))
        with pytest.raises(EngineUnavailable, match="not available"):
            registry.resolve("a")

    def test_find_voice_locates_engine(self):
        registry = EngineRegistry(priority=("a",))
        registry.register(_StubEngine("a", voice_id="special"))
        engine, voice = registry.find_voice("special")
        assert engine.id == "a"
        assert voice.id == "special"

    def test_find_voice_raises_for_unknown_id(self):
        registry = EngineRegistry()
        registry.register(_StubEngine("a"))
        with pytest.raises(SynthesisError, match="unknown voice"):
            registry.find_voice("missing")

    def test_describe_reports_availability_and_voices(self):
        registry = EngineRegistry(priority=("a",))
        registry.register(_StubEngine("a"))
        entry = registry.describe()[0]
        assert entry["id"] == "a"
        assert entry["available"] is True
        assert entry["voices"][0]["id"] == "stub-voice"


class TestResolverOnEngine:
    def test_resolve_voice_falls_back_to_first(self):
        engine = FallbackEngine(Settings())
        assert engine.resolve_voice(None).id == engine.list_voices()[0].id

    def test_resolve_voice_rejects_unknown(self):
        engine = FallbackEngine(Settings())
        with pytest.raises(SynthesisError, match="unknown voice"):
            engine.resolve_voice("does-not-exist")


class TestFallbackEngine:
    def test_is_always_available(self):
        assert FallbackEngine(Settings()).is_available() is True

    def test_exposes_two_placeholder_voices(self):
        voices = FallbackEngine(Settings()).list_voices()
        assert len(voices) == 2
        assert {voice.id for voice in voices} == {"placeholder-male", "placeholder-female"}

    def test_synthesizes_audible_audio(self):
        engine = FallbackEngine(Settings())
        request = SynthesisRequest(text="Halo dunia, ini uji coba.", voice=engine.list_voices()[0])
        result = engine.synthesize(request)
        assert result.engine == "fallback"
        assert result.sample_rate == 16000
        assert result.audio.dtype == np.float32
        assert result.duration > 0.2
        assert float(np.max(np.abs(result.audio))) > 0.1
        assert result.notes  # warns that this is placeholder audio

    def test_rejects_blank_text(self):
        engine = FallbackEngine(Settings())
        request = SynthesisRequest(text="   ", voice=engine.list_voices()[0])
        with pytest.raises(SynthesisError):
            engine.synthesize(request)

    def test_longer_text_produces_longer_audio(self):
        engine = FallbackEngine(Settings())
        voice = engine.list_voices()[0]
        short = engine.synthesize(SynthesisRequest(text="aba", voice=voice))
        long = engine.synthesize(SynthesisRequest(text="aba aba aba aba aba", voice=voice))
        assert long.duration > short.duration

    def test_speed_shortens_output(self):
        engine = FallbackEngine(Settings())
        voice = engine.list_voices()[0]
        slow = engine.synthesize(SynthesisRequest(text="abababa", voice=voice, speed=0.5))
        fast = engine.synthesize(SynthesisRequest(text="abababa", voice=voice, speed=2.0))
        assert fast.duration < slow.duration

    def test_volume_scales_amplitude(self):
        engine = FallbackEngine(Settings())
        voice = engine.list_voices()[0]
        quiet = engine.synthesize(SynthesisRequest(text="aba", voice=voice, volume=0.2))
        loud = engine.synthesize(SynthesisRequest(text="aba", voice=voice, volume=1.0))
        assert abs(loud.audio).max() > abs(quiet.audio).max()


class TestBuildRegistry:
    def test_registry_always_contains_the_fallback(self, models_dir):
        settings = Settings(models_dir=models_dir)
        registry = build_registry(settings)
        assert registry.get("fallback") is not None
        assert "fallback" in {engine.id for engine in registry.available()}

    def test_onnx_engine_reports_unavailable_without_models(self, models_dir):
        settings = Settings(models_dir=models_dir)
        registry = build_registry(settings)
        engine = registry.get("onnx")
        assert engine is not None
        assert engine.is_available() is False
        assert engine.list_voices() == []
