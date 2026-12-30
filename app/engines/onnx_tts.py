"""Neural TTS engine that runs VITS-family models with ONNX Runtime.

This is the engine the project is really about. It follows the layout of the
speech models in the ONNX Model Zoo: a single ``.onnx`` graph plus a JSON sidecar
describing the phoneme vocabulary and sampling rate. The graph has the shape

    input:         int64 [batch, phonemes]   phoneme ids
    input_lengths: int64 [batch]
    scales:        float32 [3]              (noise_scale, length_scale, noise_w)
    output:        float32 [batch, 1, 1, samples]

Phonemes come from the espeak-ng bridge shipped by the ``piper-tts`` package; if
that is missing the engine reports itself unavailable and the registry falls
back to another synthesiser.
"""

from __future__ import annotations

import json
import logging
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from app.audio import as_float32, fade_edges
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
from app.text import chunk_text

logger = logging.getLogger(__name__)

#: Characters that must stay in the text because they carry spoken meaning.
_PUNCTUATION = ".,!?;:'\"()[]-–—…"

#: Default sampling parameters, matching the Piper presets for low/medium models.
_DEFAULT_NOISE_SCALE = 0.667
_DEFAULT_NOISE_W = 0.8

#: Dataset tokens kept upper-case when building a human-readable voice name.
_ACRONYMS = {"tts", "vits", "onnx", "ai"}


@dataclass
class _ModelBundle:
    """A loaded voice: the ONNX session, its config, and its phoneme map."""

    voice: Voice
    session: Any
    sample_rate: int
    phoneme_id_map: dict[str, list[int]]
    num_speakers: int
    speaker_id_map: dict[str, int]
    espeak_voice: str
    defaults: dict[str, float]
    lock: threading.Lock
    #: Monotonic timestamp of the last synthesis, used for idle eviction.
    last_used: float = 0.0


def _flatten_phonemes(result: Any) -> str:
    """Flatten whatever shape the phonemizer returned into one phoneme string.

    Depending on the release the espeak bridge yields ``str``,
    ``list[str]`` or ``list[list[str]]`` (one inner list per sentence).
    """
    if result is None:
        return ""
    if isinstance(result, str):
        return result
    parts: list[str] = []
    for item in result:
        if isinstance(item, (list, tuple)):
            parts.extend(str(token) for token in item)
        elif item is not None:
            parts.append(str(item))
    return "".join(parts)


class _Phonemizer:
    """Thread-safe adapter over the espeak-ng phonemizer.

    ``EspeakPhonemizer`` mutates global espeak state, so calls are serialised
    with a lock instead of racing from worker threads.
    """

    def __init__(self, impl: Any) -> None:
        self._impl = impl
        self._lock = threading.Lock()

    def __call__(self, text: str, espeak_voice: str) -> str:
        with self._lock:
            try:
                result = self._impl.phonemize(espeak_voice, text)
            except TypeError:
                result = self._impl.phonemize(text)
        return _flatten_phonemes(result)


class OnnxVitsEngine(TTSEngine):
    """ONNX Runtime backend for VITS / Piper-style voices."""

    id = "onnx"
    label = "ONNX Runtime (neural VITS)"
    description = (
        "Neural text-to-speech on onnxruntime. Scans the models directory for "
        "*.onnx voices and runs the graph directly."
    )
    kind = "neural"

    def __init__(self, config: Settings | None = None) -> None:
        self.config = config or default_settings
        self._bundles: dict[str, _ModelBundle] = {}
        self._load_lock = threading.Lock()
        self._runtime_error: str | None = None
        self._phonemizer_impl: _Phonemizer | None = None
        self._phonemizer_ready = False
        self._onnx = self._import_runtime()
        self._providers = self._resolve_providers()

    def _resolve_providers(self) -> list[str]:
        """Intersect the configured provider list with what the runtime offers.

        ``onnxruntime`` reports available providers, so a GPU build that is not
        present silently falls back to CPU instead of crashing on session load.
        """
        if self._onnx is None:
            return []
        try:
            available = set(self._onnx.get_available_providers())
        except Exception:  # pragma: no cover - defensive
            available = {"CPUExecutionProvider"}
        wanted = [p for p in self.config.onnx_providers if p in available]
        if not wanted:
            wanted = ["CPUExecutionProvider"] if "CPUExecutionProvider" in available else list(available)[:1]
        return wanted

    @property
    def providers(self) -> list[str]:
        return list(self._providers)

    def evict_idle(self, max_idle_seconds: float) -> int:
        """Drop cached sessions unused for longer than ``max_idle_seconds``.

        Each VITS session holds tens of megabytes, so a long-lived server that
        has seen many voices would otherwise keep every one loaded forever.
        """
        if max_idle_seconds <= 0:
            return 0
        import time

        now = time.monotonic()
        removed = 0
        with self._load_lock:
            for voice_id, bundle in list(self._bundles.items()):
                if bundle.last_used and (now - bundle.last_used) > max_idle_seconds:
                    self._bundles.pop(voice_id, None)
                    removed += 1
        if removed:
            logger.info("evicted %d idle ONNX session(s)", removed)
        return removed

    def loaded_voices(self) -> list[str]:
        with self._load_lock:
            return list(self._bundles)

    # ------------------------------------------------------------------ setup
    @staticmethod
    def _import_runtime() -> Any | None:
        try:
            import onnxruntime  # type: ignore
        except Exception:  # pragma: no cover - optional dependency
            return None
        return onnxruntime

    def _phonemizer(self) -> _Phonemizer | None:
        """Return a cached espeak-ng phonemizer, or None when it cannot be built.

        The espeak bridge keeps process-global state, so it is created once and
        guarded by a lock rather than instantiated per request.
        """
        if self._phonemizer_ready:
            return self._phonemizer_impl
        with self._load_lock:
            if self._phonemizer_ready:
                return self._phonemizer_impl
            try:
                from piper_tts.phonemize_espeak import EspeakPhonemizer  # type: ignore

                self._phonemizer_impl = _Phonemizer(EspeakPhonemizer())
            except Exception:
                logger.warning("espeak-ng phonemizer unavailable", exc_info=True)
                self._phonemizer_impl = None
            self._phonemizer_ready = True
        return self._phonemizer_impl

    def _voice_files(self) -> list[tuple[Path, Path | None]]:
        directory = self.config.models_dir
        if not directory.exists():
            return []
        files: list[tuple[Path, Path | None]] = []
        for model_path in sorted(directory.glob("*.onnx")):
            config_path = model_path.with_suffix(model_path.suffix + ".json")
            files.append((model_path, config_path if config_path.exists() else None))
        return files

    # ------------------------------------------------------------ availability
    def is_available(self) -> bool:
        if self._onnx is None:
            self._runtime_error = "onnxruntime is not installed"
            return False
        if self._phonemizer() is None:
            self._runtime_error = "no espeak-ng phonemizer available; install the 'piper-tts' package"
            return False
        if not self._voice_files():
            self._runtime_error = f"no *.onnx voice models found in {self.config.models_dir}"
            return False
        return True

    def list_voices(self) -> list[Voice]:
        if self._onnx is None:
            return []
        voices: list[Voice] = []
        for model_path, config_path in self._voice_files():
            try:
                voices.append(self._build_voice(model_path, config_path))
            except Exception:
                logger.exception("skipping unreadable model %s", model_path)
        return voices

    def _build_voice(self, model_path: Path, config_path: Path | None) -> Voice:
        if config_path is None:
            raise SynthesisError(f"missing config {model_path.name}.json - the model is unusable without it")
        meta = json.loads(config_path.read_text(encoding="utf-8"))
        audio = meta.get("audio", {}) if isinstance(meta, dict) else {}
        language_info = meta.get("language", {}) if isinstance(meta, dict) else {}
        voice_id = model_path.stem
        sample_rate = int(audio.get("sample_rate") or 22050)
        speakers_map = meta.get("speaker_id_map") or {}
        speakable = list(speakers_map)
        quality = str(audio.get("quality") or self._quality_from_name(voice_id, sample_rate))
        speaker_label = self._prettify(meta.get("dataset") or voice_id.split("-")[-1])
        language_label = str(
            language_info.get("name_english") or language_info.get("family") or voice_id.split("_")[0]
        )
        language_code = str(language_info.get("family") or language_info.get("code") or "en").lower()
        return Voice(
            id=voice_id,
            name=f"{speaker_label} ({language_label})",
            language=language_code,
            engine=self.id,
            quality=quality,
            sample_rate=sample_rate,
            description=(
                f"ONNX VITS voice · {sample_rate} Hz · {quality} quality · "
                f"{len(speakable) or 1} speaker(s)"
            ),
            speakers={name: str(index) for name, index in speakers_map.items()},
            model_path=str(model_path),
            config_path=str(config_path),
        )

    @staticmethod
    def _prettify(raw: Any) -> str:
        """Turn a dataset key like ``news_tts`` into ``News TTS``."""
        tokens = [token for token in re.split(r"[^0-9A-Za-z]+", str(raw)) if token]
        if not tokens:
            return str(raw)
        return " ".join(
            token.upper() if token.lower() in _ACRONYMS else token.capitalize() for token in tokens
        )

    @staticmethod
    def _quality_from_name(voice_id: str, sample_rate: int) -> str:
        lowered = voice_id.lower()
        if "high" in lowered or sample_rate >= 22050:
            return "high"
        if "medium" in lowered or sample_rate >= 16000:
            return "medium"
        return "low"

    # -------------------------------------------------------------- inference
    def _bundle(self, voice: Voice) -> _ModelBundle:
        import time

        with self._load_lock:
            cached = self._bundles.get(voice.id)
            if cached is not None:
                cached.last_used = time.monotonic()
                return cached
            if self._onnx is None:
                raise EngineUnavailable("onnxruntime is not installed")
            if not voice.model_path or not voice.config_path:
                raise SynthesisError(f"voice '{voice.id}' has no model files")

            options = self._onnx.SessionOptions()
            options.graph_optimization_level = self._onnx.GraphOptimizationLevel.ORT_ENABLE_ALL
            if self.config.onnx_threads > 0:
                options.intra_op_num_threads = self.config.onnx_threads
            session = self._onnx.InferenceSession(
                voice.model_path,
                sess_options=options,
                providers=self._providers,
            )
            meta = json.loads(Path(voice.config_path).read_text(encoding="utf-8"))
            audio = meta.get("audio", {})
            inference = meta.get("inference", {})
            bundle = _ModelBundle(
                voice=voice,
                session=session,
                sample_rate=int(audio.get("sample_rate") or voice.sample_rate or 22050),
                phoneme_id_map={str(k): list(v) for k, v in (meta.get("phoneme_id_map") or {}).items()},
                num_speakers=int(meta.get("num_speakers") or 1),
                speaker_id_map={str(k): int(v) for k, v in (meta.get("speaker_id_map") or {}).items()},
                espeak_voice=str(meta.get("espeak", {}).get("voice") or meta.get("espeak_voice") or "en-us"),
                defaults={
                    "noise_scale": float(inference.get("noise_scale") or _DEFAULT_NOISE_SCALE),
                    "length_scale": float(inference.get("length_scale") or 1.0),
                    "noise_w": float(inference.get("noise_w") or _DEFAULT_NOISE_W),
                },
                lock=threading.Lock(),
            )
            bundle.last_used = time.monotonic()
            self._bundles[voice.id] = bundle
            return bundle

    def warmup(self) -> None:
        if not self.is_available():
            return
        for voice in self.list_voices():
            try:
                self._bundle(voice)
            except Exception:  # pragma: no cover - optional warmup
                logger.exception("warmup failed for voice %s", voice.id)

    @staticmethod
    def _phonemize_text(phonemizer: _Phonemizer, text: str, espeak_voice: str) -> str:
        """Phonemize one chunk, returning the flattened phoneme string."""
        return phonemizer(text, espeak_voice)

    def _ids_for(self, phonemes: str, bundle: _ModelBundle) -> list[int]:
        """Map phoneme characters to model ids, adding BOS/EOS and separators."""
        mapping = bundle.phoneme_id_map
        pad = mapping.get("_", [0])[0]
        bos = mapping.get("^", [pad])[0]
        eos = mapping.get("$", [pad])[0]
        ids: list[int] = [bos, pad]
        for phoneme in phonemes:
            entry = mapping.get(phoneme)
            if entry is None:
                entry = mapping.get(phoneme.lower())
            if entry is None:
                continue
            ids.extend(entry)
            ids.append(pad)
        ids.append(eos)
        return ids

    def _run_chunk(self, text: str, bundle: _ModelBundle, request: SynthesisRequest) -> np.ndarray:
        phonemizer = self._phonemizer()
        if phonemizer is None:
            raise EngineUnavailable("espeak-ng phonemizer is not available")

        phonemes = self._phonemize_text(phonemizer, text, bundle.espeak_voice)
        if not phonemes.strip():
            return np.zeros(0, dtype=np.float32)
        ids = self._ids_for(phonemes, bundle)
        if len(ids) <= 4:  # only BOS/EOS/separators survived
            raise SynthesisError("text produced no pronounceable phonemes")

        speaker = self._resolve_speaker(request.speaker, bundle)
        noise_scale = bundle.defaults["noise_scale"]
        noise_w = bundle.defaults["noise_w"]
        length_scale = max(0.1, bundle.defaults["length_scale"] / max(0.1, request.speed))
        scales = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)
        if speaker is not None:
            scales = np.array([noise_scale, length_scale, noise_w], dtype=np.float32)

        feeds: dict[str, Any] = {
            "input": np.array([ids], dtype=np.int64),
            "input_lengths": np.array([len(ids)], dtype=np.int64),
            "scales": scales,
        }
        input_names = {item.name for item in bundle.session.get_inputs()}
        if speaker is not None and "sid" in input_names:
            feeds["sid"] = np.array([speaker], dtype=np.int64)

        try:
            with bundle.lock:
                output = bundle.session.run(None, feeds)
        except Exception as exc:  # pragma: no cover - runtime failures
            raise SynthesisError(f"ONNX inference failed: {exc}") from exc

        audio = np.asarray(output[0], dtype=np.float32).reshape(-1)
        return fade_edges(as_float32(audio), bundle.sample_rate)

    @staticmethod
    def _resolve_speaker(speaker: str | None, bundle: _ModelBundle) -> int | None:
        if not speaker or bundle.num_speakers <= 1:
            return None
        if speaker in bundle.speaker_id_map:
            return bundle.speaker_id_map[speaker]
        try:
            candidate = int(speaker)
        except (TypeError, ValueError) as exc:
            raise SynthesisError(f"unknown speaker '{speaker}' for voice '{bundle.voice.id}'") from exc
        if 0 <= candidate < bundle.num_speakers:
            return candidate
        raise SynthesisError(f"speaker id {candidate} is out of range for voice '{bundle.voice.id}'")

    # ----------------------------------------------------------------- engine
    def synthesize(self, request: SynthesisRequest) -> SynthesisResult:
        if not self.is_available():
            raise EngineUnavailable(self._runtime_error or "ONNX engine is not available")
        bundle = self._bundle(request.voice)
        chunks = chunk_text(request.text, self.config.max_chunk_chars)
        if not chunks:
            raise SynthesisError("text is empty after normalisation")

        rendered: list[np.ndarray] = []
        notes: list[str] = []
        for index, chunk in enumerate(chunks):
            try:
                rendered.append(self._run_chunk(chunk, bundle, request))
            except SynthesisError as exc:
                if not rendered:
                    raise
                notes.append(f"chunk {index + 1}/{len(chunks)} skipped: {exc}")
                logger.warning("skipping chunk %d/%d: %s", index + 1, len(chunks), exc)

        audio_parts = [part for part in rendered if part.size]
        if not audio_parts:
            raise SynthesisError("the model produced no audio for this text")
        gap = np.zeros(int(bundle.sample_rate * 0.09), dtype=np.float32)
        joined: list[np.ndarray] = []
        for position, part in enumerate(audio_parts):
            if position:
                joined.append(gap)
            joined.append(part)
        return SynthesisResult(
            audio=as_float32(np.concatenate(joined)),
            sample_rate=bundle.sample_rate,
            engine=self.id,
            voice_id=request.voice.id,
            notes=notes,
            chunks_rendered=len(audio_parts),
        )
