"""Application service: caching, persistence and synthesis orchestration.

Keeping this separate from the HTTP layer means the same logic can be called
from a CLI, a worker, or a test without spinning up a server.
"""

from __future__ import annotations

import base64
import json
import logging
import threading
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from app import audio as audio_utils
from app import verify as audio_verify
from app.clone import CloneStore
from app.config import Settings
from app.config import settings as default_settings
from app.engines import EngineRegistry, EngineUnavailable, SynthesisError, SynthesisRequest, build_registry
from app.normalize import detect_language, normalize_for_speech
from app.storage import build_storage
from app.text import chunk_text, normalize_text, summarize

logger = logging.getLogger(__name__)

MIME_TYPES = {"wav": "audio/wav", "mp3": "audio/mpeg"}


@dataclass
class AudioRecord:
    """One synthesised utterance, as stored on disk."""

    id: str
    engine: str
    voice: str
    voice_name: str
    text: str
    text_preview: str
    char_count: int
    chunk_count: int
    sample_rate: int
    duration_seconds: float
    size_bytes: int
    format: str
    created_at: str
    notes: list[str]
    params: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.id,
            "engine": self.engine,
            "voice": self.voice,
            "voice_name": self.voice_name,
            "text": self.text,
            "text_preview": self.text_preview,
            "char_count": self.char_count,
            "chunk_count": self.chunk_count,
            "sample_rate": self.sample_rate,
            "duration_seconds": self.duration_seconds,
            "size_bytes": self.size_bytes,
            "format": self.format,
            "created_at": self.created_at,
            "notes": list(self.notes),
            "params": dict(self.params),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AudioRecord:
        return cls(
            id=data["id"],
            engine=data.get("engine", ""),
            voice=data.get("voice", ""),
            voice_name=data.get("voice_name", ""),
            text=data.get("text", ""),
            text_preview=data.get("text_preview", ""),
            char_count=int(data.get("char_count") or 0),
            chunk_count=int(data.get("chunk_count") or 1),
            sample_rate=int(data.get("sample_rate") or 0),
            duration_seconds=float(data.get("duration_seconds") or 0.0),
            size_bytes=int(data.get("size_bytes") or 0),
            format=data.get("format", "wav"),
            created_at=data.get("created_at", ""),
            notes=list(data.get("notes") or []),
            params=dict(data.get("params") or {}),
        )


class TTSService:
    """Facade over the engine registry plus the on-disk output store."""

    def __init__(
        self,
        config: Settings | None = None,
        registry: EngineRegistry | None = None,
        clone_store: CloneStore | None = None,
    ) -> None:
        self.config = config or default_settings
        self.config.ensure_dirs()
        self.clones = clone_store or CloneStore(self.config)
        self.registry = registry or build_registry(self.config, clone_store=self.clones)
        # Late binding: the clone engine needs both the registry (to reach a base
        # voice) and this service (to reuse its synthesis pipeline for previews).
        clone_engine = self.registry.get("clone")
        if clone_engine is not None and hasattr(clone_engine, "attach"):
            clone_engine.attach(self.registry, self)
        self._lock = threading.Lock()
        self._index: dict[str, AudioRecord] = {}
        self._order: list[str] = []
        self._counter = 0
        self.storage = build_storage(self.config)
        self._load_index()

    # ------------------------------------------------------------- disk store
    def _meta_path(self, record_id: str) -> Path:
        return self.config.output_dir / f"{record_id}.json"

    def audio_path(self, record_id: str, fmt: str = "wav") -> Path:
        return self.config.output_dir / f"{record_id}.{fmt}"

    def _load_index(self) -> None:
        """Rebuild history from disk so restarts keep previous generations."""
        for meta_file in sorted(self.config.output_dir.glob("*.json")):
            try:
                record = AudioRecord.from_dict(json.loads(meta_file.read_text(encoding="utf-8")))
            except Exception:
                logger.warning("ignoring unreadable history entry %s", meta_file, exc_info=True)
                continue
            if not self.storage.exists(f"{record.id}.{record.format}"):
                continue
            self._index[record.id] = record
            self._order.append(record.id)
        if self._order:
            logger.info("restored %d cached syntheses from %s", len(self._order), self.config.output_dir)

    def _persist(self, record: AudioRecord, payload: bytes, fmt: str) -> None:
        self.storage.put(f"{record.id}.{fmt}", payload)
        # Metadata always stays local: it is small and needed to rebuild the index.
        self._meta_path(record.id).write_text(
            json.dumps(record.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def _remember(self, record: AudioRecord) -> None:
        with self._lock:
            self._index[record.id] = record
            self._order.append(record.id)
            while len(self._order) > self.config.history_limit:
                stale = self._order.pop(0)
                self._index.pop(stale, None)
                self._delete_files(stale)

    def _delete_files(self, record_id: str) -> None:
        for suffix in ("wav", "mp3", "json"):
            if suffix == "json":
                try:
                    (self.config.output_dir / f"{record_id}.json").unlink(missing_ok=True)
                except OSError:  # pragma: no cover - defensive
                    logger.warning("could not delete %s.json", record_id, exc_info=True)
            else:
                self.storage.delete(f"{record_id}.{suffix}")

    # ------------------------------------------------------------- public API
    def history(self, limit: int | None = None) -> list[AudioRecord]:
        with self._lock:
            ids = list(reversed(self._order))
        records = [self._index[record_id] for record_id in ids if record_id in self._index]
        return records[: (limit or self.config.history_limit)]

    def clear_history(self) -> int:
        with self._lock:
            ids = list(self._order)
            self._order.clear()
            self._index.clear()
        for record_id in ids:
            self._delete_files(record_id)
        return len(ids)

    def get_record(self, record_id: str) -> AudioRecord | None:
        return self._index.get(record_id)

    def read_audio(self, record_id: str) -> tuple[bytes, str] | None:
        record = self._index.get(record_id)
        if record is None:
            return None
        payload = self.storage.get(f"{record.id}.{record.format}")
        if payload is None:
            return None
        return payload, MIME_TYPES.get(record.format, "application/octet-stream")

    def delete_record(self, record_id: str) -> bool:
        with self._lock:
            if record_id not in self._index:
                return False
            self._index.pop(record_id, None)
            if record_id in self._order:
                self._order.remove(record_id)
        self._delete_files(record_id)
        return True

    def voices(self) -> list[dict[str, Any]]:
        voices: list[dict[str, Any]] = []
        for engine in self.registry.available():
            try:
                voices.extend(voice.to_dict() for voice in engine.list_voices())
            except Exception:
                logger.exception("engine '%s' failed to list voices", engine.id)
        return voices

    def default_voice_id(self) -> str | None:
        if self.config.default_voice:
            return self.config.default_voice
        voices = self.voices()
        return voices[0]["id"] if voices else None

    def synthesize(
        self,
        *,
        text: str,
        voice_id: str | None = None,
        engine_id: str | None = None,
        speed: float = 1.0,
        pitch: float = 0.0,
        volume: float = 1.0,
        speaker: str | None = None,
        fmt: str = "wav",
    ) -> tuple[AudioRecord, bytes, str]:
        """Render text and store the result. Returns (record, payload, mime)."""
        normalized = normalize_text(text)
        if not normalized:
            raise SynthesisError("text is empty after normalisation")

        engine, voice = self._select(engine_id, voice_id)
        # Expand numbers/dates/currency before the engine sees the text.
        # The language comes from the TEXT, not from the voice: an Indonesian
        # sentence read by an English voice must still use Indonesian rules.
        if self.config.text_normalization != "off":
            detection = detect_language(normalized, default=voice.language or "id")
            normalized = normalize_for_speech(normalized, detection, self.config.text_normalization)
        request = SynthesisRequest(
            text=normalized,
            voice=voice,
            speed=speed,
            pitch=pitch,
            volume=volume,
            speaker=speaker,
        )
        result = engine.synthesize(request)

        wav_payload = audio_utils.encode_wav(result.audio, result.sample_rate)
        if self.config.verify_output:
            try:
                audio_verify.verify_wav(wav_payload, text_length=len(normalized))
            except audio_verify.AudioVerificationError as exc:
                raise SynthesisError(f"hasil sintesis tidak valid: {exc}") from exc
        payload = wav_payload
        out_format = "wav"
        notes = list(result.notes)
        if fmt == "mp3":
            try:
                payload = audio_utils.transcode_with_ffmpeg(wav_payload, "mp3")
                out_format = "mp3"
            except RuntimeError as exc:
                notes.append(f"{exc}; served WAV instead")
                logger.warning("mp3 requested but unavailable: %s", exc)

        self._counter += 1
        # Prefer what the engine reports it actually rendered; fall back to a
        # prediction based on the chunker for engines that do not report it.
        chunks_rendered = int(getattr(result, "chunks_rendered", 0) or 0)
        chunk_count = chunks_rendered or len(chunk_text(normalized, self.config.max_chunk_chars)) or 1
        record = AudioRecord(
            id=f"{datetime.now(timezone.utc).strftime('%Y%m%d')}-{uuid.uuid4().hex[:10]}",
            engine=result.engine,
            voice=voice.id,
            voice_name=voice.name,
            text=normalized,
            text_preview=summarize(normalized),
            char_count=len(normalized),
            chunk_count=chunk_count,
            sample_rate=result.sample_rate,
            duration_seconds=round(result.duration, 3),
            size_bytes=len(payload),
            format=out_format,
            created_at=datetime.now(timezone.utc).isoformat(timespec="seconds"),
            notes=notes,
            params={
                "speed": speed,
                "pitch": pitch,
                "volume": volume,
                "speaker": speaker,
                "requested_format": fmt,
            },
        )
        self._persist(record, payload, out_format)
        self._remember(record)
        return record, payload, MIME_TYPES.get(out_format, "application/octet-stream")

    def _select(self, engine_id: str | None, voice_id: str | None):
        """Resolve the engine/voice pair, honouring explicit ids when valid."""
        if engine_id:
            engine = self.registry.resolve(engine_id)
            return engine, engine.resolve_voice(voice_id)
        if voice_id:
            return self.registry.find_voice(voice_id)
        engine = self.registry.default_engine()
        preferred = self.config.default_voice
        if preferred:
            try:
                return self.registry.find_voice(preferred)
            except SynthesisError:
                logger.warning("configured default voice '%s' is unavailable", preferred)
        return engine, engine.resolve_voice(None)

    # ------------------------------------------------------------------- TTL
    def purge_expired(self, ttl_hours: float | None = None) -> int:
        """Delete records whose audio is older than the TTL.

        The history cap only bounds *how many* clips exist; a quiet server would
        keep them forever. This is the time-based counterpart.
        """
        hours = self.config.output_ttl_hours if ttl_hours is None else ttl_hours
        if hours is None or hours <= 0:
            return 0

        cutoff = datetime.now(timezone.utc).timestamp() - hours * 3600.0
        expired: list[str] = []
        now = datetime.now(timezone.utc)

        for record_id, record in list(self._index.items()):
            try:
                created = datetime.fromisoformat(record.created_at)
            except (TypeError, ValueError):
                created = now
            if created.tzinfo is None:
                created = created.replace(tzinfo=timezone.utc)
            if created.timestamp() < cutoff:
                expired.append(record_id)

        if not expired:
            return 0

        with self._lock:
            for record_id in expired:
                self._index.pop(record_id, None)
                if record_id in self._order:
                    self._order.remove(record_id)
        for record_id in expired:
            self._delete_files(record_id)
        logger.info("purged %d expired synthesis record(s) older than %.1fh", len(expired), hours)
        return len(expired)

    def evict_idle_sessions(self) -> int:
        """Ask every engine to drop sessions that have gone cold."""
        removed = 0
        for engine in self.registry.all():
            hook = getattr(engine, "evict_idle", None)
            if callable(hook):
                try:
                    removed += int(hook(self.config.onnx_idle_eviction_seconds) or 0)
                except Exception:  # pragma: no cover - engine-specific
                    logger.warning("idle eviction failed for engine '%s'", engine.id, exc_info=True)
        return removed

    def maintenance(self) -> dict[str, int]:
        """Run the periodic housekeeping pass (TTL purge + session eviction)."""
        return {
            "purged": self.purge_expired(),
            "sessions_evicted": self.evict_idle_sessions(),
        }

    # ----------------------------------------------------------------- status
    def health(self) -> dict[str, Any]:
        available = self.registry.available()
        default_engine: str | None = None
        try:
            default_engine = self.registry.default_engine().id
        except EngineUnavailable:
            default_engine = None
        return {
            "status": "ok" if available else "degraded",
            "app": self.config.app_name,
            "version": self.config.app_version,
            "default_engine": default_engine,
            "engines_available": [engine.id for engine in available],
            "voices_total": len(self.voices()),
            "models_dir": str(self.config.models_dir),
            "output_dir": str(self.config.output_dir),
            "history_items": len(self._order),
            "max_text_length": self.config.max_text_length,
            "storage": self.storage.describe(),
            "auth_enabled": self.config.auth_enabled,
            "rate_limit_per_minute": self.config.rate_limit_per_minute,
            "text_normalization": self.config.text_normalization,
        }

    @staticmethod
    def as_data_uri(payload: bytes, mime: str) -> str:
        return f"data:{mime};base64,{base64.b64encode(payload).decode('ascii')}"
