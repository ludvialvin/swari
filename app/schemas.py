"""Pydantic request/response models.

These types are the public contract of the API and drive the generated OpenAPI
docs at ``/docs``.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.config import settings

AudioFormat = Literal["wav", "mp3"]


class SynthesisPayload(BaseModel):
    """Body of ``POST /api/tts``."""

    text: str = Field(..., min_length=1, description="Text to speak.")
    voice: str | None = Field(None, description="Voice id from GET /api/voices.")
    engine: str | None = Field(None, description="Force a specific engine id.")
    speed: float = Field(1.0, ge=0.25, le=3.0, description="Speaking rate multiplier.")
    pitch: float = Field(0.0, ge=-12.0, le=12.0, description="Pitch offset (fallback engine only).")
    volume: float = Field(1.0, ge=0.1, le=2.0, description="Output gain multiplier.")
    speaker: str | None = Field(None, description="Speaker name or index for multi-speaker models.")
    response_format: AudioFormat = Field("wav", description="wav (always) or mp3 (needs ffmpeg).")
    include_base64: bool = Field(True, description="Embed the audio as a data URI in the response.")

    model_config = {
        "json_schema_extra": {
            "examples": [
                {
                    "text": "Halo dunia, ini contoh sintesis suara.",
                    "voice": "en_US-lessac-low",
                    "speed": 1.0,
                    "response_format": "wav",
                }
            ]
        }
    }

    @field_validator("text")
    @classmethod
    def _check_length(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be blank")
        if len(stripped) > settings.max_text_length:
            raise ValueError(f"text is too long ({len(stripped)} chars); limit is {settings.max_text_length}")
        return value


class VoiceModel(BaseModel):
    id: str
    name: str
    language: str
    engine: str
    quality: str
    sample_rate: int
    description: str = ""
    speakers: dict[str, str] = Field(default_factory=dict)
    multi_speaker: bool = False


class EngineModel(BaseModel):
    id: str
    label: str
    description: str = ""
    kind: str = "unknown"
    available: bool = False
    voices: list[VoiceModel] = Field(default_factory=list)


class SynthesisResponse(BaseModel):
    id: str
    status: Literal["ok"] = "ok"
    engine: str
    voice: str
    voice_name: str = ""
    sample_rate: int
    duration_seconds: float
    size_bytes: int
    format: AudioFormat
    audio_url: str
    download_url: str
    audio_base64: str | None = None
    text_preview: str
    char_count: int
    chunk_count: int = 1
    cached: bool = False
    notes: list[str] = Field(default_factory=list)
    created_at: str


class HistoryItem(BaseModel):
    id: str
    engine: str
    voice: str
    voice_name: str = ""
    text_preview: str
    duration_seconds: float
    size_bytes: int
    format: AudioFormat = "wav"
    created_at: str
    audio_url: str
    download_url: str


class HealthResponse(BaseModel):
    status: Literal["ok", "degraded"]
    app: str
    version: str
    default_engine: str | None
    engines_available: list[str]
    voices_total: int
    models_dir: str
    output_dir: str
    history_items: int
    max_text_length: int
    storage: dict[str, str] = Field(default_factory=dict)
    auth_enabled: bool = False
    rate_limit_per_minute: int = 0
    text_normalization: str = "auto"


class ConfigResponse(BaseModel):
    """Limits and defaults the UI needs to build a correct request."""

    app_name: str
    app_version: str
    max_text_length: int
    max_chunk_chars: int
    default_speed: float
    default_engine: str | None
    default_voice: str | None
    formats: list[str]
    ffmpeg_available: bool
    history_limit: int


class DeleteResponse(BaseModel):
    deleted: int
    remaining: int


class ErrorResponse(BaseModel):
    detail: str
    code: str = "error"
    context: dict[str, Any] = Field(default_factory=dict)


# ---------------------------------------------------------------- voice clones
class CloneCreatePayload(BaseModel):
    """Body of ``POST /api/clones``."""

    name: str = Field(..., min_length=1, max_length=80, description="Nama tampilan klon suara.")
    description: str = Field("", max_length=500, description="Catatan bebas.")
    language: str | None = Field(None, max_length=16, description="Kode bahasa, mis. 'id' atau 'en'.")

    @field_validator("name")
    @classmethod
    def _clean_name(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("nama klon suara tidak boleh kosong")
        return cleaned


class CloneFeatures(BaseModel):
    """Measured voice fingerprint (all fields optional until trained)."""

    median_f0_hz: float = 0.0
    f0_min_hz: float = 0.0
    f0_max_hz: float = 0.0
    f0_std_hz: float = 0.0
    brightness_hz: float = 0.0
    spectral_tilt: float = 0.0
    voiced_ratio: float = 0.0
    rms_dbfs: float = -120.0
    duration_seconds: float = 0.0
    sample_rate: int = 0
    ltas_freqs: list[float] = Field(default_factory=list)
    ltas_db: list[float] = Field(default_factory=list)


class CloneProfileModel(BaseModel):
    id: str
    name: str
    description: str = ""
    status: str
    voice_id: str
    language: str = "id"
    created_at: str
    updated_at: str
    trained_at: str | None = None
    quality: str = "insufficient"
    quality_score: float = 0.0
    features: dict[str, Any] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)
    error: str | None = None
    base_voice: str | None = None
    base_engine: str | None = None
    sample_count: int = 0
    total_sample_seconds: float = 0.0


class CloneSampleModel(BaseModel):
    id: str
    filename: str
    duration_seconds: float
    sample_rate: int
    channels: int = 1
    size_bytes: int = 0
    created_at: str
    usable: bool = True
    warning: str | None = None
    weight: float = 1.0
    audio_url: str


class CloneListResponse(BaseModel):
    clones: list[CloneProfileModel] = Field(default_factory=list)
    total: int = 0
    limits: dict[str, Any] = Field(default_factory=dict)


class CloneDetailResponse(BaseModel):
    profile: CloneProfileModel
    samples: list[CloneSampleModel] = Field(default_factory=list)
    report: dict[str, Any] | None = None
    history: list[dict[str, Any]] = Field(default_factory=list)


class CloneSamplesResponse(BaseModel):
    profile: CloneProfileModel
    samples: list[CloneSampleModel] = Field(default_factory=list)
    rejected: list[dict[str, str]] = Field(default_factory=list)


class CloneDeletedResponse(BaseModel):
    deleted: int
    remaining: int


class CloneTrainResponse(BaseModel):
    profile: CloneProfileModel
    report: dict[str, Any]


class ClonePreviewPayload(BaseModel):
    """Body of ``POST /api/clones/{id}/preview``."""

    text: str = Field("Halo, ini contoh suara hasil kloning.", min_length=1)
    voice: str | None = Field(None, description="Voice dasar yang dipakai untuk mengucapkan teks (opsional).")
    speed: float = Field(1.0, ge=0.25, le=3.0)
    response_format: AudioFormat = "wav"
    include_base64: bool = False

    @field_validator("text")
    @classmethod
    def _check_preview_length(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be blank")
        if len(stripped) > settings.max_text_length:
            raise ValueError(f"text is too long ({len(stripped)} chars); limit is {settings.max_text_length}")
        return value


# ---------------------------------------------------------------- batch + jobs
class BatchItem(BaseModel):
    """One utterance inside a batch request.

    ``text`` is intentionally *not* validated here: a batch should report a
    per-index error for a bad item instead of rejecting the whole request, so
    validation happens while the items are processed.
    """

    text: str = Field("", description="Teks untuk item ini; kosong akan dilaporkan gagal.")
    voice: str | None = None
    engine: str | None = None
    speed: float = Field(1.0, ge=0.25, le=3.0)
    volume: float = Field(1.0, ge=0.1, le=2.0)
    speaker: str | None = None


class BatchPayload(BaseModel):
    """Body of ``POST /api/tts/batch``."""

    items: list[BatchItem] = Field(..., min_length=1)
    response_format: AudioFormat = "wav"

    @field_validator("items")
    @classmethod
    def _limit_items(cls, value: list[BatchItem]) -> list[BatchItem]:
        if len(value) > settings.batch_max_items:
            raise ValueError(f"too many items ({len(value)}); limit is {settings.batch_max_items}")
        return value


class BatchItemResult(BaseModel):
    index: int
    status: Literal["ok", "error"]
    id: str | None = None
    text_preview: str = ""
    duration_seconds: float = 0.0
    size_bytes: int = 0
    download_url: str | None = None
    error: str | None = None


class BatchResponse(BaseModel):
    batch_id: str
    total: int
    succeeded: int
    failed: int
    format: AudioFormat
    archive_url: str | None = None
    results: list[BatchItemResult] = Field(default_factory=list)


class JobSubmitPayload(BaseModel):
    """Body of ``POST /api/jobs``."""

    text: str = Field(..., min_length=1)
    voice: str | None = None
    engine: str | None = None
    speed: float = Field(1.0, ge=0.25, le=3.0)
    volume: float = Field(1.0, ge=0.1, le=2.0)
    speaker: str | None = None
    response_format: AudioFormat = "wav"

    @field_validator("text")
    @classmethod
    def _job_text(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError("text must not be blank")
        # Jobs exist for long text, but still need a ceiling to bound memory.
        hard_limit = max(settings.max_text_length, 200_000)
        if len(stripped) > hard_limit:
            raise ValueError(f"text is too long ({len(stripped)} chars); limit is {hard_limit}")
        return value


class JobModel(BaseModel):
    id: str
    kind: str
    status: str
    progress: float = 0.0
    message: str = ""
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    result: dict[str, Any] | None = None
    error: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)


class CloneSampleWeightPayload(BaseModel):
    """Body of ``PATCH /api/clones/{id}/samples/{sample_id}``."""

    weight: float = Field(..., ge=0.1, le=3.0, description="Bobot relatif sampel saat pelatihan.")
