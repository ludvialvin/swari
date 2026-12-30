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
            raise ValueError(
                f"text is too long ({len(stripped)} chars); limit is {settings.max_text_length}"
            )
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
    audio_url: str


class CloneListResponse(BaseModel):
    clones: list[CloneProfileModel] = Field(default_factory=list)
    total: int = 0
    limits: dict[str, Any] = Field(default_factory=dict)


class CloneDetailResponse(BaseModel):
    profile: CloneProfileModel
    samples: list[CloneSampleModel] = Field(default_factory=list)
    report: dict[str, Any] | None = None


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
    voice: str | None = Field(
        None, description="Voice dasar yang dipakai untuk mengucapkan teks (opsional)."
    )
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
            raise ValueError(
                f"text is too long ({len(stripped)} chars); limit is {settings.max_text_length}"
            )
        return value
