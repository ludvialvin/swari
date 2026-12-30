"""Runtime configuration.

Everything is overridable through environment variables so the same code runs
locally, in Docker, or behind a process manager without edits.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent


def _env_path(name: str, default: Path) -> Path:
    raw = os.getenv(name, "").strip()
    return Path(raw).expanduser().resolve() if raw else default


def _env_list(name: str, default: list[str]) -> list[str]:
    raw = os.getenv(name, "").strip()
    if not raw:
        return default
    return [item.strip() for item in raw.split(",") if item.strip()]


def _env_float(name: str, default: float) -> float:
    try:
        return float(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    try:
        return int(os.getenv(name, "").strip() or default)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.getenv(name, "").strip().lower()
    if not raw:
        return default
    return raw in {"1", "true", "yes", "on"}


#: Order in which engines are probed when the caller does not pick one.
#: The first engine that reports itself as available becomes the default.
ENGINE_PRIORITY = ("onnx", "espeak", "fallback")


@dataclass(frozen=True)
class Settings:
    app_name: str = "Swari"
    app_version: str = "0.1.0"
    api_prefix: str = "/api"

    base_dir: Path = BASE_DIR
    static_dir: Path = BASE_DIR / "static"
    models_dir: Path = field(default_factory=lambda: _env_path("TTS_MODELS_DIR", BASE_DIR / "models"))
    output_dir: Path = field(default_factory=lambda: _env_path("TTS_OUTPUT_DIR", BASE_DIR / "outputs"))
    clones_dir: Path = field(default_factory=lambda: _env_path("TTS_CLONES_DIR", BASE_DIR / "clones"))

    engine_priority: tuple[str, ...] = ENGINE_PRIORITY
    default_voice: str = os.getenv("TTS_DEFAULT_VOICE", "").strip()
    default_speed: float = _env_float("TTS_DEFAULT_SPEED", 1.0)

    max_text_length: int = _env_int("TTS_MAX_TEXT_LENGTH", 5000)
    max_chunk_chars: int = _env_int("TTS_MAX_CHUNK_CHARS", 280)
    history_limit: int = _env_int("TTS_HISTORY_LIMIT", 24)
    onnx_threads: int = _env_int("TTS_ONNX_THREADS", 0)

    # ---------------------------------------------------------- voice cloning
    #: Working sample rate for stored clone samples.
    clone_sample_rate: int = _env_int("TTS_CLONE_SAMPLE_RATE", 22050)
    #: Uploads shorter than this are rejected outright.
    clone_min_sample_seconds: float = _env_float("TTS_CLONE_MIN_SAMPLE_SECONDS", 1.0)
    #: Longer uploads are trimmed to this many seconds.
    clone_max_sample_seconds: float = _env_float("TTS_CLONE_MAX_SAMPLE_SECONDS", 120.0)
    #: Total usable audio required before a profile can be trained.
    clone_min_training_seconds: float = _env_float("TTS_CLONE_MIN_TRAINING_SECONDS", 3.0)
    #: Size cap for one uploaded file.
    clone_max_upload_mb: float = _env_float("TTS_CLONE_MAX_UPLOAD_MB", 25.0)
    #: Default strength of the pitch and timbre transfer (0..1).
    clone_pitch_strength: float = _env_float("TTS_CLONE_PITCH_STRENGTH", 1.0)
    clone_timbre_strength: float = _env_float("TTS_CLONE_TIMBRE_STRENGTH", 1.0)
    #: Default language tag applied to new profiles (used to pick a base voice).
    clone_default_language: str = os.getenv("TTS_CLONE_LANGUAGE", "id").strip().lower()

    cors_origins: list[str] = field(
        default_factory=lambda: _env_list("TTS_CORS_ORIGINS", ["*"])
    )
    enable_docs: bool = _env_bool("TTS_ENABLE_DOCS", True)
    log_level: str = os.getenv("TTS_LOG_LEVEL", "INFO").strip().upper()

    def ensure_dirs(self) -> None:
        self.models_dir.mkdir(parents=True, exist_ok=True)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.clones_dir.mkdir(parents=True, exist_ok=True)

    @property
    def clone_max_upload_bytes(self) -> int:
        return int(self.clone_max_upload_mb * 1024 * 1024)


settings = Settings()
