"""FastAPI application: HTTP surface for the TTS service.

Endpoints
---------
* ``GET  /``                     - the Tailwind studio UI
* ``GET  /api/health``           - readiness plus engine inventory
* ``GET  /api/config``           - limits/defaults used by the UI
* ``GET  /api/engines``          - engines and whether they are usable
* ``GET  /api/voices``           - every voice across available engines
* ``POST /api/tts``              - synthesise text
* ``GET  /api/audio/{id}``       - stream a generated clip
* ``GET  /api/audio/{id}/download`` - same clip as an attachment
* ``GET  /api/history``          - recent generations
* ``DELETE /api/history``        - wipe the cache
* ``DELETE /api/history/{id}``   - drop a single generation
"""

from __future__ import annotations

import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, HTTPException, Query, Request, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from app.config import settings
from app.engines import EngineUnavailable, SynthesisError
from app.schemas import (
    ConfigResponse,
    DeleteResponse,
    EngineModel,
    HealthResponse,
    HistoryItem,
    SynthesisPayload,
    SynthesisResponse,
    VoiceModel,
)
from app.routers.clone import router as clone_router
from app.service import TTSService

logger = logging.getLogger(__name__)

#: Starlette renamed this constant; keep a single alias so upgrading is painless.
#: Starlette renamed 422; fall back to the old name on older releases
#: without touching the deprecated attribute (which warns on access).
HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", None) or getattr(
    status, "HTTP_422_UNPROCESSABLE_ENTITY"
)


def _configure_logging() -> None:
    logging.basicConfig(
        level=getattr(logging, settings.log_level, logging.INFO),
        format="%(asctime)s | %(levelname)-7s | %(name)s | %(message)s",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Build the service once and warm up the default engine."""
    _configure_logging()
    service = TTSService(settings)
    app.state.service = service
    try:
        engine = service.registry.default_engine()
        logger.info("default engine: %s (%d voices)", engine.id, len(service.voices()))
        await asyncio.to_thread(engine.warmup)
    except EngineUnavailable as exc:
        logger.error("no usable engine at startup: %s", exc)
    except Exception:  # pragma: no cover - warmup must never block startup
        logger.exception("engine warmup failed")
    yield


app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description=(
        "A small text-to-speech API. The default engine runs VITS-family ONNX "
        "models with onnxruntime (the same model layout used by the ONNX Model "
        "Zoo speech models), with espeak-ng and a placeholder synthesiser as "
        "fallbacks."
    ),
    lifespan=lifespan,
    docs_url="/docs" if settings.enable_docs else None,
    redoc_url="/redoc" if settings.enable_docs else None,
    openapi_url="/openapi.json" if settings.enable_docs else None,
)

app.include_router(clone_router)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_service(request: Request) -> TTSService:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - only if lifespan was skipped
        service = TTSService(settings)
        request.app.state.service = service
    return service


@app.exception_handler(SynthesisError)
async def _synthesis_error_handler(_: Request, exc: SynthesisError) -> JSONResponse:
    return JSONResponse(status_code=HTTP_422, content={"detail": str(exc), "code": "synthesis_failed", "context": {}})


@app.exception_handler(EngineUnavailable)
async def _engine_error_handler(_: Request, exc: EngineUnavailable) -> JSONResponse:
    return JSONResponse(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, content={"detail": str(exc), "code": "engine_unavailable", "context": {}})


# ------------------------------------------------------------------ meta API
@app.get("/api/health", response_model=HealthResponse, tags=["meta"])
async def health(service: TTSService = Depends(get_service)) -> HealthResponse:
    return HealthResponse(**service.health())


@app.get("/api/config", response_model=ConfigResponse, tags=["meta"])
async def config(service: TTSService = Depends(get_service)) -> ConfigResponse:
    from app.audio import ffmpeg_path

    return ConfigResponse(
        app_name=service.config.app_name,
        app_version=service.config.app_version,
        max_text_length=service.config.max_text_length,
        max_chunk_chars=service.config.max_chunk_chars,
        default_speed=service.config.default_speed,
        default_engine=service.health().get("default_engine"),
        default_voice=service.default_voice_id(),
        formats=["wav"] + (["mp3"] if ffmpeg_path() else []),
        ffmpeg_available=ffmpeg_path() is not None,
        history_limit=service.config.history_limit,
    )


@app.get("/api/engines", response_model=list[EngineModel], tags=["meta"])
async def engines(service: TTSService = Depends(get_service)) -> list[EngineModel]:
    return [EngineModel(**entry) for entry in service.registry.describe()]


@app.get("/api/voices", response_model=list[VoiceModel], tags=["meta"])
async def voices(
    engine: str | None = Query(None, description="Filter by engine id."),
    language: str | None = Query(None, description="Filter by language code prefix."),
    service: TTSService = Depends(get_service),
) -> list[VoiceModel]:
    items = service.voices()
    if engine:
        items = [item for item in items if item["engine"] == engine]
    if language:
        prefix = language.lower()
        items = [item for item in items if str(item["language"]).lower().startswith(prefix)]
    return [VoiceModel(**item) for item in items]


# ------------------------------------------------------------------- synthesis
@app.post("/api/tts", response_model=SynthesisResponse, tags=["synthesis"])
async def synthesize(payload: SynthesisPayload, service: TTSService = Depends(get_service)) -> SynthesisResponse:
    """Convert text to speech and return a URL (plus optional inline data URI)."""
    try:
        record, audio_payload, mime = await asyncio.to_thread(
            service.synthesize,
            text=payload.text,
            voice_id=payload.voice,
            engine_id=payload.engine,
            speed=payload.speed,
            pitch=payload.pitch,
            volume=payload.volume,
            speaker=payload.speaker,
            fmt=payload.response_format,
        )
    except (SynthesisError, EngineUnavailable):
        raise
    except Exception as exc:  # pragma: no cover - unexpected engine failure
        logger.exception("synthesis failed")
        raise SynthesisError(f"synthesis failed: {exc}") from exc

    base = settings.api_prefix
    return SynthesisResponse(
        id=record.id,
        engine=record.engine,
        voice=record.voice,
        voice_name=record.voice_name,
        sample_rate=record.sample_rate,
        duration_seconds=record.duration_seconds,
        size_bytes=record.size_bytes,
        format=record.format,  # type: ignore[arg-type]
        audio_url=f"{base}/audio/{record.id}",
        download_url=f"{base}/audio/{record.id}/download",
        audio_base64=service.as_data_uri(audio_payload, mime) if payload.include_base64 else None,
        text_preview=record.text_preview,
        char_count=record.char_count,
        chunk_count=record.chunk_count,
        notes=record.notes,
        created_at=record.created_at,
    )


@app.get("/api/audio/{record_id}", tags=["synthesis"], response_class=Response)
async def get_audio(record_id: str, service: TTSService = Depends(get_service)) -> Response:
    found = service.read_audio(record_id)
    if found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"audio '{record_id}' not found")
    payload, mime = found
    return Response(
        content=payload,
        media_type=mime,
        headers={"Cache-Control": "public, max-age=86400", "Accept-Ranges": "bytes"},
    )


@app.get("/api/audio/{record_id}/download", tags=["synthesis"], response_class=Response)
async def download_audio(record_id: str, service: TTSService = Depends(get_service)) -> Response:
    record = service.get_record(record_id)
    found = service.read_audio(record_id)
    if record is None or found is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"audio '{record_id}' not found")
    payload, mime = found
    filename = f"{record.voice or 'tts'}-{record.id}.{record.format}"
    return Response(
        content=payload,
        media_type=mime,
        headers={"Content-Disposition": f'attachment; filename="{filename}"'},
    )


# --------------------------------------------------------------------- history
@app.get("/api/history", response_model=list[HistoryItem], tags=["history"])
async def history(
    limit: int = Query(20, ge=1, le=100),
    service: TTSService = Depends(get_service),
) -> list[HistoryItem]:
    base = settings.api_prefix
    return [
        HistoryItem(
            id=record.id,
            engine=record.engine,
            voice=record.voice,
            voice_name=record.voice_name,
            text_preview=record.text_preview,
            duration_seconds=record.duration_seconds,
            size_bytes=record.size_bytes,
            format=record.format,  # type: ignore[arg-type]
            created_at=record.created_at,
            audio_url=f"{base}/audio/{record.id}",
            download_url=f"{base}/audio/{record.id}/download",
        )
        for record in service.history(limit)
    ]


@app.delete("/api/history", response_model=DeleteResponse, tags=["history"])
async def clear_history(service: TTSService = Depends(get_service)) -> DeleteResponse:
    removed = service.clear_history()
    return DeleteResponse(deleted=removed, remaining=0)


@app.delete("/api/history/{record_id}", response_model=DeleteResponse, tags=["history"])
async def delete_history_item(record_id: str, service: TTSService = Depends(get_service)) -> DeleteResponse:
    if not service.delete_record(record_id):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"audio '{record_id}' not found")
    return DeleteResponse(deleted=1, remaining=len(service.history()))


# ----------------------------------------------------------------------- UI
if settings.static_dir.exists():
    app.mount("/static", StaticFiles(directory=str(settings.static_dir)), name="static")


@app.get("/", include_in_schema=False)
async def index() -> Response:
    index_file = settings.static_dir / "index.html"
    if not index_file.exists():  # pragma: no cover - packaging error
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="UI not built")
    return FileResponse(index_file, media_type="text/html")


@app.get("/favicon.ico", include_in_schema=False)
async def favicon_ico() -> Response:
    """Serve the multi-resolution ICO for browsers that only ask for this path."""
    icon = settings.static_dir / "favicon.ico"
    if not icon.exists():  # pragma: no cover - packaging error
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return FileResponse(icon, media_type="image/x-icon")


@app.get("/favicon.svg", include_in_schema=False)
async def favicon_svg() -> Response:
    """Serve the vector mark (the one the page links)."""
    icon = settings.static_dir / "favicon.svg"
    if not icon.exists():  # pragma: no cover - packaging error
        return Response(status_code=status.HTTP_204_NO_CONTENT)
    return FileResponse(icon, media_type="image/svg+xml")


@app.get("/site.webmanifest", include_in_schema=False)
async def web_manifest() -> JSONResponse:
    """PWA manifest: installable with the real name and icon."""
    return JSONResponse(
        {
            "name": f"{settings.app_name} — Text to Audio",
            "short_name": settings.app_name,
            "description": "Studio text-to-speech dan voice cloning yang berjalan lokal.",
            "start_url": "/",
            "display": "standalone",
            "background_color": "#0b1020",
            "theme_color": "#8b5cf6",
            "icons": [
                {"src": "/favicon.svg", "sizes": "any", "type": "image/svg+xml", "purpose": "any"},
                {"src": "/static/apple-touch-icon.png", "sizes": "180x180", "type": "image/png"},
                {
                    "src": "/static/og-image.png",
                    "sizes": "1200x630",
                    "type": "image/png",
                    "purpose": "any",
                },
            ],
        }
    )
