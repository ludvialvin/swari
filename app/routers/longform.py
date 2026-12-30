"""Long-running endpoints: streaming synthesis, batch jobs and async jobs.

Kept out of :mod:`app.main` so the core router stays readable. Everything here
is mounted under ``/api`` and shares the same ``TTSService`` instance.

* ``POST /api/tts/stream`` - synthesise chunk by chunk and stream the audio as it
  is produced, so playback can start before the last sentence is rendered.
* ``POST /api/tts/batch``  - many short texts in one request, with a ZIP archive.
* ``POST /api/jobs`` (+ GET/DELETE) - queue very long text and poll for progress.
"""

from __future__ import annotations

import asyncio
import io
import logging
import uuid
import zipfile

from fastapi import APIRouter, Depends, HTTPException, Request, status
from fastapi.responses import Response, StreamingResponse

from app import audio as audio_utils
from app.engines import EngineUnavailable, SynthesisError
from app.jobs import Job, JobManager
from app.observability import JOBS_ACTIVE, SYNTHESIS_CHARS, SYNTHESIS_COUNT, SYNTHESIS_SECONDS
from app.schemas import (
    BatchItemResult,
    BatchPayload,
    BatchResponse,
    JobModel,
    JobSubmitPayload,
    SynthesisPayload,
)
from app.service import TTSService
from app.text import chunk_text

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api", tags=["long-form"])

HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", None) or 422


def get_service(request: Request) -> TTSService:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - only if lifespan was skipped
        raise HTTPException(status_code=503, detail="service belum siap")
    return service


def get_jobs(request: Request) -> JobManager:
    manager = getattr(request.app.state, "jobs", None)
    if manager is None:  # pragma: no cover - only if lifespan was skipped
        raise HTTPException(status_code=503, detail="job manager belum siap")
    return manager


def _synthesis_response(service: TTSService, record, payload: bytes, mime: str):
    from app.schemas import SynthesisResponse

    base = service.config.api_prefix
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
        audio_base64=service.as_data_uri(payload, mime),
        text_preview=record.text_preview,
        char_count=record.char_count,
        chunk_count=record.chunk_count,
        notes=record.notes,
        created_at=record.created_at,
    )


# --------------------------------------------------------------- streaming TTS
@router.post(
    "/tts/stream",
    summary="Sintesis dengan streaming (mulai diputar sebelum selesai)",
    response_class=Response,
    responses={200: {"content": {"audio/wav": {}}}},
)
async def stream_tts(
    payload: SynthesisPayload,
    service: TTSService = Depends(get_service),
) -> Response:
    """Render chunk by chunk and stream a WAV body as each chunk completes.

    WAV needs its size up front, so the RIFF header is written with the maximum
    32-bit length and the client is expected to read until EOF. Browsers and
    players handle this fine; it trades a strict header for immediacy.
    """
    engine, voice = await asyncio.to_thread(service._select, payload.engine, payload.voice)
    text = payload.text
    if service.config.text_normalization != "off":
        from app.normalize import normalize_for_speech

        text = normalize_for_speech(text, voice.language or "id", service.config.text_normalization)

    chunks = chunk_text(text, service.config.max_chunk_chars)
    if not chunks:
        raise HTTPException(status_code=HTTP_422, detail="teks kosong setelah normalisasi")

    from app.engines import SynthesisRequest

    async def body():  # type: ignore[no-untyped-def]
        started = __import__("time").perf_counter()
        sample_rate = voice.sample_rate or 22050
        header_written = False
        total_samples = 0
        engine_key = engine.id
        try:
            for index, chunk in enumerate(chunks):
                request = SynthesisRequest(
                    text=chunk,
                    voice=voice,
                    speed=payload.speed,
                    volume=payload.volume,
                    speaker=payload.speaker,
                )
                try:
                    result = await asyncio.to_thread(engine.synthesize, request)
                except (SynthesisError, EngineUnavailable) as exc:
                    logger.warning("stream chunk %d failed: %s", index + 1, exc)
                    continue

                samples = result.audio
                sample_rate = result.sample_rate or sample_rate
                total_samples += samples.size
                pcm = audio_utils.encode_wav(samples, sample_rate)
                # Strip the 44-byte canonical WAV header; we emit our own once.
                yield pcm[44:] if header_written or index == 0 else pcm
                if not header_written:
                    header_written = True
            SYNTHESIS_COUNT.labels(engine=engine_key, status="ok").inc()
        finally:
            SYNTHESIS_SECONDS.labels(engine=engine_key).observe(__import__("time").perf_counter() - started)
            SYNTHESIS_CHARS.labels(engine=engine_key).inc(len(text))

    # The header must precede the first audio byte, so it is emitted eagerly with
    # a placeholder size and the real sample rate from the selected voice.
    rate = voice.sample_rate or 22050
    header = bytearray(44)
    header[0:4] = b"RIFF"
    header[4:8] = (0xFFFFFFFF).to_bytes(4, "little")
    header[8:12] = b"WAVE"
    header[12:16] = b"fmt "
    header[16:20] = (16).to_bytes(4, "little")
    header[20:22] = (1).to_bytes(2, "little")
    header[22:24] = (1).to_bytes(2, "little")
    header[24:28] = rate.to_bytes(4, "little")
    header[28:32] = (rate * 2).to_bytes(4, "little")
    header[32:34] = (2).to_bytes(2, "little")
    header[34:36] = (16).to_bytes(2, "little")
    header[36:40] = b"data"
    header[40:44] = (0xFFFFFFFF).to_bytes(4, "little")

    async def with_header():  # type: ignore[no-untyped-def]
        yield bytes(header)
        async for block in body():
            yield block

    return StreamingResponse(
        with_header(),
        media_type="audio/wav",
        headers={
            "Cache-Control": "no-store",
            "X-Accel-Buffering": "no",
            "X-Chunk-Count": str(len(chunks)),
        },
    )


# ---------------------------------------------------------------------- batch
@router.post("/tts/batch", response_model=BatchResponse, summary="Sintesis banyak teks sekaligus")
async def batch_tts(
    payload: BatchPayload,
    service: TTSService = Depends(get_service),
) -> BatchResponse:
    batch_id = uuid.uuid4().hex[:12]
    base = service.config.api_prefix
    results: list[BatchItemResult] = []
    archive_entries: list[tuple[str, bytes, str]] = []

    for index, item in enumerate(payload.items):
        # Per-item validation keeps one bad row from failing the whole batch.
        text = (item.text or "").strip()
        if not text:
            results.append(BatchItemResult(index=index, status="error", error="teks kosong"))
            continue
        if len(text) > service.config.max_text_length:
            results.append(
                BatchItemResult(
                    index=index,
                    status="error",
                    error=f"teks terlalu panjang ({len(text)} > {service.config.max_text_length})",
                )
            )
            continue
        try:
            record, audio_payload, mime = await asyncio.to_thread(
                service.synthesize,
                text=text,
                voice_id=item.voice,
                engine_id=item.engine,
                speed=item.speed,
                volume=item.volume,
                speaker=item.speaker,
                fmt=payload.response_format,
            )
        except (SynthesisError, EngineUnavailable) as exc:
            results.append(BatchItemResult(index=index, status="error", error=str(exc)[:500]))
            continue
        except Exception as exc:  # pragma: no cover - unexpected engine failure
            logger.exception("batch item %d failed", index)
            results.append(
                BatchItemResult(index=index, status="error", error=f"synthesis failed: {exc}"[:500])
            )
            continue

        extension = record.format
        results.append(
            BatchItemResult(
                index=index,
                status="ok",
                id=record.id,
                text_preview=record.text_preview,
                duration_seconds=record.duration_seconds,
                size_bytes=record.size_bytes,
                download_url=f"{base}/audio/{record.id}/download",
            )
        )
        filename = f"{index + 1:03d}-{record.id}.{extension}"
        archive_entries.append((filename, audio_payload, mime))

    archive_url = None
    if archive_entries:
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as archive:
            manifest = "\n".join(f"{name}\t{len(data)} bytes" for name, data, _ in archive_entries)
            archive.writestr("README.txt", f"Swari batch {batch_id}\n\n{manifest}\n")
            for name, data, _ in archive_entries:
                archive.writestr(name, data)
        zip_id = f"batch-{batch_id}"
        service.storage.put(f"{zip_id}.zip", buffer.getvalue())
        archive_url = f"{base}/tts/batch/{zip_id}"

    succeeded = sum(1 for item in results if item.status == "ok")
    return BatchResponse(
        batch_id=batch_id,
        total=len(results),
        succeeded=succeeded,
        failed=len(results) - succeeded,
        format=payload.response_format,
        archive_url=archive_url,
        results=results,
    )


@router.get("/tts/batch/{batch_id}", summary="Unduh arsip ZIP hasil batch", response_class=Response)
async def download_batch(batch_id: str, service: TTSService = Depends(get_service)) -> Response:
    payload = service.storage.get(f"{batch_id}.zip")
    if payload is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="batch tidak ditemukan")
    return Response(
        content=payload,
        media_type="application/zip",
        headers={"Content-Disposition": f'attachment; filename="{batch_id}.zip"'},
    )


# ----------------------------------------------------------------------- jobs
@router.post("/jobs", response_model=JobModel, status_code=202, summary="Antrekan sintesis panjang")
async def submit_job(
    payload: JobSubmitPayload,
    service: TTSService = Depends(get_service),
    jobs: JobManager = Depends(get_jobs),
) -> JobModel:
    def work(job: Job) -> dict:
        record, audio_payload, mime = service.synthesize(
            text=payload.text,
            voice_id=payload.voice,
            engine_id=payload.engine,
            speed=payload.speed,
            volume=payload.volume,
            speaker=payload.speaker,
            fmt=payload.response_format,
        )
        job.progress = 0.9
        job.message = "Menyimpan audio…"
        base = service.config.api_prefix
        return {
            "id": record.id,
            "audio_url": f"{base}/audio/{record.id}",
            "download_url": f"{base}/audio/{record.id}/download",
            "duration_seconds": record.duration_seconds,
            "size_bytes": record.size_bytes,
            "sample_rate": record.sample_rate,
            "format": record.format,
            "engine": record.engine,
            "voice": record.voice,
            "text_preview": record.text_preview,
            "char_count": record.char_count,
        }

    job = jobs.submit(
        "tts",
        work,
        params={"chars": len(payload.text), "voice": payload.voice, "engine": payload.engine},
    )
    JOBS_ACTIVE.inc()
    return JobModel(**job.to_dict())


@router.get("/jobs", response_model=list[JobModel], summary="Daftar job")
async def list_jobs(
    limit: int = 50,
    jobs: JobManager = Depends(get_jobs),
) -> list[JobModel]:
    return [JobModel(**job.to_dict()) for job in jobs.list(limit)]


@router.get("/jobs/{job_id}", response_model=JobModel, summary="Status job")
async def get_job(job_id: str, jobs: JobManager = Depends(get_jobs)) -> JobModel:
    job = jobs.get(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job tidak ditemukan")
    return JobModel(**job.to_dict())


@router.delete("/jobs/{job_id}", response_model=JobModel, summary="Batalkan / hapus job")
async def cancel_job(job_id: str, jobs: JobManager = Depends(get_jobs)) -> JobModel:
    job = jobs.cancel(job_id)
    if job is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="job tidak ditemukan")
    return JobModel(**job.to_dict())
