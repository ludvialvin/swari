"""Voice clone endpoints.

Flow: ``POST /api/clones`` -> ``POST /api/clones/{id}/samples`` (multipart)
-> ``POST /api/clones/{id}/train`` -> the clone appears in ``GET /api/voices``
as ``clone:<id>`` and can be used by ``POST /api/tts``.

Uploads are multipart so the same endpoint accepts one or many recordings in a
single request; each file is validated, normalised and measured independently,
and a bad file never fails the whole batch.
"""

from __future__ import annotations

import logging
from typing import Any

from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile, status
from fastapi.responses import Response

from app.clone import STATUS_READY, CloneError
from app.engines.base import EngineUnavailable, SynthesisError
from app.schemas import (
    CloneCreatePayload,
    CloneDeletedResponse,
    CloneDetailResponse,
    CloneListResponse,
    ClonePreviewPayload,
    CloneProfileModel,
    CloneSampleModel,
    CloneSamplesResponse,
    CloneSampleWeightPayload,
    CloneTrainResponse,
    SynthesisResponse,
)
from app.service import TTSService

logger = logging.getLogger(__name__)

router = APIRouter(prefix="/api/clones", tags=["voice-clone"])

#: Starlette renamed 422; prefers the new constant when present.
HTTP_422 = getattr(status, "HTTP_422_UNPROCESSABLE_CONTENT", None) or 422


def get_service(request: Request) -> TTSService:
    service = getattr(request.app.state, "service", None)
    if service is None:  # pragma: no cover - only if lifespan was skipped
        from app.config import settings

        service = TTSService(settings)
        request.app.state.service = service
    return service


def _sample_models(service: TTSService, profile_id: str, samples: Any) -> list[CloneSampleModel]:
    base = service.config.api_prefix
    return [
        CloneSampleModel(
            **sample.to_dict(),
            audio_url=f"{base}/clones/{profile_id}/samples/{sample.id}/audio",
        )
        for sample in samples
    ]


def _detail(service: TTSService, profile_id: str) -> CloneDetailResponse:
    profile = service.clones.get(profile_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Klon '{profile_id}' tidak ditemukan."
        )
    return CloneDetailResponse(
        profile=CloneProfileModel(**profile.to_dict()),
        samples=_sample_models(service, profile_id, service.clones.list_samples(profile_id)),
        report=service.clones.report(profile_id),
        history=service.clones.training_history(profile_id),
    )


@router.get("", response_model=CloneListResponse, summary="Daftar klon suara")
async def list_clones(service: TTSService = Depends(get_service)) -> CloneListResponse:
    profiles = service.clones.list_profiles()
    config = service.config
    return CloneListResponse(
        clones=[CloneProfileModel(**profile.to_dict()) for profile in profiles],
        total=len(profiles),
        limits={
            "min_sample_seconds": config.clone_min_sample_seconds,
            "max_sample_seconds": config.clone_max_sample_seconds,
            "min_training_seconds": config.clone_min_training_seconds,
            "max_upload_mb": config.clone_max_upload_mb,
            "sample_rate": config.clone_sample_rate,
            "accepted_extensions": sorted(
                {
                    ".wav",
                    ".mp3",
                    ".ogg",
                    ".flac",
                    ".m4a",
                    ".webm",
                    ".aac",
                    ".opus",
                }
            ),
        },
    )


@router.post(
    "",
    response_model=CloneProfileModel,
    status_code=status.HTTP_201_CREATED,
    summary="Buat profil klon suara",
)
async def create_clone(
    payload: CloneCreatePayload, service: TTSService = Depends(get_service)
) -> CloneProfileModel:
    try:
        profile = service.clones.create(payload.name, payload.description, payload.language)
    except CloneError as exc:
        raise HTTPException(status_code=HTTP_422, detail=str(exc)) from exc
    return CloneProfileModel(**profile.to_dict())


@router.get("/{profile_id}", response_model=CloneDetailResponse, summary="Detail klon suara")
async def get_clone(profile_id: str, service: TTSService = Depends(get_service)) -> CloneDetailResponse:
    return _detail(service, profile_id)


@router.delete("/{profile_id}", response_model=CloneDeletedResponse, summary="Hapus klon suara")
async def delete_clone(profile_id: str, service: TTSService = Depends(get_service)) -> CloneDeletedResponse:
    if not service.clones.delete(profile_id):
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Klon '{profile_id}' tidak ditemukan."
        )
    return CloneDeletedResponse(deleted=1, remaining=len(service.clones.list_profiles()))


@router.post(
    "/{profile_id}/samples",
    response_model=CloneSamplesResponse,
    summary="Unggah sampel suara",
)
async def upload_samples(
    profile_id: str,
    files: list[UploadFile] = File(..., description="Satu atau beberapa berkas audio."),
    service: TTSService = Depends(get_service),
) -> CloneSamplesResponse:
    if service.clones.get(profile_id) is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Klon '{profile_id}' tidak ditemukan."
        )
    if not files:
        raise HTTPException(status_code=HTTP_422, detail="Tidak ada berkas yang diunggah.")

    max_bytes = service.config.clone_max_upload_bytes
    uploads: list[tuple[str, bytes]] = []
    rejected: list[dict[str, str]] = []

    for upload in files:
        filename = upload.filename or "sample"
        payload = await upload.read()
        await upload.close()
        if len(payload) > max_bytes:
            rejected.append(
                {
                    "filename": filename,
                    "reason": f"ukuran {len(payload) / 1048576:.1f} MB melebihi batas "
                    f"{service.config.clone_max_upload_mb:.0f} MB",
                }
            )
            continue
        uploads.append((filename, payload))

    if not uploads and rejected:
        return CloneSamplesResponse(
            profile=CloneProfileModel(**service.clones.get(profile_id).to_dict()),
            samples=_sample_models(service, profile_id, service.clones.list_samples(profile_id)),
            rejected=rejected,
        )

    try:
        profile, accepted, more_rejected = service.clones.add_samples(profile_id, uploads)
    except CloneError as exc:
        raise HTTPException(status_code=HTTP_422, detail=str(exc)) from exc

    return CloneSamplesResponse(
        profile=CloneProfileModel(**profile.to_dict()),
        samples=_sample_models(service, profile_id, service.clones.list_samples(profile_id)),
        rejected=rejected + more_rejected,
    )


@router.delete(
    "/{profile_id}/samples/{sample_id}",
    response_model=CloneSamplesResponse,
    summary="Hapus satu sampel",
)
async def delete_sample(
    profile_id: str, sample_id: str, service: TTSService = Depends(get_service)
) -> CloneSamplesResponse:
    try:
        profile, samples = service.clones.delete_sample(profile_id, sample_id)
    except CloneError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return CloneSamplesResponse(
        profile=CloneProfileModel(**profile.to_dict()),
        samples=_sample_models(service, profile_id, samples),
    )


@router.patch(
    "/{profile_id}/samples/{sample_id}",
    response_model=CloneSamplesResponse,
    summary="Atur bobot sampel",
)
async def update_sample_weight(
    profile_id: str,
    sample_id: str,
    payload: CloneSampleWeightPayload,
    service: TTSService = Depends(get_service),
) -> CloneSamplesResponse:
    """Change how strongly one sample counts when the profile is trained."""
    try:
        profile, samples = service.clones.set_sample_weight(profile_id, sample_id, payload.weight)
    except CloneError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return CloneSamplesResponse(
        profile=CloneProfileModel(**profile.to_dict()),
        samples=_sample_models(service, profile_id, samples),
    )


@router.get("/{profile_id}/samples/{sample_id}/audio", summary="Putar sampel asli")
async def sample_audio(
    profile_id: str, sample_id: str, service: TTSService = Depends(get_service)
) -> Response:
    path = service.clones.sample_audio_path(profile_id, sample_id)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sampel tidak ditemukan.")
    return Response(
        content=path.read_bytes(),
        media_type="audio/wav",
        headers={"Cache-Control": "public, max-age=3600"},
    )


@router.post(
    "/{profile_id}/samples/{sample_id}/analyze",
    response_model=CloneDetailResponse,
    summary="Ukur ulang satu sampel",
)
async def analyze_sample(
    profile_id: str, sample_id: str, service: TTSService = Depends(get_service)
) -> CloneDetailResponse:
    path = service.clones.sample_audio_path(profile_id, sample_id)
    if not path.exists():
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Sampel tidak ditemukan.")
    # Training measures every usable sample, so re-analysing is a retrain.
    if service.clones.get(profile_id) and service.clones.get(profile_id).status == STATUS_READY:
        try:
            service.clones.train(profile_id)
        except CloneError:
            logger.info("re-analysis could not retrain %s", profile_id)
    return _detail(service, profile_id)


@router.post("/{profile_id}/train", response_model=CloneTrainResponse, summary="Latih klon suara")
async def train_clone(profile_id: str, service: TTSService = Depends(get_service)) -> CloneTrainResponse:
    try:
        profile, report = await __import__("asyncio").to_thread(service.clones.train, profile_id)
    except CloneError as exc:
        message = str(exc)
        if "tidak ditemukan" in message.lower():
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=message) from exc
        raise HTTPException(status_code=HTTP_422, detail=message) from exc
    return CloneTrainResponse(profile=CloneProfileModel(**profile.to_dict()), report=report)


@router.post("/{profile_id}/reset", response_model=CloneProfileModel, summary="Batalkan pelatihan")
async def reset_clone(profile_id: str, service: TTSService = Depends(get_service)) -> CloneProfileModel:
    try:
        profile = service.clones.clear_training(profile_id)
    except CloneError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(exc)) from exc
    return CloneProfileModel(**profile.to_dict())


@router.post("/{profile_id}/preview", response_model=SynthesisResponse, summary="Pratinjau suara klon")
async def preview_clone(
    profile_id: str,
    payload: ClonePreviewPayload,
    service: TTSService = Depends(get_service),
) -> SynthesisResponse:
    profile = service.clones.get(profile_id)
    if profile is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND, detail=f"Klon '{profile_id}' tidak ditemukan."
        )
    if profile.status != STATUS_READY:
        raise HTTPException(
            status_code=HTTP_422,
            detail=f"Klon '{profile.name}' belum dilatih. Tekan Latih terlebih dahulu.",
        )

    clone_engine = service.registry.get("clone")
    if clone_engine is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Engine voice clone tidak tersedia.",
        )

    # Pin the requested base voice for this preview only.
    original = (profile.base_voice, profile.base_engine)
    try:
        if payload.voice:
            try:
                engine, voice = service.registry.find_voice(payload.voice)
            except SynthesisError as exc:
                raise HTTPException(status_code=HTTP_422, detail=str(exc)) from exc
            if engine.id == "clone":
                raise HTTPException(status_code=HTTP_422, detail="Voice dasar tidak boleh klon lain.")
            profile.base_voice, profile.base_engine = voice.id, engine.id

        record, audio_payload, mime = await __import__("asyncio").to_thread(
            service.synthesize,
            text=payload.text,
            voice_id=profile.voice_id,
            engine_id="clone",
            speed=payload.speed,
            fmt=payload.response_format,
        )
    except EngineUnavailable as exc:
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=str(exc)) from exc
    except SynthesisError as exc:
        raise HTTPException(status_code=HTTP_422, detail=str(exc)) from exc
    finally:
        if payload.voice:
            profile.base_voice, profile.base_engine = original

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
        audio_base64=service.as_data_uri(audio_payload, mime) if payload.include_base64 else None,
        text_preview=record.text_preview,
        char_count=record.char_count,
        chunk_count=record.chunk_count,
        notes=record.notes,
        created_at=record.created_at,
    )
