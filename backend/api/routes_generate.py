"""Image upload, asset serving, generation submission, SSE streaming, and cancellation routes."""

from __future__ import annotations

import asyncio
import json
from collections.abc import AsyncIterator
from typing import Annotated, Any, Literal

from fastapi import APIRouter, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from backend.api.deps import ContainerDep
from backend.core.profiles import PROFILES
from backend.image_engine.publishing import Profile, export_only, export_path, prepare_export
from backend.llm import AUTO_PROFILE_ID, CreativeFormatId, ImageEngineId, ModalityId, VideoEngineId

router = APIRouter(tags=["generation"])

MAX_UPLOAD_BYTES = 25 * 1024 * 1024  # 25 MB safety guard


class GenerateParamsInput(BaseModel):
    width: int | None = Field(default=None, ge=256, le=1536)
    height: int | None = Field(default=None, ge=256, le=1536)
    steps: int | None = Field(default=None, ge=4, le=40)
    guidance: float | None = Field(default=None, ge=1.0, le=12.0)
    denoise: float | None = Field(default=None, ge=0.1, le=1.0)
    seed: int | None = Field(default=None, ge=0, le=9_007_199_254_740_991)
    detailer_mode: Literal["auto", "off", "face", "face_hands"] | None = None
    frames: int | None = Field(default=None, ge=17, le=121)
    fps: int | None = Field(default=None, ge=8, le=60)
    shift: float | None = Field(default=None, ge=1.0, le=20.0)
    aspect_ratio: Literal["landscape", "portrait", "square"] | None = None
    use_fast_lora: bool | None = None


class GenerateRequest(BaseModel):
    prompt: str = Field(min_length=1, max_length=4000)
    brain_provider: Literal["lmstudio", "ollama"] | None = None
    brain_model: str | None = None
    profile_id: str | None = None
    modality: ModalityId = "image"
    image_engine: ImageEngineId = "flux_kontext"
    video_engine: VideoEngineId = "wan22_ti2v_5b"
    checkpoint_name: str | None = None
    quality_preset: Literal["fast", "balanced", "quality"] | None = "fast"
    input_asset_id: str | None = None
    mask_asset_id: str | None = None
    auto_route: bool = False
    lock_modality: bool = False
    creative_format: CreativeFormatId = "auto"
    params: GenerateParamsInput | None = None


@router.post("/api/chats/{chat_id}/assets", status_code=201)
async def upload_reference_image(
    chat_id: str,
    file: Annotated[UploadFile, File(...)],
    container: ContainerDep,
    role: Annotated[Literal["upload", "mask"], Query()] = "upload",
) -> dict[str, Any]:
    """Upload a reference image or local inpainting mask for editing/correction."""
    if not container.repo.get_chat(chat_id):
        raise HTTPException(status_code=404, detail="Chat no encontrado.")

    content = await file.read()
    if len(content) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="La imagen supera el límite de 25 MB.")

    try:
        asset = container.orchestrator.register_upload(
            chat_id=chat_id,
            content_bytes=content,
            original_filename=file.filename or ("mask.png" if role == "mask" else "upload.png"),
            role=role,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    asset["url"] = f"/api/assets/{asset['id']}/file"
    return {"asset": asset}


@router.get("/api/assets/{asset_id}/file")
async def get_asset_file(
    asset_id: str,
    container: ContainerDep,
) -> FileResponse:
    """Serve stored upload or generated image file safely from `data/`."""
    asset = container.repo.get_asset(asset_id)
    if not asset:
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")

    base_resolved = container.settings.data_path.resolve()
    target = (base_resolved / str(asset["file_path"])).resolve()
    if base_resolved not in target.parents or not target.exists():
        raise HTTPException(status_code=404, detail="Archivo no disponible en disco.")

    return FileResponse(
        path=target,
        media_type=str(asset.get("mime_type") or "image/png"),
        filename=str(asset.get("original_filename") or target.name),
        headers={"Cache-Control": "public, max-age=31536000, immutable"},
    )


@router.post("/api/chats/{chat_id}/assets/{asset_id}/exports/{profile}")
async def export_asset(chat_id: str, asset_id: str, profile: Profile, container: ContainerDep) -> dict:
    asset = container.repo.get_asset(asset_id)
    if not asset or asset["chat_id"] != chat_id or asset["role"] == "mask":
        raise HTTPException(status_code=404, detail="Archivo no encontrado en este chat.")
    if container.jobs.active_job or container.vram.gpu_lock.locked():
        raise HTTPException(status_code=409, detail="Espera a que termine el trabajo activo e inténtalo de nuevo.")
    async with container.vram.gpu_lock:
        container.export_chat_id = chat_id
        try:
            return await prepare_export(container.settings.data_path, asset, profile)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail="Falta el original o una herramienta de conversión.") from exc
        except Exception as exc:
            raise HTTPException(status_code=422, detail="No se pudo exportar. El original sigue intacto.") from exc
        finally:
            container.export_chat_id = None


@router.get("/api/assets/{asset_id}/exports/{profile}")
async def download_export(asset_id: str, profile: Profile, container: ContainerDep) -> FileResponse:
    asset = container.repo.get_asset(asset_id)
    if not asset or asset["role"] == "mask":
        raise HTTPException(status_code=404, detail="Archivo no encontrado.")
    path = export_path(container.settings.data_path, asset, profile)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Vuelve a preparar la copia para descargarla.")
    return FileResponse(path, filename=f"kronos_{profile}_{asset_id[:8]}{path.suffix}",
                        media_type={".mp4": "video/mp4", ".jpg": "image/jpeg", ".webp": "image/webp"}[path.suffix])


@router.post("/api/chats/{chat_id}/generate", status_code=202)
async def start_generation(
    chat_id: str,
    payload: GenerateRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Start an asynchronous end-to-end generation/edit job and return its SSE `job_id`."""
    chat = container.repo.get_chat(chat_id)
    if not chat:
        raise HTTPException(status_code=404, detail="Chat no encontrado.")

    if payload.profile_id is not None and payload.profile_id != AUTO_PROFILE_ID and payload.profile_id not in PROFILES:
        raise HTTPException(status_code=422, detail=f"Perfil inválido: '{payload.profile_id}'.")

    if payload.input_asset_id:
        asset = container.repo.get_asset(payload.input_asset_id)
        if not asset or asset["chat_id"] != chat_id:
            raise HTTPException(status_code=422, detail="Archivo adjunto inválido para este chat.")
        if asset.get("asset_type") == "video" and payload.modality != "video" and not export_only(payload.prompt):
            raise HTTPException(
                status_code=422,
                detail="Un clip de video solo puede usarse en modo Video (Continuar escena).",
            )

    if payload.mask_asset_id and payload.modality == "image":
        if not payload.input_asset_id:
            raise HTTPException(status_code=422, detail="La máscara requiere una imagen adjunta.")
        mask_asset = container.repo.get_asset(payload.mask_asset_id)
        if not mask_asset or mask_asset["chat_id"] != chat_id:
            raise HTTPException(status_code=422, detail="Máscara inválida para este chat.")

    overrides = (
        payload.params.model_dump(exclude_none=True) if payload.params is not None else None
    )

    try:
        job = container.jobs.start_job(
            chat_id=chat_id,
            user_prompt=payload.prompt,
            brain_provider=payload.brain_provider,
            brain_model=payload.brain_model,
            profile_id=payload.profile_id,
            modality=payload.modality,
            image_engine=payload.image_engine,
            video_engine=payload.video_engine,
            checkpoint_name=payload.checkpoint_name,
            input_asset_id=payload.input_asset_id,
            mask_asset_id=payload.mask_asset_id if (payload.modality == "image" or payload.auto_route) else None,
            param_overrides=overrides,
            quality_preset=payload.quality_preset,
            auto_route=payload.auto_route,
            lock_modality=payload.lock_modality,
            creative_format=payload.creative_format,
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc

    return {
        "job_id": job.job_id,
        "chat_id": job.chat_id,
        "status": job.status,
        "events_url": f"/api/jobs/{job.job_id}/events",
    }


@router.post("/api/chats/{chat_id}/videos/{asset_id}/stitch", status_code=201)
async def stitch_video_sequence(
    chat_id: str,
    asset_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """Concatenate a continuation video clip chain into one seamless downloadable MP4."""
    try:
        return await container.orchestrator.stitch_scene_video(
            chat_id=chat_id,
            asset_id=asset_id,
        )
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.get("/api/jobs/active")
async def get_active_job(container: ContainerDep) -> dict[str, Any]:
    """Return active GPU job metadata so refreshed clients can re-attach cleanly."""
    active = container.jobs.active_job
    if not active:
        return {"active_job": None}
    return {
        "active_job": {
            "job_id": active.job_id,
            "chat_id": active.chat_id,
            "status": active.status,
            "events_url": f"/api/jobs/{active.job_id}/events",
        }
    }


@router.post("/api/jobs/{job_id}/cancel")
async def cancel_job(
    job_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """Cancel a running generation job and interrupt ComfyUI if executing."""
    job = container.jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")
    cancelled = await container.jobs.cancel_job(job_id)
    return {"job_id": job_id, "cancel_requested": cancelled, "status": job.status}


def _sse_frame(event_name: str, data: dict[str, Any]) -> str:
    return f"event: {event_name}\ndata: {json.dumps(data, ensure_ascii=False)}\n\n"


@router.get("/api/jobs/{job_id}/events")
async def stream_job_events(
    job_id: str,
    container: ContainerDep,
) -> StreamingResponse:
    """Stream real-time per-stage progress, ComfyUI steps, and final result via SSE."""
    job = container.jobs.get_job(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Trabajo no encontrado.")

    async def event_generator() -> AsyncIterator[str]:
        queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue()
        job.subscribers.append(queue)
        try:
            # Replay buffered progress events so fast transitions are never lost
            for past_event in list(job.events):
                yield _sse_frame("progress", past_event)

            if job.status == "completed" and job.result is not None:
                yield _sse_frame("completed", job.result)
                return
            if job.status == "cancelled":
                yield _sse_frame("cancelled", {"job_id": job_id, "message": job.error or "Cancelado."})
                return
            if job.status == "failed":
                yield _sse_frame("error", {"job_id": job_id, "message": job.error or "Error desconocido."})
                return

            while True:
                try:
                    event_name, payload = await asyncio.wait_for(queue.get(), timeout=15.0)
                except TimeoutError:
                    yield ": keepalive\n\n"
                    continue
                yield _sse_frame(event_name, payload)
                if event_name in ("completed", "cancelled", "error"):
                    break
        finally:
            if queue in job.subscribers:
                job.subscribers.remove(queue)

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "Connection": "keep-alive",
            "X-Accel-Buffering": "no",
        },
    )
