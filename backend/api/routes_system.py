"""System status, GPU/RAM telemetry, model discovery, profiles, and manual VRAM cleanup endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.api.deps import ContainerDep
from backend.core.profiles import list_profiles, list_quality_presets
from backend.llm import LLMError

router = APIRouter(prefix="/api/system", tags=["system"])


@router.get("/telemetry")
async def get_telemetry(container: ContainerDep) -> dict[str, Any]:
    """Fast GPU VRAM and system RAM telemetry snapshot for live UI polling."""
    snap = await container.vram.get_snapshot()
    active = container.jobs.active_job
    return {
        "gpu": snap.gpu.model_dump(),
        "ram": snap.ram.model_dump(),
        "captured_at": snap.captured_at,
        "vram_owner": container.vram.owner,
        "active_job": (
            {"job_id": active.job_id, "chat_id": active.chat_id, "status": active.status}
            if active
            else None
        ),
    }


@router.get("/status")
async def get_system_status(container: ContainerDep) -> dict[str, Any]:
    """Full status across hardware telemetry, LM Studio, Ollama, and ComfyUI."""
    snap, lms_health, ollama_health, comfy_health = await asyncio.gather(
        container.vram.get_snapshot(),
        container.lmstudio.health(),
        container.ollama.health(),
        container.image_engine.health(),
    )
    active = container.jobs.active_job
    return {
        "telemetry": snap.model_dump(),
        "vram_owner": container.vram.owner,
        "active_job": (
            {"job_id": active.job_id, "chat_id": active.chat_id, "status": active.status}
            if active
            else None
        ),
        "engines": {
            "lmstudio": lms_health.model_dump(),
            "ollama": ollama_health.model_dump(),
            "comfyui": comfy_health.model_dump(),
        },
        "config": {
            "primary_image_model": container.settings.flux_kontext_unet,
            "lmstudio_context_length": container.settings.lmstudio_context_length,
            "comfyui_lowvram": container.settings.comfyui_lowvram,
            "comfyui_reserve_vram_gb": container.settings.comfyui_reserve_vram_gb,
            "vram_min_free_mb": container.settings.vram_min_free_mb_for_comfy,
            "ram_min_free_mb": container.settings.ram_min_free_mb_for_comfy,
            "video_ready": True,
            "v1_modality": "image",
        },
    }


@router.get("/models")
async def list_available_models(container: ContainerDep) -> dict[str, Any]:
    """List usable chat/vision models across LM Studio and Ollama without failing if one is offline."""

    async def _safe_list(provider: str) -> tuple[list[dict[str, Any]], str | None]:
        client = container.lmstudio if provider == "lmstudio" else container.ollama
        try:
            items = await client.list_models()
            return [m.model_dump() for m in items], None
        except (LLMError, OSError, TimeoutError, ValueError) as exc:
            return [], str(exc)

    (lms_models, lms_err), (ollama_models, ollama_err) = await asyncio.gather(
        _safe_list("lmstudio"),
        _safe_list("ollama"),
    )
    return {
        "lmstudio": lms_models,
        "ollama": ollama_models,
        "errors": {
            "lmstudio": lms_err,
            "ollama": ollama_err,
        },
        "defaults": {
            "brain_provider": container.settings.default_brain_provider,
            "lmstudio_model": container.settings.lmstudio_default_model,
            "profile_id": container.settings.default_profile_id,
            "context_length": container.settings.lmstudio_context_length,
        },
    }


@router.get("/profiles")
async def get_profiles() -> dict[str, Any]:
    """Return specialized V1 image generation profiles and speed/quality presets."""
    return {
        "profiles": [p.model_dump() for p in list_profiles()],
        "quality_presets": [q.model_dump() for q in list_quality_presets()],
    }


@router.post("/vram/free")
async def free_all_vram(container: ContainerDep) -> dict[str, Any]:
    """Manually unload models across ComfyUI, LM Studio, and Ollama when idle."""
    if container.jobs.active_job is not None:
        raise HTTPException(
            status_code=409,
            detail="No se puede liberar VRAM manualmente mientras hay una generación en curso.",
        )
    async with container.vram.gpu_lock:
        result = await container.vram.release_all()
    return result
