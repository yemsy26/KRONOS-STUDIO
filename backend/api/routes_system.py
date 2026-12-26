"""System status, GPU/RAM telemetry, model discovery, profiles, and manual VRAM cleanup endpoints."""

from __future__ import annotations

import asyncio
from typing import Any

from fastapi import APIRouter, HTTPException

from backend.api.deps import ContainerDep
from backend.core.env_doctor import run_environment_doctor
from backend.core.output_organizer import (
    open_path_in_file_manager,
    reorganize_legacy_flat_outputs,
)
from backend.core.profiles import list_profiles, list_quality_presets, list_video_presets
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
            "translation_bridge": container.translation_bridge.detect_capabilities(),
            "ditto_avatar": container.orchestrator.ditto_client.detect_capabilities(),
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
    default_provider = container.settings.default_brain_provider
    if default_provider == "lmstudio" and not lms_models and ollama_models:
        default_provider = "ollama"
    elif default_provider == "ollama" and not ollama_models and lms_models:
        default_provider = "lmstudio"

    preferred_ollama = container.settings.ollama_default_model
    ollama_ids = [str(m.get("id") or "") for m in ollama_models]
    if preferred_ollama in ollama_ids:
        default_ollama_model = preferred_ollama
    else:
        vision_ollama = next(
            (str(m.get("id") or "") for m in ollama_models if m.get("supports_vision")),
            "",
        )
        default_ollama_model = vision_ollama or (ollama_ids[0] if ollama_ids else "")

    preferred_lms = container.settings.lmstudio_default_model
    lms_ids = [str(m.get("id") or "") for m in lms_models]
    if preferred_lms in lms_ids:
        default_lms_model = preferred_lms
    else:
        vision_lms = next(
            (str(m.get("id") or "") for m in lms_models if m.get("supports_vision")),
            "",
        )
        default_lms_model = vision_lms or (lms_ids[0] if lms_ids else "")

    return {
        "lmstudio": lms_models,
        "ollama": ollama_models,
        "errors": {
            "lmstudio": lms_err,
            "ollama": ollama_err,
        },
        "defaults": {
            "brain_provider": default_provider,
            "lmstudio_model": default_lms_model,
            "ollama_model": default_ollama_model,
            "profile_id": container.settings.default_profile_id,
            "context_length": (
                container.settings.ollama_context_length
                if default_provider == "ollama" and container.settings.ollama_context_length
                else container.settings.lmstudio_context_length
            ),
        },
    }


@router.get("/profiles")
async def get_profiles(container: ContainerDep) -> dict[str, Any]:
    """Return specialized V1 image profiles, quality presets, and available local image engines."""
    sdxl_ckpts = container.settings.list_local_sdxl_checkpoints()
    flux_ready = (
        container.settings.comfyui_models_root / "unet" / container.settings.flux_kontext_unet
    ).exists()
    z_image_info = container.settings.detect_local_z_image_assets()
    z_image_ready = bool(z_image_info["available"])
    image_engines = [
        {
            "id": "z_image_turbo",
            "label": "Z-Image-Turbo",
            "description": (
                "Motor T2I 2026 (6B GGUF + Qwen3-4B · 8 pasos · ~12s · fotorrealismo y cuerpo completo superior; "
                "al adjuntar foto delega edición a FLUX.1 Kontext)"
            ),
            "default_checkpoint": str(z_image_info["unet_name"]),
            "checkpoints": [str(z_image_info["unet_name"])] if z_image_ready else [],
            "available": z_image_ready,
            "supports_negative_cfg": False,
        },
        {
            "id": "flux_kontext",
            "label": "FLUX.1 Kontext",
            "description": "T2I y edición guiada con ReferenceLatent (12B Q4_K_M)",
            "default_checkpoint": container.settings.flux_kontext_unet,
            "checkpoints": [container.settings.flux_kontext_unet] if flux_ready else [],
            "available": flux_ready,
            "supports_negative_cfg": False,
        },
        {
            "id": "sdxl_checkpoint",
            "label": "SDXL",
            "description": "Checkpoints SDXL locales · CFG + prompt negativo real e inpainting local",
            "default_checkpoint": (
                sdxl_ckpts[0] if sdxl_ckpts else container.settings.sdxl_default_checkpoint
            ),
            "checkpoints": sdxl_ckpts,
            "available": len(sdxl_ckpts) > 0,
            "supports_negative_cfg": True,
        },
    ]
    video_info = container.settings.detect_local_video_assets()
    fast_loras = container.settings.detect_local_fast_loras()
    has_any_image_engine = z_image_ready or len(sdxl_ckpts) > 0 or flux_ready
    a14b_i2v_ok = bool(video_info.get("a14b_i2v_available"))
    a14b_t2v_native = bool(video_info.get("a14b_t2v_available"))
    a14b_t2v_via_keyframe = (not a14b_t2v_native) and a14b_i2v_ok and has_any_image_engine
    video_engines = [
        {
            "id": "wan22_ti2v_5b",
            "label": "Wan 2.2 5B (Compacto)",
            "description": "Modelo híbrido T2V + I2V ligero (GGUF Q5_K_M · 24 fps · 8 GB VRAM)",
            "unet_name": str(video_info["unet_name"]),
            "text_encoder": str(video_info["text_encoder"]),
            "vae_name": str(video_info["vae_name"]),
            "available": bool(video_info["available"]),
            "vhs_installed": bool(video_info["vhs_installed"]),
            "missing_files": list(video_info["missing_files"]),  # type: ignore[arg-type]
            "supports_t2v": True,
            "supports_i2v": True,
            "t2v_via_keyframe": False,
        },
        {
            "id": "wan22_a14b_cine",
            "label": "Wan 2.2 Cine 14B (4p)",
            "description": (
                "MoE High/Low 14B GGUF + LightX2V 4 pasos (16 fps · T2V vía fotograma clave rápido + I2V directo)"
                if a14b_t2v_via_keyframe
                else "MoE High/Low 14B GGUF + LightX2V 4 pasos (16 fps · física cinematográfica · offload RAM)"
            ),
            "unet_name": container.settings.wan_a14b_i2v_high,
            "text_encoder": str(video_info["text_encoder"]),
            "vae_name": container.settings.wan_21_vae,
            "available": bool(video_info.get("a14b_available")),
            "vhs_installed": bool(video_info["vhs_installed"]),
            "missing_files": list(video_info.get("a14b_missing_i2v") or []),  # type: ignore[arg-type]
            "supports_t2v": a14b_t2v_native or a14b_t2v_via_keyframe,
            "supports_i2v": a14b_i2v_ok,
            "t2v_via_keyframe": a14b_t2v_via_keyframe,
        },
    ]
    return {
        "profiles": [p.model_dump() for p in list_profiles()],
        "quality_presets": [q.model_dump() for q in list_quality_presets()],
        "image_engines": image_engines,
        "video_engines": video_engines,
        "video_presets": [v.model_dump() for v in list_video_presets("wan22_ti2v_5b")],
        "video_presets_by_engine": {
            "wan22_ti2v_5b": [v.model_dump() for v in list_video_presets("wan22_ti2v_5b")],
            "wan22_a14b_cine": [v.model_dump() for v in list_video_presets("wan22_a14b_cine")],
        },
        "detailer": container.settings.detect_local_detailer_models(),
        "accelerators": {
            "sage_attention": bool(video_info.get("sage_attention_available")),
            **fast_loras,
        },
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


@router.post("/outputs/open-folder")
async def open_outputs_root_folder(container: ContainerDep) -> dict[str, Any]:
    """Open the organized `data/outputs/` root folder directly in Windows File Explorer."""
    container.settings.ensure_data_dirs()
    return open_path_in_file_manager(
        data_dir=container.settings.data_path,
        target_path=container.settings.outputs_dir,
        select_file=False,
    )


@router.post("/outputs/organize")
async def organize_outputs_folder(container: ContainerDep) -> dict[str, Any]:
    """Organize any legacy flat files in `data/outputs/` into `YYYY-MM-DD/<categoria>/` folders."""
    container.settings.ensure_data_dirs()
    result = reorganize_legacy_flat_outputs(container.db, container.settings.data_path)
    return {**result, "outputs_dir": str(container.settings.outputs_dir.resolve())}


@router.get("/doctor")
async def get_environment_doctor(container: ContainerDep) -> dict[str, Any]:
    """Community first-run diagnostic checking GPU/RAM, FFmpeg, LLM brains, ComfyUI, TTS, and Ditto."""
    return await asyncio.to_thread(run_environment_doctor, container.settings, check_services=True)
