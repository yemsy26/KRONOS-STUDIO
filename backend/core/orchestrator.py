"""End-to-end generation orchestrator: VRAM guardrails -> LLM/VLM plan -> ComfyUI -> SQLite persistence."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import io
import secrets
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.config import Settings, get_settings
from backend.core.profiles import get_sdxl_recipe
from backend.core.vram_manager import InsufficientMemoryError, VRAMManager
from backend.db.repository import KronosRepository
from backend.image_engine.base import (
    BaseMediaEngine,
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
)
from backend.image_engine.comfyui_client import ComfyUIClient
from backend.image_engine.mask_utils import temporary_auto_mask
from backend.image_engine.video_qc import (
    VideoQCMetrics,
    VideoVLMAudit,
    analyze_video_quality,
    audit_video_filmstrip_with_vlm,
)
from backend.image_engine.video_utils import (
    apply_cinematic_video_finish,
    extract_last_frame,
    stitch_video_clips,
)
from backend.llm.agent_guard import (
    AUTO_PROFILE_ID,
    analyze_prompt_intent,
    resolve_auto_profile,
    resolve_autonomous_route,
    resolve_recognizable_concept_hints,
)
from backend.llm.base import (
    BaseLLMClient,
    ImageEngineId,
    LLMError,
    ModalityId,
    PromptPlan,
    PromptTranslationError,
    VideoEngineId,
)
from backend.llm.lmstudio_client import LMStudioClient
from backend.llm.ollama_client import OllamaClient
from backend.llm.prompt_translator import (
    PromptTranslator,
    detect_framing_intent,
    detect_video_aspect,
)

FOLLOWUP_PREFIXES = (
    "ahora",
    "cambia",
    "cámbia",
    "ponle",
    "quítale",
    "quitale",
    "hazlo",
    "hazla",
    "haz que",
    "mejora",
    "corrige",
    "arregla",
    "más ",
    "mas ",
    "menos ",
    "pero ",
    "agrega",
    "añade",
    "anade",
    "sin ",
    "le falta",
    "repítelo",
    "repitelo",
    "intenta de nuevo",
    "otra versión",
    "otra version",
    "same ",
    "now ",
    "change ",
    "make it",
    "fix ",
)
FOLLOWUP_REFERENCES = (
    "el mismo",
    "la misma",
    "esta imagen",
    "la imagen anterior",
    "la anterior",
    "ese fondo",
    "esa escena",
    "ese personaje",
    "su ropa",
    "su cara",
    "sus manos",
    "previous image",
    "same scene",
)


def is_followup_refinement(user_prompt: str) -> bool:
    """Return True only when a T2I prompt explicitly refines or continues a prior turn."""
    lowered = user_prompt.strip().lower()
    if any(lowered.startswith(prefix) for prefix in FOLLOWUP_PREFIXES):
        return True
    return any(ref in lowered for ref in FOLLOWUP_REFERENCES)


class OrchestrationResult(BaseModel):
    """Hydrated end-to-end output returned upon generation completion."""

    generation: dict[str, Any]
    user_message: dict[str, Any]
    assistant_message: dict[str, Any]
    input_asset: dict[str, Any] | None = None
    output_asset: dict[str, Any] | None = None
    total_duration_ms: int


async def _emit(callback: ProgressCallback | None, event: PipelineProgressEvent) -> None:
    if callback is None:
        return
    res = callback(event)
    if inspect.isawaitable(res):
        await res


class KronosOrchestrator:
    """Coordinates chats, uploads, memory barriers, LLM prompt planning, and ComfyUI execution."""

    def __init__(
        self,
        *,
        repository: KronosRepository,
        settings: Settings | None = None,
        vram_manager: VRAMManager | None = None,
        lmstudio_client: BaseLLMClient | None = None,
        ollama_client: BaseLLMClient | None = None,
        prompt_translator: PromptTranslator | None = None,
        image_engine: BaseMediaEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repository
        self.vram = vram_manager or VRAMManager(self.settings)
        self.lmstudio: BaseLLMClient = lmstudio_client or LMStudioClient(self.settings)
        self.ollama: BaseLLMClient = ollama_client or OllamaClient(self.settings)
        self.translator = prompt_translator or PromptTranslator()
        self.image_engine: BaseMediaEngine = image_engine or ComfyUIClient(self.settings)

        self._active_generation_id: str | None = None
        self._cancel_requested_for: set[str] = set()

    @property
    def active_generation_id(self) -> str | None:
        return self._active_generation_id

    def get_llm_client(self, provider: Literal["lmstudio", "ollama"]) -> BaseLLMClient:
        return self.lmstudio if provider == "lmstudio" else self.ollama

    def register_upload(
        self,
        *,
        chat_id: str,
        content_bytes: bytes,
        original_filename: str,
        role: Literal["upload", "mask"] = "upload",
    ) -> dict[str, Any]:
        """Validate and persist an uploaded image or mask inside `data/uploads/` and SQLite `assets`."""
        if not self.repo.get_chat(chat_id):
            raise ValueError(f"Chat '{chat_id}' not found.")
        if not content_bytes:
            raise ValueError("Uploaded image file is empty.")

        try:
            with Image.open(io.BytesIO(content_bytes)) as img:
                img.verify()
            with Image.open(io.BytesIO(content_bytes)) as img:
                width, height = img.size
                fmt = (img.format or "PNG").upper()
        except (UnidentifiedImageError, OSError) as exc:
            raise ValueError(f"Invalid image file '{original_filename}': {exc}") from exc

        ext_map = {"JPEG": (".jpg", "image/jpeg"), "PNG": (".png", "image/png"), "WEBP": (".webp", "image/webp")}
        ext, mime_type = ext_map.get(fmt, (".png", "image/png"))

        self.settings.ensure_data_dirs()
        asset_id = uuid.uuid4().hex
        dest_path = self.settings.uploads_dir / f"{asset_id}{ext}"
        dest_path.write_bytes(content_bytes)
        sha256 = hashlib.sha256(content_bytes).hexdigest()

        return self.repo.create_asset(
            asset_id=asset_id,
            chat_id=chat_id,
            role=role,
            asset_type="image",
            file_path=f"uploads/{dest_path.name}",
            original_filename=original_filename,
            mime_type=mime_type,
            width=width,
            height=height,
            size_bytes=len(content_bytes),
            sha256=sha256,
        )

    def resolve_asset_path(self, asset: dict[str, Any]) -> Path:
        return self.settings.data_path / str(asset["file_path"])

    async def cancel_generation(self, generation_id: str | None = None) -> bool:
        """Mark an active generation as cancelled and interrupt ComfyUI if running."""
        target = generation_id or self._active_generation_id
        if not target:
            return False
        self._cancel_requested_for.add(target)
        if self._active_generation_id == target:
            await self.image_engine.interrupt()
            return True
        return False

    def _check_cancelled(self, generation_id: str) -> None:
        if generation_id in self._cancel_requested_for:
            raise MediaGenerationCancelledError(f"Generation {generation_id} cancelled by user.")

    def _select_keyframe_engine(
        self,
        *,
        user_prompt: str,
        requested_profile: str,
        preferred_image_engine: ImageEngineId,
        preferred_checkpoint: str | None,
    ) -> tuple[ImageEngineId, str, bool, str]:
        """Choose the fastest high-fidelity local image engine for T2V opening keyframe synthesis."""
        kf_profile = (
            resolve_auto_profile(user_prompt, has_input_image=False, has_mask=False)
            if requested_profile in (AUTO_PROFILE_ID, "video_wan22")
            else requested_profile
        )
        intent_kf = analyze_prompt_intent(user_prompt, mode="t2i", has_mask=False)
        sdxl_ckpts = self.settings.list_local_sdxl_checkpoints()
        if intent_kf.wants_nude_or_undress and sdxl_ckpts:
            ckpt = (
                preferred_checkpoint
                if preferred_checkpoint and preferred_checkpoint in sdxl_ckpts
                else sdxl_ckpts[0]
            )
            return ("sdxl_checkpoint", ckpt, False, kf_profile)

        z_image_ready = bool(self.settings.detect_local_z_image_assets().get("available"))
        if z_image_ready:
            return ("z_image_turbo", self.settings.z_image_turbo_unet, False, kf_profile)

        concept_hints = resolve_recognizable_concept_hints(user_prompt)
        fast_loras = self.settings.detect_local_fast_loras()
        flux_ready = (
            self.settings.comfyui_models_root / "unet" / self.settings.flux_kontext_unet
        ).exists()

        # SDXL + DMD2 (6 steps, ~18s) excels on photorealistic/cinematic scenes;
        # FLUX.1 Kontext + Turbo (8 steps, ~56s) excels on anime, recognizable characters & products.
        if (
            sdxl_ckpts
            and fast_loras.get("sdxl_dmd2_available")
            and kf_profile in ("realism", "cinematic")
            and not concept_hints
        ):
            ckpt = (
                preferred_checkpoint
                if preferred_checkpoint and preferred_checkpoint in sdxl_ckpts
                else sdxl_ckpts[0]
            )
            return ("sdxl_checkpoint", ckpt, True, kf_profile)
        if flux_ready:
            return (
                "flux_kontext",
                self.settings.flux_kontext_unet,
                bool(fast_loras.get("flux_turbo_available")),
                kf_profile,
            )
        if sdxl_ckpts:
            ckpt = (
                preferred_checkpoint
                if preferred_checkpoint and preferred_checkpoint in sdxl_ckpts
                else sdxl_ckpts[0]
            )
            return (
                "sdxl_checkpoint",
                ckpt,
                bool(fast_loras.get("sdxl_dmd2_available")),
                kf_profile,
            )
        if preferred_image_engine == "sdxl_checkpoint":
            return (
                "sdxl_checkpoint",
                preferred_checkpoint or self.settings.sdxl_default_checkpoint,
                bool(fast_loras.get("sdxl_dmd2_available")),
                kf_profile,
            )
        return (
            "flux_kontext",
            self.settings.flux_kontext_unet,
            bool(fast_loras.get("flux_turbo_available")),
            kf_profile,
        )

    async def run_generation(
        self,
        *,
        chat_id: str,
        user_prompt: str,
        brain_provider: Literal["lmstudio", "ollama"] | None = None,
        brain_model: str | None = None,
        profile_id: str | None = None,
        modality: ModalityId = "image",
        image_engine: ImageEngineId = "flux_kontext",
        video_engine: VideoEngineId = "wan22_ti2v_5b",
        checkpoint_name: str | None = None,
        input_asset_id: str | None = None,
        mask_asset_id: str | None = None,
        param_overrides: dict[str, Any] | None = None,
        quality_preset: str | None = None,
        auto_route: bool = False,
        lock_modality: bool = False,
        progress_callback: ProgressCallback | None = None,
    ) -> OrchestrationResult:
        """Execute full mutually-exclusive pipeline with stage-by-stage timing & DB logging."""
        chat = self.repo.get_chat(chat_id)
        if not chat:
            raise ValueError(f"Chat '{chat_id}' not found.")

        input_asset: dict[str, Any] | None = None
        input_image_path: Path | None = None
        source_scene_prompt: str | None = None
        origin_gen: dict[str, Any] | None = None
        input_is_video = False
        if input_asset_id:
            input_asset = self.repo.get_asset(input_asset_id)
            if not input_asset or input_asset["chat_id"] != chat_id:
                raise ValueError(f"Input asset '{input_asset_id}' not found in chat '{chat_id}'.")
            input_image_path = self.resolve_asset_path(input_asset)
            if not input_image_path.exists():
                raise FileNotFoundError(f"Asset file missing on disk: {input_image_path}")
            lineage = self.repo.get_asset_scene_lineage(input_asset_id)
            origin_gen = lineage["origin_generation"]
            if lineage["combined_scene_prompt"]:
                source_scene_prompt = str(lineage["combined_scene_prompt"])
            input_is_video = input_asset.get("asset_type") == "video"

        effective_overrides: dict[str, Any] = dict(param_overrides or {})
        auto_route_reason = ""
        fallback_brain_model: str | None = None
        if auto_route:
            async def _safe_list_models(client: BaseLLMClient) -> list[dict[str, object]]:
                try:
                    return [m.model_dump() for m in await client.list_models()]
                except (LLMError, OSError, TimeoutError, ValueError):
                    return []

            ollama_models, lms_models = await asyncio.gather(
                _safe_list_models(self.ollama),
                _safe_list_models(self.lmstudio),
            )
            video_assets_probe = self.settings.detect_local_video_assets()
            fast_loras_probe = self.settings.detect_local_fast_loras()
            z_img_probe = self.settings.detect_local_z_image_assets()
            flux_probe = (
                self.settings.comfyui_models_root / "unet" / self.settings.flux_kontext_unet
            ).exists()
            sdxl_probe = bool(self.settings.list_local_sdxl_checkpoints())

            route = resolve_autonomous_route(
                user_prompt=user_prompt,
                has_input_image=(input_image_path is not None and not input_is_video),
                input_is_video=input_is_video,
                has_mask=(mask_asset_id is not None),
                explicit_video_requested=(lock_modality and modality == "video"),
                ollama_models=ollama_models,
                lmstudio_models=lms_models,
                preferred_ollama_model=self.settings.ollama_default_model,
                z_image_available=bool(z_img_probe.get("available")),
                flux_available=flux_probe,
                sdxl_available=sdxl_probe,
                wan14b_available=bool(video_assets_probe.get("a14b_available")),
                wan5b_available=bool(video_assets_probe.get("available")),
                sdxl_dmd2_available=bool(fast_loras_probe.get("sdxl_dmd2_available")),
                flux_turbo_available=bool(fast_loras_probe.get("flux_turbo_available")),
                quality_preset=quality_preset or "fast",
                default_provider=self.settings.default_brain_provider,
                source_scene_prompt=source_scene_prompt,
            )
            modality = route.modality
            provider = route.brain_provider
            model_id = route.brain_model or (brain_model or chat["brain_model"] or "").strip()
            fallback_brain_model = route.fallback_brain_model
            image_engine = route.image_engine
            video_engine = route.video_engine
            requested_profile = AUTO_PROFILE_ID
            auto_route_reason = route.reason
            if modality == "image":
                effective_overrides["use_fast_lora"] = route.use_fast_lora
                effective_overrides.setdefault("detailer_mode", "auto")
        else:
            provider = brain_provider or chat["brain_provider"]
            model_id = (brain_model or chat["brain_model"] or "").strip()
            requested_profile = profile_id or chat["profile_id"] or self.settings.default_profile_id

        if not model_id:
            if provider == "lmstudio":
                model_id = self.settings.lmstudio_default_model
            else:
                raise ValueError("Debes seleccionar un modelo de Ollama antes de generar.")

        is_continuation = False
        if input_is_video:
            if modality != "video":
                raise ValueError(
                    "Un clip de video solo puede usarse en modo Video (Continuar escena)."
                )
            is_continuation = True

        is_video = modality == "video"
        effective_video_engine: VideoEngineId = video_engine
        auto_keyframe_t2v = False
        if is_video:
            video_assets = self.settings.detect_local_video_assets()
            needs_i2v = input_image_path is not None
            five_b_ready = bool(video_assets.get("available"))
            a14b_i2v_ready = bool(video_assets.get("a14b_i2v_available"))
            a14b_t2v_ready = bool(video_assets.get("a14b_t2v_available"))

            if effective_video_engine == "wan22_a14b_cine":
                if needs_i2v:
                    if not a14b_i2v_ready and five_b_ready:
                        effective_video_engine = "wan22_ti2v_5b"
                elif not a14b_t2v_ready:
                    if a14b_i2v_ready:
                        auto_keyframe_t2v = True
                    elif five_b_ready:
                        effective_video_engine = "wan22_ti2v_5b"
            elif (
                effective_video_engine == "wan22_ti2v_5b"
                and not five_b_ready
                and a14b_i2v_ready
                and isinstance(self.image_engine, ComfyUIClient)
            ):
                # Seamless upgrade in live ComfyUI when compact 5B was removed and Cine 14B I2V is installed
                effective_video_engine = "wan22_a14b_cine"
                if not needs_i2v:
                    auto_keyframe_t2v = True

        effective_image_engine: ImageEngineId = image_engine
        if not is_video and image_engine == "z_image_turbo" and input_image_path is not None:
            # Z-Image-Turbo is T2I-only; seamlessly delegate photo editing / masked inpainting
            if mask_asset_id is not None and self.settings.list_local_sdxl_checkpoints():
                effective_image_engine = "sdxl_checkpoint"
            else:
                effective_image_engine = "flux_kontext"

        # Protect full-body & unrestricted SDXL anatomy: keep real CFG 5.5 instead of DMD2 CFG 1.2
        if not is_video and effective_image_engine == "sdxl_checkpoint" and effective_overrides.get("use_fast_lora") is True:
            _, sdxl_is_full_body = detect_framing_intent(user_prompt)
            sdxl_intent = analyze_prompt_intent(
                user_prompt,
                mode="edit" if input_image_path is not None else "t2i",
                has_mask=(mask_asset_id is not None),
            )
            if sdxl_is_full_body or sdxl_intent.wants_nude_or_undress:
                effective_overrides["use_fast_lora"] = False

        if (
            not is_video
            and effective_overrides.get("use_fast_lora") is True
            and (quality_preset or "fast") == "fast"
            and mask_asset_id is None
        ):
            fast_loras = self.settings.detect_local_fast_loras()
            lora_ready = (
                (effective_image_engine == "sdxl_checkpoint" and fast_loras["sdxl_dmd2_available"])
                or (effective_image_engine == "flux_kontext" and fast_loras["flux_turbo_available"])
            )
            if not lora_ready:
                effective_overrides["use_fast_lora"] = False

        if is_continuation:
            origin_params = (origin_gen or {}).get("params") or {}
            parent_w = (
                (input_asset or {}).get("width")
                or origin_params.get("actual_width")
                or origin_params.get("width")
            )
            parent_h = (
                (input_asset or {}).get("height")
                or origin_params.get("actual_height")
                or origin_params.get("height")
            )
            parent_engine = origin_params.get("video_engine") or "wan22_ti2v_5b"
            parent_fps = (
                origin_params.get("base_fps")
                or origin_params.get("fps")
                or (16 if effective_video_engine == "wan22_a14b_cine" else 24)
            )
            # Wan 2.2 Cine 14B natively generates at 16 fps base (RIFE interpolates to 32 fps);
            # prevent double-multiplying fps when chaining post-RIFE 32 fps clips!
            if effective_video_engine == "wan22_a14b_cine" and int(parent_fps) > 20:
                parent_fps = 16
            effective_overrides.pop("aspect_ratio", None)
            if parent_w and "width" not in effective_overrides:
                effective_overrides["width"] = int(parent_w)
            if parent_h and "height" not in effective_overrides:
                effective_overrides["height"] = int(parent_h)
            if (
                parent_fps
                and "fps" not in effective_overrides
                and parent_engine == effective_video_engine
            ):
                effective_overrides["fps"] = int(parent_fps)

        mask_image_path: Path | None = None
        if mask_asset_id and modality == "image":
            if input_image_path is None:
                raise ValueError("`mask_asset_id` requires an attached `input_asset_id`.")
            mask_asset = self.repo.get_asset(mask_asset_id)
            if not mask_asset or mask_asset["chat_id"] != chat_id:
                raise ValueError(f"Mask asset '{mask_asset_id}' not found in chat '{chat_id}'.")
            mask_image_path = self.resolve_asset_path(mask_asset)
            if not mask_image_path.exists():
                raise FileNotFoundError(f"Mask file missing on disk: {mask_image_path}")
        active_profile = (
            "video_wan22"
            if is_video
            else (
                resolve_auto_profile(
                    user_prompt,
                    has_input_image=(input_image_path is not None),
                    has_mask=(mask_image_path is not None),
                )
                if requested_profile == AUTO_PROFILE_ID
                else requested_profile
            )
        )

        # Keep chat's last used brain/model/profile synced (preserve image profile when running video)
        self.repo.update_chat(
            chat_id,
            brain_provider=provider,
            brain_model=model_id,
            profile_id=chat["profile_id"] if is_video else requested_profile,
        )

        mode: Literal["t2i", "edit", "video"] = (
            "video" if is_video else ("edit" if input_image_path is not None else "t2i")
        )

        # Pass prior chat history only for image edits or explicit follow-up refinements;
        # in I2V video mode rely strictly on `source_scene_prompt` of the attached asset so
        # unrelated earlier turns (e.g. cooking/props) never bleed into the animation prompt.
        include_history = (mode == "edit") or (not is_video and is_followup_refinement(user_prompt))
        prior_messages = (
            [
                {"role": m["role"], "content": m["content"]}
                for m in self.repo.list_messages(chat_id)[-4:]
            ]
            if include_history
            else []
        )

        user_msg = self.repo.add_message(
            chat_id=chat_id,
            role="user",
            content=user_prompt.strip(),
            input_asset_id=input_asset_id,
        )
        if is_video:
            if effective_video_engine == "wan22_a14b_cine":
                resolved_engine_name = "comfyui_wan22_a14b"
                resolved_checkpoint = (
                    self.settings.wan_a14b_i2v_high
                    if (input_image_path is not None or auto_keyframe_t2v)
                    else self.settings.wan_a14b_t2v_high
                )
            else:
                resolved_engine_name = "comfyui_wan22"
                resolved_checkpoint = self.settings.wan_video_unet
        elif effective_image_engine == "z_image_turbo":
            resolved_engine_name = "comfyui_z_image_turbo"
            resolved_checkpoint = self.settings.z_image_turbo_unet
        elif effective_image_engine == "sdxl_checkpoint":
            resolved_engine_name = "comfyui_sdxl"
            available_ckpts = self.settings.list_local_sdxl_checkpoints()
            resolved_checkpoint = (
                checkpoint_name
                or (available_ckpts[0] if available_ckpts else self.settings.sdxl_default_checkpoint)
            )
        else:
            resolved_engine_name = self.image_engine.engine_name
            resolved_checkpoint = self.settings.flux_kontext_unet

        generation = self.repo.create_generation(
            chat_id=chat_id,
            user_message_id=user_msg["id"],
            modality=modality,
            mode=mode,
            brain_provider=provider,
            brain_model=model_id,
            profile_id=active_profile,
            engine_name=resolved_engine_name,
            checkpoint_name=resolved_checkpoint,
            input_asset_id=input_asset_id,
            params={
                **effective_overrides,
                **({"is_continuation": True, "source_video_asset_id": input_asset_id} if is_continuation else {}),
            },
        )
        gen_id = generation["id"]

        pipeline_t0 = time.perf_counter()
        current_stage_id: int | None = None
        current_stage_name: str = ""
        current_stage_t0: float = pipeline_t0

        async def begin_stage(stage_name: str, message: str) -> int:
            nonlocal current_stage_id, current_stage_name, current_stage_t0
            snap = await self.vram.get_snapshot()
            current_stage_name = stage_name
            current_stage_t0 = time.perf_counter()
            row = self.repo.start_stage(
                generation_id=gen_id,
                stage_name=stage_name,
                vram_used_mb=snap.gpu.vram_used_mb,
                ram_used_mb=snap.ram.ram_used_mb,
            )
            current_stage_id = int(row["id"])
            await _emit(
                progress_callback,
                PipelineProgressEvent(
                    generation_id=gen_id,
                    stage=stage_name,
                    status="running",
                    message=message,
                    elapsed_ms=int((time.perf_counter() - pipeline_t0) * 1000),
                    vram_used_mb=snap.gpu.vram_used_mb,
                    vram_free_mb=snap.gpu.vram_free_mb,
                    ram_available_mb=snap.ram.ram_available_mb,
                ),
            )
            return current_stage_id

        async def end_stage(
            stage_id: int,
            stage_name: str,
            message: str,
            *,
            status: Literal["completed", "failed", "skipped"] = "completed",
            details: dict[str, Any] | None = None,
        ) -> None:
            nonlocal current_stage_id
            snap = await self.vram.get_snapshot()
            dur_ms = int((time.perf_counter() - current_stage_t0) * 1000)
            self.repo.finish_stage(
                stage_id,
                status=status,
                duration_ms=dur_ms,
                vram_used_mb=snap.gpu.vram_used_mb,
                ram_used_mb=snap.ram.ram_used_mb,
                details=details,
            )
            current_stage_id = None
            await _emit(
                progress_callback,
                PipelineProgressEvent(
                    generation_id=gen_id,
                    stage=stage_name,
                    status=status,
                    message=message,
                    elapsed_ms=int((time.perf_counter() - pipeline_t0) * 1000),
                    stage_elapsed_ms=dur_ms,
                    vram_used_mb=snap.gpu.vram_used_mb,
                    vram_free_mb=snap.gpu.vram_free_mb,
                    ram_available_mb=snap.ram.ram_available_mb,
                    details=details or {},
                ),
            )

        async with self.vram.gpu_lock:
            self._active_generation_id = gen_id
            self.repo.update_generation(gen_id, status="running")
            temp_last_frame_path: Path | None = None
            effective_input_image_path: Path | None = input_image_path
            keyframe_asset: dict[str, Any] | None = None
            keyframe_plan: PromptPlan | None = None
            keyframe_engine_used: ImageEngineId | None = None
            comfy_booted = False

            async def forward_comfy_progress(ev: PipelineProgressEvent) -> None:
                ev.elapsed_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                await _emit(progress_callback, ev)

            async def release_llm_with_recycle() -> dict[str, Any]:
                try:
                    return await self.vram.prepare_for_comfyui(enforce_thresholds=True)
                except InsufficientMemoryError:
                    if isinstance(self.image_engine, ComfyUIClient):
                        recycled = await self.image_engine.recycle_if_ram_high(ram_used_mb=999_999)
                        if recycled:
                            return await self.vram.prepare_for_comfyui(enforce_thresholds=True)
                    raise

            try:
                llm_client = self.get_llm_client(provider)

                async def translate_with_fallback(**kwargs: Any) -> PromptPlan:
                    nonlocal model_id, auto_route_reason
                    try:
                        return await self.translator.translate(
                            client=llm_client,
                            model_id=model_id,
                            **kwargs,
                        )
                    except PromptTranslationError:
                        if fallback_brain_model and fallback_brain_model != model_id:
                            model_id = fallback_brain_model
                            if auto_route_reason:
                                auto_route_reason = f"{auto_route_reason} (respaldo → {fallback_brain_model})"
                            return await self.translator.translate(
                                client=llm_client,
                                model_id=fallback_brain_model,
                                **kwargs,
                            )
                        raise

                # ── Stage 1: Prepare memory for LLM ───────────────────────
                self._check_cancelled(gen_id)
                st1 = await begin_stage(
                    "vram_prepare",
                    auto_route_reason or "Preparando memoria VRAM/RAM para el cerebro LLM...",
                )
                prep_llm = await self.vram.prepare_for_llm(provider)
                await end_stage(
                    st1,
                    "vram_prepare",
                    auto_route_reason or "Memoria lista para inferencia LLM.",
                    details={
                        "owner": prep_llm["owner"],
                        **({"auto_route_reason": auto_route_reason} if auto_route_reason else {}),
                    },
                )

                # ── Optional Stage 2a–5a: Auto Keyframe T2V -> Cine 14B I2V ─
                if auto_keyframe_t2v:
                    self._check_cancelled(gen_id)
                    kf_engine, kf_ckpt, kf_fast_lora, kf_profile = self._select_keyframe_engine(
                        user_prompt=user_prompt,
                        requested_profile=requested_profile,
                        preferred_image_engine=image_engine,
                        preferred_checkpoint=checkpoint_name,
                    )
                    keyframe_engine_used = kf_engine
                    kf_aspect_kind = detect_video_aspect(
                        user_prompt,
                        override_aspect=str(effective_overrides.get("aspect_ratio") or "") or None,
                    )
                    kf_aspect_ratio = {"portrait": "9:16", "square": "1:1"}.get(
                        kf_aspect_kind, "16:9"
                    )
                    kf_label = (
                        "Z-Image-Turbo (8p)"
                        if kf_engine == "z_image_turbo"
                        else ("SDXL DMD2 (6p)" if kf_engine == "sdxl_checkpoint" else "FLUX Turbo (8p)")
                    )

                    st_kfp = await begin_stage(
                        "keyframe_plan",
                        f"Planificando fotograma clave ({kf_aspect_ratio} · {kf_label}) con {provider} ({model_id})...",
                    )
                    kf_overrides: dict[str, Any] = {
                        "aspect_ratio": kf_aspect_ratio,
                        "use_fast_lora": kf_fast_lora,
                        "detailer_mode": "off",
                    }
                    if effective_overrides.get("seed"):
                        kf_overrides["seed"] = effective_overrides["seed"]
                    keyframe_plan = await translate_with_fallback(
                        user_prompt=user_prompt,
                        profile_id=kf_profile,
                        modality="image",
                        image_engine=kf_engine,
                        checkpoint_name=kf_ckpt,
                        quality_preset="fast",
                        param_overrides=kf_overrides,
                        context_length=self.settings.lmstudio_context_length,
                    )
                    await end_stage(
                        st_kfp,
                        "keyframe_plan",
                        f"Fotograma clave planificado ({keyframe_plan.params.width}x{keyframe_plan.params.height} · {kf_label}).",
                        details={
                            "keyframe_engine": kf_engine,
                            "keyframe_profile": keyframe_plan.profile_id,
                            "aspect_ratio": kf_aspect_ratio,
                            "use_fast_lora": keyframe_plan.params.use_fast_lora,
                        },
                    )

                    self._check_cancelled(gen_id)
                    st_kf_rel = await begin_stage(
                        "vram_release_llm",
                        "Liberando LLM antes de renderizar el fotograma clave...",
                    )
                    kf_prep = await release_llm_with_recycle()
                    kf_snap = kf_prep["snapshot"]
                    await end_stage(
                        st_kf_rel,
                        "vram_release_llm",
                        f"VRAM libre para fotograma clave ({kf_snap['gpu']['vram_free_mb']} MiB).",
                        details={
                            "vram_free_mb": kf_snap["gpu"]["vram_free_mb"],
                            "ram_available_mb": kf_snap["ram"]["ram_available_mb"],
                        },
                    )

                    self._check_cancelled(gen_id)
                    st4 = await begin_stage("comfy_boot", "Verificando motor ComfyUI (--lowvram)...")
                    boot_info = await self.image_engine.ensure_running()
                    comfy_booted = True
                    await end_stage(
                        st4,
                        "comfy_boot",
                        "ComfyUI iniciado." if boot_info.get("started") else "ComfyUI activo y listo.",
                        details=boot_info,
                    )

                    self._check_cancelled(gen_id)
                    st_kf_exec = await begin_stage(
                        "keyframe_execute",
                        f"Generando fotograma clave inicial ({kf_label}) para Wan 2.2 Cine 14B...",
                    )
                    self.settings.ensure_data_dirs()
                    kf_exec = await self.image_engine.execute(
                        plan=keyframe_plan,
                        generation_id=f"{gen_id}_kf",
                        output_dir=self.settings.outputs_dir,
                        progress_callback=forward_comfy_progress,
                    )
                    keyframe_asset = self.repo.create_asset(
                        chat_id=chat_id,
                        role="reference",
                        asset_type="image",
                        file_path=kf_exec.relative_path,
                        original_filename=kf_exec.output_path.name,
                        mime_type=kf_exec.mime_type,
                        width=kf_exec.width,
                        height=kf_exec.height,
                        size_bytes=kf_exec.size_bytes,
                        sha256=kf_exec.sha256,
                    )
                    effective_input_image_path = kf_exec.output_path
                    source_scene_prompt = keyframe_plan.positive_prompt
                    # Purge SDXL/FLUX completely from VRAM+RAM before VLM inspection + Wan 14B
                    await self.vram.release_comfyui(free_memory=True)
                    await end_stage(
                        st_kf_exec,
                        "keyframe_execute",
                        f"Fotograma clave generado ({kf_exec.width}x{kf_exec.height}); liberando memoria para Wan 2.2 Cine 14B.",
                        details={
                            "keyframe_asset_id": keyframe_asset["id"],
                            "keyframe_engine": kf_engine,
                            "width": kf_exec.width,
                            "height": kf_exec.height,
                        },
                    )

                    # Re-prepare VRAM for VLM motion planning grounded on the freshly generated keyframe
                    self._check_cancelled(gen_id)
                    await self.vram.prepare_for_llm(provider)

                # ── Stage 2: Translate prompt with LLM / VLM ──────────────
                self._check_cancelled(gen_id)
                st2 = await begin_stage(
                    "llm_plan",
                    (
                        f"Extrayendo último cuadro del clip y planificando continuación con {provider} ({model_id})..."
                        if is_continuation
                        else (
                            f"Analizando fotograma clave y planificando movimiento Cine 14B con {provider} ({model_id})..."
                            if auto_keyframe_t2v
                            else f"Analizando solicitud con {provider} ({model_id})..."
                        )
                    ),
                )
                if is_continuation and input_image_path is not None:
                    temp_last_frame_path = await asyncio.to_thread(
                        extract_last_frame,
                        input_image_path,
                        temp_dir=self.settings.temp_dir,
                    )
                    effective_input_image_path = temp_last_frame_path
                    if "width" not in effective_overrides or "height" not in effective_overrides:
                        with Image.open(temp_last_frame_path) as extracted_img:
                            ext_w, ext_h = extracted_img.size
                        effective_overrides.setdefault("width", ext_w)
                        effective_overrides.setdefault("height", ext_h)

                plan = await translate_with_fallback(
                    user_prompt=user_prompt,
                    profile_id=requested_profile,
                    modality=modality,
                    image_engine=effective_image_engine,
                    video_engine=effective_video_engine,
                    checkpoint_name=resolved_checkpoint,
                    input_image_path=effective_input_image_path,
                    is_continuation=is_continuation,
                    has_mask=(mask_image_path is not None),
                    source_scene_prompt=source_scene_prompt,
                    chat_history=prior_messages,
                    param_overrides=effective_overrides,
                    quality_preset=quality_preset,
                    context_length=self.settings.lmstudio_context_length,
                )
                # Upgrade unmasked localized edits cleanly to surgical SDXL Masked Inpainting
                # whenever the VLM returned verified bounding boxes and an SDXL checkpoint is installed.
                used_auto_mask = False
                if (
                    not is_video
                    and plan.mode == "edit"
                    and mask_image_path is None
                    and plan.auto_mask_boxes
                    and effective_input_image_path is not None
                    and self.settings.list_local_sdxl_checkpoints()
                ):
                    used_auto_mask = True
                    sdxl_ckpts = self.settings.list_local_sdxl_checkpoints()
                    target_sdxl_ckpt = (
                        resolved_checkpoint
                        if effective_image_engine == "sdxl_checkpoint" and resolved_checkpoint
                        else (
                            self.settings.sdxl_default_checkpoint
                            if self.settings.sdxl_default_checkpoint in sdxl_ckpts
                            else sdxl_ckpts[0]
                        )
                    )
                    if plan.image_engine != "sdxl_checkpoint":
                        sdxl_recipe = get_sdxl_recipe(quality_preset, use_fast_lora=False)
                        plan.image_engine = "sdxl_checkpoint"
                        plan.checkpoint_name = target_sdxl_ckpt
                        plan.params.steps = int(effective_overrides.get("steps") or sdxl_recipe.steps)
                        plan.params.guidance = float(
                            effective_overrides.get("guidance") or sdxl_recipe.cfg
                        )
                        plan.params.sampler_name = str(
                            effective_overrides.get("sampler_name") or sdxl_recipe.sampler_name
                        )
                        plan.params.scheduler = str(
                            effective_overrides.get("scheduler") or sdxl_recipe.scheduler
                        )
                        plan.params.pag_scale = float(
                            effective_overrides.get("pag_scale", sdxl_recipe.pag_scale)
                        )
                        plan.params.use_fast_lora = False
                        plan.params.hires_polish = False
                    effective_image_engine = "sdxl_checkpoint"
                    resolved_checkpoint = target_sdxl_ckpt

                initial_params = plan.params.model_dump()
                initial_params["modality"] = modality
                if used_auto_mask:
                    initial_params["masked_inpaint"] = True
                    initial_params["auto_masked"] = True
                    initial_params["auto_mask_boxes"] = plan.auto_mask_boxes
                    if plan.auto_mask_label:
                        initial_params["auto_mask_label"] = plan.auto_mask_label
                if plan.video_mode:
                    initial_params["video_mode"] = (
                        "t2v_keyframe" if auto_keyframe_t2v else plan.video_mode
                    )
                if auto_keyframe_t2v and keyframe_asset is not None:
                    initial_params["auto_keyframe_t2v"] = True
                    initial_params["keyframe_asset_id"] = keyframe_asset["id"]
                    if keyframe_engine_used:
                        initial_params["keyframe_engine"] = keyframe_engine_used
                    if keyframe_plan is not None:
                        initial_params["keyframe_prompt"] = keyframe_plan.positive_prompt
                if is_continuation:
                    initial_params["is_continuation"] = True
                    initial_params["source_video_asset_id"] = input_asset_id
                if plan.interpreted_spanish:
                    initial_params["interpreted_spanish"] = plan.interpreted_spanish
                if plan.scene_context:
                    initial_params["scene_context"] = plan.scene_context
                initial_params["detailer_auto"] = plan.detailer_auto
                if plan.anatomy_guards:
                    initial_params["anatomy_guards"] = plan.anatomy_guards
                if plan.auto_detailer_reason:
                    initial_params["auto_detailer_reason"] = plan.auto_detailer_reason
                self.repo.update_generation(
                    gen_id,
                    profile_id=plan.profile_id,
                    positive_prompt=plan.positive_prompt,
                    negative_prompt=plan.negative_prompt,
                    edit_instruction=plan.edit_instruction,
                    llm_reasoning=plan.reasoning,
                    params=initial_params,
                )
                await end_stage(
                    st2,
                    "llm_plan",
                    (
                        (
                            "Prompt de continuación optimizado desde el último cuadro (Wan 2.2 I2V)."
                            if is_continuation
                            else (
                                "Movimiento Cine 14B planificado sobre el fotograma clave generado."
                                if auto_keyframe_t2v
                                else f"Prompt temporal optimizado para Wan 2.2 ({(plan.video_mode or 't2v').upper()})."
                            )
                        )
                        if is_video
                        else (
                            "Prompt optimizado para Z-Image-Turbo (Qwen3-4B · 8p)."
                            if effective_image_engine == "z_image_turbo"
                            else (
                                "Prompt optimizado para SDXL."
                                if effective_image_engine == "sdxl_checkpoint"
                                else "Prompt optimizado para FLUX.1 Kontext Dev."
                            )
                        )
                    ),
                    details={
                        "modality": modality,
                        "video_mode": "t2v_keyframe" if auto_keyframe_t2v else plan.video_mode,
                        "auto_keyframe_t2v": auto_keyframe_t2v,
                        "is_continuation": is_continuation,
                        "used_vision": plan.used_vision,
                        "context_length": plan.context_length,
                        "seed": plan.params.seed,
                        "interpreted_spanish": plan.interpreted_spanish,
                        "detailer_auto": plan.detailer_auto,
                        "detailer_mode": plan.params.detailer_mode,
                        "anatomy_guards": plan.anatomy_guards,
                    },
                )

                # ── Stage 3: Strict VRAM/RAM Release Barrier ──────────────
                self._check_cancelled(gen_id)
                st3 = await begin_stage(
                    "vram_release_llm",
                    "Liberando modelo LLM de VRAM/RAM antes de ComfyUI...",
                )
                comfy_prep = await release_llm_with_recycle()
                snap_after_llm = comfy_prep["snapshot"]
                await end_stage(
                    st3,
                    "vram_release_llm",
                    (
                        f"Memoria liberada ({snap_after_llm['gpu']['vram_free_mb']} MiB VRAM / "
                        f"{snap_after_llm['ram']['ram_available_mb']} MiB RAM disponibles)."
                    ),
                    details={
                        "vram_free_mb": snap_after_llm["gpu"]["vram_free_mb"],
                        "ram_available_mb": snap_after_llm["ram"]["ram_available_mb"],
                    },
                )

                # ── Stage 4: Ensure ComfyUI is running ────────────────────
                self._check_cancelled(gen_id)
                if not comfy_booted:
                    st4 = await begin_stage("comfy_boot", "Verificando motor ComfyUI (--lowvram)...")
                    boot_info = await self.image_engine.ensure_running()
                    await end_stage(
                        st4,
                        "comfy_boot",
                        "ComfyUI iniciado." if boot_info.get("started") else "ComfyUI activo y listo.",
                        details=boot_info,
                    )
                else:
                    await self.image_engine.ensure_running()

                # ── Stage 5: Execute ComfyUI Workflow ─────────────────────
                self._check_cancelled(gen_id)
                video_title = (
                    "Wan 2.2 Cine 14B (LightX2V 4p)"
                    if effective_video_engine == "wan22_a14b_cine"
                    else "Wan 2.2 TI2V 5B"
                )
                st5 = await begin_stage(
                    "comfy_execute",
                    (
                        (
                            f"Animando fotograma clave con {video_title} en ComfyUI..."
                            if auto_keyframe_t2v
                            else f"Ejecutando {video_title} ({(plan.video_mode or 't2v').upper()}) en ComfyUI..."
                        )
                        if is_video
                        else (
                            f"Inpainting quirúrgico automático ({plan.auto_mask_label or 'región'}) en SDXL 1024 px..."
                            if used_auto_mask
                            else (
                                "Ejecutando Z-Image-Turbo (6B · 8p) en ComfyUI..."
                                if effective_image_engine == "z_image_turbo"
                                else (
                                    f"Ejecutando SDXL ({resolved_checkpoint}) en ComfyUI..."
                                    if effective_image_engine == "sdxl_checkpoint"
                                    else "Ejecutando FLUX.1 Kontext Dev en ComfyUI..."
                                )
                            )
                        )
                    ),
                )

                self.settings.ensure_data_dirs()
                with contextlib.ExitStack() as mask_stack:
                    effective_mask_path = mask_image_path
                    if used_auto_mask and effective_input_image_path is not None:
                        with Image.open(effective_input_image_path) as src_img_meta:
                            src_size = src_img_meta.size
                        effective_mask_path = mask_stack.enter_context(
                            temporary_auto_mask(
                                plan.auto_mask_boxes,
                                image_size=src_size,
                                temp_dir=self.settings.temp_dir,
                            )
                        )
                    exec_result = await self.image_engine.execute(
                        plan=plan,
                        generation_id=gen_id,
                        output_dir=self.settings.outputs_dir,
                        input_image_path=effective_input_image_path,
                        mask_image_path=effective_mask_path,
                        progress_callback=forward_comfy_progress,
                    )

                # ── Stage 5b: Video Realism QC Gate + Self-Correction Retry + Cinematic Finish ─
                qc_metrics = VideoQCMetrics()
                vlm_audit = VideoVLMAudit()
                qc_retried = False
                cinematic_finish_applied = False
                comfy_already_released = False

                if is_video and exec_result.output_path.exists():
                    qc_metrics = await asyncio.to_thread(
                        analyze_video_quality,
                        exec_result.output_path,
                        temp_dir=self.settings.temp_dir,
                    )
                    if qc_metrics.analyzed:
                        need_retry = not qc_metrics.passed_numeric
                        retry_reason = (
                            "clip casi congelado"
                            if qc_metrics.is_frozen
                            else ("caos temporal detectado" if qc_metrics.is_chaotic else "")
                        )
                        retry_adjustment = (
                            "vivid energetic continuous natural motion at real-time speed"
                            if qc_metrics.is_frozen
                            else "stable anatomically coherent motion with smooth controlled pacing"
                        )

                        # When numeric motion looks alive and a vision brain is active, inspect a
                        # 3-frame [START|MID|END] filmstrip to catch ignored actions or severe melts.
                        if (not need_retry) and plan.used_vision:
                            st_qc = await begin_stage(
                                "video_qc",
                                "Auditando fidelidad de movimiento y anatomía del clip (Guardián VLM)...",
                            )
                            await self.vram.release_comfyui(free_memory=True)
                            comfy_already_released = True
                            await self.vram.prepare_for_llm(provider)
                            try:
                                vlm_audit = await audit_video_filmstrip_with_vlm(
                                    client=llm_client,
                                    model_id=model_id,
                                    video_path=exec_result.output_path,
                                    user_prompt=plan.interpreted_spanish or user_prompt,
                                    positive_prompt=plan.positive_prompt,
                                    temp_dir=self.settings.temp_dir,
                                    context_length=self.settings.lmstudio_context_length,
                                )
                            finally:
                                await llm_client.unload_all()
                            if vlm_audit.audited and not vlm_audit.passed:
                                need_retry = True
                                retry_reason = vlm_audit.issue or "acción no ejecutada o deformación severa"
                                if vlm_audit.prompt_adjustment:
                                    retry_adjustment = vlm_audit.prompt_adjustment
                            await end_stage(
                                st_qc,
                                "video_qc",
                                (
                                    f"QC aprobado ({qc_metrics.summary})."
                                    if not need_retry
                                    else f"Guardián QC detectó '{retry_reason}' → reintentando automáticamente."
                                ),
                                details={
                                    "motion_score": qc_metrics.motion_score,
                                    "color_drift": qc_metrics.color_drift,
                                    "vlm_passed": vlm_audit.passed,
                                    "vlm_issue": vlm_audit.issue,
                                },
                            )

                        if need_retry:
                            self._check_cancelled(gen_id)
                            qc_retried = True
                            st_retry = await begin_stage(
                                "video_qc_retry",
                                f"Reintentando clip automáticamente ({retry_reason or 'refuerzo QC'})...",
                            )
                            retry_plan = plan.model_copy(deep=True)
                            retry_plan.params.seed = secrets.randbelow(9_007_199_254_740_990) + 1
                            if retry_adjustment and retry_adjustment.lower() not in retry_plan.positive_prompt.lower():
                                retry_plan.positive_prompt = (
                                    f"{retry_adjustment.rstrip('.')}, {retry_plan.positive_prompt}"
                                )
                            await self.vram.prepare_for_comfyui(enforce_thresholds=True)
                            comfy_already_released = False
                            retry_exec = await self.image_engine.execute(
                                plan=retry_plan,
                                generation_id=f"{gen_id}_r1",
                                output_dir=self.settings.outputs_dir,
                                input_image_path=effective_input_image_path,
                                mask_image_path=None,
                                progress_callback=forward_comfy_progress,
                            )
                            retry_qc = await asyncio.to_thread(
                                analyze_video_quality,
                                retry_exec.output_path,
                                temp_dir=self.settings.temp_dir,
                            )
                            keep_retry = (
                                (vlm_audit.audited and not vlm_audit.passed and retry_qc.passed_numeric)
                                or (retry_qc.passed_numeric and not qc_metrics.passed_numeric)
                                or (retry_qc.motion_score > qc_metrics.motion_score and not retry_qc.is_chaotic)
                            )
                            if keep_retry:
                                old_path = exec_result.output_path
                                retry_exec.output_path.replace(old_path)
                                retry_exec.output_path = old_path
                                retry_exec.relative_path = f"outputs/{old_path.name}"
                                exec_result = retry_exec
                                qc_metrics = retry_qc
                                plan = retry_plan
                                self.repo.update_generation(
                                    gen_id,
                                    positive_prompt=plan.positive_prompt,
                                )
                            else:
                                retry_exec.output_path.unlink(missing_ok=True)
                            await end_stage(
                                st_retry,
                                "video_qc_retry",
                                f"Reintento QC completado ({qc_metrics.summary}).",
                                details={
                                    "kept_retry": keep_retry,
                                    "motion_score": qc_metrics.motion_score,
                                    "color_drift": qc_metrics.color_drift,
                                },
                            )

                        # Subtle photographic film grain + luma micro-detail finish (removes plastic AI sheen)
                        cinematic_finish_applied = await asyncio.to_thread(
                            apply_cinematic_video_finish,
                            exec_result.output_path,
                        )
                        if cinematic_finish_applied:
                            finished_bytes = exec_result.output_path.read_bytes()
                            exec_result.size_bytes = len(finished_bytes)
                            exec_result.sha256 = hashlib.sha256(finished_bytes).hexdigest()

                output_asset = self.repo.create_asset(
                    chat_id=chat_id,
                    role="output",
                    asset_type=exec_result.modality,
                    file_path=exec_result.relative_path,
                    original_filename=exec_result.output_path.name,
                    mime_type=exec_result.mime_type,
                    width=exec_result.width,
                    height=exec_result.height,
                    duration_ms=exec_result.duration_ms_media,
                    size_bytes=exec_result.size_bytes,
                    sha256=exec_result.sha256,
                )
                await end_stage(
                    st5,
                    "comfy_execute",
                    (
                        f"Video generado ({exec_result.width}x{exec_result.height} · "
                        f"{exec_result.frame_count or plan.params.frames}f @ {exec_result.fps or plan.params.fps}fps)."
                        if is_video
                        else f"Imagen generada ({exec_result.width}x{exec_result.height})."
                    ),
                    details={
                        "prompt_id": exec_result.prompt_id,
                        "width": exec_result.width,
                        "height": exec_result.height,
                        "size_bytes": exec_result.size_bytes,
                        "duration_ms_media": exec_result.duration_ms_media,
                        "fps": exec_result.fps,
                        "frame_count": exec_result.frame_count,
                    },
                )

                # ── Stage 6: Post-generation Smart VRAM/RAM Cleanup ───────
                st6 = await begin_stage(
                    "post_cleanup",
                    (
                        "Liberando VRAM y caché RAM de Wan 2.2 tras finalizar video..."
                        if is_video
                        else "Liberando VRAM de ComfyUI tras finalizar..."
                    ),
                )
                if self.settings.comfyui_free_after_generation:
                    # Always purge RAM cache after video (~9-20 GB Wan2.2 + UMT5 + VAE) or LM Studio
                    purge_ram = (provider == "lmstudio") or is_video
                    if comfy_already_released:
                        snap_now = await self.vram.get_snapshot()
                        clean_details: dict[str, Any] = {"already_released_before_qc": True}
                        ram_after_mb = snap_now.ram.ram_used_mb
                    else:
                        clean_res = await self.vram.release_comfyui(free_memory=purge_ram)
                        clean_details = dict(clean_res.details)
                        ram_after_mb = clean_res.after.ram.ram_used_mb
                    recycled_ram = False
                    if is_video and isinstance(self.image_engine, ComfyUIClient):
                        recycled_ram = await self.image_engine.recycle_if_ram_high(
                            ram_used_mb=ram_after_mb
                        )
                    cleanup_details = {**clean_details, "comfyui_recycled": recycled_ram}
                    await end_stage(
                        st6,
                        "post_cleanup",
                        (
                            "VRAM y RAM liberadas (proceso ComfyUI reciclado para evitar fuga de RAM)."
                            if recycled_ram
                            else (
                                "VRAM y RAM de ComfyUI liberadas correctamente."
                                if purge_ram
                                else "VRAM de GPU liberada correctamente."
                            )
                        ),
                        details=cleanup_details,
                    )
                else:
                    await end_stage(
                        st6,
                        "post_cleanup",
                        "Limpieza automática desactivada por configuración.",
                        status="skipped",
                    )

                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                assistant_msg = self.repo.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=plan.assistant_reply,
                )
                final_params = plan.params.model_dump()
                final_params["modality"] = modality
                final_params["actual_width"] = exec_result.width
                final_params["actual_height"] = exec_result.height
                final_params["quality_preset"] = quality_preset or "fast"
                if is_video:
                    final_params["video_engine"] = effective_video_engine
                    final_params["video_mode"] = (
                        "t2v_keyframe"
                        if auto_keyframe_t2v
                        else (plan.video_mode or ("i2v" if effective_input_image_path else "t2v"))
                    )
                    if auto_keyframe_t2v and keyframe_asset is not None:
                        final_params["auto_keyframe_t2v"] = True
                        final_params["keyframe_asset_id"] = keyframe_asset["id"]
                        if keyframe_engine_used:
                            final_params["keyframe_engine"] = keyframe_engine_used
                        if keyframe_plan is not None:
                            final_params["keyframe_prompt"] = keyframe_plan.positive_prompt
                    if is_continuation:
                        final_params["is_continuation"] = True
                        final_params["source_video_asset_id"] = input_asset_id
                    final_params["frames"] = exec_result.frame_count or plan.params.frames
                    final_params["base_fps"] = plan.params.fps or (
                        16 if effective_video_engine == "wan22_a14b_cine" else 24
                    )
                    final_params["fps"] = exec_result.fps or final_params["base_fps"]
                    final_params["rife_interpolated"] = bool(
                        (final_params["fps"] or 0) > (final_params["base_fps"] or 0)
                    )
                    if cinematic_finish_applied:
                        final_params["cinematic_finish"] = True
                    if qc_metrics.analyzed:
                        final_params["qc_motion_score"] = qc_metrics.motion_score
                        final_params["qc_color_drift"] = qc_metrics.color_drift
                        final_params["qc_retried"] = qc_retried
                        if qc_metrics.summary:
                            final_params["qc_summary"] = qc_metrics.summary
                        if vlm_audit.audited:
                            final_params["qc_vlm_passed"] = vlm_audit.passed
                            if vlm_audit.issue:
                                final_params["qc_vlm_issue"] = vlm_audit.issue
                    final_params["duration_s"] = round(
                        (exec_result.duration_ms_media or 0) / 1000.0, 2
                    )
                else:
                    final_params["image_engine"] = (
                        "z_image_turbo"
                        if exec_result.engine_name == "comfyui_z_image_turbo"
                        else (
                            "sdxl_checkpoint"
                            if exec_result.engine_name == "comfyui_sdxl"
                            else effective_image_engine
                        )
                    )
                    final_params["masked_inpaint"] = (mask_image_path is not None) or used_auto_mask
                    if used_auto_mask:
                        final_params["auto_masked"] = True
                        final_params["auto_mask_boxes"] = plan.auto_mask_boxes
                        if plan.auto_mask_label:
                            final_params["auto_mask_label"] = plan.auto_mask_label
                    final_params["requested_profile"] = requested_profile
                    final_params["detailer_auto"] = plan.detailer_auto
                    if plan.anatomy_guards:
                        final_params["anatomy_guards"] = plan.anatomy_guards
                    if plan.auto_detailer_reason:
                        final_params["auto_detailer_reason"] = plan.auto_detailer_reason
                if plan.interpreted_spanish:
                    final_params["interpreted_spanish"] = plan.interpreted_spanish
                if plan.scene_context:
                    final_params["scene_context"] = plan.scene_context
                if auto_route:
                    final_params["auto_routed"] = True
                    if auto_route_reason:
                        final_params["auto_route_reason"] = auto_route_reason
                final_params["comfy_prompt_id"] = exec_result.prompt_id

                self.repo.update_generation(
                    gen_id,
                    status="completed",
                    assistant_message_id=assistant_msg["id"],
                    params=final_params,
                    output_asset_id=output_asset["id"],
                    total_duration_ms=total_ms,
                    completed=True,
                )
                hydrated_gen = self.repo.get_generation(gen_id)
                assert hydrated_gen is not None

                return OrchestrationResult(
                    generation=hydrated_gen,
                    user_message=user_msg,
                    assistant_message=assistant_msg,
                    input_asset=input_asset,
                    output_asset=output_asset,
                    total_duration_ms=total_ms,
                )

            except MediaGenerationCancelledError as exc:
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                if current_stage_id is not None:
                    await end_stage(
                        current_stage_id,
                        current_stage_name,
                        "Generación cancelada por el usuario.",
                        status="skipped",
                        details={"cancelled": True},
                    )
                await self.vram.release_comfyui()
                self.repo.update_generation(
                    gen_id,
                    status="cancelled",
                    error_message=str(exc),
                    total_duration_ms=total_ms,
                    completed=True,
                )
                await _emit(
                    progress_callback,
                    PipelineProgressEvent(
                        generation_id=gen_id,
                        stage=current_stage_name or "cancelled",
                        status="cancelled",
                        message="Generación cancelada.",
                        elapsed_ms=total_ms,
                    ),
                )
                raise

            except Exception as exc:
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                if current_stage_id is not None:
                    await end_stage(
                        current_stage_id,
                        current_stage_name,
                        f"Error en {current_stage_name}: {exc}",
                        status="failed",
                        details={"error": str(exc)},
                    )
                await self.vram.release_comfyui()
                self.repo.update_generation(
                    gen_id,
                    status="failed",
                    error_message=str(exc),
                    total_duration_ms=total_ms,
                    completed=True,
                )
                raise

            finally:
                if temp_last_frame_path is not None:
                    temp_last_frame_path.unlink(missing_ok=True)
                self._cancel_requested_for.discard(gen_id)
                self._active_generation_id = None
                self.vram.set_owner("idle")

    async def stitch_scene_video(self, *, chat_id: str, asset_id: str) -> dict[str, Any]:
        """Concatenate a continuation video chain into one seamless MP4 stored in the chat thread."""
        chat = self.repo.get_chat(chat_id)
        if not chat:
            raise ValueError(f"Chat '{chat_id}' not found.")
        target = self.repo.get_asset(asset_id)
        if not target or target["chat_id"] != chat_id or target.get("asset_type") != "video":
            raise ValueError(f"Video asset '{asset_id}' not found in chat '{chat_id}'.")

        chain = self.repo.get_video_clip_chain(asset_id)
        if len(chain) < 2:
            raise ValueError("Esta toma no tiene clips anteriores encadenados para unir.")

        clip_paths = [self.resolve_asset_path(item) for item in chain]
        for path in clip_paths:
            if not path.exists():
                raise FileNotFoundError(f"Falta en disco el clip de la secuencia: {path.name}")

        self.settings.ensure_data_dirs()
        stitched_id = uuid.uuid4().hex
        dest_path = self.settings.outputs_dir / f"stitched_{stitched_id[:12]}.mp4"
        t0 = time.perf_counter()
        info = await asyncio.to_thread(
            stitch_video_clips,
            clip_paths,
            dest_path,
            temp_dir=self.settings.temp_dir,
        )
        duration_ms = int((time.perf_counter() - t0) * 1000)
        raw_bytes = dest_path.read_bytes()
        sha256 = hashlib.sha256(raw_bytes).hexdigest()

        output_asset = self.repo.create_asset(
            chat_id=chat_id,
            role="output",
            asset_type="video",
            file_path=f"outputs/{dest_path.name}",
            original_filename=dest_path.name,
            mime_type="video/mp4",
            width=info.get("width") or target.get("width"),
            height=info.get("height") or target.get("height"),
            duration_ms=info.get("duration_ms"),
            size_bytes=len(raw_bytes),
            sha256=sha256,
        )
        duration_s = round((info.get("duration_ms") or 0) / 1000.0, 2)
        clip_count = len(chain)
        user_msg = self.repo.add_message(
            chat_id=chat_id,
            role="user",
            content=f"Unir secuencia completa ({clip_count} clips encadenados).",
            input_asset_id=asset_id,
        )
        assistant_msg = self.repo.add_message(
            chat_id=chat_id,
            role="assistant",
            content=(
                f"Escena unida en un solo MP4 continuo ({clip_count} clips · "
                f"{duration_s:.1f}s @ {info.get('fps') or 16} fps)."
            ),
        )
        gen = self.repo.create_generation(
            chat_id=chat_id,
            user_message_id=user_msg["id"],
            modality="video",
            mode="video",
            brain_provider=chat["brain_provider"],
            brain_model=chat["brain_model"],
            profile_id="video_wan22",
            engine_name="ffmpeg_stitch",
            checkpoint_name="ffmpeg_concat",
            input_asset_id=asset_id,
        )
        self.repo.update_generation(
            gen["id"],
            status="completed",
            assistant_message_id=assistant_msg["id"],
            positive_prompt=f"Stitched scene sequence of {clip_count} clips.",
            output_asset_id=output_asset["id"],
            total_duration_ms=duration_ms,
            params={
                "modality": "video",
                "stitched": True,
                "clip_count": clip_count,
                "source_clip_ids": [c["id"] for c in chain],
                "reencoded": bool(info.get("reencoded")),
                "fps": info.get("fps") or 16,
                "duration_s": duration_s,
                "actual_width": output_asset["width"],
                "actual_height": output_asset["height"],
            },
            completed=True,
        )
        output_asset["url"] = f"/api/assets/{output_asset['id']}/file"
        return {
            "asset": output_asset,
            "clip_count": clip_count,
            "duration_s": duration_s,
            "generation_id": gen["id"],
        }
