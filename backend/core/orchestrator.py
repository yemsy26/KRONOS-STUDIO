"""End-to-end generation orchestrator: VRAM guardrails -> LLM/VLM plan -> ComfyUI -> SQLite persistence."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import io
import logging
import re
import secrets
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.audio_engine import (
    AudioIntent,
    ChatVoiceBank,
    LocalDittoAvatarClient,
    LocalLipSyncClient,
    LocalMusicClient,
    LocalTTSClient,
    SynthesizedLine,
    build_speech_track_wav,
    detect_audio_intent,
    has_audio_stream,
    mix_audio_into_video,
    mix_music_under_existing_audio,
    plan_audio_script,
)
from backend.audio_engine.staging import (
    SPACING,
    dialogue_blocking,
    dialogue_motion,
    expects_pair,
    face_anchors,
    guard_distance,
    quiet_reaction,
    spaced_motion,
    stage_cast,
)
from backend.audio_engine.timeline import DialogueTooLong, PreparedAudio, fit_dialogue, wan_frames
from backend.config import Settings, get_settings
from backend.core.avatar_lora_pipeline import detect_train_lora_command
from backend.core.avatar_studio_pipeline import (
    detect_avatar_studio_auto_request,
    detect_trained_avatar_shoot_request,
    is_explicit_new_avatar_creation,
    parse_avatar_studio_config,
    run_avatar_studio_pipeline,
)
from backend.core.challenge_pipeline import run_viral_challenge_pipeline
from backend.core.chat_story_pipeline import run_chat_story_pipeline
from backend.core.output_organizer import (
    build_organized_output_path,
    move_file_into_organized_folder,
)
from backend.core.profiles import (
    VIDEO_I2V_CFG,
    VIDEO_I2V_SHIFT,
    get_sdxl_recipe,
    get_video_recipe,
    snap_video_dimension,
    snap_video_frames,
)
from backend.core.series_pipeline import run_hybrid_series_pipeline
from backend.core.social_photo_pipeline import (
    detect_social_photo_request,
    run_social_photo_pipeline,
)
from backend.core.vram_manager import InsufficientMemoryError, VRAMManager
from backend.db.chat_showrunner import ChatShowrunnerStore
from backend.db.repository import KronosRepository
from backend.db.series_bible import (
    EntityKind,
    SeriesBibleStore,
    detect_explicit_save_entity_command,
)
from backend.image_engine import publishing
from backend.image_engine.avatar_cutout import extract_avatar_cutout
from backend.image_engine.base import (
    BaseMediaEngine,
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
)
from backend.image_engine.comfyui_client import ComfyUIClient
from backend.image_engine.continuity import (
    FaceCheck,
    assess_shot,
    better_opening,
    better_retry,
    check_identity,
    check_opening,
    dialogue_crop,
    issues,
    protect_turn,
    repair_prompt,
    retry_strategy,
    reuse_character,
)
from backend.image_engine.edit_guard import (
    build_guarded_mask,
    classify_edit_target,
    lock_unmasked_pixels,
    looks_like_image_edit_command,
    match_original_canvas,
)
from backend.image_engine.mask_utils import temporary_auto_mask
from backend.image_engine.presenter_engine import create_presenter_studio_loop
from backend.image_engine.upscale_client import (
    LocalVideoUpscalerClient,
    should_auto_upscale_video,
)
from backend.image_engine.video_post_edit import (
    SubtitleCue,
    VideoPostEditIntent,
    build_subtitles_from_dialogue_timeline,
    build_subtitles_from_texts,
    burn_subtitles_into_video,
    detect_video_post_edit_intent,
    extract_quoted_texts,
    strip_audio_from_video,
    transcribe_video_subtitles_offline,
)
from backend.image_engine.video_qc import (
    VideoQCMetrics,
    VideoVLMAudit,
    analyze_video_quality,
    audit_video_filmstrip_with_vlm,
)
from backend.image_engine.video_utils import (
    apply_cinematic_video_finish,
    conform_shot,
    extract_clean_continuation_frame,
    extract_last_frame,
    match_image_color_to_reference,
    probe_video_metadata,
    stitch_video_clips,
)
from backend.kaggle import save_final
from backend.llm.agent_guard import (
    AUTO_PROFILE_ID,
    UNDRESS_OR_NUDE_CUES,
    analyze_prompt_intent,
    resolve_auto_profile,
    resolve_autonomous_route,
    resolve_recognizable_concept_hints,
)
from backend.llm.base import (
    BaseLLMClient,
    GenerationParams,
    ImageEngineId,
    LLMError,
    ModalityId,
    PromptPlan,
    PromptTranslationError,
    VideoEngineId,
)
from backend.llm.challenge_director import detect_viral_challenge_request
from backend.llm.chat_story_director import CreativeFormatId, detect_chat_story_request
from backend.llm.lmstudio_client import LMStudioClient
from backend.llm.ollama_client import OllamaClient
from backend.llm.prompt_translator import (
    VIDEO_I2V_NEGATIVE_GUARDS,
    VIDEO_NEGATIVE_BASELINE,
    PromptTranslator,
    detect_framing_intent,
    detect_video_aspect,
    detect_video_framing_guards,
    detect_video_slow_motion,
    rain_contact_prompt,
)
from backend.llm.scene import (
    anchor,
    direct_hotel_turn,
    guide_plan,
    hotel_exit_turn,
    improves_scene,
    loses_scene,
    night_candidate,
    night_exterior,
    rain_intensity,
    scene_issues,
    scene_request,
    scene_retry,
    setting_warning,
    unconfirmed_scene,
)
from backend.llm.series_director import detect_series_or_educational_request
from backend.llm.video_director import (
    detect_long_video_request,
    inspect_opening,
    inspect_setting_strip,
    plan_video_storyboard,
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
        tts_client: LocalTTSClient | None = None,
        lipsync_client: LocalLipSyncClient | None = None,
        ditto_client: LocalDittoAvatarClient | None = None,
        music_client: LocalMusicClient | None = None,
        upscaler_client: LocalVideoUpscalerClient | None = None,
        voice_bank: ChatVoiceBank | None = None,
        series_bible: SeriesBibleStore | None = None,
        chat_showrunner: ChatShowrunnerStore | None = None,
        lora_trainer_starter: Callable[[str], dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repository
        self.series_bible: SeriesBibleStore = series_bible or SeriesBibleStore(
            self.repo.db, self.settings.data_path
        )
        self.chat_showrunner: ChatShowrunnerStore = chat_showrunner or ChatShowrunnerStore(
            self.repo.db
        )
        self.vram = vram_manager or VRAMManager(self.settings)
        self.lmstudio: BaseLLMClient = lmstudio_client or LMStudioClient(self.settings)
        self.ollama: BaseLLMClient = ollama_client or OllamaClient(self.settings)
        self.translator = prompt_translator or PromptTranslator()
        self.image_engine: BaseMediaEngine = image_engine or ComfyUIClient(self.settings)
        self.tts_client: LocalTTSClient = tts_client or LocalTTSClient(self.settings)
        self.lipsync_client: LocalLipSyncClient = lipsync_client or LocalLipSyncClient(self.settings)
        self.ditto_client: LocalDittoAvatarClient = ditto_client or LocalDittoAvatarClient(self.settings)
        self.music_client: LocalMusicClient = music_client or LocalMusicClient(self.settings)
        self.upscaler_client: LocalVideoUpscalerClient = upscaler_client or LocalVideoUpscalerClient(
            self.settings
        )
        self.voice_bank: ChatVoiceBank = voice_bank or ChatVoiceBank(
            self.settings.data_path / "voices"
        )
        self._lora_trainer_starter = lora_trainer_starter

        self._active_generation_id: str | None = None
        self._cancel_requested_for: set[str] = set()
        self._export_task: asyncio.Task | None = None

    @property
    def active_generation_id(self) -> str | None:
        return self._active_generation_id

    def get_llm_client(self, provider: Literal["lmstudio", "ollama"]) -> BaseLLMClient:
        return self.lmstudio if provider == "lmstudio" else self.ollama

    async def _list_live_brain_models(
        self,
    ) -> tuple[list[dict[str, object]], list[dict[str, object]]]:
        """Probe Ollama and LM Studio live without failing when one provider is offline."""

        async def _safe_list(client: BaseLLMClient) -> list[dict[str, object]]:
            try:
                return [m.model_dump() for m in await client.list_models()]
            except (LLMError, OSError, TimeoutError, ValueError):
                return []

        ollama_models, lms_models = await asyncio.gather(
            _safe_list(self.ollama),
            _safe_list(self.lmstudio),
        )
        return ollama_models, lms_models

    @staticmethod
    def _pick_live_model(
        models: list[dict[str, object]],
        *,
        preferred: str = "",
        needs_vision: bool = False,
    ) -> str:
        """Pick an installed model ID from a live provider list (never a deleted ID)."""
        if not models:
            return ""
        if preferred and any(str(m.get("id") or "") == preferred for m in models):
            return preferred
        if needs_vision:
            vision = [m for m in models if bool(m.get("supports_vision"))]
            if vision:
                vision.sort(key=lambda m: int(m.get("size_bytes") or 0), reverse=True)
                return str(vision[0]["id"])
        return str(models[0]["id"])

    def _build_brain_failover_chain(
        self,
        *,
        primary_provider: Literal["lmstudio", "ollama"],
        primary_model: str,
        preferred_fallback: str | None,
        ollama_models: list[dict[str, object]],
        lms_models: list[dict[str, object]],
        needs_vision: bool = False,
    ) -> list[tuple[Literal["lmstudio", "ollama"], str]]:
        """Build deduplicated backup `(provider, model_id)` candidates across both live providers."""
        chain: list[tuple[Literal["lmstudio", "ollama"], str]] = []
        seen: set[tuple[str, str]] = {(primary_provider, primary_model)}

        def _add(prov: Literal["lmstudio", "ollama"], mid: str) -> None:
            key = (prov, mid)
            if mid and key not in seen:
                seen.add(key)
                chain.append((prov, mid))

        if preferred_fallback:
            _add(primary_provider, preferred_fallback)

        def _ordered(models: list[dict[str, object]]) -> list[dict[str, object]]:
            return sorted(
                models,
                key=lambda m: (
                    1 if (needs_vision and bool(m.get("supports_vision"))) else 0,
                    int(m.get("size_bytes") or 0),
                ),
                reverse=True,
            )

        primary_list = ollama_models if primary_provider == "ollama" else lms_models
        other_provider: Literal["lmstudio", "ollama"] = (
            "lmstudio" if primary_provider == "ollama" else "ollama"
        )
        other_list = lms_models if other_provider == "lmstudio" else ollama_models

        for m in _ordered(primary_list):
            _add(primary_provider, str(m.get("id") or ""))
        for m in _ordered(other_list):
            _add(other_provider, str(m.get("id") or ""))
        return chain

    async def _resolve_live_brain_for_post_edit(
        self,
        *,
        chat: dict[str, Any],
        brain_provider: Literal["lmstudio", "ollama"] | None,
        brain_model: str | None,
        auto_route: bool,
    ) -> tuple[
        Literal["lmstudio", "ollama"],
        str,
        list[tuple[Literal["lmstudio", "ollama"], str]],
    ]:
        """Resolve a live installed LLM brain for instant chat post-edits even if an old model was deleted."""
        if self.settings.kronos_kaggle:
            return "ollama", self.settings.ollama_default_model, []

        ollama_models, lms_models = await self._list_live_brain_models()
        req_provider: Literal["lmstudio", "ollama"] = (
            brain_provider or chat.get("brain_provider") or self.settings.default_brain_provider
        )
        req_model = (brain_model or chat.get("brain_model") or "").strip()

        by_prov: dict[Literal["lmstudio", "ollama"], list[dict[str, object]]] = {
            "ollama": ollama_models,
            "lmstudio": lms_models,
        }
        other_prov: Literal["lmstudio", "ollama"] = (
            "lmstudio" if req_provider == "ollama" else "ollama"
        )

        # In Auto mode (or whenever the saved model was deleted/missing), pick any live available model
        active_list = by_prov[req_provider]
        other_list = by_prov[other_prov]
        if auto_route or not req_model or (active_list and not any(str(m.get("id")) == req_model for m in active_list)):
            if active_list:
                pref = (
                    req_model
                    if (not auto_route and any(str(m.get("id")) == req_model for m in active_list))
                    else (
                        self.settings.ollama_default_model
                        if req_provider == "ollama"
                        else self.settings.lmstudio_default_model
                    )
                )
                provider = req_provider
                model_id = self._pick_live_model(active_list, preferred=pref)
            elif other_list:
                provider = other_prov
                pref = (
                    self.settings.ollama_default_model
                    if other_prov == "ollama"
                    else self.settings.lmstudio_default_model
                )
                model_id = self._pick_live_model(other_list, preferred=pref)
            else:
                provider = req_provider
                model_id = req_model or (
                    self.settings.lmstudio_default_model
                    if provider == "lmstudio"
                    else self.settings.ollama_default_model
                )
        elif not active_list and other_list:
            provider = other_prov
            model_id = self._pick_live_model(other_list)
        else:
            provider = req_provider
            model_id = req_model

        failover = self._build_brain_failover_chain(
            primary_provider=provider,
            primary_model=model_id,
            preferred_fallback=None,
            ollama_models=ollama_models,
            lms_models=lms_models,
            needs_vision=False,
        )
        return provider, model_id, failover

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
            if self._export_task is not None:
                self._export_task.cancel()
            else:
                await self.image_engine.interrupt()
            return True
        return False

    def _check_cancelled(self, generation_id: str) -> None:
        if generation_id in self._cancel_requested_for:
            raise MediaGenerationCancelledError(f"Generation {generation_id} cancelled by user.")

    def _character_reference(self, chat_id: str, asset: dict[str, Any] | None) -> dict[str, Any] | None:
        """Follow only the selected video's ancestors within this chat, including post-edits."""
        seen = set()
        while asset and asset["chat_id"] == chat_id and asset["id"] not in seen:
            seen.add(asset["id"])
            if asset["asset_type"] == "image":
                return asset if self.resolve_asset_path(asset).is_file() else None
            origin = self.repo.get_asset_origin_generation(asset["id"])
            if not origin:
                break
            params = origin.get("params") or {}
            parent = (params.get("identity_reference_id") or params.get("keyframe_asset_id")
                      or origin.get("input_asset_id"))
            asset = self.repo.get_asset(parent) if parent else None
        return None

    def _will_auto_upscale(self, user_prompt: str, *, width: int | None, height: int | None) -> bool:
        """Return True when 2x SPAN HD/1080p upscaling is enabled, applicable, and ready on disk."""
        return bool(
            should_auto_upscale_video(
                user_prompt,
                width=width,
                height=height,
                enabled_by_config=self.settings.video_auto_upscale,
            )
            and self.upscaler_client.detect_capabilities().get("available")
        )

    async def _apply_autonomous_video_upscale(
        self,
        *,
        gen_id: str,
        video_path: Path,
        user_prompt: str,
        width: int | None,
        height: int | None,
        preserve_audio: bool = False,
        bypass_policy: bool = False,
        rain_level: int = 0,
        begin_stage: Any,
        end_stage: Any,
    ) -> dict[str, Any]:
        """Autonomously upscale video 2x (up to 1080p) via isolated GPU SPAN fp16 subprocess."""
        if not video_path.exists() or video_path.stat().st_size < 2048:
            return {"upscaled": False, "reason": "mock_or_missing_video"}
        rain_only = False
        if bypass_policy:
            if max(int(width or 0), int(height or 0)) >= 1440:
                return {"upscaled": False, "reason": "already_hd"}
        elif not should_auto_upscale_video(
            user_prompt,
            width=width,
            height=height,
            enabled_by_config=self.settings.video_auto_upscale,
        ):
            if not rain_level:
                return {"upscaled": False, "reason": "skipped_by_policy"}
            rain_only = True
        caps = self.upscaler_client.detect_capabilities()
        if not caps.get("available"):
            if not rain_level:
                return {"upscaled": False, "reason": "upscaler_unavailable"}
            rain_only = True

        self._check_cancelled(gen_id)
        if not rain_only:
            await self.vram.release_comfyui(free_memory=True)
        st_up = await begin_stage(
            "video_upscale",
            "Manteniendo lluvia visible a resolución original…" if rain_only else
            "Reescalando video a calidad HD/1080p (SPAN 2× fp16)...",
        )
        up_tmp = self.settings.temp_dir / f"upscale_{gen_id[:10]}"
        up_tmp.mkdir(parents=True, exist_ok=True)
        try:
            upscaled_mp4 = up_tmp / "upscaled_1080p.mp4"
            res = await self.upscaler_client.upscale_video(
                video_path=video_path,
                output_path=upscaled_mp4,
                max_long_edge=1920,
                preserve_audio=preserve_audio,
                **({"rain_level": rain_level, "rain_only": rain_only} if rain_level else {}),
            )
            if (
                (res.get("upscaled") or res.get("rain_level"))
                and upscaled_mp4.exists()
                and upscaled_mp4.stat().st_size > 1024
            ):
                upscaled_mp4.replace(video_path)
                if rain_only:
                    await end_stage(st_up, "video_upscale", "Lluvia continua aplicada a resolución original.")
                    return res
                out_w = int(res.get("width") or width or 0)
                out_h = int(res.get("height") or height or 0)
                await end_stage(
                    st_up,
                    "video_upscale",
                    f"Video reescalado a HD/1080p ({out_w}×{out_h} · SPAN 2×).",
                    details={
                        "engine": "span_2x_fp16",
                        "model_name": str(res.get("model_name") or caps.get("model_name") or ""),
                        "source_width": int(res.get("source_width") or width or 0),
                        "source_height": int(res.get("source_height") or height or 0),
                        "width": out_w,
                        "height": out_h,
                        "frames": int(res.get("frames_total") or res.get("frames") or 0),
                        "vram_peak_mb": int(res.get("vram_peak_mb") or 0),
                    },
                )
                return res
            reason = str(res.get("reason") or "no aplicado")
            await end_stage(
                st_up,
                "video_upscale",
                f"Reescalado 1080p omitido ({reason}).",
                status="skipped",
                details={"reason": reason},
            )
            return {"upscaled": False, "reason": reason}
        except MediaGenerationCancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            await end_stage(
                st_up,
                "video_upscale",
                f"Reescalado 1080p omitido de forma segura: {exc}",
                status="skipped",
            )
            return {"upscaled": False, "error": str(exc)}
        finally:
            shutil.rmtree(up_tmp, ignore_errors=True)

    @staticmethod
    def _audio_warning(prompt: str, info: dict[str, Any]) -> str:
        intent = detect_audio_intent(prompt)
        warning = KronosOrchestrator._voice_warning(intent, info)
        if intent.enabled and intent.wants_music and not info.get("has_music"):
            warning += " No se pudo incorporar la música solicitada."
        return warning

    @staticmethod
    def _voice_warning(intent: AudioIntent, info: dict[str, Any]) -> str:
        if intent.enabled and intent.wants_dialogue and not info.get("has_dialogue"):
            return " El video se guardó sin la voz solicitada."
        if any("articulación débil" in row.get("issues", []) for row in info.get("sync_checks") or []):
            return " Se detectó poca apertura de la boca durante el diálogo. Revisa los tiempos señalados."
        if info.get("lipsync_warning") == "partial_sync":
            return " Hay tramos de voz sin movimiento labial suficiente. Revisa los tiempos señalados."
        if info.get("lipsync_warning") == "ambiguous_speaker":
            return " Revisa los labios. En parte del diálogo no se pudo distinguir quién hablaba."
        if info.get("lipsync_warning"):
            return " No se pudo sincronizar la boca."
        return ""

    async def _prepare_audio(
        self, *, gen_id: str, user_prompt: str, scene_context: str, duration_s: float,
        llm_client: BaseLLMClient, model_id: str, audio_intent: AudioIntent, can_tts: bool,
        can_music: bool, shot_actions: list[str] | None, chat_id: str | None,
        allow_voice_clone: bool, begin_stage: Any, end_stage: Any,
    ) -> PreparedAudio:
        audio_tmp = self.settings.temp_dir / f"audio_{gen_id[:10]}"
        audio_tmp.mkdir(parents=True, exist_ok=True)
        st_ap = await begin_stage(
            "audio_plan",
            f"Diseñando audio autónomo ({audio_intent.reason})...",
        )
        effective_scene_context = scene_context
        if chat_id and allow_voice_clone and can_tts:
            cast_hint = self.voice_bank.format_cast_prompt_hint(chat_id)
            if cast_hint:
                effective_scene_context = f"{cast_hint}\n{scene_context}".strip()
        try:
            script = await plan_audio_script(
                client=llm_client,
                model_id=model_id,
                user_prompt=user_prompt,
                scene_context=effective_scene_context,
                duration_s=duration_s,
                wants_dialogue=can_tts,
                wants_lipsync=audio_intent.wants_lipsync,
                wants_music=audio_intent.wants_music,
                dedicated_music_available=can_music,
                shot_actions=shot_actions,
                context_length=self.settings.lmstudio_context_length,
            )
        finally:
            await llm_client.unload_all()
        await end_stage(
            st_ap,
            "audio_plan",
            (
                f"Guión de audio listo ({len(script.cast)} voces, {len(script.dialogue_lines)} líneas"
                f"{' + música dedicada' if script.music_prompt else ''} + Foley)."
                if script.dialogue_lines
                else (
                    "Diseño de banda sonora dedicada y Foley listo."
                    if script.music_prompt
                    else "Diseño de sonido ambiente y Foley listo."
                )
            ),
            details={
                "foley_prompt": script.foley_prompt,
                "music_prompt": script.music_prompt,
                "cast_count": len(script.cast),
                "dialogue_count": len(script.dialogue_lines),
            },
        )

        # 2. Multi-voice realistic Spanish TTS in isolated GPU subprocess (0 VRAM leak on exit)
        # Reuses persisted chat voice references via F5-TTS Spanish zero-shot cloning across scenes.
        synth_lines: list[SynthesizedLine] = []
        cloned_speakers: list[str] = []
        if can_tts and script.dialogue_lines:
            self._check_cancelled(gen_id)
            voice_refs: dict[str, dict[str, str]] = (
                self.voice_bank.resolve_references_for_script(
                    chat_id=chat_id,
                    script=script,
                    allow_single_fallback=True,
                )
                if (chat_id and allow_voice_clone)
                else {}
            )
            # Honor explicit named voices from Biblia ('con la voz de Carlos', 'con mi voz') in cinema videos too
            named_voice = self.series_bible.find_matching_voice(user_prompt)
            if named_voice is not None and script.cast:
                nv_wav = self.series_bible.resolve_path(named_voice.wav_path)
                if nv_wav is not None and nv_wav.exists():
                    primary_sid = script.cast[0].speaker_id
                    voice_refs[primary_sid] = {
                        "ref_wav": str(nv_wav.resolve()),
                        "ref_text": named_voice.ref_text,
                    }
            tts_engine_label = (
                "F5-TTS Spanish (clonación consistente) + Qwen3-TTS"
                if voice_refs
                else "Qwen3-TTS"
            )
            st_tts = await begin_stage(
                "audio_tts",
                f"Sintetizando {len(script.dialogue_lines)} líneas con {len(script.cast)} voces realistas ({tts_engine_label})...",
            )
            try:
                tts_kwargs: dict[str, Any] = {
                    "script": script,
                    "output_dir": audio_tmp / "voices",
                }
                if "voice_references" in inspect.signature(self.tts_client.synthesize_script).parameters:
                    tts_kwargs["voice_references"] = voice_refs
                synth_lines = await self.tts_client.synthesize_script(**tts_kwargs)
                if {line.index for line in synth_lines} != set(range(len(script.dialogue_lines))):
                    raise ValueError("Faltan pistas del diálogo.")
                cloned_speakers = sorted(
                    {
                        ln.speaker_id
                        for ln in synth_lines
                        if ln.engine == "f5_tts_spanish_clone"
                    }
                )
                if chat_id and synth_lines:
                    cast_desc_map = {c.speaker_id: c.voice_description for c in script.cast}
                    registered_now: set[str] = set()
                    for ln in synth_lines:
                        if ln.speaker_id in registered_now:
                            continue
                        if ln.engine == "qwen3_tts_voicedesign" or not allow_voice_clone:
                            prof = self.voice_bank.register_voice(
                                chat_id=chat_id,
                                speaker_id=ln.speaker_id,
                                source_wav=ln.wav_path,
                                ref_text=ln.text,
                                voice_description=cast_desc_map.get(ln.speaker_id, ""),
                                duration_s=ln.duration_s,
                                sample_rate=ln.sample_rate,
                                overwrite=(not allow_voice_clone),
                            )
                            if prof is not None:
                                registered_now.add(ln.speaker_id)
                await end_stage(
                    st_tts,
                    "audio_tts",
                    (
                        f"Voces sintetizadas ({len(synth_lines)} pistas · consistencia F5-TTS en {', '.join(cloned_speakers)})."
                        if cloned_speakers
                        else f"Voces sintetizadas ({len(synth_lines)} pistas realistas)."
                    ),
                    details={
                        "dialogue_count": len(synth_lines),
                        "voice_checks": [line.voice_check for line in synth_lines],
                        "speakers": [c.speaker_id for c in script.cast],
                        "voice_cloned_speakers": cloned_speakers,
                    },
                )
            except Exception as exc:
                await end_stage(
                    st_tts,
                    "audio_tts",
                    f"No se pudo validar el diálogo: {exc}",
                    status="failed",
                )
                raise ValueError(f"No se pudo validar el diálogo antes de mezclarlo. {exc}") from exc

        return PreparedAudio(script, synth_lines, cloned_speakers)

    async def _apply_autonomous_video_audio(
        self,
        *,
        gen_id: str,
        video_path: Path,
        duration_s: float,
        user_prompt: str,
        scene_context: str,
        llm_client: BaseLLMClient,
        provider: Literal["lmstudio", "ollama"],
        model_id: str,
        shot_actions: list[str] | None = None,
        width: int | None = None,
        height: int | None = None,
        allow_upscale: bool = True,
        rain_level: int = 0,
        audio_intent_override: AudioIntent | None = None,
        chat_id: str | None = None,
        allow_voice_clone: bool = True,
        prepared: PreparedAudio | None = None,
        shot_starts: list[float] | None = None,
        opening: Path | None = None,
        anchors: dict[str, int] | None = None,
        previous_ambience: str = "",
        begin_stage: Any,
        end_stage: Any,
    ) -> dict[str, Any]:
        """Autonomously add realistic multi-voice Spanish speech + synchronized Foley (-14 LUFS) to a video.

        Strictly enforces VRAM isolation (`ComfyUI free -> LLM script -> unload -> TTS subprocess ->
        MMAudio -> ComfyUI free -> FFmpeg lossless video copy mix`). Safe no-op on tiny mock files or
        when audio engines are unavailable.
        """
        if not video_path.exists() or video_path.stat().st_size < 2048:
            return {"mixed": False}

        audio_intent = audio_intent_override or detect_audio_intent(user_prompt)
        if not audio_intent.enabled:
            return {"mixed": False, "muted_by_user": True}

        tts_caps = self.tts_client.detect_capabilities()
        can_tts = bool(audio_intent.wants_dialogue and tts_caps.get("available"))
        music_caps = self.music_client.detect_capabilities()
        can_music = bool(audio_intent.wants_music and music_caps.get("available"))
        can_foley = False
        foley_gen_fn = getattr(self.image_engine, "generate_video_foley", None)
        foley_caps_fn = getattr(self.image_engine, "get_audio_capabilities", None)
        if audio_intent.wants_foley and callable(foley_gen_fn):
            if callable(foley_caps_fn) and not self.settings.kronos_kaggle:
                caps = await foley_caps_fn()
                can_foley = bool(caps.get("available"))
            else:
                can_foley = True

        if not can_tts and not can_foley and not can_music:
            return {"mixed": False, "audio_engines_ready": False}

        audio_tmp = self.settings.temp_dir / f"audio_{gen_id[:10]}"
        audio_tmp.mkdir(parents=True, exist_ok=True)
        try:
            await self.vram.release_comfyui(free_memory=True)
            if prepared is None:
                await self.vram.prepare_for_llm(provider)
                prepared = await self._prepare_audio(
                    gen_id=gen_id, user_prompt=user_prompt, scene_context=scene_context,
                    duration_s=duration_s, llm_client=llm_client, model_id=model_id,
                    audio_intent=audio_intent, can_tts=can_tts, can_music=can_music,
                    shot_actions=shot_actions, chat_id=chat_id, allow_voice_clone=allow_voice_clone,
                    begin_stage=begin_stage, end_stage=end_stage,
                )
            script = prepared.script
            if previous_ambience and not any(cue in user_prompt.lower() for cue in (
                "cambia", "nuevo ambiente", "otra escena", "otro lugar", "sin lluvia",
                "deja de", "ahora", "entra", "sale de",
            )):
                script.foley_prompt = previous_ambience
            synth_lines = prepared.lines
            cloned_speakers = prepared.cloned

            # 3. Synchronized / Ambient Foley via ComfyUI-MMAudio
            # Run BEFORE Lip-Sync and disable visual clip sync whenever dialogue exists so MMAudio
            # never hallucinates English voices over moving lips in close-up talking shots.
            foley_path: Path | None = None
            if can_foley and callable(foley_gen_fn):
                self._check_cancelled(gen_id)
                speech_safe_foley = bool(synth_lines)
                st_fol = await begin_stage(
                    "audio_foley",
                    (
                        "Generando sonido ambiente puro (MMAudio 44.1 kHz, protegido contra voces en off)..."
                        if speech_safe_foley
                        else "Generando sonido ambiente y Foley sincronizado al video (MMAudio 44.1 kHz)..."
                    ),
                )
                try:
                    await self.vram.prepare_for_comfyui(enforce_thresholds=True)
                    foley_kwargs: dict[str, Any] = {
                        "video_path": video_path,
                        "duration_s": duration_s,
                        "prompt": script.foley_prompt,
                        "negative_prompt": script.foley_negative,
                        "output_path": audio_tmp / "foley.flac",
                        "seed": secrets.randbelow(9_007_199_254) + 1,
                    }
                    if "disable_visual_sync" in inspect.signature(foley_gen_fn).parameters:
                        foley_kwargs["disable_visual_sync"] = speech_safe_foley
                    if speech_safe_foley and "speech_intervals" in inspect.signature(foley_gen_fn).parameters:
                        foley_kwargs["speech_intervals"] = [
                            (line.start_s, line.start_s + line.duration_s) for line in synth_lines
                        ]
                    foley_path = await foley_gen_fn(**foley_kwargs)
                    await self.vram.release_comfyui(free_memory=True)
                    await end_stage(
                        st_fol,
                        "audio_foley",
                        "Pista Foley ambiental generada (44.1 kHz)." if foley_path else "Foley omitido.",
                        details={
                            "foley_prompt": script.foley_prompt,
                            "speech_safe_foley": speech_safe_foley,
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    await self.vram.release_comfyui(free_memory=True)
                    await end_stage(
                        st_fol,
                        "audio_foley",
                        f"Foley omitido de forma segura: {exc}",
                        status="skipped",
                    )
                    foley_path = None

            # 3a2. Dedicated stereo instrumental soundtrack via isolated MusicGen-Stereo-Medium subprocess
            music_path: Path | None = None
            if can_music and script.music_prompt:
                self._check_cancelled(gen_id)
                st_mus = await begin_stage(
                    "audio_music",
                    "Componiendo banda sonora dedicada en estéreo (MusicGen-Stereo-Medium)...",
                )
                try:
                    cand_music = audio_tmp / "music.wav"
                    mus_res = await (prepared.music_task or self.music_client.generate_soundtrack(
                        prompt=script.music_prompt,
                        duration_s=duration_s,
                        output_path=cand_music,
                        seed=secrets.randbelow(2_147_483_000) + 1,
                    ))
                    if mus_res.get("generated") and cand_music.exists() and cand_music.stat().st_size > 44:
                        music_path = cand_music
                        await end_stage(
                            st_mus,
                            "audio_music",
                            f"Banda sonora dedicada generada ({mus_res.get('duration_s', round(duration_s, 1))}s estéreo).",
                            details={
                                "engine": "musicgen_stereo_medium",
                                "music_prompt": script.music_prompt,
                                "short_cue": bool(mus_res.get("short_cue")),
                                "gpu": mus_res.get("gpu", "local"),
                                "vram_peak_mb": int(mus_res.get("vram_peak_mb") or 0),
                            },
                        )
                    else:
                        await end_stage(
                            st_mus,
                            "audio_music",
                            "Banda sonora omitida (motor no disponible).",
                            status="skipped",
                        )
                except Exception as exc:  # noqa: BLE001
                    await end_stage(
                        st_mus,
                        "audio_music",
                        f"Banda sonora omitida de forma segura: {exc}",
                        status="skipped",
                    )
                    music_path = None

            if not synth_lines and foley_path is None and music_path is None:
                return {"mixed": False}

            # 3b. Composite the lips on the native image before the full-frame SPAN pass.
            lipsync_applied = False
            lipsync_frames = 0
            ambiguous_frames = 0
            checks = []
            lipsync_reason = "sin rostro o motor disponible"
            on_camera_lines = [ln for ln in synth_lines if ln.on_camera]
            if on_camera_lines and self.lipsync_client.detect_capabilities().get("available"):
                self._check_cancelled(gen_id)
                st_ls = await begin_stage(
                    "audio_lipsync",
                    "Sincronizando labios con el diálogo en pantalla (MuseTalk 1.5)...",
                )
                try:
                    track_info = await asyncio.to_thread(
                        build_speech_track_wav,
                        dialogue_lines=synth_lines,
                        duration_s=duration_s,
                        output_path=audio_tmp / "on_camera_speech.wav",
                        only_on_camera=True,
                    )
                    if track_info.get("created"):
                        lipsynced_mp4 = audio_tmp / "lipsynced.mp4"
                        sync_options: dict[str, Any] = {}
                        if "full_frame_upscale" in inspect.signature(self.lipsync_client.sync_video).parameters:
                            sync_options["full_frame_upscale"] = allow_upscale and self._will_auto_upscale(
                                user_prompt, width=width, height=height
                            )
                            sync_options["shot_starts"] = shot_starts
                        if "speakers" in inspect.signature(self.lipsync_client.sync_video).parameters:
                            sync_options["speakers"] = [
                                (line.speaker_id, script.dialogue_lines[line.index].face_position)
                                for line in sorted(on_camera_lines, key=lambda line: (line.start_s, line.index))
                                if line.wav_path.is_file() and line.start_s < duration_s
                            ]
                        if anchors and "anchors" in inspect.signature(self.lipsync_client.sync_video).parameters:
                            sync_options.update(opening=opening, anchors=anchors)
                        sync_res = await self.lipsync_client.sync_video(
                            **sync_options,
                            video_path=video_path,
                            speech_wav_path=Path(track_info["output_path"]),
                            output_path=lipsynced_mp4,
                            active_intervals=track_info.get("active_intervals"),
                        )
                        if (
                            sync_res.get("synced")
                            and lipsynced_mp4.exists()
                            and lipsynced_mp4.stat().st_size > 1024
                        ):
                            lipsynced_mp4.replace(video_path)
                            lipsync_applied = True
                            lipsync_frames = int(sync_res.get("frames_synced") or 0)
                            ambiguous_frames = int(sync_res.get("ambiguous_frames") or 0)
                            checks = sync_res.get("sync_checks") or []
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                f"Lip-Sync aplicado en {lipsync_frames} cuadros.",
                                details={
                                    "engine": "musetalk_v15",
                                    "frames_synced": lipsync_frames,
                                    "ambiguous_frames": ambiguous_frames,
                                    "sync_checks": checks,
                                    "speaker_tracks": sync_res.get("speaker_tracks", 0),
                                    "faces_detected": int(sync_res.get("faces_detected") or 0),
                                    "local_span": sync_res.get("local_span"),
                                    "batch_size": sync_res.get("batch_size"),
                                    "vram_peak_mb": int(sync_res.get("vram_peak_mb") or 0),
                                },
                            )
                        else:
                            lipsync_reason = str(sync_res.get("reason") or "sin rostro visible")
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                f"Lip-Sync omitido automáticamente ({lipsync_reason}).",
                                status="skipped",
                                details={"reason": lipsync_reason},
                            )
                    else:
                        await end_stage(
                            st_ls,
                            "audio_lipsync",
                            "Lip-Sync omitido (sin diálogo en pantalla activo).",
                            status="skipped",
                        )
                except Exception as exc:  # noqa: BLE001
                    lipsync_reason = str(exc)
                    await end_stage(
                        st_ls,
                        "audio_lipsync",
                        f"Lip-Sync omitido de forma segura: {exc}",
                        status="skipped",
                    )

            # 3c. Autonomous 2x HD/1080p neural upscale AFTER Lip-Sync and BEFORE audio_mix so
            # SPAN 2x unifies face + lips at 1920x1088 and audio_mix muxes -14 LUFS losslessly (-c:v copy).
            upscale_info: dict[str, Any] = {}
            if allow_upscale:
                upscale_info = await self._apply_autonomous_video_upscale(
                    rain_level=rain_level,
                    gen_id=gen_id,
                    video_path=video_path,
                    user_prompt=user_prompt,
                    width=width,
                    height=height,
                    preserve_audio=False,
                    begin_stage=begin_stage,
                    end_stage=end_stage,
                )

            # 4. Broadcast -14 LUFS 3-stem mix + dual sidechain ducking + lossless video copy mux
            st_mix = await begin_stage(
                "audio_mix",
                "Mezclando pistas de audio con ducking automático y normalización -14 LUFS...",
            )
            mix_info = await asyncio.to_thread(
                mix_audio_into_video,
                video_path=video_path,
                dialogue_lines=synth_lines,
                foley_path=foley_path,
                music_path=music_path,
                target_lufs=-14.0,
            )
            mix_info["foley_prompt"] = script.foley_prompt
            if music_path is not None and script.music_prompt:
                mix_info["music_prompt"] = script.music_prompt
            if cloned_speakers:
                mix_info["voice_cloned_speakers"] = cloned_speakers
            mix_info["lipsync_applied"] = lipsync_applied
            mix_info["lipsync_frames"] = lipsync_frames
            mix_info["sync_checks"] = checks
            if on_camera_lines and not lipsync_applied:
                mix_info["lipsync_warning"] = lipsync_reason
            elif any(row["issues"] for row in checks):
                mix_info["lipsync_warning"] = "partial_sync"
            elif ambiguous_frames >= 4:
                mix_info["lipsync_warning"] = "ambiguous_speaker"
            if lipsync_applied:
                mix_info["lipsync_engine"] = "musetalk_v15"
            if upscale_info:
                mix_info["upscale"] = upscale_info
            stem_parts: list[str] = []
            if mix_info.get("has_dialogue"):
                stem_parts.append(f"{mix_info.get('dialogue_count', 0)} voces")
            if mix_info.get("has_foley"):
                stem_parts.append("Foley")
            if mix_info.get("has_music"):
                stem_parts.append("banda sonora")
            mix_label = " + ".join(stem_parts) or "audio"
            await end_stage(
                st_mix,
                "audio_mix",
                f"Audio masterizado a -14 LUFS ({mix_label}).",
                details={
                    "has_dialogue": mix_info.get("has_dialogue", False),
                    "has_foley": mix_info.get("has_foley", False),
                    "has_music": mix_info.get("has_music", False),
                    "speakers": mix_info.get("speakers", []),
                    "target_lufs": -14.0,
                },
            )
            return mix_info
        except MediaGenerationCancelledError:
            raise
        except Exception as exc:  # noqa: BLE001
            return {"mixed": False, "error": str(exc)}
        finally:
            shutil.rmtree(audio_tmp, ignore_errors=True)

    async def _run_fast_video_post_edit(
        self,
        *,
        chat: dict[str, Any],
        user_prompt: str,
        target_asset: dict[str, Any],
        target_video_path: Path,
        origin_gen: dict[str, Any] | None,
        source_scene_prompt: str | None,
        post_edit: VideoPostEditIntent,
        brain_provider: Literal["lmstudio", "ollama"] | None,
        brain_model: str | None,
        auto_route: bool = False,
        progress_callback: ProgressCallback | None,
    ) -> OrchestrationResult:
        """Execute instant chat post-edits (mute, voice/audio redub, 1080p upscale, clean ASS subtitles)
        without re-rendering Wan 2.2."""
        chat_id = str(chat["id"])
        provider, model_id, post_brain_failover = await self._resolve_live_brain_for_post_edit(
            chat=chat,
            brain_provider=brain_provider,
            brain_model=brain_model,
            auto_route=auto_route or chat.get("profile_id") == AUTO_PROFILE_ID,
        )
        if provider != chat.get("brain_provider") or model_id != chat.get("brain_model"):
            self.repo.update_chat(chat_id, brain_provider=provider, brain_model=model_id)

        origin_params = (origin_gen or {}).get("params") or {}
        user_msg = self.repo.add_message(
            chat_id=chat_id,
            role="user",
            content=user_prompt.strip(),
            input_asset_id=target_asset["id"],
        )
        generation = self.repo.create_generation(
            chat_id=chat_id,
            user_message_id=user_msg["id"],
            modality="video",
            mode="video",
            brain_provider=provider,
            brain_model=model_id,
            profile_id="video_wan22",
            engine_name="video_post_edit",
            checkpoint_name="ffmpeg_post_edit",
            input_asset_id=target_asset["id"],
            params={"post_edit": True, "post_edit_summary": post_edit.summary_es},
        )
        gen_id = generation["id"]
        pipeline_t0 = time.perf_counter()
        current_stage_id: int | None = None
        current_stage_name = ""
        current_stage_t0 = pipeline_t0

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
            self.settings.ensure_data_dirs()
            work_mp4, work_rel_path = build_organized_output_path(
                data_dir=self.settings.data_path,
                category="videos_cine",
                title_or_prompt=user_prompt or "post_edicion",
                gen_id=gen_id,
                ext=".mp4",
            )
            post_tmp = self.settings.temp_dir / f"postedit_{gen_id[:10]}"
            post_tmp.mkdir(parents=True, exist_ok=True)
            try:
                await asyncio.to_thread(shutil.copy2, target_video_path, work_mp4)
                meta = await asyncio.to_thread(probe_video_metadata, work_mp4)
                cur_w = int(meta.get("width") or target_asset.get("width") or 960)
                cur_h = int(meta.get("height") or target_asset.get("height") or 544)
                cur_fps = int(meta.get("fps") or origin_params.get("fps") or 24)
                cur_dur_ms = int(meta.get("duration_ms") or target_asset.get("duration_ms") or 3000)
                cur_dur_s = max(1.0, cur_dur_ms / 1000.0)
                native_w = int(origin_params.get("native_width") or cur_w)
                native_h = int(origin_params.get("native_height") or cur_h)
                if max(native_w, native_h) > 1280:
                    scale = 960.0 / float(max(native_w, native_h))
                    native_w = snap_video_dimension(round(native_w * scale), min_dim=384, max_dim=1280)
                    native_h = snap_video_dimension(round(native_h * scale), min_dim=384, max_dim=1280)

                applied_ops: list[str] = []
                skipped_notes: list[str] = []
                active_dialogue_timeline: list[dict[str, Any]] = list(
                    origin_params.get("audio_dialogue_lines") or []
                )
                redub_info: dict[str, Any] = {}
                upscale_info: dict[str, Any] = {}
                subtitles_burned = False
                subtitle_count = 0
                audio_stripped = False

                # 1. Instant lossless audio removal
                if post_edit.strip_audio:
                    self._check_cancelled(gen_id)
                    st_mute = await begin_stage(
                        "post_edit_mute",
                        "Quitando pista de audio sin recodificar el video...",
                    )
                    muted_mp4 = post_tmp / "muted.mp4"
                    await asyncio.to_thread(
                        strip_audio_from_video,
                        video_path=work_mp4,
                        output_path=muted_mp4,
                    )
                    muted_mp4.replace(work_mp4)
                    audio_stripped = True
                    active_dialogue_timeline = []
                    applied_ops.append("audio eliminado sin pérdida")
                    await end_stage(
                        st_mute,
                        "post_edit_mute",
                        "Pista de audio eliminada instantáneamente (-c:v copy).",
                        details={"stripped": True},
                    )

                # 2. Fast voice / music / Foley replacement (or additive music bed) without re-rendering Wan 2.2
                if post_edit.replace_audio:
                    self._check_cancelled(gen_id)
                    llm_client = self.get_llm_client(provider)
                    low_p = f" {user_prompt.lower()} "
                    wants_replace_existing_audio = any(
                        cue in low_p
                        for cue in (
                            "cambia la música",
                            "cambia la musica",
                            "cámbiale la música",
                            "cambiale la musica",
                            "cambia el audio",
                            "cámbiale el audio",
                            "cambiale el audio",
                            "replace audio",
                            "change audio",
                        )
                    )
                    additive_music_only = (
                        post_edit.wants_music
                        and not post_edit.wants_voice_change
                        and not post_edit.wants_foley_only
                        and not wants_replace_existing_audio
                        and bool(self.music_client.detect_capabilities().get("available"))
                        and await asyncio.to_thread(has_audio_stream, work_mp4)
                    )
                    if additive_music_only:
                        # Blend dedicated stereo soundtrack directly UNDER existing voices/Foley at -14 LUFS
                        await self.vram.release_comfyui(free_memory=True)
                        await self.vram.prepare_for_llm(provider)
                        st_ap = await begin_stage(
                            "audio_plan",
                            "Diseñando banda sonora dedicada para mezclar bajo el audio actual...",
                        )
                        try:
                            mus_script = None
                            candidates: list[tuple[Literal["lmstudio", "ollama"], str]] = [
                                (provider, model_id),
                                *post_brain_failover,
                            ]
                            last_llm_err: Exception | None = None
                            for idx_c, (cand_prov, cand_model) in enumerate(candidates):
                                if idx_c > 0:
                                    await llm_client.unload_all()
                                    provider, model_id = cand_prov, cand_model
                                    llm_client = self.get_llm_client(provider)
                                    await self.vram.prepare_for_llm(provider)
                                try:
                                    mus_script = await plan_audio_script(
                                        client=llm_client,
                                        model_id=model_id,
                                        user_prompt=user_prompt,
                                        scene_context=source_scene_prompt
                                        or str(origin_params.get("scene_context") or ""),
                                        duration_s=cur_dur_s,
                                        wants_dialogue=False,
                                        wants_lipsync=False,
                                        wants_music=True,
                                        dedicated_music_available=True,
                                        context_length=self.settings.lmstudio_context_length,
                                    )
                                    break
                                except LLMError as exc:
                                    last_llm_err = exc
                            if mus_script is None:
                                raise last_llm_err or LLMError("No hay ningún cerebro LLM disponible.")
                        finally:
                            await llm_client.unload_all()
                        await end_stage(
                            st_ap,
                            "audio_plan",
                            "Dirección musical lista.",
                            details={"music_prompt": mus_script.music_prompt},
                        )

                        st_mus = await begin_stage(
                            "audio_music",
                            "Componiendo banda sonora dedicada en estéreo (MusicGen-Stereo-Medium)...",
                        )
                        cand_music = post_tmp / "music_layer.wav"
                        mus_res = await self.music_client.generate_soundtrack(
                            prompt=mus_script.music_prompt,
                            duration_s=cur_dur_s,
                            output_path=cand_music,
                            seed=secrets.randbelow(2_147_483_000) + 1,
                        )
                        if mus_res.get("generated") and cand_music.exists() and cand_music.stat().st_size > 44:
                            await end_stage(
                                st_mus,
                                "audio_music",
                                f"Banda sonora dedicada lista ({mus_res.get('duration_s', round(cur_dur_s, 1))}s estéreo).",
                                details={
                                    "engine": "musicgen_stereo_medium",
                                    "music_prompt": mus_script.music_prompt,
                                    "vram_peak_mb": int(mus_res.get("vram_peak_mb") or 0),
                                },
                            )
                            st_mix = await begin_stage(
                                "audio_mix",
                                "Mezclando banda sonora bajo el audio actual con ducking y -14 LUFS...",
                            )
                            redub_info = await asyncio.to_thread(
                                mix_music_under_existing_audio,
                                video_path=work_mp4,
                                music_path=cand_music,
                                target_lufs=-14.0,
                            )
                            redub_info["music_prompt"] = mus_script.music_prompt
                            redub_info["has_dialogue"] = bool(
                                origin_params.get("audio_has_dialogue") or active_dialogue_timeline
                            )
                            redub_info["has_foley"] = bool(origin_params.get("audio_has_foley", True))
                            await end_stage(
                                st_mix,
                                "audio_mix",
                                "Banda sonora integrada bajo el audio existente a -14 LUFS (-c:v copy).",
                                details={"has_music": True, "preserved_existing_audio": True, "target_lufs": -14.0},
                            )
                            applied_ops.append("banda sonora dedicada mezclada bajo las voces (-14 LUFS)")
                        else:
                            await end_stage(
                                st_mus,
                                "audio_music",
                                "Banda sonora omitida (motor no disponible).",
                                status="skipped",
                            )
                            skipped_notes.append("banda sonora no disponible")
                    else:
                        if (
                            not active_dialogue_timeline
                            and post_edit.wants_voice_change
                            and await asyncio.to_thread(has_audio_stream, work_mp4)
                        ):
                            asr_cues = await transcribe_video_subtitles_offline(
                                video_path=work_mp4,
                                runtime_python=self.settings.comfyui_python,
                            )
                            active_dialogue_timeline = [
                                {
                                    "speaker_id": "hablante",
                                    "text": c.text,
                                    "start_s": c.start_s,
                                    "end_s": c.end_s,
                                    "on_camera": False,
                                }
                                for c in asr_cues
                            ]

                        wants_dialogue = (not post_edit.wants_foley_only) and (
                            post_edit.wants_voice_change or bool(active_dialogue_timeline)
                        )
                        prompt_audio = detect_audio_intent(user_prompt)
                        orig_on_camera = any(
                            bool(row.get("on_camera"))
                            for row in active_dialogue_timeline
                            if isinstance(row, dict)
                        )
                        asked_off_camera = any(
                            cue in low_p for cue in ("voz en off", "narrador", "narradora", "voiceover")
                        )
                        wants_lipsync = bool(
                            wants_dialogue
                            and (not asked_off_camera)
                            and (orig_on_camera or prompt_audio.wants_lipsync)
                        )
                        override_intent = AudioIntent(
                            enabled=True,
                            wants_foley=True,
                            wants_dialogue=wants_dialogue,
                            wants_lipsync=wants_lipsync,
                            wants_music=post_edit.wants_music,
                            reason=f"Post-edición de audio ({post_edit.summary_es})",
                        )
                        redub_ctx = source_scene_prompt or str(origin_params.get("scene_context") or "")
                        existing_texts = [
                            str(row.get("text") or "").strip()
                            for row in active_dialogue_timeline
                            if isinstance(row, dict) and str(row.get("text") or "").strip()
                        ]
                        if wants_dialogue and existing_texts:
                            redub_ctx = (
                                f"EXISTING SPOKEN LINES TO PRESERVE (re-perform these exact Spanish lines "
                                f"with the newly requested voice/tone unless user asked for new text): "
                                f"{' | '.join(existing_texts)}\nSCENE: {redub_ctx[:320]}"
                            ).strip()

                        redub_info = await self._apply_autonomous_video_audio(
                            gen_id=gen_id,
                            video_path=work_mp4,
                            duration_s=cur_dur_s,
                            user_prompt=user_prompt,
                            scene_context=redub_ctx,
                            llm_client=llm_client,
                            provider=provider,
                            model_id=model_id,
                            width=cur_w,
                            height=cur_h,
                            allow_upscale=False,
                            audio_intent_override=override_intent,
                            chat_id=chat_id,
                            allow_voice_clone=(not post_edit.wants_voice_change),
                            begin_stage=begin_stage,
                            end_stage=end_stage,
                        )
                        if redub_info.get("mixed"):
                            active_dialogue_timeline = list(redub_info.get("dialogue_timeline") or [])
                            stem_names: list[str] = []
                            if redub_info.get("has_dialogue"):
                                stem_names.append("nueva voz")
                            if redub_info.get("has_foley"):
                                stem_names.append("ambiente")
                            if redub_info.get("has_music"):
                                stem_names.append("banda sonora")
                            applied_ops.append(f"{' + '.join(stem_names) or 'nuevo audio'} (-14 LUFS)")
                        else:
                            skipped_notes.append("audio no pudo regenerarse (motores no disponibles)")

                # 3. Fast 2x SPAN 1080p neural upscale preserving current audio losslessly
                if post_edit.upscale_1080p:
                    self._check_cancelled(gen_id)
                    if max(cur_w, cur_h) >= 1440:
                        st_hd = await begin_stage(
                            "video_upscale",
                            f"Verificando resolución actual ({cur_w}×{cur_h})...",
                        )
                        await end_stage(
                            st_hd,
                            "video_upscale",
                            f"El video ya estaba en calidad HD/1080p ({cur_w}×{cur_h}).",
                            status="skipped",
                            details={"width": cur_w, "height": cur_h, "already_hd": True},
                        )
                        skipped_notes.append(f"ya estaba en HD ({cur_w}×{cur_h})")
                    else:
                        has_aud = await asyncio.to_thread(has_audio_stream, work_mp4)
                        upscale_info = await self._apply_autonomous_video_upscale(
                            gen_id=gen_id,
                            video_path=work_mp4,
                            user_prompt=user_prompt,
                            width=cur_w,
                            height=cur_h,
                            preserve_audio=has_aud,
                            bypass_policy=True,
                            begin_stage=begin_stage,
                            end_stage=end_stage,
                        )
                        if upscale_info.get("upscaled"):
                            cur_w = int(upscale_info.get("width") or cur_w)
                            cur_h = int(upscale_info.get("height") or cur_h)
                            applied_ops.append(f"reescalado a {cur_w}×{cur_h} (SPAN 2×)")
                        else:
                            skipped_notes.append("reescalado 1080p omitido")

                # 4. Clean cinema-grade ASS subtitles (at final resolution, lossless audio copy)
                if post_edit.add_subtitles:
                    self._check_cancelled(gen_id)
                    st_sub = await begin_stage(
                        "post_edit_subtitles",
                        "Generando e incrustando subtítulos cinematográficos limpios (ASS)...",
                    )
                    cues: list[SubtitleCue] = []
                    sub_source = ""
                    if post_edit.explicit_subtitle_texts:
                        cues = build_subtitles_from_texts(
                            post_edit.explicit_subtitle_texts,
                            duration_s=cur_dur_s,
                        )
                        sub_source = "texto_usuario"
                    elif active_dialogue_timeline:
                        cues = build_subtitles_from_dialogue_timeline(
                            active_dialogue_timeline,
                            duration_s=cur_dur_s,
                        )
                        sub_source = "guion_guardado"
                    elif await asyncio.to_thread(has_audio_stream, work_mp4):
                        cues = await transcribe_video_subtitles_offline(
                            video_path=work_mp4,
                            runtime_python=self.settings.comfyui_python,
                        )
                        sub_source = "transcripcion_offline"

                    if cues:
                        sub_mp4 = post_tmp / "subtitled.mp4"
                        await asyncio.to_thread(
                            burn_subtitles_into_video,
                            video_path=work_mp4,
                            output_path=sub_mp4,
                            cues=cues,
                            width=cur_w,
                            height=cur_h,
                        )
                        sub_mp4.replace(work_mp4)
                        subtitles_burned = True
                        subtitle_count = len(cues)
                        applied_ops.append(f"subtítulos limpios ({subtitle_count} líneas)")
                        await end_stage(
                            st_sub,
                            "post_edit_subtitles",
                            f"Subtítulos limpios integrados ({subtitle_count} líneas · {sub_source}).",
                            details={
                                "cue_count": subtitle_count,
                                "source": sub_source,
                                "width": cur_w,
                                "height": cur_h,
                            },
                        )
                    else:
                        skipped_notes.append(
                            'sin diálogo detectado para subtitular (escribe el texto entre comillas, ej. ponle subtítulos "...")'
                        )
                        await end_stage(
                            st_sub,
                            "post_edit_subtitles",
                            "No se encontró diálogo hablado para subtitular automáticamente.",
                            status="skipped",
                            details={"cue_count": 0},
                        )

                final_meta = await asyncio.to_thread(probe_video_metadata, work_mp4)
                cur_w = int(final_meta.get("width") or cur_w)
                cur_h = int(final_meta.get("height") or cur_h)
                cur_fps = int(final_meta.get("fps") or cur_fps)
                cur_dur_ms = int(final_meta.get("duration_ms") or cur_dur_ms)
                final_bytes = work_mp4.read_bytes()
                final_sha = hashlib.sha256(final_bytes).hexdigest()
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)

                output_asset = self.repo.create_asset(
                    chat_id=chat_id,
                    role="output",
                    asset_type="video",
                    file_path=work_rel_path,
                    original_filename=work_mp4.name,
                    mime_type="video/mp4",
                    width=cur_w,
                    height=cur_h,
                    duration_ms=cur_dur_ms,
                    size_bytes=len(final_bytes),
                    sha256=final_sha,
                )
                reply_parts: list[str] = []
                if applied_ops:
                    reply_parts.append(
                        f"Post-edición rápida aplicada sin regenerar el video: {', '.join(applied_ops)} "
                        f"({cur_w}×{cur_h} · {cur_dur_ms / 1000.0:.1f}s @ {cur_fps} fps · {total_ms / 1000.0:.1f}s)."
                    )
                if skipped_notes:
                    reply_parts.append("Nota: " + "; ".join(skipped_notes) + ".")
                assistant_reply = " ".join(reply_parts) or "Post-edición rápida completada."
                assistant_msg = self.repo.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=assistant_reply,
                )

                post_params: dict[str, Any] = {
                    "modality": "video",
                    "video_mode": "post_edit",
                    "post_edit": True,
                    "rain_continuity": bool(origin_params.get("rain_continuity")),
                    "rain_level": origin_params.get("rain_level", 0),
                    "scene_request": origin_params.get("scene_request", {}),
                    "post_edit_ops": applied_ops,
                    "source_video_asset_id": target_asset["id"],
                    "video_engine": origin_params.get("video_engine") or "wan22_a14b_cine",
                    "native_width": native_w,
                    "native_height": native_h,
                    "actual_width": cur_w,
                    "actual_height": cur_h,
                    "base_fps": origin_params.get("base_fps") or cur_fps,
                    "fps": cur_fps,
                    "duration_s": round(cur_dur_ms / 1000.0, 2),
                    "video_upscaled": bool(
                        upscale_info.get("upscaled")
                        or origin_params.get("video_upscaled")
                        or max(cur_w, cur_h) >= 1440
                    ),
                    "subtitles_burned": subtitles_burned,
                    "subtitle_count": subtitle_count,
                    "audio_stripped": audio_stripped,
                }
                if source_scene_prompt:
                    post_params["scene_context"] = source_scene_prompt[:320]
                if active_dialogue_timeline:
                    post_params["audio_dialogue_lines"] = active_dialogue_timeline
                    if redub_info.get("sync_checks"):
                        post_params["sync_checks"] = redub_info["sync_checks"]
                    elif not redub_info.get("dialogue_timeline") and origin_params.get("sync_checks"):
                        post_params["sync_checks"] = origin_params["sync_checks"]
                if redub_info.get("mixed"):
                    post_params["audio_mixed"] = True
                    post_params["audio_has_dialogue"] = bool(redub_info.get("has_dialogue"))
                    post_params["audio_has_foley"] = bool(redub_info.get("has_foley"))
                    post_params["audio_has_music"] = bool(redub_info.get("has_music"))
                    if redub_info.get("music_prompt"):
                        post_params["audio_music_prompt"] = redub_info["music_prompt"]
                    if redub_info.get("speakers"):
                        post_params["audio_speakers"] = redub_info["speakers"]
                    if redub_info.get("voice_cloned_speakers"):
                        post_params["audio_voice_cloned_speakers"] = redub_info["voice_cloned_speakers"]
                    post_params["audio_lufs"] = redub_info.get("target_lufs", -14.0)
                    if redub_info.get("lipsync_applied"):
                        post_params["audio_lipsync"] = True
                        post_params["audio_lipsync_frames"] = int(
                            redub_info.get("lipsync_frames") or 0
                        )

                await self._publish(gen_id, user_prompt, output_asset, post_params, progress_callback)
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                self.repo.update_generation(
                    gen_id,
                    status="completed",
                    assistant_message_id=assistant_msg["id"],
                    positive_prompt=f"Fast video post-edit: {post_edit.summary_es}",
                    params=post_params,
                    output_asset_id=output_asset["id"],
                    total_duration_ms=total_ms,
                    completed=True,
                )
                hydrated = self.repo.get_generation(gen_id)
                assert hydrated is not None
                return OrchestrationResult(
                    generation=hydrated,
                    user_message=user_msg,
                    assistant_message=assistant_msg,
                    input_asset=target_asset,
                    output_asset=output_asset,
                    total_duration_ms=total_ms,
                )
            except MediaGenerationCancelledError as exc:
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                if current_stage_id is not None:
                    await end_stage(
                        current_stage_id,
                        current_stage_name,
                        "Post-edición cancelada por el usuario.",
                        status="skipped",
                        details={"cancelled": True},
                    )
                work_mp4.unlink(missing_ok=True)
                self.repo.update_generation(
                    gen_id,
                    status="cancelled",
                    error_message=str(exc),
                    total_duration_ms=total_ms,
                    completed=True,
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
                work_mp4.unlink(missing_ok=True)
                self.repo.update_generation(
                    gen_id,
                    status="failed",
                    error_message=str(exc),
                    total_duration_ms=total_ms,
                    completed=True,
                )
                raise
            finally:
                shutil.rmtree(post_tmp, ignore_errors=True)
                self._cancel_requested_for.discard(gen_id)
                self._active_generation_id = None
                self.vram.set_owner("idle")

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

    async def _save_kaggle_video(self, gen_id, video, params, callback):
        try:
            params["kaggle_video"] = await save_final(video, gen_id)
        except (OSError, ValueError) as exc:
            params["kaggle_copy_error"] = str(exc) or "timeout"
            await _emit(callback, PipelineProgressEvent(
                generation_id=gen_id, stage="export", status="skipped",
                message="La copia en Kaggle falló. El MP4 final se guardó en el PC.",
            ))

    async def _publish(self, gen_id: str, prompt: str, asset: dict, params: dict,
                       callback: ProgressCallback | None) -> None:
        video = asset["asset_type"] == "video"
        profiles = publishing.targets(prompt, video=video, size=(asset.get("width") or 0, asset.get("height") or 0))
        if not profiles:
            return
        started = time.perf_counter()
        stage = self.repo.start_stage(generation_id=gen_id, stage_name="export")
        copies, errors = [], []
        for profile in profiles:
            label = publishing.PROFILES[profile][0]
            await _emit(callback, PipelineProgressEvent(
                generation_id=gen_id, stage="export", status="running", message=f"Exportando para {label}…"
            ))
            if gen_id in self._cancel_requested_for:
                break
            try:
                work = publishing.prepare_export(self.settings.data_path, asset, profile)
                if video:
                    self._export_task = asyncio.create_task(work)
                    copies.append(await self._export_task)
                else:
                    copies.append(await work)
            except asyncio.CancelledError:
                if gen_id not in self._cancel_requested_for:
                    raise
                break
            except Exception:
                logging.getLogger(__name__).exception("Error exportando %s para %s", asset["id"], profile)
                errors.append(profile)
            finally:
                self._export_task = None

        params["exports"] = copies
        if errors:
            params["export_errors"] = errors
        cancelled = gen_id in self._cancel_requested_for
        if cancelled:
            params["export_cancelled"] = True
        status = "cancelled" if cancelled else "failed" if errors else "completed"
        duration = int((time.perf_counter() - started) * 1000)
        self.repo.finish_stage(stage["id"], status=status, duration_ms=duration)
        await _emit(callback, PipelineProgressEvent(
            generation_id=gen_id, stage="export", status=status, stage_elapsed_ms=duration,
            message=f"Copias listas para descargar · {len(copies)} de {len(profiles)}"
        ))

    async def _export_existing(self, chat: dict, prompt: str, asset: dict | None,
                               callback: ProgressCallback | None) -> OrchestrationResult:
        chat_id = chat["id"]
        asset = asset or self.repo.get_latest_chat_output_asset(chat_id, publishing.requested_media(prompt))
        if not asset or asset["role"] == "mask":
            raise ValueError("Primero genera o selecciona el archivo que quieres exportar en este chat.")
        async with self.vram.gpu_lock:
            started = time.perf_counter()
            user = self.repo.add_message(chat_id=chat_id, role="user", content=prompt, input_asset_id=asset["id"])
            video = asset["asset_type"] == "video"
            params = {"export_only": True}
            gen_id = self.repo.create_generation(
                chat_id=chat_id, user_message_id=user["id"], input_asset_id=asset["id"],
                modality=asset["asset_type"], mode="video" if video else "t2i", engine_name="local_export",
                checkpoint_name="ffmpeg" if video else "pillow", brain_provider=chat["brain_provider"],
                brain_model=chat["brain_model"] or "", profile_id=chat["profile_id"], params=params,
            )["id"]
            self._active_generation_id = gen_id
            try:
                await self._publish(gen_id, prompt, asset, params, callback)
                self._check_cancelled(gen_id)
                count = len(params.get("exports", []))
                if not count:
                    raise ValueError("No se pudo preparar la copia. Comprueba el original y el espacio en disco.")
                assistant = self.repo.add_message(
                    chat_id=chat_id, role="assistant", content=f"Exportación local · {count} copias disponibles."
                )
                total_ms = int((time.perf_counter() - started) * 1000)
                # No output_asset_id: continuations must keep the real parent and its render settings.
                self.repo.update_generation(gen_id, status="completed", assistant_message_id=assistant["id"],
                                            params=params, total_duration_ms=total_ms, completed=True)
                return OrchestrationResult(generation=self.repo.get_generation(gen_id), user_message=user,
                                           assistant_message=assistant, input_asset=asset, total_duration_ms=total_ms)
            except Exception as exc:
                status = "cancelled" if isinstance(exc, MediaGenerationCancelledError) else "failed"
                self.repo.update_generation(gen_id, status=status, params=params, error_message=str(exc), completed=True)
                raise
            finally:
                self._active_generation_id = None
                self._cancel_requested_for.discard(gen_id)

    async def _save_series_entity_from_chat(
        self,
        *,
        chat: dict[str, Any],
        user_prompt: str,
        entity_kind: EntityKind,
        entity_name: str,
        input_asset: dict[str, Any] | None,
        source_scene_prompt: str | None,
    ) -> OrchestrationResult:
        """Persist an attached or recently generated image as a reusable Series Bible character/set."""
        chat_id = str(chat["id"])
        target_asset = (
            input_asset
            if (input_asset is not None and input_asset.get("asset_type") == "image")
            else self.repo.get_latest_chat_output_asset(chat_id, "image")
        )
        if target_asset is None:
            raise ValueError(
                "Primero genera o adjunta una imagen en este chat para guardarla en la Biblia de Serie."
            )
        img_path = self.resolve_asset_path(target_asset)
        if not img_path.exists():
            raise FileNotFoundError(f"Imagen de referencia no encontrada en disco: {img_path}")

        started = time.perf_counter()
        user_msg = self.repo.add_message(
            chat_id=chat_id,
            role="user",
            content=user_prompt.strip(),
            input_asset_id=target_asset["id"],
        )
        visual_prompt = (source_scene_prompt or "").strip()
        if not visual_prompt:
            origin = self.repo.get_asset_origin_generation(str(target_asset["id"]))
            if origin:
                visual_prompt = str(origin.get("positive_prompt") or "").strip()

        # Precompute reusable 4s breathing/sway loop on CPU (0 VRAM) for saved presenters/characters
        temp_loop: Path | None = None
        tmp_dir: Path | None = None
        try:
            if entity_kind == "character":
                w_img = int(target_asset.get("width") or 720)
                h_img = int(target_asset.get("height") or 1280)
                loop_w, loop_h = (720, 1280) if h_img >= w_img else (1280, 720)
                tmp_dir = self.settings.temp_dir / f"bible_{uuid.uuid4().hex[:8]}"
                tmp_dir.mkdir(parents=True, exist_ok=True)
                temp_loop = tmp_dir / "loop.mp4"
                await asyncio.to_thread(
                    create_presenter_studio_loop,
                    portrait_path=img_path,
                    output_path=temp_loop,
                    width=loop_w,
                    height=loop_h,
                    duration_s=4.0,
                    fps=30,
                )

            entity = self.series_bible.upsert_entity(
                name=entity_name,
                kind=entity_kind,
                visual_prompt_en=visual_prompt,
                source_image_path=img_path,
                source_loop_path=temp_loop,
                chat_id=chat_id,
            )
            cutout_ready = False
            if (
                entity_kind == "character"
                and str(target_asset.get("role") or "") != "upload"
                and re.search(r"\b(?:avatar|modelo|sin\s+fondo)\b", user_prompt, re.IGNORECASE)
            ):
                bible_dir = self.settings.data_path / "series_bible"
                bible_dir.mkdir(parents=True, exist_ok=True)
                cut_rep = await extract_avatar_cutout(
                    settings=self.settings,
                    source_image_path=img_path,
                    out_cutout_rgba=bible_dir / f"{entity.slug}_cutout.png",
                    out_neutral_rgb=bible_dir / f"{entity.slug}_neutral.png",
                )
                cutout_ready = bool(cut_rep.get("ok"))
        finally:
            if tmp_dir is not None:
                shutil.rmtree(tmp_dir, ignore_errors=True)

        kind_es = "Escenario" if entity_kind == "set" else "Personaje/Avatar"
        hint_es = (
            f"en el escenario {entity.name}"
            if entity_kind == "set"
            else f"con {entity.name} o selecciónalo en Estudio de Avatar"
        )
        assistant_msg = self.repo.add_message(
            chat_id=chat_id,
            role="assistant",
            content=(
                f"{kind_es} '{entity.name}' guardado en la Biblia de Serie"
                f"{' (recorte sin fondo listo)' if cutout_ready else (' (retrato + bucle base listos)' if entity.presenter_loop_path else '')}. "
                f"Puedes reutilizarlo en cualquier chat escribiendo '{hint_es}'."
            ),
        )
        total_ms = int((time.perf_counter() - started) * 1000)
        params = {"series_bible_saved": True, "entity": entity.model_dump()}
        gen = self.repo.create_generation(
            chat_id=chat_id,
            user_message_id=user_msg["id"],
            input_asset_id=target_asset["id"],
            modality="image",
            mode="t2i",
            engine_name="series_bible",
            checkpoint_name="sqlite",
            brain_provider=chat["brain_provider"],
            brain_model=chat["brain_model"] or "",
            profile_id=chat["profile_id"],
            params=params,
        )
        self.repo.update_generation(
            gen["id"],
            status="completed",
            assistant_message_id=assistant_msg["id"],
            params=params,
            total_duration_ms=total_ms,
            completed=True,
        )
        return OrchestrationResult(
            generation=self.repo.get_generation(gen["id"]),
            user_message=user_msg,
            assistant_message=assistant_msg,
            input_asset=target_asset,
            total_duration_ms=total_ms,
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
        creative_format: CreativeFormatId = "auto",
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

        # ── Fast Autonomous Video Post-Edit Shortcut (V3.7 — zero Wan 2.2 re-render) ──
        post_edit_target: dict[str, Any] | None = None
        post_edit_target_path: Path | None = None
        post_edit_origin_gen: dict[str, Any] | None = origin_gen
        post_edit_scene_prompt: str | None = source_scene_prompt
        if input_is_video and input_asset is not None and input_image_path is not None:
            post_edit_target = input_asset
            post_edit_target_path = input_image_path
        elif input_asset is None and mask_asset_id is None:
            latest_out = self.repo.get_latest_chat_output_asset(chat_id)
            if latest_out and latest_out.get("asset_type") == "video":
                cand_path = self.resolve_asset_path(latest_out)
                if cand_path.exists():
                    post_edit_target = latest_out
                    post_edit_target_path = cand_path
            else:
                # Even if an image came after a video, allow explicit audio/subtitle/video post-edits
                low_prompt = f" {user_prompt.lower()} "
                if any(
                    tok in low_prompt
                    for tok in ("video", "clip", "audio", "sonido", "voz", "música", "musica", "subtítulo", "subtitulo")
                ):
                    latest_vid = self.repo.get_latest_chat_video_asset(chat_id)
                    if latest_vid:
                        cand_path = self.resolve_asset_path(latest_vid)
                        if cand_path.exists():
                            post_edit_target = latest_vid
                            post_edit_target_path = cand_path
            if post_edit_target is not None:
                pe_lineage = self.repo.get_asset_scene_lineage(str(post_edit_target["id"]))
                post_edit_origin_gen = pe_lineage["origin_generation"]
                if pe_lineage["combined_scene_prompt"]:
                    post_edit_scene_prompt = str(pe_lineage["combined_scene_prompt"])

        if post_edit_target is not None and post_edit_target_path is not None:
            post_edit_intent = detect_video_post_edit_intent(
                user_prompt,
                has_video_context=True,
            )
            if post_edit_intent.is_post_edit:
                return await self._run_fast_video_post_edit(
                    chat=chat,
                    user_prompt=user_prompt,
                    target_asset=post_edit_target,
                    target_video_path=post_edit_target_path,
                    origin_gen=post_edit_origin_gen,
                    source_scene_prompt=post_edit_scene_prompt,
                    post_edit=post_edit_intent,
                    brain_provider=brain_provider,
                    brain_model=brain_model,
                    auto_route=auto_route,
                    progress_callback=progress_callback,
                )

        # Implicit edit target: "agrégale una blusa" without an attachment edits the chat's last image
        # instead of silently generating a brand-new (different) person from scratch.
        if (
            input_asset is None
            and not mask_asset_id
            and modality == "image"
            and creative_format in ("auto", "image")
            and looks_like_image_edit_command(user_prompt)
        ):
            latest_img = self.repo.get_latest_chat_output_asset(chat_id, "image")
            if latest_img is not None:
                cand_img_path = self.resolve_asset_path(latest_img)
                if cand_img_path.exists():
                    input_asset = latest_img
                    input_asset_id = str(latest_img["id"])
                    input_image_path = cand_img_path
                    implicit_lineage = self.repo.get_asset_scene_lineage(input_asset_id)
                    origin_gen = implicit_lineage["origin_generation"]
                    if implicit_lineage["combined_scene_prompt"]:
                        source_scene_prompt = str(implicit_lineage["combined_scene_prompt"])

        if not mask_asset_id and publishing.export_only(user_prompt):
            return await self._export_existing(chat, user_prompt, input_asset, progress_callback)

        known_entities = self.series_bible.list_entities()
        known_entity_names = tuple(e.name for e in known_entities)
        if not mask_asset_id and not input_is_video and self._lora_trainer_starter is not None:
            lora_target = detect_train_lora_command(user_prompt, known_entities)
            if lora_target is not None:
                started_t = time.perf_counter()
                user_msg_l = self.repo.add_message(
                    chat_id=chat_id,
                    role="user",
                    content=user_prompt.strip(),
                )
                lora_st = self._lora_trainer_starter(lora_target.slug)
                assistant_msg_l = self.repo.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=(
                        f"Entrenamiento LoRA iniciado para **{lora_target.name}** "
                        f"({lora_st.get('dataset_total', 12)} ángulos + {lora_st.get('total_steps', 280)} pasos en "
                        f"`{lora_st.get('checkpoint_name', 'SDXL')}`). "
                        "Sigue el progreso en vivo desde **Biblia → Elenco** o en **Estilo: Estudio de Avatar**."
                    ),
                )
                params_l = {
                    "lora_training_started": True,
                    "avatar_slug": lora_target.slug,
                    "avatar_name": lora_target.name,
                    "lora_status": lora_st,
                }
                gen_l = self.repo.create_generation(
                    chat_id=chat_id,
                    user_message_id=user_msg_l["id"],
                    modality="image",
                    mode="t2i",
                    engine_name="avatar_lora_trainer",
                    checkpoint_name=str(lora_st.get("checkpoint_name") or ""),
                    brain_provider=chat["brain_provider"],
                    brain_model=chat["brain_model"] or "",
                    profile_id=chat["profile_id"],
                    params=params_l,
                )
                total_ms_l = int((time.perf_counter() - started_t) * 1000)
                self.repo.update_generation(
                    gen_l["id"],
                    status="completed",
                    assistant_message_id=assistant_msg_l["id"],
                    params=params_l,
                    total_duration_ms=total_ms_l,
                    completed=True,
                )
                return OrchestrationResult(
                    generation=self.repo.get_generation(gen_l["id"]),
                    user_message=user_msg_l,
                    assistant_message=assistant_msg_l,
                    input_asset=None,
                    output_asset=None,
                    total_duration_ms=total_ms_l,
                )

        save_entity_cmd = detect_explicit_save_entity_command(
            user_prompt,
            has_input_image=(input_image_path is not None and not input_is_video),
        )
        if (
            save_entity_cmd is not None
            and not mask_asset_id
            and not input_is_video
            and not detect_series_or_educational_request(
                user_prompt,
                has_input_media=False,
                known_entity_names=known_entity_names,
            ).enabled
        ):
            return await self._save_series_entity_from_chat(
                chat=chat,
                user_prompt=user_prompt,
                entity_kind=save_entity_cmd[0],
                entity_name=save_entity_cmd[1],
                input_asset=input_asset,
                source_scene_prompt=source_scene_prompt,
            )

        effective_overrides: dict[str, Any] = dict(param_overrides or {})
        auto_route_reason = ""
        fallback_brain_model: str | None = None
        brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]] = []
        if auto_route:
            ollama_models, lms_models = await self._list_live_brain_models()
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
                preferred_lmstudio_model=self.settings.lmstudio_default_model,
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
                known_entity_names=known_entity_names,
                creative_format=creative_format,
            )
            if not route.brain_model and not self.settings.kronos_kaggle:
                raise ValueError(
                    "No hay ningún cerebro LLM disponible en Ollama ni en LM Studio. "
                    "Inicia uno de los servidores o instala al menos un modelo."
                )
            modality = route.modality
            provider = route.brain_provider
            model_id = route.brain_model
            fallback_brain_model = route.fallback_brain_model
            brain_failover_chain = self._build_brain_failover_chain(
                primary_provider=provider,
                primary_model=model_id,
                preferred_fallback=fallback_brain_model,
                ollama_models=ollama_models,
                lms_models=lms_models,
                needs_vision=(input_image_path is not None or input_is_video),
            )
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
            if not self.settings.kronos_kaggle:
                ollama_models, lms_models = await self._list_live_brain_models()
                active_list = ollama_models if provider == "ollama" else lms_models
                other_provider: Literal["lmstudio", "ollama"] = (
                    "lmstudio" if provider == "ollama" else "ollama"
                )
                other_list = lms_models if other_provider == "lmstudio" else ollama_models
                if not model_id:
                    if active_list:
                        model_id = self._pick_live_model(
                            active_list,
                            preferred=(
                                self.settings.ollama_default_model
                                if provider == "ollama"
                                else self.settings.lmstudio_default_model
                            ),
                            needs_vision=(input_image_path is not None or input_is_video),
                        )
                    elif other_list:
                        provider = other_provider
                        model_id = self._pick_live_model(
                            other_list,
                            needs_vision=(input_image_path is not None or input_is_video),
                        )
                elif active_list and not any(str(m.get("id")) == model_id for m in active_list):
                    # Selected model was deleted from this provider -> auto-heal to an installed model
                    model_id = self._pick_live_model(
                        active_list,
                        needs_vision=(input_image_path is not None or input_is_video),
                    )
                elif not active_list and other_list:
                    # Selected provider went offline or empty -> switch to the other live provider
                    provider = other_provider
                    model_id = self._pick_live_model(
                        other_list,
                        needs_vision=(input_image_path is not None or input_is_video),
                    )
                if model_id:
                    brain_failover_chain = self._build_brain_failover_chain(
                        primary_provider=provider,
                        primary_model=model_id,
                        preferred_fallback=None,
                        ollama_models=ollama_models,
                        lms_models=lms_models,
                        needs_vision=(input_image_path is not None or input_is_video),
                    )

        if self.settings.kronos_kaggle:
            provider, model_id = "ollama", self.settings.ollama_default_model
            fallback_brain_model = None
            brain_failover_chain = []
            auto_route_reason = "Kaggle T4 · Ollama CPU"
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
        explicit_new_avatar = is_explicit_new_avatar_creation(user_prompt)
        auto_trained_avatar_cfg = (
            detect_trained_avatar_shoot_request(user_prompt, known_entities, self.settings)
            if (
                auto_route
                and creative_format == "auto"
                and not explicit_new_avatar
                and not is_video
                and input_image_path is None
                and not input_is_video
                and mask_asset_id is None
                and not self.settings.kronos_kaggle
                and not detect_chat_story_request(
                    user_prompt,
                    force_format="auto",
                    has_input_media=False,
                    has_mask=False,
                ).enabled
                and not detect_viral_challenge_request(
                    user_prompt,
                    force_format="auto",
                ).enabled
                and not detect_series_or_educational_request(
                    user_prompt,
                    has_input_media=False,
                    known_entity_names=known_entity_names,
                ).enabled
            )
            else None
        )
        auto_avatar_studio = (
            auto_route
            and creative_format == "auto"
            and auto_trained_avatar_cfg is None
            and input_image_path is None
            and not input_is_video
            and detect_avatar_studio_auto_request(user_prompt)
        )
        if (
            (creative_format == "avatar_studio" or auto_avatar_studio or auto_trained_avatar_cfg is not None)
            and not input_is_video
            and mask_asset_id is None
            and not self.settings.kronos_kaggle
        ):
            if auto_trained_avatar_cfg is not None and creative_format == "auto":
                avatar_cfg = auto_trained_avatar_cfg
            else:
                raw_av_cfg = effective_overrides.get("avatar_studio")
                avatar_cfg = parse_avatar_studio_config(
                    raw_av_cfg if isinstance(raw_av_cfg, dict) else None,
                    user_prompt,
                )
                if auto_avatar_studio and explicit_new_avatar and not avatar_cfg.avatar_slug:
                    avatar_cfg = avatar_cfg.model_copy(update={"create_new_reference": True})
            return await run_avatar_studio_pipeline(
                self,
                chat=chat,
                user_prompt=user_prompt,
                avatar_config=avatar_cfg,
                provider=provider,
                model_id=model_id,
                brain_failover_chain=brain_failover_chain,
                input_asset=input_asset,
                quality_preset=quality_preset,
                progress_callback=progress_callback,
            )

        if (
            not input_is_video
            and mask_asset_id is None
            and not self.settings.kronos_kaggle
            and (creative_format == "social_photo" or (auto_route and creative_format == "auto"))
        ):
            social_intent = detect_social_photo_request(
                user_prompt,
                force_format=creative_format,
                has_mask=False,
                input_is_video=False,
            )
            if social_intent.enabled:
                return await run_social_photo_pipeline(
                    self,
                    chat=chat,
                    user_prompt=user_prompt,
                    social_intent=social_intent,
                    provider=provider,
                    model_id=model_id,
                    brain_failover_chain=brain_failover_chain,
                    input_asset=input_asset,
                    input_image_path=input_image_path,
                    quality_preset=quality_preset,
                    progress_callback=progress_callback,
                )

        if (
            not input_is_video
            and mask_asset_id is None
            and not self.settings.kronos_kaggle
            and (creative_format == "chat_story" or (auto_route and creative_format == "auto"))
        ):
            chat_intent = detect_chat_story_request(
                user_prompt,
                force_format=creative_format,
                has_input_media=(input_image_path is not None),
                has_mask=False,
            )
            # Seamless "Parte 2 / continúa la historia" auto-detection when this chat's active season is a chat_story!
            if not chat_intent.enabled and creative_format == "auto":
                cont_eps = self.series_bible.find_series_for_continuation(user_prompt, chat_id=chat_id)
                probe_cont = detect_chat_story_request(
                    user_prompt,
                    force_format="chat_story",
                    has_input_media=(input_image_path is not None),
                    has_mask=False,
                )
                if cont_eps and cont_eps[-1].format_kind == "chat_story" and probe_cont.is_continuation:
                    chat_intent = probe_cont
            if chat_intent.enabled:
                return await run_chat_story_pipeline(
                    self,
                    chat=chat,
                    user_prompt=user_prompt,
                    chat_intent=chat_intent,
                    provider=provider,
                    model_id=model_id,
                    brain_failover_chain=brain_failover_chain,
                    preferred_image_engine=image_engine,
                    progress_callback=progress_callback,
                )

        if (
            not input_is_video
            and mask_asset_id is None
            and not self.settings.kronos_kaggle
            and (creative_format == "viral_challenge" or (auto_route and creative_format == "auto"))
        ):
            challenge_intent = detect_viral_challenge_request(
                user_prompt,
                force_format=creative_format,
                has_input_media=(input_image_path is not None),
                has_mask=False,
            )
            if challenge_intent.enabled:
                return await run_viral_challenge_pipeline(
                    self,
                    chat=chat,
                    user_prompt=user_prompt,
                    challenge_intent=challenge_intent,
                    provider=provider,
                    model_id=model_id,
                    brain_failover_chain=brain_failover_chain,
                    progress_callback=progress_callback,
                )

        if (
            creative_format in ("auto", "series_tutorial")
            and (creative_format == "series_tutorial" or (auto_route and is_video))
            and not input_is_video
            and mask_asset_id is None
            and not self.settings.kronos_kaggle
        ):
            series_intent = detect_series_or_educational_request(
                user_prompt,
                has_input_media=(input_image_path is not None),
                input_is_video=False,
                has_mask=False,
                known_entity_names=known_entity_names,
            )
            if creative_format == "series_tutorial" and not series_intent.enabled:
                series_intent = series_intent.model_copy(
                    update={
                        "enabled": True,
                        "reason": "Formato Tutorial / Serie seleccionado explícitamente",
                    }
                )
            if series_intent.enabled:
                return await run_hybrid_series_pipeline(
                    self,
                    chat=chat,
                    user_prompt=user_prompt,
                    series_intent=series_intent,
                    provider=provider,
                    model_id=model_id,
                    brain_failover_chain=brain_failover_chain,
                    preferred_image_engine=image_engine,
                    video_engine=video_engine,
                    quality_preset=quality_preset or "fast",
                    input_asset_id=input_asset_id,
                    input_image_path=input_image_path,
                    progress_callback=progress_callback,
                )

        if input_asset is None and not mask_asset_id:
            destinations = publishing.targets(user_prompt, video=is_video)
            if destinations and destinations[0] != "web":
                aspect = {"vertical": "portrait", "feed": "portrait"}.get(destinations[0], destinations[0])
                effective_overrides.setdefault("aspect_ratio", aspect)
        identity_asset = None
        if is_video:
            source = input_asset
            if source is None and reuse_character(user_prompt):
                source = self.repo.get_latest_chat_video_asset(chat_id)
            identity_asset = self._character_reference(chat_id, source)
        identity_path = self.resolve_asset_path(identity_asset) if identity_asset else None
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
        if self.settings.kronos_kaggle and is_video:
            effective_video_engine = "wan22_a14b_cine"
            auto_keyframe_t2v = input_image_path is None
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
            # Always prefer native pre-upscale Wan 2.2 dimensions so continuing from a 1080p
            # upscaled clip never feeds 1920x1088 directly into Wan 2.2 (prevents VRAM OOM).
            parent_w = (
                origin_params.get("native_width")
                or (origin_params.get("width") if origin_params.get("video_upscaled") else None)
                or (input_asset or {}).get("width")
                or origin_params.get("actual_width")
                or origin_params.get("width")
            )
            parent_h = (
                origin_params.get("native_height")
                or (origin_params.get("height") if origin_params.get("video_upscaled") else None)
                or (input_asset or {}).get("height")
                or origin_params.get("actual_height")
                or origin_params.get("height")
            )
            if parent_w and parent_h and max(int(parent_w), int(parent_h)) > 1280:
                scale = 960.0 / float(max(int(parent_w), int(parent_h)))
                parent_w = snap_video_dimension(round(int(parent_w) * scale), min_dim=384, max_dim=1280)
                parent_h = snap_video_dimension(round(int(parent_h) * scale), min_dim=384, max_dim=1280)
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
            sdxl_intent_check = analyze_prompt_intent(
                user_prompt,
                mode="edit" if input_image_path is not None else "t2i",
                has_mask=(mask_asset_id is not None),
            )
            resolved_checkpoint = self.settings.select_sdxl_checkpoint(
                prefer_adult=bool(sdxl_intent_check.wants_nude_or_undress),
                preferred_checkpoint=checkpoint_name or "",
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
            prepared_audio: PreparedAudio | None = None
            cast_check: dict[str, Any] = {}
            scene_check: dict[str, str] = {}
            sides: dict[str, str] = {}
            separate = (is_video and expects_pair(user_prompt) and guard_distance(user_prompt)
                        and detect_audio_intent(user_prompt).wants_lipsync)
            anchors: dict[str, int] = {}
            check_color = not any(cue in user_prompt.lower() for cue in (
                "atardecer", "amanecer", "anochece", "relámpago", "destello", "flash",
                "cambio de luz", "cambia de color", "timelapse", "fundido",
            ))
            audio_dir = self.settings.temp_dir / f"audio_{gen_id[:10]}"

            async def validate_cast(image: Path | None, size: tuple[int, int]) -> dict:
                if not image or not detect_audio_intent(user_prompt).wants_lipsync:
                    return {}
                result = await asyncio.to_thread(check_opening, self.settings, image, identity_path, size)
                if result:
                    result["expected"] = 2 if expects_pair(user_prompt) else 1
                    gap = result.get("nose_gap")
                    result["too_close"] = separate and gap is not None and gap < 0.45
                return result

            async def review_opening(media, size: tuple[int, int]) -> tuple[dict, dict]:
                image = media.output_path
                cast = await validate_cast(image, size)
                if (cast.get("expected") == cast.get("faces") == 2 and len(cast["usable"]) < 2
                        and not any(detect_video_framing_guards(user_prompt)[:2])
                        and not cast.get("too_close") and media.width and media.height):
                    rect = dialogue_crop((media.width, media.height), size, cast.get("boxes", []))
                    if rect:
                        with tempfile.TemporaryDirectory(dir=image.parent) as trial:
                            framed = Path(trial) / image.name
                            with Image.open(image) as original:
                                original.crop(rect).resize(original.size, Image.Resampling.LANCZOS).save(framed)
                            check = await validate_cast(framed, size)
                            if len(check.get("usable", [])) == 2 and better_opening(cast, check):
                                with framed.open("rb") as handle:
                                    media.sha256 = hashlib.file_digest(handle, "sha256").hexdigest()
                                media.size_bytes = framed.stat().st_size
                                framed.replace(image)
                                cast = {**check, "framing_crop": rect}
                wetness = (rain and cast.get("boxes") and cast["faces"] == cast["expected"]
                           and len(cast["usable"]) == cast["expected"])
                observed = {}
                if scene or wetness:
                    try:
                        models = await llm_client.list_models()
                        if any(m.id == model_id and m.supports_vision for m in models):
                            self._check_cancelled(gen_id)
                            await self.vram.prepare_for_llm(provider)
                            observed, rain_check = await inspect_opening(
                                llm_client, model_id, image, scene, cast["boxes"] if wetness else [],
                            )
                            if wetness:
                                cast["rain"] = rain_check
                    except (OSError, LLMError, ValueError, TimeoutError):
                        pass
                for key in ("time", "place"):
                    if key in scene:
                        observed.setdefault(key, "unavailable")
                return cast, observed

            async def verify_setting(video: Path) -> dict:
                if not scene.get("place") or scene_check.get("place") == "unavailable":
                    return {}
                self._check_cancelled(gen_id)
                try:
                    if not scene_check:
                        models = await llm_client.list_models()
                        if not any(m.id == model_id and m.supports_vision for m in models):
                            return {"place": "unavailable"}
                    await self.vram.prepare_for_llm(provider)
                    return await inspect_setting_strip(llm_client, model_id, video, scene, self.settings.temp_dir)
                except (OSError, LLMError, ValueError, TimeoutError, subprocess.SubprocessError):
                    return {"place": "unavailable"}

            def bind_cast(sides: dict[str, str]) -> dict[str, int]:
                if not cast_check:
                    return {}
                known = face_anchors(cast_check, sides, user_prompt)
                if prepared_audio:
                    names = {line.speaker_id for line in prepared_audio.lines if line.on_camera}
                    if len(names) == 1 and cast_check["faces"] == 1 and cast_check["usable"]:
                        known = {next(iter(names)): 0}
                    cast_check["unconfirmed"] = sorted(names - known.keys())
                return known

            async def prepare_dialogue(
                context: str, duration: float, fps: int, actions: list[str],
                max_frames: int = 121,
            ) -> list[float]:
                nonlocal prepared_audio
                count = len(actions)
                ends = [round(i * duration * fps / count) / fps for i in range(count)] + [duration]
                intent = detect_audio_intent(user_prompt)
                if not (intent.enabled and intent.wants_dialogue):
                    return ends
                if not self.tts_client.detect_capabilities().get("available"):
                    raise ValueError("No hay un motor de voz disponible. Se evitó generar el video sin diálogo.")
                timed_actions = [
                    f"[{ends[i]:.3f}–{ends[i+1]:.3f}s] {action}"
                    for i, action in enumerate(actions)
                ]
                request = user_prompt
                for attempt in range(2):
                    self._check_cancelled(gen_id)
                    prepared_audio = await self._prepare_audio(
                        gen_id=gen_id, user_prompt=request, scene_context=context,
                        duration_s=duration, llm_client=llm_client, model_id=model_id,
                        audio_intent=intent, can_tts=True,
                        can_music=bool(intent.wants_music and self.music_client.detect_capabilities().get("available")),
                        shot_actions=timed_actions, chat_id=chat_id, allow_voice_clone=True,
                        begin_stage=begin_stage, end_stage=end_stage,
                    )
                    if not prepared_audio.lines:
                        if not attempt and not prepared_audio.script.dialogue_lines:
                            request += "\nDevuelve también dialogue_lines con la voz solicitada y tiempos absolutos."
                            await self.vram.prepare_for_llm(provider)
                            continue
                        raise ValueError("El guion no contiene las voces solicitadas. Se evitó renderizar sin diálogo.")
                    try:
                        return await asyncio.to_thread(
                            fit_dialogue, prepared_audio, duration, count, fps, audio_dir, max_frames,
                        )
                    except DialogueTooLong:
                        if attempt or extract_quoted_texts(user_prompt):
                            raise
                        words = sum(len(line.text.split()) for line in prepared_audio.lines)
                        request += f"\nResume el diálogo en un máximo de {max(1, int(words * 0.7))} palabras."
                        await self.vram.prepare_for_llm(provider)
                return ends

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
                    nonlocal provider, model_id, llm_client, auto_route_reason
                    candidates: list[tuple[Literal["lmstudio", "ollama"], str]] = [
                        (provider, model_id),
                        *brain_failover_chain,
                    ]
                    if fallback_brain_model and (provider, fallback_brain_model) not in candidates:
                        candidates.append((provider, fallback_brain_model))

                    last_err: Exception | None = None
                    for idx_c, (cand_prov, cand_model) in enumerate(candidates):
                        if idx_c > 0:
                            if cand_prov != provider:
                                try:
                                    await llm_client.unload_all()
                                except (LLMError, OSError, TimeoutError):
                                    pass
                                provider = cand_prov
                                llm_client = self.get_llm_client(provider)
                                await self.vram.prepare_for_llm(provider)
                            model_id = cand_model
                            self.repo.update_chat(
                                chat_id,
                                brain_provider=provider,
                                brain_model=model_id,
                            )
                            if auto_route_reason:
                                auto_route_reason = (
                                    f"{auto_route_reason} (respaldo → {cand_prov}/{cand_model})"
                                )
                        try:
                            return await self.translator.translate(
                                client=llm_client,
                                model_id=model_id,
                                **kwargs,
                            )
                        except (PromptTranslationError, LLMError) as exc:
                            last_err = exc
                            continue
                    raise last_err or PromptTranslationError("No se pudo traducir con ningún cerebro disponible.")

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
                video_recipe_base = get_video_recipe(
                    str(quality_preset) if quality_preset else "fast",
                    video_engine=effective_video_engine,
                )
                rain = rain_contact_prompt(
                    user_prompt, inherited=bool(is_continuation and origin_params.get("rain_continuity")),
                    pair=expects_pair(user_prompt),
                ) if is_video else ""
                reuse_path = identity_path if not input_asset else None
                rain_level = rain_intensity(user_prompt, rain, origin_params.get("rain_level", 0) if is_continuation else 0)
                scene = scene_request(
                    user_prompt, origin_params.get("scene_request") if is_continuation else None,
                ) if is_video else {}
                if reuse_path and (self.settings.kronos_kaggle or not (
                    auto_keyframe_t2v and
                    (self.settings.comfyui_models_root / "unet" / self.settings.flux_kontext_unet).exists()
                )):
                    effective_input_image_path = reuse_path
                    auto_keyframe_t2v = False
                if auto_keyframe_t2v:
                    self._check_cancelled(gen_id)
                    kf_engine, kf_ckpt, kf_fast_lora, kf_profile = self._select_keyframe_engine(
                        user_prompt=user_prompt,
                        requested_profile=requested_profile,
                        preferred_image_engine=image_engine,
                        preferred_checkpoint=checkpoint_name,
                    )
                    keyframe_engine_used = kf_engine
                    if reuse_path:
                        kf_engine = keyframe_engine_used = "flux_kontext"
                        kf_ckpt = self.settings.flux_kontext_unet
                        kf_fast_lora = bool(self.settings.detect_local_fast_loras().get("flux_turbo_available"))
                    kf_aspect_kind = detect_video_aspect(
                        user_prompt,
                        override_aspect=str(effective_overrides.get("aspect_ratio") or "") or None,
                    )
                    kf_aspect_ratio = {"portrait": "9:16", "square": "1:1"}.get(
                        kf_aspect_kind, "16:9"
                    )
                    kf_w, kf_h = {
                        "9:16": (720, 1280),
                        "1:1": (1024, 1024),
                    }.get(kf_aspect_ratio, (1280, 720))
                    kf_has_talking = bool(detect_audio_intent(user_prompt).wants_lipsync)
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
                        "width": kf_w,
                        "height": kf_h,
                        "use_fast_lora": kf_fast_lora,
                        "detailer_mode": "off",
                        "for_video_keyframe": True,
                        "for_talking_character": kf_has_talking,
                    }
                    if effective_overrides.get("seed"):
                        kf_overrides["seed"] = effective_overrides["seed"]
                    keyframe_plan = await translate_with_fallback(
                        user_prompt=user_prompt,
                        input_image_path=reuse_path,
                        profile_id=kf_profile,
                        modality="image",
                        image_engine=kf_engine,
                        checkpoint_name=kf_ckpt,
                        quality_preset="fast",
                        param_overrides=kf_overrides,
                        context_length=self.settings.lmstudio_context_length,
                    )
                    if rain:
                        keyframe_plan.positive_prompt = rain + keyframe_plan.positive_prompt
                        if reuse_path:
                            keyframe_plan.edit_instruction = rain + keyframe_plan.edit_instruction
                    if kf_has_talking and expects_pair(user_prompt):
                        staging = (
                            "Two distinct people together, medium two-shot. Lead on left, partner on right. "
                            "Both faces nearly frontal, eyes angled toward each other, both lip corners visible. "
                        )
                        if separate:
                            staging += SPACING
                        keyframe_plan.positive_prompt = staging + keyframe_plan.positive_prompt
                        if reuse_path:
                            keyframe_plan.edit_instruction = staging + keyframe_plan.edit_instruction
                    if keyframe_plan.location_hint:
                        scene = scene_request(user_prompt, scene, keyframe_plan.location_hint)
                    guide_plan(keyframe_plan, scene)
                    if hotel_exit_turn(user_prompt, scene):
                        keyframe_plan.positive_prompt = (
                            "Street view. Open sightline between the two actors to the illuminated glass "
                            "hotel entrance directly behind them. " + keyframe_plan.positive_prompt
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
                        input_image_path=reuse_path,
                        generation_id=f"{gen_id}_kf",
                        output_dir=self.settings.outputs_dir,
                        progress_callback=forward_comfy_progress,
                    )
                    base_size = video_recipe_base.resolutions[kf_aspect_kind]
                    size = (int(effective_overrides.get("width") or base_size[0]),
                            int(effective_overrides.get("height") or base_size[1]))
                    cast_check, scene_check = await review_opening(kf_exec, size)
                    dry = [side for side, state in cast_check.get("rain", {}).items() if state == "dry"]
                    profile = cast_check.get("profiles") and "perfil" not in user_prompt.lower()
                    location_fix = scene_retry(scene, scene_check)
                    if location_fix or (cast_check and (
                            len(cast_check["usable"]) < cast_check["expected"]
                            or profile or dry or cast_check.get("too_close"))):
                        self._check_cancelled(gen_id)
                        await forward_comfy_progress(PipelineProgressEvent(
                            generation_id=gen_id, stage="keyframe_execute", status="running",
                            message="Corrigiendo el encuadre, el escenario o la iluminación antes de animar…",
                        ))
                        retry = keyframe_plan.model_copy(deep=True)
                        retry.params.seed = secrets.randbelow(9_007_199_254_740_990) + 1
                        correction = (
                            "Reframe as a balanced chest-up two-shot. Add the missing conversation partner "
                            "beside the lead. Both full faces toward camera, neither in profile. "
                            if cast_check.get("expected") == 2 else
                            "Reframe closer. Center the speaker with the full face and mouth clearly visible. "
                        )
                        if not cast_check:
                            correction = ""
                        elif len(cast_check["usable"]) >= cast_check["expected"]:
                            correction = "Keep the same cast. Both eyes and lip corners visible on each face. "
                        if cast_check.get("too_close"):
                            correction += "Place one person on each outer third, an arm's length apart. "
                        if dry:
                            correction += ("Soak the " + " and ".join(dry)
                                           + " actor's hair and clothes. Water runs off shoulders and cuffs. ")
                        if location_fix:
                            correction += location_fix + " "
                        if scene or rain:
                            await release_llm_with_recycle()
                            await self.image_engine.ensure_running()
                        retry.positive_prompt = correction + keyframe_plan.positive_prompt
                        if reuse_path:
                            retry.edit_instruction = correction + keyframe_plan.edit_instruction
                        guide_plan(retry, scene)
                        self.settings.temp_dir.mkdir(parents=True, exist_ok=True)
                        with tempfile.TemporaryDirectory(dir=self.settings.temp_dir) as trial:
                            candidate = await self.image_engine.execute(
                                plan=retry, input_image_path=reuse_path, generation_id=f"{gen_id}_cast",
                                output_dir=Path(trial), progress_callback=forward_comfy_progress,
                            )
                            check, observed = await review_opening(candidate, size)
                            improved = improves_scene(scene_check, observed)
                            better = better_opening(cast_check, check, scene_improved=improved) if cast_check else improved
                            if better and not loses_scene(scene_check, observed):
                                candidate.output_path.replace(kf_exec.output_path)
                                kf_exec = candidate.model_copy(update={
                                    "output_path": kf_exec.output_path, "relative_path": kf_exec.relative_path,
                                })
                                keyframe_plan, cast_check = retry, check
                                scene_check = observed
                        if cast_check:
                            cast_check["retried"] = True
                        if cast_check and not cast_check["usable"]:
                            raise ValueError("No hay rostros aptos para sincronizar tras corregir el encuadre. "
                                             "Se detuvo antes de generar el video.")
                    # Correct only generated exterior keyframes, before Wan and lip sync.
                    # No new diffusion pass. Validate the actual graded pixels with the same checks.
                    if (not reuse_path and night_exterior(scene)
                            and scene_check.get("time") in ("match", "mismatch", "unknown")):
                        with tempfile.TemporaryDirectory(dir=kf_exec.output_path.parent) as td:
                            graded = Path(td) / kf_exec.output_path.name
                            try:
                                ready = await asyncio.to_thread(
                                    night_candidate, kf_exec.output_path, graded, cast_check.get("boxes", []),
                                    confirmed=scene_check["time"] == "match",
                                )
                                if ready:
                                    trial = kf_exec.model_copy(update={"output_path": graded})
                                    check, observed = await review_opening(trial, size)
                                    safe = not cast_check or (check.get("faces") == cast_check["faces"]
                                            and check.get("usable") == cast_check["usable"]
                                            and better_opening(cast_check, check, scene_improved=True))
                                    if safe and observed.get("time") == "match" and not loses_scene(scene_check, observed):
                                        with graded.open("rb") as handle:
                                            digest = hashlib.file_digest(handle, "sha256").hexdigest()
                                        length = graded.stat().st_size
                                        graded.replace(kf_exec.output_path)
                                        kf_exec.size_bytes, kf_exec.sha256 = length, digest
                                        cast_check = {**cast_check, **check}
                                        scene_check = {**observed, "night_grade": "applied"}
                            except OSError:
                                scene_check["night_grade"] = "unavailable"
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
                    if identity_asset is None:
                        identity_asset, identity_path = keyframe_asset, kf_exec.output_path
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
                            "scene_request": scene,
                            "scene_check": scene_check,
                            "cast_check": cast_check,
                            "width": kf_exec.width,
                            "height": kf_exec.height,
                        },
                    )

                    # Re-prepare VRAM for VLM motion planning grounded on the freshly generated keyframe
                    self._check_cancelled(gen_id)
                    await self.vram.prepare_for_llm(provider)

                # ── Autonomous Long-Form Multi-Shot Director (10s / 15s / 30s / 60s+) ──
                base_fps = max(8, min(60, int(effective_overrides.get("fps") or video_recipe_base.fps)))
                frame_budget = snap_video_frames(int(effective_overrides.get("frames") or 121))
                if effective_video_engine == "wan22_a14b_cine":
                    frame_budget = min(frame_budget, 81)
                long_video_intent = (
                    detect_long_video_request(
                        user_prompt,
                        base_clip_duration_s=video_recipe_base.duration_s,
                        fps=base_fps,
                        frame_budget=frame_budget,
                        has_input_image=(input_image_path is not None),
                    )
                    if (is_video and not is_continuation)
                    else None
                )
                if long_video_intent is not None and long_video_intent.is_multi_shot:
                    self._check_cancelled(gen_id)
                    target_s = long_video_intent.target_duration_s
                    est_shot_s = target_s / long_video_intent.shot_count
                    master_keyframe_path: Path | None = effective_input_image_path

                    models_list = await llm_client.list_models()
                    model_meta = next((m for m in models_list if m.id == model_id), None)
                    director_has_vision = bool(
                        master_keyframe_path is not None
                        and model_meta is not None
                        and model_meta.supports_vision
                    )
                    scene_text_low = f" {user_prompt} {source_scene_prompt or ''} ".lower()
                    is_nude_scene = any(cue in scene_text_low for cue in UNDRESS_OR_NUDE_CUES)
                    flux_ready_for_cuts = (
                        self.settings.comfyui_models_root / "unet" / self.settings.flux_kontext_unet
                    ).exists()
                    allow_angle_cuts = bool(
                        long_video_intent.allow_angle_cuts
                        and not self.settings.kronos_kaggle
                        and flux_ready_for_cuts
                        and (not is_nude_scene)
                        and master_keyframe_path is not None
                    )

                    st_dir = await begin_stage(
                        "director_plan",
                        f"Director autónomo planificando {long_video_intent.shot_count} tomas coherentes (~{round(long_video_intent.shot_count * est_shot_s)}s)...",
                    )
                    storyboard = await plan_video_storyboard(
                        client=llm_client,
                        model_id=model_id,
                        user_prompt=user_prompt,
                        shot_count=long_video_intent.shot_count,
                        clip_duration_s=est_shot_s,
                        input_image_path=master_keyframe_path,
                        has_vision=director_has_vision,
                        allow_angle_cuts=allow_angle_cuts,
                        source_scene_prompt=source_scene_prompt,
                        context_length=self.settings.lmstudio_context_length,
                    )
                    storyboard.scene_bible = anchor(storyboard.scene_bible, scene)
                    await end_stage(
                        st_dir,
                        "director_plan",
                        f"Storyboard listo: {len(storyboard.shots)} tomas con Biblia de Escena bloqueada.",
                        details={
                            "shot_count": len(storyboard.shots),
                            "target_duration_s": long_video_intent.target_duration_s,
                            "scene_bible": storyboard.scene_bible,
                            "recovered_shots": storyboard.recovered_shots,
                        },
                    )

                    self._check_cancelled(gen_id)
                    boundaries = await prepare_dialogue(
                        storyboard.scene_bible, target_s, base_fps,
                        [s.action_es for s in storyboard.shots], frame_budget,
                    )
                    if self.settings.kronos_kaggle and prepared_audio and prepared_audio.script.music_prompt:
                        prepared_audio.music_task = asyncio.create_task(self.music_client.generate_soundtrack(
                            prompt=prepared_audio.script.music_prompt, duration_s=target_s,
                            output_path=audio_dir / "music.wav", seed=secrets.randbelow(2_147_483_000) + 1,
                        ))
                    sides = stage_cast(
                        prepared_audio, user_prompt, directed=auto_keyframe_t2v
                    ) if prepared_audio else {}
                    automatic_exchange = not re.search(
                        r"\b(?:(?:toma|plano|escena)\s+\d+|contraplano|de perfil|a c[aá]mara|"
                        r"(?:mira|mirando) a la c[aá]mara|camina|corre|sale|se aleja|gira)\b",
                        user_prompt, re.IGNORECASE,
                    )
                    failed_strategies: set[str] = set()
                    has_exchange = bool(prepared_audio and len({
                        line.speaker_id for line in prepared_audio.lines if line.on_camera
                    }) > 1)
                    separate = separate or (len(sides) == 2 and has_exchange and guard_distance(user_prompt))
                    self._check_cancelled(gen_id)
                    st_drel = await begin_stage(
                        "vram_release_llm",
                        "Liberando LLM antes de renderizar la secuencia multiclip...",
                    )
                    await release_llm_with_recycle()
                    await end_stage(st_drel, "vram_release_llm", "VRAM libre para render multiclip.")

                    if not comfy_booted:
                        st_boot = await begin_stage("comfy_boot", "Verificando motor ComfyUI (--lowvram)...")
                        boot_info = await self.image_engine.ensure_running()
                        comfy_booted = True
                        await end_stage(
                            st_boot,
                            "comfy_boot",
                            "ComfyUI iniciado." if boot_info.get("started") else "ComfyUI activo y listo.",
                            details=boot_info,
                        )
                    else:
                        await self.image_engine.ensure_running()

                    aspect_kind = detect_video_aspect(
                        user_prompt,
                        input_image_path=master_keyframe_path,
                        override_aspect=str(effective_overrides.get("aspect_ratio") or "") or None,
                    )
                    def_w, def_h = video_recipe_base.resolutions[aspect_kind]
                    target_w = snap_video_dimension(int(effective_overrides.get("width") or def_w))
                    target_h = snap_video_dimension(int(effective_overrides.get("height") or def_h))
                    if not cast_check:
                        cast_check = await validate_cast(master_keyframe_path, (target_w, target_h))
                    anchors = bind_cast(sides)
                    wants_slowmo = detect_video_slow_motion(user_prompt)
                    fast_loras_dir = self.settings.detect_local_fast_loras()

                    director_tmp = self.settings.temp_dir / f"director_{gen_id[:10]}"
                    director_tmp.mkdir(parents=True, exist_ok=True)
                    shot_paths: list[Path] = []
                    shot_reports: list[dict[str, Any]] = []
                    last_shot_fps = base_fps
                    angle_cuts_used = 0
                    try:
                        for shot_idx, shot in enumerate(storyboard.shots):
                            self._check_cancelled(gen_id)
                            start_s, end_s = boundaries[shot_idx:shot_idx+2]
                            shot_frames = wan_frames(end_s - start_s, base_fps)
                            speaking = [
                                line for line in (prepared_audio.lines if prepared_audio else [])
                                if line.on_camera and line.start_s < end_s
                                and line.start_s + line.duration_s > start_s
                            ]
                            if any(line.start_s < start_s for line in speaking):
                                shot.continuity = "continue"
                            motion = dialogue_motion(
                                speaking, sides, start_s, end_s, shot.motion_prompt, automatic=automatic_exchange
                            )
                            quiet = has_exchange and not speaking and len(sides) == 2 and quiet_reaction(user_prompt)
                            closing = (shot_idx >= len(storyboard.shots)-2
                                       and hotel_exit_turn(user_prompt, scene))
                            hotel_turn = closing and shot_idx == len(storyboard.shots)-1 and not speaking and shot_idx > 0
                            rear = hotel_turn and bool(shot_reports[-1]["face"].get("turned_away"))
                            if hotel_turn:
                                shot.continuity = "continue"
                                quiet = True
                            if quiet:
                                motion = ("Silent reaction. Both actors keep lips gently together, breathe through "
                                          "the nose, blink and shift their gaze naturally. " + motion)
                            if separate:
                                motion = spaced_motion(motion)
                            st_shot = await begin_stage(
                                f"director_shot_{shot.index}",
                                f"Toma {shot.index}/{len(storyboard.shots)}: {shot.action_es}",
                            )
                            shot_input_image: Path | None = None
                            used_angle_cut = False
                            if shot.index == 1:
                                shot_input_image = master_keyframe_path
                            elif (
                                shot.continuity == "angle_cut"
                                and shot.angle_keyframe_prompt
                                and master_keyframe_path is not None
                                and allow_angle_cuts
                            ):
                                use_flux_turbo = bool(fast_loras_dir.get("flux_turbo_available"))
                                angle_plan = PromptPlan(
                                    modality="image",
                                    mode="edit",
                                    profile_id="realism",
                                    image_engine="flux_kontext",
                                    checkpoint_name=self.settings.flux_kontext_unet,
                                    scene_context=storyboard.scene_bible[:300],
                                    positive_prompt=spaced_motion(shot.angle_keyframe_prompt)
                                    if separate else shot.angle_keyframe_prompt,
                                    negative_prompt="",
                                    edit_instruction=shot.angle_keyframe_prompt[:220],
                                    assistant_reply="",
                                    reasoning=f"Nuevo ángulo de cámara para toma {shot.index}.",
                                    params=GenerationParams(
                                        width=target_w,
                                        height=target_h,
                                        steps=8 if use_flux_turbo else 16,
                                        guidance=2.5,
                                        seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                                        sampler_name="euler",
                                        scheduler="beta",
                                        denoise=1.0,
                                        use_fast_lora=use_flux_turbo,
                                        detailer_mode="off",
                                    ),
                                    brain_provider=provider,
                                    brain_model=model_id,
                                )
                                angle_source = master_keyframe_path
                                if has_exchange or speaking:
                                    angle_source = await asyncio.to_thread(
                                        extract_clean_continuation_frame, shot_paths[-1],
                                        trim_tail_frames=0, temp_dir=director_tmp,
                                    )
                                    angle_plan.positive_prompt = (
                                        "Change camera angle only, keep poses, gaze and screen sides. "
                                        + rain + angle_plan.positive_prompt
                                    )
                                    if speaking:
                                        angle_plan.positive_prompt = (
                                            "Slight camera shift, both faces visible chest-up. "
                                            + angle_plan.positive_prompt
                                        )
                                    angle_plan.edit_instruction = angle_plan.positive_prompt[:220]
                                guide_plan(angle_plan, scene)
                                angle_exec = await self.image_engine.execute(
                                    plan=angle_plan,
                                    generation_id=f"{gen_id}_a{shot.index:02d}",
                                    output_dir=director_tmp,
                                    input_image_path=angle_source,
                                    progress_callback=forward_comfy_progress,
                                )
                                shot_input_image = await asyncio.to_thread(
                                    match_image_color_to_reference,
                                    angle_exec.output_path,
                                    master_keyframe_path,
                                    strength=0.75,
                                )
                                await self.vram.release_comfyui(free_memory=True)
                                used_angle_cut = True
                                angle_cuts_used += 1
                            else:
                                anchor_path = await asyncio.to_thread(
                                    extract_clean_continuation_frame,
                                    shot_paths[-1],
                                    trim_tail_frames=0,
                                    temp_dir=director_tmp,
                                )
                                if master_keyframe_path is not None:
                                    anchor_path = await asyncio.to_thread(
                                        match_image_color_to_reference,
                                        anchor_path,
                                        master_keyframe_path,
                                        strength=0.75,
                                    )
                                shot_input_image = anchor_path

                            shot_v_mode: Literal["t2v", "i2v"] = (
                                "i2v" if shot_input_image is not None else "t2v"
                            )
                            neg_tokens = [VIDEO_NEGATIVE_BASELINE]
                            if shot_v_mode == "i2v":
                                neg_tokens.extend(VIDEO_I2V_NEGATIVE_GUARDS)
                            if not wants_slowmo:
                                neg_tokens.extend(("slow motion", "sluggish movement"))
                            if rain:
                                neg_tokens.extend(("dry clothing", "dry hair", "stationary water beads"))
                            if speaking and automatic_exchange:
                                neg_tokens.extend(("side profile", "mouth occlusion", "head turning away"))
                            if quiet:
                                neg_tokens.extend(("talking", "mouthing words", "gaping mouth"))
                            if separate:
                                neg_tokens.extend(("faces touching", "leaning together", "kissing"))
                            shot_neg = ", ".join(neg_tokens)
                            grade_suffix = (
                                f", {storyboard.style_grade}" if storyboard.style_grade else ""
                            )
                            shot_pos = (
                                f"{rain}{motion.rstrip('.')}. Consistent scene bible: "
                                f"{storyboard.scene_bible[:240]}{grade_suffix}"
                            )
                            blocking = dialogue_blocking(speaking, sides, start_s, end_s)
                            if blocking:
                                shot_pos = f"{motion.rstrip('.')}. {rain}{storyboard.scene_bible[:240]}{grade_suffix}"
                            elif speaking:
                                shot_pos = (
                                    "Stable chest-up framing, keep existing faces sharp, unobstructed and "
                                    "on their original sides. Maintain eyelines, subtle breathing and blinks. "
                                    + ("Only the listener keeps lips at rest during speech. "
                                       if has_exchange else "") + shot_pos
                                )
                            if effective_video_engine == "wan22_a14b_cine":
                                s_steps = int(effective_overrides.get("steps") or video_recipe_base.steps)
                                s_cfg = float(effective_overrides.get("guidance") or video_recipe_base.cfg)
                                s_shift = float(effective_overrides.get("shift") or video_recipe_base.shift)
                            else:
                                s_steps = int(
                                    effective_overrides.get("steps")
                                    or (max(18, video_recipe_base.steps) if shot_v_mode == "i2v" else video_recipe_base.steps)
                                )
                                s_cfg = float(
                                    effective_overrides.get("guidance")
                                    or (VIDEO_I2V_CFG if shot_v_mode == "i2v" else video_recipe_base.cfg)
                                )
                                s_shift = float(
                                    effective_overrides.get("shift")
                                    or (VIDEO_I2V_SHIFT if shot_v_mode == "i2v" else video_recipe_base.shift)
                                )

                            shot_plan = PromptPlan(
                                modality="video",
                                mode="video",
                                video_mode=shot_v_mode,
                                profile_id="video_wan22",
                                image_engine="flux_kontext",
                                video_engine=effective_video_engine,
                                checkpoint_name=(
                                    self.settings.wan_a14b_i2v_high
                                    if effective_video_engine == "wan22_a14b_cine"
                                    else self.settings.wan_video_unet
                                ),
                                scene_context=storyboard.scene_bible[:320],
                                positive_prompt=shot_pos,
                                negative_prompt=shot_neg,
                                edit_instruction=motion[:220] if shot_v_mode == "i2v" else "",
                                assistant_reply=storyboard.assistant_reply,
                                reasoning=storyboard.reasoning,
                                params=GenerationParams(
                                    width=target_w,
                                    height=target_h,
                                    steps=s_steps,
                                    guidance=s_cfg,
                                    seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                                    sampler_name=str(
                                        effective_overrides.get("sampler_name")
                                        or video_recipe_base.sampler_name
                                    ),
                                    scheduler=str(
                                        effective_overrides.get("scheduler")
                                        or video_recipe_base.scheduler
                                    ),
                                    denoise=1.0,
                                    frames=shot_frames,
                                    fps=base_fps,
                                    shift=s_shift,
                                ),
                                used_vision=director_has_vision,
                                brain_provider=provider,
                                brain_model=model_id,
                            )

                            turning = bool(shot_input_image and (has_exchange or speaking or identity_path or cast_check)
                                           and protect_turn(shot_plan, shot.action_es + " " + motion,
                                                            speaking=bool(speaking)))
                            guide_plan(shot_plan, scene)
                            if hotel_turn:
                                direct_hotel_turn(shot_plan, scene, rain, rear=rear)
                                turning = True
                            shot_exec = await self.image_engine.execute(
                                plan=shot_plan,
                                generation_id=f"{gen_id}_s{shot.index:02d}",
                                output_dir=director_tmp,
                                input_image_path=shot_input_image,
                                progress_callback=forward_comfy_progress,
                            )
                            speech_windows = [
                                (max(0, (line.start_s - start_s) / (end_s - start_s)),
                                 min(1, (line.start_s + line.duration_s - start_s) / (end_s - start_s)))
                                for line in speaking
                            ]
                            # The prior film may have contained only the lead. Assess the current cast.
                            pair = len(sides) == 2 and set(sides.values()) == {"left", "right"}
                            reference = master_keyframe_path if (pair or separate) and master_keyframe_path else identity_path or master_keyframe_path
                            speaker_sides = [sides.get(line.speaker_id, "") for line in speaking] if pair else []
                            prior = shot_reports[-1]["face"] if shot_reports else {}
                            previous = (shot_paths[-1] if prior.get("checked") and not used_angle_cut
                                        and not (prior["drift"] or prior["missing"] or prior["soft"])
                                        and (pair or separate or identity_path) else None)
                            qc_args = (start_s, end_s, speech_windows, check_color, speaker_sides, separate or closing,
                                       previous, quiet, hotel_turn, rear)
                            shot_qc, face, flags = await asyncio.to_thread(
                                assess_shot, self.settings, reference, shot_exec.output_path, *qc_args,
                            )
                            original_flags = flags
                            repaired = False
                            repair_error = None
                            strategy = retry_strategy(
                                flags, failed_strategies, dialogue=bool(speaking), cut=used_angle_cut
                            )
                            if strategy:
                                self._check_cancelled(gen_id)
                                await forward_comfy_progress(PipelineProgressEvent(
                                    generation_id=gen_id, stage=f"director_shot_{shot.index}",
                                    status="running",
                                    message=f"Revisando toma {shot.index} por {', '.join(flags)}. Un reintento.",
                                ))
                                retry_plan = shot_plan.model_copy(deep=True)
                                retry_plan.params.seed = secrets.randbelow(9_007_199_254_740_990) + 1
                                retry_plan.positive_prompt = repair_prompt(flags, bool(speaking)) + shot_pos
                                retry_input = shot_input_image
                                if turning and face.drift and not face.too_close:
                                    if used_angle_cut:
                                        retry_input = angle_source
                                    retry_plan.positive_prompt = shot_pos
                                    retry_plan.edit_instruction = motion[:220]
                                    protect_turn(retry_plan, shot.action_es + " " + motion,
                                                 repair=True, speaking=bool(speaking))
                                elif strategy in ("sin corte", "plano estable", "oyente silencioso"):
                                    if used_angle_cut:
                                        retry_input = angle_source
                                    retry_plan.positive_prompt = (
                                        blocking + "Fixed camera. Preserve the current pose and wardrobe. "
                                        "Keep all faces nearly frontal, both lip corners visible, eyes just off lens. "
                                        + (SPACING if separate else "") + rain + storyboard.scene_bible[:240]
                                    )
                                    retry_plan.edit_instruction = retry_plan.positive_prompt[:220]
                                elif strategy == "separación":
                                    retry_plan.positive_prompt = (
                                        blocking + repair_prompt(flags, bool(speaking)) + SPACING
                                        + "Fixed camera. Keep torsos upright and nearly frontal. "
                                        + rain + storyboard.scene_bible[:240]
                                    )
                                    retry_plan.edit_instruction = retry_plan.positive_prompt[:220]
                                elif ((face.drift or face.missing) and reference and shot_input_image
                                      and (not has_exchange or not shot_paths)):
                                    retry_input = reference
                                guide_plan(retry_plan, scene)
                                if hotel_turn:
                                    direct_hotel_turn(retry_plan, scene, rain, repair=True, rear=rear)
                                try:
                                    candidate = await self.image_engine.execute(
                                        plan=retry_plan, generation_id=f"{gen_id}_s{shot.index:02d}_r1",
                                        output_dir=director_tmp, input_image_path=retry_input,
                                        progress_callback=forward_comfy_progress,
                                    )
                                    qc2, face2, flags2 = await asyncio.to_thread(
                                        assess_shot, self.settings, reference, candidate.output_path, *qc_args,
                                    )
                                    if (better_retry(flags, flags2, face, face2, qc2, rear=rear)
                                            or ("toma incompleta" in flags and "toma incompleta" not in flags2)):
                                        shot_exec, shot_qc, face, flags = candidate, qc2, face2, flags2
                                        repaired = True
                                        if used_angle_cut and retry_input == angle_source:
                                            used_angle_cut = False
                                            angle_cuts_used -= 1
                                except MediaGenerationCancelledError:
                                    raise
                                except (RuntimeError, OSError, ValueError) as exc:
                                    repair_error = str(exc)[:200]
                                if not repaired and (has_exchange or speaking):
                                    failed_strategies.add(strategy)
                                self._check_cancelled(gen_id)
                            if "toma incompleta" in flags:
                                raise ValueError(f"La toma {shot.index} sigue incompleta después del reintento.")
                            shot_paths.append(shot_exec.output_path)
                            if shot_exec.fps:
                                last_shot_fps = shot_exec.fps
                            if master_keyframe_path is None:
                                master_keyframe_path = await asyncio.to_thread(
                                    extract_clean_continuation_frame,
                                    shot_exec.output_path,
                                    trim_tail_frames=0,
                                    temp_dir=director_tmp,
                                )

                            shot_reports.append(
                                {
                                    "index": shot.index,
                                    "turn_guard": turning,
                                    "hotel_turn": hotel_turn,
                                    "hold_rear_view": rear,
                                    "continuity": "angle_cut" if used_angle_cut else "continue",
                                    "action_es": shot.action_es,
                                    "start_s": start_s,
                                    "end_s": end_s,
                                    "frames": shot_frames,
                                    "on_camera_speech": bool(speaking),
                                    "motion_score": shot_qc.motion_score,
                                    "color_drift": shot_qc.color_drift,
                                    "speakers": [line.speaker_id for line in speaking],
                                    "retried": bool(strategy),
                                    "retry_strategy": strategy,
                                    "retry_skipped": bool(original_flags and not strategy),
                                    "repair_reasons": original_flags,
                                    "kept_retry": repaired,
                                    "remaining_issues": flags,
                                    "face": face.report(),
                                    **({"repair_error": repair_error} if repair_error else {}),
                                }
                            )

                            # Keep ComfyUI's UMT5/WanVAE/Wan2.2 RAM cache warm between consecutive identical
                            # Wan shots when RAM has headroom (cuts ~45-60s SSD reload per shot); always purge
                            # cleanly on the final shot, before angle_cut FLUX switches, or under RAM pressure.
                            next_shot = (
                                storyboard.shots[shot_idx + 1]
                                if shot_idx + 1 < len(storyboard.shots)
                                else None
                            )
                            next_is_same_wan = bool(
                                next_shot is not None
                                and not (allow_angle_cuts and next_shot.continuity == "angle_cut")
                            )
                            ram_snap = await self.vram.get_snapshot()
                            ram_under_limit = (
                                ram_snap.ram.ram_used_mb < self.settings.comfyui_ram_recycle_threshold_mb
                            )
                            if next_is_same_wan and ram_under_limit:
                                shot_reports[-1]["warm_cache_kept"] = True
                            else:
                                rel_res = await self.vram.release_comfyui(free_memory=True)
                                if isinstance(self.image_engine, ComfyUIClient):
                                    await self.image_engine.recycle_if_ram_high(
                                        ram_used_mb=rel_res.after.ram.ram_used_mb
                                    )
                            await end_stage(
                                st_shot,
                                f"director_shot_{shot.index}",
                                f"Toma {shot.index}/{len(storyboard.shots)} completada ({'nuevo ángulo' if used_angle_cut else 'continuidad Lab'}).",
                                details=shot_reports[-1],
                            )

                        # Assemble all shots into ONE polished MP4 with clean seam trim + cinematic finish
                        st_stitch = await begin_stage(
                            "director_stitch",
                            f"Ensamblando {len(shot_paths)} tomas en un único MP4 continuo con acabado cinematográfico...",
                        )
                        self.settings.ensure_data_dirs()
                        final_mp4, final_rel_path = build_organized_output_path(
                            data_dir=self.settings.data_path,
                            category="videos_cine",
                            title_or_prompt=user_prompt or "secuencia_cine",
                            gen_id=gen_id,
                            ext=".mp4",
                        )
                        stitch_info = await asyncio.to_thread(
                            stitch_video_clips,
                            shot_paths,
                            final_mp4,
                            temp_dir=director_tmp,
                            trim_tail_frames=0,
                        )
                        out_w = int(stitch_info.get("width") or target_w)
                        out_h = int(stitch_info.get("height") or target_h)
                        # Skip pre-upscale synthetic noise + extra lossy encode when 2x SPAN 1080p
                        # upscaling will run directly on these frames (preserves clean micro-detail).
                        if self._will_auto_upscale(user_prompt, width=out_w, height=out_h):
                            cine_ok = False
                        else:
                            cine_ok = await asyncio.to_thread(apply_cinematic_video_finish, final_mp4)
                        out_fps = int(stitch_info.get("fps") or last_shot_fps or base_fps)
                        out_dur_ms = int(
                            stitch_info.get("duration_ms")
                            or round(len(shot_paths) * est_shot_s * 1000)
                        )
                        if abs(out_dur_ms / 1000 - target_s) > 1 / out_fps:
                            raise ValueError("La duración ensamblada difiere del plan en más de un cuadro.")
                        await end_stage(
                            st_stitch,
                            "director_stitch",
                            f"Película ensamblada ({len(shot_paths)} tomas · {out_dur_ms / 1000.0:.1f}s @ {out_fps} fps).",
                            details={
                                "clip_count": len(shot_paths),
                                "width": out_w,
                                "height": out_h,
                                "fps": out_fps,
                                "duration_ms": out_dur_ms,
                                "cinematic_finish": cine_ok,
                            },
                        )
                    finally:
                        shutil.rmtree(director_tmp, ignore_errors=True)

                    native_out_w, native_out_h = out_w, out_h
                    audio_mix_info = await self._apply_autonomous_video_audio(
                        rain_level=rain_level,
                        gen_id=gen_id,
                        video_path=final_mp4,
                        duration_s=out_dur_ms / 1000.0,
                        user_prompt=user_prompt,
                        scene_context=storyboard.scene_bible,
                        llm_client=llm_client,
                        provider=provider,
                        model_id=model_id,
                        shot_actions=[s.action_es for s in storyboard.shots],
                        prepared=prepared_audio,
                        shot_starts=boundaries[1:-1],
                        opening=master_keyframe_path,
                        anchors=anchors,
                        width=out_w,
                        height=out_h,
                        chat_id=chat_id,
                        begin_stage=begin_stage,
                        end_stage=end_stage,
                    )
                    director_upscale_info: dict[str, Any] = audio_mix_info.get("upscale") or {}
                    if not (director_upscale_info.get("upscaled") or director_upscale_info.get("rain_level")):
                        director_upscale_info = await self._apply_autonomous_video_upscale(
                            rain_level=rain_level,
                            gen_id=gen_id,
                            video_path=final_mp4,
                            user_prompt=user_prompt,
                            width=out_w,
                            height=out_h,
                            preserve_audio=bool(audio_mix_info.get("mixed")),
                            begin_stage=begin_stage,
                            end_stage=end_stage,
                        )
                    if director_upscale_info.get("upscaled"):
                        out_w = int(director_upscale_info.get("width") or out_w)
                        out_h = int(director_upscale_info.get("height") or out_h)
                    final_meta = await asyncio.to_thread(probe_video_metadata, final_mp4)
                    out_dur_ms = int(final_meta.get("duration_ms") or out_dur_ms)
                    if abs(out_dur_ms / 1000 - target_s) > 1 / out_fps:
                        raise ValueError("El video final no conserva la duración solicitada.")
                    if shot_reports[-1]["hotel_turn"]:
                        scene = {**scene, "hotel_turn": True}
                    final_setting = await verify_setting(final_mp4)
                    if scene.get("hotel_turn") and final_setting.get("turn") != "both":
                        shot_reports[-1]["remaining_issues"].append("giro de ambos sin confirmar")
                    with final_mp4.open("rb") as stream:
                        final_sha = hashlib.file_digest(stream, "sha256").hexdigest()

                    total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                    output_asset = self.repo.create_asset(
                        chat_id=chat_id,
                        role="output",
                        asset_type="video",
                        file_path=final_rel_path,
                        original_filename=final_mp4.name,
                        mime_type="video/mp4",
                        width=out_w,
                        height=out_h,
                        duration_ms=out_dur_ms,
                        size_bytes=final_mp4.stat().st_size,
                        sha256=final_sha,
                    )
                    audio_warning = self._audio_warning(user_prompt, audio_mix_info)
                    if warning := setting_warning(final_setting):
                        audio_warning += f" Revisa el resultado por {warning}."
                    if rain_level and not director_upscale_info.get("rain_level"):
                        audio_warning += " No se pudo reforzar la lluvia visible."
                    if scene_issues(scene_check):
                        audio_warning += " Revisa el encuadre inicial por diferencias de " + " y ".join(scene_issues(scene_check)) + "."
                    if unconfirmed_scene(scene_check):
                        audio_warning += " No se pudo confirmar el encuadre inicial (" + ", ".join(unconfirmed_scene(scene_check)) + ")."
                    if "dry" in cast_check.get("rain", {}).values():
                        audio_warning += " Revisa la lluvia. Se detectó ropa seca en el fotograma inicial."
                    if cast_check and len(cast_check["usable"]) < cast_check["expected"]:
                        audio_warning += " El encuadre inicial no mostró a todo el reparto. Revisa las voces fuera de campo."
                    for report in shot_reports:
                        if report["on_camera_speech"]:
                            checks = [row for row in audio_mix_info.get("sync_checks", [])
                                      if row["shot"] == report["index"]]
                            problems = sorted({flag for row in checks for flag in row["issues"]})
                            if not checks:
                                problems.append("sin verificación labial")
                            report["remaining_issues"].extend(problems)
                        report["review_required"] = bool(report["remaining_issues"])
                    unresolved = [str(s["index"]) for s in shot_reports if s["remaining_issues"]]
                    if unresolved:
                        audio_warning += f" Revisa las tomas {', '.join(unresolved)} por posibles defectos."
                    assistant_msg = self.repo.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=(
                            f"{storyboard.assistant_reply} "
                            f"({len(shot_paths)} tomas · {out_dur_ms / 1000.0:.1f}s @ {out_fps} fps)."
                            + audio_warning
                        ),
                    )
                    director_params: dict[str, Any] = {
                        "scene_request": scene, "scene_check": scene_check,
                        "final_scene_check": final_setting,
                        "cast_check": cast_check,
                        "voice_checks": [ln.voice_check for ln in prepared_audio.lines] if prepared_audio else [],
                        "review_required": bool(unresolved or audio_warning),
                        "rain_continuity": bool(rain),
                        "rain_level": director_upscale_info.get("rain_level", 0),
                        "speaker_positions": sides,
                        "sync_checks": audio_mix_info.get("sync_checks", []),
                        "identity_reference_id": identity_asset["id"] if identity_asset else None,
                        "modality": "video",
                        "video_engine": effective_video_engine,
                        "video_mode": "director_multi_shot",
                        "director_multi_shot": True,
                        "shot_count": len(shot_paths),
                        "target_duration_s": long_video_intent.target_duration_s,
                        "angle_cuts_used": angle_cuts_used,
                        "width": target_w,
                        "height": target_h,
                        "native_width": native_out_w,
                        "native_height": native_out_h,
                        "actual_width": out_w,
                        "actual_height": out_h,
                        "frames": sum(s["frames"] for s in shot_reports),
                        "base_fps": base_fps,
                        "fps": out_fps,
                        "rife_interpolated": out_fps > base_fps,
                        "cinematic_finish": cine_ok,
                        "duration_s": round(out_dur_ms / 1000.0, 2),
                        "quality_preset": quality_preset or "fast",
                        "scene_context": storyboard.scene_bible[:320],
                        "director": {
                            "scene_bible": storyboard.scene_bible,
                            "recovered_shots": storyboard.recovered_shots,
                            "style_grade": storyboard.style_grade,
                            "shots": shot_reports,
                        },
                    }
                    if director_upscale_info.get("upscaled"):
                        director_params["video_upscaled"] = True
                        director_params["upscale_engine"] = "span_2x_fp16"
                        director_params["upscale_model"] = str(
                            director_upscale_info.get("model_name") or self.settings.video_upscale_model
                        )
                    if audio_mix_info.get("lipsync_warning"):
                        director_params["lipsync_warning"] = audio_mix_info["lipsync_warning"]
                    if audio_mix_info.get("mixed"):
                        director_params["audio_mixed"] = True
                        director_params["audio_has_dialogue"] = bool(audio_mix_info.get("has_dialogue"))
                        director_params["audio_has_foley"] = bool(audio_mix_info.get("has_foley"))
                        director_params["audio_foley_prompt"] = audio_mix_info.get("foley_prompt", "")
                        director_params["audio_has_music"] = bool(audio_mix_info.get("has_music"))
                        if audio_mix_info.get("music_prompt"):
                            director_params["audio_music_prompt"] = audio_mix_info["music_prompt"]
                        if audio_mix_info.get("speakers"):
                            director_params["audio_speakers"] = audio_mix_info["speakers"]
                        if audio_mix_info.get("voice_cloned_speakers"):
                            director_params["audio_voice_cloned_speakers"] = audio_mix_info[
                                "voice_cloned_speakers"
                            ]
                        if audio_mix_info.get("dialogue_timeline"):
                            director_params["audio_dialogue_lines"] = audio_mix_info["dialogue_timeline"]
                        director_params["audio_lufs"] = audio_mix_info.get("target_lufs", -14.0)
                        if audio_mix_info.get("lipsync_applied"):
                            director_params["audio_lipsync"] = True
                            director_params["audio_lipsync_frames"] = int(
                                audio_mix_info.get("lipsync_frames") or 0
                            )
                    if auto_keyframe_t2v and keyframe_asset is not None:
                        director_params["auto_keyframe_t2v"] = True
                        director_params["keyframe_asset_id"] = keyframe_asset["id"]
                        if keyframe_plan is not None:
                            director_params["keyframe_prompt"] = keyframe_plan.positive_prompt
                    if auto_route:
                        director_params["auto_routed"] = True
                        if auto_route_reason:
                            director_params["auto_route_reason"] = (
                                f"{auto_route_reason} · Director {len(shot_paths)} tomas"
                            )

                    if self.settings.kronos_kaggle:
                        await self._save_kaggle_video(gen_id, final_mp4, director_params, progress_callback)
                    await self._publish(gen_id, user_prompt, output_asset, director_params, progress_callback)
                    total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                    self.repo.update_generation(
                        gen_id,
                        status="completed",
                        profile_id="video_wan22",
                        assistant_message_id=assistant_msg["id"],
                        positive_prompt=storyboard.scene_bible,
                        llm_reasoning=storyboard.reasoning,
                        params=director_params,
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
                        if max(ext_w, ext_h) > 1280:
                            scale = 960.0 / float(max(ext_w, ext_h))
                            ext_w = snap_video_dimension(round(ext_w * scale), min_dim=384, max_dim=1280)
                            ext_h = snap_video_dimension(round(ext_h * scale), min_dim=384, max_dim=1280)
                        effective_overrides.setdefault("width", ext_w)
                        effective_overrides.setdefault("height", ext_h)

                single_target = long_video_intent.target_duration_s if long_video_intent else 0
                if single_target:
                    effective_overrides["frames"] = wan_frames(single_target, base_fps)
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
                if rain:
                    plan.positive_prompt = rain + plan.positive_prompt
                    plan.negative_prompt += ", dry clothing, dry hair, stationary water beads"
                guide_plan(plan, scene)
                # Upgrade unmasked localized edits cleanly to surgical SDXL Masked Inpainting
                # ONLY for tiny localized anatomy/accessory fixes or SDXL-routed edits — NEVER hijack
                # FLUX.1 Kontext clothing (`top`/`bottom`) edits into SDXL T2I crop inpainting!
                used_auto_mask = False
                edit_guard_report: dict[str, Any] = {}
                edit_target = (
                    classify_edit_target(user_prompt, plan.auto_mask_label)
                    if (not is_video and plan.mode == "edit")
                    else "other"
                )
                allow_sdxl_auto_mask_upgrade = not (
                    effective_image_engine == "flux_kontext"
                    and edit_target in ("top", "bottom")
                )
                if (
                    not is_video
                    and plan.mode == "edit"
                    and mask_image_path is None
                    and plan.auto_mask_boxes
                    and allow_sdxl_auto_mask_upgrade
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

                # CRITICAL FACE LOCK: never run FaceDetailer over an UNMASKED face during a masked
                # garment/object/anatomy edit (otherwise FaceDetailer re-paints the untouched face with
                # the garment prompt, mutating the subject's identity!).
                if (
                    not is_video
                    and plan.mode == "edit"
                    and (used_auto_mask or mask_image_path is not None)
                    and classify_edit_target(user_prompt, plan.auto_mask_label) != "head"
                ):
                    plan.params.detailer_mode = "off"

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

                if is_video:
                    await prepare_dialogue(
                        plan.scene_context or plan.positive_prompt,
                        single_target or (plan.params.frames or 49) / base_fps,
                        base_fps, [plan.positive_prompt[:300]],
                    )
                    if prepared_audio:
                        sides = stage_cast(prepared_audio, user_prompt, directed=auto_keyframe_t2v)
                        if not cast_check:
                            cast_check = await validate_cast(
                                effective_input_image_path, (plan.params.width, plan.params.height)
                            )
                        anchors = bind_cast(sides)
                        if len(sides) == 2:
                            separate = guard_distance(user_prompt)
                            plan.positive_prompt = dialogue_motion(
                                [line for line in prepared_audio.lines if line.on_camera],
                                sides, 0, single_target or (plan.params.frames or 49) / base_fps,
                                plan.positive_prompt, automatic=False,
                            )
                    if separate:
                        plan.positive_prompt = spaced_motion(plan.positive_prompt)
                        plan.negative_prompt += ", faces touching, leaning together, kissing"
                    if effective_input_image_path and (identity_path or cast_check or sides):
                        protect_turn(plan, user_prompt)
                    guide_plan(plan, scene)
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
                        # Face-safe subject mask (SAM + face detector); VLM boxes are only a rough hint
                        guard_mask_file = self.settings.temp_dir / f"kronos_guardmask_{gen_id[:10]}.png"
                        try:
                            edit_guard_report = (
                                await build_guarded_mask(
                                    self.settings,
                                    effective_input_image_path,
                                    plan.auto_mask_boxes,
                                    kind=classify_edit_target(user_prompt, plan.auto_mask_label),
                                    out_path=guard_mask_file,
                                )
                                or {}
                            )
                        except (OSError, ValueError):
                            edit_guard_report = {}
                        if edit_guard_report.get("ok") and guard_mask_file.exists():
                            effective_mask_path = guard_mask_file
                            mask_stack.callback(guard_mask_file.unlink, missing_ok=True)
                        else:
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
                    if (
                        not is_video
                        and plan.mode == "edit"
                        and effective_input_image_path is not None
                        and exec_result.output_path.exists()
                    ):
                        with contextlib.suppress(Exception):
                            if used_auto_mask and effective_mask_path is not None:
                                # Pixel lock: everything outside the mask is the untouched original
                                edit_guard_report["pixel_lock"] = await asyncio.to_thread(
                                    lock_unmasked_pixels,
                                    effective_input_image_path,
                                    exec_result.output_path,
                                    effective_mask_path,
                                )
                            elif plan.image_engine == "flux_kontext" and effective_mask_path is None:
                                edit_guard_report["canvas_restored"] = await asyncio.to_thread(
                                    match_original_canvas,
                                    effective_input_image_path,
                                    exec_result.output_path,
                                )

                # ── Stage 5b: Video Realism QC Gate + Self-Correction Retry + Cinematic Finish ─
                qc_metrics = VideoQCMetrics()
                face = FaceCheck()
                flags = []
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
                        length = (exec_result.duration_ms_media or 3000) / 1000
                        speech_windows = [
                            (line.start_s / length, min(1, (line.start_s + line.duration_s) / length))
                            for line in (prepared_audio.lines if prepared_audio else [])
                            if line.on_camera and line.start_s < length
                        ]
                        positions = [sides.get(line.speaker_id, "")
                                     for line in (prepared_audio.lines if prepared_audio else [])
                                     if line.on_camera and line.start_s < length] if len(sides) == 2 else []
                        reference = effective_input_image_path if positions or separate else identity_path
                        face = await asyncio.to_thread(
                            check_identity, self.settings, reference,
                            exec_result.output_path, speech_windows, positions, separate,
                        )
                        flags = issues(qc_metrics, face, speaking=bool(speech_windows), color=check_color)
                        need_retry = bool(flags)
                        retry_reason = ", ".join(flags)
                        retry_adjustment = repair_prompt(flags, bool(speech_windows)) if flags else ""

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
                                flags = ["acción o anatomía incorrecta"]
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
                                    f"{retry_adjustment.rstrip('. ')}, {retry_plan.positive_prompt}"
                                )
                            guide_plan(retry_plan, scene)
                            retry_exec = None
                            retry_error = None
                            keep_retry = False
                            try:
                                await self.vram.prepare_for_comfyui(enforce_thresholds=True)
                                comfy_already_released = False
                                retry_exec = await self.image_engine.execute(
                                    plan=retry_plan,
                                    generation_id=f"{gen_id}_r1",
                                    output_dir=self.settings.outputs_dir,
                                    input_image_path=reference if face.drift else effective_input_image_path,
                                    mask_image_path=None,
                                    progress_callback=forward_comfy_progress,
                                )
                                retry_qc = await asyncio.to_thread(
                                    analyze_video_quality,
                                    retry_exec.output_path,
                                    temp_dir=self.settings.temp_dir,
                                )
                                face2 = await asyncio.to_thread(
                                    check_identity, self.settings, reference,
                                    retry_exec.output_path, speech_windows, positions, separate,
                                )
                                flags2 = issues(retry_qc, face2, speaking=bool(speech_windows), color=check_color)
                                keep_retry = better_retry(flags or ["VLM"], flags2, face, face2, retry_qc)
                                if keep_retry and vlm_audit.audited and not vlm_audit.passed:
                                    await self.vram.release_comfyui(free_memory=True)
                                    comfy_already_released = True
                                    await self.vram.prepare_for_llm(provider)
                                    try:
                                        audit2 = await audit_video_filmstrip_with_vlm(
                                            client=llm_client, model_id=model_id,
                                            video_path=retry_exec.output_path,
                                            user_prompt=plan.interpreted_spanish or user_prompt,
                                            positive_prompt=retry_plan.positive_prompt,
                                            temp_dir=self.settings.temp_dir,
                                            context_length=self.settings.lmstudio_context_length,
                                        )
                                    finally:
                                        await llm_client.unload_all()
                                    keep_retry = audit2.audited and audit2.passed
                                    if keep_retry:
                                        vlm_audit = audit2
                            except MediaGenerationCancelledError:
                                raise
                            except (RuntimeError, OSError, ValueError) as exc:
                                retry_error = str(exc)[:200]
                                keep_retry = False
                            self._check_cancelled(gen_id)
                            if keep_retry and retry_exec is not None:
                                face, flags = face2, flags2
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
                            elif retry_exec and retry_exec.output_path != exec_result.output_path:
                                retry_exec.output_path.unlink(missing_ok=True)
                            await end_stage(
                                st_retry,
                                "video_qc_retry",
                                f"Reintento QC completado ({qc_metrics.summary}).",
                                details={
                                    "kept_retry": keep_retry,
                                    "repair_error": retry_error,
                                    "motion_score": qc_metrics.motion_score,
                                    "color_drift": qc_metrics.color_drift,
                                },
                            )

                        # Skip pre-upscale synthetic noise + extra lossy encode when 2x SPAN 1080p
                        # upscaling will run directly on native Wan 2.2 frames.
                        if self._will_auto_upscale(
                            user_prompt,
                            width=exec_result.width,
                            height=exec_result.height,
                        ):
                            cinematic_finish_applied = False
                        else:
                            cinematic_finish_applied = await asyncio.to_thread(
                                apply_cinematic_video_finish,
                                exec_result.output_path,
                            )
                            if cinematic_finish_applied:
                                finished_bytes = exec_result.output_path.read_bytes()
                                exec_result.size_bytes = len(finished_bytes)
                                exec_result.sha256 = hashlib.sha256(finished_bytes).hexdigest()

                native_video_w = exec_result.width
                native_video_h = exec_result.height
                single_audio_info: dict[str, Any] = {}
                single_upscale_info: dict[str, Any] = {}
                if is_video and exec_result.output_path.exists():
                    if single_target and exec_result.output_path.stat().st_size >= 2048:
                        exec_result.duration_ms_media = await asyncio.to_thread(
                            conform_shot, exec_result.output_path, 0, single_target,
                        )
                        exec_result.frame_count = round(single_target * (exec_result.fps or base_fps))
                    single_audio_info = await self._apply_autonomous_video_audio(
                        rain_level=rain_level,
                        prepared=prepared_audio,
                        opening=effective_input_image_path,
                        anchors=anchors,
                        previous_ambience=(
                            str(origin_params.get("audio_foley_prompt") or "") if is_continuation else ""
                        ),
                        gen_id=gen_id,
                        video_path=exec_result.output_path,
                        duration_s=(exec_result.duration_ms_media or 3000) / 1000.0,
                        user_prompt=user_prompt,
                        scene_context=plan.scene_context or plan.positive_prompt,
                        llm_client=llm_client,
                        provider=provider,
                        model_id=model_id,
                        width=exec_result.width,
                        height=exec_result.height,
                        chat_id=chat_id,
                        begin_stage=begin_stage,
                        end_stage=end_stage,
                    )
                    single_upscale_info = single_audio_info.get("upscale") or {}
                    if not (single_upscale_info.get("upscaled") or single_upscale_info.get("rain_level")):
                        single_upscale_info = await self._apply_autonomous_video_upscale(
                            rain_level=rain_level,
                            gen_id=gen_id,
                            video_path=exec_result.output_path,
                            user_prompt=user_prompt,
                            width=exec_result.width,
                            height=exec_result.height,
                            preserve_audio=bool(single_audio_info.get("mixed")),
                            begin_stage=begin_stage,
                            end_stage=end_stage,
                        )
                    if single_upscale_info.get("upscaled"):
                        comfy_already_released = True
                        exec_result.width = int(single_upscale_info.get("width") or exec_result.width)
                        exec_result.height = int(single_upscale_info.get("height") or exec_result.height)
                    if single_target and exec_result.output_path.stat().st_size >= 2048:
                        final_meta = await asyncio.to_thread(probe_video_metadata, exec_result.output_path)
                        final_ms = final_meta.get("duration_ms")
                        if not final_ms or abs(final_ms / 1000 - single_target) > 1 / (exec_result.fps or base_fps):
                            raise ValueError("El video final no conserva la duración solicitada.")
                        exec_result.duration_ms_media = final_ms
                    if single_audio_info.get("mixed") or single_upscale_info.get("upscaled"):
                        comfy_already_released = True
                    if single_target or single_audio_info.get("mixed") or single_upscale_info.get("upscaled"):
                        exec_result.size_bytes = exec_result.output_path.stat().st_size
                        with exec_result.output_path.open("rb") as stream:
                            exec_result.sha256 = hashlib.file_digest(stream, "sha256").hexdigest()

                if exec_result.output_path.exists():
                    org_path, org_rel = move_file_into_organized_folder(
                        src_path=exec_result.output_path,
                        data_dir=self.settings.data_path,
                        category="videos_cine" if is_video else "imagenes",
                        title_or_prompt=user_prompt or plan.scene_context or "creacion",
                        gen_id=gen_id,
                    )
                    exec_result.output_path = org_path
                    exec_result.relative_path = org_rel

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

                final_setting = await verify_setting(exec_result.output_path) if is_video else {}
                if warning := setting_warning(final_setting):
                    flags.append(warning)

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

                if "dry" in cast_check.get("rain", {}).values():
                    flags.append("ropa seca bajo la lluvia en el encuadre inicial")
                if scene_issues(scene_check):
                    flags.append("diferencia de " + " y ".join(scene_issues(scene_check)) + " en el encuadre inicial")
                if unconfirmed_scene(scene_check):
                    flags.append("falta de confirmación de " + " y ".join(unconfirmed_scene(scene_check)) + " en el encuadre inicial")
                if rain_level and not single_upscale_info.get("rain_level"):
                    flags.append("lluvia sin refuerzo visual")
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                assistant_msg = self.repo.add_message(
                    chat_id=chat_id,
                    role="assistant",
                    content=plan.assistant_reply + (
                        self._audio_warning(user_prompt, single_audio_info) if is_video else ""
                    ) + (f" Revisa el video por posible {', '.join(flags)}." if flags else ""),
                )
                final_params = plan.params.model_dump()
                if identity_asset:
                    final_params["identity_reference_id"] = identity_asset["id"]
                if is_video:
                    final_params["face"] = face.report()
                    final_params["cast_check"] = cast_check
                    final_params["voice_checks"] = [ln.voice_check for ln in prepared_audio.lines] if prepared_audio else []
                    final_params["remaining_issues"] = flags
                    final_params["rain_continuity"] = bool(rain)
                    final_params["rain_level"] = single_upscale_info.get("rain_level", 0)
                    final_params["scene_request"] = scene
                    final_params["scene_check"] = scene_check
                    final_params["final_scene_check"] = final_setting
                    final_params["sync_checks"] = single_audio_info.get("sync_checks", [])
                    final_params["review_required"] = bool(flags or self._audio_warning(user_prompt, single_audio_info))
                if single_audio_info.get("lipsync_warning"):
                    final_params["lipsync_warning"] = single_audio_info["lipsync_warning"]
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
                    final_params["native_width"] = native_video_w
                    final_params["native_height"] = native_video_h
                    if single_upscale_info.get("upscaled"):
                        final_params["video_upscaled"] = True
                        final_params["upscale_engine"] = "span_2x_fp16"
                        final_params["upscale_model"] = str(
                            single_upscale_info.get("model_name") or self.settings.video_upscale_model
                        )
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
                    if single_audio_info.get("mixed"):
                        final_params["audio_mixed"] = True
                        final_params["audio_has_dialogue"] = bool(single_audio_info.get("has_dialogue"))
                        final_params["audio_has_foley"] = bool(single_audio_info.get("has_foley"))
                        final_params["audio_foley_prompt"] = single_audio_info.get("foley_prompt", "")
                        final_params["audio_has_music"] = bool(single_audio_info.get("has_music"))
                        if single_audio_info.get("music_prompt"):
                            final_params["audio_music_prompt"] = single_audio_info["music_prompt"]
                        if single_audio_info.get("speakers"):
                            final_params["audio_speakers"] = single_audio_info["speakers"]
                        if single_audio_info.get("voice_cloned_speakers"):
                            final_params["audio_voice_cloned_speakers"] = single_audio_info[
                                "voice_cloned_speakers"
                            ]
                        if single_audio_info.get("dialogue_timeline"):
                            final_params["audio_dialogue_lines"] = single_audio_info["dialogue_timeline"]
                        final_params["audio_lufs"] = single_audio_info.get("target_lufs", -14.0)
                        if single_audio_info.get("lipsync_applied"):
                            final_params["audio_lipsync"] = True
                            final_params["audio_lipsync_frames"] = int(
                                single_audio_info.get("lipsync_frames") or 0
                            )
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
                    if edit_guard_report:
                        final_params["edit_guard"] = edit_guard_report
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
                if self.settings.kronos_kaggle and is_video:
                    await self._save_kaggle_video(gen_id, exec_result.output_path, final_params, progress_callback)
                await self._publish(gen_id, user_prompt, output_asset, final_params, progress_callback)
                total_ms = int((time.perf_counter() - pipeline_t0) * 1000)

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
                if prepared_audio and prepared_audio.music_task:
                    prepared_audio.music_task.cancel()
                    await asyncio.gather(prepared_audio.music_task, return_exceptions=True)
                if temp_last_frame_path is not None:
                    temp_last_frame_path.unlink(missing_ok=True)
                shutil.rmtree(audio_dir, ignore_errors=True)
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
        dest_path, dest_rel_path = build_organized_output_path(
            data_dir=self.settings.data_path,
            category="videos_cine",
            title_or_prompt="secuencia_unida",
            gen_id=stitched_id,
            ext=".mp4",
        )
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
            file_path=dest_rel_path,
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
