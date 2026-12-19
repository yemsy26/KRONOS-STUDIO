"""End-to-end generation orchestrator: VRAM guardrails -> LLM/VLM plan -> ComfyUI -> SQLite persistence."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import inspect
import io
import secrets
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from PIL import Image, UnidentifiedImageError
from pydantic import BaseModel

from backend.audio_engine import (
    AudioIntent,
    ChatVoiceBank,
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
from backend.config import Settings, get_settings
from backend.core.profiles import (
    VIDEO_I2V_CFG,
    VIDEO_I2V_SHIFT,
    get_sdxl_recipe,
    get_video_recipe,
    snap_video_dimension,
    snap_video_frames,
)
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
    extract_clean_continuation_frame,
    extract_last_frame,
    match_image_color_to_reference,
    probe_video_metadata,
    stitch_video_clips,
)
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
from backend.llm.lmstudio_client import LMStudioClient
from backend.llm.ollama_client import OllamaClient
from backend.llm.prompt_translator import (
    VIDEO_I2V_NEGATIVE_GUARDS,
    VIDEO_NEGATIVE_BASELINE,
    PromptTranslator,
    detect_framing_intent,
    detect_video_aspect,
    detect_video_slow_motion,
)
from backend.llm.video_director import detect_long_video_request, plan_video_storyboard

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
        music_client: LocalMusicClient | None = None,
        upscaler_client: LocalVideoUpscalerClient | None = None,
        voice_bank: ChatVoiceBank | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.repo = repository
        self.vram = vram_manager or VRAMManager(self.settings)
        self.lmstudio: BaseLLMClient = lmstudio_client or LMStudioClient(self.settings)
        self.ollama: BaseLLMClient = ollama_client or OllamaClient(self.settings)
        self.translator = prompt_translator or PromptTranslator()
        self.image_engine: BaseMediaEngine = image_engine or ComfyUIClient(self.settings)
        self.tts_client: LocalTTSClient = tts_client or LocalTTSClient(self.settings)
        self.lipsync_client: LocalLipSyncClient = lipsync_client or LocalLipSyncClient(self.settings)
        self.music_client: LocalMusicClient = music_client or LocalMusicClient(self.settings)
        self.upscaler_client: LocalVideoUpscalerClient = upscaler_client or LocalVideoUpscalerClient(
            self.settings
        )
        self.voice_bank: ChatVoiceBank = voice_bank or ChatVoiceBank(
            self.settings.data_path / "voices"
        )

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
        begin_stage: Any,
        end_stage: Any,
    ) -> dict[str, Any]:
        """Autonomously upscale video 2x (up to 1080p) via isolated GPU SPAN fp16 subprocess."""
        if not video_path.exists() or video_path.stat().st_size < 2048:
            return {"upscaled": False, "reason": "mock_or_missing_video"}
        if bypass_policy:
            if max(int(width or 0), int(height or 0)) >= 1440:
                return {"upscaled": False, "reason": "already_hd"}
        elif not should_auto_upscale_video(
            user_prompt,
            width=width,
            height=height,
            enabled_by_config=self.settings.video_auto_upscale,
        ):
            return {"upscaled": False, "reason": "skipped_by_policy"}
        caps = self.upscaler_client.detect_capabilities()
        if not caps.get("available"):
            return {"upscaled": False, "reason": "upscaler_unavailable"}

        self._check_cancelled(gen_id)
        await self.vram.release_comfyui(free_memory=True)
        st_up = await begin_stage(
            "video_upscale",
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
            )
            if (
                res.get("upscaled")
                and upscaled_mp4.exists()
                and upscaled_mp4.stat().st_size > 1024
            ):
                upscaled_mp4.replace(video_path)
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
        audio_intent_override: AudioIntent | None = None,
        chat_id: str | None = None,
        allow_voice_clone: bool = True,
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
            if callable(foley_caps_fn):
                caps = await foley_caps_fn()
                can_foley = bool(caps.get("available"))
            else:
                can_foley = True

        if not can_tts and not can_foley and not can_music:
            return {"mixed": False, "audio_engines_ready": False}

        audio_tmp = self.settings.temp_dir / f"audio_{gen_id[:10]}"
        audio_tmp.mkdir(parents=True, exist_ok=True)
        try:
            # 1. Free ComfyUI before planning audio script with LLM
            await self.vram.release_comfyui(free_memory=True)
            await self.vram.prepare_for_llm(provider)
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
                            "speakers": [c.speaker_id for c in script.cast],
                            "voice_cloned_speakers": cloned_speakers,
                        },
                    )
                except Exception as exc:  # noqa: BLE001
                    await end_stage(
                        st_tts,
                        "audio_tts",
                        f"TTS omitido de forma segura: {exc}",
                        status="skipped",
                    )
                    synth_lines = []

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
                    mus_res = await self.music_client.generate_soundtrack(
                        prompt=script.music_prompt,
                        duration_s=duration_s,
                        output_path=cand_music,
                        seed=secrets.randbelow(2_147_483_000) + 1,
                    )
                    if mus_res.get("generated") and cand_music.exists() and cand_music.stat().st_size > 44:
                        music_path = cand_music
                        await end_stage(
                            st_mus,
                            "audio_music",
                            f"Banda sonora dedicada generada ({mus_res.get('duration_s', round(duration_s, 1))}s estéreo).",
                            details={
                                "engine": "musicgen_stereo_medium",
                                "music_prompt": script.music_prompt,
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

            # 3b. Autonomous Lip-Sync (MuseTalk 1.5 fp16) BEFORE unified 2x SPAN 1080p upscale so
            # MuseTalk runs at native 544p (face < 256px -> zero upscale softness, 2x faster) and
            # SPAN 2x then upscales eyes, skin, hair, and synced lips TOGETHER in one unified pass.
            lipsync_applied = False
            lipsync_frames = 0
            lipsync_reason = ""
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
                        sync_res = await self.lipsync_client.sync_video(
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
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                f"Lip-Sync aplicado ({lipsync_frames} cuadros sincronizados sin costuras).",
                                details={
                                    "engine": "musetalk_v15",
                                    "frames_synced": lipsync_frames,
                                    "faces_detected": int(sync_res.get("faces_detected") or 0),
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
        progress_callback: ProgressCallback | None,
    ) -> OrchestrationResult:
        """Execute instant chat post-edits (mute, voice/audio redub, 1080p upscale, clean ASS subtitles)
        without re-rendering Wan 2.2."""
        chat_id = str(chat["id"])
        provider: Literal["lmstudio", "ollama"] = (
            brain_provider or chat.get("brain_provider") or self.settings.default_brain_provider
        )
        model_id = (brain_model or chat.get("brain_model") or "").strip()
        if not model_id:
            model_id = (
                self.settings.lmstudio_default_model
                if provider == "lmstudio"
                else self.settings.ollama_default_model
            )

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
            work_mp4 = self.settings.outputs_dir / f"{gen_id}.mp4"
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
                    file_path=f"outputs/{work_mp4.name}",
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
                    progress_callback=progress_callback,
                )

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

                # ── Autonomous Long-Form Multi-Shot Director (10s / 15s / 30s / 60s+) ──
                video_recipe_base = get_video_recipe(
                    str(quality_preset) if quality_preset else "fast",
                    video_engine=effective_video_engine,
                )
                long_video_intent = (
                    detect_long_video_request(
                        user_prompt,
                        base_clip_duration_s=video_recipe_base.duration_s,
                        has_input_image=(input_image_path is not None),
                    )
                    if (is_video and not is_continuation)
                    else None
                )
                if long_video_intent is not None and long_video_intent.is_multi_shot:
                    self._check_cancelled(gen_id)
                    shot_frames = snap_video_frames(
                        int(
                            effective_overrides.get("frames")
                            or long_video_intent.recommended_frames_per_shot
                            or video_recipe_base.frames
                        )
                    )
                    base_fps = max(
                        8,
                        min(60, int(effective_overrides.get("fps") or video_recipe_base.fps)),
                    )
                    est_shot_s = round(shot_frames / float(base_fps), 2)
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
                    await end_stage(
                        st_dir,
                        "director_plan",
                        f"Storyboard listo: {len(storyboard.shots)} tomas con Biblia de Escena bloqueada.",
                        details={
                            "shot_count": len(storyboard.shots),
                            "target_duration_s": long_video_intent.target_duration_s,
                            "scene_bible": storyboard.scene_bible,
                        },
                    )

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
                                    positive_prompt=shot.angle_keyframe_prompt,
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
                                angle_exec = await self.image_engine.execute(
                                    plan=angle_plan,
                                    generation_id=f"{gen_id}_a{shot.index:02d}",
                                    output_dir=director_tmp,
                                    input_image_path=master_keyframe_path,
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
                                    trim_tail_frames=2,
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
                            shot_neg = ", ".join(neg_tokens)
                            grade_suffix = (
                                f", {storyboard.style_grade}" if storyboard.style_grade else ""
                            )
                            shot_pos = (
                                f"{shot.motion_prompt.rstrip('.')}. Consistent scene bible: "
                                f"{storyboard.scene_bible[:240]}{grade_suffix}"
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
                                edit_instruction=shot.motion_prompt[:220] if shot_v_mode == "i2v" else "",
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

                            shot_exec = await self.image_engine.execute(
                                plan=shot_plan,
                                generation_id=f"{gen_id}_s{shot.index:02d}",
                                output_dir=director_tmp,
                                input_image_path=shot_input_image,
                                progress_callback=forward_comfy_progress,
                            )
                            shot_qc = await asyncio.to_thread(
                                analyze_video_quality,
                                shot_exec.output_path,
                                temp_dir=director_tmp,
                            )
                            shot_retried = False
                            if shot_qc.analyzed and shot_qc.is_frozen:
                                shot_retried = True
                                retry_shot_plan = shot_plan.model_copy(deep=True)
                                retry_shot_plan.params.seed = secrets.randbelow(9_007_199_254_740_990) + 1
                                retry_shot_plan.positive_prompt = (
                                    "Vivid energetic continuous natural motion at real-time speed, "
                                    f"{retry_shot_plan.positive_prompt}"
                                )
                                retry_exec = await self.image_engine.execute(
                                    plan=retry_shot_plan,
                                    generation_id=f"{gen_id}_s{shot.index:02d}_r1",
                                    output_dir=director_tmp,
                                    input_image_path=shot_input_image,
                                    progress_callback=forward_comfy_progress,
                                )
                                retry_qc = await asyncio.to_thread(
                                    analyze_video_quality,
                                    retry_exec.output_path,
                                    temp_dir=director_tmp,
                                )
                                if retry_qc.motion_score > shot_qc.motion_score and not retry_qc.is_chaotic:
                                    shot_exec.output_path.unlink(missing_ok=True)
                                    shot_exec = retry_exec
                                    shot_qc = retry_qc
                                else:
                                    retry_exec.output_path.unlink(missing_ok=True)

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
                                    "continuity": "angle_cut" if used_angle_cut else "continue",
                                    "action_es": shot.action_es,
                                    "motion_score": shot_qc.motion_score,
                                    "color_drift": shot_qc.color_drift,
                                    "retried": shot_retried,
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
                        final_mp4 = self.settings.outputs_dir / f"{gen_id}.mp4"
                        stitch_info = await asyncio.to_thread(
                            stitch_video_clips,
                            shot_paths,
                            final_mp4,
                            temp_dir=director_tmp,
                            trim_tail_frames=2,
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
                        gen_id=gen_id,
                        video_path=final_mp4,
                        duration_s=out_dur_ms / 1000.0,
                        user_prompt=user_prompt,
                        scene_context=storyboard.scene_bible,
                        llm_client=llm_client,
                        provider=provider,
                        model_id=model_id,
                        shot_actions=[s.action_es for s in storyboard.shots],
                        width=out_w,
                        height=out_h,
                        chat_id=chat_id,
                        begin_stage=begin_stage,
                        end_stage=end_stage,
                    )
                    director_upscale_info: dict[str, Any] = audio_mix_info.get("upscale") or {}
                    if not director_upscale_info.get("upscaled"):
                        director_upscale_info = await self._apply_autonomous_video_upscale(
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
                    final_bytes = final_mp4.read_bytes()
                    final_sha = hashlib.sha256(final_bytes).hexdigest()

                    total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
                    output_asset = self.repo.create_asset(
                        chat_id=chat_id,
                        role="output",
                        asset_type="video",
                        file_path=f"outputs/{final_mp4.name}",
                        original_filename=final_mp4.name,
                        mime_type="video/mp4",
                        width=out_w,
                        height=out_h,
                        duration_ms=out_dur_ms,
                        size_bytes=len(final_bytes),
                        sha256=final_sha,
                    )
                    assistant_msg = self.repo.add_message(
                        chat_id=chat_id,
                        role="assistant",
                        content=(
                            f"{storyboard.assistant_reply} "
                            f"({len(shot_paths)} tomas · {out_dur_ms / 1000.0:.1f}s @ {out_fps} fps)."
                        ),
                    )
                    director_params: dict[str, Any] = {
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
                        "frames": shot_frames * len(shot_paths),
                        "base_fps": base_fps,
                        "fps": out_fps,
                        "rife_interpolated": out_fps > base_fps,
                        "cinematic_finish": cine_ok,
                        "duration_s": round(out_dur_ms / 1000.0, 2),
                        "quality_preset": quality_preset or "fast",
                        "scene_context": storyboard.scene_bible[:320],
                        "director": {
                            "scene_bible": storyboard.scene_bible,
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
                    if audio_mix_info.get("mixed"):
                        director_params["audio_mixed"] = True
                        director_params["audio_has_dialogue"] = bool(audio_mix_info.get("has_dialogue"))
                        director_params["audio_has_foley"] = bool(audio_mix_info.get("has_foley"))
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
                    single_audio_info = await self._apply_autonomous_video_audio(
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
                    if not single_upscale_info.get("upscaled"):
                        single_upscale_info = await self._apply_autonomous_video_upscale(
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
                    if single_audio_info.get("mixed") or single_upscale_info.get("upscaled"):
                        comfy_already_released = True
                        muxed_bytes = exec_result.output_path.read_bytes()
                        exec_result.size_bytes = len(muxed_bytes)
                        exec_result.sha256 = hashlib.sha256(muxed_bytes).hexdigest()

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
