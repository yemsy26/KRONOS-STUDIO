"""Consistent Social Smartphone Photo (`Estilo: Foto Móvil`) pipeline.

Produces authentic, high-resolution candid smartphone photography for social media while keeping
a saved avatar's exact face, traits, and body proportions locked across every new scenario via
`Biblia -> Elenco` + FLUX.1 Kontext `ReferenceLatent`.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from backend.core.output_organizer import move_file_into_organized_folder
from backend.db.series_bible import SeriesEntity, slugify_entity_name
from backend.image_engine import (
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    publishing,
)
from backend.llm.base import GenerationParams, PromptPlan
from backend.llm.chat_story_director import CreativeFormatId

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult

logger = logging.getLogger(__name__)

_SOCIAL_PHOTO_STRONG_RE = re.compile(
    r"\b("
    r"foto\s+(?:de\s+|con\s+|tirada\s+(?:por|con)\s+|tomada\s+(?:con|por)\s+)?(?:m[oó]vil|celular|tel[eé]fono|iphone|smartphone)|"
    r"estilo\s+foto\s+(?:m[oó]vil|celular|redes)|"
    r"avatar\s+(?:para\s+)?redes(?:\s+sociales)?|"
    r"foto\s+(?:para\s+)?(?:redes\s+sociales|instagram|facebook|perfil\s+social|influencer)|"
    r"selfie\s+realista"
    r")\b",
    re.IGNORECASE,
)

_REUSE_LAST_AVATAR_RE = re.compile(
    r"\b(el\s+mismo\s+avatar|la\s+misma\s+(?:chica|mujer|persona|modelo|avatar)|"
    r"el\s+mismo\s+(?:chico|hombre|personaje|modelo)|mi\s+avatar|"
    r"ahora\s+en\b|cambia(?:r)?\s+(?:el\s+)?(?:escenario|fondo|lugar)|en\s+otro\s+escenario)\b",
    re.IGNORECASE,
)

_AVATAR_NAME_RE = re.compile(
    r"\b(?:avatar|personaje|influencer|modelo|chica|chico|mujer|hombre|llamad[oa]|como)\s+"
    r"[\"“«]?([A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,20}(?:\s+[A-ZÁÉÍÓÚÜÑ][a-záéíóúüñ]{2,20})?)[\"”»]?"
)

_SMARTPHONE_OPTICS_EN = (
    "candid high-resolution smartphone photograph captured on a flagship phone 26mm f/1.8 lens, "
    "authentic natural ambient lighting, realistic natural skin texture and pores, natural stray hair strands, "
    "subtle natural handheld phone framing, genuine organic color science, "
    "zero studio lighting gloss, zero plastic airbrushed skin, zero AI sheen"
)

_IDENTITY_LOCK_PREFIX_EN = (
    "Keep the EXACT same person from the reference photo: preserve identical facial structure, eyes, nose, "
    "lips, eyebrows, hairstyle, skin tone, age, and body proportions without altering identity. "
    "Place this exact person naturally into the requested scene and pose: "
)

_SOCIAL_PHOTO_NEGATIVE_EN = (
    "changed face, different person, altered facial structure, plastic skin, airbrushed, waxy skin, "
    "over-processed HDR, glossy studio CGI, 3D render, anime, cartoon, deformed hands, extra fingers, "
    "bad anatomy, watermark, text, logo, blurry"
)


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )


class SocialPhotoIntent(BaseModel):
    """Detected intent for `Estilo: Foto Móvil` (consistent smartphone social avatar photography)."""

    enabled: bool = False
    aspect_ratio: Literal["4:5", "9:16", "1:1", "16:9"] = "4:5"
    width: int = 896
    height: int = 1120
    requested_avatar_name: str = ""
    wants_reuse_last: bool = False
    reason: str = ""


def detect_social_photo_request(
    user_prompt: str,
    *,
    force_format: CreativeFormatId = "auto",
    has_mask: bool = False,
    input_is_video: bool = False,
) -> SocialPhotoIntent:
    """Detect whether the user wants `Estilo: Foto Móvil` (high-res candid smartphone avatar photo)."""
    raw = (user_prompt or "").strip()
    if input_is_video or has_mask:
        return SocialPhotoIntent(enabled=False)
    if force_format in (
        "cine_video",
        "series_tutorial",
        "chat_story",
        "viral_challenge",
        "image",
        "avatar_studio",
    ):
        return SocialPhotoIntent(enabled=False)

    explicit = force_format == "social_photo"
    matched = bool(_SOCIAL_PHOTO_STRONG_RE.search(raw))
    if not explicit and not matched:
        return SocialPhotoIntent(enabled=False)

    low = _strip_accents(raw)
    if re.search(r"\b(9\s*:\s*16|stor(?:y|ies)|reel|tiktok|pantalla\s+vertical)\b", low):
        ar: Literal["4:5", "9:16", "1:1", "16:9"] = "9:16"
        w, h = 768, 1344
    elif re.search(r"\b(1\s*:\s*1|cuadrad[oa]|foto\s+de\s+perfil)\b", low):
        ar = "1:1"
        w, h = 1024, 1024
    elif re.search(r"\b(16\s*:\s*9|horizontal|youtube|panor[aá]mic)\b", low):
        ar = "16:9"
        w, h = 1152, 640
    else:
        ar = "4:5"
        w, h = 896, 1120

    name_m = _AVATAR_NAME_RE.search(raw)
    req_name = name_m.group(1).strip() if name_m else ""
    wants_reuse = bool(_REUSE_LAST_AVATAR_RE.search(raw))

    return SocialPhotoIntent(
        enabled=True,
        aspect_ratio=ar,
        width=w,
        height=h,
        requested_avatar_name=req_name,
        wants_reuse_last=wants_reuse,
        reason=(
            f"Estilo Foto Móvil ({ar} · {w}×{h}) con identidad de avatar fija"
            if explicit
            else f"Foto Móvil para redes detectada automáticamente ({ar} · {w}×{h})"
        ),
    )


def _resolve_social_avatar_entity(
    entities: list[SeriesEntity],
    *,
    user_prompt: str,
    requested_name: str,
    wants_reuse_last: bool,
    chat_id: str,
) -> SeriesEntity | None:
    """Find a matching saved avatar in `Biblia -> Elenco` so face & body stay identical across scenes."""
    prompt_plain = f" {_strip_accents(user_prompt)} "
    # Priority 1: Exact entity name mentioned in prompt or requested_name
    if requested_name:
        req_slug = slugify_entity_name(requested_name)
        for ent in entities:
            if ent.slug == req_slug and ent.reference_image_path:
                return ent
    for ent in entities:
        if not ent.reference_image_path:
            continue
        ent_plain = _strip_accents(ent.name).strip()
        if len(ent_plain) >= 3 and re.search(rf"\b{re.escape(ent_plain)}\b", prompt_plain):
            return ent

    # Priority 2: Explicit reuse of latest social avatar ("ahora en la playa", "el mismo avatar")
    if wants_reuse_last:
        social_ents = [
            e for e in entities if e.voice_speaker_id == "social_avatar" and e.reference_image_path
        ]
        if social_ents:
            return social_ents[0]
        chat_ents = [e for e in entities if e.chat_id == chat_id and e.reference_image_path]
        if chat_ents:
            return chat_ents[0]
    return None


async def run_social_photo_pipeline(
    orch: KronosOrchestrator,
    *,
    chat: dict[str, Any],
    user_prompt: str,
    social_intent: SocialPhotoIntent,
    provider: Literal["lmstudio", "ollama"],
    model_id: str,
    brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]],
    input_asset: dict[str, Any] | None = None,
    input_image_path: Path | None = None,
    quality_preset: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OrchestrationResult:
    """Execute `Estilo: Foto Móvil` — smartphone realism + locked avatar identity across scenarios."""
    from backend.core.orchestrator import OrchestrationResult, _emit

    chat_id = str(chat["id"])
    pipeline_t0 = time.perf_counter()

    saved_chars = orch.series_bible.list_entities(kind="character")
    matched_entity = (
        None
        if input_image_path is not None
        else _resolve_social_avatar_entity(
            saved_chars,
            user_prompt=user_prompt,
            requested_name=social_intent.requested_avatar_name,
            wants_reuse_last=social_intent.wants_reuse_last,
            chat_id=chat_id,
        )
    )
    resolved_ref_path: Path | None = input_image_path
    if resolved_ref_path is None and matched_entity is not None:
        cand = orch.series_bible.resolve_path(matched_entity.reference_image_path)
        if cand is not None and cand.exists():
            resolved_ref_path = cand

    has_identity_ref = resolved_ref_path is not None
    flux_ready = (
        orch.settings.comfyui_models_root / "unet" / orch.settings.flux_kontext_unet
    ).exists()
    z_ready = bool(orch.settings.detect_local_z_image_assets().get("available"))

    if has_identity_ref:
        mode: Literal["t2i", "edit"] = "edit"
        chosen_engine: Literal["flux_kontext", "z_image_turbo", "sdxl_checkpoint"] = (
            "flux_kontext" if flux_ready else "sdxl_checkpoint"
        )
    else:
        mode = "t2i"
        chosen_engine = (
            "z_image_turbo" if z_ready else ("flux_kontext" if flux_ready else "sdxl_checkpoint")
        )

    user_msg = orch.repo.add_message(
        chat_id=chat_id,
        role="user",
        content=user_prompt,
        input_asset_id=input_asset["id"] if input_asset else None,
    )
    gen = orch.repo.create_generation(
        chat_id=chat_id,
        user_message_id=user_msg["id"],
        modality="image",
        mode=mode,
        brain_provider=provider,
        brain_model=model_id,
        profile_id="realism",
        engine_name=f"comfyui_{chosen_engine}",
        checkpoint_name="",
        input_asset_id=input_asset["id"] if input_asset else None,
    )
    gen_id = str(gen["id"])
    orch._active_generation_id = gen_id

    current_stage_id: int | None = None
    current_stage_name = "llm_plan"
    stage_t0 = pipeline_t0
    comfy_used = False

    async def emit(
        stage: str,
        status: Literal["running", "completed", "failed", "cancelled", "skipped"],
        message: str,
        *,
        progress_pct: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if progress_callback is None:
            return
        snap = await orch.vram.get_snapshot()
        now = time.perf_counter()
        await _emit(
            progress_callback,
            PipelineProgressEvent(
                generation_id=gen_id,
                stage=stage,
                status=status,
                message=message,
                progress_pct=progress_pct,
                elapsed_ms=int((now - pipeline_t0) * 1000),
                stage_elapsed_ms=int((now - stage_t0) * 1000),
                vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
                vram_free_mb=snap.gpu.vram_free_mb if snap.gpu.available else None,
                ram_available_mb=snap.ram.ram_available_mb,
                timestamp=datetime.now(UTC).isoformat(),
                details=details or {},
            ),
        )

    async def begin_stage(stage: str, message: str) -> int:
        nonlocal stage_t0, current_stage_id, current_stage_name
        stage_t0 = time.perf_counter()
        current_stage_name = stage
        snap = await orch.vram.get_snapshot()
        row = orch.repo.start_stage(
            generation_id=gen_id,
            stage_name=stage,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_used_mb,
        )
        sid = int(row["id"])
        current_stage_id = sid
        await emit(stage, "running", message)
        return sid

    async def end_stage(
        st_id: int,
        stage: str,
        message: str,
        *,
        status: Literal["completed", "failed", "skipped"] = "completed",
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal current_stage_id
        snap = await orch.vram.get_snapshot()
        dur_ms = int((time.perf_counter() - stage_t0) * 1000)
        orch.repo.finish_stage(
            st_id,
            status=status,
            duration_ms=dur_ms,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_used_mb,
            details=details or {},
        )
        if current_stage_id == st_id:
            current_stage_id = None
        await emit(stage, status, message, progress_pct=100.0 if status == "completed" else None, details=details)

    async with orch.vram.gpu_lock:
        try:
            # ── Stage 1: Plan Smartphone Photo Prompt (with Identity Lock when avatar exists) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "llm_plan",
                (
                    f"Preparando Foto Móvil manteniendo identidad de {matched_entity.name}..."
                    if matched_entity is not None
                    else "Diseñando Foto Móvil natural en alta calidad..."
                ),
            )
            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)

            # Use PromptTranslator for high-precision Spanish->English scene description
            prompt_for_llm = (
                f"{user_prompt.strip()} (mantener exactamente el mismo rostro, rasgos y cuerpo del avatar de referencia; "
                f"cambiar solo escenario, pose e iluminación con estética real de foto tomada con celular en alta calidad)"
                if has_identity_ref
                else f"{user_prompt.strip()} (estética real de foto tomada con smartphone/móvil de alta calidad para redes sociales, luz ambiente natural, sin efecto plástico ni estudio artificial)"
            )
            plan: PromptPlan | None = None
            attempts = brain_failover_chain or [(provider, model_id)]
            for cand_prov, cand_model in attempts:
                try:
                    c_client = orch.get_llm_client(cand_prov)
                    await c_client.ensure_model_loaded(cand_model)
                    plan = await orch.translator.translate(
                        llm_client=c_client,
                        model_id=cand_model,
                        user_prompt=prompt_for_llm,
                        profile_id="realism",
                        mode=mode,
                        modality="image",
                        image_engine=chosen_engine,
                        input_image_path=resolved_ref_path,
                        param_overrides={
                            "width": social_intent.width,
                            "height": social_intent.height,
                            "detailer_mode": "off",
                        },
                        quality_preset=quality_preset or "balanced",
                    )
                    provider, model_id = cand_prov, cand_model
                    llm_client = c_client
                    break
                except Exception as exc:  # noqa: BLE001 - safe failover
                    logger.debug("Social photo brain %s/%s failed: %s", cand_prov, cand_model, exc)
                    continue

            with contextlib.suppress(Exception):
                await llm_client.unload_all()

            if plan is None:
                fallback_pos = f"portrait of person in {user_prompt.strip()}, {_SMARTPHONE_OPTICS_EN}"
                plan = PromptPlan(
                    modality="image",
                    mode=mode,
                    profile_id="realism",
                    image_engine=chosen_engine,
                    checkpoint_name=(
                        orch.settings.z_image_turbo_unet
                        if chosen_engine == "z_image_turbo"
                        else orch.settings.flux_kontext_unet
                    ),
                    scene_context=user_prompt.strip()[:180],
                    positive_prompt=fallback_pos,
                    negative_prompt=_SOCIAL_PHOTO_NEGATIVE_EN,
                    edit_instruction=fallback_pos if has_identity_ref else "",
                    assistant_reply="Foto móvil generada con estética orgánica de smartphone.",
                    reasoning="Foto Móvil natural en alta calidad.",
                    params=GenerationParams(
                        width=social_intent.width,
                        height=social_intent.height,
                        steps=8 if chosen_engine == "z_image_turbo" else 20,
                        guidance=1.0 if chosen_engine == "z_image_turbo" else 2.5,
                        sampler_name="res_multistep" if chosen_engine == "z_image_turbo" else "euler",
                        scheduler="simple" if chosen_engine == "z_image_turbo" else "beta",
                        denoise=1.0,
                        detailer_mode="off",
                        shift=3.0 if chosen_engine == "z_image_turbo" else 1.0,
                    ),
                    brain_provider=provider,
                    brain_model=model_id,
                )

            # Enforce smartphone optics + strict identity lock on the final English prompt
            pos_clean = plan.positive_prompt.strip()
            if has_identity_ref and "exact same person" not in pos_clean.lower():
                pos_clean = f"{_IDENTITY_LOCK_PREFIX_EN}{pos_clean}"
            if "smartphone" not in pos_clean.lower() and "26mm" not in pos_clean.lower():
                pos_clean = f"{pos_clean}, {_SMARTPHONE_OPTICS_EN}"
            neg_clean = (
                f"{plan.negative_prompt.strip()}, {_SOCIAL_PHOTO_NEGATIVE_EN}"
                if plan.negative_prompt.strip()
                else _SOCIAL_PHOTO_NEGATIVE_EN
            )
            tuned_params = plan.params.model_copy(
                update={
                    "width": social_intent.width,
                    "height": social_intent.height,
                }
            )
            plan = plan.model_copy(
                update={
                    "mode": mode,
                    "image_engine": chosen_engine,
                    "positive_prompt": pos_clean,
                    "negative_prompt": neg_clean,
                    "edit_instruction": pos_clean if has_identity_ref else "",
                    "params": tuned_params,
                }
            )

            await end_stage(
                st_plan,
                "llm_plan",
                (
                    f"Identidad anclada ({matched_entity.name}) · {social_intent.aspect_ratio} ({chosen_engine})."
                    if matched_entity is not None
                    else f"Plan Foto Móvil listo · {social_intent.aspect_ratio} ({chosen_engine})."
                ),
                details={
                    "identity_locked": has_identity_ref,
                    "avatar_name": matched_entity.name if matched_entity is not None else social_intent.requested_avatar_name,
                    "engine": chosen_engine,
                    "aspect_ratio": social_intent.aspect_ratio,
                },
            )

            # ── Stage 2: Execute Image Generation in ComfyUI (PNG chunks stripped cleanly on save) ──
            orch._check_cancelled(gen_id)
            st_img = await begin_stage(
                "comfyui_generate",
                f"Generando Foto Móvil ({social_intent.width}×{social_intent.height} · {chosen_engine})...",
            )
            await orch.vram.prepare_for_comfyui(enforce_thresholds=False)
            await orch.image_engine.ensure_running()
            comfy_used = True

            try:
                exec_res = await orch.image_engine.execute(
                    plan=plan,
                    generation_id=gen_id,
                    output_dir=orch.settings.outputs_dir,
                    input_image_path=resolved_ref_path,
                    progress_callback=progress_callback,
                )
            finally:
                with contextlib.suppress(Exception):
                    await orch.vram.release_comfyui(free_memory=True)
                comfy_used = False

            await end_stage(
                st_img,
                "comfyui_generate",
                f"Foto Móvil lista ({exec_res.width}×{exec_res.height} px).",
                details={"engine": exec_res.engine_name, "seed": plan.params.seed},
            )

            # Organize output cleanly into `data/outputs/<YYYY-MM-DD>/fotos_movil/`
            organized_title = (
                (matched_entity.name if matched_entity is not None else social_intent.requested_avatar_name)
                or user_prompt
            )
            final_img_path, final_rel_path = move_file_into_organized_folder(
                src_path=exec_res.output_path,
                data_dir=orch.settings.data_path,
                category="fotos_movil",
                title_or_prompt=organized_title,
                gen_id=gen_id,
            )
            # Register output asset in SQLite
            sha = exec_res.sha256 or hashlib.sha256(final_img_path.read_bytes()).hexdigest()
            output_asset = orch.repo.create_asset(
                chat_id=chat_id,
                asset_type="image",
                role="output",
                file_path=final_rel_path,
                original_filename=final_img_path.name,
                mime_type="image/png",
                width=exec_res.width,
                height=exec_res.height,
                size_bytes=final_img_path.stat().st_size,
                sha256=sha,
            )

            # Auto-persist brand-new named avatar (or unnamed first social avatar) in Biblia -> Elenco
            # so subsequent prompts ("ahora Sofía en el gimnasio") lock onto this exact face & body!
            saved_avatar_name = matched_entity.name if matched_entity is not None else ""
            if not has_identity_ref and final_img_path.exists():
                avatar_name = (
                    social_intent.requested_avatar_name
                    or f"Avatar Social {len(saved_chars) + 1}"
                )
                saved_ent = orch.series_bible.upsert_entity(
                    name=avatar_name,
                    kind="character",
                    visual_prompt_en=plan.scene_context or pos_clean[:220],
                    source_image_path=final_img_path,
                    voice_speaker_id="social_avatar",
                    personality_es="Avatar fotográfico consistente para redes sociales (Foto Móvil).",
                    gender="neutral",
                    chat_id=chat_id,
                )
                saved_avatar_name = saved_ent.name

            final_params: dict[str, Any] = {
                **plan.params.model_dump(),
                "modality": "image",
                "creative_format": "social_photo",
                "social_photo": True,
                "aspect_ratio": social_intent.aspect_ratio,
                "identity_locked": has_identity_ref,
                "avatar_name": saved_avatar_name,
                "engine": exec_res.engine_name,
                "auto_routed": True,
                "auto_route_reason": social_intent.reason,
            }
            if publishing.targets(user_prompt, video=False, size=(exec_res.width, exec_res.height)):
                await orch._publish(gen_id, user_prompt, output_asset, final_params, progress_callback)

            reply_text = (
                f"Foto Móvil ({social_intent.aspect_ratio}) lista manteniendo la identidad fija de **{saved_avatar_name}** "
                f"({exec_res.width}×{exec_res.height} px · estética natural de smartphone, sin metadatos internos de ComfyUI)."
                if has_identity_ref and saved_avatar_name
                else (
                    f"Foto Móvil ({social_intent.aspect_ratio}) lista y guardada en **Biblia → Elenco** como **{saved_avatar_name}**. "
                    f"En tu próximo mensaje escribe \"{saved_avatar_name} ahora en ...\" para cambiar de escenario sin alterar su rostro ni cuerpo."
                )
            )
            assistant_msg = orch.repo.add_message(
                chat_id=chat_id,
                role="assistant",
                content=reply_text,
            )
            total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
            orch.repo.update_generation(
                gen_id,
                status="completed",
                assistant_message_id=assistant_msg["id"],
                output_asset_id=output_asset["id"],
                positive_prompt=plan.positive_prompt,
                negative_prompt=plan.negative_prompt,
                edit_instruction=plan.edit_instruction,
                llm_reasoning=plan.reasoning,
                params=final_params,
                total_duration_ms=total_ms,
                completed=True,
            )
            return OrchestrationResult(
                generation=orch.repo.get_generation(gen_id),
                user_message=user_msg,
                assistant_message=assistant_msg,
                input_asset=input_asset,
                output_asset=output_asset,
                total_duration_ms=total_ms,
            )
        except Exception as exc:
            if comfy_used:
                with contextlib.suppress(Exception):
                    await orch.vram.release_comfyui(free_memory=True)
            status_val: Literal["cancelled", "failed"] = (
                "cancelled" if isinstance(exc, MediaGenerationCancelledError) else "failed"
            )
            if current_stage_id is not None:
                await end_stage(current_stage_id, current_stage_name, str(exc), status="failed")
            orch.repo.update_generation(
                gen_id,
                status=status_val,
                error_message=str(exc),
                total_duration_ms=int((time.perf_counter() - pipeline_t0) * 1000),
                completed=True,
            )
            raise
        finally:
            orch._active_generation_id = None
            orch._cancel_requested_for.discard(gen_id)
