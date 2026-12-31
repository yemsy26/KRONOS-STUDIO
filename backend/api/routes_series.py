"""Series Bible REST endpoints: characters/sets, season episodes, and named reusable voices."""

from __future__ import annotations

import asyncio
import shutil
import tempfile
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import APIRouter, BackgroundTasks, File, Form, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from backend.api.deps import ContainerDep
from backend.audio_engine import AudioScript, DialogueLine, VoiceCharacter
from backend.audio_engine.voice_studio import (
    DEFAULT_RECORDING_GUIDE_ES,
    prepare_voice_sample_wav,
    transcribe_voice_sample_offline,
)
from backend.core.avatar_lora_pipeline import list_local_lora_files
from backend.core.avatar_studio_pipeline import list_avatar_studio_presets
from backend.db.chat_showrunner import (
    ChatSeriesShowrunner,
    ShowrunnerCastMember,
    ShowrunnerGuestArchetype,
)
from backend.db.creator_personas import (
    build_creator_daily_prompt,
    build_creator_portrait_prompt,
    build_creator_voice_description,
    list_creator_presets_payload,
)
from backend.db.series_bible import (
    EntityKind,
    SeriesEntity,
    SeriesVoice,
    VoiceSourceKind,
    slugify_entity_name,
)
from backend.image_engine.avatar_cutout import extract_avatar_cutout

router = APIRouter(prefix="/api/series", tags=["series"])


class AssignEntityVoiceRequest(BaseModel):
    voice_slug: str | None = None


class AssignEntityLoraRequest(BaseModel):
    lora_filename: str = Field(default="", max_length=160)
    trigger_word: str = Field(default="", max_length=48)
    strength: float = Field(default=0.85, ge=0.1, le=1.5)
    checkpoint: str = Field(default="", max_length=180)


class SaveEntityFromAssetRequest(BaseModel):
    asset_id: str = Field(min_length=4, max_length=64)
    name: str = Field(min_length=2, max_length=48)
    gender: Literal["female", "male", "neutral"] = "neutral"


class TrainEntityLoraRequest(BaseModel):
    checkpoint_name: str = Field(default="", max_length=180)
    steps: int = Field(default=280, ge=40, le=800)
    rank: int = Field(default=16, ge=8, le=32)
    resolution: int = Field(default=768, ge=512, le=1024)
    angle_count: int = Field(default=12, ge=4, le=12)


class UpdateEntityProfileRequest(BaseModel):
    personality_es: str | None = Field(default=None, max_length=240)
    persona_archetype: str | None = Field(default=None, max_length=32)
    speech_style_es: str | None = Field(default=None, max_length=220)
    niche_es: str | None = Field(default=None, max_length=140)
    scenario_preset: str | None = Field(default=None, max_length=48)
    platform_target: str | None = Field(default=None, max_length=32)
    visual_prompt_en: str | None = Field(default=None, max_length=960)
    gender: Literal["female", "male", "neutral"] | None = None
    voice_slug: str | None = None
    update_voice: bool = False


class DesignVoiceRequest(BaseModel):
    name: str = Field(min_length=2, max_length=48)
    voice_description: str = Field(min_length=4, max_length=320)
    gender: Literal["female", "male", "neutral"] = "neutral"
    sample_text: str = Field(default=DEFAULT_RECORDING_GUIDE_ES, max_length=260)


class UpsertShowrunnerRequest(BaseModel):
    slug: str = Field(default="chat_terror_adolescente", max_length=64)
    title: str = Field(min_length=2, max_length=120)
    platform: str = Field(default="Facebook", max_length=48)
    tone: str = Field(default="", max_length=280)
    min_duration_s: int = Field(default=300, ge=60, le=960)
    max_duration_s: int = Field(default=600, ge=60, le=960)
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    cast: list[ShowrunnerCastMember] | None = None
    guest_pool: list[ShowrunnerGuestArchetype] | None = None
    phenomena_pool: list[str] | None = None
    locations_pool: list[str] | None = None


def _serialize_entity(container: ContainerDep, ent: SeriesEntity) -> dict[str, Any]:
    ref_path = container.series_bible.resolve_path(ent.reference_image_path)
    loop_path = container.series_bible.resolve_path(ent.presenter_loop_path)
    linked_voice = (
        ent.voice_speaker_id.removeprefix("voice:").strip()
        if ent.voice_speaker_id.startswith("voice:")
        else None
    )
    ep_count = len(container.series_bible.list_episodes_by_presenter(ent.slug)) if ent.kind == "character" else 0
    data = ent.model_dump()
    data["image_url"] = f"/api/series/entities/{ent.slug}/image" if ref_path is not None else None
    cutout_path = container.settings.data_path / "series_bible" / f"{ent.slug}_cutout.png"
    data["has_cutout"] = cutout_path.exists()
    data["cutout_url"] = f"/api/series/entities/{ent.slug}/cutout" if cutout_path.exists() else None
    lora_path = (
        container.settings.comfyui_models_root / "loras" / ent.lora_filename
        if ent.lora_filename
        else None
    )
    data["lora_ready"] = bool(lora_path is not None and lora_path.exists())
    ds_dir = container.settings.data_path / "series_bible" / "datasets" / ent.slug
    data["dataset_images_count"] = (
        len([p for p in ds_dir.glob("*.png")]) if ds_dir.exists() else 0
    )
    data["has_presenter_loop"] = loop_path is not None
    data["linked_voice_slug"] = linked_voice or None
    data["episodes_count"] = ep_count
    data["daily_tutorial_prompt_es"] = (
        build_creator_daily_prompt(
            name=ent.name,
            niche_es=ent.niche_es,
            platform_target=ent.platform_target,
            persona_archetype=ent.persona_archetype,
        )
        if ent.kind == "character"
        else ""
    )
    return data


@router.get("/creator-presets")
async def get_creator_persona_presets() -> dict[str, Any]:
    """Return personality archetypes, Ditto-safe smartphone scenarios, and platform presets for Creator Personas."""
    return list_creator_presets_payload()


@router.get("/avatar-studio-presets")
async def get_avatar_studio_presets(container: ContainerDep) -> dict[str, Any]:
    """Return Estudio de Avatar presets, local SDXL checkpoints, local LoRAs, and live LoRA trainer state."""
    payload = list_avatar_studio_presets()
    sdxl_ckpts = container.settings.list_local_sdxl_checkpoints()
    local_loras = list_local_lora_files(container.settings)
    for lvl in payload["levels"]:
        if lvl["id"] == "explicito":
            lvl["ready"] = bool(sdxl_ckpts)
            lvl["desc_es"] = (
                "SDXL + LoRA propio del avatar ficticio (entrena 1 clic o vincula un .safetensors local)."
                if sdxl_ckpts
                else "Requiere al menos un checkpoint SDXL en modelos_activos/checkpoints/."
            )
    payload["sdxl_checkpoints"] = sdxl_ckpts
    payload["default_sdxl_checkpoint"] = (
        container.settings.select_sdxl_checkpoint(prefer_adult=True) if sdxl_ckpts else ""
    )
    payload["local_loras"] = local_loras
    payload["lora_training"] = container.lora_trainer.get_status()
    return payload


@router.get("/lora-training/status")
async def get_lora_training_status(container: ContainerDep) -> dict[str, Any]:
    """Return live progress of the local SDXL avatar LoRA trainer."""
    return container.lora_trainer.get_status()


@router.post("/lora-training/cancel")
async def cancel_lora_training(container: ContainerDep) -> dict[str, Any]:
    """Cancel any active local SDXL avatar LoRA training job cleanly."""
    return container.lora_trainer.request_cancel()


@router.post("/entities/from-asset")
async def save_entity_from_asset(
    payload: SaveEntityFromAssetRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Save an existing KRONOS-generated image directly into Biblia -> Elenco as a fictional avatar."""
    asset = container.repo.get_asset(payload.asset_id)
    if asset is None or asset.get("asset_type") != "image":
        raise HTTPException(status_code=404, detail="Imagen generada no encontrada.")
    if str(asset.get("role") or "") == "upload":
        raise HTTPException(
            status_code=400,
            detail="Solo se pueden guardar como avatar ficticio imágenes generadas dentro de KRONOS STUDIO.",
        )
    img_path = container.orchestrator.resolve_asset_path(asset)
    if not img_path.exists():
        raise HTTPException(status_code=404, detail="Archivo de imagen no encontrado en disco.")

    origin = container.repo.get_asset_origin_generation(str(asset["id"]))
    visual_prompt = str((origin or {}).get("positive_prompt") or "").strip()

    ent = container.series_bible.upsert_entity(
        name=payload.name.strip(),
        kind="character",
        gender=payload.gender,
        visual_prompt_en=visual_prompt,
        source_image_path=img_path,
        voice_speaker_id="avatar_studio",
        chat_id=str(asset.get("chat_id") or "") or None,
    )
    bible_dir = container.settings.data_path / "series_bible"
    bible_dir.mkdir(parents=True, exist_ok=True)
    cutout_p = bible_dir / f"{ent.slug}_cutout.png"
    neutral_p = bible_dir / f"{ent.slug}_neutral.png"
    cut_rep = await extract_avatar_cutout(
        settings=container.settings,
        source_image_path=img_path,
        out_cutout_rgba=cutout_p,
        out_neutral_rgb=neutral_p,
    )
    if "gray" in visual_prompt.lower() or "gris" in visual_prompt.lower() or "studio" in visual_prompt.lower():
        # Preserve pristine studio portrait as neutral reference so hair/fingers are never clipped
        shutil.copy2(img_path, neutral_p)
    return {
        "entity": _serialize_entity(container, ent),
        "cutout_ok": bool(cut_rep.get("ok")),
    }


@router.post("/entities/{slug}/train-lora")
async def start_entity_lora_training(
    slug: str,
    payload: TrainEntityLoraRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Generate 12 multi-angle synthetic images & train a dedicated SDXL LoRA for a fictional adult avatar."""
    try:
        return container.lora_trainer.start_training(
            container=container,
            avatar_slug=slug,
            checkpoint_name=payload.checkpoint_name,
            steps=payload.steps,
            rank=payload.rank,
            resolution=payload.resolution,
            angle_count=payload.angle_count,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc


@router.patch("/entities/{slug}/lora")
async def assign_entity_lora(
    slug: str,
    payload: AssignEntityLoraRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Link or unlink an existing local `.safetensors` LoRA file on a saved avatar entity."""
    if payload.lora_filename.strip():
        cand = container.settings.comfyui_models_root / "loras" / Path(payload.lora_filename).name
        if not cand.exists():
            raise HTTPException(
                status_code=404,
                detail=f"Archivo LoRA '{cand.name}' no encontrado en modelos_activos/loras/.",
            )
    try:
        ent = container.series_bible.assign_lora_to_entity(
            slug,
            lora_filename=payload.lora_filename,
            trigger_word=payload.trigger_word,
            strength=payload.strength,
            checkpoint=payload.checkpoint,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return {"entity": _serialize_entity(container, ent)}


def _serialize_voice(container: ContainerDep, voice: SeriesVoice) -> dict[str, Any]:
    wav_p = container.series_bible.resolve_path(voice.wav_path)
    data = voice.model_dump()
    data["audio_url"] = f"/api/series/voices/{voice.slug}/audio" if wav_p is not None else None
    return data


@router.get("/entities")
async def list_series_entities(
    container: ContainerDep,
    kind: Annotated[EntityKind | None, Query()] = None,
) -> dict[str, Any]:
    """List saved characters/presenters and sets reusable across episodes and chats."""
    items = container.series_bible.list_entities(kind=kind)
    return {
        "entities": [_serialize_entity(container, item) for item in items],
        "count": len(items),
    }


@router.get("/entities/{slug}/image")
async def get_series_entity_image(slug: str, container: ContainerDep) -> FileResponse:
    """Serve the saved reference portrait or set image for a Series Bible entity."""
    ent = container.series_bible.get_by_slug(slug)
    if ent is None:
        raise HTTPException(status_code=404, detail="Entidad no encontrada en la Biblia de Serie.")
    path = container.series_bible.resolve_path(ent.reference_image_path)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Imagen de referencia no encontrada en disco.")
    return FileResponse(path)


@router.get("/entities/{slug}/cutout")
async def get_series_entity_cutout(slug: str, container: ContainerDep) -> FileResponse:
    """Serve the transparent background-free PNG cutout for an Estudio de Avatar entity."""
    ent = container.series_bible.get_by_slug(slug)
    if ent is None:
        raise HTTPException(status_code=404, detail="Entidad no encontrada en la Biblia de Serie.")
    path = container.settings.data_path / "series_bible" / f"{ent.slug}_cutout.png"
    if not path.exists():
        raise HTTPException(status_code=404, detail="Recorte sin fondo no disponible aún.")
    return FileResponse(path, media_type="image/png", filename=f"{ent.slug}_sin_fondo.png")


@router.patch("/entities/{slug}/voice")
async def assign_series_entity_voice(
    slug: str,
    payload: AssignEntityVoiceRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Bind or unbind a named reusable voice to a saved character/presenter."""
    try:
        updated = container.series_bible.assign_voice_to_entity(slug, payload.voice_slug)
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Personaje no encontrado en la Biblia de Serie.")
    return {"entity": _serialize_entity(container, updated)}


@router.post("/entities")
async def create_series_entity(
    container: ContainerDep,
    name: Annotated[str, Form()],
    personality_es: Annotated[str, Form()] = "",
    persona_archetype: Annotated[str, Form()] = "",
    speech_style_es: Annotated[str, Form()] = "",
    niche_es: Annotated[str, Form()] = "",
    scenario_preset: Annotated[str, Form()] = "",
    platform_target: Annotated[str, Form()] = "TikTok",
    visual_prompt_en: Annotated[str, Form()] = "",
    gender: Annotated[Literal["female", "male", "neutral"], Form()] = "neutral",
    voice_slug: Annotated[str, Form()] = "",
    kind: Annotated[EntityKind, Form()] = "character",
    avatar: Annotated[UploadFile | None, File()] = None,
) -> dict[str, Any]:
    """Create or customize a recurring channel character with personality, niche, safe scenario, voice, and optional avatar."""
    clean_name = name.strip()
    if len(clean_name) < 2:
        raise HTTPException(status_code=422, detail="Escribe un nombre válido (mín. 2 caracteres).")

    voice_speaker_id = ""
    if voice_slug.strip():
        voice = container.series_bible.get_voice_by_slug(voice_slug.strip())
        if voice is None:
            raise HTTPException(status_code=404, detail=f"Voz '{voice_slug}' no encontrada.")
        voice_speaker_id = f"voice:{voice.slug}"
    elif kind == "character":
        voice_speaker_id = f"presenter_{slugify_entity_name(clean_name)[:32]}"

    final_vis = visual_prompt_en.strip()
    if kind == "character" and not final_vis and (persona_archetype.strip() or scenario_preset.strip() or niche_es.strip()):
        final_vis = build_creator_portrait_prompt(
            name=clean_name,
            gender=gender,
            persona_archetype=persona_archetype.strip(),
            scenario_preset=scenario_preset.strip(),
        )
    final_vdesc = (
        build_creator_voice_description(gender=gender, persona_archetype=persona_archetype.strip())
        if (kind == "character" and persona_archetype.strip())
        else ""
    )

    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(container.settings.temp_dir)) as td:
        src_img: Path | None = None
        if avatar is not None:
            raw = await avatar.read()
            if raw and len(raw) > 128:
                if len(raw) > 15 * 1024 * 1024:
                    raise HTTPException(status_code=413, detail="La imagen de perfil supera 15 MB.")
                ext = Path(avatar.filename or "avatar.png").suffix.lower() or ".png"
                if ext not in (".png", ".jpg", ".jpeg", ".webp"):
                    ext = ".png"
                src_img = Path(td) / f"avatar{ext}"
                src_img.write_bytes(raw)
        created = container.series_bible.upsert_entity(
            name=clean_name,
            kind=kind,
            visual_prompt_en=final_vis,
            source_image_path=src_img,
            voice_speaker_id=voice_speaker_id,
            voice_description=final_vdesc,
            personality_es=personality_es.strip(),
            persona_archetype=persona_archetype.strip(),
            speech_style_es=speech_style_es.strip(),
            niche_es=niche_es.strip(),
            scenario_preset=scenario_preset.strip(),
            platform_target=platform_target.strip() or "TikTok",
            gender=gender,
        )
    return {"entity": _serialize_entity(container, created)}


@router.patch("/entities/{slug}")
async def update_series_entity_profile(
    slug: str,
    payload: UpdateEntityProfileRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Update a character's personality/archetype/niche/scenario, visual description, gender, or linked voice."""
    existing = container.series_bible.get_by_slug(slug)
    if existing is None:
        raise HTTPException(status_code=404, detail="Personaje no encontrado en la Biblia de Serie.")
    next_vis = payload.visual_prompt_en
    next_vdesc: str | None = None
    eff_gender = payload.gender or existing.gender
    eff_arch = payload.persona_archetype if payload.persona_archetype is not None else existing.persona_archetype
    eff_scen = payload.scenario_preset if payload.scenario_preset is not None else existing.scenario_preset
    if (
        existing.kind == "character"
        and next_vis is None
        and (payload.scenario_preset is not None or payload.persona_archetype is not None)
        and (eff_scen or eff_arch)
    ):
        next_vis = build_creator_portrait_prompt(
            name=existing.name,
            gender=eff_gender,
            persona_archetype=eff_arch,
            scenario_preset=eff_scen,
        )
    if existing.kind == "character" and payload.persona_archetype is not None and eff_arch:
        next_vdesc = build_creator_voice_description(gender=eff_gender, persona_archetype=eff_arch)
    try:
        updated = container.series_bible.update_entity_profile(
            slug,
            personality_es=payload.personality_es,
            persona_archetype=payload.persona_archetype,
            speech_style_es=payload.speech_style_es,
            niche_es=payload.niche_es,
            scenario_preset=payload.scenario_preset,
            platform_target=payload.platform_target,
            visual_prompt_en=next_vis,
            voice_description=next_vdesc,
            gender=payload.gender,
            voice_slug=payload.voice_slug,
            update_voice=payload.update_voice,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    if updated is None:
        raise HTTPException(status_code=404, detail="Personaje no encontrado en la Biblia de Serie.")
    return {"entity": _serialize_entity(container, updated)}


@router.post("/entities/{slug}/image")
async def upload_series_entity_avatar(
    slug: str,
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
) -> dict[str, Any]:
    """Upload or replace a character's profile photo inside the Series Bible."""
    if container.series_bible.get_by_slug(slug) is None:
        raise HTTPException(status_code=404, detail="Personaje no encontrado en la Biblia de Serie.")
    raw = await file.read()
    if not raw or len(raw) < 128:
        raise HTTPException(status_code=422, detail="Imagen vacía.")
    if len(raw) > 15 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="La imagen supera 15 MB.")
    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "avatar.png").suffix.lower() or ".png"
    if ext not in (".png", ".jpg", ".jpeg", ".webp"):
        ext = ".png"
    with tempfile.TemporaryDirectory(dir=str(container.settings.temp_dir)) as td:
        p = Path(td) / f"avatar{ext}"
        p.write_bytes(raw)
        updated = container.series_bible.update_entity_profile(slug, source_image_path=p)
    assert updated is not None
    return {"entity": _serialize_entity(container, updated)}


@router.delete("/entities/{slug}")
async def delete_series_entity(slug: str, container: ContainerDep) -> dict[str, Any]:
    """Delete a saved character/presenter or set and remove its cached reference assets."""
    deleted = container.series_bible.delete_entity(slug)
    if not deleted:
        raise HTTPException(status_code=404, detail="Entidad no encontrada en la Biblia de Serie.")
    return {"deleted": True, "slug": slug}


@router.get("/episodes")
async def list_series_episodes(
    container: ContainerDep,
    series_slug: Annotated[str | None, Query()] = None,
) -> dict[str, Any]:
    """List persisted season/series episodes for multi-episode continuity."""
    items = container.series_bible.list_episodes(series_slug=series_slug)
    return {
        "episodes": [ep.model_dump() for ep in items],
        "count": len(items),
    }


@router.delete("/episodes/{series_slug}")
async def delete_series_episodes(series_slug: str, container: ContainerDep) -> dict[str, Any]:
    """Clear episode history for a given series slug."""
    removed = container.series_bible.delete_series_episodes(series_slug)
    if removed == 0:
        raise HTTPException(status_code=404, detail="Serie no encontrada en el historial de episodios.")
    return {"deleted": True, "series_slug": series_slug, "removed_count": removed}


# ── Named Reusable Voice Library (`Biblia -> Voces`) ──


@router.get("/voices")
async def list_series_voices(container: ContainerDep) -> dict[str, Any]:
    """List all saved reusable voices (recorded mic, uploaded audio, or AI-designed)."""
    items = container.series_bible.list_voices()
    return {
        "voices": [_serialize_voice(container, v) for v in items],
        "count": len(items),
        "guide_text_es": DEFAULT_RECORDING_GUIDE_ES,
    }


@router.get("/voices/{slug}/audio")
async def get_series_voice_audio(slug: str, container: ContainerDep) -> FileResponse:
    """Serve the clean 24 kHz mono WAV reference clip for preview playback."""
    voice = container.series_bible.get_voice_by_slug(slug)
    if voice is None:
        raise HTTPException(status_code=404, detail="Voz no encontrada en la Biblia de Serie.")
    path = container.series_bible.resolve_path(voice.wav_path)
    if path is None or not path.exists():
        raise HTTPException(status_code=404, detail="Archivo de audio no encontrado en disco.")
    return FileResponse(path, media_type="audio/wav", filename=f"{voice.slug}.wav")


@router.post("/voices/upload")
async def upload_or_record_series_voice(
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
    name: Annotated[str, Form()],
    ref_text: Annotated[str, Form()] = "",
    gender: Annotated[Literal["female", "male", "neutral"], Form()] = "neutral",
    source_kind: Annotated[VoiceSourceKind, Form()] = "recorded",
) -> dict[str, Any]:
    """Clean, normalize, auto-transcribe (if needed), and save a recorded/uploaded voice for F5-TTS cloning."""
    clean_name = name.strip()
    if len(clean_name) < 2:
        raise HTTPException(status_code=422, detail="Escribe un nombre válido para la voz (mín. 2 caracteres).")
    raw_bytes = await file.read()
    if not raw_bytes or len(raw_bytes) < 256:
        raise HTTPException(status_code=422, detail="El archivo de audio está vacío.")
    if len(raw_bytes) > 25 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="El audio supera el límite de 25 MB.")

    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    ext = Path(file.filename or "sample.webm").suffix.lower() or ".webm"
    with tempfile.TemporaryDirectory(dir=str(container.settings.temp_dir)) as td:
        td_path = Path(td)
        raw_in = td_path / f"input{ext}"
        raw_in.write_bytes(raw_bytes)
        clean_wav = td_path / "clean_24k.wav"
        try:
            prep = await asyncio.to_thread(
                prepare_voice_sample_wav,
                input_audio_path=raw_in,
                output_wav_path=clean_wav,
            )
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        final_ref_text = ref_text.strip()
        auto_transcribed = False
        if len(final_ref_text) < 4:
            detected = await transcribe_voice_sample_offline(
                wav_path=clean_wav,
                runtime_python=container.settings.comfyui_python,
                language="es",
            )
            if len(detected) >= 4:
                final_ref_text = detected
                auto_transcribed = True
            else:
                final_ref_text = DEFAULT_RECORDING_GUIDE_ES

        saved = container.series_bible.upsert_voice(
            name=clean_name,
            source_kind=source_kind if source_kind in ("recorded", "uploaded") else "uploaded",
            source_wav_path=clean_wav,
            ref_text=final_ref_text,
            voice_description=f"Voz personalizada '{clean_name}'",
            gender=gender,
            duration_s=float(prep["duration_s"]),
            sample_rate=int(prep["sample_rate"]),
        )
    return {
        "voice": _serialize_voice(container, saved),
        "auto_transcribed": auto_transcribed,
    }


@router.post("/voices/design")
async def design_ai_series_voice(
    payload: DesignVoiceRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Generate a reusable named AI voice sample via Qwen3-TTS VoiceDesign and save it for F5-TTS cloning."""
    if container.jobs.active_job is not None:
        raise HTTPException(
            status_code=409,
            detail="Espera a que termine la generación activa antes de diseñar una nueva voz IA.",
        )
    caps = container.orchestrator.tts_client.detect_capabilities()
    if not caps.get("available"):
        raise HTTPException(
            status_code=503,
            detail="El motor local de voces (Qwen3-TTS / F5-TTS) no está disponible.",
        )

    sample_text = payload.sample_text.strip() or DEFAULT_RECORDING_GUIDE_ES
    gender_en = (
        "adult female" if payload.gender == "female" else ("adult male" if payload.gender == "male" else "adult")
    )
    style_desc = (
        f"Clear studio Spanish {gender_en} voice: {payload.voice_description.strip()}. "
        "Natural broadcast clarity, steady pacing, clean studio microphone."
    )
    script = AudioScript(
        foley_prompt="clean studio room tone",
        cast=[VoiceCharacter(speaker_id="custom_voice", voice_description=style_desc, language="Spanish")],
        dialogue_lines=[DialogueLine(speaker_id="custom_voice", text=sample_text, start_s=0.0, on_camera=False)],
        music_prompt="",
    )

    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    async with container.vram.gpu_lock:
        await container.vram.release_comfyui(free_memory=True)
        with tempfile.TemporaryDirectory(dir=str(container.settings.temp_dir)) as td:
            td_path = Path(td)
            lines = await container.orchestrator.tts_client.synthesize_script(
                script=script,
                output_dir=td_path / "tts",
                voice_references={},
            )
            if not lines or not lines[0].wav_path.exists():
                raise HTTPException(status_code=500, detail="No se pudo sintetizar la muestra de voz IA.")
            clean_wav = td_path / "designed_24k.wav"
            prep = await asyncio.to_thread(
                prepare_voice_sample_wav,
                input_audio_path=lines[0].wav_path,
                output_wav_path=clean_wav,
            )
            saved = container.series_bible.upsert_voice(
                name=payload.name.strip(),
                source_kind="designed",
                source_wav_path=clean_wav,
                ref_text=sample_text,
                voice_description=style_desc,
                gender=payload.gender,
                duration_s=float(prep["duration_s"]),
                sample_rate=int(prep["sample_rate"]),
            )
    return {"voice": _serialize_voice(container, saved)}


@router.delete("/voices/{slug}")
async def delete_series_voice(slug: str, container: ContainerDep) -> dict[str, Any]:
    """Delete a saved named voice and unbind any characters linked to it."""
    deleted = container.series_bible.delete_voice(slug)
    if not deleted:
        raise HTTPException(status_code=404, detail="Voz no encontrada en la Biblia de Serie.")
    return {"deleted": True, "slug": slug}


# ── Portable Bible Backup / Restore (.zip) for Community Creators ──


@router.get("/bible/export")
async def export_series_bible_zip(
    background_tasks: BackgroundTasks,
    container: ContainerDep,
) -> FileResponse:
    """Download a portable `.zip` backup containing characters, sets, named voices, and seasons."""
    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(dir=str(container.settings.temp_dir), prefix="bible_exp_"))
    zip_path = tmp_dir / "kronos_biblia_backup.zip"
    await asyncio.to_thread(container.series_bible.export_bible_zip, zip_path)

    def _cleanup() -> None:
        import shutil

        shutil.rmtree(tmp_dir, ignore_errors=True)

    background_tasks.add_task(_cleanup)
    return FileResponse(
        path=zip_path,
        media_type="application/zip",
        filename="kronos_biblia_backup.zip",
    )


@router.post("/bible/import")
async def import_series_bible_zip(
    container: ContainerDep,
    file: Annotated[UploadFile, File()],
) -> dict[str, Any]:
    """Import a `.zip` Bible backup created by KRONOS STUDIO (merges voices, characters, and seasons)."""
    raw = await file.read()
    if not raw or len(raw) < 64:
        raise HTTPException(status_code=422, detail="El archivo .zip está vacío.")
    if len(raw) > 150 * 1024 * 1024:
        raise HTTPException(status_code=413, detail="El respaldo .zip supera el límite de 150 MB.")

    container.settings.ensure_data_dirs()
    container.settings.temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(container.settings.temp_dir)) as td:
        zip_in = Path(td) / "import.zip"
        zip_in.write_bytes(raw)
        try:
            counts = await asyncio.to_thread(container.series_bible.import_bible_zip, zip_in)
        except (ValueError, TypeError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
    return counts


# ── Daily Series Showrunner (Anti-Repetition Engine + 5-Block Contract) ──


def _serialize_showrunner_state(container: ContainerDep, slug: str | None = None) -> dict[str, Any]:
    existing = (
        container.chat_showrunner.get_by_slug(slug)
        if slug
        else container.chat_showrunner.get_active_showrunner()
    )
    sr, history, rotation = container.chat_showrunner.get_rotation_preview(slug)
    return {
        "seeded": existing is not None,
        "showrunner": sr.model_dump(),
        "history": [ep.model_dump() for ep in history],
        "history_json": [ep.to_compact_history_entry() for ep in history],
        "next_rotation": rotation.model_dump(),
        "daily_prompt_es": (
            f"Genera el episodio de hoy de {sr.title} ({sr.min_duration_s // 60}-{sr.max_duration_s // 60} min) "
            "respetando el historial anti-repetición, rotando roles, fenómeno y ubicación, manteniendo la voz de cada personaje."
        ),
    }


@router.get("/showrunner")
async def get_daily_showrunner_state(
    container: ContainerDep,
    slug: str | None = Query(default=None),
) -> dict[str, Any]:
    """Return active Daily Chat Series showrunner, episode history JSON, and next anti-repetition rotation."""
    return _serialize_showrunner_state(container, slug)


@router.post("/showrunner/seed-default")
async def seed_default_showrunner(
    container: ContainerDep,
    overwrite_cast: bool = Query(default=False),
) -> dict[str, Any]:
    """Seed 'Chat Terror Adolescente' and ensure Cami, Teo, and Luqui exist in Biblia -> Personajes."""
    saved = container.chat_showrunner.seed_default_teen_horror_series(
        container.series_bible,
        overwrite_cast_entities=overwrite_cast,
    )
    return _serialize_showrunner_state(container, saved.slug)


@router.put("/showrunner")
async def update_daily_showrunner(
    payload: UpsertShowrunnerRequest,
    container: ContainerDep,
) -> dict[str, Any]:
    """Create or update the active Daily Series Showrunner configuration."""
    current, _, _ = container.chat_showrunner.get_rotation_preview(payload.slug)
    updated = ChatSeriesShowrunner(
        slug=payload.slug,
        title=payload.title.strip(),
        platform=payload.platform.strip() or "Facebook",
        tone=payload.tone.strip() or current.tone,
        min_duration_s=payload.min_duration_s,
        max_duration_s=max(payload.min_duration_s, payload.max_duration_s),
        aspect_ratio=payload.aspect_ratio,
        cast=payload.cast if payload.cast is not None else current.cast,
        guest_pool=payload.guest_pool if payload.guest_pool is not None else current.guest_pool,
        phenomena_pool=payload.phenomena_pool if payload.phenomena_pool is not None else current.phenomena_pool,
        locations_pool=payload.locations_pool if payload.locations_pool is not None else current.locations_pool,
        rules=current.rules,
        active=True,
    )
    saved = container.chat_showrunner.upsert_showrunner(updated)
    return _serialize_showrunner_state(container, saved.slug)


@router.delete("/showrunner/episodes/{episode_id}")
async def delete_daily_showrunner_episode(
    episode_id: str,
    container: ContainerDep,
) -> dict[str, Any]:
    """Remove an episode from the Daily Series anti-repetition log."""
    deleted = container.chat_showrunner.delete_episode(episode_id)
    if not deleted:
        raise HTTPException(status_code=404, detail="Episodio diario no encontrado.")
    return {"deleted": True, "id": episode_id, "state": _serialize_showrunner_state(container)}
