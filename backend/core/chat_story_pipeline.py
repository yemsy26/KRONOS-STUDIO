"""Multi-voice WhatsApp Chat Story execution pipeline (1–16 min viral stories, 0-VRAM video render).

Flow:
1. Load user's recurring Chat Cast from `Biblia -> Personajes` (for channel consistency across episodes)
   or generate a fresh plagiarism-free original cast unique to this installation.
2. Script multi-character conversation in Spanish (multi-act chaining up to 16 min).
3. Resolve each character's voice from `Biblia -> Voces` / linked character voice; auto-save any new
   character's first clean voice clip directly into `Biblia -> Voces` so ALL remaining lines in a
   10–14 minute story AND all future episodes clone that exact voice via fast batched F5-TTS (~744 MB VRAM).
4. Resolve each character's circular avatar from `Biblia -> Personajes` (generating a guaranteed-distinct
   512x512 avatar per new character with per-character fault isolation and saving it to `Biblia`).
5. Render 1080p WhatsApp viral strip (or full chat) MP4 on CPU (`0 GB VRAM`) synced to exact
   spoken durations + WhatsApp pop/send/system SFX + -14 LUFS mastering.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import logging
import secrets
import shutil
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from backend.audio_engine import (
    AudioScript,
    DialogueLine,
    SynthesizedLine,
    VoiceCharacter,
    mix_audio_into_video,
)
from backend.audio_engine.sfx_engine import (
    build_chat_story_ambient_bed_wav,
    build_chat_story_sfx_track_wav,
)
from backend.audio_engine.voice_studio import (
    VOICE_CALIBRATION_SENTENCE_ES,
    prepare_voice_sample_wav,
    sanitize_spanish_dialogue_for_f5,
    verify_tts_lines_intelligibility_offline,
)
from backend.core.output_organizer import build_organized_output_path
from backend.core.series_pipeline import normalize_spanish_text_for_tts
from backend.db.chat_showrunner import (
    ChatSeriesShowrunner,
    DailyEpisodeRecord,
    DailyRotationPlan,
    build_daily_output_contract,
    compute_rotation_constraints,
    compute_thematic_hash,
    pick_supporting_cast_for_episode,
)
from backend.image_engine import (
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    publishing,
)
from backend.image_engine.chat_story_renderer import (
    render_chat_story_thumbnail,
    render_chat_story_video,
)
from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.base import GenerationParams, PromptPlan
from backend.llm.chat_story_director import (
    WHATSAPP_NAME_PALETTE,
    ChatCharacterSpec,
    ChatStoryIntent,
    default_voice_description,
    group_messages_into_five_blocks,
    plan_chat_story,
)

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult


async def run_chat_story_pipeline(
    orch: KronosOrchestrator,
    *,
    chat: dict[str, Any],
    user_prompt: str,
    chat_intent: ChatStoryIntent,
    provider: Literal["lmstudio", "ollama"],
    model_id: str,
    brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]],
    preferred_image_engine: Literal["z_image_turbo", "flux_kontext", "sdxl_checkpoint"],
    progress_callback: ProgressCallback | None = None,
) -> OrchestrationResult:
    """Execute the complete multi-voice WhatsApp viral Chat Story pipeline."""
    from backend.core.orchestrator import OrchestrationResult

    chat_id = str(chat["id"])
    pipeline_t0 = time.perf_counter()
    stage_t0 = pipeline_t0

    user_msg = orch.repo.add_message(chat_id=chat_id, role="user", content=user_prompt)
    gen = orch.repo.create_generation(
        chat_id=chat_id,
        user_message_id=user_msg["id"],
        modality="video",
        mode="video",
        brain_provider=provider,
        brain_model=model_id,
        profile_id="auto",
        engine_name="kronos_chat_story",
        checkpoint_name="whatsapp_multi_voice_v1",
    )
    gen_id = str(gen["id"])
    orch._active_generation_id = gen_id
    orch._cancel_requested_for.discard(gen_id)

    async def emit(
        stage: str,
        status: Literal["running", "completed", "failed", "cancelled", "skipped"],
        message: str,
        *,
        step: int | None = None,
        total_steps: int | None = None,
        progress_pct: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if progress_callback is None:
            return
        snap = await orch.vram.get_snapshot()
        now = time.perf_counter()
        ev = PipelineProgressEvent(
            generation_id=gen_id,
            stage=stage,
            status=status,
            message=message,
            step=step,
            total_steps=total_steps,
            progress_pct=progress_pct,
            elapsed_ms=int((now - pipeline_t0) * 1000),
            stage_elapsed_ms=int((now - stage_t0) * 1000),
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            vram_free_mb=snap.gpu.vram_free_mb if snap.gpu.available else None,
            ram_available_mb=snap.ram.ram_available_mb,
            timestamp=datetime.now(UTC).isoformat(),
            details=details or {},
        )
        await progress_callback(ev)

    current_stage_id: int | None = None
    current_stage_name = "chat_story_plan"

    async def begin_stage(stage_name: str, message: str) -> int:
        nonlocal stage_t0, current_stage_id, current_stage_name
        stage_t0 = time.perf_counter()
        snap = await orch.vram.get_snapshot()
        row = orch.repo.start_stage(
            generation_id=gen_id,
            stage_name=stage_name,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_used_mb,
        )
        sid = int(row["id"])
        current_stage_id = sid
        current_stage_name = stage_name
        await emit(stage_name, "running", message)
        return sid

    async def end_stage(
        stage_id: int,
        stage_name: str,
        message: str,
        *,
        status: Literal["completed", "failed", "skipped"] = "completed",
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal current_stage_id
        snap = await orch.vram.get_snapshot()
        dur_ms = int((time.perf_counter() - stage_t0) * 1000)
        orch.repo.finish_stage(
            stage_id,
            status=status,
            duration_ms=dur_ms,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_used_mb,
            details=details or {},
        )
        if current_stage_id == stage_id:
            current_stage_id = None
        await emit(stage_name, status, message, details=details)

    work_dir = orch.settings.temp_dir / f"chat_story_{gen_id[:10]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    comfy_used = False

    async with orch.vram.gpu_lock:
        try:
            # ── Stage 1: Multi-Character Spanish Script (Recurring Channel Cast + Multi-Act up to 16 min) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "chat_story_plan",
                f"Escribiendo historia de chat ({chat_intent.genre} · ~{chat_intent.target_duration_s}s)...",
            )
            saved_voices = orch.series_bible.list_voices()
            saved_entities = orch.series_bible.list_entities(kind="character")
            voice_names = tuple(v.name for v in saved_voices)
            char_names = tuple(e.name for e in saved_entities)

            # Lookup prior parts if continuing an existing Chat Story ("Parte 2", "continúa la historia")
            prior_episodes = (
                [
                    ep
                    for ep in orch.series_bible.find_series_for_continuation(user_prompt, chat_id=chat_id)
                    if ep.format_kind == "chat_story"
                ]
                if chat_intent.is_continuation
                else []
            )
            effective_intent = chat_intent
            if prior_episodes and not chat_intent.explicit_aspect_requested:
                effective_intent = chat_intent.model_copy(
                    update={"aspect_ratio": prior_episodes[-1].aspect_ratio}
                )

            # ── Daily Series Showrunner (Anti-Repetition Engine) when triggered ──
            active_showrunner: ChatSeriesShowrunner | None = None
            daily_rotation: DailyRotationPlan | None = None
            prior_daily_lines: list[str] = []
            if chat_intent.is_daily_episode:
                active_showrunner = orch.chat_showrunner.get_active_showrunner()
                if active_showrunner is None:
                    active_showrunner = orch.chat_showrunner.seed_default_teen_horror_series(
                        orch.series_bible,
                        overwrite_cast_entities=False,
                    )
                    saved_entities = orch.series_bible.list_entities(kind="character")
                    char_names = tuple(e.name for e in saved_entities)
                else:
                    active_showrunner = orch.chat_showrunner.upgrade_default_open_world_if_needed(active_showrunner)
                daily_history = orch.chat_showrunner.list_episodes(active_showrunner.slug)
                prior_daily_lines = orch.chat_showrunner.list_recent_dialogue_lines(active_showrunner.slug)
                daily_rotation = compute_rotation_constraints(active_showrunner, daily_history)
                if not chat_intent.explicit_aspect_requested:
                    effective_intent = effective_intent.model_copy(
                        update={"aspect_ratio": active_showrunner.aspect_ratio}
                    )

            # Build recurring Chat Story cast:
            # - If Daily Showrunner is active, use its fixed core trio synced with Biblia -> Personajes,
            #   PLUS 1–2 rotating recurring family/neighbor speaking characters (Papá de Teo, Abuela Rosa, etc.)
            #   when guest rotation is active or the episode is 2.5–10 min long!
            ent_by_slug_stage1 = {e.slug: e for e in saved_entities}
            recurring_cast: list[ChatCharacterSpec] = []
            if active_showrunner is not None and active_showrunner.cast:
                prior_invitados = tuple(
                    ep.invitado_quien for ep in (daily_history[-2:] if daily_history else []) if ep.invitado_quien
                )
                supporting_members = (
                    pick_supporting_cast_for_episode(
                        episodio_num=daily_rotation.episodio_num,
                        guest_type=daily_rotation.guest_type,
                        include_guest=daily_rotation.include_guest,
                        target_duration_s=effective_intent.target_duration_s,
                        blocked_names=prior_invitados,
                    )
                    if daily_rotation is not None
                    else []
                )
                episode_members = [*active_showrunner.cast, *supporting_members]
                for idx_r, member in enumerate(episode_members):
                    ent = ent_by_slug_stage1.get(member.slug)
                    linked_slug = (
                        ent.voice_speaker_id.removeprefix("voice:").strip()
                        if (ent is not None and ent.voice_speaker_id.startswith("voice:"))
                        else None
                    )
                    pers = (
                        ent.personality_es.strip()
                        if (ent is not None and ent.personality_es.strip())
                        else member.personality_es
                    )
                    raw_vd = (
                        ent.voice_description.strip()
                        if (ent is not None and len(ent.voice_description.strip()) >= 12)
                        else member.voice_description
                    )
                    safe_vdesc = (
                        raw_vd
                        if len(raw_vd.strip()) >= 12
                        else default_voice_description(member.gender, idx_r)
                    )
                    recurring_cast.append(
                        ChatCharacterSpec(
                            name=ent.name if ent is not None else member.name,
                            slug=member.slug,
                            side=member.side,
                            name_color_hex=WHATSAPP_NAME_PALETTE[idx_r % len(WHATSAPP_NAME_PALETTE)],
                            gender=ent.gender if ent is not None else member.gender,
                            personality_es=pers,
                            avatar_prompt_en=(
                                ent.visual_prompt_en
                                if (ent is not None and ent.visual_prompt_en.strip())
                                else member.avatar_prompt_en
                            ),
                            voice_description=safe_vdesc,
                            linked_voice_slug=linked_slug,
                        )
                    )
            else:
                recurring_chat_entities = [
                    e
                    for e in saved_entities
                    if e.voice_speaker_id.startswith(("chat_", "voice:"))
                    and not e.presenter_loop_path
                ][:3]
                for idx_r, ent in enumerate(recurring_chat_entities):
                    linked_slug = (
                        ent.voice_speaker_id.removeprefix("voice:").strip()
                        if ent.voice_speaker_id.startswith("voice:")
                        else None
                    )
                    safe_vdesc = (
                        ent.voice_description.strip()
                        if len(ent.voice_description.strip()) >= 12
                        else default_voice_description(ent.gender, idx_r)
                    )
                    recurring_cast.append(
                        ChatCharacterSpec(
                            name=ent.name,
                            slug=ent.slug,
                            side="right" if idx_r == len(recurring_chat_entities) - 1 and len(recurring_chat_entities) >= 2 else "left",
                            name_color_hex=WHATSAPP_NAME_PALETTE[idx_r % len(WHATSAPP_NAME_PALETTE)],
                            gender=ent.gender,
                            personality_es=ent.personality_es,
                            avatar_prompt_en=ent.visual_prompt_en,
                            voice_description=safe_vdesc,
                            linked_voice_slug=linked_slug,
                        )
                    )

            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)
            # Always include primary `(provider, model_id)` alongside `brain_failover_chain` (which excludes primary!),
            # and prioritize dedicated Spanish storytelling brains (`gemma3:12b+` -> `14b` -> non-VL `instruct` -> VL -> abliterated last)!
            seen_brains: set[tuple[str, str]] = set()
            raw_attempts: list[tuple[Literal["lmstudio", "ollama"], str]] = []
            for cand_pair in [(provider, model_id), *brain_failover_chain]:
                if cand_pair[1] and cand_pair not in seen_brains:
                    seen_brains.add(cand_pair)
                    raw_attempts.append(cand_pair)

            def _storywriter_brain_rank(pair: tuple[str, str]) -> tuple[int, int]:
                mid = pair[1].lower()
                if "abliterat" in mid:
                    return (9, 1)
                if "gemma3" in mid and any(sz in mid for sz in ("12b", "27b", "14b")):
                    return (0, 0)
                if any(sz in mid for sz in ("14b", "12b", "27b", "32b")) and "-vl" not in mid:
                    return (1, 0)
                if "gemma3" in mid:
                    return (2, 0)
                if "instruct" in mid and "-vl" not in mid:
                    return (3, 0)
                if "instruct" in mid:
                    return (4, 0)
                return (5, 0)

            attempts = sorted(raw_attempts, key=_storywriter_brain_rank)
            plan = None
            for cand_prov, cand_model in attempts:
                c_client = orch.get_llm_client(cand_prov)
                try:
                    # Keep large storytelling brains (e.g. gemma3:12b) warm across multi-scene calls,
                    # then unload immediately right after planning finishes!
                    if hasattr(c_client, "__dict__"):
                        c_client._batch_keep_alive = "3m"  # type: ignore[attr-defined]
                    await c_client.ensure_model_loaded(cand_model)
                    plan = await plan_chat_story(
                        llm_client=c_client,
                        model_id=cand_model,
                        user_prompt=user_prompt,
                        intent=effective_intent,
                        recurring_cast=recurring_cast,
                        available_voice_names=voice_names,
                        known_character_names=char_names,
                        prior_episodes=prior_episodes,
                        showrunner=active_showrunner,
                        rotation=daily_rotation,
                        prior_dialogue_lines=prior_daily_lines,
                    )
                    provider, model_id = cand_prov, cand_model
                    llm_client = c_client
                    with contextlib.suppress(Exception), orch.repo.db.connect() as conn:
                        conn.execute(
                            "UPDATE generations SET brain_provider = ?, brain_model = ? WHERE id = ?",
                            (provider, model_id, gen_id),
                        )
                    break
                except Exception as exc:  # noqa: BLE001 - safe failover across installed brains
                    logger.debug("Chat story brain candidate %s/%s failed: %s", cand_prov, cand_model, exc)
                    continue
                finally:
                    if hasattr(c_client, "__dict__"):
                        c_client._batch_keep_alive = 0  # type: ignore[attr-defined]

            if plan is None:
                plan = await plan_chat_story(
                    llm_client=llm_client,
                    model_id=model_id,
                    user_prompt=user_prompt,
                    intent=effective_intent,
                    recurring_cast=recurring_cast,
                    available_voice_names=voice_names,
                    known_character_names=char_names,
                    prior_episodes=prior_episodes,
                    showrunner=active_showrunner,
                    rotation=daily_rotation,
                )

            # Free LLM VRAM before TTS / avatars
            with contextlib.suppress(Exception):
                await llm_client.unload_all()

            await end_stage(
                st_plan,
                "chat_story_plan",
                f"Guión '{plan.story_title_es}': {len(plan.characters)} personajes · {len(plan.messages)} mensajes.",
                details={
                    "story_title": plan.story_title_es,
                    "group_name": plan.group_name_es,
                    "characters": [c.name for c in plan.characters],
                    "message_count": len(plan.messages),
                    "recurring_cast_reused": bool(recurring_cast and not chat_intent.wants_new_cast),
                },
            )

            # ── Stage 2: Resolve Named Voices & Ultra-Fast Batched Multi-Speaker Spanish TTS ──
            orch._check_cancelled(gen_id)
            st_tts = await begin_stage(
                "audio_tts",
                f"Grabando voces de {len(plan.characters)} personajes ({len(plan.messages)} líneas)...",
            )

            explicit_prompt_voice = orch.series_bible.find_matching_voice(user_prompt)
            voice_by_slug = {v.slug: v for v in saved_voices}
            entity_by_slug = {e.slug: e for e in saved_entities}

            speaker_ids: dict[str, str] = {}
            char_by_sid: dict[str, ChatCharacterSpec] = {}
            voice_refs: dict[str, dict[str, str]] = {}
            cast_specs: list[VoiceCharacter] = []
            reused_voices: dict[str, str] = {}
            saved_voice_slug_by_char: dict[str, str] = {}

            for idx_c, char in enumerate(plan.characters):
                sid = f"chat_{char.slug}"
                safe_vdesc = (
                    char.voice_description.strip()
                    if len(char.voice_description.strip()) >= 12
                    else default_voice_description(char.gender, idx_c)
                )
                if safe_vdesc != char.voice_description:
                    char = char.model_copy(update={"voice_description": safe_vdesc})
                speaker_ids[char.name] = sid
                char_by_sid[sid] = char
                cast_specs.append(
                    VoiceCharacter(
                        speaker_id=sid,
                        voice_description=safe_vdesc,
                        language="Spanish",
                    )
                )

                # Priority 1: Voice in Biblia -> Voces with exact character name/slug
                chosen_v = voice_by_slug.get(char.slug)
                # Priority 2: Character in Biblia -> Personajes with linked named voice
                if chosen_v is None and char.slug in entity_by_slug:
                    chosen_v = orch.series_bible.resolve_entity_linked_voice(entity_by_slug[char.slug])
                # Priority 3: Explicit "con mi voz" / "con la voz de X" applied to protagonist (right side)
                if chosen_v is None and explicit_prompt_voice is not None and char.side == "right":
                    chosen_v = explicit_prompt_voice

                if chosen_v is not None:
                    wav_p = orch.series_bible.resolve_path(chosen_v.wav_path)
                    # Auto-upgrade old uncalibrated too-short (<4.0s), too-long (>8.8s), OR changed voice_description
                    # auto-designed clips (e.g., upgrading an old adult bass voice to a youthful teen voice!),
                    # while ALWAYS preserving user-recorded and user-uploaded clips intact!
                    already_calibrated = (
                        chosen_v.ref_text.strip() == VOICE_CALIBRATION_SENTENCE_ES.strip()
                    )
                    desc_changed = (
                        bool(chosen_v.voice_description.strip())
                        and bool(safe_vdesc.strip())
                        and chosen_v.voice_description.strip().lower() != safe_vdesc.strip().lower()
                    )
                    needs_recal = chosen_v.source_kind == "designed" and (
                        desc_changed
                        or (not already_calibrated and (chosen_v.duration_s < 4.0 or chosen_v.duration_s > 8.8))
                    )
                    if wav_p is not None and wav_p.exists() and not needs_recal:
                        voice_refs[sid] = {
                            "ref_wav": str(wav_p.resolve()),
                            "ref_text": chosen_v.ref_text,
                        }
                        reused_voices[char.name] = chosen_v.name
                        saved_voice_slug_by_char[char.slug] = chosen_v.slug
                        continue

                # Priority 4: Cross-chat ChatVoiceBank reference
                bank_refs = orch.voice_bank.resolve_references_for_script(
                    chat_id=f"chat_cast_{char.slug}",
                    script=AudioScript(
                        foley_prompt="",
                        cast=[cast_specs[-1]],
                        dialogue_lines=[DialogueLine(speaker_id=sid, text="hola", start_s=0.0, on_camera=False)],
                        music_prompt="",
                    ),
                    allow_single_fallback=True,
                )
                if sid in bank_refs:
                    voice_refs[sid] = bank_refs[sid]
                    reused_voices[char.name] = f"cast:{char.name}"

            # Build spoken dialogue lines for `message`, `photo`, and `voice_note` bubbles (clean Spanish phonetic hygiene)
            spoken_indices: list[int] = []
            spoken_specs: list[DialogueLine] = []
            for idx_m, msg in enumerate(plan.messages):
                if msg.kind not in ("message", "photo", "voice_note"):
                    continue
                sid = speaker_ids.get(msg.speaker) or next(iter(speaker_ids.values()))
                clean_txt = sanitize_spanish_dialogue_for_f5(
                    normalize_spanish_text_for_tts(msg.spoken_es or msg.text_es)
                )
                if not clean_txt:
                    continue
                spoken_indices.append(idx_m)
                spoken_specs.append(
                    DialogueLine(
                        speaker_id=sid,
                        text=clean_txt,
                        start_s=float(len(spoken_specs) * 3.0),
                        on_camera=False,
                    )
                )

            tts_dir = work_dir / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            synth_by_msg_idx: dict[int, SynthesizedLine] = {}

            # Pre-calibrate any brand-new character with ONE clean ~6.5s neutral studio sentence via Qwen3-TTS
            # and save directly to `Biblia -> Voces`, so F5-TTS NEVER clones from a 1.8s shouted chat fragment!
            uncalibrated_chars = [
                c for c in plan.characters if speaker_ids.get(c.name) not in voice_refs
            ]
            if uncalibrated_chars and orch.tts_client.detect_capabilities().get("available"):
                cal_dir = tts_dir / "calibration"
                cal_dir.mkdir(parents=True, exist_ok=True)
                cal_cast = [
                    VoiceCharacter(
                        speaker_id=speaker_ids[c.name],
                        voice_description=(
                            f"{char_by_sid[speaker_ids[c.name]].voice_description[:205].rstrip()} "
                            "Lively expressive comedy conversational delivery, clear Spanish diction, clean studio mic."
                        )[:318],
                        language="Spanish",
                    )
                    for c in uncalibrated_chars
                ]
                cal_lines = [
                    DialogueLine(
                        speaker_id=speaker_ids[c.name],
                        text=VOICE_CALIBRATION_SENTENCE_ES,
                        start_s=float(ci * 7.0),
                        on_camera=False,
                    )
                    for ci, c in enumerate(uncalibrated_chars)
                ]
                try:
                    try:
                        cal_out = await orch.tts_client.synthesize_script(
                            script=AudioScript(
                                foley_prompt="",
                                cast=cal_cast,
                                dialogue_lines=cal_lines,
                                music_prompt="",
                            ),
                            output_dir=cal_dir,
                            voice_references={},
                            fast_batch_mode=True,
                        )
                    except TypeError:
                        cal_out = await orch.tts_client.synthesize_script(
                            script=AudioScript(
                                foley_prompt="",
                                cast=cal_cast,
                                dialogue_lines=cal_lines,
                                music_prompt="",
                            ),
                            output_dir=cal_dir,
                            voice_references={},
                        )
                    for cal_ln in cal_out:
                        c_spec = char_by_sid.get(cal_ln.speaker_id)
                        if c_spec is None or not cal_ln.wav_path.exists() or cal_ln.duration_s < 1.0:
                            continue
                        try:
                            clean_ref = tts_dir / f"biblia_cal_{c_spec.slug}.wav"
                            prep = await asyncio.to_thread(
                                prepare_voice_sample_wav,
                                input_audio_path=cal_ln.wav_path,
                                output_wav_path=clean_ref,
                            )
                            saved_v = orch.series_bible.upsert_voice(
                                name=c_spec.name,
                                source_kind="designed",
                                source_wav_path=clean_ref,
                                ref_text=VOICE_CALIBRATION_SENTENCE_ES,
                                voice_description=c_spec.voice_description,
                                gender=c_spec.gender,
                                duration_s=float(prep["duration_s"]),
                                sample_rate=int(prep["sample_rate"]),
                            )
                            saved_p = orch.series_bible.resolve_path(saved_v.wav_path)
                            if saved_p is not None and saved_p.exists():
                                voice_refs[cal_ln.speaker_id] = {
                                    "ref_wav": str(saved_p.resolve()),
                                    "ref_text": saved_v.ref_text,
                                }
                                saved_voice_slug_by_char[c_spec.slug] = saved_v.slug
                        except Exception as exc:  # noqa: BLE001 - safe fallback
                            logger.debug("Calibration voice persist failed for '%s': %s", c_spec.name, exc)
                except RuntimeError as exc:
                    logger.debug("Pre-calibration batch skipped safely: %s", exc)

            if spoken_specs and orch.tts_client.detect_capabilities().get("available"):
                # Large 45-line batches with `fast_batch_mode=True` keep F5-TTS loaded ONCE per ~3 min
                # of speech (~2s/line -> 10-14 min stories finish in ~5-9 min instead of 100+ min!).
                chunk_size = 45
                for start_k in range(0, len(spoken_specs), chunk_size):
                    orch._check_cancelled(gen_id)
                    batch_specs = spoken_specs[start_k : start_k + chunk_size]
                    batch_msg_idxs = spoken_indices[start_k : start_k + chunk_size]
                    batch_dir = tts_dir / f"batch_{start_k:04d}"
                    batch_dir.mkdir(parents=True, exist_ok=True)

                    batch_script = AudioScript(
                        foley_prompt="",
                        cast=cast_specs,
                        dialogue_lines=batch_specs,
                        music_prompt="",
                    )
                    try:
                        batch_out = await orch.tts_client.synthesize_script(
                            script=batch_script,
                            output_dir=batch_dir,
                            voice_references=voice_refs,
                            fast_batch_mode=True,
                        )
                    except TypeError:
                        # Back-compat for custom test stubs without `fast_batch_mode` kwarg
                        batch_out = await orch.tts_client.synthesize_script(
                            script=batch_script,
                            output_dir=batch_dir,
                            voice_references=voice_refs,
                        )
                    except RuntimeError:
                        # Sub-batch retry in groups of 8 instead of expensive 1-by-1 cold reloads!
                        batch_out = []
                        for sub_k in range(0, len(batch_specs), 8):
                            sub_specs = batch_specs[sub_k : sub_k + 8]
                            sub_dir = batch_dir / f"sub_{sub_k:02d}"
                            sub_dir.mkdir(parents=True, exist_ok=True)
                            try:
                                sub_res = await orch.tts_client.synthesize_script(
                                    script=AudioScript(
                                        foley_prompt="",
                                        cast=cast_specs,
                                        dialogue_lines=sub_specs,
                                        music_prompt="",
                                    ),
                                    output_dir=sub_dir,
                                    voice_references=voice_refs,
                                    fast_batch_mode=True,
                                )
                                for ln in sub_res:
                                    batch_out.append(ln.model_copy(update={"index": sub_k + ln.index}))
                            except RuntimeError:
                                continue

                    for synth_ln in batch_out:
                        if 0 <= synth_ln.index < len(batch_msg_idxs):
                            orig_idx = batch_msg_idxs[synth_ln.index]
                            synth_by_msg_idx[orig_idx] = synth_ln
                            # Lock & auto-persist new speaker voice straight into `Biblia -> Voces` so all
                            # subsequent lines AND future episodes clone this exact voice consistently!
                            if (
                                synth_ln.speaker_id not in voice_refs
                                and synth_ln.wav_path.exists()
                                and synth_ln.duration_s >= 1.0
                            ):
                                char_spec = char_by_sid.get(synth_ln.speaker_id)
                                if char_spec is not None:
                                    try:
                                        clean_ref = tts_dir / f"biblia_voice_{char_spec.slug}.wav"
                                        prep = await asyncio.to_thread(
                                            prepare_voice_sample_wav,
                                            input_audio_path=synth_ln.wav_path,
                                            output_wav_path=clean_ref,
                                        )
                                        saved_v = orch.series_bible.upsert_voice(
                                            name=char_spec.name,
                                            source_kind="designed",
                                            source_wav_path=clean_ref,
                                            ref_text=synth_ln.text,
                                            voice_description=char_spec.voice_description,
                                            gender=char_spec.gender,
                                            duration_s=float(prep["duration_s"]),
                                            sample_rate=int(prep["sample_rate"]),
                                        )
                                        saved_p = orch.series_bible.resolve_path(saved_v.wav_path)
                                        if saved_p is not None and saved_p.exists():
                                            voice_refs[synth_ln.speaker_id] = {
                                                "ref_wav": str(saved_p.resolve()),
                                                "ref_text": saved_v.ref_text,
                                            }
                                            saved_voice_slug_by_char[char_spec.slug] = saved_v.slug
                                            continue
                                    except Exception as exc:  # noqa: BLE001 - safe fallback to voice bank
                                        logger.debug("Auto-saving chat voice to Biblia skipped: %s", exc)

                                prof = orch.voice_bank.register_voice(
                                    chat_id=f"chat_cast_{synth_ln.speaker_id.removeprefix('chat_')}",
                                    speaker_id=synth_ln.speaker_id,
                                    source_wav=synth_ln.wav_path,
                                    ref_text=synth_ln.text,
                                    voice_description="",
                                    duration_s=synth_ln.duration_s,
                                    sample_rate=synth_ln.sample_rate,
                                    overwrite=False,
                                )
                                if prof is not None:
                                    voice_refs[synth_ln.speaker_id] = {
                                        "ref_wav": prof.ref_wav_path,
                                        "ref_text": prof.ref_text,
                                    }

                    done_cnt = min(start_k + len(batch_specs), len(spoken_specs))
                    pct = min(92.0, (done_cnt / max(1, len(spoken_specs))) * 92.0)
                    await emit(
                        "audio_tts",
                        "running",
                        f"Voces grabadas: {done_cnt}/{len(spoken_specs)} líneas...",
                        progress_pct=round(pct, 1),
                    )

            # ── Audio Intelligibility QC Gate (0 VRAM offline faster-whisper) + 1-pass auto-retry ──
            audio_qc_report: dict[str, Any] = {
                "checked": False,
                "checked_lines": 0,
                "retried_lines": 0,
                "avg_similarity": None,
            }
            if synth_by_msg_idx and orch.settings.comfyui_python.exists():
                qc_items = [
                    (orig_i, ln.wav_path, ln.text)
                    for orig_i, ln in sorted(synth_by_msg_idx.items())
                    if ln.wav_path.exists() and len(ln.text.split()) >= 2
                ]
                if qc_items:
                    await emit(
                        "audio_tts",
                        "running",
                        f"Verificando pronunciación clara de {len(qc_items)} líneas (Audio QC offline)...",
                        progress_pct=94.0,
                    )
                    qc_res = await verify_tts_lines_intelligibility_offline(
                        items=qc_items,
                        runtime_python=orch.settings.comfyui_python,
                        language="es",
                        min_similarity=0.82,
                    )
                    if qc_res:
                        max_retries = 36 if len(qc_res) >= 60 else 16
                        # Prioritize WORST-similarity / garbled lines first (not index order!) across up to 2 repair seeds!
                        retried_ok = 0
                        for repair_pass in (1, 2):
                            cap = max_retries if repair_pass == 1 else min(14, max_retries)
                            failed_sorted = sorted(
                                [i for i, r in qc_res.items() if not r.get("passed")],
                                key=lambda idx_f: float(qc_res.get(idx_f, {}).get("similarity", 0.0)),
                            )[:cap]
                            if not failed_sorted or not orch.tts_client.detect_capabilities().get("available"):
                                break
                            retry_dir = tts_dir / f"qc_retry_p{repair_pass}"
                            retry_dir.mkdir(parents=True, exist_ok=True)
                            retry_lines: list[DialogueLine] = []
                            for rk, orig_i in enumerate(failed_sorted):
                                prev_ln = synth_by_msg_idx[orig_i]
                                # Simplify inner periods into soft commas so F5-TTS never collapses mid-line
                                calm_retry = prev_ln.text.replace(". ", ", ").strip()
                                retry_lines.append(
                                    DialogueLine(
                                        speaker_id=prev_ln.speaker_id,
                                        text=calm_retry,
                                        start_s=float(rk * 3.0),
                                        on_camera=False,
                                    )
                                )
                            try:
                                try:
                                    retry_out = await orch.tts_client.synthesize_script(
                                        script=AudioScript(
                                            foley_prompt="",
                                            cast=cast_specs,
                                            dialogue_lines=retry_lines,
                                            music_prompt="",
                                        ),
                                        output_dir=retry_dir,
                                        voice_references=voice_refs,
                                        fast_batch_mode=True,
                                        repair_attempt=repair_pass,
                                    )
                                except TypeError:
                                    retry_out = await orch.tts_client.synthesize_script(
                                        script=AudioScript(
                                            foley_prompt="",
                                            cast=cast_specs,
                                            dialogue_lines=retry_lines,
                                            music_prompt="",
                                        ),
                                        output_dir=retry_dir,
                                        voice_references=voice_refs,
                                    )
                                retry_qc_items = [
                                    (failed_sorted[r_ln.index], r_ln.wav_path, r_ln.text)
                                    for r_ln in retry_out
                                    if 0 <= r_ln.index < len(failed_sorted) and r_ln.wav_path.exists()
                                ]
                                retry_qc = await verify_tts_lines_intelligibility_offline(
                                    items=retry_qc_items,
                                    runtime_python=orch.settings.comfyui_python,
                                    language="es",
                                    min_similarity=0.82,
                                )
                                for r_ln in retry_out:
                                    if 0 <= r_ln.index < len(failed_sorted):
                                        orig_i = failed_sorted[r_ln.index]
                                        old_sim = float(qc_res.get(orig_i, {}).get("similarity", 0.0))
                                        new_sim = float(retry_qc.get(orig_i, {}).get("similarity", old_sim + 0.05))
                                        if new_sim > old_sim and r_ln.wav_path.exists() and r_ln.duration_s > 0.25:
                                            synth_by_msg_idx[orig_i] = r_ln
                                            if orig_i in retry_qc:
                                                qc_res[orig_i] = retry_qc[orig_i]
                                            retried_ok += 1
                            except RuntimeError as exc:
                                logger.debug("Audio QC retry pass %d skipped safely: %s", repair_pass, exc)
                                break

                        sims = [float(r.get("similarity", 1.0)) for r in qc_res.values()]
                        audio_qc_report = {
                            "checked": True,
                            "checked_lines": len(qc_res),
                            "retried_lines": retried_ok,
                            "avg_similarity": round(sum(sims) / max(1, len(sims)), 3),
                        }

            # Build exact timeline: every bubble starts right when its pop SFX plays, followed by speech + pause
            message_durations_s: list[float] = []
            aligned_dialogue: list[SynthesizedLine] = []
            sfx_events: list[tuple[float, str]] = []
            char_side_map = {c.name: c.side for c in plan.characters}
            cursor_s = 0.0
            for idx_m, msg in enumerate(plan.messages):
                if msg.kind == "system_event":
                    sfx_events.append((cursor_s + 0.02, "system"))
                    seg_dur = 2.20
                    message_durations_s.append(seg_dur)
                    cursor_s += seg_dur
                else:
                    side = char_side_map.get(msg.speaker, "left")
                    is_burst_cont = (
                        idx_m > 0
                        and msg.kind == "message"
                        and plan.messages[idx_m - 1].kind == "message"
                        and plan.messages[idx_m - 1].speaker == msg.speaker
                    )
                    lead_s = 0.08 if is_burst_cont else 0.12
                    sfx_events.append((cursor_s + 0.015, "outgoing" if side == "right" else "incoming"))
                    ln = synth_by_msg_idx.get(idx_m)
                    if ln is not None and ln.duration_s > 0.2:
                        speech_start = round(cursor_s + lead_s, 3)
                        aligned_dialogue.append(ln.model_copy(update={"start_s": speech_start}))
                        if msg.kind == "voice_note":
                            dur_sec_int = max(1, round(float(ln.duration_s)))
                            plan.messages[idx_m] = msg.model_copy(
                                update={"voice_duration_label": f"{dur_sec_int // 60}:{dur_sec_int % 60:02d}"}
                            )
                        seg_dur = round(lead_s + float(ln.duration_s) + float(msg.pause_after_s), 3)
                    else:
                        words = max(2, len(msg.text_es.split()))
                        est_s = max(0.75, words / 3.1)
                        if msg.kind == "voice_note":
                            dur_sec_int = max(2, round(est_s))
                            plan.messages[idx_m] = msg.model_copy(
                                update={"voice_duration_label": f"{dur_sec_int // 60}:{dur_sec_int % 60:02d}"}
                            )
                        seg_dur = round(est_s + float(msg.pause_after_s), 3)
                    message_durations_s.append(seg_dur)
                    cursor_s += seg_dur

            total_planned_s = round(max(2.0, cursor_s), 3)
            await end_stage(
                st_tts,
                "audio_tts",
                f"Voces listas ({len(aligned_dialogue)}/{len(spoken_specs)} líneas · ~{total_planned_s:.1f}s totales).",
                status="completed" if aligned_dialogue else "skipped",
                details={
                    "synthesized_lines": len(aligned_dialogue),
                    "total_duration_s": total_planned_s,
                    "reused_voices": reused_voices,
                },
            )

            # ── Stage 3: Resolve/Generate Distinct Avatars + In-Chat Photos in ONE warm ComfyUI session ──
            orch._check_cancelled(gen_id)
            avatar_paths: dict[str, Path | None] = {}
            photo_paths: dict[int, Path | None] = {}
            chars_needing_avatar: list[ChatCharacterSpec] = []
            for char in plan.characters:
                saved_ent = entity_by_slug.get(char.slug)
                if saved_ent is not None:
                    ref_p = orch.series_bible.resolve_path(saved_ent.reference_image_path)
                    if ref_p is not None and ref_p.exists():
                        avatar_paths[char.slug] = ref_p
                        # Link newly auto-saved voice to existing character if not yet linked
                        v_slug = saved_voice_slug_by_char.get(char.slug)
                        if v_slug and not saved_ent.voice_speaker_id.startswith("voice:"):
                            with contextlib.suppress(ValueError):
                                orch.series_bible.assign_voice_to_entity(char.slug, v_slug)
                        continue
                chars_needing_avatar.append(char)

            photo_msgs = [m for m in plan.messages if m.kind == "photo" and m.photo_prompt_en]
            if chars_needing_avatar or photo_msgs:
                st_av = await begin_stage(
                    "chat_avatars",
                    (
                        f"Generando {len(chars_needing_avatar)} avatar(es) y {len(photo_msgs)} foto(s) del chat..."
                        if photo_msgs
                        else f"Generando avatares únicos para {len(chars_needing_avatar)} personaje(s)..."
                    ),
                )
                av_dir = work_dir / "avatars"
                av_dir.mkdir(parents=True, exist_ok=True)
                photos_dir = work_dir / "photos"
                photos_dir.mkdir(parents=True, exist_ok=True)
                z_ok = bool(orch.settings.detect_local_z_image_assets().get("available"))
                generated_av = 0
                generated_photos = 0
                if z_ok:
                    try:
                        await orch.vram.prepare_for_comfyui(enforce_thresholds=False)
                        await orch.image_engine.ensure_running()
                        comfy_used = True
                    except Exception as exc:  # noqa: BLE001 - safe fallback to monogram avatars
                        logger.debug("ComfyUI boot skipped for chat visuals: %s", exc)
                        comfy_used = False

                    if comfy_used:
                        try:
                            for idx_a, char in enumerate(chars_needing_avatar):
                                orch._check_cancelled(gen_id)
                                # Per-character isolation so 1 hiccup NEVER blocks remaining avatars!
                                try:
                                    av_plan = PromptPlan(
                                        modality="image",
                                        mode="t2i",
                                        profile_id="realism",
                                        image_engine="z_image_turbo",
                                        checkpoint_name=orch.settings.z_image_turbo_unet,
                                        scene_context=char.avatar_prompt_en[:180],
                                        positive_prompt=char.avatar_prompt_en,
                                        negative_prompt="text, watermark, blurry, multiple faces, collage, duplicate",
                                        edit_instruction="",
                                        assistant_reply="",
                                        reasoning=f"Avatar único de chat para {char.name}",
                                        params=GenerationParams(
                                            width=512,
                                            height=512,
                                            steps=8,
                                            guidance=1.0,
                                            seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                                            sampler_name="res_multistep",
                                            scheduler="simple",
                                            denoise=1.0,
                                            use_fast_lora=False,
                                            detailer_mode="off",
                                            shift=3.0,
                                        ),
                                        brain_provider=provider,
                                        brain_model=model_id,
                                    )
                                    res_av = await orch.image_engine.execute(
                                        plan=av_plan,
                                        generation_id=f"{gen_id[:8]}_av{idx_a}_{char.slug[:8]}",
                                        output_dir=av_dir,
                                    )
                                    if res_av.output_path.exists():
                                        avatar_paths[char.slug] = res_av.output_path
                                        generated_av += 1
                                        linked_v_slug = saved_voice_slug_by_char.get(char.slug) or char.linked_voice_slug
                                        orch.series_bible.upsert_entity(
                                            name=char.name,
                                            kind="character",
                                            visual_prompt_en=char.avatar_prompt_en,
                                            source_image_path=res_av.output_path,
                                            voice_speaker_id=(
                                                f"voice:{linked_v_slug}"
                                                if linked_v_slug
                                                else f"chat_{char.slug}"
                                            ),
                                            voice_description=char.voice_description,
                                            personality_es=char.personality_es,
                                            gender=char.gender,
                                            chat_id=chat_id,
                                        )
                                except MediaGenerationCancelledError:
                                    raise
                                except Exception as exc:  # noqa: BLE001 - continue generating remaining characters!
                                    logger.debug("Chat avatar failed for '%s', using monogram fallback: %s", char.name, exc)

                            # Generate in-chat smartphone photos ("Tobi envió una foto") inside the SAME warm session!
                            for idx_p, p_msg in enumerate(photo_msgs):
                                orch._check_cancelled(gen_id)
                                try:
                                    ph_plan = PromptPlan(
                                        modality="image",
                                        mode="t2i",
                                        profile_id="realism",
                                        image_engine="z_image_turbo",
                                        checkpoint_name=orch.settings.z_image_turbo_unet,
                                        scene_context=p_msg.photo_prompt_en[:180],
                                        positive_prompt=(
                                            f"{p_msg.photo_prompt_en}, strictly no people, no humans, no faces, "
                                            "no phone in frame, no text, no letters anywhere in scene"
                                        ),
                                        negative_prompt=(
                                            "person, human, man, woman, boy, girl, face, portrait, selfie, "
                                            "hand holding phone, smartphone in frame, phone screen, bright room, smiling, "
                                            "text, letters, typography, speech bubble, caption, words on mirror, "
                                            "watermark, subtitle, logo, ui overlay, collage, blurry"
                                        ),
                                        edit_instruction="",
                                        assistant_reply="",
                                        reasoning=f"Foto enviada en el chat por {p_msg.speaker}",
                                        params=GenerationParams(
                                            width=768,
                                            height=576,
                                            steps=8,
                                            guidance=1.0,
                                            seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                                            sampler_name="res_multistep",
                                            scheduler="simple",
                                            denoise=1.0,
                                            use_fast_lora=False,
                                            detailer_mode="off",
                                            shift=3.0,
                                        ),
                                        brain_provider=provider,
                                        brain_model=model_id,
                                    )
                                    res_ph = await orch.image_engine.execute(
                                        plan=ph_plan,
                                        generation_id=f"{gen_id[:8]}_ph{idx_p}",
                                        output_dir=photos_dir,
                                    )
                                    if res_ph.output_path.exists():
                                        photo_paths[p_msg.index] = res_ph.output_path
                                        generated_photos += 1
                                except MediaGenerationCancelledError:
                                    raise
                                except Exception as exc:  # noqa: BLE001 - safe fallback card inside bubble
                                    logger.debug("In-chat photo #%d skipped cleanly: %s", idx_p, exc)
                        finally:
                            with contextlib.suppress(Exception):
                                await orch.vram.release_comfyui(free_memory=True)
                            comfy_used = False

                await end_stage(
                    st_av,
                    "chat_avatars",
                    f"Visuales listos ({generated_av} avatares + {generated_photos} fotos en chat).",
                    details={
                        "generated_avatars": generated_av,
                        "requested_avatars": len(chars_needing_avatar),
                        "generated_photos": generated_photos,
                    },
                )

            # ── Stage 4: 0-VRAM 1080p WhatsApp Video Render (CPU Pillow + FFmpeg concat) ──
            orch._check_cancelled(gen_id)
            st_render = await begin_stage(
                "chat_story_render",
                f"Renderizando chat estilo WhatsApp ({len(plan.messages)} mensajes · {plan.aspect_ratio} · 0 VRAM)...",
            )
            silent_mp4 = work_dir / "chat_story_silent.mp4"
            hero_backdrop = next((p for p in photo_paths.values() if p is not None and p.exists()), None)
            render_info = await asyncio.to_thread(
                render_chat_story_video,
                messages=plan.messages,
                message_durations_s=message_durations_s,
                characters=plan.characters,
                avatar_paths=avatar_paths,
                output_path=silent_mp4,
                work_dir=work_dir,
                group_name_es=plan.group_name_es,
                aspect_ratio=plan.aspect_ratio,
                layout_mode=plan.layout_mode,
                fps=30,
                photo_paths=photo_paths,
                story_title_es=plan.story_title_es,
                genre=plan.genre,
                part_number=plan.part_number,
                backdrop_photo_path=hero_backdrop,
            )
            await end_stage(
                st_render,
                "chat_story_render",
                f"Video WhatsApp renderizado ({render_info['width']}×{render_info['height']} · {render_info['duration_s']:.1f}s).",
                details=render_info,
            )

            # ── Stage 5: Notification SFX + Optional Ambient Music + -14 LUFS Mastering ──
            orch._check_cancelled(gen_id)
            st_mix = await begin_stage(
                "audio_mix",
                "Mezclando voces, sonidos de notificación WhatsApp y masterizando a -14 LUFS...",
            )
            sfx_wav = work_dir / "whatsapp_sfx.wav"
            sfx_info = await asyncio.to_thread(
                build_chat_story_sfx_track_wav,
                duration_s=float(render_info["duration_s"]),
                message_events=sfx_events,
                output_path=sfx_wav,
            )
            foley_path = sfx_wav if sfx_info.get("created") else None

            music_path: Path | None = None
            if plan.music_prompt_en and orch.music_client.detect_capabilities().get("available"):
                with contextlib.suppress(Exception):
                    cand_music = work_dir / "ambient_music.wav"
                    m_res = await orch.music_client.generate_music(
                        prompt=plan.music_prompt_en,
                        duration_s=min(90.0, float(render_info["duration_s"])),
                        output_path=cand_music,
                    )
                    if m_res.get("generated") and cand_music.exists():
                        music_path = cand_music
            if music_path is None and not effective_intent.explicit_no_music:
                with contextlib.suppress(Exception):
                    cand_bed = work_dir / "ambient_bed_0vram.wav"
                    bed_res = await asyncio.to_thread(
                        build_chat_story_ambient_bed_wav,
                        duration_s=float(render_info["duration_s"]),
                        genre=plan.genre,
                        output_path=cand_bed,
                    )
                    if bed_res.get("created") and cand_bed.exists():
                        music_path = cand_bed

            final_out, final_rel_path = build_organized_output_path(
                data_dir=orch.settings.data_path,
                category="historias_chat",
                title_or_prompt=plan.story_title_es or user_prompt,
                gen_id=gen_id,
                ext=".mp4",
            )
            shutil.copy2(silent_mp4, final_out)
            if aligned_dialogue or foley_path is not None or music_path is not None:
                await asyncio.to_thread(
                    mix_audio_into_video,
                    video_path=final_out,
                    dialogue_lines=aligned_dialogue,
                    foley_path=foley_path,
                    music_path=music_path,
                    target_lufs=-14.0,
                )

            await end_stage(
                st_mix,
                "audio_mix",
                f"Audio masterizado a -14 LUFS ({len(aligned_dialogue)} voces + {len(sfx_events)} pops WhatsApp).",
                details={
                    "dialogue_lines": len(aligned_dialogue),
                    "sfx_events": len(sfx_events),
                    "has_music": music_path is not None,
                },
            )

            # Register final MP4 asset in SQLite
            meta = await asyncio.to_thread(probe_video_metadata, final_out)
            final_w = int(meta.get("width") or render_info["width"])
            final_h = int(meta.get("height") or render_info["height"])
            final_fps = round(float(meta.get("fps") or 30))
            final_dur_ms = int(meta.get("duration_ms") or round(float(render_info["duration_s"]) * 1000))
            final_frames = max(1, round((final_dur_ms / 1000.0) * final_fps))
            sha = hashlib.sha256(final_out.read_bytes()).hexdigest()

            output_asset = orch.repo.create_asset(
                chat_id=chat_id,
                asset_type="video",
                role="output",
                file_path=final_rel_path,
                original_filename=final_out.name,
                mime_type="video/mp4",
                width=final_w,
                height=final_h,
                duration_ms=final_dur_ms,
                size_bytes=final_out.stat().st_size,
                sha256=sha,
            )

            # ── Render Automatic Cover / Thumbnail PNG (0 VRAM) & Register in Season Memory (`series_episodes`) ──
            thumbnail_asset: dict[str, Any] | None = None
            with contextlib.suppress(Exception):
                cand_thumb, thumb_rel_path = build_organized_output_path(
                    data_dir=orch.settings.data_path,
                    category="historias_chat",
                    title_or_prompt=plan.story_title_es or user_prompt,
                    gen_id=gen_id,
                    ext=".png",
                    suffix="portada",
                )
                first_spoken_msg = next(
                    (m for m in plan.messages if m.kind != "system_event" and m.speaker),
                    plan.messages[0],
                )
                lead_char = next(
                    (c for c in plan.characters if c.name.lower() == first_spoken_msg.speaker.lower()),
                    plan.characters[0],
                )
                hero_photo = next((p for p in photo_paths.values() if p is not None and p.exists()), None)
                await asyncio.to_thread(
                    render_chat_story_thumbnail,
                    output_path=cand_thumb,
                    title_es=plan.story_title_es,
                    hook_quote_es=first_spoken_msg.text_es or plan.hook_quote_es,
                    speaker=lead_char,
                    avatar_path=avatar_paths.get(lead_char.slug),
                    hero_photo_path=hero_photo,
                    genre=plan.genre,
                    part_number=plan.part_number,
                    aspect_ratio=plan.aspect_ratio,
                    timestamp_label=first_spoken_msg.timestamp_label,
                )
                if cand_thumb.exists() and cand_thumb.stat().st_size > 512:
                    t_sha = hashlib.sha256(cand_thumb.read_bytes()).hexdigest()
                    t_w, t_h = (1080, 1920) if plan.aspect_ratio == "9:16" else (1280, 720)
                    thumbnail_asset = orch.repo.create_asset(
                        chat_id=chat_id,
                        asset_type="image",
                        role="reference",
                        file_path=thumb_rel_path,
                        original_filename=cand_thumb.name,
                        mime_type="image/png",
                        width=t_w,
                        height=t_h,
                        size_bytes=cand_thumb.stat().st_size,
                        sha256=t_sha,
                    )

            covered_summary = [
                f"{m.speaker or 'EVENTO'}: {m.text_es}"
                for m in plan.messages[-6:]
            ]
            recorded_ep = orch.series_bible.record_episode(
                series_title=(prior_episodes[0].series_title if prior_episodes else plan.story_title_es),
                series_slug=plan.series_slug or None,
                episode_number=plan.part_number,
                episode_title=plan.story_title_es,
                topic_summary_es=plan.assistant_reply_es,
                covered_points=covered_summary,
                presenter_slug=plan.characters[0].slug if plan.characters else "",
                set_slug="",
                visual_style_en=f"whatsapp_{plan.genre}_{plan.layout_mode}",
                aspect_ratio=plan.aspect_ratio,
                format_kind="chat_story",
                generation_id=gen_id,
                chat_id=chat_id,
            )

            # ── Daily Showrunner Anti-Repetition Persistence & 4-Part Output Contract ──
            showrunner_contract: dict[str, Any] | None = None
            if active_showrunner is not None and daily_rotation is not None:
                five_blocks = group_messages_into_five_blocks(plan.messages)
                gancho_es = plan.gancho_resumen_es or plan.hook_quote_es or plan.messages[0].text_es
                thematic_hash = compute_thematic_hash(
                    protagonist=daily_rotation.protagonista_slug,
                    phenomenon=daily_rotation.fenomeno,
                    location=daily_rotation.ubicacion_casa,
                    hook_summary=gancho_es,
                )
                has_any_guest = bool(daily_rotation.include_guest or plan.invitado_quien.strip())
                draft_ep = DailyEpisodeRecord(
                    showrunner_slug=active_showrunner.slug,
                    dia=daily_rotation.dia,
                    episodio_num=daily_rotation.episodio_num,
                    protagonista_problema=daily_rotation.protagonista_slug,
                    fenomeno=daily_rotation.fenomeno,
                    ubicacion_casa=daily_rotation.ubicacion_casa,
                    hubo_invitado=has_any_guest,
                    invitado_tipo=(
                        daily_rotation.guest_type
                        if daily_rotation.include_guest
                        else ("familiar_o_vecino" if plan.invitado_quien.strip() else "")
                    ),
                    invitado_quien=plan.invitado_quien if has_any_guest else "",
                    gancho_resumen=gancho_es,
                    firma_tematica_hash=thematic_hash,
                    rol_padres_es=plan.rol_padres_es or "Reglas nocturnas de padres y tensión por no despertarlos.",
                    estado_grupo_es=plan.estado_grupo_es or "El grupo quedó en alerta con cierre en alto.",
                    proxima_rotacion=daily_rotation.next_suggested_rotation,
                    script_blocks=five_blocks,
                    generation_id=gen_id,
                    chat_id=chat_id,
                )
                showrunner_contract = build_daily_output_contract(
                    showrunner=active_showrunner,
                    rotation=daily_rotation,
                    episode=draft_ep,
                    blocks=five_blocks,
                )
                orch.chat_showrunner.record_episode(
                    draft_ep.model_copy(
                        update={"resumen_ejecutivo_es": showrunner_contract["resumen_ejecutivo_es"]}
                    )
                )

            final_params: dict[str, Any] = {
                "width": final_w,
                "height": final_h,
                "fps": final_fps,
                "frames": final_frames,
                "duration_s": round(final_dur_ms / 1000.0, 2),
                "modality": "video",
                "creative_format": "chat_story",
                "chat_story": True,
                "daily_episode": bool(showrunner_contract is not None),
                "showrunner_slug": active_showrunner.slug if active_showrunner is not None else None,
                "showrunner_contract": showrunner_contract,
                "story_qc": plan.story_qc,
                "audio_qc": audio_qc_report,
                "story_title": plan.story_title_es,
                "series_slug": recorded_ep.series_slug,
                "episode_number": recorded_ep.episode_number,
                "season_continued": bool(prior_episodes),
                "group_name": plan.group_name_es,
                "genre": plan.genre,
                "layout_mode": plan.layout_mode,
                "characters": [c.name for c in plan.characters],
                "message_count": len(plan.messages),
                "voice_notes": sum(1 for m in plan.messages if m.kind == "voice_note"),
                "in_chat_photos": len([p for p in photo_paths.values() if p is not None]),
                "reused_voices": reused_voices,
                "saved_cast_voices": saved_voice_slug_by_char,
                "recurring_cast_reused": bool(recurring_cast and not chat_intent.wants_new_cast),
                "thumbnail_asset_id": thumbnail_asset["id"] if thumbnail_asset else None,
                "thumbnail_url": (
                    f"/api/assets/{thumbnail_asset['id']}/file" if thumbnail_asset else None
                ),
                "audio_has_dialogue": bool(aligned_dialogue),
                "audio_has_sfx": foley_path is not None,
                "audio_sfx_events": len(sfx_events),
                "audio_has_music": music_path is not None,
                "auto_routed": True,
                "auto_route_reason": effective_intent.reason,
            }

            if publishing.targets(user_prompt, video=True, size=(final_w, final_h)):
                await orch._publish(gen_id, user_prompt, output_asset, final_params, progress_callback)

            cast_str = ", ".join(c.name for c in plan.characters)
            part_note = (
                f" Parte {recorded_ep.episode_number} de '{recorded_ep.series_title}'."
                if recorded_ep.episode_number >= 2
                else ""
            )
            assistant_text = (
                showrunner_contract["resumen_ejecutivo_es"]
                if showrunner_contract is not None
                else (
                    f"{plan.assistant_reply_es}{part_note} Elenco guardado en Biblia: {cast_str} "
                    f"({len(plan.messages)} mensajes · {final_dur_ms / 1000.0:.1f}s @ {final_fps} fps · {final_w}×{final_h})."
                )
            )
            assistant_msg = orch.repo.add_message(
                chat_id=chat_id,
                role="assistant",
                content=assistant_text,
            )
            total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
            orch.repo.update_generation(
                gen_id,
                status="completed",
                assistant_message_id=assistant_msg["id"],
                output_asset_id=output_asset["id"],
                positive_prompt=f"WhatsApp Chat Story: {plan.story_title_es} ({cast_str})",
                negative_prompt="",
                llm_reasoning=plan.reasoning_es,
                params=final_params,
                total_duration_ms=total_ms,
                completed=True,
            )
            return OrchestrationResult(
                generation=orch.repo.get_generation(gen_id),
                user_message=user_msg,
                assistant_message=assistant_msg,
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
            shutil.rmtree(work_dir, ignore_errors=True)
