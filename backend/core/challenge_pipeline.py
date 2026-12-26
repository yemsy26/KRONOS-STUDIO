"""Audio-First `Reto Viral Pro` execution pipeline for Facebook Reels, TikTok & YouTube.

Flow (strictly mutually exclusive VRAM ownership on 8 GB GPUs):
1. `challenge_plan`    (LLM -> unload)           : Original escalating rounds avoiding prior SQLite challenges + Meta-safe copy
2. `audio_tts`         (F5-TTS fast batch)       : Named voice from `Biblia -> Voces` -> exact per-round setup & reveal durations
3. `challenge_visuals` (Z-Image-Turbo 1 batch)   : Photorealistic 1080p scenes for every round in ONE warm GPU session -> free VRAM
4. `challenge_render`  (0 VRAM CPU FFmpeg)       : 30 fps Ken Burns + Reels-safe TV HUD + 5..1 timer + emerald reveal + xfade + PNG cover
5. `audio_mix`         (0 VRAM SFX + -14 LUFS)   : Millisecond-synced tick-tock, riser, reveal ding, whoosh + narration mastering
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

from PIL import Image

from backend.audio_engine import (
    AudioScript,
    DialogueLine,
    SynthesizedLine,
    VoiceCharacter,
    mix_audio_into_video,
)
from backend.audio_engine.sfx_engine import build_challenge_sfx_track_wav
from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.core.output_organizer import build_organized_output_path
from backend.core.series_pipeline import normalize_spanish_text_for_tts
from backend.image_engine import (
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    publishing,
)
from backend.image_engine.challenge_renderer import (
    render_challenge_round_clip,
    render_challenge_thumbnail,
)
from backend.image_engine.motion_engine import stitch_clips_with_transitions
from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.base import GenerationParams, PromptPlan
from backend.llm.challenge_director import ChallengeIntent, plan_viral_challenge

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult


async def run_viral_challenge_pipeline(
    orch: KronosOrchestrator,
    *,
    chat: dict[str, Any],
    user_prompt: str,
    challenge_intent: ChallengeIntent,
    provider: Literal["lmstudio", "ollama"],
    model_id: str,
    brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]],
    progress_callback: ProgressCallback | None = None,
) -> OrchestrationResult:
    """Execute the complete `Reto Viral Pro` cinematic challenge pipeline."""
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
        engine_name="kronos_viral_challenge",
        checkpoint_name="reto_viral_pro_v1",
    )
    gen_id = str(gen["id"])
    orch._active_generation_id = gen_id
    orch._cancel_requested_for.discard(gen_id)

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
        ev = PipelineProgressEvent(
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
        )
        await progress_callback(ev)

    current_stage_id: int | None = None
    current_stage_name = "challenge_plan"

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

    orch.settings.ensure_data_dirs()
    work_dir = orch.settings.temp_dir / f"challenge_{gen_id[:10]}"
    work_dir.mkdir(parents=True, exist_ok=True)
    comfy_used = False

    async with orch.vram.gpu_lock:
        try:
            # ── Stage 1: Plan Original Escalating Viral Challenges (with anti-repetition SQLite memory) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "challenge_plan",
                f"Diseñando Reto Viral Pro ({challenge_intent.category} · {challenge_intent.target_rounds} rondas)...",
            )
            prior_challenges = [
                ep
                for ep in orch.series_bible.list_episodes()
                if ep.format_kind == "viral_challenge"
            ]

            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)
            plan = None
            attempts = brain_failover_chain or [(provider, model_id)]
            for cand_prov, cand_model in attempts:
                try:
                    c_client = orch.get_llm_client(cand_prov)
                    await c_client.ensure_model_loaded(cand_model)
                    plan = await plan_viral_challenge(
                        llm_client=c_client,
                        model_id=cand_model,
                        user_prompt=user_prompt,
                        intent=challenge_intent,
                        prior_episodes=prior_challenges,
                    )
                    provider, model_id = cand_prov, cand_model
                    llm_client = c_client
                    break
                except Exception as exc:  # noqa: BLE001 - failover across live brains
                    logger.debug("Challenge plan brain %s/%s failed: %s", cand_prov, cand_model, exc)
                    continue

            if plan is None:
                plan = await plan_viral_challenge(
                    llm_client=llm_client,
                    model_id=model_id,
                    user_prompt=user_prompt,
                    intent=challenge_intent,
                    prior_episodes=prior_challenges,
                )

            with contextlib.suppress(Exception):
                await llm_client.unload_all()

            await end_stage(
                st_plan,
                "challenge_plan",
                f"Guión '{plan.title_es}': {len(plan.rounds)} rondas listas.",
                details={
                    "title": plan.title_es,
                    "category": plan.category,
                    "round_count": len(plan.rounds),
                },
            )

            # ── Stage 2: Audio-First Narration (Biblia named voice or charismatic TV host voice) ──
            orch._check_cancelled(gen_id)
            active_named_voice = orch.series_bible.find_matching_voice(user_prompt)
            named_wav = (
                orch.series_bible.resolve_path(active_named_voice.wav_path)
                if active_named_voice is not None
                else None
            )
            if named_wav is None or not named_wav.exists():
                active_named_voice = None
                named_wav = None

            speaker_id = (
                f"voice_{active_named_voice.slug}"
                if active_named_voice is not None
                else "challenge_host"
            )
            voice_desc = (
                active_named_voice.voice_description
                if (active_named_voice is not None and len(active_named_voice.voice_description) >= 12)
                else "Charismatic energetic Latin American Spanish TV quiz show host, crisp broadcast clarity, engaging mystery pacing, clean studio microphone."
            )
            st_tts = await begin_stage(
                "audio_tts",
                (
                    f"Grabando narración del reto con voz '{active_named_voice.name}'..."
                    if active_named_voice is not None
                    else "Grabando narración del reto viral con F5-TTS..."
                ),
            )

            # Build per-round question & reveal speech lines (Hook prepended onto Round 1 setup!)
            dialogue_specs: list[DialogueLine] = []
            line_roles: list[tuple[int, Literal["setup", "reveal"]]] = []
            for idx_r, rnd in enumerate(plan.rounds):
                setup_txt = (
                    f"{plan.hook_es} {rnd.question_narration_es}"
                    if idx_r == 0 and plan.hook_es
                    else rnd.question_narration_es
                )
                rev_txt = (
                    f"{rnd.reveal_narration_es} {plan.outro_es}"
                    if idx_r == len(plan.rounds) - 1 and plan.outro_es
                    else rnd.reveal_narration_es
                )
                dialogue_specs.append(
                    DialogueLine(
                        speaker_id=speaker_id,
                        text=sanitize_spanish_dialogue_for_f5(normalize_spanish_text_for_tts(setup_txt)),
                        start_s=float(len(dialogue_specs) * 4.0),
                        on_camera=False,
                    )
                )
                line_roles.append((idx_r, "setup"))
                dialogue_specs.append(
                    DialogueLine(
                        speaker_id=speaker_id,
                        text=sanitize_spanish_dialogue_for_f5(normalize_spanish_text_for_tts(rev_txt)),
                        start_s=float(len(dialogue_specs) * 4.0),
                        on_camera=False,
                    )
                )
                line_roles.append((idx_r, "reveal"))

            audio_script = AudioScript(
                foley_prompt="",
                cast=[VoiceCharacter(speaker_id=speaker_id, voice_description=voice_desc, language="Spanish")],
                dialogue_lines=dialogue_specs,
                music_prompt=plan.music_prompt_en,
            )
            if active_named_voice is not None and named_wav is not None:
                voice_refs: dict[str, dict[str, str]] = {
                    speaker_id: {
                        "ref_wav": str(named_wav.resolve()),
                        "ref_text": active_named_voice.ref_text,
                    }
                }
            else:
                voice_refs = orch.voice_bank.resolve_references_for_script(
                    chat_id="kronos_challenge_host",
                    script=audio_script,
                    allow_single_fallback=True,
                )

            tts_dir = work_dir / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            synthesized: list[SynthesizedLine] = []
            if dialogue_specs and orch.tts_client.detect_capabilities().get("available"):
                try:
                    synthesized = await orch.tts_client.synthesize_script(
                        script=audio_script,
                        output_dir=tts_dir,
                        voice_references=voice_refs,
                        fast_batch_mode=True,
                    )
                except TypeError:
                    synthesized = await orch.tts_client.synthesize_script(
                        script=audio_script,
                        output_dir=tts_dir,
                        voice_references=voice_refs,
                    )
                except RuntimeError:
                    synthesized = []

                # Persist host voice into bank on first run so all future challenges sound identical
                if synthesized and active_named_voice is None and not voice_refs:
                    first_ln = next((ln for ln in synthesized if ln.duration_s >= 1.2 and ln.wav_path.exists()), None)
                    if first_ln is not None:
                        orch.voice_bank.register_voice(
                            chat_id="kronos_challenge_host",
                            speaker_id=speaker_id,
                            source_wav=first_ln.wav_path,
                            ref_text=first_ln.text,
                            voice_description=voice_desc,
                            duration_s=first_ln.duration_s,
                            sample_rate=first_ln.sample_rate,
                            overwrite=False,
                        )

            synth_by_idx = {ln.index: ln for ln in synthesized}
            round_timings: list[dict[str, Any]] = []
            for idx_r, rnd in enumerate(plan.rounds):
                setup_ln = synth_by_idx.get(idx_r * 2)
                rev_ln = synth_by_idx.get(idx_r * 2 + 1)
                setup_s = (
                    round(max(2.2, float(setup_ln.duration_s) + 0.45), 3)
                    if (setup_ln is not None and setup_ln.duration_s > 0.25)
                    else round(max(2.6, len(rnd.question_narration_es.split()) / 2.5 + 0.5), 3)
                )
                reveal_s = (
                    round(max(2.6, float(rev_ln.duration_s) + 0.55), 3)
                    if (rev_ln is not None and rev_ln.duration_s > 0.25)
                    else round(max(2.8, len(rnd.reveal_narration_es.split()) / 2.5 + 0.6), 3)
                )
                round_timings.append(
                    {
                        "setup_s": setup_s,
                        "countdown_s": rnd.countdown_s,
                        "reveal_s": reveal_s,
                        "setup_ln": setup_ln,
                        "rev_ln": rev_ln,
                    }
                )

            await end_stage(
                st_tts,
                "audio_tts",
                f"Narración grabada ({len(synthesized)}/{len(dialogue_specs)} pistas).",
                status="completed" if synthesized else "skipped",
                details={
                    "synthesized_lines": len(synthesized),
                    "voice_name": active_named_voice.name if active_named_voice else None,
                },
            )

            # ── Stage 3: Render Photorealistic 1080p Scenes in ONE Warm Z-Image-Turbo Batch ──
            orch._check_cancelled(gen_id)
            is_portrait = plan.aspect_ratio == "9:16"
            target_w, target_h = (1080, 1920) if is_portrait else (1920, 1080)
            img_w, img_h = (768, 1344) if is_portrait else (1280, 720)
            st_vis = await begin_stage(
                "challenge_visuals",
                f"Generando {len(plan.rounds)} escena(s) cinematográficas con Z-Image-Turbo...",
            )
            scenes_dir = work_dir / "scenes"
            scenes_dir.mkdir(parents=True, exist_ok=True)
            scene_paths: dict[int, Path] = {}
            z_ok = bool(orch.settings.detect_local_z_image_assets().get("available"))
            if z_ok:
                try:
                    await orch.vram.prepare_for_comfyui(enforce_thresholds=False)
                    await orch.image_engine.ensure_running()
                    comfy_used = True
                except Exception as exc:  # noqa: BLE001 - safe fallback backdrop
                    logger.debug("ComfyUI unavailable for challenge scenes: %s", exc)
                    comfy_used = False

                if comfy_used:
                    try:
                        for idx_r, rnd in enumerate(plan.rounds):
                            orch._check_cancelled(gen_id)
                            try:
                                sc_plan = PromptPlan(
                                    modality="image",
                                    mode="t2i",
                                    profile_id="realism",
                                    image_engine="z_image_turbo",
                                    checkpoint_name=orch.settings.z_image_turbo_unet,
                                    scene_context=rnd.visual_prompt_en[:200],
                                    positive_prompt=rnd.visual_prompt_en,
                                    negative_prompt="text, letters, watermark, logo, subtitle, numbers, ui overlay, blurry, distorted",
                                    edit_instruction="",
                                    assistant_reply="",
                                    reasoning=f"Escena cinematográfica ronda {rnd.index}",
                                    params=GenerationParams(
                                        width=img_w,
                                        height=img_h,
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
                                res_sc = await orch.image_engine.execute(
                                    plan=sc_plan,
                                    generation_id=f"{gen_id[:8]}_ch{idx_r}",
                                    output_dir=scenes_dir,
                                )
                                if res_sc.output_path.exists():
                                    scene_paths[idx_r] = res_sc.output_path
                            except MediaGenerationCancelledError:
                                raise
                            except Exception as exc:  # noqa: BLE001
                                logger.debug("Challenge scene %d failed cleanly: %s", idx_r, exc)
                    finally:
                        with contextlib.suppress(Exception):
                            await orch.vram.release_comfyui(free_memory=True)
                        comfy_used = False

            # Guarantee every round has a clean backdrop even if one generation failed
            for idx_r in range(len(plan.rounds)):
                if idx_r not in scene_paths:
                    fb = scenes_dir / f"fallback_{idx_r:02d}.png"
                    Image.new("RGB", (img_w, img_h), (14, 22, 38)).save(fb)
                    scene_paths[idx_r] = fb

            await end_stage(
                st_vis,
                "challenge_visuals",
                f"Escenas listas ({len(scene_paths)}/{len(plan.rounds)}).",
                details={"scene_count": len(scene_paths)},
            )

            # ── Stage 4: Render 1080p Cinematic Rounds + Exact 5..1 HUD + xfade + PNG Cover ──
            orch._check_cancelled(gen_id)
            st_ren = await begin_stage(
                "challenge_render",
                f"Montando {len(plan.rounds)} ronda(s) 1080p con cuenta regresiva 5..1 y revelación...",
            )
            clips_dir = work_dir / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            round_clips: list[Path] = []
            round_meta: list[dict[str, Any]] = []
            fps = 30
            for idx_r, rnd in enumerate(plan.rounds):
                orch._check_cancelled(gen_id)
                tm = round_timings[idx_r]
                clip_out = clips_dir / f"round_{idx_r:02d}.mp4"
                r_info = await asyncio.to_thread(
                    render_challenge_round_clip,
                    scene_image_path=scene_paths[idx_r],
                    rnd=rnd,
                    total_rounds=len(plan.rounds),
                    setup_s=float(tm["setup_s"]),
                    countdown_s=int(tm["countdown_s"]),
                    reveal_s=float(tm["reveal_s"]),
                    output_path=clip_out,
                    work_dir=work_dir / f"hud_{idx_r:02d}",
                    width=target_w,
                    height=target_h,
                    fps=fps,
                )
                round_clips.append(clip_out)
                round_meta.append(r_info)

            stitched_mp4 = work_dir / "challenge_stitched.mp4"
            xfade_s = 0.30 if len(round_clips) > 1 else 0.0
            if len(round_clips) == 1:
                shutil.copy2(round_clips[0], stitched_mp4)
                round_windows = [(0.0, float(round_meta[0]["duration_s"]))]
            else:
                _st_p, round_windows = await asyncio.to_thread(
                    stitch_clips_with_transitions,
                    clip_paths=round_clips,
                    output_path=stitched_mp4,
                    transition_s=xfade_s,
                    fps=fps,
                )

            # Compute exact global timestamps for narration + tick-tock/riser/ding/whoosh SFX!
            aligned_dialogue: list[SynthesizedLine] = []
            sfx_events: list[tuple[float, str]] = []
            for idx_r, r_info in enumerate(round_meta):
                r_start = float(round_windows[idx_r][0]) if idx_r < len(round_windows) else 0.0
                if idx_r > 0:
                    sfx_events.append((r_start + 0.05, "whoosh"))
                tm = round_timings[idx_r]
                if tm["setup_ln"] is not None:
                    aligned_dialogue.append(tm["setup_ln"].model_copy(update={"start_s": round(r_start + 0.12, 3)}))

                cd_global = r_start + float(r_info["countdown_start_s"])
                cd_n = int(tm["countdown_s"])
                for step_i in range(cd_n):
                    sfx_events.append((cd_global + float(step_i), "tick" if step_i % 2 == 0 else "tock"))
                if cd_n >= 2:
                    sfx_events.append((cd_global + float(cd_n) - 1.15, "riser"))

                rev_global = r_start + float(r_info["reveal_start_s"])
                sfx_events.append((rev_global, "ding"))
                if tm["rev_ln"] is not None:
                    aligned_dialogue.append(tm["rev_ln"].model_copy(update={"start_s": round(rev_global + 0.16, 3)}))

            total_dur_s = round(max(3.0, float(round_windows[-1][1]) if round_windows else 5.0), 3)
            await end_stage(
                st_ren,
                "challenge_render",
                f"Montaje 1080p listo ({len(round_clips)} rondas · {total_dur_s:.1f}s @ {fps} fps).",
                details={"round_count": len(round_clips), "duration_s": total_dur_s},
            )

            # ── Stage 5: TV Game-Show SFX (tick-tock + riser + ding) + Optional Music + -14 LUFS Mix ──
            orch._check_cancelled(gen_id)
            st_mix = await begin_stage(
                "audio_mix",
                "Mezclando narración, reloj tick-tock, campana de acierto y masterización -14 LUFS...",
            )
            sfx_wav = work_dir / "challenge_sfx.wav"
            sfx_res = await asyncio.to_thread(
                build_challenge_sfx_track_wav,
                duration_s=total_dur_s,
                events=sfx_events,
                output_path=sfx_wav,
            )
            foley_path = sfx_wav if sfx_res.get("created") else None

            music_path: Path | None = None
            if plan.music_prompt_en and orch.music_client.detect_capabilities().get("available"):
                with contextlib.suppress(Exception):
                    cand_music = work_dir / "challenge_music.wav"
                    m_res = await orch.music_client.generate_music(
                        prompt=plan.music_prompt_en,
                        duration_s=min(90.0, total_dur_s),
                        output_path=cand_music,
                    )
                    if m_res.get("generated") and cand_music.exists():
                        music_path = cand_music

            final_out, final_rel_path = build_organized_output_path(
                data_dir=orch.settings.data_path,
                category="retos_virales",
                title_or_prompt=plan.title_es or user_prompt,
                gen_id=gen_id,
                ext=".mp4",
            )
            shutil.copy2(stitched_mp4, final_out)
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
                f"Audio masterizado a -14 LUFS ({len(aligned_dialogue)} voces + {len(sfx_events)} SFX de concurso).",
                details={"dialogue_lines": len(aligned_dialogue), "sfx_events": len(sfx_events)},
            )

            # Register MP4 + Automatic High-CTR PNG Cover + Anti-Repetition Episode Record
            meta = await asyncio.to_thread(probe_video_metadata, final_out)
            final_w = int(meta.get("width") or target_w)
            final_h = int(meta.get("height") or target_h)
            final_fps = round(float(meta.get("fps") or fps))
            final_dur_ms = int(meta.get("duration_ms") or round(total_dur_s * 1000))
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

            thumbnail_asset: dict[str, Any] | None = None
            with contextlib.suppress(Exception):
                cand_thumb, thumb_rel_path = build_organized_output_path(
                    data_dir=orch.settings.data_path,
                    category="retos_virales",
                    title_or_prompt=plan.title_es or user_prompt,
                    gen_id=gen_id,
                    ext=".png",
                    suffix="portada",
                )
                first_rnd = plan.rounds[0]
                await asyncio.to_thread(
                    render_challenge_thumbnail,
                    output_path=cand_thumb,
                    title_es=plan.title_es,
                    hook_question_es=first_rnd.question_screen_es,
                    hero_image_path=scene_paths.get(0),
                    badge_es=first_rnd.badge_es,
                    aspect_ratio=plan.aspect_ratio,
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

            recorded_ep = orch.series_bible.record_episode(
                series_title=plan.title_es,
                series_slug=plan.series_slug or None,
                episode_number=plan.episode_number,
                episode_title=plan.title_es,
                topic_summary_es=plan.facebook_description_es,
                covered_points=[r.question_screen_es for r in plan.rounds],
                presenter_slug="",
                set_slug="",
                visual_style_en=f"viral_challenge_{plan.category}",
                aspect_ratio=plan.aspect_ratio,
                format_kind="viral_challenge",
                generation_id=gen_id,
                chat_id=chat_id,
            )

            tags_line = " ".join(plan.facebook_hashtags)
            answers_summary = " · ".join(f"N{r.index}: {r.answer_short_es}" for r in plan.rounds)
            facebook_copy = {
                "title": plan.facebook_title_es,
                "description": plan.facebook_description_es,
                "hashtags": plan.facebook_hashtags,
                "answers_control": answers_summary,
            }

            final_params: dict[str, Any] = {
                "width": final_w,
                "height": final_h,
                "fps": final_fps,
                "frames": final_frames,
                "duration_s": round(final_dur_ms / 1000.0, 2),
                "modality": "video",
                "creative_format": "viral_challenge",
                "viral_challenge": True,
                "challenge_category": plan.category,
                "round_count": len(plan.rounds),
                "series_slug": recorded_ep.series_slug,
                "episode_number": recorded_ep.episode_number,
                "voice_name": active_named_voice.name if active_named_voice else None,
                "facebook_copy": facebook_copy,
                "thumbnail_asset_id": thumbnail_asset["id"] if thumbnail_asset else None,
                "thumbnail_url": (
                    f"/api/assets/{thumbnail_asset['id']}/file" if thumbnail_asset else None
                ),
                "audio_has_dialogue": bool(aligned_dialogue),
                "audio_has_sfx": foley_path is not None,
                "audio_sfx_events": len(sfx_events),
                "audio_has_music": music_path is not None,
                "auto_routed": True,
                "auto_route_reason": challenge_intent.reason,
            }

            if publishing.targets(user_prompt, video=True, size=(final_w, final_h)):
                await orch._publish(gen_id, user_prompt, output_asset, final_params, progress_callback)

            assistant_msg = orch.repo.add_message(
                chat_id=chat_id,
                role="assistant",
                content=(
                    f"{plan.assistant_reply_es} ({len(plan.rounds)} rondas · {final_dur_ms / 1000.0:.1f}s @ {final_fps} fps · {final_w}×{final_h}).\n\n"
                    f"Copy listo para Facebook:\n"
                    f"{plan.facebook_title_es}\n"
                    f"{plan.facebook_description_es}\n"
                    f"{tags_line}"
                ),
            )
            total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
            orch.repo.update_generation(
                gen_id,
                status="completed",
                assistant_message_id=assistant_msg["id"],
                output_asset_id=output_asset["id"],
                positive_prompt=f"Reto Viral Pro ({plan.category}): {plan.title_es}",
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
