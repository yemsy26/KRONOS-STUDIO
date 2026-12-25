"""Audio-First hybrid episode pipeline for social series, educational videos, and tutorials.

Execution order (strictly mutually exclusive VRAM ownership, 5x-10x faster than full Wan 2.2):
  1. `series_plan`      (LLM/VLM -> unload)        : Multi-topic beat script + visual prompts
  2. `audio_tts`        (F5-TTS -> exit subprocess): Synthesize Spanish narration first -> exact timings
  3. `series_visuals`   (Z-Image batch -> free)    : Render all illustrated scenes in 1 warm ComfyUI load
  4. `series_compose`   (CPU FFmpeg/Pillow, 0 VRAM): Sub-pixel Ken Burns + 0-VRAM graphic cards + xfade
  5. `audio_music/mix`  (MusicGen opt + FFmpeg)    : Sync narration at exact beat starts + -14 LUFS bed
  6. `series_subtitles` (CPU faster-whisper + ASS) : Word-by-word dynamic Reels/YouTube karaoke captions
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from backend.audio_engine import AudioScript, DialogueLine, VoiceCharacter, mix_audio_into_video
from backend.audio_engine.tts_client import SynthesizedLine
from backend.image_engine import (
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    publishing,
)
from backend.image_engine.motion_engine import (
    normalize_clip_for_series,
    render_ken_burns_clip,
    stitch_clips_with_transitions,
)
from backend.image_engine.motion_graphics import (
    render_graphic_card_clip,
    render_lower_third_png,
)
from backend.image_engine.video_post_edit import (
    build_word_cues_from_segments,
    burn_karaoke_subtitles_into_video,
    transcribe_word_timings_offline,
)
from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.base import (
    GenerationParams,
    ImageEngineId,
    LLMError,
    PromptPlan,
    VideoEngineId,
)
from backend.llm.series_director import (
    SeriesDirectorIntent,
    SeriesPlan,
    plan_series_episode,
)

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult


async def run_hybrid_series_pipeline(
    orch: KronosOrchestrator,
    *,
    chat: dict[str, Any],
    user_prompt: str,
    series_intent: SeriesDirectorIntent,
    provider: Literal["lmstudio", "ollama"],
    model_id: str,
    brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]],
    preferred_image_engine: ImageEngineId,
    video_engine: VideoEngineId,
    quality_preset: str,
    progress_callback: ProgressCallback | None = None,
) -> OrchestrationResult:
    """Execute the fast Audio-First hybrid series/tutorial production pipeline end-to-end."""
    from backend.core.orchestrator import OrchestrationResult, _emit

    chat_id = str(chat["id"])
    orch.repo.update_chat(chat_id, brain_provider=provider, brain_model=model_id)

    user_msg = orch.repo.add_message(
        chat_id=chat_id,
        role="user",
        content=user_prompt.strip(),
    )
    generation = orch.repo.create_generation(
        chat_id=chat_id,
        user_message_id=user_msg["id"],
        modality="video",
        mode="video",
        brain_provider=provider,
        brain_model=model_id,
        profile_id="video_wan22",
        engine_name="kronos_hybrid_series",
        checkpoint_name=orch.settings.z_image_turbo_unet,
        params={
            "hybrid_series": True,
            "format_kind": series_intent.format_kind,
            "aspect_ratio": series_intent.aspect_ratio,
            "auto_route_reason": series_intent.reason,
        },
    )
    gen_id = generation["id"]
    pipeline_t0 = time.perf_counter()
    current_stage_id: int | None = None
    current_stage_name = ""
    current_stage_t0 = pipeline_t0

    async def begin_stage(stage_name: str, message: str) -> int:
        nonlocal current_stage_id, current_stage_name, current_stage_t0
        snap = await orch.vram.get_snapshot()
        current_stage_name = stage_name
        current_stage_t0 = time.perf_counter()
        row = orch.repo.start_stage(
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
        snap = await orch.vram.get_snapshot()
        dur_ms = int((time.perf_counter() - current_stage_t0) * 1000)
        orch.repo.finish_stage(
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

    async with orch.vram.gpu_lock:
        orch._active_generation_id = gen_id
        orch.repo.update_generation(gen_id, status="running")
        orch.settings.ensure_data_dirs()
        series_tmp = orch.settings.temp_dir / f"series_{gen_id[:10]}"
        series_tmp.mkdir(parents=True, exist_ok=True)
        final_mp4 = orch.settings.outputs_dir / f"{gen_id}.mp4"
        comfy_used = False

        try:
            # ── Stage 1: Plan multi-topic episode script & visual scenes (LLM -> unload) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "series_plan",
                f"Diseñando guion y {series_intent.beat_count} escenas ({series_intent.reason})...",
            )
            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)
            plan: SeriesPlan | None = None
            candidates: list[tuple[Literal["lmstudio", "ollama"], str]] = [
                (provider, model_id),
                *brain_failover_chain,
            ]
            last_plan_err: Exception | None = None
            for idx_c, (cand_prov, cand_model) in enumerate(candidates):
                if idx_c > 0:
                    try:
                        await llm_client.unload_all()
                    except (LLMError, OSError, TimeoutError):
                        pass
                    provider, model_id = cand_prov, cand_model
                    llm_client = orch.get_llm_client(provider)
                    await orch.vram.prepare_for_llm(provider)
                    orch.repo.update_chat(chat_id, brain_provider=provider, brain_model=model_id)
                try:
                    plan = await plan_series_episode(
                        client=llm_client,
                        model_id=model_id,
                        user_prompt=user_prompt,
                        intent=series_intent,
                        context_length=orch.settings.lmstudio_context_length,
                        translation_bridge=orch.translator.translation_bridge,
                    )
                    break
                except LLMError as exc:
                    last_plan_err = exc
            try:
                await llm_client.unload_all()
            except (LLMError, OSError, TimeoutError):
                pass
            if plan is None:
                raise last_plan_err or LLMError("No se pudo planificar el episodio híbrido.")

            await end_stage(
                st_plan,
                "series_plan",
                f"Guion '{plan.series_title_es}' planificado ({len(plan.beats)} bloques · {plan.aspect_ratio}).",
                details={
                    "series_title": plan.series_title_es,
                    "beats": [b.model_dump() for b in plan.beats],
                    "aspect_ratio": plan.aspect_ratio,
                },
            )

            # ── Stage 2: Audio-First Spanish Narration (F5-TTS -> exact beat durations) ──
            orch._check_cancelled(gen_id)
            st_tts = await begin_stage(
                "audio_tts",
                f"Grabando narración Audio-First ({len(plan.beats)} bloques con F5-TTS)...",
            )
            voice_desc = (
                "Warm clear articulate young adult female documentary narrator in neutral Latin American "
                "Spanish, steady engaging studio pacing, crisp studio microphone clarity."
                if plan.narrator_gender == "female"
                else (
                    "Warm resonant articulate adult male documentary narrator in neutral Latin American "
                    "Spanish, calm authoritative studio pacing, crisp broadcast microphone clarity."
                    if plan.narrator_gender == "male"
                    else "Clear engaging modern Spanish educational narrator, warm studio vocal tone, "
                    "natural articulate pacing, crisp broadcast microphone clarity."
                )
            )
            narrator_cast = [
                VoiceCharacter(
                    speaker_id="narrador",
                    voice_description=voice_desc,
                    language="Spanish",
                )
            ]
            tts_lines_spec = [
                DialogueLine(
                    speaker_id="narrador",
                    text=beat.narration_es,
                    start_s=float(idx_b * 5.0),
                    on_camera=False,
                )
                for idx_b, beat in enumerate(plan.beats)
            ]
            audio_script = AudioScript(
                foley_prompt="subtle clean studio room tone",
                dialogue_lines=tts_lines_spec,
                cast=narrator_cast,
                music_prompt=plan.music_prompt_en,
            )
            voice_refs = orch.voice_bank.resolve_references_for_script(
                chat_id=chat_id,
                script=audio_script,
                allow_single_fallback=True,
            )
            tts_dir = series_tmp / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            synthesized: list[SynthesizedLine] = []
            if orch.tts_client.detect_capabilities().get("available"):
                try:
                    synthesized = await orch.tts_client.synthesize_script(
                        script=audio_script,
                        output_dir=tts_dir,
                        voice_references=voice_refs,
                    )
                except RuntimeError:
                    # Resilient per-beat synthesis fallback: if one line fails strict ASR self-check,
                    # synthesize beat-by-beat with simplified phrasing so the episode never aborts.
                    synthesized = []
                    for idx_b, line_spec in enumerate(tts_lines_spec):
                        single_dir = tts_dir / f"beat_{idx_b:02d}"
                        single_dir.mkdir(parents=True, exist_ok=True)
                        # Simplify punctuation/length slightly on fallback retry
                        retry_text = line_spec.text.replace(",", ".")
                        single_script = AudioScript(
                            foley_prompt=audio_script.foley_prompt,
                            dialogue_lines=[
                                DialogueLine(
                                    speaker_id=line_spec.speaker_id,
                                    text=retry_text,
                                    start_s=line_spec.start_s,
                                    on_camera=False,
                                )
                            ],
                            cast=narrator_cast,
                            music_prompt=plan.music_prompt_en,
                        )
                        try:
                            one = await orch.tts_client.synthesize_script(
                                script=single_script,
                                output_dir=single_dir,
                                voice_references=voice_refs,
                            )
                            if one:
                                synthesized.append(one[0].model_copy(update={"index": idx_b}))
                                if not voice_refs and one[0].engine == "qwen3_tts_voicedesign":
                                    prof = orch.voice_bank.register_voice(
                                        chat_id=chat_id,
                                        speaker_id=one[0].speaker_id,
                                        source_wav=one[0].wav_path,
                                        ref_text=one[0].text,
                                        voice_description=voice_desc,
                                        duration_s=one[0].duration_s,
                                        sample_rate=one[0].sample_rate,
                                        overwrite=False,
                                    )
                                    if prof is not None:
                                        voice_refs = orch.voice_bank.resolve_references_for_script(
                                            chat_id=chat_id,
                                            script=audio_script,
                                            allow_single_fallback=True,
                                        )
                        except RuntimeError:
                            continue
                if synthesized:
                    first_qwen = next(
                        (ln for ln in synthesized if ln.engine == "qwen3_tts_voicedesign"),
                        None,
                    )
                    if first_qwen is not None:
                        orch.voice_bank.register_voice(
                            chat_id=chat_id,
                            speaker_id=first_qwen.speaker_id,
                            source_wav=first_qwen.wav_path,
                            ref_text=first_qwen.text,
                            voice_description=voice_desc,
                            duration_s=first_qwen.duration_s,
                            sample_rate=first_qwen.sample_rate,
                            overwrite=False,
                        )

            synth_by_idx = {ln.index: ln for ln in synthesized}
            xfade_s = 0.35
            beat_durations: list[float] = []
            for idx_b, beat in enumerate(plan.beats):
                ln = synth_by_idx.get(idx_b)
                if ln is not None and ln.duration_s > 0.25:
                    voice_dur = float(ln.duration_s)
                else:
                    words = max(4, len(beat.narration_es.split()))
                    voice_dur = max(2.6, words / 2.35)
                pad_s = 0.55 if idx_b == 0 else 0.65
                beat_durations.append(round(max(2.6, voice_dur + pad_s), 3))

            await end_stage(
                st_tts,
                "audio_tts",
                f"Locución lista ({len(synthesized)}/{len(plan.beats)} bloques · ~{sum(beat_durations):.1f}s totales).",
                status="completed" if synthesized else "skipped",
                details={"synthesized_lines": len(synthesized), "beat_durations_s": beat_durations},
            )

            # ── Stage 3: Render visual scenes in ONE warm Z-Image-Turbo batch (0 VRAM for cards) ──
            orch._check_cancelled(gen_id)
            is_portrait = plan.aspect_ratio == "9:16"
            target_w, target_h = (1080, 1920) if is_portrait else (1920, 1080)
            img_w, img_h = (768, 1344) if is_portrait else (1280, 720)
            fps = 30

            # Pick fastest installed T2I engine for scenes (prefer Z-Image-Turbo 6B -> FLUX -> SDXL)
            z_ready = bool(orch.settings.detect_local_z_image_assets().get("available"))
            flux_ready = (
                orch.settings.comfyui_models_root / "unet" / orch.settings.flux_kontext_unet
            ).exists()
            sdxl_ckpts = orch.settings.list_local_sdxl_checkpoints()
            if z_ready:
                scene_engine: ImageEngineId = "z_image_turbo"
                scene_ckpt = orch.settings.z_image_turbo_unet
                scene_steps = 8 if quality_preset == "fast" else 10
                scene_cfg = 1.0
                scene_sampler, scene_sched, scene_shift = "res_multistep", "simple", 3.0
            elif flux_ready:
                scene_engine = "flux_kontext"
                scene_ckpt = orch.settings.flux_kontext_unet
                scene_steps = 8 if orch.settings.detect_local_fast_loras().get("flux_turbo_available") else 14
                scene_cfg = 2.5
                scene_sampler, scene_sched, scene_shift = "euler", "beta", None
            else:
                scene_engine = "sdxl_checkpoint"
                scene_ckpt = sdxl_ckpts[0] if sdxl_ckpts else orch.settings.sdxl_default_checkpoint
                scene_steps = 16
                scene_cfg = 5.5
                scene_sampler, scene_sched, scene_shift = "dpmpp_2m_sde", "karras", None

            needs_comfy_beats = [b for b in plan.beats if b.kind in ("illustrated_motion", "hero_video")]
            scene_images: dict[int, Path] = {}
            hero_videos: dict[int, Path] = {}

            st_vis = await begin_stage(
                "series_visuals",
                f"Generando {len(needs_comfy_beats)} escenarios visuales en lote ({scene_engine})...",
            )
            if needs_comfy_beats:
                await orch.vram.prepare_for_comfyui(enforce_thresholds=True)
                await orch.image_engine.ensure_running()
                comfy_used = True
                vis_dir = series_tmp / "visuals"
                vis_dir.mkdir(parents=True, exist_ok=True)
                for beat in needs_comfy_beats:
                    orch._check_cancelled(gen_id)
                    img_plan = PromptPlan(
                        modality="image",
                        mode="t2i",
                        profile_id="realism",
                        image_engine=scene_engine,
                        checkpoint_name=scene_ckpt,
                        scene_context=beat.visual_prompt_en[:240],
                        positive_prompt=beat.visual_prompt_en,
                        negative_prompt=(
                            "text, watermark, subtitles, captions, logo, blurry, low quality, "
                            "deformed hands, extra fingers, distorted face"
                        ),
                        edit_instruction="",
                        assistant_reply="",
                        reasoning=f"Escena {beat.index}: {beat.title_es}",
                        params=GenerationParams(
                            width=img_w,
                            height=img_h,
                            steps=scene_steps,
                            guidance=scene_cfg,
                            seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                            sampler_name=scene_sampler,
                            scheduler=scene_sched,
                            denoise=1.0,
                            use_fast_lora=(scene_engine == "flux_kontext" and scene_steps <= 8),
                            detailer_mode="off",
                            shift=scene_shift,
                        ),
                        brain_provider=provider,
                        brain_model=model_id,
                    )
                    res_img = await orch.image_engine.execute(
                        plan=img_plan,
                        generation_id=f"{gen_id[:8]}_b{beat.index:02d}",
                        output_dir=vis_dir,
                    )
                    scene_images[beat.index] = res_img.output_path

                    # Optional animated opening hook via Wan 2.2 ONLY when explicitly triggered
                    if beat.kind == "hero_video" and beat.index == 1:
                        v_assets = orch.settings.detect_local_video_assets()
                        use_14b = bool(v_assets.get("a14b_i2v_available"))
                        use_5b = bool(v_assets.get("available"))
                        if use_14b or use_5b:
                            hw_w, hw_h = (544, 960) if is_portrait else (960, 544)
                            v_plan = PromptPlan(
                                modality="video",
                                mode="video",
                                video_mode="i2v",
                                profile_id="video_wan22",
                                image_engine=scene_engine,
                                video_engine="wan22_a14b_cine" if use_14b else "wan22_ti2v_5b",
                                checkpoint_name=(
                                    orch.settings.wan_a14b_i2v_high if use_14b else orch.settings.wan_video_unet
                                ),
                                positive_prompt=(
                                    f"Smooth cinematic opening motion: {beat.visual_prompt_en}. "
                                    "Natural real-time speed, gentle camera glide, clean frame with no text."
                                ),
                                negative_prompt="static frame, flickering, morphing, distorted face, text, watermark",
                                edit_instruction="Animate opening scene smoothly.",
                                assistant_reply="",
                                reasoning="Gancho inicial animado.",
                                params=GenerationParams(
                                    width=hw_w,
                                    height=hw_h,
                                    steps=4 if use_14b else 18,
                                    guidance=1.0 if use_14b else 3.8,
                                    seed=secrets.randbelow(9_007_199_254_740_990) + 1,
                                    sampler_name="euler" if use_14b else "uni_pc",
                                    scheduler="simple",
                                    frames=49,
                                    fps=16 if use_14b else 24,
                                    shift=5.0 if use_14b else 5.5,
                                ),
                                brain_provider=provider,
                                brain_model=model_id,
                            )
                            res_hero = await orch.image_engine.execute(
                                plan=v_plan,
                                generation_id=f"{gen_id[:8]}_hero01",
                                output_dir=vis_dir,
                                input_image_path=res_img.output_path,
                            )
                            hero_videos[beat.index] = res_hero.output_path

                await orch.vram.release_comfyui(free_memory=True)
                comfy_used = False

            await end_stage(
                st_vis,
                "series_visuals",
                f"{len(scene_images)} escenarios HD + {len(hero_videos)} gancho animado listos.",
                details={
                    "scene_engine": scene_engine,
                    "images_rendered": len(scene_images),
                    "hero_hooks": len(hero_videos),
                    "graphic_cards": sum(1 for b in plan.beats if b.kind == "graphic_card"),
                },
            )

            # ── Stage 4: Compose 1080p Ken Burns + 0-VRAM Graphic Cards + xfade Stitch (CPU) ──
            orch._check_cancelled(gen_id)
            st_comp = await begin_stage(
                "series_compose",
                f"Montando {len(plan.beats)} planos en {target_w}×{target_h} @ {fps}fps (Ken Burns + tarjetas + xfade)...",
            )
            clips_dir = series_tmp / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            first_backdrop = next(iter(scene_images.values()), None)
            beat_clips: list[Path] = []
            for idx_b, beat in enumerate(plan.beats):
                orch._check_cancelled(gen_id)
                dur_b = beat_durations[idx_b]
                clip_out = clips_dir / f"beat_{beat.index:02d}.mp4"
                if beat.index in hero_videos:
                    await asyncio.to_thread(
                        normalize_clip_for_series,
                        video_path=hero_videos[beat.index],
                        output_path=clip_out,
                        width=target_w,
                        height=target_h,
                        fps=fps,
                        target_duration_s=dur_b,
                    )
                elif beat.kind == "graphic_card" or beat.index not in scene_images:
                    await asyncio.to_thread(
                        render_graphic_card_clip,
                        output_path=clip_out,
                        series_title=plan.series_title_es,
                        card_title=beat.title_es or f"Paso {beat.index}",
                        bullets=beat.bullets_es or [beat.narration_es[:68]],
                        duration_s=dur_b,
                        width=target_w,
                        height=target_h,
                        fps=fps,
                        backdrop_image=first_backdrop,
                    )
                else:
                    ov_png: Path | None = None
                    if beat.title_es:
                        ov_png = await asyncio.to_thread(
                            render_lower_third_png,
                            title=beat.title_es,
                            badge=f"{beat.index:02d} / {len(plan.beats):02d}",
                            width=target_w,
                            height=target_h,
                            output_path=clips_dir / f"ov_{beat.index:02d}.png",
                        )
                    await asyncio.to_thread(
                        render_ken_burns_clip,
                        image_path=scene_images[beat.index],
                        output_path=clip_out,
                        duration_s=dur_b,
                        width=target_w,
                        height=target_h,
                        fps=fps,
                        motion=beat.camera_motion,
                        overlay_png=ov_png,
                    )
                beat_clips.append(clip_out)

            stitched_mp4 = series_tmp / "stitched_silent.mp4"
            stitched_mp4, beat_windows = await asyncio.to_thread(
                stitch_clips_with_transitions,
                clip_paths=beat_clips,
                output_path=stitched_mp4,
                transition_s=xfade_s,
                transition_kind="fade",
                fps=fps,
            )
            total_video_s = beat_windows[-1][1] if beat_windows else sum(beat_durations)
            await end_stage(
                st_comp,
                "series_compose",
                f"Montaje 1080p listo ({len(beat_clips)} planos · {total_video_s:.1f}s @ {fps}fps).",
                details={"beat_windows": beat_windows, "total_duration_s": round(total_video_s, 2)},
            )

            # ── Stage 5: Optional Music Bed + Synchronized -14 LUFS Broadcast Mix ──
            music_path: Path | None = None
            if plan.wants_music and orch.music_client.detect_capabilities().get("available"):
                orch._check_cancelled(gen_id)
                st_mus = await begin_stage(
                    "audio_music",
                    "Componiendo cama musical instrumental estéreo (MusicGen)...",
                )
                cand_music = series_tmp / "score.wav"
                mus_res = await orch.music_client.generate_soundtrack(
                    prompt=plan.music_prompt_en,
                    duration_s=min(15.0, max(8.0, total_video_s)),
                    output_path=cand_music,
                    seed=secrets.randbelow(2_147_483_000) + 1,
                )
                if mus_res.get("generated") and cand_music.exists() and cand_music.stat().st_size > 44:
                    music_path = cand_music
                    await end_stage(
                        st_mus,
                        "audio_music",
                        "Cama musical lista para bucle continuo bajo la narración.",
                        details={"music_prompt": plan.music_prompt_en},
                    )
                else:
                    await end_stage(st_mus, "audio_music", "Música omitida.", status="skipped")

            aligned_lines: list[SynthesizedLine] = []
            narration_segments: list[tuple[float, float, str]] = []
            for idx_b, beat in enumerate(plan.beats):
                win_start, win_end = beat_windows[idx_b] if idx_b < len(beat_windows) else (0.0, 3.0)
                voice_start = round(win_start + (0.15 if idx_b == 0 else 0.25), 3)
                ln = synth_by_idx.get(idx_b)
                if ln is not None:
                    aligned_lines.append(ln.model_copy(update={"start_s": voice_start}))
                    narration_segments.append(
                        (voice_start, round(voice_start + ln.duration_s, 3), beat.narration_es)
                    )
                else:
                    narration_segments.append((voice_start, max(voice_start + 1.0, win_end - 0.25), beat.narration_es))

            work_mp4 = stitched_mp4
            if aligned_lines or music_path is not None:
                orch._check_cancelled(gen_id)
                st_mix = await begin_stage(
                    "audio_mix",
                    "Mezclando narración sincronizada + música con ducking a -14 LUFS...",
                )
                mixed_mp4 = series_tmp / "mixed_audio.mp4"
                await asyncio.to_thread(
                    mix_audio_into_video,
                    video_path=stitched_mp4,
                    dialogue_lines=aligned_lines or None,
                    music_path=music_path,
                    output_path=mixed_mp4,
                    target_lufs=-14.0,
                )
                work_mp4 = mixed_mp4
                await end_stage(
                    st_mix,
                    "audio_mix",
                    f"Audio maestro mezclado a -14 LUFS ({len(aligned_lines)} locuciones sincronizadas).",
                    details={"has_dialogue": bool(aligned_lines), "has_music": music_path is not None},
                )

            # ── Stage 6: Dynamic Word-by-Word Social Subtitles (CPU, 0 MB VRAM) ──
            subtitles_burned = False
            subtitle_words = 0
            if plan.wants_subtitles and narration_segments:
                orch._check_cancelled(gen_id)
                st_sub = await begin_stage(
                    "series_subtitles",
                    "Generando subtítulos dinámicos palabra por palabra (CPU · 0 VRAM)...",
                )
                word_cues = []
                if aligned_lines:
                    word_cues = await transcribe_word_timings_offline(
                        video_path=work_mp4,
                        runtime_python=orch.settings.comfyui_python,
                        language="es",
                    )
                if not word_cues:
                    word_cues = build_word_cues_from_segments(narration_segments)
                if word_cues:
                    sub_mp4 = series_tmp / "subtitled.mp4"
                    sub_res = await asyncio.to_thread(
                        burn_karaoke_subtitles_into_video,
                        video_path=work_mp4,
                        output_path=sub_mp4,
                        word_cues=word_cues,
                        width=target_w,
                        height=target_h,
                    )
                    if sub_res.get("burned"):
                        work_mp4 = sub_mp4
                        subtitles_burned = True
                        subtitle_words = int(sub_res.get("word_count") or 0)
                await end_stage(
                    st_sub,
                    "series_subtitles",
                    f"Subtítulos dinámicos incrustados ({subtitle_words} palabras).",
                    status="completed" if subtitles_burned else "skipped",
                    details={"burned": subtitles_burned, "word_count": subtitle_words},
                )

            await asyncio.to_thread(shutil.copy2, work_mp4, final_mp4)
            meta = await asyncio.to_thread(probe_video_metadata, final_mp4)
            final_w = int(meta.get("width") or target_w)
            final_h = int(meta.get("height") or target_h)
            final_fps = int(meta.get("fps") or fps)
            final_dur_ms = int(meta.get("duration_ms") or round(total_video_s * 1000))
            final_frames = int(meta.get("frame_count") or round((final_dur_ms / 1000.0) * final_fps))
            size_bytes = final_mp4.stat().st_size
            with final_mp4.open("rb") as fh:
                sha256 = hashlib.file_digest(fh, "sha256").hexdigest()

            output_asset = orch.repo.create_asset(
                chat_id=chat_id,
                role="output",
                asset_type="video",
                file_path=f"outputs/{final_mp4.name}",
                original_filename=final_mp4.name,
                mime_type="video/mp4",
                width=final_w,
                height=final_h,
                duration_ms=final_dur_ms,
                size_bytes=size_bytes,
                sha256=sha256,
            )

            final_params: dict[str, Any] = {
                "width": final_w,
                "height": final_h,
                "fps": final_fps,
                "frames": final_frames,
                "duration_s": round(final_dur_ms / 1000.0, 2),
                "modality": "video",
                "hybrid_series": True,
                "format_kind": series_intent.format_kind,
                "series_title": plan.series_title_es,
                "beat_count": len(plan.beats),
                "scene_engine": scene_engine,
                "audio_has_dialogue": bool(aligned_lines),
                "audio_has_music": music_path is not None,
                "audio_dialogue_lines": [
                    {
                        "speaker_id": "narrador",
                        "text": txt,
                        "start_s": st,
                        "end_s": en,
                        "on_camera": False,
                    }
                    for st, en, txt in narration_segments
                ],
                "subtitles_burned": subtitles_burned,
                "subtitles_style": "dynamic_karaoke" if subtitles_burned else None,
                "auto_routed": True,
                "auto_route_reason": series_intent.reason,
                "scene_context": plan.visual_style_en,
            }

            if publishing.targets(user_prompt, video=True, size=(final_w, final_h)):
                await orch._publish(gen_id, user_prompt, output_asset, final_params, progress_callback)

            assistant_msg = orch.repo.add_message(
                chat_id=chat_id,
                role="assistant",
                content=(
                    f"{plan.assistant_reply_es} "
                    f"({len(plan.beats)} bloques · {final_dur_ms / 1000.0:.1f}s @ {final_fps} fps · {final_w}×{final_h})."
                ),
            )
            total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
            orch.repo.update_generation(
                gen_id,
                status="completed",
                assistant_message_id=assistant_msg["id"],
                output_asset_id=output_asset["id"],
                positive_prompt=" | ".join(b.visual_prompt_en[:90] for b in plan.beats),
                negative_prompt="text, watermark, blurry",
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
            shutil.rmtree(series_tmp, ignore_errors=True)
