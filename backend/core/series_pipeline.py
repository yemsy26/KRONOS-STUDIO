"""Audio-First hybrid episode pipeline for social series, educational videos, and tutorials.

Execution order (strictly mutually exclusive VRAM ownership, 5x-10x faster than full Wan 2.2):
  1. `series_plan`      (LLM/VLM -> unload)         : Multi-topic beat script + Series Bible lookup
  2. `audio_tts`        (F5-TTS -> exit subprocess) : Spanish narration first -> exact beat timings
  3. `series_visuals`   (Z-Image batch -> free)     : All B-roll scenes + presenter portrait (if new)
  3.5 `audio_lipsync`   (1-pass MuseTalk+GFPGAN)    : Optional talking presenter over cached 4s loop
  4. `series_compose`   (CPU FFmpeg/Pillow, 0 VRAM) : Full-screen presenter + PiP + Ken Burns + cards + xfade
  5. `audio_music/mix`  (MusicGen opt + FFmpeg)     : Sync narration at exact beat starts + -14 LUFS bed
  6. `series_subtitles` (CPU faster-whisper + ASS)  : Word-by-word dynamic Reels/YouTube karaoke captions
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import re
import secrets
import shutil
import time
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from backend.audio_engine import (
    AudioScript,
    DialogueLine,
    VoiceCharacter,
    build_editorial_sfx_track_wav,
    build_speech_track_wav,
    mix_audio_into_video,
)
from backend.audio_engine.tts_client import SynthesizedLine
from backend.audio_engine.voice_studio import (
    prepare_voice_sample_wav,
    sanitize_spanish_dialogue_for_f5,
    verify_tts_lines_intelligibility_offline,
)
from backend.core.output_organizer import build_organized_output_path, to_relative_data_path
from backend.db.creator_personas import build_creator_voice_description
from backend.db.series_bible import SeriesEntity, slugify_entity_name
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
    render_series_thumbnail,
)
from backend.image_engine.presenter_engine import (
    PipCorner,
    _prepare_presenter_studio_frame,
    compose_pip_overlay,
    create_presenter_studio_loop,
    loop_video_to_duration,
    slice_video_segment,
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


_ES_UNITS = (
    "cero", "uno", "dos", "tres", "cuatro", "cinco", "seis", "siete", "ocho", "nueve",
    "diez", "once", "doce", "trece", "catorce", "quince", "dieciséis", "diecisiete",
    "dieciocho", "diecinueve", "veinte", "veintiuno", "veintidós", "veintitrés",
    "veinticuatro", "veinticinco", "veintiséis", "veintisiete", "veintiocho", "veintinueve",
)
_ES_TENS = {
    30: "treinta", 40: "cuarenta", 50: "cincuenta", 60: "sesenta",
    70: "setenta", 80: "ochenta", 90: "noventa",
}


def _int_to_spanish_words(n: int) -> str:
    if 0 <= n < len(_ES_UNITS):
        return _ES_UNITS[n]
    if n == 100:
        return "cien"
    if 30 <= n < 100:
        t, u = (n // 10) * 10, n % 10
        return _ES_TENS[t] if u == 0 else f"{_ES_TENS[t]} y {_ES_UNITS[u]}"
    return str(n)


def normalize_spanish_text_for_tts(text: str) -> str:
    """Spell out symbols/percentages/small integers so F5-TTS & Whisper ASR align with 0 drops."""
    out = (text or "").strip()
    out = re.sub(r"(\d+)\s*%", lambda m: f"{_int_to_spanish_words(int(m.group(1)))} por ciento", out)
    out = re.sub(r"(\d+)\s*[×x](?=\s|$|[.,!?;:])", lambda m: f"{_int_to_spanish_words(int(m.group(1)))} veces", out, flags=re.IGNORECASE)
    out = re.sub(r"\b(\d{1,3})\b", lambda m: _int_to_spanish_words(int(m.group(1))) if int(m.group(1)) <= 100 else m.group(1), out)
    out = out.replace("→", " a ").replace("->", " a ").replace("€", " euros").replace("$", " dólares")
    out = re.sub(r"[¡¿]", "", out)
    out = re.sub(r"\s+", " ", out).strip()
    return out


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
    input_asset_id: str | None = None,
    input_image_path: Path | None = None,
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
        input_asset_id=input_asset_id,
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
        input_asset_id=input_asset_id,
        params={
            "hybrid_series": True,
            "format_kind": series_intent.format_kind,
            "aspect_ratio": series_intent.aspect_ratio,
            "wants_presenter": series_intent.wants_presenter,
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
        final_mp4, final_rel_path = build_organized_output_path(
            data_dir=orch.settings.data_path,
            category="series_tutoriales",
            title_or_prompt=user_prompt,
            gen_id=gen_id,
            ext=".mp4",
        )
        comfy_used = False

        try:
            # ── Lookup persistent Series Bible entities & prior season/niche episodes before planning ──
            saved_char, saved_set = orch.series_bible.find_matching_entities(
                user_prompt,
                presenter_name_hint=series_intent.presenter_name,
                set_name_hint=series_intent.set_name,
            )
            prior_episodes = (
                orch.series_bible.find_series_for_continuation(user_prompt, chat_id=chat_id)
                if series_intent.is_season_continuation
                else []
            )
            # Niche Channel Showrunner: automatically load all past episodes hosted by this creator persona
            # so "tutorial/TikTok de hoy de <personaje>" never repeats topics!
            if (
                not prior_episodes
                and saved_char is not None
                and (saved_char.niche_es or saved_char.persona_archetype)
            ):
                prior_episodes = orch.series_bible.list_episodes_by_presenter(saved_char.slug)
            effective_intent = series_intent
            if saved_char is not None:
                char_updates: dict[str, Any] = {}
                if not series_intent.wants_presenter:
                    char_updates["wants_presenter"] = True
                    char_updates["presenter_name"] = saved_char.name
                    if series_intent.include_hero_hook:
                        char_updates["include_hero_hook"] = False
                if (
                    not series_intent.explicit_aspect_requested
                    and saved_char.platform_target.lower() in ("tiktok", "reels")
                    and (saved_char.niche_es or saved_char.persona_archetype)
                ):
                    char_updates["aspect_ratio"] = "9:16"
                if char_updates:
                    effective_intent = effective_intent.model_copy(update=char_updates)
            if prior_episodes:
                last_ep = prior_episodes[-1]
                if saved_char is None and last_ep.presenter_slug:
                    saved_char = orch.series_bible.get_by_slug(last_ep.presenter_slug)
                if saved_set is None and last_ep.set_slug:
                    saved_set = orch.series_bible.get_by_slug(last_ep.set_slug)
                inherited_updates: dict[str, Any] = {}
                if not series_intent.explicit_aspect_requested:
                    inherited_updates["aspect_ratio"] = last_ep.aspect_ratio
                if saved_char is not None and not effective_intent.wants_presenter:
                    inherited_updates["wants_presenter"] = True
                    inherited_updates["presenter_name"] = saved_char.name
                if inherited_updates:
                    effective_intent = effective_intent.model_copy(update=inherited_updates)

            # ── Stage 1: Plan multi-topic episode script & visual scenes (LLM -> unload) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "series_plan",
                f"Diseñando guion y {effective_intent.beat_count} escenas ({effective_intent.reason})...",
            )
            seen_cands: set[tuple[str, str]] = set()
            raw_cands: list[tuple[Literal["lmstudio", "ollama"], str]] = []
            for pair in [(provider, model_id), *brain_failover_chain]:
                if pair[1] and pair not in seen_cands:
                    seen_cands.add(pair)
                    raw_cands.append(pair)

            def _series_brain_rank(pair: tuple[str, str]) -> tuple[int, int]:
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
                return (4, 0)

            candidates = sorted(raw_cands, key=_series_brain_rank)
            provider, model_id = candidates[0]
            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)
            plan: SeriesPlan | None = None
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
                        intent=effective_intent,
                        context_length=orch.settings.lmstudio_context_length,
                        translation_bridge=orch.translator.translation_bridge,
                        saved_character=saved_char,
                        saved_set=saved_set,
                        prior_episodes=prior_episodes,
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
                    "wants_presenter": plan.wants_presenter,
                    "presenter_name": plan.presenter_name,
                    "saved_character_matched": saved_char.slug if saved_char is not None else None,
                    "saved_set_matched": saved_set.slug if saved_set is not None else None,
                },
            )

            # ── Stage 2: Audio-First Spanish Narration (named reusable voice or cross-chat presenter voice) ──
            orch._check_cancelled(gen_id)
            presenter_slug = (
                saved_char.slug
                if saved_char is not None
                else (slugify_entity_name(plan.presenter_name) if plan.wants_presenter else "")
            )
            voice_scope_id = (
                f"series_{presenter_slug}"
                if (plan.wants_presenter and presenter_slug)
                else chat_id
            )
            explicit_named_voice = orch.series_bible.find_matching_voice(user_prompt)
            linked_entity_voice = (
                orch.series_bible.resolve_entity_linked_voice(saved_char)
                if saved_char is not None
                else None
            )
            active_named_voice = explicit_named_voice or linked_entity_voice
            named_voice_wav = (
                orch.series_bible.resolve_path(active_named_voice.wav_path)
                if active_named_voice is not None
                else None
            )
            if named_voice_wav is None or not named_voice_wav.exists():
                active_named_voice = None
                named_voice_wav = None

            if active_named_voice is not None:
                speaker_id = f"voice_{active_named_voice.slug}"
            elif (
                saved_char is not None
                and saved_char.voice_speaker_id
                and not saved_char.voice_speaker_id.startswith("voice:")
            ):
                speaker_id = saved_char.voice_speaker_id
            elif plan.wants_presenter and presenter_slug:
                speaker_id = f"presenter_{presenter_slug}"
            else:
                speaker_id = "narrador"

            if saved_char is not None and saved_char.voice_speaker_id.startswith("voice:"):
                persisted_voice_speaker_id = saved_char.voice_speaker_id
            elif (
                saved_char is None
                and explicit_named_voice is not None
                and active_named_voice is explicit_named_voice
            ):
                persisted_voice_speaker_id = f"voice:{explicit_named_voice.slug}"
            else:
                persisted_voice_speaker_id = (
                    saved_char.voice_speaker_id
                    if (saved_char is not None and saved_char.voice_speaker_id)
                    else (f"presenter_{presenter_slug}" if (plan.wants_presenter and presenter_slug) else "narrador")
                )

            st_tts = await begin_stage(
                "audio_tts",
                (
                    f"Grabando narración Audio-First con voz '{active_named_voice.name}' "
                    f"({len(plan.beats)} bloques con F5-TTS)..."
                    if active_named_voice is not None
                    else f"Grabando narración Audio-First ({len(plan.beats)} bloques con F5-TTS)..."
                ),
            )
            voice_desc = (
                saved_char.voice_description
                if (saved_char is not None and saved_char.voice_description)
                else (
                    build_creator_voice_description(
                        gender=plan.narrator_gender,
                        persona_archetype=saved_char.persona_archetype,
                    )
                    if (saved_char is not None and saved_char.persona_archetype)
                    else (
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
                )
            )
            narrator_cast = [
                VoiceCharacter(
                    speaker_id=speaker_id,
                    voice_description=voice_desc,
                    language="Spanish",
                )
            ]
            tts_caps = orch.tts_client.detect_capabilities()
            use_expressive_qwen = bool(tts_caps.get("qwen3_voiceclone_ready"))
            tts_lines_spec = [
                DialogueLine(
                    speaker_id=speaker_id,
                    text=sanitize_spanish_dialogue_for_f5(
                        normalize_spanish_text_for_tts(beat.narration_es),
                        preserve_expressive_punctuation=use_expressive_qwen,
                    )
                    or normalize_spanish_text_for_tts(beat.narration_es),
                    start_s=float(idx_b * 5.0),
                    emotion=beat.delivery,
                    on_camera=bool(plan.wants_presenter),
                )
                for idx_b, beat in enumerate(plan.beats)
            ]
            audio_script = AudioScript(
                foley_prompt="subtle clean studio room tone",
                dialogue_lines=tts_lines_spec,
                cast=narrator_cast,
                music_prompt=plan.music_prompt_en,
            )
            if active_named_voice is not None and named_voice_wav is not None:
                voice_refs = {
                    speaker_id: {
                        "ref_wav": str(named_voice_wav.resolve()),
                        "ref_text": active_named_voice.ref_text,
                    }
                }
            else:
                voice_refs = orch.voice_bank.resolve_references_for_script(
                    chat_id=voice_scope_id,
                    script=audio_script,
                    allow_single_fallback=True,
                )
            tts_dir = series_tmp / "tts"
            tts_dir.mkdir(parents=True, exist_ok=True)
            # Pre-calibrate brand-new Creator Persona voices on a grounded, neutral everyday Spanish sentence
            # (never on Beat 1's dramatic/apologetic hook!) so Qwen3-TTS generates a natural unacted human timbre
            # and persists it directly into `Biblia -> Voces` for consistent reuse & editing!
            if (
                not voice_refs
                and saved_char is not None
                and plan.wants_presenter
                and tts_caps.get("available")
            ):
                cal_sentence = (
                    "¡Oye, escucha un segundo! Hoy quiero contarte algo real que noté esta semana, "
                    "con calma, ¿y sabes qué?, de verdad te va a servir."
                )
                cal_dir = tts_dir / "voice_calibration"
                cal_dir.mkdir(parents=True, exist_ok=True)
                with contextlib.suppress(Exception):
                    cal_script = AudioScript(
                        foley_prompt="",
                        cast=narrator_cast,
                        dialogue_lines=[
                            DialogueLine(
                                speaker_id=speaker_id,
                                text=cal_sentence,
                                start_s=0.0,
                                on_camera=False,
                            )
                        ],
                        music_prompt="",
                    )
                    cal_out = await orch.tts_client.synthesize_script(
                        script=cal_script,
                        output_dir=cal_dir,
                        voice_references={},
                    )
                    if cal_out and cal_out[0].wav_path.exists() and cal_out[0].duration_s >= 1.2:
                        clean_ref = tts_dir / f"biblia_cal_{saved_char.slug}.wav"
                        prep = await asyncio.to_thread(
                            prepare_voice_sample_wav,
                            input_audio_path=cal_out[0].wav_path,
                            output_wav_path=clean_ref,
                        )
                        saved_v = orch.series_bible.upsert_voice(
                            name=saved_char.name,
                            source_kind="designed",
                            source_wav_path=clean_ref,
                            ref_text=cal_sentence,
                            voice_description=voice_desc,
                            gender=plan.narrator_gender,
                            duration_s=float(prep["duration_s"]),
                            sample_rate=int(prep["sample_rate"]),
                        )
                        saved_p = orch.series_bible.resolve_path(saved_v.wav_path)
                        if saved_p is not None and saved_p.exists():
                            voice_refs = {
                                speaker_id: {
                                    "ref_wav": str(saved_p.resolve()),
                                    "ref_text": saved_v.ref_text,
                                }
                            }
                            persisted_voice_speaker_id = f"voice:{saved_v.slug}"
                            active_named_voice = saved_v
                            with contextlib.suppress(ValueError):
                                orch.series_bible.assign_voice_to_entity(saved_char.slug, saved_v.slug)

            synthesized: list[SynthesizedLine] = []
            if orch.tts_client.detect_capabilities().get("available"):
                try:
                    try:
                        synthesized = await orch.tts_client.synthesize_script(
                            script=audio_script,
                            output_dir=tts_dir,
                            voice_references=voice_refs,
                            fast_batch_mode=True,
                            prefer_qwen_clone=True,
                        )
                    except TypeError:
                        synthesized = await orch.tts_client.synthesize_script(
                            script=audio_script,
                            output_dir=tts_dir,
                            voice_references=voice_refs,
                        )
                except RuntimeError:
                    # 3-tier resilient per-beat synthesis fallback: NEVER leave a beat silent or swap speaker voice!
                    synthesized = []
                    for idx_b, line_spec in enumerate(tts_lines_spec):
                        single_dir = tts_dir / f"beat_{idx_b:02d}"
                        single_dir.mkdir(parents=True, exist_ok=True)
                        clean_txt = line_spec.text
                        simple_txt = re.sub(r"[:;()\"']+", ",", clean_txt).replace(",", ".")
                        attempts: list[tuple[str, dict[str, dict[str, str]]]] = [
                            (clean_txt, voice_refs),
                            (simple_txt, voice_refs),
                        ]
                        if voice_refs and active_named_voice is None:
                            # Only drop refs for ad-hoc unnamed narrators; NEVER swap a named character's voice!
                            attempts.append((simple_txt, {}))
                        for attempt_idx, (cand_txt, cand_refs) in enumerate(attempts):
                            att_dir = single_dir / f"try_{attempt_idx}"
                            att_dir.mkdir(parents=True, exist_ok=True)
                            single_script = AudioScript(
                                foley_prompt=audio_script.foley_prompt,
                                dialogue_lines=[
                                    DialogueLine(
                                        speaker_id=line_spec.speaker_id,
                                        text=cand_txt,
                                        start_s=line_spec.start_s,
                                        emotion=line_spec.emotion,
                                        on_camera=bool(plan.wants_presenter),
                                    )
                                ],
                                cast=narrator_cast,
                                music_prompt=plan.music_prompt_en,
                            )
                            try:
                                try:
                                    one = await orch.tts_client.synthesize_script(
                                        script=single_script,
                                        output_dir=att_dir,
                                        voice_references=cand_refs,
                                        fast_batch_mode=True,
                                        prefer_qwen_clone=True,
                                    )
                                except TypeError:
                                    one = await orch.tts_client.synthesize_script(
                                        script=single_script,
                                        output_dir=att_dir,
                                        voice_references=cand_refs,
                                    )
                                if one:
                                    synthesized.append(one[0].model_copy(update={"index": idx_b}))
                                    if not voice_refs and one[0].engine == "qwen3_tts_voicedesign":
                                        prof = orch.voice_bank.register_voice(
                                            chat_id=voice_scope_id,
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
                                                chat_id=voice_scope_id,
                                                script=audio_script,
                                                allow_single_fallback=True,
                                            )
                                    break
                            except RuntimeError:
                                continue
                if synthesized:
                    first_qwen = next(
                        (ln for ln in synthesized if ln.engine == "qwen3_tts_voicedesign"),
                        None,
                    )
                    if first_qwen is not None:
                        orch.voice_bank.register_voice(
                            chat_id=voice_scope_id,
                            speaker_id=first_qwen.speaker_id,
                            source_wav=first_qwen.wav_path,
                            ref_text=first_qwen.text,
                            voice_description=voice_desc,
                            duration_s=first_qwen.duration_s,
                            sample_rate=first_qwen.sample_rate,
                            overwrite=False,
                        )

            synth_by_idx = {ln.index: ln for ln in synthesized}
            # ── Offline Whisper Audio Intelligibility QC (0.82) BEFORE Ditto TalkingHead lip-sync! ──
            audio_qc_report: dict[str, Any] = {
                "checked": False,
                "checked_lines": 0,
                "retried_lines": 0,
                "avg_similarity": None,
            }
            if synth_by_idx and orch.settings.comfyui_python.exists():
                qc_items = [
                    (orig_i, ln.wav_path, ln.text)
                    for orig_i, ln in sorted(synth_by_idx.items())
                    if ln.wav_path.exists() and len(ln.text.split()) >= 2
                ]
                if qc_items:
                    qc_res = await verify_tts_lines_intelligibility_offline(
                        items=qc_items,
                        runtime_python=orch.settings.comfyui_python,
                        language="es",
                        min_similarity=0.82,
                    )
                    if qc_res:
                        retried_ok = 0
                        for repair_pass in (1, 2):
                            failed_sorted = sorted(
                                [i for i, r in qc_res.items() if not r.get("passed")],
                                key=lambda idx_f: float(qc_res.get(idx_f, {}).get("similarity", 0.0)),
                            )[:12]
                            if not failed_sorted or not orch.tts_client.detect_capabilities().get("available"):
                                break
                            retry_dir = tts_dir / f"qc_retry_p{repair_pass}"
                            retry_dir.mkdir(parents=True, exist_ok=True)
                            retry_lines = [
                                DialogueLine(
                                    speaker_id=synth_by_idx[orig_i].speaker_id,
                                    text=synth_by_idx[orig_i].text.replace(". ", ", ").strip(),
                                    start_s=float(rk * 3.0),
                                    emotion=(
                                        plan.beats[orig_i].delivery
                                        if 0 <= orig_i < len(plan.beats)
                                        else "enfasis_claro"
                                    ),
                                    on_camera=bool(plan.wants_presenter),
                                )
                                for rk, orig_i in enumerate(failed_sorted)
                            ]
                            try:
                                try:
                                    retry_out = await orch.tts_client.synthesize_script(
                                        script=AudioScript(
                                            foley_prompt="",
                                            cast=narrator_cast,
                                            dialogue_lines=retry_lines,
                                            music_prompt="",
                                        ),
                                        output_dir=retry_dir,
                                        voice_references=voice_refs,
                                        fast_batch_mode=True,
                                        repair_attempt=repair_pass,
                                        prefer_qwen_clone=True,
                                    )
                                except TypeError:
                                    retry_out = await orch.tts_client.synthesize_script(
                                        script=AudioScript(
                                            foley_prompt="",
                                            cast=narrator_cast,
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
                                            synth_by_idx[orig_i] = r_ln.model_copy(update={"index": orig_i})
                                            if orig_i in retry_qc:
                                                qc_res[orig_i] = retry_qc[orig_i]
                                            retried_ok += 1
                            except RuntimeError:
                                break
                        sims = [float(r.get("similarity", 1.0)) for r in qc_res.values()]
                        audio_qc_report = {
                            "checked": True,
                            "checked_lines": len(qc_res),
                            "retried_lines": retried_ok,
                            "avg_similarity": round(sum(sims) / max(1, len(sims)), 3),
                        }

            xfade_s = 0.35
            beat_durations: list[float] = []
            for idx_b, beat in enumerate(plan.beats):
                ln = synth_by_idx.get(idx_b)
                if ln is not None and ln.duration_s > 0.25:
                    voice_dur = float(ln.duration_s)
                else:
                    words = max(4, len(beat.narration_es.split()))
                    voice_dur = max(2.6, words / 2.35)
                if beat.delivery == "gancho_agil":
                    pad_s = 0.44 if idx_b == 0 else 0.52
                elif beat.delivery in ("suave_confidencial", "calido_reflexivo"):
                    pad_s = 0.72 if idx_b == 0 else 0.80
                else:
                    pad_s = 0.55 if idx_b == 0 else 0.65
                beat_durations.append(round(max(2.6, voice_dur + pad_s), 3))

            # Precompute exact xfade windows matching stitch_clips_with_transitions so 1-pass lip-sync
            # slices align frame-for-frame with the final mixed speech track!
            planned_xf = min(xfade_s, min(beat_durations) * 0.30) if len(beat_durations) > 1 else 0.0
            planned_windows: list[tuple[float, float]] = []
            cur_end = 0.0
            for idx_b, dur_b in enumerate(beat_durations):
                if idx_b == 0:
                    w_start, w_end = 0.0, round(dur_b, 3)
                else:
                    w_start = round(max(0.05, cur_end - planned_xf), 3)
                    w_end = round(w_start + dur_b, 3)
                planned_windows.append((w_start, w_end))
                cur_end = w_end
            planned_total_s = planned_windows[-1][1] if planned_windows else sum(beat_durations)

            await end_stage(
                st_tts,
                "audio_tts",
                (
                    f"Locución lista con voz '{active_named_voice.name}' "
                    f"({len(synthesized)}/{len(plan.beats)} bloques · ~{planned_total_s:.1f}s totales)."
                    if active_named_voice is not None
                    else f"Locución lista ({len(synthesized)}/{len(plan.beats)} bloques · ~{planned_total_s:.1f}s totales)."
                ),
                status="completed" if synthesized else "skipped",
                details={
                    "synthesized_lines": len(synthesized),
                    "beat_durations_s": beat_durations,
                    "voice_scope_id": voice_scope_id,
                    "voice_reused": bool(voice_refs),
                    "voice_name": active_named_voice.name if active_named_voice is not None else None,
                    "voice_slug": active_named_voice.slug if active_named_voice is not None else None,
                },
            )

            # ── Stage 3: Render visual scenes + new presenter portrait in ONE warm ComfyUI batch ──
            orch._check_cancelled(gen_id)
            is_portrait = plan.aspect_ratio == "9:16"
            target_w, target_h = (1080, 1920) if is_portrait else (1920, 1080)
            img_w, img_h = (768, 1344) if is_portrait else (1280, 720)
            pres_w, pres_h = (720, 1280) if is_portrait else (1280, 720)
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

            # Check if presenter portrait already exists (attached photo OR Series Bible character)
            presenter_portrait_path: Path | None = None
            presenter_reused = False
            if plan.wants_presenter:
                if input_image_path is not None and input_image_path.exists():
                    presenter_portrait_path = input_image_path
                elif saved_char is not None:
                    resolved_ref = orch.series_bible.resolve_path(saved_char.reference_image_path)
                    if resolved_ref is not None and resolved_ref.exists():
                        presenter_portrait_path = resolved_ref
                        presenter_reused = True

            needs_new_presenter_portrait = bool(plan.wants_presenter and presenter_portrait_path is None)
            needs_comfy_beats = [b for b in plan.beats if b.kind in ("illustrated_motion", "hero_video")]
            scene_images: dict[int, Path] = {}
            hero_videos: dict[int, Path] = {}
            vis_dir = series_tmp / "visuals"
            vis_dir.mkdir(parents=True, exist_ok=True)

            total_comfy_imgs = len(needs_comfy_beats) + (1 if needs_new_presenter_portrait else 0)
            st_vis = await begin_stage(
                "series_visuals",
                (
                    f"Generando {total_comfy_imgs} visuales en lote ({scene_engine}"
                    f"{' · incluye retrato de presentador' if needs_new_presenter_portrait else ''})..."
                    if total_comfy_imgs > 0
                    else "Reutilizando presentador guardado en Biblia de Serie (0 renders extra)..."
                ),
            )
            if total_comfy_imgs > 0:
                await orch.vram.prepare_for_comfyui(enforce_thresholds=True)
                await orch.image_engine.ensure_running()
                comfy_used = True

                # 3a. Generate master presenter portrait ONCE if not already saved/attached
                if needs_new_presenter_portrait:
                    orch._check_cancelled(gen_id)
                    pres_plan = PromptPlan(
                        modality="image",
                        mode="t2i",
                        profile_id="realism",
                        image_engine=scene_engine,
                        checkpoint_name=scene_ckpt,
                        scene_context=plan.presenter_prompt_en[:240],
                        positive_prompt=plan.presenter_prompt_en,
                        negative_prompt=(
                            "open mouth, speaking, wide open lips, side profile, turned away, "
                            "microphone covering mouth, hands covering face, sunglasses, text, watermark, "
                            "blurry, distorted face, extra fingers"
                        ),
                        edit_instruction="",
                        assistant_reply="",
                        reasoning=f"Retrato maestro presentador: {plan.presenter_name}",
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
                    res_pres = await orch.image_engine.execute(
                        plan=pres_plan,
                        generation_id=f"{gen_id[:8]}_presenter",
                        output_dir=vis_dir,
                    )
                    presenter_portrait_path = res_pres.output_path

                # 3b. Generate B-roll scenes in the exact same warm ComfyUI session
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
                            "text, watermark, subtitles, captions, logo, picture-in-picture, inset box, "
                            "webcam overlay, split screen, corner portrait, cartoon icon, blurry, low quality, "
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

                    # Optional animated opening hook via Wan 2.2 ONLY when explicitly requested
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
                (
                    f"{len(scene_images)} escenarios HD"
                    f"{' + retrato presentador nuevo' if needs_new_presenter_portrait else (' + presentador reutilizado' if presenter_reused else '')}"
                    f" listos."
                ),
                details={
                    "scene_engine": scene_engine,
                    "images_rendered": len(scene_images) + (1 if needs_new_presenter_portrait else 0),
                    "presenter_portrait_generated": needs_new_presenter_portrait,
                    "presenter_reused": presenter_reused,
                    "hero_hooks": len(hero_videos),
                    "graphic_cards": sum(1 for b in plan.beats if b.kind == "graphic_card"),
                },
            )

            # ── Stage 3.5: Single-Pass Talking Avatar (Ditto 3D primary -> MuseTalk 1.5 fallback) ──
            presenter_master_mp4: Path | None = None
            presenter_loop_reused = False
            presenter_lipsynced = False
            presenter_avatar_engine = ""
            saved_char_entity: SeriesEntity | None = saved_char
            saved_set_entity: SeriesEntity | None = saved_set

            if plan.wants_presenter and presenter_portrait_path is not None and presenter_portrait_path.exists():
                orch._check_cancelled(gen_id)

                # Build ONE speech track aligned to Beat 1..N (starting at local t=0.0)
                pre_aligned_lines: list[SynthesizedLine] = []
                for idx_b in range(len(plan.beats)):
                    ln = synth_by_idx.get(idx_b)
                    if ln is not None:
                        v_start = round(planned_windows[idx_b][0] + (0.15 if idx_b == 0 else 0.25), 3)
                        pre_aligned_lines.append(ln.model_copy(update={"start_s": v_start, "on_camera": True}))

                ditto_ready = bool(orch.ditto_client.detect_capabilities().get("available"))
                lipsync_ready = bool(orch.lipsync_client.detect_capabilities().get("available"))

                # Priority 1: Ditto TalkingHead (full-head 3D nods, blinks, eyebrows, jaw & lips in ~1.6 GB VRAM!)
                if pre_aligned_lines and ditto_ready:
                    st_ls = await begin_stage(
                        "audio_lipsync",
                        f"Animando avatar 3D de '{plan.presenter_name or 'Presentador'}' en 1 pasada (Ditto · cabeza, parpadeo y labios)...",
                    )
                    try:
                        framed_host = series_tmp / "presenter_framed_studio.png"
                        await asyncio.to_thread(
                            _prepare_presenter_studio_frame,
                            presenter_portrait_path,
                            width=pres_w,
                            height=pres_h,
                            out_path=framed_host,
                        )
                        speech_wav = series_tmp / "presenter_speech_16k.wav"
                        sp_res = await asyncio.to_thread(
                            build_speech_track_wav,
                            dialogue_lines=pre_aligned_lines,
                            duration_s=planned_total_s,
                            output_path=speech_wav,
                            only_on_camera=False,
                        )
                        if sp_res.get("created") and speech_wav.exists():
                            ditto_master = series_tmp / "presenter_ditto_master.mp4"
                            # Speed-adaptive Ditto settings for long 1-3 min episodes:
                            # LivePortrait face decoder always runs at 512x512, so max_size=960
                            # + 25 steps cuts long-episode CPU blend time ~45% with zero face loss!
                            is_long_ep = planned_total_s > 32.0
                            ditto_max_size = 960 if is_long_ep else max(pres_w, pres_h)
                            ditto_steps = 25 if is_long_ep else 32
                            d_res = await orch.ditto_client.animate_portrait(
                                portrait_path=framed_host,
                                speech_wav_path=speech_wav,
                                output_path=ditto_master,
                                max_size=ditto_max_size,
                                sampling_timesteps=ditto_steps,
                            )
                            if (
                                d_res.get("animated")
                                and ditto_master.exists()
                                and ditto_master.stat().st_size > 1024
                            ):
                                presenter_master_mp4 = ditto_master
                                presenter_lipsynced = True
                                presenter_avatar_engine = "ditto_talkinghead"
                                presenter_loop_reused = presenter_reused
                        if presenter_lipsynced:
                            saved_char_entity = orch.series_bible.upsert_entity(
                                name=plan.presenter_name or "Presentador",
                                kind="character",
                                visual_prompt_en=plan.presenter_prompt_en,
                                source_image_path=(
                                    presenter_portrait_path
                                    if (
                                        saved_char is None
                                        or not saved_char.reference_image_path
                                        or input_image_path is not None
                                    )
                                    else None
                                ),
                                voice_speaker_id=persisted_voice_speaker_id,
                                voice_description=voice_desc,
                                gender=plan.narrator_gender,
                                chat_id=chat_id,
                            )
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                f"Avatar 3D Ditto de '{saved_char_entity.name}' listo en 1 pasada (cabeza, parpadeo y labios naturales).",
                                status="completed",
                                details={
                                    "synced": True,
                                    "engine": "ditto_talkinghead",
                                    "presenter_slug": saved_char_entity.slug,
                                    "portrait_reused": presenter_reused,
                                },
                            )
                        else:
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                "Ditto omitido; pasando a respaldo MuseTalk 1.5.",
                                status="skipped",
                            )
                    except MediaGenerationCancelledError:
                        raise
                    except Exception as exc:  # noqa: BLE001 - safe fallback to MuseTalk
                        await end_stage(
                            st_ls,
                            "audio_lipsync",
                            f"Ditto omitido ({exc}); usando respaldo MuseTalk 1.5.",
                            status="skipped",
                        )

                # Priority 2 (Fallback): Cached 4s studio loop + Single-Pass MuseTalk 1.5 + GFPGAN v1.4
                if presenter_master_mp4 is None:
                    base_loop_path: Path | None = None
                    persist_new_loop: Path | None = None

                    if saved_char is not None and input_image_path is None:
                        cached_loop = orch.series_bible.resolve_path(saved_char.presenter_loop_path)
                        if cached_loop is not None and cached_loop.exists():
                            loop_meta = await asyncio.to_thread(probe_video_metadata, cached_loop)
                            lw = int(loop_meta.get("width") or 0)
                            lh = int(loop_meta.get("height") or 0)
                            if lw > 0 and lh > 0 and (lh > lw) == is_portrait:
                                base_loop_path = cached_loop
                                presenter_loop_reused = True

                    if base_loop_path is None:
                        new_loop = series_tmp / "presenter_base_loop.mp4"
                        await asyncio.to_thread(
                            create_presenter_studio_loop,
                            portrait_path=presenter_portrait_path,
                            output_path=new_loop,
                            width=pres_w,
                            height=pres_h,
                            duration_s=4.0,
                            fps=fps,
                        )
                        base_loop_path = new_loop
                        if saved_char is None or not saved_char.presenter_loop_path or input_image_path is not None:
                            persist_new_loop = new_loop

                    saved_char_entity = orch.series_bible.upsert_entity(
                        name=plan.presenter_name or "Presentador",
                        kind="character",
                        visual_prompt_en=plan.presenter_prompt_en,
                        source_image_path=(
                            presenter_portrait_path
                            if (saved_char is None or not saved_char.reference_image_path or input_image_path is not None)
                            else None
                        ),
                        source_loop_path=persist_new_loop,
                        voice_speaker_id=persisted_voice_speaker_id,
                        voice_description=voice_desc,
                        gender=plan.narrator_gender,
                        chat_id=chat_id,
                    )

                    presenter_silent_master = series_tmp / "presenter_master_silent.mp4"
                    await asyncio.to_thread(
                        loop_video_to_duration,
                        loop_video=base_loop_path,
                        output_path=presenter_silent_master,
                        duration_s=planned_total_s,
                        width=pres_w,
                        height=pres_h,
                        fps=fps,
                    )
                    presenter_master_mp4 = presenter_silent_master

                    if pre_aligned_lines and lipsync_ready:
                        st_ls = await begin_stage(
                            "audio_lipsync",
                            f"Sincronizando labios de '{saved_char_entity.name}' en 1 pasada (MuseTalk 1.5 + GFPGAN v1.4)...",
                        )
                        try:
                            speech_wav = series_tmp / "presenter_speech_16k.wav"
                            sp_res = await asyncio.to_thread(
                                build_speech_track_wav,
                                dialogue_lines=pre_aligned_lines,
                                duration_s=planned_total_s,
                                output_path=speech_wav,
                                only_on_camera=False,
                            )
                            if sp_res.get("created") and speech_wav.exists():
                                synced_master = series_tmp / "presenter_synced_master.mp4"
                                ls_res = await orch.lipsync_client.sync_video(
                                    video_path=presenter_silent_master,
                                    speech_wav_path=speech_wav,
                                    output_path=synced_master,
                                    active_intervals=sp_res.get("active_intervals") or [],
                                    full_frame_upscale=False,
                                )
                                if (
                                    ls_res.get("synced")
                                    and synced_master.exists()
                                    and synced_master.stat().st_size > 1024
                                ):
                                    presenter_master_mp4 = synced_master
                                    presenter_lipsynced = True
                                    presenter_avatar_engine = "musetalk_v15"
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                (
                                    f"Lip-Sync del presentador '{saved_char_entity.name}' listo en 1 pasada "
                                    f"({'bucle reutilizado' if presenter_loop_reused else 'bucle nuevo'})."
                                    if presenter_lipsynced
                                    else "Lip-Sync omitido; usando bucle de estudio del presentador."
                                ),
                                status="completed" if presenter_lipsynced else "skipped",
                                details={
                                    "synced": presenter_lipsynced,
                                    "engine": "musetalk_v15",
                                    "presenter_slug": saved_char_entity.slug,
                                    "loop_reused": presenter_loop_reused,
                                },
                            )
                        except MediaGenerationCancelledError:
                            raise
                        except Exception as exc:  # noqa: BLE001 - safe degradation to studio loop
                            await end_stage(
                                st_ls,
                                "audio_lipsync",
                                f"Lip-Sync omitido de forma segura ({exc}); conservando bucle de estudio.",
                                status="skipped",
                            )

            # Persist named studio/set if explicitly named in prompt
            if plan.set_name and saved_set is None:
                ref_set_img = next(iter(scene_images.values()), presenter_portrait_path)
                saved_set_entity = orch.series_bible.upsert_entity(
                    name=plan.set_name,
                    kind="set",
                    visual_prompt_en=plan.set_prompt_en or plan.visual_style_en,
                    source_image_path=ref_set_img,
                    chat_id=chat_id,
                )

            # ── Render Automatic Cover / Thumbnail PNG BEFORE Compose so it can ALSO open the MP4! ──
            thumb_path: Path | None = None
            thumb_rel_path = ""
            if plan.wants_thumbnail or plan.wants_cover_intro:
                with contextlib.suppress(Exception):
                    cand_thumb, thumb_rel_path = build_organized_output_path(
                        data_dir=orch.settings.data_path,
                        category="series_tutoriales",
                        title_or_prompt=plan.series_title_es or user_prompt,
                        gen_id=gen_id,
                        ext=".png",
                        suffix="portada",
                    )
                    kicker_map = {
                        "tutorial": "TUTORIAL",
                        "mini_series": "MINI SERIE",
                        "social_explainer": "GUÍA RÁPIDA",
                        "educational": "EDUCATIVO",
                    }
                    hero_scene = next(iter(scene_images.values()), None)
                    cover_kicker = (
                        f"EPISODIO {plan.episode_number}"
                        if plan.episode_number >= 2
                        else kicker_map.get(effective_intent.format_kind, "KRONOS STUDIO")
                    )
                    await asyncio.to_thread(
                        render_series_thumbnail,
                        output_path=cand_thumb,
                        title_es=plan.series_title_es,
                        kicker_es=cover_kicker,
                        aspect_ratio=plan.aspect_ratio,
                        hero_image=hero_scene,
                        presenter_image=presenter_portrait_path,
                    )
                    if cand_thumb.exists() and cand_thumb.stat().st_size > 512:
                        thumb_path = cand_thumb

            # ── Stage 4: Compose 1080p Cover Intro + Presenter Full + PiP + Ken Burns + Cards + xfade ──
            orch._check_cancelled(gen_id)
            st_comp = await begin_stage(
                "series_compose",
                (
                    f"Montando portada + {len(plan.beats)} planos con presentador + PiP en {target_w}×{target_h} @ {fps}fps..."
                    if presenter_master_mp4 is not None
                    else f"Montando portada + {len(plan.beats)} planos en {target_w}×{target_h} @ {fps}fps..."
                ),
            )
            clips_dir = series_tmp / "clips"
            clips_dir.mkdir(parents=True, exist_ok=True)
            first_backdrop = next(iter(scene_images.values()), presenter_portrait_path)

            cover_intro_clip: Path | None = None
            cover_intro_included = False
            if plan.wants_cover_intro and thumb_path is not None and thumb_path.exists():
                with contextlib.suppress(Exception):
                    cand_intro = clips_dir / "beat_00_cover.mp4"
                    await asyncio.to_thread(
                        render_ken_burns_clip,
                        image_path=thumb_path,
                        output_path=cand_intro,
                        duration_s=1.20,
                        width=target_w,
                        height=target_h,
                        fps=fps,
                        motion="zoom_in",
                    )
                    if cand_intro.exists() and cand_intro.stat().st_size > 1024:
                        cover_intro_clip = cand_intro
                        cover_intro_included = True

            beat_clips: list[Path] = []
            for idx_b, beat in enumerate(plan.beats):
                orch._check_cancelled(gen_id)
                dur_b = beat_durations[idx_b]
                clip_out = clips_dir / f"beat_{beat.index:02d}.mp4"

                # Slice frame-locked presenter segment if this beat shows full-screen OR PiP presenter
                p_slice: Path | None = None
                if presenter_master_mp4 is not None and (
                    beat.kind == "presenter_full" or beat.show_pip_presenter
                ):
                    p_slice = clips_dir / f"pres_slice_{beat.index:02d}.mp4"
                    await asyncio.to_thread(
                        slice_video_segment,
                        video_path=presenter_master_mp4,
                        output_path=p_slice,
                        start_s=planned_windows[idx_b][0],
                        duration_s=dur_b,
                        fps=fps,
                    )

                if beat.kind == "presenter_full" and p_slice is not None:
                    await asyncio.to_thread(
                        normalize_clip_for_series,
                        video_path=p_slice,
                        output_path=clip_out,
                        width=target_w,
                        height=target_h,
                        fps=fps,
                        target_duration_s=dur_b,
                    )
                else:
                    needs_pip = bool(beat.show_pip_presenter and p_slice is not None)
                    base_target = clips_dir / f"base_{beat.index:02d}.mp4" if needs_pip else clip_out

                    if beat.index in hero_videos:
                        await asyncio.to_thread(
                            normalize_clip_for_series,
                            video_path=hero_videos[beat.index],
                            output_path=base_target,
                            width=target_w,
                            height=target_h,
                            fps=fps,
                            target_duration_s=dur_b,
                        )
                    elif beat.kind == "graphic_card" or beat.index not in scene_images:
                        fallback_bullet = beat.narration_es.strip()
                        if len(fallback_bullet) > 64:
                            fallback_bullet = fallback_bullet[:64].rsplit(" ", 1)[0].rstrip(",;:-")
                        await asyncio.to_thread(
                            render_graphic_card_clip,
                            output_path=base_target,
                            series_title=plan.series_title_es,
                            card_title=beat.title_es or f"Paso {beat.index}",
                            bullets=beat.bullets_es or [fallback_bullet],
                            duration_s=dur_b,
                            width=target_w,
                            height=target_h,
                            fps=fps,
                            backdrop_image=first_backdrop,
                            template=beat.card_template,
                            card_data=beat.card_data,
                            reserve_pip_right=bool(needs_pip and not is_portrait),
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
                            output_path=base_target,
                            duration_s=dur_b,
                            width=target_w,
                            height=target_h,
                            fps=fps,
                            motion=beat.camera_motion,
                            overlay_png=ov_png,
                        )

                    if needs_pip and p_slice is not None:
                        # Place PiP cleanly in top-right on landscape graphic cards so bullets stay unobstructed
                        pip_corner: PipCorner = (
                            "top_right"
                            if (beat.kind == "graphic_card" and not is_portrait)
                            else "bottom_right"
                        )
                        pip_ratio = 0.21 if (beat.kind == "graphic_card" and not is_portrait) else 0.27
                        await asyncio.to_thread(
                            compose_pip_overlay,
                            background_video=base_target,
                            pip_video=p_slice,
                            output_path=clip_out,
                            width=target_w,
                            height=target_h,
                            corner=pip_corner,
                            pip_width_ratio=pip_ratio,
                            fps=fps,
                        )
                beat_clips.append(clip_out)

            stitch_inputs = ([cover_intro_clip] if cover_intro_clip is not None else []) + beat_clips
            stitched_mp4 = series_tmp / "stitched_silent.mp4"
            stitched_mp4, all_windows = await asyncio.to_thread(
                stitch_clips_with_transitions,
                clip_paths=stitch_inputs,
                output_path=stitched_mp4,
                transition_s=xfade_s,
                transition_kind="fade",
                fps=fps,
            )
            beat_windows = all_windows[1:] if cover_intro_clip is not None else all_windows
            total_video_s = all_windows[-1][1] if all_windows else sum(beat_durations)
            await end_stage(
                st_comp,
                "series_compose",
                (
                    f"Montaje 1080p listo ({'portada + ' if cover_intro_included else ''}"
                    f"{len(beat_clips)} planos · {total_video_s:.1f}s @ {fps}fps)."
                ),
                details={
                    "beat_windows": beat_windows,
                    "cover_intro_included": cover_intro_included,
                    "total_duration_s": round(total_video_s, 2),
                },
            )

            # ── Stage 5: Optional Music Bed + 0-VRAM Editorial Micro-SFX + -14 LUFS Mix ──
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

            sfx_path: Path | None = None
            sfx_events_count = 0
            is_organic_creator_persona = bool(
                saved_char is not None and (saved_char.persona_archetype or saved_char.niche_es)
            )
            if plan.wants_sfx and all_windows and not is_organic_creator_persona:
                cand_sfx = series_tmp / "editorial_sfx.wav"
                sfx_kinds = (["cover_intro"] if cover_intro_clip is not None else []) + [
                    b.kind for b in plan.beats
                ]
                sfx_templates = (["bullets"] if cover_intro_clip is not None else []) + [
                    b.card_template for b in plan.beats
                ]
                sfx_res = await asyncio.to_thread(
                    build_editorial_sfx_track_wav,
                    duration_s=total_video_s,
                    beat_windows=all_windows,
                    beat_kinds=sfx_kinds,
                    beat_templates=sfx_templates,
                    output_path=cand_sfx,
                )
                if sfx_res.get("created") and cand_sfx.exists() and cand_sfx.stat().st_size > 44:
                    sfx_path = cand_sfx
                    sfx_events_count = int(sfx_res.get("event_count") or 0)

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
            if aligned_lines or music_path is not None or sfx_path is not None:
                orch._check_cancelled(gen_id)
                st_mix = await begin_stage(
                    "audio_mix",
                    "Mezclando narración + micro-SFX editoriales + música con ducking a -14 LUFS...",
                )
                mixed_mp4 = series_tmp / "mixed_audio.mp4"
                await asyncio.to_thread(
                    mix_audio_into_video,
                    video_path=stitched_mp4,
                    dialogue_lines=aligned_lines or None,
                    foley_path=sfx_path,
                    music_path=music_path,
                    output_path=mixed_mp4,
                    target_lufs=-14.0,
                )
                work_mp4 = mixed_mp4
                await end_stage(
                    st_mix,
                    "audio_mix",
                    (
                        f"Audio maestro mezclado a -14 LUFS ({len(aligned_lines)} locuciones"
                        f"{f' + {sfx_events_count} SFX' if sfx_path is not None else ''})."
                    ),
                    details={
                        "has_dialogue": bool(aligned_lines),
                        "has_sfx": sfx_path is not None,
                        "sfx_events": sfx_events_count,
                        "has_music": music_path is not None,
                    },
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
                file_path=final_rel_path,
                original_filename=final_mp4.name,
                mime_type="video/mp4",
                width=final_w,
                height=final_h,
                duration_ms=final_dur_ms,
                size_bytes=size_bytes,
                sha256=sha256,
            )

            # ── Register Automatic Cover / Thumbnail PNG asset alongside the episode ──
            thumbnail_asset: dict[str, Any] | None = None
            if plan.wants_thumbnail and thumb_path is not None and thumb_path.exists():
                with contextlib.suppress(Exception):
                    tw_px, th_px = (1080, 1920) if is_portrait else (1280, 720)
                    with thumb_path.open("rb") as tfh:
                        t_sha = hashlib.file_digest(tfh, "sha256").hexdigest()
                    thumbnail_asset = orch.repo.create_asset(
                        chat_id=chat_id,
                        role="output",
                        asset_type="image",
                        file_path=thumb_rel_path or to_relative_data_path(orch.settings.data_path, thumb_path),
                        original_filename=thumb_path.name,
                        mime_type="image/png",
                        width=tw_px,
                        height=th_px,
                        size_bytes=thumb_path.stat().st_size,
                        sha256=t_sha,
                    )

            # ── Persist episode record into Season Continuity memory (`series_episodes`) ──
            covered_pts = [
                f"{b.title_es}: {b.narration_es}" if b.title_es else b.narration_es
                for b in plan.beats
            ]
            recorded_ep = orch.series_bible.record_episode(
                series_title=(prior_episodes[0].series_title if prior_episodes else plan.series_title_es),
                series_slug=plan.series_slug,
                episode_number=plan.episode_number,
                episode_title=plan.series_title_es,
                topic_summary_es=plan.assistant_reply_es,
                covered_points=covered_pts,
                presenter_slug=saved_char_entity.slug if saved_char_entity else "",
                set_slug=saved_set_entity.slug if saved_set_entity else "",
                visual_style_en=plan.visual_style_en,
                aspect_ratio=plan.aspect_ratio,
                format_kind=effective_intent.format_kind,
                generation_id=gen_id,
                chat_id=chat_id,
            )

            final_params: dict[str, Any] = {
                "width": final_w,
                "height": final_h,
                "fps": final_fps,
                "frames": final_frames,
                "duration_s": round(final_dur_ms / 1000.0, 2),
                "modality": "video",
                "hybrid_series": True,
                "format_kind": effective_intent.format_kind,
                "series_title": plan.series_title_es,
                "series_slug": recorded_ep.series_slug,
                "episode_number": recorded_ep.episode_number,
                "season_continued": bool(prior_episodes),
                "beat_count": len(plan.beats),
                "card_templates": [b.card_template for b in plan.beats if b.kind == "graphic_card"],
                "cover_intro_included": cover_intro_included,
                "scene_engine": scene_engine,
                "presenter_mode": plan.wants_presenter,
                "presenter_name": saved_char_entity.name if saved_char_entity else plan.presenter_name,
                "presenter_slug": saved_char_entity.slug if saved_char_entity else "",
                "presenter_reused": presenter_reused,
                "presenter_loop_reused": presenter_loop_reused,
                "presenter_lipsynced": presenter_lipsynced,
                "presenter_avatar_engine": presenter_avatar_engine or None,
                "creator_persona": (
                    {
                        "archetype": saved_char_entity.persona_archetype,
                        "niche_es": saved_char_entity.niche_es,
                        "scenario_preset": saved_char_entity.scenario_preset,
                        "platform_target": saved_char_entity.platform_target,
                    }
                    if saved_char_entity is not None
                    and (saved_char_entity.persona_archetype or saved_char_entity.niche_es)
                    else None
                ),
                "audio_qc": audio_qc_report,
                "voice_name": active_named_voice.name if active_named_voice is not None else None,
                "voice_slug": active_named_voice.slug if active_named_voice is not None else None,
                "set_name": saved_set_entity.name if saved_set_entity else "",
                "audio_has_dialogue": bool(aligned_lines),
                "audio_has_sfx": sfx_path is not None,
                "audio_sfx_events": sfx_events_count,
                "audio_has_music": music_path is not None,
                "thumbnail_asset_id": thumbnail_asset["id"] if thumbnail_asset else None,
                "thumbnail_url": (
                    f"/api/assets/{thumbnail_asset['id']}/file" if thumbnail_asset else None
                ),
                "audio_dialogue_lines": [
                    {
                        "speaker_id": speaker_id,
                        "text": txt,
                        "start_s": st,
                        "end_s": en,
                        "on_camera": bool(plan.wants_presenter),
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

            presenter_note = ""
            if saved_char_entity is not None:
                status_tag = "reutilizado de la Biblia de Serie" if presenter_reused else "guardado en la Biblia de Serie"
                presenter_note = f" Presentador '{saved_char_entity.name}' ({status_tag})."

            ep_note = (
                f" Episodio {recorded_ep.episode_number} de '{recorded_ep.series_title}'."
                if recorded_ep.episode_number >= 2
                else ""
            )
            voice_note = (
                f" Voz '{active_named_voice.name}'."
                if active_named_voice is not None
                else ""
            )
            assistant_msg = orch.repo.add_message(
                chat_id=chat_id,
                role="assistant",
                content=(
                    f"{plan.assistant_reply_es}{ep_note}{presenter_note}{voice_note} "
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
