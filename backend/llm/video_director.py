"""Autonomous multi-shot video director: duration/beat detection + Scene Bible storyboard planner."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError
from backend.llm.prompt_translator import (
    VIDEO_UNSOLICITED_SLOWMO_RE,
    detect_video_slow_motion,
    extract_json_object,
    sanitize_visual_video_prompt,
    strip_spoken_dialogue_for_visuals,
    validate_english_visual_prompt,
)

MAX_DIRECTOR_SHOTS = 12
MIN_MULTI_SHOT_SECONDS = 7.0

_MINUTES_RE = re.compile(
    r"\b(?:(\d+(?:[.,]\d+)?)|un|uno|una|medio)\s*(?:minutos?|mins?\.?)\b",
    re.IGNORECASE,
)
_SECONDS_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*(?:segundos?|segs?\.?|seconds?|secs?\.?|s)\b",
    re.IGNORECASE,
)
_EXPLICIT_SHOTS_RE = re.compile(
    r"\b(\d{1,2})\s*(?:escenas?|tomas?|clips?|partes?|videos?\s+seguidos?|shots?)\b",
    re.IGNORECASE,
)
_MULTI_BEAT_SEQ_RE = re.compile(
    r"\b(?:primero|al\s+principio|empieza)\b.{3,120}\b(?:luego|despu[eé]s|entonces)\b",
    re.IGNORECASE,
)
_THIRD_BEAT_SEQ_RE = re.compile(
    r"\b(?:y\s+al\s+final|finalmente|termina|por\s+[uú]ltimo)\b",
    re.IGNORECASE,
)
_ANGLE_CHANGE_CUES = (
    "cambio de ángulo",
    "cambio de angulo",
    "varios ángulos",
    "varios angulos",
    "distintos ángulos",
    "distintos angulos",
    "plano y contraplano",
    "cinematográfico",
    "cinematografico",
    "película",
    "pelicula",
    "cortometraje",
    "historia",
    "secuencia",
)


class LongVideoIntent(BaseModel):
    """Detected multi-shot duration/structure request from natural user chat text."""

    is_multi_shot: bool = False
    target_duration_s: float = 0.0
    shot_count: int = 1
    recommended_frames_per_shot: int = 49
    allow_angle_cuts: bool = False
    reason: str = ""


class DirectorShot(BaseModel):
    """Single planned shot inside an autonomous multi-clip video storyboard."""

    index: int = Field(ge=1)
    continuity: Literal["continue", "angle_cut"] = "continue"
    action_es: str = Field(min_length=2)
    motion_prompt: str = Field(min_length=10)
    angle_keyframe_prompt: str = ""


class VideoStoryboard(BaseModel):
    """Structured Scene Bible + ordered Shot List produced by the local Director LLM/VLM."""

    scene_bible: str = Field(min_length=10)
    style_grade: str = ""
    assistant_reply: str = ""
    reasoning: str = ""
    shots: list[DirectorShot] = Field(min_length=2)


def detect_long_video_request(
    user_prompt: str,
    *,
    base_clip_duration_s: float = 3.1,
    has_input_image: bool = False,
) -> LongVideoIntent:
    """Detect when the user asks for a multi-clip / long-form video (e.g. 15s, 30s, 1 min, 3 scenes)."""
    text = (user_prompt or "").strip()
    if not text:
        return LongVideoIntent()
    low = text.lower()

    total_seconds = 0.0
    min_match = _MINUTES_RE.search(low)
    if min_match:
        raw_num = min_match.group(1)
        token = min_match.group(0).lower()
        if raw_num:
            total_seconds += float(raw_num.replace(",", ".")) * 60.0
        elif "medio" in token:
            total_seconds += 30.0
        else:
            total_seconds += 60.0

    sec_match = _SECONDS_RE.search(low)
    if sec_match:
        total_seconds += float(sec_match.group(1).replace(",", "."))

    explicit_shots_match = _EXPLICIT_SHOTS_RE.search(low)
    explicit_shots = int(explicit_shots_match.group(1)) if explicit_shots_match else 0

    has_multi_beat = bool(_MULTI_BEAT_SEQ_RE.search(low))
    has_third_beat = has_multi_beat and bool(_THIRD_BEAT_SEQ_RE.search(low))
    wants_angles = any(cue in low for cue in _ANGLE_CHANGE_CUES)

    if total_seconds >= MIN_MULTI_SHOT_SECONDS:
        # Use longer 81-frame (~5.06s) shots for >=28s targets so 60s fits cleanly into 12 shots
        if total_seconds >= 28.0:
            frames_per_shot = 81
            eff_clip_s = 5.06
        elif total_seconds >= 14.0:
            frames_per_shot = 65
            eff_clip_s = 4.06
        else:
            frames_per_shot = 49 if base_clip_duration_s <= 3.5 else 65
            eff_clip_s = 3.06 if frames_per_shot == 49 else 4.06
        shot_count = max(2, min(MAX_DIRECTOR_SHOTS, round(total_seconds / eff_clip_s)))
        allow_cuts = (shot_count >= 4 or wants_angles) and not (has_input_image and shot_count <= 2)
        return LongVideoIntent(
            is_multi_shot=True,
            target_duration_s=round(total_seconds, 1),
            shot_count=shot_count,
            recommended_frames_per_shot=frames_per_shot,
            allow_angle_cuts=allow_cuts,
            reason=f"Video largo ({round(total_seconds)}s → {shot_count} tomas de ~{eff_clip_s:.1f}s)",
        )

    if explicit_shots >= 2:
        shot_count = min(MAX_DIRECTOR_SHOTS, explicit_shots)
        frames_per_shot = 65 if shot_count >= 5 else 49
        eff_clip_s = 4.06 if frames_per_shot == 65 else max(3.06, base_clip_duration_s)
        return LongVideoIntent(
            is_multi_shot=True,
            target_duration_s=round(shot_count * eff_clip_s, 1),
            shot_count=shot_count,
            recommended_frames_per_shot=frames_per_shot,
            allow_angle_cuts=True,
            reason=f"Secuencia explícita de {shot_count} tomas",
        )

    if has_multi_beat:
        shot_count = 3 if has_third_beat else 2
        frames_per_shot = 49
        return LongVideoIntent(
            is_multi_shot=True,
            target_duration_s=round(shot_count * 3.1, 1),
            shot_count=shot_count,
            recommended_frames_per_shot=frames_per_shot,
            allow_angle_cuts=wants_angles,
            reason=f"Acción secuencial en {shot_count} tomas encadenadas",
        )

    return LongVideoIntent()


def _build_director_system_prompt(
    *,
    shot_count: int,
    clip_duration_s: float,
    has_input_image: bool,
    allow_angle_cuts: bool,
    wants_slow_motion: bool,
    source_scene_prompt: str | None = None,
) -> str:
    total_s = round(shot_count * clip_duration_s, 1)
    continuity_rule = (
        "- `continuity`: Shot 1 is always `\"continue\"`. For Shots 2..N, use `\"continue\"` to seamlessly "
        "extend motion from the previous shot's ending frame, OR use `\"angle_cut\"` occasionally (at most "
        "every 2-3 shots) to switch to a fresh cinematic camera angle inside the EXACT SAME location & outfit "
        "(when `\"angle_cut\"`, populate `angle_keyframe_prompt` starting with 'Keep the exact same character, "
        "face, outfit, lighting, and location completely consistent; show from <new camera angle> as ...').\n"
        if allow_angle_cuts
        else '- `continuity`: Set `"continue"` for ALL shots so every clip flows uninterruptedly from the prior frame.\n'
    )
    speed_rule = (
        "- Pacing: user explicitly requested slow-motion pacing; keep motion fluid and deliberate.\n"
        if wants_slow_motion
        else "- MANDATORY REAL-TIME SPEED: describe crisp, natural, real-time physical motion with authentic "
        "body weight, hair/cloth inertia, and natural timing — NEVER write 'slow-motion' or sluggish pacing.\n"
    )
    source_block = (
        f"\nLOCKED EXISTING SCENE CONTEXT (preserve this exact subject, outfit, and setting across ALL {shot_count} shots):\n"
        f"{source_scene_prompt[:550]}\n"
        if source_scene_prompt
        else ""
    )
    vision_note = (
        "- A starting reference image is attached. Anchor `scene_bible` strictly to its real visible subject, "
        "clothing, lighting, and environment.\n"
        if has_input_image
        else "- No reference image attached: design ONE vivid, cohesive, cinematic `scene_bible` that Shot 1's "
        "Master Keyframe and ALL subsequent shots will share identically.\n"
    )
    return (
        "You are the Autonomous Film Director inside KRONOS STUDIO.\n"
        f"Break the user's video request into a cohesive {shot_count}-shot storyboard "
        f"(~{clip_duration_s:.1f}s per shot, ~{total_s:.0f}s total) that maintains 100% consistent character "
        "identity, outfit, location, lighting, and color grade across EVERY shot.\n"
        f"{vision_note}"
        f"{continuity_rule}"
        f"{speed_rule}"
        "- Each shot's `motion_prompt` MUST be 30-65 words of 100% ENGLISH visual motion description for "
        "Wan 2.2 I2V: describe ONE clear continuous physical progression achievable inside "
        f"~{clip_duration_s:.1f}s, referencing consistent identity/setting from `scene_bible`.\n"
        "- NEVER put spoken dialogue quotes, subtitle lines, or narrator text inside `scene_bible` or `motion_prompt` "
        "(audio/speech is synthesized separately — quoting speech burns literal white subtitles onto frames).\n"
        "- LIP-SYNC CANVAS RULE: When the user includes on-camera spoken dialogue, NEVER describe the character "
        "'speaking', 'talking', 'mouthing words', or 'moving their lips' inside `motion_prompt` or `action_es`. "
        "Keep the character's mouth calmly closed and relaxed (depicting intense gaze, natural breathing, blinking, "
        "posture, hair, rain, and environment) — our dedicated MuseTalk 1.5 Lip-Sync engine animates the exact "
        "spoken syllables afterward so lips NEVER flap out of sync during silence.\n"
        "- For rain scenes, depict falling rain streaks in the air and wet glossy streets — NEVER describe "
        "'raindrops or water droplets clinging to face, skin, or body' (they freeze like plastic beads during video).\n"
        "- Never invent unrequested fire/flames, jump cuts inside a single shot, or random outfit/location swaps.\n"
        f"{source_block}\n"
        "Output ONLY ONE strictly valid JSON object with NO markdown fences:\n"
        '{"scene_bible":"<35-70 word English master character, outfit, location & lighting bible>",'
        '"style_grade":"<5-12 word English lighting/color grade anchor>",'
        '"assistant_reply":"<1 concise Spanish sentence announcing the multi-shot film>",'
        '"reasoning":"<1 short Spanish sentence on continuity & pacing>",'
        '"shots":[{"index":1,"continuity":"continue","action_es":"<short Spanish beat>",'
        '"motion_prompt":"<30-65 word English Wan 2.2 motion prompt>","angle_keyframe_prompt":""}]}'
    )


def _validate_and_normalize_storyboard(
    raw_obj: dict[str, Any],
    *,
    shot_count: int,
    allow_angle_cuts: bool,
    wants_slow_motion: bool,
    suppress_lip_flapping: bool = False,
) -> VideoStoryboard:
    bible = str(raw_obj.get("scene_bible") or "").strip()
    if len(bible) < 12 or validate_english_visual_prompt(bible) is not None:
        raise ValueError("Invalid or non-English `scene_bible` in storyboard JSON.")
    bible = sanitize_visual_video_prompt(bible, allow_text=False)
    style_grade = str(raw_obj.get("style_grade") or "").strip()[:120]
    assistant_reply = str(raw_obj.get("assistant_reply") or "").strip() or (
        f"Dirigiendo secuencia cinematográfica de {shot_count} tomas coherentes."
    )
    reasoning = str(raw_obj.get("reasoning") or "").strip() or (
        f"Storyboard continuo de {shot_count} tomas con biblia de escena bloqueada."
    )

    raw_shots = raw_obj.get("shots")
    if not isinstance(raw_shots, list) or len(raw_shots) < 2:
        raise ValueError("Storyboard JSON must contain a `shots` list with at least 2 shots.")

    normalized_shots: list[DirectorShot] = []
    for idx, item in enumerate(raw_shots[:shot_count], start=1):
        if not isinstance(item, dict):
            continue
        motion = str(item.get("motion_prompt") or "").strip()
        if len(motion) < 12 or validate_english_visual_prompt(motion) is not None:
            raise ValueError(f"Shot {idx} has missing or non-English `motion_prompt`.")
        if not wants_slow_motion:
            motion = VIDEO_UNSOLICITED_SLOWMO_RE.sub("at natural real-time speed", motion)
            motion = re.sub(r"\s{2,}", " ", motion).strip(" ,")
        motion = sanitize_visual_video_prompt(
            motion,
            allow_text=False,
            suppress_lip_flapping=suppress_lip_flapping,
        )

        raw_cont = str(item.get("continuity") or "continue").strip().lower()
        angle_kf = str(item.get("angle_keyframe_prompt") or "").strip()
        if idx == 1 or not allow_angle_cuts or raw_cont != "angle_cut" or len(angle_kf) < 12:
            continuity: Literal["continue", "angle_cut"] = "continue"
            angle_kf = ""
        else:
            continuity = "angle_cut"
            if validate_english_visual_prompt(angle_kf) is not None:
                continuity = "continue"
                angle_kf = ""

        action_es = str(item.get("action_es") or f"Toma {idx}").strip()[:140]
        normalized_shots.append(
            DirectorShot(
                index=idx,
                continuity=continuity,
                action_es=action_es,
                motion_prompt=motion,
                angle_keyframe_prompt=angle_kf,
            )
        )

    if len(normalized_shots) < 2:
        raise ValueError("Not enough valid shots parsed from storyboard JSON.")

    # Pad gracefully if the LLM stopped 1-2 shots short of requested shot_count
    while len(normalized_shots) < shot_count:
        next_idx = len(normalized_shots) + 1
        prev = normalized_shots[-1]
        normalized_shots.append(
            DirectorShot(
                index=next_idx,
                continuity="continue",
                action_es=f"Continuación natural ({next_idx}/{shot_count})",
                motion_prompt=(
                    f"Seamless real-time continuation of the action: {prev.motion_prompt}"
                )[:420],
                angle_keyframe_prompt="",
            )
        )

    return VideoStoryboard(
        scene_bible=bible[:600],
        style_grade=style_grade,
        assistant_reply=assistant_reply,
        reasoning=reasoning,
        shots=normalized_shots,
    )


async def plan_video_storyboard(
    *,
    client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    shot_count: int,
    clip_duration_s: float,
    input_image_path: Path | None = None,
    has_vision: bool = False,
    allow_angle_cuts: bool = False,
    source_scene_prompt: str | None = None,
    context_length: int | None = None,
) -> VideoStoryboard:
    """Ask the local LLM/VLM to direct a coherent multi-shot storyboard with a locked Scene Bible."""
    from backend.audio_engine.audio_director import detect_audio_intent

    wants_slow_motion = detect_video_slow_motion(user_prompt)
    suppress_lip_flapping = detect_audio_intent(user_prompt).wants_lipsync
    sys_prompt = _build_director_system_prompt(
        shot_count=shot_count,
        clip_duration_s=clip_duration_s,
        has_input_image=(input_image_path is not None and has_vision),
        allow_angle_cuts=allow_angle_cuts,
        wants_slow_motion=wants_slow_motion,
        source_scene_prompt=source_scene_prompt,
    )
    visual_user_prompt = strip_spoken_dialogue_for_visuals(user_prompt)
    user_msg = (
        f"Direct a {shot_count}-shot coherent video sequence (~{round(shot_count * clip_duration_s)}s total) "
        f"for this request:\n{visual_user_prompt}"
    )
    messages = [
        ChatMessageInput(role="system", content=sys_prompt),
        ChatMessageInput(
            role="user",
            content=user_msg,
            image_path=input_image_path if (input_image_path is not None and has_vision) else None,
        ),
    ]
    token_budget = max(1200, min(3200, 360 + shot_count * 220))
    resp = await client.chat(
        model_id=model_id,
        messages=messages,
        temperature=0.35,
        max_tokens=token_budget,
        context_length=context_length or 4096,
        json_mode=(client.provider == "ollama"),
    )
    try:
        return _validate_and_normalize_storyboard(
            extract_json_object(resp.content),
            shot_count=shot_count,
            allow_angle_cuts=allow_angle_cuts,
            wants_slow_motion=wants_slow_motion,
            suppress_lip_flapping=suppress_lip_flapping,
        )
    except (ValueError, LLMError) as first_err:
        repair_resp = await client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(
                    role="system",
                    content=(
                        "Return ONLY ONE strictly valid JSON object with keys: "
                        "scene_bible, style_grade, assistant_reply, reasoning, shots. "
                        f"`shots` MUST contain exactly {shot_count} objects with index, continuity, "
                        "action_es, motion_prompt (100% English, 30-60 words), angle_keyframe_prompt."
                    ),
                ),
                ChatMessageInput(
                    role="user",
                    content=(
                        f"Request: {user_prompt}\n"
                        f"Fix previous JSON error: {first_err}\n"
                        f"Previous snippet: {resp.content[:350]}"
                    ),
                    image_path=input_image_path if (input_image_path is not None and has_vision) else None,
                ),
            ],
            temperature=0.25,
            max_tokens=token_budget,
            context_length=context_length or 4096,
            json_mode=(client.provider == "ollama"),
        )
        return _validate_and_normalize_storyboard(
            extract_json_object(repair_resp.content),
            shot_count=shot_count,
            allow_angle_cuts=allow_angle_cuts,
            wants_slow_motion=wants_slow_motion,
            suppress_lip_flapping=suppress_lip_flapping,
        )
