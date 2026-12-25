"""Autonomous multi-shot video director: duration/beat detection + Scene Bible storyboard planner."""

from __future__ import annotations

import asyncio
import math
import re
import tempfile
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageOps
from pydantic import BaseModel, Field

from backend.llm.agent_guard import detect_llm_refusal
from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError
from backend.llm.prompt_translator import (
    VIDEO_UNSOLICITED_SLOWMO_RE,
    detect_video_slow_motion,
    extract_json_object,
    sanitize_visual_video_prompt,
    strip_spoken_dialogue_for_visuals,
    validate_english_visual_prompt,
)

STORYBOARD_BATCH_SIZE = 8
MIN_MULTI_SHOT_SECONDS = 7.0


def _shoulder_strip(image, boxes, subjects, output):
    with Image.open(image) as frame:
        w, h = frame.size
        centers = [(x + right) / 2 for x, _, right, _ in boxes]
        divider = round(sum(centers) / 2)
        strip = Image.new("RGB", (480 * len(boxes), 340), "black")
        for i, (x, y, right, bottom) in enumerate(boxes):
            width = right - x
            left = max(divider if i else 0, round(centers[i] - width * 1.7))
            top = round(bottom - 0.12 * (bottom - y))
            end = min(divider if i + 1 < len(boxes) else w, round(centers[i] + width * 1.7))
            base = min(h, round(bottom + 1.15 * (bottom - y)))
            if base - top < width * 0.5 or end <= left:
                return False
            tile = ImageOps.fit(frame.crop((left, top, end, base)), (470, 280))
            strip.paste(tile, (480 * i, 50))
            ImageDraw.Draw(strip).text((220 + 480*i, 4), subjects[i], fill="white", font_size=32)
        strip.save(output, quality=95)
        return True


def _scene_questions(scene: dict) -> str:
    place = scene.get("place")
    prompt = (
        "Inspect the full photo above, excluding borders and detail crops. Infer time from sky and "
        "ambient light on outdoor surfaces away from lamps. When sky is cropped, look at the unlit "
        "facade and shadows. Broad diffuse skylight suggests day even under clouds. Very dark exteriors "
        "with localized light falloff suggest night even beside a bright interior. Lamps and wet ground "
        "alone are inconclusive. If ambiguous use unknown. Return flat JSON only. "
        'Field "time": night, day, dawn, dusk or unknown. '
    )
    if place:
        prompt += (
            f'Field "place": match if visible features identify {place}, mismatch for a clearly '
            "different setting, unknown for ambiguous or obscured backgrounds. "
            "Check the requested indoor or outdoor viewpoint. "
        )
        if place.endswith("hotel entrance"):
            prompt += (
                'Include "hotel_marker" with the clearest visible clue: "luggage_cart", "reception", '
                '"hotel_sign", "covered_dropoff" or "none". A generic lit doorway or awning alone '
                'is unknown. A covered drop-off requires a vehicle lane AND a visible lobby. '
            )
    return prompt


def _scene_verdict(scene: dict, data: dict) -> dict:
    observed = str(data.get("time")).lower().strip()
    checks = {}
    if "time" in scene:
        checks["time"] = "unknown"
        if observed in ("day", "night", "dusk", "dawn"):
            checks["time"] = "match" if observed == scene["time"] else "mismatch"
            checks["observed_time"] = observed
    if "place" in scene:
        status = str(data.get("place")).lower().strip()
        checks["place"] = status if status in ("match", "mismatch") else "unknown"
        if scene["place"].endswith("hotel entrance"):
            marker = str(data.get("hotel_marker", "")).strip().lower()
            if marker in {"luggage_cart", "reception", "hotel_sign", "covered_dropoff"}:
                checks["hotel_marker"] = marker
            elif checks["place"] == "match":
                checks["place"] = "unknown"
    return checks


async def inspect_opening(client, model_id: str, image: Path, scene: dict, boxes: list) -> tuple[dict, dict]:
    """Use one local vision inference for the full scene and individual fabric crops."""
    subjects = ("left", "right") if len(boxes) == 2 else ("subject",)
    with tempfile.TemporaryDirectory() as work:
        strip = Path(work) / "shoulders.jpg"
        crops = boxes and _shoulder_strip(image, boxes, subjects, strip)
        if not crops and not scene:
            return {}, {}
        photo = image
        prompt = _scene_questions(scene) if scene else ""
        if crops:
            photo = strip
            if scene:
                with Image.open(image) as frame, Image.open(strip) as tiles:
                    frame.thumbnail((960, 660))
                    sheet = Image.new("RGB", (max(tiles.width, frame.width), frame.height + tiles.height))
                    sheet.paste(frame, ((sheet.width-frame.width)//2, 0))
                    sheet.paste(tiles, ((sheet.width-tiles.width)//2, frame.height))
                    photo = Path(work) / "scene.jpg"
                    sheet.save(photo, quality=95)
            prompt += (
                "Inspect each labeled shoulder crop independently. Ignore pavement, hair and skin. "
                "On each collar, lapel or shoulder look for small bright beads on the fabric itself, "
                "runoff or soaked patches. Any of these means wet, even on matte fabric. "
                "Dry requires clearly visible fabric with no water. Unknown if uncertain. "
                "Include one flat JSON field per crop (wet, dry or unknown): " + ", ".join(subjects)
            )
            fields = (["time"] if scene else []) + (["place"] if scene.get("place") else [])
            if scene.get("place", "").endswith("hotel entrance"):
                fields.append("hotel_marker")
            prompt += ". Always return all fields, even when uncertain: " + ", ".join([*fields, *subjects])
            if scene.get("place"):
                prompt += '. For "place" use only match, mismatch or unknown.'
        message = ChatMessageInput(role="user", image_path=photo, content=prompt)
        response = await client.chat(
            model_id=model_id, messages=[message], max_tokens=100,
            temperature=0.0, json_mode=client.provider == "ollama",
        )
    result = extract_json_object(response.content)

    def state(value):
        if isinstance(value, dict):
            choices = [s for s in ("wet", "dry", "unknown") if value.get(s) is True]
            value = choices[0] if len(choices) == 1 else value.get("status")
        label = str(value).strip().lower()
        return label if label in ("wet", "dry") else "unknown"

    wetness = {side: state(result.get(side)) for side in subjects} if crops else {}
    return _scene_verdict(scene, result), wetness


async def inspect_setting_strip(client, model_id: str, video: Path, scene: dict, temp_dir: Path) -> dict:
    """One local vision pass over three spaced frames after the GPU workers have finished."""
    from backend.image_engine.video_qc import build_video_filmstrip, extract_sample_frames

    with tempfile.TemporaryDirectory(dir=temp_dir) as work:
        frames = await asyncio.to_thread(extract_sample_frames, video, count=3, temp_dir=Path(work))
        if len(frames) != 3:
            return {"place": "unavailable"}
        strip = build_video_filmstrip(frames, Path(work) / "setting.jpg", panel_max_width=512)
        if not strip:
            return {"place": "unavailable"}
        prompt = (
            "Three frames in chronological order. Check the background across the whole strip. "
            + _scene_questions(scene)
            + ' Add "continuity": "same" if the architecture or landscape stays consistent, '
            '"changed" only if the physical location clearly changes, "unknown" if obscured. '
            'A camera turn, moving actor or tighter crop can show the same location. '
            'Use "place": "match", "mismatch" or "unknown".'
        )
        if scene.get("hotel_turn"):
            prompt += (' In the last panel, are BOTH people now turned away from the viewer, shoulders '
                       'and gaze directed at the visible hotel entrance? Add "turn": "both", "one", '
                       '"neither" or "unknown". Missing people or obscured doors mean unknown.')
        response = await client.chat(
            model_id=model_id, messages=[ChatMessageInput(role="user", image_path=strip, content=prompt)],
            temperature=0., max_tokens=100, json_mode=client.provider == "ollama",
        )
    data = extract_json_object(response.content)
    result = _scene_verdict(scene, data)
    continuity = str(data.get("continuity", "")).strip().lower()
    if scene.get("hotel_turn"):
        turn = str(data.get("turn", "")).strip().lower()
        result["turn"] = turn if turn in ("both", "one", "neither") else "unknown"
    result["continuity"] = continuity if continuity in ("same", "changed") else "unknown"
    return result


async def inspect_rain(client, model_id: str, image: Path, boxes: list) -> dict[str, str]:
    return (await inspect_opening(client, model_id, image, {}, boxes))[1]


_MINUTES_RE = re.compile(
    r"\b(?:(\d+(?:[.,]\d+)?)|un|uno|una|medio)\s*(?:minutos?|mins?\.?)\b",
    re.IGNORECASE,
)
_SECONDS_RE = re.compile(
    r"\b(\d+(?:[.,]\d+)?)\s*(?:segundos?|segs?\.?|seconds?|secs?\.?|s)\b",
    re.IGNORECASE,
)
_CLOCK_RE = re.compile(r"(?<![\d:])(\d{1,3}):([0-5]\d)(?![\d:])")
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
    recovered_shots: list[int] = Field(default_factory=list)


def detect_long_video_request(
    user_prompt: str,
    *,
    base_clip_duration_s: float = 3.1,
    has_input_image: bool = False,
    fps: int = 16,
    frame_budget: int | None = None,
) -> LongVideoIntent:
    """Detect when the user asks for a multi-clip / long-form video (e.g. 15s, 30s, 1 min, 3 scenes)."""
    text = (user_prompt or "").strip()
    if not text:
        return LongVideoIntent()
    low = re.sub(r'“[^”]*”|"[^"]*"|«[^»]*»', "", text.lower())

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
        if re.match(r"\s+y\s+medio\b", low[min_match.end():]):
            total_seconds += 30.0

    sec_match = _SECONDS_RE.search(low)
    if sec_match:
        total_seconds += float(sec_match.group(1).replace(",", "."))
    clock = _CLOCK_RE.search(low.replace("9:16", "    "))
    if not total_seconds and clock and not re.search(r"(?:formato|aspecto|ratio)\s*$", low[:clock.start()]):
        total_seconds = int(clock[1]) * 60 + int(clock[2])

    explicit_shots_match = _EXPLICIT_SHOTS_RE.search(low)
    explicit_shots = int(explicit_shots_match.group(1)) if explicit_shots_match else 0

    has_multi_beat = bool(_MULTI_BEAT_SEQ_RE.search(low))
    has_third_beat = has_multi_beat and bool(_THIRD_BEAT_SEQ_RE.search(low))
    wants_angles = any(cue in low for cue in _ANGLE_CHANGE_CUES)

    capacity = (max(17, min(121, frame_budget or 121)) - 1) / fps
    if total_seconds >= MIN_MULTI_SHOT_SECONDS or total_seconds > capacity:
        if total_seconds >= 28.0:
            frames_per_shot = 81
            eff_clip_s = 5.06
        elif total_seconds >= 14.0:
            frames_per_shot = 65
            eff_clip_s = 4.06
        else:
            frames_per_shot = 49 if base_clip_duration_s <= 3.5 else 65
            eff_clip_s = 3.06 if frames_per_shot == 49 else 4.06
        shot_count = max(
            2, math.ceil(total_seconds / min(5, capacity)),
            explicit_shots or round(total_seconds / min(5.0, eff_clip_s)),
        )
        eff_clip_s = total_seconds / shot_count
        allow_cuts = (shot_count >= 4 or wants_angles) and not (has_input_image and shot_count <= 2)
        return LongVideoIntent(
            is_multi_shot=True,
            target_duration_s=round(total_seconds, 3),
            shot_count=shot_count,
            recommended_frames_per_shot=frames_per_shot,
            allow_angle_cuts=allow_cuts,
            reason=f"Video largo ({round(total_seconds)}s → {shot_count} tomas de ~{eff_clip_s:.1f}s)",
        )

    if explicit_shots >= 2:
        shot_count = explicit_shots
        frames_per_shot = 65 if shot_count >= 5 else 49
        eff_clip_s = 4.06 if frames_per_shot == 65 else max(3.06, base_clip_duration_s)
        return LongVideoIntent(
            is_multi_shot=True,
            target_duration_s=total_seconds or round(shot_count * min(capacity, eff_clip_s), 1),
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
            target_duration_s=total_seconds or round(shot_count * min(capacity, 3.1), 1),
            shot_count=shot_count,
            recommended_frames_per_shot=frames_per_shot,
            allow_angle_cuts=wants_angles,
            reason=f"Acción secuencial en {shot_count} tomas encadenadas",
        )

    return LongVideoIntent(target_duration_s=total_seconds)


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
        "- For two visible characters, keep their screen positions stable. State who is on the left "
        "and right in motion_prompt and action_es so the sound director can assign each voice.\n"
        "- NEVER put spoken dialogue quotes, subtitle lines, or narrator text inside `scene_bible` or `motion_prompt` "
        "(audio/speech is synthesized separately — quoting speech burns literal white subtitles onto frames).\n"
        "- LIP-SYNC CANVAS RULE: When the user includes on-camera spoken dialogue, NEVER describe the character "
        "'speaking', 'talking', 'mouthing words', or 'moving their lips' inside `motion_prompt` or `action_es`. "
        "Keep the character's mouth calmly closed and relaxed (depicting intense gaze, natural breathing, blinking, "
        "posture, hair, rain, and environment) — our dedicated MuseTalk 1.5 Lip-Sync engine animates the exact "
        "spoken syllables afterward so lips NEVER flap out of sync during silence.\n"
        "- For rain scenes, maintain soaked darkened fabric, damp clumped hair, water running down "
        "sleeves and splashing on shoulders, wet streets and falling rain. NEVER describe "
        "'raindrops or water droplets clinging to face, skin, or body' (they freeze like plastic beads during video).\n"
        "- Never invent unrequested fire/flames, jump cuts inside a single shot, or random outfit/location swaps.\n"
        "- Preserve the requested time of day, visible landmarks and weather through the final beat. "
        "Show falling rain in motion throughout rainy scenes until shelter or a weather change.\n"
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


def _recover_storyboard(drafts, source, has_frame, dialogue, count, allow_cuts, slow):
    """Salvage valid beats by position. Only invent neutral motion for grounded shots."""
    def usable(value):
        return (isinstance(value, str) and len(value.strip()) >= 12
                and validate_english_visual_prompt(value) is None)

    bible = next((d["scene_bible"] for d in drafts if usable(d.get("scene_bible"))), source)
    if not usable(bible):
        if not has_frame:
            raise ValueError("No hay una escena válida ni una imagen de referencia para continuar.")
        bible = "Preserve the original subjects, wardrobe, lighting and location in the reference frame."
    beats = [
        ("Se establece el intercambio.", "A small breath and a focused gaze establish the exchange."),
        ("Reacción a lo anterior.", "The preceding gesture settles into an attentive reaction."),
        ("Respuesta al gesto anterior.", "A slight change of expression builds on the previous reaction."),
        ("Se resuelve el intercambio.", "A subtle nod resolves the exchange, holding the final gaze."),
    ]
    shots, recovered = [], []
    for i in range(count):
        options = [d["shots"][i] for d in drafts if isinstance(d.get("shots"), list)
                   and i < len(d["shots"]) and isinstance(d["shots"][i], dict)]
        valid = next((s for s in options if usable(s.get("motion_prompt"))), None)
        if valid:
            shots.append(valid)
            continue
        recovered.append(i + 1)
        action, motion = beats[0 if not i else 3 if i == count - 1 else 1 + (i - 1) % 2]
        if not dialogue:
            action = "Continúa la acción en el mismo entorno."
            motion = "Carry the existing movement forward smoothly with natural physical momentum."
        shots.append({
            "action_es": next((s["action_es"] for s in options if s.get("action_es")), action),
            "motion_prompt": f"Continue from the previous pose in the same framing. {motion} "
                             "Retain screen positions, direction of attention and lighting.",
        })
    board = _validate_and_normalize_storyboard(
        {"scene_bible": bible, "shots": shots}, shot_count=count, allow_angle_cuts=allow_cuts,
        wants_slow_motion=slow, suppress_lip_flapping=dialogue,
    )
    board.recovered_shots = recovered
    return board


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

    if shot_count > STORYBOARD_BATCH_SIZE:
        # Keep each JSON response inside the local model's context window.
        parts = math.ceil(shot_count / STORYBOARD_BATCH_SIZE)
        result: VideoStoryboard | None = None
        for part in range(parts):
            start = round(part * shot_count / parts)
            end = round((part + 1) * shot_count / parts)
            context = source_scene_prompt
            if result:
                context = f"{result.scene_bible[:390]}\nPrevious action: {result.shots[-1].action_es}"
            block = await plan_video_storyboard(
                client=client, model_id=model_id, shot_count=end - start,
                user_prompt=f"{user_prompt}\nPlan only shots {start+1}–{end} of {shot_count}. "
                            f"Part {part+1}/{parts}. Continue the story without restarting it.",
                clip_duration_s=clip_duration_s, input_image_path=input_image_path,
                has_vision=has_vision, allow_angle_cuts=allow_angle_cuts,
                source_scene_prompt=context, context_length=context_length,
            )
            if result is None:
                result = block
            else:
                result.recovered_shots.extend(start + n for n in block.recovered_shots)
                for shot in block.shots:
                    shot.index = len(result.shots) + 1
                    result.shots.append(shot)
        assert result is not None
        return result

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
    if suppress_lip_flapping:
        visual_user_prompt += (
            "\nKeep the exchange in one location. Each shot starts at the preceding final pose, "
            "retaining gaze direction, wardrobe and positions. Frame participants chest-up, "
            "faces sharp and unobstructed. For conversations, establish both actors from the start, "
            "keep left/right positions across angles, and describe in action_es who leads "
            "each beat and who reacts. Each reaction follows the preceding action. No unrelated cutaways. "
            "Keep both eyes and lip corners visible through each turn. Actors look just past the lens "
            "towards each other, heads nearly frontal. Save head turns for the silent ending. "
            "Use English role names only in motion_prompt. Only action_es may contain Spanish."
        )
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
    drafts = []

    def parse(content):
        draft = extract_json_object(content)
        drafts.append(draft)
        shots = draft.get("shots")
        if not isinstance(shots, list) or len(shots) < shot_count or not all(
            isinstance(s, dict) for s in shots[:shot_count]
        ):
            raise ValueError(f"Expected {shot_count} complete shots in chronological order.")
        return _validate_and_normalize_storyboard(
            draft,
            shot_count=shot_count,
            allow_angle_cuts=allow_angle_cuts,
            wants_slow_motion=wants_slow_motion,
            suppress_lip_flapping=suppress_lip_flapping,
        )

    try:
        return parse(resp.content)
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
                        f"Request: {visual_user_prompt}\n"
                        "Translate only visual descriptions to English. Never quote dialogue. "
                        "Preserve each action_es in Spanish and the established shot order.\n"
                        f"Fix previous JSON error: {first_err}\n"
                        f"Previous draft: {resp.content[:min(4000, 600 + shot_count * 430)]}"
                    ),
                    image_path=input_image_path if (input_image_path is not None and has_vision) else None,
                ),
            ],
            temperature=0.25,
            max_tokens=token_budget,
            context_length=context_length or 4096,
            json_mode=(client.provider == "ollama"),
        )
        try:
            return parse(repair_resp.content)
        except (ValueError, LLMError):
            if any(detect_llm_refusal(r.content.lower()) for r in (resp, repair_resp)):
                raise
            return _recover_storyboard(
                drafts, source_scene_prompt, input_image_path is not None, suppress_lip_flapping,
                shot_count, allow_angle_cuts, wants_slow_motion,
            )
