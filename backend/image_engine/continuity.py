"""Compare candidates for the same shot against the original keyframe."""

from __future__ import annotations

import json
import logging
import re
import statistics
import subprocess
from dataclasses import asdict, dataclass
from itertools import pairwise
from pathlib import Path

from backend.config import Settings
from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_qc import VideoQCMetrics, analyze_video_quality
from backend.image_engine.video_utils import (
    conform_shot,
    find_ffmpeg_executable,
    probe_video_metadata,
)

logger = logging.getLogger(__name__)
WORKER = Path(__file__).parents[1] / "audio_engine" / "face_analysis.py"


def reuse_character(prompt: str) -> bool:
    return bool(
        re.search(
            r"\b(?:mism[oa] (?:personaje|persona|rostro|cara|actor|actriz|presentador[a]?|detective|"
            r"protagonista|hombre|mujer|chic[oa])|same (?:character|actor|face))\b",
            prompt.lower(),
        )
    )


def protect_turn(plan, action: str, *, repair: bool = False, speaking: bool = False) -> bool:
    """Keep the requested movement while anchoring each face to the input frame."""
    if not re.search(r"\b(?:gir\w*|volte\w*|vuelv\w* (?:la cabeza|el rostro)|de perfil|"
                     r"mir\w* hacia|de espaldas|turn\w*|look\w* (?:back|away|towards?)|profile)\b",
                     action, re.IGNORECASE):
        return False
    cue = ("Continuous head rotation. Preserve each person's face shape, nose, jawline, "
           "hairline and clothing from the input frame through every angle. ")
    if speaking:
        # Protect identity without ordering a second, continuous turn during a line.
        cue = "Maintain facial identity, hair and clothing through every angle. "
    elif repair:
        cue = "One smooth turn, eyes lead and shoulders follow. " + cue
    plan.positive_prompt = cue + plan.positive_prompt
    if plan.edit_instruction:
        plan.edit_instruction = cue + plan.edit_instruction
    if "identity swap" not in plan.negative_prompt:
        plan.negative_prompt += ", identity swap, changing facial structure, morphing hairline"
    return True


@dataclass
class FaceCheck:
    checked: bool = False
    similarity: float | None = None
    drift: bool = False
    missing: bool = False
    soft: bool = False
    profile: bool = False
    too_close: bool = False
    spacing_samples: int = 0
    listener_active: bool = False
    paired_samples: int = 0
    anchor_similarity: float | None = None
    supported_views: int = 0
    quiet_samples: int = 0
    silent_mouthing: bool = False
    frontal_tail: int = 0
    turned_away: bool = False
    rear_held: bool = False
    rear_prefix: float = 0.
    rear_retimed: bool = False

    def report(self) -> dict:
        return asdict(self)


def listener_dominates(samples: list) -> bool:
    """Require repeated larger openings AND greater excursion in the same turn."""
    if len(samples) < 5:
        return False
    speaker, listener = (sorted(values) for values in zip(*samples, strict=True))
    # Ignore a single extreme frame, a held expression and a listener closing their lips.
    return (sum(b > max(5., a+2.) for a, b in samples) >= len(samples)/2
            and listener[-2]-listener[1] >= max(3., speaker[-2]-speaker[1]+1.5)
            and any(b > min(prev for _, prev in samples[:i])+2.
                    for i, (_, b) in enumerate(samples) if i))


def silent_mouthing(gaps: list) -> bool:
    """A sustained excursion from rest, excluding isolated blinks and tracking gaps."""
    resting = False
    for a, b in pairwise(gaps):
        if a is not None and a <= 4:
            resting = True
        if resting and a is not None and b is not None and min(a, b) >= 8:
            return True
    return False


def evaluate_faces(data: dict, speaking: bool) -> FaceCheck:
    scores = data.get("scores", [])
    visible = [s for s in scores if s is not None]
    if not data.get("references") or len(scores) < 3:
        return FaceCheck()
    similarity = statistics.median(visible) if visible else None
    # Require repeated mismatches. A blink, profile or brief occlusion is inconclusive.
    bad_tail = all(s is not None and s < 0.30 for s in scores[-2:])
    drift = len(visible) >= 3 and (similarity < 0.32 or bad_tail)
    details = data.get("detail_ratios", [])
    raw = data.get("anchor_scores", [])
    anchored = [s for s in raw if s is not None]
    rests = data.get("quiet_gaps", [])
    gaps = data.get("nose_gaps", [])
    counts = data.get("pair_visibility", [])
    quiet = data.get("quiet_visibility", [])
    # Last clean sample before a sustained return, on a 14-part silent shot.
    prefix = next((i/14 for i, (a, b) in enumerate(pairwise(quiet)) if a and b), 0.)
    # Face widths, not screen pixels. Require confirmation in adjacent samples.
    close = [gap is not None and gap < 0.25 for gap in gaps]
    return FaceCheck(
        checked=True,
        # A staging hint only. The final vision check still verifies the door.
        turned_away=(len(counts) == 7 and counts[:4].count(2) >= 2
                     and counts[-2:] == [0, 0] and not drift),
        rear_held=(counts == [0] * 7 and not visible and not any(quiet)
                   and not any(data.get("frontal_tail", []))),
        rear_prefix=prefix if len(quiet) == 13 and not any(quiet[:2]) else 0.,
        frontal_tail=sum(bool(row) for row in data.get("frontal_tail", [])),
        quiet_samples=min((sum(v is not None for v in track) for track in rests), default=0),
        silent_mouthing=not speaking and any(silent_mouthing(track) for track in rests),
        anchor_similarity=statistics.median(anchored) if anchored else None,
        supported_views=sum(a is not None and b is not None and a < .32 <= b
                            for a, b in zip(raw, scores, strict=False)),
        paired_samples=sum(map(len, data.get("mouth_samples", []))),
        listener_active=speaking and any(listener_dominates(s) for s in data.get("mouth_samples", [])),
        too_close=any(a and b for a, b in pairwise(close)),
        spacing_samples=sum(gap is not None for gap in gaps),
        profile=speaking and bool(data.get("speaker_profile")),
        similarity=similarity,
        drift=drift,
        missing=speaking and (len(visible) < len(scores) / 2 or bool(data.get("speaker_missing"))),
        soft=speaking and len(details) >= 3 and statistics.median(details) < 0.16,
    )


def dialogue_crop(size: tuple[int, int], target: tuple[int, int], boxes: list) -> tuple | None:
    """Fit both heads inside a static two-shot at the actual video resolution."""
    if len(boxes) != 2:
        return None
    w, h = size
    scale = min(target[0]/w, target[1]/h)
    minimum = max(72, min(target)*.135)
    short = min(min(r-l, b-t) for l, t, r, b in boxes) * scale
    if short >= minimum or short <= 0:
        return None
    # Leave room above the hair and along both outer shoulders.
    x0 = min(l-.50*(r-l) for l, _, r, _ in boxes)
    x1 = max(r+.50*(r-l) for l, _, r, _ in boxes)
    y0 = min(t-.42*(b-t) for _, t, _, b in boxes)
    y1 = max(b+.55*(b-t) for _, t, _, b in boxes)
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    ratio = max(.60, short/(minimum*1.25), (x1-x0)/w, (y1-y0)/h)
    if short/ratio < minimum or ratio >= 1.:
        return None
    cw, ch = round(w*ratio), round(h*ratio)
    left = max(0, min(w-cw, round((x0+x1-cw)/2)))
    top = max(0, min(h-ch, round((y0+y1-ch)/2)))
    return left, top, left+cw, top+ch


def better_opening(first: dict, candidate: dict, *, scene_improved: bool = False) -> bool:
    if not candidate or (first["lead"] is not None and candidate["lead"] not in candidate["usable"]):
        return False
    if candidate["faces"] > first["expected"]:
        return False
    if candidate.get("too_close") and not first.get("too_close"):
        return False
    if len(first["usable"]) != len(candidate["usable"]):
        return len(candidate["usable"]) > len(first["usable"])
    before = first.get("rain", {})
    after = candidate.get("rain", {})
    if any(after.get(k) != "wet" for k, v in before.items() if v == "wet"):
        return False
    if any(before.get(k) != "dry" for k, v in after.items() if v == "dry"):
        return False
    profiles = len(first.get("profiles", []))
    new_profiles = len(candidate.get("profiles", []))
    if (first.get("too_close") and candidate.get("nose_gap") is not None
            and not candidate.get("too_close") and new_profiles <= profiles):
        return True
    return new_profiles < profiles or (new_profiles == profiles and (scene_improved or any(
        after.get(k) == "wet" for k, v in before.items() if v == "dry"
    )))


def check_opening(settings: Settings, image: Path, reference: Path | None, size: tuple[int, int]) -> dict:
    models = settings.data_path / "identity"
    if not image.is_file() or not (models / "face_detection_yunet_2023mar.onnx").is_file():
        return {}
    try:
        result = subprocess.run(
            [str(settings.comfyui_python), str(WORKER), "--opening", str(models), str(image),
             str(reference or ""), str(size[0]), str(size[1])],
            timeout=25, check=True, capture_output=True, text=True,
        )
        return json.loads(result.stdout.splitlines()[-1])
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        logger.warning("No se pudo comprobar el reparto inicial", exc_info=True)
        return {}


def check_identity(
    settings: Settings, reference: Path | None, video: Path, speech: list[tuple[float, float]],
    sides: list[str] | None = None, spacing: bool = False, previous: Path | None = None,
    quiet: bool = False,
) -> FaceCheck:
    models = settings.data_path / "identity"
    if (
        not reference
        or not reference.is_file()
        or not (models / "face_detection_yunet_2023mar.onnx").is_file()
        or not (models / "face_recognition_sface_2021dec.onnx").is_file()
    ):
        return FaceCheck()
    samples = [0.06, 0.30, 0.55, 0.78, 0.96]
    if speech:
        # The windows are fractions of this shot. Prefer the actual speaking frames.
        offsets = range(1, 10) if sides else (1, 3, 5, 7, 9)
        samples = sorted({round(a + (b-a)*t/10, 5) for a, b in speech for t in offsets})
        limit = 18 if sides else 7
        if len(samples) > limit:
            samples = [samples[round(i * (len(samples)-1)/(limit-1))] for i in range(limit)]
    extra = []
    if sides or quiet:
        from backend.audio_engine.lipsync_client import LocalLipSyncClient
        extra = ["--landmarks", str(LocalLipSyncClient(settings).landmark_onnx_path)]
    try:
        result = subprocess.run(
            [
                str(settings.comfyui_python),
                str(WORKER),
                str(models),
                str(reference),
                str(video),
                json.dumps(samples),
                json.dumps([(a, b, side) for (a, b), side in zip(speech, sides or [], strict=False)]),
                *(["--spacing"] if spacing else []),
                *(["--quiet"] if quiet else []),
                *extra,
                *(["--previous", str(previous)] if previous else []),
            ],
            timeout=35,
            check=True,
            capture_output=True,
            text=True,
        )
        return evaluate_faces(json.loads(result.stdout.splitlines()[-1]), bool(speech))
    except (OSError, subprocess.SubprocessError, ValueError, IndexError):
        logger.warning("Control de identidad no disponible", exc_info=True)
        return FaceCheck()


def issues(qc: VideoQCMetrics, face: FaceCheck, *, speaking: bool, color: bool) -> list[str]:
    flags = []
    if face.drift:
        flags.append("identidad")
    if face.missing:
        flags.append("rostro ausente")
    if face.soft:
        flags.append("rostro borroso")
    if face.profile and speaking:
        flags.append("rostro de perfil durante el diálogo")
    if face.listener_active and speaking:
        flags.append("el oyente parece hablar")
    if face.silent_mouthing and not speaking:
        flags.append("gesto de habla durante el silencio")
    if face.too_close:
        flags.append("rostros demasiado juntos")
    if qc.analyzed:
        if qc.is_chaotic:
            flags.append("movimiento caótico")
        if qc.is_frozen and (not speaking or qc.peak_motion_score < 0.4):
            flags.append("toma congelada")
        if color and qc.has_color_drift:
            flags.append("cambio de color")
    return flags


def better_retry(
    original: list[str],
    candidate: list[str],
    first: FaceCheck,
    second: FaceCheck,
    retry_qc: VideoQCMetrics,
    *,
    rear: bool = False,
) -> bool:
    if not retry_qc.analyzed or (first.checked and not second.checked):
        return False
    if first.too_close and second.spacing_samples < 2:
        return False
    if first.listener_active and second.paired_samples < 5:
        return False
    if first.silent_mouthing and second.quiet_samples < 5:
        return False
    # A clean rear view has no face embedding. Only allow that transition
    # for an explicit failed turn with usable, moving footage.
    if (rear and "giro incompleto hacia la entrada" in original and second.rear_held and second.checked
            and not candidate and retry_qc.motion_score > 0 and not retry_qc.is_frozen
            and not retry_qc.is_chaotic and not retry_qc.has_color_drift):
        return True
    if first.similarity is not None and (
        second.similarity is None or second.similarity < first.similarity - 0.20
    ):
        return False
    # Never trade one defect for another, or reward movement alone.
    return set(candidate) < set(original)


def retry_strategy(flags: list[str], history: set[str], *, dialogue: bool, cut: bool) -> str:
    if not flags:
        return ""
    if "toma incompleta" in flags:
        return "regenerar"
    if "rostros demasiado juntos" in flags:
        strategy = "separación"
    elif "el oyente parece hablar" in flags:
        strategy = "oyente silencioso"
    elif dialogue and any(flag.startswith("rostro") or flag == "identidad" for flag in flags):
        strategy = "sin corte" if cut else "plano estable"
    else:
        strategy = "+".join(sorted(flags))
    return "" if strategy in history else strategy


def repair_prompt(flags: list[str], speaking: bool) -> str:
    cues = []
    if "gesto de habla durante el silencio" in flags:
        cues.append("Closed relaxed lips throughout, natural nasal breathing and subtle eye reactions")
    if "rostros demasiado juntos" in flags:
        cues.append("Restore an arm's length of space. Both actors hold their separate marks throughout")
    if "rostro de perfil durante el diálogo" in flags:
        cues.append("Keep the speaker nearly frontal with both eyes and lip corners visible")
    if speaking or any("rostro" in flag or flag == "identidad" for flag in flags):
        cues.append(
            "Keep the reference face sharply focused and unobstructed, identical features and hair"
        )
    if "cambio de color" in flags:
        cues.append("Lock exposure, white balance and lighting to the first frame")
    if "toma congelada" in flags:
        cues.append(
            "Natural blinks, breathing and small head movements"
            if speaking
            else "Vivid energetic continuous natural motion at real-time speed"
        )
    if "movimiento caótico" in flags:
        cues.append("Stable camera and slow controlled articulated movement")
    return ". ".join(cues) + ". " if cues else ""


def rear_motion(video: Path, dest: Path, prefix: float, duration: float) -> bool:
    """Keep continuous forward motion before the first face reappears. Silent shots only."""
    # Profiles become visible before a face detector can identify them.
    keep = prefix * duration - 1.05
    if keep < max(1., duration / 3.5) or duration > 5:
        return False
    fps = probe_video_metadata(video).get("fps")
    if not fps or fps < 8:
        return False
    frames = round(duration * fps)
    source = round(keep * fps)
    vf = (f"trim=end_frame={source},settb=AVTB,setpts=PTS*{frames}/{source-2},"
          f"minterpolate=fps={fps}:mi_mode=mci:me_mode=bidir:me=epzs:vsbmc=1")
    subprocess.run([find_ffmpeg_executable(), "-v", "error", "-y", "-i", str(video),
                    "-an", "-vf", vf, "-frames:v", str(frames), "-c:v", "libx264",
                    "-threads", "3", "-preset", "fast", "-crf", "14", str(dest)],
                   timeout=60, check=True, capture_output=True)
    return True


def assess_shot(
    settings: Settings,
    reference: Path | None,
    video: Path,
    start: float,
    end: float,
    speech: list[tuple[float, float]],
    color: bool,
    sides: list[str] | None = None,
    spacing: bool = False,
    previous: Path | None = None,
    quiet: bool = False,
    hotel_turn: bool = False,
    rear: bool = False,
):
    try:
        conform_shot(video, start, end)
    except (MediaEngineError, subprocess.SubprocessError):
        return VideoQCMetrics(), FaceCheck(), ["toma incompleta"]
    qc = analyze_video_quality(video, temp_dir=video.parent)
    if quiet:
        face = check_identity(settings, reference, video, speech, sides, spacing, previous, quiet=True)
    elif previous:
        face = check_identity(settings, reference, video, speech, sides, spacing, previous)
    elif spacing or sides:
        face = check_identity(settings, reference, video, speech, sides, spacing)
    else:
        face = check_identity(settings, reference, video, speech)
    flags = issues(qc, face, speaking=bool(speech), color=color)
    if hotel_turn and rear and quiet and not speech and face.rear_prefix:
        # Try the existing motion before another diffusion pass. Revalidate the
        # temporary candidate and never replace the original on a failed check.
        dest = video.with_name(video.stem + "_rear.mp4")
        try:
            if rear_motion(video, dest, face.rear_prefix, end-start):
                fixed, held, problems = assess_shot(
                    settings, reference, dest, start, end, [], color, sides, spacing,
                    previous, quiet=True, hotel_turn=True,
                )
                if held.rear_held and fixed.analyzed and not problems and not fixed.has_color_drift:
                    dest.replace(video)
                    held.rear_retimed = True
                    return fixed, held, []
        except (OSError, MediaEngineError, subprocess.SubprocessError):
            logger.warning("Se conserva la toma de cierre original", exc_info=True)
    if hotel_turn and (face.frontal_tail >= 2 or (rear and face.rear_prefix)):
        flags.append("giro incompleto hacia la entrada")
    return qc, face, flags
