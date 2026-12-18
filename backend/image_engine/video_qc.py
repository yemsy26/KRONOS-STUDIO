"""Automatic Python + VLM Video Quality Gate (frozen-clip, color-drift, and hallucination guard)."""

from __future__ import annotations

import itertools
import math
import shutil
import subprocess
import tempfile
import uuid
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops, ImageStat, UnidentifiedImageError
from pydantic import BaseModel

from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError

FROZEN_MOTION_THRESHOLD = 1.8
CHAOTIC_MOTION_THRESHOLD = 75.0
COLOR_DRIFT_THRESHOLD = 36.0


class VideoQCMetrics(BaseModel):
    """Deterministic pixel-level motion & color continuity telemetry for a rendered video clip."""

    analyzed: bool = False
    sampled_frames: int = 0
    motion_score: float = 0.0
    peak_motion_score: float = 0.0
    color_drift: float = 0.0
    is_frozen: bool = False
    is_chaotic: bool = False
    has_color_drift: bool = False
    passed_numeric: bool = True
    summary: str = ""


class VideoVLMAudit(BaseModel):
    """Result of inspecting a 3-frame [START | MID | END] filmstrip with a local VLM."""

    audited: bool = False
    passed: bool = True
    action_executed: bool = True
    severe_distortion: bool = False
    issue: str = ""
    prompt_adjustment: str = ""


def extract_sample_frames(
    video_path: Path,
    *,
    count: int = 5,
    temp_dir: Path,
    timeout_sec: float = 25.0,
) -> list[Path]:
    """Extract `count` evenly spaced PNG frames from `video_path` using `ffmpeg`."""
    src = Path(video_path)
    if not src.exists() or not src.is_file() or src.stat().st_size < 1024:
        return []
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return []

    meta = probe_video_metadata(src)
    dur_ms = meta.get("duration_ms") or 0
    dur_s = max(0.2, float(dur_ms) / 1000.0) if dur_ms else 2.5

    temp_dir.mkdir(parents=True, exist_ok=True)
    n = max(3, min(7, int(count)))
    # Sample from 2% to 94% of clip duration so we avoid EOF seek misses
    timestamps = [round(dur_s * (0.02 + 0.92 * (i / max(1, n - 1))), 3) for i in range(n)]
    extracted: list[Path] = []
    prefix = uuid.uuid4().hex[:8]

    for idx, ts in enumerate(timestamps):
        dest = temp_dir / f"qc_{prefix}_{idx}.png"
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-ss",
            f"{ts:.3f}",
            "-i",
            str(src),
            "-frames:v",
            "1",
            str(dest),
        ]
        try:
            proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
            if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
                extracted.append(dest)
            else:
                dest.unlink(missing_ok=True)
        except (OSError, subprocess.TimeoutExpired):
            dest.unlink(missing_ok=True)

    return extracted


def build_video_filmstrip(
    frame_paths: list[Path],
    dest_path: Path,
    *,
    panel_max_width: int = 320,
) -> Path | None:
    """Stitch [START | MIDDLE | END] frames horizontally into one compact filmstrip image for VLM QC."""
    if len(frame_paths) < 2:
        return None
    chosen = [frame_paths[0], frame_paths[len(frame_paths) // 2], frame_paths[-1]]
    panels: list[Image.Image] = []
    try:
        for fp in chosen:
            with Image.open(fp) as im:
                rgb = im.convert("RGB")
                if rgb.width > panel_max_width:
                    scale = panel_max_width / float(rgb.width)
                    rgb = rgb.resize(
                        (panel_max_width, max(64, round(rgb.height * scale))),
                        Image.Resampling.BILINEAR,
                    )
                panels.append(rgb)
    except (UnidentifiedImageError, OSError):
        return None

    gap = 6
    target_h = min(p.height for p in panels)
    norm_panels = [
        p.resize((round(p.width * (target_h / p.height)), target_h), Image.Resampling.BILINEAR)
        if p.height != target_h
        else p
        for p in panels
    ]
    total_w = sum(p.width for p in norm_panels) + gap * (len(norm_panels) - 1)
    strip = Image.new("RGB", (total_w, target_h), (18, 18, 22))
    cursor_x = 0
    for panel in norm_panels:
        strip.paste(panel, (cursor_x, 0))
        cursor_x += panel.width + gap

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    strip.save(dest_path, format="JPEG", quality=88)
    return dest_path


def analyze_video_quality(
    video_path: Path,
    *,
    temp_dir: Path | None = None,
) -> VideoQCMetrics:
    """Measure pixel-level temporal motion energy and color drift across a rendered MP4 clip."""
    src = Path(video_path)
    if not src.exists() or not src.is_file() or src.stat().st_size < 1024:
        return VideoQCMetrics(analyzed=False, passed_numeric=True, summary="Clip sintético omitido.")

    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(temp_dir) if temp_dir else None) as td:
        frames = extract_sample_frames(src, count=5, temp_dir=Path(td))
        if len(frames) < 2:
            return VideoQCMetrics(
                analyzed=False,
                sampled_frames=len(frames),
                passed_numeric=True,
                summary="Sin suficientes cuadros decodificables para QC numérico.",
            )

        thumbs: list[Image.Image] = []
        for fp in frames:
            try:
                with Image.open(fp) as im:
                    thumbs.append(im.convert("RGB").resize((256, 256), Image.Resampling.BILINEAR))
            except (UnidentifiedImageError, OSError):
                continue

        if len(thumbs) < 2:
            return VideoQCMetrics(analyzed=False, passed_numeric=True)

        deltas: list[float] = []
        for prev_im, next_im in itertools.pairwise(thumbs):
            diff = ImageChops.difference(prev_im, next_im)
            stat = ImageStat.Stat(diff)
            deltas.append(sum(stat.mean) / 3.0)

        mean_motion = round(sum(deltas) / len(deltas), 2)
        peak_motion = round(max(deltas), 2)

        first_mean = ImageStat.Stat(thumbs[0]).mean
        last_mean = ImageStat.Stat(thumbs[-1]).mean
        color_drift = round(
            math.sqrt(sum((a - b) ** 2 for a, b in zip(first_mean, last_mean, strict=False))),
            2,
        )

        is_frozen = mean_motion < FROZEN_MOTION_THRESHOLD and peak_motion < (
            FROZEN_MOTION_THRESHOLD * 1.5
        )
        is_chaotic = mean_motion > CHAOTIC_MOTION_THRESHOLD
        has_color_drift = color_drift > COLOR_DRIFT_THRESHOLD
        passed_numeric = (not is_frozen) and (not is_chaotic)

        flags: list[str] = []
        if is_frozen:
            flags.append("movimiento casi congelado")
        if is_chaotic:
            flags.append("artefactos/caos temporal")
        if has_color_drift:
            flags.append("deriva de color")
        status_txt = ", ".join(flags) if flags else "movimiento y color estables"
        return VideoQCMetrics(
            analyzed=True,
            sampled_frames=len(thumbs),
            motion_score=mean_motion,
            peak_motion_score=peak_motion,
            color_drift=color_drift,
            is_frozen=is_frozen,
            is_chaotic=is_chaotic,
            has_color_drift=has_color_drift,
            passed_numeric=passed_numeric,
            summary=f"QC: motion={mean_motion:.1f}, drift={color_drift:.1f} ({status_txt})",
        )


VLM_VIDEO_QC_SYSTEM_PROMPT = (
    "You are a strict Video Quality Control inspector inside KRONOS STUDIO.\n"
    "The attached image is a 3-panel chronological filmstrip [LEFT=START | CENTER=MIDDLE | RIGHT=END] "
    "sampled from a short generated video clip.\n"
    "Evaluate ONLY two concrete criteria:\n"
    "1. `action_executed`: Did the user's main requested physical action visibly happen across START -> MIDDLE -> END? "
    "(Be realistic for a 3-5 second clip; pass if clear progress toward the action is visible, fail ONLY if the subject "
    "completely ignored the action, stayed frozen, or did a totally unrelated action.)\n"
    "2. `severe_distortion`: Are there glaring anatomical breaks, melted faces, extra limbs, or severe hallucinated objects "
    "(such as unrequested fire/flames)? Minor diffusion softening is acceptable (false).\n"
    "Return ONLY ONE strict JSON object with NO markdown fences:\n"
    '{"passed":true,"action_executed":true,"severe_distortion":false,'
    '"issue":"<short Spanish reason if failed, else empty>",'
    '"prompt_adjustment":"<concise 10-20 word English prompt tweak to fix failure, else empty>"}'
)


async def audit_video_filmstrip_with_vlm(
    *,
    client: BaseLLMClient,
    model_id: str,
    video_path: Path,
    user_prompt: str,
    positive_prompt: str,
    temp_dir: Path | None = None,
    context_length: int | None = None,
) -> VideoVLMAudit:
    """Inspect a 3-frame [START|MID|END] filmstrip via local VLM to catch ignored actions or severe melts."""
    src = Path(video_path)
    if not src.exists() or not src.is_file() or src.stat().st_size < 1024:
        return VideoVLMAudit(audited=False, passed=True)

    if temp_dir is not None:
        temp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(temp_dir) if temp_dir else None) as td:
        td_path = Path(td)
        frames = extract_sample_frames(src, count=5, temp_dir=td_path)
        strip_path = build_video_filmstrip(frames, td_path / "filmstrip.jpg")
        if strip_path is None:
            return VideoVLMAudit(audited=False, passed=True)

        messages = [
            ChatMessageInput(role="system", content=VLM_VIDEO_QC_SYSTEM_PROMPT),
            ChatMessageInput(
                role="user",
                content=(
                    f"User requested action: {user_prompt}\n"
                    f"English video prompt used: {positive_prompt[:320]}\n"
                    "Inspect the 3-panel filmstrip [START | MIDDLE | END] and return JSON."
                ),
                image_path=strip_path,
            ),
        ]
        try:
            from backend.llm.prompt_translator import extract_json_object

            resp = await client.chat(
                model_id=model_id,
                messages=messages,
                temperature=0.1,
                max_tokens=220,
                context_length=context_length or 4096,
                json_mode=(client.provider == "ollama"),
            )
            raw: dict[str, Any] = extract_json_object(resp.content)
        except (LLMError, ValueError, OSError, TimeoutError):
            return VideoVLMAudit(audited=False, passed=True)

    action_ok = bool(raw.get("action_executed", True))
    severe_dist = bool(raw.get("severe_distortion", False))
    passed = bool(raw.get("passed", action_ok and not severe_dist)) and action_ok and (not severe_dist)
    return VideoVLMAudit(
        audited=True,
        passed=passed,
        action_executed=action_ok,
        severe_distortion=severe_dist,
        issue=str(raw.get("issue") or "").strip()[:240],
        prompt_adjustment=str(raw.get("prompt_adjustment") or "").strip()[:200],
    )
