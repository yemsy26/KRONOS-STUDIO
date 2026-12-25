"""0-VRAM cinematic motion engine: smooth sub-pixel Ken Burns camera & FFmpeg xfade stitching."""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Literal

from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable, probe_video_metadata

CameraMotion = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "drift"]


def _ken_burns_expressions(motion: CameraMotion, total_frames: int) -> tuple[str, str, str]:
    """Return smooth eased FFmpeg zoompan `(z, x, y)` expressions with zero abrupt jumps."""
    denom = max(1, total_frames - 1)
    # Cosine ease-in-out progress `e` in [0, 1]
    e = f"(0.5-0.5*cos(PI*on/{denom}))"
    if motion == "zoom_out":
        z = f"1.12-0.11*{e}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_right":
        z = "1.12"
        x = f"(iw-iw/zoom)*{e}"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_left":
        z = "1.12"
        x = f"(iw-iw/zoom)*(1-{e})"
        y = "ih/2-(ih/zoom/2)"
    elif motion == "pan_up":
        z = "1.12"
        x = "iw/2-(iw/zoom/2)"
        y = f"(ih-ih/zoom)*(1-{e})"
    elif motion == "drift":
        z = f"1.02+0.10*{e}"
        x = f"(iw-iw/zoom)*(0.25+0.50*{e})"
        y = f"(ih-ih/zoom)*(0.60-0.25*{e})"
    else:  # zoom_in
        z = f"1.00+0.12*{e}"
        x = "iw/2-(iw/zoom/2)"
        y = "ih/2-(ih/zoom/2)"
    return z, x, y


def render_ken_burns_clip(
    *,
    image_path: Path,
    output_path: Path,
    duration_s: float,
    width: int,
    height: int,
    fps: int = 30,
    motion: CameraMotion = "zoom_in",
    overlay_png: Path | None = None,
    crf: int = 17,
    timeout_sec: float = 90.0,
) -> Path:
    """Turn a crisp still image into a smooth, sub-pixel animated 1080p MP4 clip (0 MB VRAM)."""
    src = Path(image_path)
    if not src.exists():
        raise FileNotFoundError(f"Motion source image missing: {src}")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    dur = max(1.0, float(duration_s))
    total_frames = max(fps, round(dur * fps))

    # Oversample 1.5x before zoompan so sub-pixel panning/zooming stays silky-smooth with zero jitter
    over_w = max(w, ((round(w * 1.5)) // 2) * 2)
    over_h = max(h, ((round(h * 1.5)) // 2) * 2)
    z_expr, x_expr, y_expr = _ken_burns_expressions(motion, total_frames)

    base_chain = (
        f"[0:v]scale={over_w}:{over_h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={over_w}:{over_h},"
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={w}x{h}:fps={fps},"
        f"setsar=1,format=yuv420p"
    )

    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src)]
    if overlay_png is not None and overlay_png.exists():
        cmd.extend(["-loop", "1", "-t", f"{dur:.3f}", "-i", str(overlay_png)])
        fade_out_t = max(0.3, dur - 0.35)
        filter_complex = (
            f"{base_chain}[bg];"
            f"[1:v]format=rgba,fade=t=in:st=0.20:d=0.30:alpha=1,"
            f"fade=t=out:st={fade_out_t:.3f}:d=0.30:alpha=1[ov];"
            f"[bg][ov]overlay=0:0:shortest=1,format=yuv420p[vout]"
        )
        cmd.extend(["-filter_complex", filter_complex, "-map", "[vout]"])
    else:
        cmd.extend(["-filter_complex", f"{base_chain}[vout]", "-map", "[vout]"])

    cmd.extend(
        [
            "-t",
            f"{dur:.3f}",
            "-r",
            str(fps),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )

    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"render_ken_burns_clip failed ({src.name}): {(proc.stderr or '').strip()[:300]}"
        )
    return dest


def normalize_clip_for_series(
    *,
    video_path: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int = 30,
    target_duration_s: float | None = None,
    crf: int = 17,
    timeout_sec: float = 90.0,
) -> Path:
    """Conform an external video clip (e.g. Wan 2.2 hero hook) to exact series geometry and FPS."""
    src = Path(video_path)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()
    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)

    vf_parts = [
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos",
        f"crop={w}:{h}",
        f"fps={fps}",
        "setsar=1",
        "format=yuv420p",
    ]
    meta = probe_video_metadata(src)
    src_dur = max(0.5, float((meta.get("duration_ms") or 0) / 1000.0))
    if target_duration_s and target_duration_s > src_dur + 0.08:
        pad = target_duration_s - src_dur
        vf_parts.append(f"tpad=stop_mode=clone:stop_duration={pad:.3f}")

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        ",".join(vf_parts),
    ]
    if target_duration_s and target_duration_s > 0.5:
        cmd.extend(["-t", f"{target_duration_s:.3f}"])
    cmd.extend(
        [
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"normalize_clip_for_series failed ({src.name}): {(proc.stderr or '').strip()[:300]}"
        )
    return dest


def stitch_clips_with_transitions(
    *,
    clip_paths: list[Path],
    output_path: Path,
    transition_s: float = 0.35,
    transition_kind: str = "fade",
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 180.0,
) -> tuple[Path, list[tuple[float, float]]]:
    """Stitch normalized clips with smooth FFmpeg xfade transitions; return `(out_mp4, beat_windows)`."""
    if not clip_paths:
        raise ValueError("clip_paths cannot be empty.")

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    durations: list[float] = []
    for p in clip_paths:
        meta = probe_video_metadata(p)
        durations.append(max(0.8, float((meta.get("duration_ms") or 1000) / 1000.0)))

    if len(clip_paths) == 1:
        dest.write_bytes(clip_paths[0].read_bytes())
        return dest, [(0.0, round(durations[0], 3))]

    ffmpeg = find_ffmpeg_executable()
    cmd: list[str] = [ffmpeg, "-hide_banner", "-loglevel", "error", "-y"]
    for p in clip_paths:
        cmd.extend(["-i", str(p)])

    xf = max(0.10, min(0.60, float(transition_s)))
    # Clamp transition safely to < 35% of shortest clip
    xf = min(xf, min(durations) * 0.30)

    filter_parts: list[str] = []
    for i in range(len(clip_paths)):
        filter_parts.append(f"[{i}:v]fps={fps},settb=AVTB,setpts=PTS-STARTPTS,format=yuv420p[v{i}]")

    windows: list[tuple[float, float]] = [(0.0, round(durations[0], 3))]
    cur_label = "v0"
    cur_total = durations[0]
    for i in range(1, len(clip_paths)):
        offset = max(0.05, cur_total - xf)
        out_label = f"xf{i}"
        filter_parts.append(
            f"[{cur_label}][v{i}]xfade=transition={transition_kind}:duration={xf:.3f}:offset={offset:.3f}[{out_label}]"
        )
        cur_label = out_label
        cur_total = offset + durations[i]
        windows.append((round(offset, 3), round(cur_total, 3)))

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            f"[{cur_label}]",
            "-an",
            "-r",
            str(fps),
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            str(crf),
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"stitch_clips_with_transitions failed: {(proc.stderr or '').strip()[:350]}"
        )
    return dest, windows
