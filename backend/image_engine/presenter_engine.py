"""Reusable talking-presenter loop engine & sleek rounded Picture-in-Picture compositor (0 MB VRAM)."""

from __future__ import annotations

import math
import subprocess
import tempfile
from pathlib import Path
from typing import Literal

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter

from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable, probe_video_metadata

PipCorner = Literal["bottom_right", "top_right", "bottom_left"]


def _prepare_presenter_studio_frame(
    portrait_path: Path,
    *,
    width: int,
    height: int,
    out_path: Path,
) -> Path:
    """Frame a presenter portrait safely for ANY target aspect ratio without ever slicing off the head.

    - Vertical portrait -> Horizontal 16:9: composes a broadcast studio frame with a soft-blurred
      matching studio background and the upper-head-anchored square/portrait subject seamlessly
      feathered in the center (100% of forehead, eyes, mouth, and shoulders preserved for MuseTalk
      AND centered cleanly for both full-screen and PiP crops).
    - Same-orientation or Horizontal -> Vertical: uses an upper-third head-biased cover crop
      (`y_bias = 0.16`) so the face/eyes are NEVER clipped at the top edge.
    """
    with Image.open(portrait_path) as raw:
        src = raw.convert("RGB")
        sw, sh = src.size

    src_ar = sw / max(1.0, float(sh))
    dst_ar = width / max(1.0, float(height))

    if src_ar < 0.85 and dst_ar > 1.2:
        # Cross-aspect Vertical -> Landscape: blurred matching studio backdrop + feathered upper-body center
        bg_scale = max(width / max(1, sw), height / max(1, sh))
        bg_w, bg_h = max(width, round(sw * bg_scale)), max(height, round(sh * bg_scale))
        bg = src.resize((bg_w, bg_h), Image.Resampling.LANCZOS)
        bg_left = (bg_w - width) // 2
        bg_top = round((bg_h - height) * 0.25)
        bg = bg.crop((bg_left, bg_top, bg_left + width, bg_top + height))
        bg = bg.filter(ImageFilter.GaussianBlur(radius=max(24, width // 24)))
        bg = ImageEnhance.Brightness(bg).enhance(0.68)

        # Take an upper-torso/head-safe crop (square or 4:5) anchored near the top of the portrait
        crop_w = sw
        crop_h = min(sh, round(sw * 1.12))
        crop_top = max(0, min(sh - crop_h, round(sh * 0.06)))
        fg_crop = src.crop((0, crop_top, crop_w, crop_top + crop_h))

        # Fit cleanly to full canvas height so the face is natural broadcast size (never zoomed 3x!)
        fg_h = height
        fg_w = min(width, max(2, round(fg_h * (crop_w / max(1.0, float(crop_h))))))
        fg_resized = fg_crop.resize((fg_w, fg_h), Image.Resampling.LANCZOS).convert("RGBA")

        # Smooth cosine feather on left/right edges while keeping blazer shoulders 100% solid sharp
        mask = Image.new("L", (fg_w, fg_h), 255)
        mdraw = ImageDraw.Draw(mask)
        fade = max(14, round(fg_w * 0.13))
        for fx in range(fade):
            val = round(255 * (0.5 - 0.5 * math.cos(math.pi * fx / max(1, fade))))
            mdraw.line([(fx, 0), (fx, fg_h)], fill=val)
            mdraw.line([(fg_w - 1 - fx, 0), (fg_w - 1 - fx, fg_h)], fill=val)

        canvas = bg.convert("RGBA")
        px = (width - fg_w) // 2
        canvas.paste(fg_resized, (px, 0), mask)
        out = canvas.convert("RGB")
    else:
        # Same-orientation or Landscape -> Portrait: cover-resize with head-safe upper vertical bias
        scale = max(width / max(1, sw), height / max(1, sh))
        nw, nh = max(width, round(sw * scale)), max(height, round(sh * scale))
        resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
        left = (nw - width) // 2
        top = round((nh - height) * 0.16)
        out = resized.crop((left, top, left + width, top + height))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out.save(out_path, "PNG")
    return out_path


def create_presenter_studio_loop(
    *,
    portrait_path: Path,
    output_path: Path,
    width: int,
    height: int,
    duration_s: float = 4.0,
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 90.0,
) -> Path:
    """Create a seamless 4s breathing/micro-sway studio presenter base loop (0 MB VRAM, ~2s).

    Because the zoom/vertical breathing wave is a full `2*PI` periodic cosine, the last frame joins
    frame 0 smoothly when looped arbitrarily for 30s-180s MuseTalk+GFPGAN speaking sessions.
    """
    src = Path(portrait_path)
    if not src.exists():
        raise FileNotFoundError(f"Presenter portrait missing: {src}")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    dur = max(2.0, float(duration_s))
    total_frames = max(fps * 2, round(dur * fps))
    over_w = max(w, ((round(w * 1.12)) // 2) * 2)
    over_h = max(h, ((round(h * 1.12)) // 2) * 2)

    # Periodic subtle breathing & slight micro camera sway (zero seam on loop!)
    phase = f"(2*PI*on/{total_frames})"
    z_expr = f"1.012+0.012*(0.5-0.5*cos({phase}))"
    x_expr = f"iw/2-(iw/zoom/2)+sin({phase})*3"
    y_expr = f"ih/2-(ih/zoom/2)+cos({phase})*2"

    vf = (
        f"zoompan=z='{z_expr}':x='{x_expr}':y='{y_expr}':d={total_frames}:s={w}x{h}:fps={fps},"
        f"setsar=1,format=yuv420p"
    )
    with tempfile.TemporaryDirectory(dir=str(dest.parent)) as td:
        framed_png = _prepare_presenter_studio_frame(
            src, width=over_w, height=over_h, out_path=Path(td) / "framed_host.png"
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(framed_png),
            "-vf",
            vf,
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"create_presenter_studio_loop failed: {(proc.stderr or '').strip()[:300]}"
        )
    return dest


def create_pingpong_loop_from_video(
    *,
    source_video: Path,
    output_path: Path,
    width: int,
    height: int,
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 120.0,
) -> Path:
    """Turn a short animated clip (e.g. 3s Wan 2.2 breathing clip) into a seamless forward+reverse loop."""
    src = Path(source_video)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()
    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)

    fc = (
        f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={w}:{h},fps={fps},setsar=1,format=yuv420p,split=2[fwd][rev_in];"
        f"[rev_in]reverse[rev];"
        f"[fwd][rev]concat=n=2:v=1:a=0,format=yuv420p[vout]"
    )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-filter_complex",
        fc,
        "-map",
        "[vout]",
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"create_pingpong_loop_from_video failed: {(proc.stderr or '').strip()[:300]}"
        )
    return dest


def loop_video_to_duration(
    *,
    loop_video: Path,
    output_path: Path,
    duration_s: float,
    width: int,
    height: int,
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 90.0,
) -> Path:
    """Extend a cached seamless presenter loop to an exact target duration for MuseTalk lip-sync."""
    src = Path(loop_video)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()
    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    dur = max(0.8, float(duration_s))

    vf = (
        f"scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
        f"crop={w}:{h},fps={fps},setsar=1,format=yuv420p"
    )
    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-stream_loop",
        "-1",
        "-i",
        str(src),
        "-t",
        f"{dur:.3f}",
        "-vf",
        vf,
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(
            f"loop_video_to_duration failed: {(proc.stderr or '').strip()[:300]}"
        )
    return dest


def slice_video_segment(
    *,
    video_path: Path,
    output_path: Path,
    start_s: float,
    duration_s: float,
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 60.0,
) -> Path:
    """Slice one frame-accurate beat clip out of a single-pass lip-synced presenter master."""
    src = Path(video_path)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()
    st = max(0.0, float(start_s))
    dur = max(0.4, float(duration_s))

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{st:.3f}",
        "-i",
        str(src),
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
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(f"slice_video_segment failed: {(proc.stderr or '').strip()[:300]}")
    return dest


def _build_pip_mask_and_frame(pip_w: int, pip_h: int, radius: int, out_dir: Path) -> tuple[Path, Path]:
    """Create a crisp antialiased rounded-rectangle alpha mask and sleek amber-accent border frame."""
    mask = Image.new("L", (pip_w, pip_h), 0)
    mdraw = ImageDraw.Draw(mask)
    mdraw.rounded_rectangle([(0, 0), (pip_w - 1, pip_h - 1)], radius=radius, fill=255)
    mask_path = out_dir / "pip_mask.png"
    mask.save(mask_path, "PNG")

    frame = Image.new("RGBA", (pip_w, pip_h), (0, 0, 0, 0))
    fdraw = ImageDraw.Draw(frame)
    fdraw.rounded_rectangle(
        [(2, 2), (pip_w - 3, pip_h - 3)],
        radius=max(4, radius - 2),
        outline=(245, 158, 11, 225),
        width=max(3, round(min(pip_w, pip_h) * 0.016)),
    )
    frame_path = out_dir / "pip_frame.png"
    frame.save(frame_path, "PNG")
    return mask_path, frame_path


def compose_pip_overlay(
    *,
    background_video: Path,
    pip_video: Path,
    output_path: Path,
    width: int,
    height: int,
    corner: PipCorner = "bottom_right",
    pip_width_ratio: float = 0.29,
    fps: int = 30,
    crf: int = 16,
    timeout_sec: float = 90.0,
) -> Path:
    """Composite a talking presenter in a sleek rounded Picture-in-Picture window over B-roll or cards."""
    bg = Path(background_video)
    fg = Path(pip_video)
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    is_portrait = h > w

    # Square-ish talking-head portrait window sized cleanly for readability without covering content
    pip_w = max(140, (round(w * (0.33 if is_portrait else pip_width_ratio)) // 2) * 2)
    pip_h = max(160, (round(pip_w * (1.22 if is_portrait else 1.05)) // 2) * 2)
    radius = max(16, round(min(pip_w, pip_h) * 0.12))

    margin_x = round(w * 0.045)
    if corner == "top_right":
        ox = w - pip_w - margin_x
        oy = round(h * (0.075 if is_portrait else 0.06))
    elif corner == "bottom_left":
        ox = margin_x
        # Stay cleanly above bottom dynamic karaoke subtitle band!
        oy = h - pip_h - round(h * (0.24 if is_portrait else 0.15))
    else:  # bottom_right
        ox = w - pip_w - margin_x
        oy = h - pip_h - round(h * (0.24 if is_portrait else 0.15))

    meta = probe_video_metadata(bg)
    bg_dur = max(0.8, float((meta.get("duration_ms") or 2000) / 1000.0))

    with tempfile.TemporaryDirectory(dir=str(dest.parent)) as td:
        td_path = Path(td)
        mask_png, border_png = _build_pip_mask_and_frame(pip_w, pip_h, radius, td_path)
        fc = (
            f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={w}:{h},fps={fps},format=yuv420p[bg];"
            f"[1:v]scale={pip_w}:{pip_h}:force_original_aspect_ratio=increase:flags=lanczos,"
            f"crop={pip_w}:{pip_h}:(iw-ow)/2:(ih-oh)*0.20,fps={fps},format=rgba[fg_rgb];"
            f"[2:v]format=gray[msk];"
            f"[fg_rgb][msk]alphamerge[fg_round];"
            f"[fg_round][3:v]overlay=0:0:format=auto[pip];"
            f"[bg][pip]overlay={ox}:{oy}:shortest=1,format=yuv420p[vout]"
        )
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(bg),
            "-stream_loop",
            "-1",
            "-i",
            str(fg),
            "-loop",
            "1",
            "-i",
            str(mask_png),
            "-loop",
            "1",
            "-i",
            str(border_png),
            "-filter_complex",
            fc,
            "-map",
            "[vout]",
            "-t",
            f"{bg_dur:.3f}",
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
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)

    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(f"compose_pip_overlay failed: {(proc.stderr or '').strip()[:350]}")
    return dest
