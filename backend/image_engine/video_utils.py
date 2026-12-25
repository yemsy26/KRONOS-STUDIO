"""Clean ffmpeg utilities for video scene continuation (exact last-frame extraction)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import time
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image, ImageStat, UnidentifiedImageError

from backend.image_engine.base import MediaEngineError


def find_ffmpeg_executable() -> str:
    """Locate `ffmpeg` on PATH or raise a clear MediaEngineError."""
    exe = shutil.which("ffmpeg")
    if not exe:
        raise MediaEngineError(
            "No se encontró `ffmpeg` en el PATH del sistema para extraer el último fotograma del video."
        )
    return exe


def extract_last_frame(
    video_path: Path,
    *,
    output_path: Path | None = None,
    temp_dir: Path | None = None,
    timeout_sec: float = 30.0,
) -> Path:
    """Extract the exact final frame of an `.mp4`/`.webm` clip into a verified PNG file using `ffmpeg`.

    Uses `-sseof -0.35 -update 1` (fast seek near EOF, overwriting output until the final decoded
    frame) with an automatic full-stream fallback for very short clips.
    """
    src = Path(video_path)
    if not src.exists() or not src.is_file():
        raise FileNotFoundError(f"Video source not found: {src}")
    if src.stat().st_size == 0:
        raise MediaEngineError(f"Video source file is empty: {src}")

    ffmpeg_exe = find_ffmpeg_executable()
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
        base_dir.mkdir(parents=True, exist_ok=True)
        dest = base_dir / f"kronos_lastframe_{uuid.uuid4().hex[:12]}.png"

    attempts: tuple[list[str], ...] = (
        # Fast seek to last 0.35 s and overwrite output up to the true final frame
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-sseof",
            "-0.35",
            "-i",
            str(src),
            "-update",
            "1",
            str(dest),
        ],
        # Fallback for ultra-short clips (< 0.35 s) where -sseof may seek before stream start
        [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-update",
            "1",
            str(dest),
        ],
    )

    last_stderr = ""
    extracted = False
    for cmd in attempts:
        if dest.exists():
            dest.unlink(missing_ok=True)
        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            dest.unlink(missing_ok=True)
            raise MediaEngineError(
                f"Tiempo de espera agotado ({timeout_sec}s) al extraer el último cuadro de {src.name}."
            ) from exc

        if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            extracted = True
            break
        last_stderr = (proc.stderr or proc.stdout or "").strip()

    if not extracted:
        dest.unlink(missing_ok=True)
        raise MediaEngineError(
            f"ffmpeg no pudo extraer el último fotograma de '{src.name}': "
            f"{last_stderr or 'sin salida válida'}"
        )

    # Validate output is a readable image file
    try:
        with Image.open(dest) as img:
            img.verify()
    except (UnidentifiedImageError, OSError) as exc:
        dest.unlink(missing_ok=True)
        raise MediaEngineError(
            f"El fotograma extraído de '{src.name}' no es una imagen válida: {exc}"
        ) from exc

    return dest


@contextmanager
def temporary_last_frame(
    video_path: Path,
    *,
    temp_dir: Path | None = None,
    timeout_sec: float = 30.0,
) -> Iterator[Path]:
    """Extract the final frame of `video_path` and guarantee cleanup of the temp file on exit."""
    frame_path = extract_last_frame(video_path, temp_dir=temp_dir, timeout_sec=timeout_sec)
    try:
        yield frame_path
    finally:
        frame_path.unlink(missing_ok=True)


def probe_video_metadata(video_path: Path, *, timeout_sec: float = 15.0) -> dict[str, Any]:
    """Read `(width, height, fps, duration_ms)` from an MP4 file via `ffprobe` when available."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe:
        return {"width": None, "height": None, "fps": None, "duration_ms": None}
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "v:0",
                "-show_entries",
                "stream=width,height,avg_frame_rate:format=duration",
                "-of",
                "json",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return {"width": None, "height": None, "fps": None, "duration_ms": None}
        data = json.loads(proc.stdout)
        streams = data.get("streams") or []
        stream0 = streams[0] if streams else {}
        fmt = data.get("format") or {}
        width = int(stream0["width"]) if stream0.get("width") else None
        height = int(stream0["height"]) if stream0.get("height") else None
        fps_val: int | None = None
        rate = str(stream0.get("avg_frame_rate") or "")
        if "/" in rate:
            num, den = rate.split("/", 1)
            if float(den) > 0:
                fps_val = round(float(num) / float(den))
        duration_ms = (
            round(float(fmt["duration"]) * 1000)
            if fmt.get("duration") not in (None, "", "N/A")
            else None
        )
        return {"width": width, "height": height, "fps": fps_val, "duration_ms": duration_ms}
    except (OSError, ValueError, json.JSONDecodeError, subprocess.TimeoutExpired):
        return {"width": None, "height": None, "fps": None, "duration_ms": None}


def extract_clean_continuation_frame(
    video_path: Path,
    *,
    trim_tail_frames: int = 2,
    output_path: Path | None = None,
    temp_dir: Path | None = None,
    timeout_sec: float = 30.0,
) -> Path:
    """Extract a pristine anchor frame `trim_tail_frames` before EOF to avoid Wan 2.2 tail artifacts.

    Falls back seamlessly to `extract_last_frame()` on very short clips or if metadata is unavailable.
    """
    src = Path(video_path)
    if trim_tail_frames <= 0:
        return extract_last_frame(src, output_path=output_path, temp_dir=temp_dir, timeout_sec=timeout_sec)

    meta = probe_video_metadata(src)
    dur_ms = meta.get("duration_ms") or 0
    fps = meta.get("fps") or 16
    if dur_ms < 450 or fps <= 0:
        return extract_last_frame(src, output_path=output_path, temp_dir=temp_dir, timeout_sec=timeout_sec)

    # Target exact timestamp ~trim_tail_frames + 1 before EOF
    offset_s = (trim_tail_frames + 1) / float(fps)
    target_s = max(0.05, (dur_ms / 1000.0) - offset_s)

    ffmpeg_exe = find_ffmpeg_executable()
    if output_path is not None:
        dest = Path(output_path)
        dest.parent.mkdir(parents=True, exist_ok=True)
    else:
        base_dir = Path(temp_dir) if temp_dir is not None else Path(tempfile.gettempdir())
        base_dir.mkdir(parents=True, exist_ok=True)
        dest = base_dir / f"kronos_cleanframe_{uuid.uuid4().hex[:12]}.png"

    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-ss",
        f"{target_s:.3f}",
        "-i",
        str(src),
        "-frames:v",
        "1",
        str(dest),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
        if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 0:
            with Image.open(dest) as img:
                img.verify()
            return dest
    except (OSError, UnidentifiedImageError, subprocess.TimeoutExpired):
        pass
    dest.unlink(missing_ok=True)
    return extract_last_frame(src, output_path=output_path, temp_dir=temp_dir, timeout_sec=timeout_sec)


def match_image_color_to_reference(
    target_path: Path,
    reference_path: Path,
    *,
    output_path: Path | None = None,
    strength: float = 0.75,
) -> Path:
    """Anchor target frame's YCbCr luma & chroma mean/std to `reference_path` to stop multi-clip color drift.

    Uses pure Pillow LUT channel transfer (zero heavy native deps, <100 ms) so chained clips 2..12
    never accumulate yellow/oversaturated snowball drift away from Shot 1's Master Keyframe.
    """
    src_path = Path(target_path)
    ref_path = Path(reference_path)
    dest = Path(output_path) if output_path is not None else src_path
    alpha = max(0.0, min(1.0, float(strength)))
    if alpha <= 0.0 or not src_path.exists() or not ref_path.exists():
        return src_path

    with Image.open(src_path) as t_im, Image.open(ref_path) as r_im:
        t_ycc = t_im.convert("YCbCr")
        r_ycc = r_im.convert("YCbCr")
        t_stat = ImageStat.Stat(t_ycc)
        r_stat = ImageStat.Stat(r_ycc)

        channels = list(t_ycc.split())
        matched_channels: list[Image.Image] = []
        for idx in range(3):
            t_mean = t_stat.mean[idx]
            r_mean = r_stat.mean[idx]
            t_std = max(4.0, t_stat.stddev[idx])
            r_std = max(4.0, r_stat.stddev[idx])
            # Clamp contrast ratio to avoid extreme stretching on flat frames
            ratio = max(0.65, min(1.45, r_std / t_std))
            lut: list[int] = []
            for v in range(256):
                transferred = (v - t_mean) * ratio + r_mean
                blended = v * (1.0 - alpha) + transferred * alpha
                lut.append(max(0, min(255, round(blended))))
            matched_channels.append(channels[idx].point(lut))

        merged = Image.merge("YCbCr", tuple(matched_channels)).convert("RGB")
        dest.parent.mkdir(parents=True, exist_ok=True)
        merged.save(dest, format="PNG")
    return dest


def conform_shot(path: Path, start_s: float, end_s: float) -> int:
    """Cut to cumulative frame boundaries before using the last frame as the next anchor."""
    meta = probe_video_metadata(path)
    fps = meta.get("fps")
    duration = meta.get("duration_ms")
    if not fps or not duration:
        raise MediaEngineError("No se pudo verificar la duración de la toma.")
    wanted = round(end_s * fps) - round(start_s * fps)
    actual = round(duration * fps / 1000)
    if wanted < 1 or actual < wanted - 1:
        raise MediaEngineError(f"Toma incompleta. Se recibieron {actual} de {wanted} cuadros.")
    if actual == wanted:
        return duration
    dest = path.with_name(f"{path.stem}_timed.mp4")
    try:
        # One boundary frame may be missing after interpolation. Never freeze a long tail.
        cmd = [find_ffmpeg_executable(), "-v", "error", "-y", "-i", str(path),
               "-an", "-vf", "tpad=stop_mode=clone:stop=1", "-frames:v", str(wanted),
               "-c:v", "libx264", "-preset", "fast", "-crf", "14", "-pix_fmt",
               "yuv420p", "-movflags", "+faststart", str(dest)]
        subprocess.run(cmd, check=True, timeout=120, capture_output=True)
        result = probe_video_metadata(dest).get("duration_ms")
        if not result or round(result * fps / 1000) != wanted:
            raise MediaEngineError("Duración de toma incorrecta después del recorte.")
        dest.replace(path)
        return result
    finally:
        dest.unlink(missing_ok=True)


def stitch_video_clips(
    clip_paths: list[Path],
    output_path: Path,
    *,
    temp_dir: Path | None = None,
    trim_tail_frames: int = 0,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Concatenate 2+ video clips into one seamless MP4 (lossless copy first, H.264 normalize fallback)."""
    if len(clip_paths) < 2:
        raise ValueError("Se requieren al menos 2 clips de video para unir una escena.")
    resolved_clips: list[Path] = []
    for raw in clip_paths:
        p = Path(raw)
        if not p.exists() or not p.is_file():
            raise FileNotFoundError(f"Clip de video no encontrado: {p}")
        if p.stat().st_size == 0:
            raise MediaEngineError(f"Clip de video vacío: {p.name}")
        resolved_clips.append(p.resolve())

    ffmpeg_exe = find_ffmpeg_executable()
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    list_dir = Path(temp_dir) if temp_dir is not None else dest.parent
    list_dir.mkdir(parents=True, exist_ok=True)
    concat_list = list_dir / f"kronos_concat_{uuid.uuid4().hex[:10]}.txt"

    # Check whether clips share identical resolution/fps for instant lossless stream copy
    # (when `trim_tail_frames > 0`, re-encode cleanly with exact trim so seam frames drop cleanly!)
    metas = [probe_video_metadata(p) for p in resolved_clips]
    first_w = metas[0].get("width")
    first_h = metas[0].get("height")
    first_fps = metas[0].get("fps")
    uniform_specs = (
        trim_tail_frames <= 0
        and first_w is not None
        and first_h is not None
        and all(
            m.get("width") == first_w and m.get("height") == first_h and m.get("fps") == first_fps
            for m in metas
        )
    )

    try:
        lines = []
        for p in resolved_clips:
            escaped = str(p).replace("\\", "/").replace("'", "'\\''")
            lines.append(f"file '{escaped}'")
        concat_list.write_text("\n".join(lines) + "\n", encoding="utf-8")

        reencoded = False
        if uniform_specs:
            cmd_copy = [
                ffmpeg_exe,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "concat",
                "-safe",
                "0",
                "-i",
                str(concat_list),
                "-c",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ]
            proc = subprocess.run(cmd_copy, capture_output=True, text=True, timeout=timeout_sec, check=False)
            if proc.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
                uniform_specs = False

        if not uniform_specs:
            reencoded = True
            target_w = first_w or 768
            target_h = first_h or 448
            target_fps = first_fps or 16
            cmd_norm: list[str] = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y"]
            for p in resolved_clips:
                cmd_norm.extend(["-i", str(p)])
            vf_parts: list[str] = []
            for i in range(len(resolved_clips)):
                trim_expr = ""
                if trim_tail_frames > 0 and i < len(resolved_clips) - 1:
                    clip_dur_ms = metas[i].get("duration_ms") or 0
                    clip_fps = metas[i].get("fps") or target_fps
                    if clip_dur_ms > 500 and clip_fps > 0:
                        end_s = max(0.25, (clip_dur_ms / 1000.0) - (trim_tail_frames / float(clip_fps)))
                        trim_expr = f"trim=0:{end_s:.3f},setpts=PTS-STARTPTS,"
                vf_parts.append(
                    f"[{i}:v]{trim_expr}scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                    f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,fps={target_fps},setsar=1[v{i}]"
                )
            concat_inputs = "".join(f"[v{i}]" for i in range(len(resolved_clips)))
            filter_complex = ";".join(vf_parts) + f";{concat_inputs}concat=n={len(resolved_clips)}:v=1:a=0[vout]"
            cmd_norm.extend(
                [
                    "-filter_complex",
                    filter_complex,
                    "-map",
                    "[vout]",
                    "-c:v",
                    "libx264",
                    "-preset",
                    "fast",
                    "-crf",
                    "15",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    str(dest),
                ]
            )
            proc2 = subprocess.run(cmd_norm, capture_output=True, text=True, timeout=timeout_sec, check=False)
            if proc2.returncode != 0 or not dest.exists() or dest.stat().st_size == 0:
                dest.unlink(missing_ok=True)
                err = (proc2.stderr or proc2.stdout or "sin salida válida").strip()
                raise MediaEngineError(f"ffmpeg no pudo unir los clips de video: {err}")
    except subprocess.TimeoutExpired as exc:
        dest.unlink(missing_ok=True)
        raise MediaEngineError(
            f"Tiempo de espera agotado ({timeout_sec}s) al unir los clips de video."
        ) from exc
    finally:
        concat_list.unlink(missing_ok=True)

    out_meta = probe_video_metadata(dest)
    return {
        "output_path": dest,
        "clip_count": len(resolved_clips),
        "reencoded": reencoded,
        "size_bytes": dest.stat().st_size,
        "width": out_meta.get("width") or first_w,
        "height": out_meta.get("height") or first_h,
        "fps": out_meta.get("fps") or first_fps or 16,
        "duration_ms": out_meta.get("duration_ms"),
    }


def apply_cinematic_video_finish(
    video_path: Path,
    *,
    grain_strength: int = 4,
    sharpen_amount: float = 0.35,
    timeout_sec: float = 60.0,
) -> bool:
    """Apply subtle photographic grain + luma micro-sharpen in-place to remove plastic AI sheen.

    Safe no-op (returns False) on tiny synthetic stubs or if `ffmpeg` fails, never corrupting `video_path`.
    """
    src = Path(video_path)
    if not src.exists() or not src.is_file() or src.stat().st_size < 2048:
        return False
    ffmpeg_exe = shutil.which("ffmpeg")
    if not ffmpeg_exe:
        return False

    tmp_out = src.with_name(f"{src.stem}_cine_{uuid.uuid4().hex[:8]}{src.suffix}")
    vf_chain = (
        f"unsharp=3:3:{sharpen_amount:.2f}:3:3:0.0,"
        f"noise=alls={max(1, min(12, int(grain_strength)))}:allf=t+u"
    )
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-vf",
        vf_chain,
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(tmp_out),
    ]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout_sec,
            check=False,
        )
        if proc.returncode != 0 or not tmp_out.exists() or tmp_out.stat().st_size < 1024:
            tmp_out.unlink(missing_ok=True)
            return False
        tmp_out.replace(src)
        return True
    except (OSError, subprocess.TimeoutExpired):
        tmp_out.unlink(missing_ok=True)
        return False


_STALE_TEMP_PREFIXES: tuple[str, ...] = (
    "audio_",
    "director_",
    "upscale_",
    "postedit_",
    "comfy_",
    "tmp",
)


def cleanup_stale_temp_entries(
    temp_dir: Path,
    *,
    max_age_hours: float = 2.0,
) -> int:
    """Safely prune orphaned KRONOS temp directories/files older than `max_age_hours`.

    Skips entries currently locked by running processes without raising.
    """
    root = Path(temp_dir)
    if not root.exists() or not root.is_dir():
        return 0
    cutoff = time.time() - max(0.0, float(max_age_hours)) * 3600.0
    removed = 0
    for entry in root.iterdir():
        name = entry.name
        is_managed = (
            name.startswith(_STALE_TEMP_PREFIXES)
            or name.endswith("_voices")
            or "_cine_" in name
            or "_mux_" in name
        )
        if not is_managed:
            continue
        try:
            if entry.stat().st_mtime > cutoff:
                continue
            if entry.is_dir():
                shutil.rmtree(entry, ignore_errors=False)
            else:
                entry.unlink(missing_ok=True)
            removed += 1
        except OSError:
            continue
    return removed

