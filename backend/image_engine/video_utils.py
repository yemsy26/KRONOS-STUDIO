"""Clean ffmpeg utilities for video scene continuation (exact last-frame extraction)."""

from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image, UnidentifiedImageError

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


def stitch_video_clips(
    clip_paths: list[Path],
    output_path: Path,
    *,
    temp_dir: Path | None = None,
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
    metas = [probe_video_metadata(p) for p in resolved_clips]
    first_w = metas[0].get("width")
    first_h = metas[0].get("height")
    first_fps = metas[0].get("fps")
    uniform_specs = (
        first_w is not None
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
            vf_parts = [
                f"[{i}:v]scale={target_w}:{target_h}:force_original_aspect_ratio=decrease,"
                f"pad={target_w}:{target_h}:(ow-iw)/2:(oh-ih)/2,fps={target_fps},setsar=1[v{i}]"
                for i in range(len(resolved_clips))
            ]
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
                    "veryfast",
                    "-crf",
                    "18",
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

