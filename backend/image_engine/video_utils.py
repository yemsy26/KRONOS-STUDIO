"""Clean ffmpeg utilities for video scene continuation (exact last-frame extraction)."""

from __future__ import annotations

import shutil
import subprocess
import tempfile
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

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
