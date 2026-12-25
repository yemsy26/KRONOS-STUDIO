"""Isolated GPU neural 2x HD/1080p video upscaler worker (spandrel SPAN fp16, zero VRAM leak).

Executed inside `C:\\EstudioCineIA_Runtime\\venv\\Scripts\\python.exe` by `LocalVideoUpscalerClient`.
Upscales Wan 2.2 clips cleanly with `2xNomosUni_span_multijpg_ldl.safetensors` (DoF-preserving LDL SPAN,
~1 GB peak VRAM, ~11.5 FPS on RTX 4060) and streams frames straight into FFmpeg H.264 MP4 without
temporary PNG disk I/O (optionally copying an existing audio track losslessly).
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import spandrel
import torch


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (
        Path(r"C:\EstudioCineIA_Runtime\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ):
        if cand.exists():
            return str(cand)
    raise RuntimeError("ffmpeg executable not found in PATH.")


def _even(val: int) -> int:
    return max(2, int(val) - (int(val) % 2))


def _compute_target_size(src_w: int, src_h: int, scale: int, max_long_edge: int) -> tuple[int, int]:
    raw_w = src_w * scale
    raw_h = src_h * scale
    longest = max(raw_w, raw_h)
    if max_long_edge > 0 and longest > max_long_edge:
        ratio = max_long_edge / float(longest)
        return _even(round(raw_w * ratio)), _even(round(raw_h * ratio))
    return _even(raw_w), _even(raw_h)


def _upscale_tensor_tiled(
    model: torch.nn.Module,
    img_t: torch.Tensor,
    scale: int,
    tile_size: int = 512,
    overlap: int = 32,
) -> torch.Tensor:
    """Memory-safe tiled inference fallback for large inputs (`max(w, h) > 1024`)."""
    b, c, h, w = img_t.shape
    out = torch.zeros((b, c, h * scale, w * scale), device=img_t.device, dtype=img_t.dtype)
    weight = torch.zeros((1, 1, h * scale, w * scale), device=img_t.device, dtype=img_t.dtype)

    ys = list(range(0, h, tile_size - overlap))
    xs = list(range(0, w, tile_size - overlap))
    for y0 in ys:
        y1 = min(h, y0 + tile_size)
        y0_adj = max(0, y1 - tile_size)
        for x0 in xs:
            x1 = min(w, x0 + tile_size)
            x0_adj = max(0, x1 - tile_size)
            tile = img_t[:, :, y0_adj:y1, x0_adj:x1]
            pred = model(tile)
            oy0, oy1 = y0_adj * scale, y1 * scale
            ox0, ox1 = x0_adj * scale, x1 * scale
            out[:, :, oy0:oy1, ox0:ox1] += pred
            weight[:, :, oy0:oy1, ox0:ox1] += 1.0
    return out / weight.clamp(min=1.0)


def run_job(job_path: Path, result_path: Path) -> None:
    t0 = time.perf_counter()
    job: dict[str, Any] = json.loads(job_path.read_text(encoding="utf-8"))
    video_path = Path(job["video_path"])
    output_path = Path(job["output_path"])
    model_path = Path(job["model_path"])
    max_long_edge = int(job.get("max_long_edge", 1920))
    preserve_audio = bool(job.get("preserve_audio", False))
    rain_level = int(job.get("rain_level", 0))
    rain_only = bool(job.get("rain_only") and rain_level)
    crf = max(14, min(23, int(job.get("crf", 15))))

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not rain_only and not model_path.exists():
        raise FileNotFoundError(f"Upscale model not found: {model_path}")

    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 24.0
    src_w = round(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    src_h = round(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if src_w <= 0 or src_h <= 0:
        cap.release()
        raise RuntimeError(f"Invalid video dimensions: {src_w}x{src_h}")

    rain = None
    if rain_level:
        if __package__:
            from .rain import Rain
        else:
            from rain import Rain
        rain = Rain(src_w, src_h, fps, rain_level, Path(job["face_model"]))
    device_str = "cuda:0" if not rain_only and torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    use_fp16 = device.type == "cuda"

    desc = None if rain_only else spandrel.ModelLoader(device="cpu").load_from_file(str(model_path))
    scale = max(1, int(desc.scale)) if desc else 1
    model = desc.model.eval().to(device) if desc else None
    if use_fp16:
        model = model.half()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    out_w, out_h = (src_w, src_h) if rain_only else _compute_target_size(src_w, src_h, scale, max_long_edge)
    expected_frames = round(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    needs_resize = (out_w != src_w * scale) or (out_h != src_h * scale)
    use_tiling = max(src_w, src_h) > 1024

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    cmd: list[str] = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{out_w}x{out_h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
    ]
    if preserve_audio:
        cmd.extend(["-i", str(video_path), "-map", "0:v:0", "-map", "1:a?", "-c:a", "copy"])
    cmd.extend(
        [
            "-c:v",
            "libx264",
            "-crf",
            str(crf),
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
    )

    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    frames_processed = 0
    try:
        with torch.no_grad():
            while True:
                ok, frame_bgr = cap.read()
                if not ok:
                    break
                if rain:
                    frame_bgr = rain.apply(frame_bgr, frames_processed)
                if rain_only:
                    proc.stdin.write(memoryview(frame_bgr))
                    frames_processed += 1
                    continue
                rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
                t_in = (
                    torch.from_numpy(rgb)
                    .to(device=device, non_blocking=True)
                    .permute(2, 0, 1)
                    .unsqueeze(0)
                    .to(dtype=torch.float16 if use_fp16 else torch.float32)
                    / 255.0
                )
                if use_tiling:
                    t_out = _upscale_tensor_tiled(model, t_in, scale=scale)
                else:
                    t_out = model(t_in)
                out_rgb = (
                    t_out.squeeze(0)
                    .clamp(0.0, 1.0)
                    .mul(255.0)
                    .round()
                    .to(dtype=torch.uint8)
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                out_bgr = cv2.cvtColor(out_rgb, cv2.COLOR_RGB2BGR)
                if needs_resize:
                    out_bgr = cv2.resize(out_bgr, (out_w, out_h), interpolation=cv2.INTER_AREA)
                proc.stdin.write(out_bgr.tobytes())
                frames_processed += 1
        proc.stdin.close()
    except BrokenPipeError:
        pass
    finally:
        cap.release()
        if not proc.stdin.closed:
            proc.stdin.close()
        proc.stdin = None

    _, err_bytes = proc.communicate(timeout=180)
    vram_peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if frames_processed == 0 or proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
        err_msg = err_bytes.decode("utf-8", errors="ignore").strip()[-400:]
        raise RuntimeError(f"FFmpeg encode failed during upscale (rc={proc.returncode}): {err_msg}")

    if rain and expected_frames > 0 and expected_frames != frames_processed:
        raise RuntimeError("Incomplete video after rain pass")
    result_path.write_text(
        json.dumps(
            {
                "ok": True,
                "upscaled": not rain_only,
                "rain_level": rain_level,
                "model_name": model_path.name if desc else "",
                "architecture": str(desc.architecture.name) if desc else "",
                "scale": scale,
                "source_width": src_w,
                "source_height": src_h,
                "width": out_w,
                "height": out_h,
                "fps": round(fps, 3),
                "frames_total": frames_processed,
                "vram_peak_mb": vram_peak_mb,
                "elapsed_s": round(time.perf_counter() - t0, 2),
                "output_path": str(output_path),
            }
        ),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: upscale_worker.py <job.json> <result.json>", file=sys.stderr)
        sys.exit(2)
    job_p = Path(sys.argv[1])
    res_p = Path(sys.argv[2])
    try:
        run_job(job_p, res_p)
    except Exception as exc:  # noqa: BLE001
        res_p.write_text(
            json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}),
            encoding="utf-8",
        )
        print(f"UPSCALE WORKER ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
