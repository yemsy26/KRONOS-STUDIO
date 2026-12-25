"""Async client invoking the isolated GPU 2x SPAN HD/1080p video upscaler subprocess (zero VRAM leak)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.image_engine.video_utils import probe_video_metadata
from backend.kaggle import run_worker

UPSCALE_WORKER_PATH = Path(__file__).resolve().parent / "upscale_worker.py"

SKIP_UPSCALE_CUES: tuple[str, ...] = (
    "sin reescalar",
    "no reescalar",
    "sin upscale",
    "no upscale",
    "baja resolución",
    "baja resolucion",
    "borrador rápido",
    "borrador rapido",
    "low res",
    "draft only",
)


def should_auto_upscale_video(
    user_prompt: str,
    *,
    width: int | None,
    height: int | None,
    enabled_by_config: bool = True,
    max_source_long_edge: int = 1440,
) -> bool:
    """Decide autonomously whether a newly generated video should receive 2x HD/1080p neural upscaling."""
    if not enabled_by_config:
        return False
    low = f" {(user_prompt or '').lower()} "
    if any(cue in low for cue in SKIP_UPSCALE_CUES):
        return False
    longest = max(int(width or 0), int(height or 0))
    return longest < max_source_long_edge


class LocalVideoUpscalerClient:
    """Runs `2xNomosUni_span_multijpg_ldl.safetensors` inside an isolated runtime GPU subprocess."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def model_path(self) -> Path:
        primary = self.settings.comfyui_models_root / "upscale_models" / self.settings.video_upscale_model
        if primary.exists():
            return primary
        fallback = self.settings.comfyui_root / "models" / "upscale_models" / self.settings.video_upscale_model
        return fallback if fallback.exists() else primary

    def detect_capabilities(self) -> dict[str, Any]:
        py_ok = self.runtime_python.exists()
        model_p = self.model_path
        model_ok = model_p.exists() and model_p.stat().st_size > 100_000
        return {
            "available": bool(py_ok and model_ok),
            "engine": "span_2x_fp16",
            "model_name": model_p.name,
            "model_path": str(model_p),
            "runtime_python": str(self.runtime_python),
        }

    async def upscale_video(
        self,
        *,
        video_path: Path,
        output_path: Path,
        max_long_edge: int = 1920,
        preserve_audio: bool = False,
        crf: int = 15,
        rain_level: int = 0,
        rain_only: bool = False,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Upscale `video_path` 2x (capped at `max_long_edge`) in an isolated GPU subprocess."""
        caps = self.detect_capabilities()
        if not caps["available"] and not (rain_level and rain_only):
            return {"upscaled": False, "reason": "upscale_model_unavailable"}
        if not video_path.exists() or video_path.stat().st_size < 1024:
            return {"upscaled": False, "reason": "missing_or_empty_video"}

        if timeout_sec is None:
            meta = await asyncio.to_thread(probe_video_metadata, video_path)
            timeout_sec = max(300, 90 + (meta.get("duration_ms") or 0) / 1000 * (meta.get("fps") or 32) / 4)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as td:
            td_path = Path(td)
            job_file = td_path / "upscale_job.json"
            res_file = td_path / "upscale_result.json"

            payload = {
                "video_path": str(video_path),
                "output_path": str(output_path),
                "model_path": str(self.model_path),
                "max_long_edge": int(max_long_edge),
                "preserve_audio": bool(preserve_audio),
                "crf": int(crf),
                "rain_level": rain_level,
                "rain_only": rain_only,
                "face_model": str(self.settings.data_path / "identity" / "face_detection_yunet_2023mar.onnx"),
            }
            if self.settings.kronos_kaggle and not rain_only:
                for key in ("video_path", "output_path", "model_path", "face_model"):
                    del payload[key]
                return await run_worker("upscale", payload, output_path, timeout_sec, video_path)
            job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(UPSCALE_WORKER_PATH),
                str(job_file),
                str(res_file),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _stdout, stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
            except TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise RuntimeError(f"Video upscaler timed out after {timeout_sec}s") from exc

            if proc.returncode != 0 or not res_file.exists():
                err_txt = stderr_bytes.decode("utf-8", errors="ignore").strip()[-400:]
                raise RuntimeError(f"Video upscaler failed (rc={proc.returncode}): {err_txt}")

            data = json.loads(res_file.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise RuntimeError(f"Video upscaler error: {data.get('error')}")
            return data
