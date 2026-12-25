"""Async client invoking the isolated GPU MuseTalk 1.5 lip-sync worker subprocess (zero VRAM leak)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.image_engine.video_utils import probe_video_metadata

LIPSYNC_WORKER_PATH = Path(__file__).resolve().parent / "lipsync_worker.py"


class LocalLipSyncClient:
    """Runs MuseTalk 1.5 fp16 lip-sync inside the isolated runtime venv subprocess."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def musetalk_dir(self) -> Path:
        return self.settings.comfyui_models_root / "lipsync" / "musetalk_v15"

    @property
    def face_yolo_path(self) -> Path:
        return self.settings.comfyui_models_root / "ultralytics" / "bbox" / "face_yolov8m.pt"

    @property
    def landmark_onnx_path(self) -> Path:
        return (
            self.settings.comfyui_models_root
            / "lipsync"
            / "insightface"
            / "models"
            / "buffalo_l"
            / "2d106det.onnx"
        )

    @property
    def upscale_model_path(self) -> Path:
        return (
            self.settings.comfyui_models_root
            / "upscale_models"
            / self.settings.video_upscale_model
        )

    @property
    def face_restorer_path(self) -> Path:
        return (
            self.settings.comfyui_models_root
            / "lipsync"
            / "gfpgan"
            / self.settings.lipsync_face_restorer
        )

    def detect_capabilities(self) -> dict[str, Any]:
        py_ok = self.runtime_python.exists()
        unet_ok = (self.musetalk_dir / "musetalkV15" / "unet.pth").exists()
        cfg_ok = (self.musetalk_dir / "musetalkV15" / "musetalk.json").exists()
        vae_ok = (self.musetalk_dir / "sd-vae-ft-mse" / "diffusion_pytorch_model.safetensors").exists()
        whisper_ok = (self.musetalk_dir / "whisper-tiny" / "model.safetensors").exists()
        yolo_ok = self.face_yolo_path.exists()
        landmarks_ok = self.landmark_onnx_path.exists()
        restorer_ok = self.face_restorer_path.exists()
        available = bool(py_ok and unet_ok and cfg_ok and vae_ok and whisper_ok and yolo_ok)
        return {
            "available": available,
            "engine": "musetalk_v15",
            "unet_ready": unet_ok and cfg_ok,
            "vae_ready": vae_ok,
            "whisper_ready": whisper_ok,
            "face_detector_ready": yolo_ok,
            "landmarks_106_ready": landmarks_ok,
            "face_restorer_ready": restorer_ok,
            "musetalk_dir": str(self.musetalk_dir),
        }

    async def sync_video(
        self,
        *,
        video_path: Path,
        speech_wav_path: Path,
        output_path: Path,
        active_intervals: list[tuple[float, float]] | None = None,
        batch_size: int = 8,
        timeout_sec: float | None = None,
        full_frame_upscale: bool = False,
        shot_starts: list[float] | None = None,
        speakers: list[tuple[str, str]] | None = None,
        opening: Path | None = None,
        anchors: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        """Synchronize visible character lips in `video_path` to `speech_wav_path` using MuseTalk 1.5."""
        caps = self.detect_capabilities()
        if not caps["available"]:
            return {"synced": False, "reason": "lipsync_weights_unavailable"}
        if not video_path.exists() or not speech_wav_path.exists():
            return {"synced": False, "reason": "missing_input_media"}

        if timeout_sec is None:
            meta = await asyncio.to_thread(probe_video_metadata, video_path)
            duration = (meta.get("duration_ms") or 0) / 1000
            timeout_sec = max(240, 120 + duration * (meta.get("fps") or 32) * 0.65)
            if self.settings.kronos_kaggle:
                timeout_sec *= 4  # CPU MuseTalk
        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as td:
            td_path = Path(td)
            job_file = td_path / "lipsync_job.json"
            res_file = td_path / "lipsync_result.json"

            upscale_p = self.upscale_model_path
            restorer_p = self.face_restorer_path
            payload = {
                "video_path": str(video_path),
                "speech_wav_path": str(speech_wav_path),
                "output_path": str(output_path),
                "musetalk_dir": str(self.musetalk_dir),
                "face_yolo_path": str(self.face_yolo_path),
                "landmark_onnx_path": str(self.landmark_onnx_path) if caps["landmarks_106_ready"] else None,
                "upscale_model_path": str(upscale_p) if upscale_p.exists() else None,
                "face_restorer_path": str(restorer_p) if restorer_p.exists() else None,
                "active_intervals": [[float(a), float(b)] for a, b in (active_intervals or [])],
                "batch_size": int(batch_size),
                "full_frame_upscale": full_frame_upscale,
                "shot_starts": shot_starts or [],
                "identity_models": str(self.settings.data_path / "identity"),
                "speakers": speakers or [],
                "opening": str(opening) if opening else None,
                "anchors": anchors or {},
            }
            job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(LIPSYNC_WORKER_PATH),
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
                raise RuntimeError(f"Lip-sync worker timed out after {timeout_sec}s") from exc

            if proc.returncode != 0 or not res_file.exists():
                err_txt = stderr_bytes.decode("utf-8", errors="ignore").strip()[-400:]
                raise RuntimeError(f"Lip-sync worker failed (rc={proc.returncode}): {err_txt}")

            data = json.loads(res_file.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise RuntimeError(f"Lip-sync worker error: {data.get('error')}")
            return data
