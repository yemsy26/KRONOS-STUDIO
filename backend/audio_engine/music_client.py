"""Async client invoking the isolated GPU `MusicGen-Stereo-Medium` soundtrack subprocess (zero VRAM leak)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings

MUSIC_WORKER_PATH = Path(__file__).resolve().parent / "music_worker.py"


class LocalMusicClient:
    """Runs `facebook/musicgen-stereo-medium` (32 kHz stereo fp16) inside an isolated GPU subprocess."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def model_dir(self) -> Path:
        return self.settings.comfyui_models_root / "music" / self.settings.music_model_dir

    def detect_capabilities(self) -> dict[str, Any]:
        py_ok = self.runtime_python.exists()
        weights = self.model_dir / "model.safetensors"
        model_ok = weights.exists() and weights.stat().st_size > 100_000
        return {
            "available": bool(py_ok and model_ok),
            "engine": "musicgen_stereo_medium",
            "model_dir": str(self.model_dir),
            "runtime_python": str(self.runtime_python),
        }

    async def generate_soundtrack(
        self,
        *,
        prompt: str,
        duration_s: float,
        output_path: Path,
        seed: int | None = None,
        guidance_scale: float = 3.0,
        timeout_sec: float = 240.0,
    ) -> dict[str, Any]:
        """Generate a pure instrumental stereo WAV soundtrack inside an isolated GPU subprocess."""
        caps = self.detect_capabilities()
        if not caps["available"]:
            return {"generated": False, "reason": "music_model_unavailable"}

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as td:
            td_path = Path(td)
            job_file = td_path / "music_job.json"
            res_file = td_path / "music_result.json"

            payload: dict[str, Any] = {
                "model_dir": str(self.model_dir),
                "output_wav": str(output_path),
                "prompt": str(prompt or "").strip(),
                "duration_s": max(2.0, float(duration_s)),
                "guidance_scale": float(guidance_scale),
            }
            if seed is not None:
                payload["seed"] = int(seed)
            job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(MUSIC_WORKER_PATH),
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
                raise RuntimeError(f"Music worker timed out after {timeout_sec}s") from exc

            if proc.returncode != 0 or not res_file.exists():
                err_txt = stderr_bytes.decode("utf-8", errors="ignore").strip()[-400:]
                raise RuntimeError(f"Music worker failed (rc={proc.returncode}): {err_txt}")

            data = json.loads(res_file.read_text(encoding="utf-8"))
            if not data.get("ok"):
                raise RuntimeError(f"Music worker error: {data.get('error')}")
            return data
