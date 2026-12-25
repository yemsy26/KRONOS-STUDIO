"""Async client invoking the isolated GPU Ditto TalkingHead 3D avatar worker subprocess."""

from __future__ import annotations

import asyncio
import json
import tempfile
import wave
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings

DITTO_WORKER_PATH = Path(__file__).resolve().parent / "ditto_worker.py"


class LocalDittoAvatarClient:
    """Animates a portrait with natural head motion, blinking, eyebrows & lips via Ditto TalkingHead."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def ditto_dir(self) -> Path:
        return self.settings.comfyui_models_root / "lipsync" / "ditto_talkinghead"

    @property
    def cfg_pkl(self) -> Path:
        return self.ditto_dir / "checkpoints" / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl"

    @property
    def data_root(self) -> Path:
        return self.ditto_dir / "checkpoints" / "ditto_pytorch"

    def detect_capabilities(self) -> dict[str, Any]:
        py_ok = self.runtime_python.exists()
        sdk_ok = (self.ditto_dir / "stream_pipeline_offline.py").exists()
        cfg_ok = self.cfg_pkl.exists()
        lmdm_ok = (self.data_root / "models" / "lmdm_v0.4_hubert.pth").exists()
        dec_ok = (self.data_root / "models" / "decoder.pth").exists()
        hubert_ok = (self.data_root / "aux_models" / "hubert_streaming_fix_kv.onnx").exists()
        available = bool(py_ok and sdk_ok and cfg_ok and lmdm_ok and dec_ok and hubert_ok)
        return {
            "available": available,
            "engine": "ditto_talkinghead",
            "sdk_ready": sdk_ok,
            "cfg_ready": cfg_ok,
            "models_ready": lmdm_ok and dec_ok and hubert_ok,
            "ditto_dir": str(self.ditto_dir),
        }

    @staticmethod
    def _wav_duration_s(wav_path: Path) -> float:
        try:
            with wave.open(str(wav_path), "rb") as wf:
                sr = wf.getframerate() or 16000
                return float(wf.getnframes()) / float(sr)
        except (OSError, wave.Error):
            return 10.0

    async def animate_portrait(
        self,
        *,
        portrait_path: Path,
        speech_wav_path: Path,
        output_path: Path,
        max_size: int = 1280,
        sampling_timesteps: int = 40,
        seed: int = 1024,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        """Animate `portrait_path` directly from `speech_wav_path` (full head, blinks, brows & lips)."""
        caps = self.detect_capabilities()
        if not caps["available"]:
            return {"animated": False, "reason": "ditto_weights_unavailable"}
        if not portrait_path.exists() or not speech_wav_path.exists():
            return {"animated": False, "reason": "missing_input_media"}

        if timeout_sec is None:
            dur = self._wav_duration_s(speech_wav_path)
            timeout_sec = max(180.0, 90.0 + dur * 8.0)

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as td:
            td_path = Path(td)
            job_file = td_path / "ditto_job.json"
            res_file = td_path / "ditto_result.json"

            payload = {
                "ditto_dir": str(self.ditto_dir),
                "cfg_pkl": str(self.cfg_pkl),
                "data_root": str(self.data_root),
                "portrait_path": str(portrait_path),
                "speech_wav_path": str(speech_wav_path),
                "output_path": str(output_path),
                "max_size": int(max_size),
                "sampling_timesteps": int(sampling_timesteps),
                "seed": int(seed),
            }
            job_file.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(DITTO_WORKER_PATH),
                str(job_file),
                str(res_file),
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            try:
                _stdout, stderr_bytes = await asyncio.wait_for(
                    proc.communicate(), timeout=timeout_sec
                )
            except TimeoutError as exc:
                proc.kill()
                await proc.wait()
                raise RuntimeError(f"Ditto worker timed out after {timeout_sec:.0f}s") from exc

            if proc.returncode != 0 or not res_file.exists():
                err_txt = stderr_bytes.decode("utf-8", errors="ignore").strip()[-500:]
                raise RuntimeError(f"Ditto worker failed (rc={proc.returncode}): {err_txt}")

            data = json.loads(res_file.read_text(encoding="utf-8"))
            if not output_path.exists() or output_path.stat().st_size < 1024:
                return {"animated": False, "reason": "empty_output"}
            return data
