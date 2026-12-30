"""Async client invoking the isolated GPU multi-voice TTS worker subprocess (zero VRAM leak)."""

from __future__ import annotations

import asyncio
import json
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.audio_engine.audio_director import AudioScript
from backend.config import Settings, get_settings
from backend.image_engine.video_utils import find_ffmpeg_executable

WORKER_SCRIPT_PATH = Path(__file__).resolve().parent / "tts_worker.py"


class SynthesizedLine(BaseModel):
    """Single synthesized realistic speech WAV aligned to a timeline timestamp."""

    index: int
    speaker_id: str
    wav_path: Path
    sample_rate: int
    duration_s: float
    start_s: float
    text: str = ""
    on_camera: bool = False
    engine: str = "qwen3_tts_voicedesign"
    voice_check: dict[str, Any] = Field(default_factory=dict)


class LocalTTSClient:
    """Runs `Qwen3-TTS-12Hz-1.7B-VoiceDesign` inside the isolated runtime venv subprocess."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def qwen_tts_dir(self) -> Path:
        return self.settings.comfyui_models_root / "tts" / "qwen3_tts_voicedesign"

    @property
    def qwen_base_dir(self) -> Path:
        return self.settings.comfyui_models_root / "tts" / "qwen3_tts_base"

    @property
    def f5_spanish_dir(self) -> Path:
        return self.settings.comfyui_models_root / "tts" / "f5_spanish"

    @property
    def f5_spanish_ckpt(self) -> Path:
        return self.f5_spanish_dir / "model_1250000.safetensors"

    @property
    def f5_spanish_vocab(self) -> Path:
        return self.f5_spanish_dir / "vocab.txt"

    @property
    def f5_vocos_dir(self) -> Path:
        return self.f5_spanish_dir / "vocos"

    def detect_capabilities(self) -> dict[str, Any]:
        py_ok = self.runtime_python.exists()
        qwen_ready = py_ok and (self.qwen_tts_dir / "model.safetensors").exists()
        qwen_base_ready = py_ok and (self.qwen_base_dir / "model.safetensors").exists()
        vocos_ok = self.f5_vocos_dir.exists() and (
            (self.f5_vocos_dir / "pytorch_model.bin").exists()
            or (self.f5_vocos_dir / "model.safetensors").exists()
        )
        f5_ready = py_ok and self.f5_spanish_ckpt.exists() and self.f5_spanish_vocab.exists() and vocos_ok
        return {
            "available": qwen_ready or qwen_base_ready or f5_ready,
            "qwen3_voicedesign_ready": qwen_ready,
            "qwen3_voiceclone_ready": qwen_base_ready,
            "f5_spanish_ready": f5_ready,
            "runtime_python": str(self.runtime_python),
            "qwen_tts_dir": str(self.qwen_tts_dir),
            "qwen_base_dir": str(self.qwen_base_dir),
            "f5_spanish_dir": str(self.f5_spanish_dir),
        }

    async def synthesize_script(
        self,
        *,
        script: AudioScript,
        output_dir: Path,
        voice_references: dict[str, dict[str, str]] | None = None,
        timeout_sec: float | None = None,
        fast_batch_mode: bool = False,
        repair_attempt: int = 0,
        prefer_qwen_clone: bool = False,
    ) -> list[SynthesizedLine]:
        """Synthesize all dialogue lines in `script` into WAV files inside `output_dir`."""
        if not script.dialogue_lines:
            return []
        if timeout_sec is None:
            words = sum(len(line.text.split()) for line in script.dialogue_lines)
            timeout_sec = max(240, 120 + 5 * words + 16 * len(script.dialogue_lines))
            if self.settings.kronos_kaggle:
                timeout_sec *= 3  # CPU synthesis
        caps = self.detect_capabilities()
        if not caps["available"]:
            return []

        output_dir.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(dir=str(output_dir)) as td:
            td_path = Path(td)
            job_file = td_path / "tts_job.json"
            res_file = td_path / "tts_result.json"

            lines_payload: list[dict[str, Any]] = []
            for idx, line in enumerate(script.dialogue_lines):
                wav_dest = output_dir / f"voice_{idx:02d}_{line.speaker_id}.wav"
                lines_payload.append(
                    {
                        "index": idx,
                        "speaker_id": line.speaker_id,
                        "text": line.text,
                        "start_s": line.start_s,
                        "emotion": line.emotion,
                        "output_wav": str(wav_dest),
                    }
                )

            job_payload = {
                "qwen_model_dir": str(self.qwen_tts_dir),
                "qwen_base_dir": str(self.qwen_base_dir),
                "prefer_qwen_clone": bool(prefer_qwen_clone),
                "ffmpeg_exe": find_ffmpeg_executable(),
                "f5_spanish_ckpt": str(self.f5_spanish_ckpt),
                "f5_spanish_vocab": str(self.f5_spanish_vocab),
                "f5_vocos_dir": str(self.f5_vocos_dir),
                "voice_references": voice_references or {},
                "fast_batch_mode": bool(fast_batch_mode),
                "repair": bool(repair_attempt > 0),
                "repair_attempt": int(repair_attempt),
                "cast": [c.model_dump() for c in script.cast],
                "lines": lines_payload,
            }
            job_file.write_text(json.dumps(job_payload, ensure_ascii=False), encoding="utf-8")

            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(WORKER_SCRIPT_PATH),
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
                raise RuntimeError(f"TTS worker timed out after {timeout_sec}s") from exc

            if not res_file.exists():
                err_txt = stderr_bytes.decode("utf-8", errors="ignore").strip()[-400:]
                raise RuntimeError(f"TTS worker failed (rc={proc.returncode}): {err_txt}")

            data = json.loads(res_file.read_text(encoding="utf-8"))
            if proc.returncode or not data.get("ok"):
                raise RuntimeError(f"TTS worker error: {data.get('error')}")

            synthesized: list[SynthesizedLine] = []
            for row in data.get("lines") or []:
                wav_p = Path(str(row["output_wav"]))
                idx = int(row["index"])
                line_on_cam = (
                    bool(script.dialogue_lines[idx].on_camera)
                    if 0 <= idx < len(script.dialogue_lines)
                    else False
                )
                line_text = (
                    str(script.dialogue_lines[idx].text).strip()
                    if 0 <= idx < len(script.dialogue_lines)
                    else ""
                )
                if wav_p.exists() and wav_p.stat().st_size > 44:
                    synthesized.append(
                        SynthesizedLine(
                            index=idx,
                            speaker_id=str(row["speaker_id"]),
                            wav_path=wav_p,
                            sample_rate=int(row["sample_rate"]),
                            duration_s=float(row["duration_s"]),
                            start_s=float(row["start_s"]),
                            text=line_text,
                            on_camera=line_on_cam,
                            engine=str(row.get("engine") or "qwen3_tts_voicedesign"),
                            voice_check=row.get("voice_check", {}),
                        )
                    )
            return synthesized
