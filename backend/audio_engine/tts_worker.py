"""Isolated GPU TTS worker run inside the runtime venv (`Qwen3-TTS-12Hz-1.7B-VoiceDesign` + F5 fallback).

Invoked as a short-lived subprocess so Windows reclaims 100% of VRAM/RAM immediately upon exit.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any


def _speaker_seed(speaker_id: str) -> int:
    digest = hashlib.sha256(speaker_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_000_000_000 + 1


def _run_qwen3_voice_design(job: dict[str, Any]) -> dict[str, Any]:
    import soundfile as sf
    import torch
    from qwen_tts import Qwen3TTSModel

    model_dir = str(job["qwen_model_dir"])
    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32

    model = Qwen3TTSModel.from_pretrained(
        model_dir,
        device_map=device,
        dtype=dtype,
        attn_implementation="sdpa",
    )

    cast_map: dict[str, dict[str, str]] = {
        str(c["speaker_id"]): c for c in (job.get("cast") or [])
    }
    results: list[dict[str, Any]] = []
    for item in job.get("lines") or []:
        sid = str(item["speaker_id"])
        text = str(item["text"]).strip()
        out_wav = Path(str(item["output_wav"]))
        out_wav.parent.mkdir(parents=True, exist_ok=True)
        cast_info = cast_map.get(sid) or {}
        voice_desc = str(
            item.get("voice_description")
            or cast_info.get("voice_description")
            or "Natural adult Spanish voice, warm clear cinematic articulation."
        )
        emotion = str(item.get("emotion") or "").strip()
        instruct = (
            f"{voice_desc} Delivery tone: {emotion}."
            if emotion and emotion.lower() not in ("natural", "neutral")
            else voice_desc
        )
        language = str(item.get("language") or cast_info.get("language") or "Spanish")

        seed = _speaker_seed(sid)
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)

        wavs, sr = model.generate_voice_design(
            text=text,
            instruct=instruct,
            language=language,
            do_sample=True,
            temperature=0.75,
            top_p=0.9,
        )
        wav = wavs[0]
        sf.write(str(out_wav), wav, int(sr))
        dur_s = round(len(wav) / float(sr), 3)
        results.append(
            {
                "index": int(item["index"]),
                "speaker_id": sid,
                "output_wav": str(out_wav),
                "sample_rate": int(sr),
                "duration_s": dur_s,
                "start_s": float(item.get("start_s", 0.0)),
                "engine": "qwen3_tts_voicedesign",
            }
        )

    return {"ok": True, "engine": "qwen3_tts_voicedesign", "lines": results}


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: tts_worker.py <job.json> <result.json>\n")
        return 2

    job_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    qwen_dir = Path(str(job.get("qwen_model_dir") or ""))
    if qwen_dir.exists() and (qwen_dir / "model.safetensors").exists():
        payload = _run_qwen3_voice_design(job)
    else:
        payload = {
            "ok": False,
            "error": f"Qwen3-TTS VoiceDesign weights not found at {qwen_dir}",
            "lines": [],
        }

    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
