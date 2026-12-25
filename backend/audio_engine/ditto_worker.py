"""Isolated GPU worker running Ditto TalkingHead (PyTorch CUDA + LivePortrait 3D motion space).

Runs inside `C:\\EstudioCineIA_Runtime\\venv\\Scripts\\python.exe` as a one-shot subprocess so 100%
of CUDA memory (~1.5-2.0 GB peak) is returned cleanly to the OS on exit.
"""

from __future__ import annotations

import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


def _find_ffmpeg() -> str:
    for cand in (
        shutil.which("ffmpeg"),
        r"C:\Users\yemsy\AppData\Local\Microsoft\WinGet\Links\ffmpeg.exe",
    ):
        if cand and Path(cand).exists():
            return str(cand)
    return "ffmpeg"


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: ditto_worker.py <job.json> <result.json>\n")
        return 2

    job_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    ditto_root = Path(job["ditto_dir"])
    cfg_pkl = str(job["cfg_pkl"])
    data_root = str(job["data_root"])
    portrait_path = str(job["portrait_path"])
    speech_wav_path = str(job["speech_wav_path"])
    output_path = Path(job["output_path"])
    max_size = int(job.get("max_size") or 1280)
    sampling_timesteps = int(job.get("sampling_timesteps") or 40)
    seed = int(job.get("seed") or 1024)

    sys.path.insert(0, str(ditto_root))
    os.environ["PYTHONHASHSEED"] = str(seed)

    import librosa
    import numpy as np
    import torch
    from stream_pipeline_offline import StreamSDK

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.cuda.reset_peak_memory_stats()

    audio, _sr = librosa.core.load(speech_wav_path, sr=16000)
    duration_s = max(0.5, float(len(audio)) / 16000.0)
    num_f = max(12, math.ceil(duration_s * 25.0))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=str(output_path.parent)) as td:
        raw_out = Path(td) / "ditto_raw.mp4"
        sdk = StreamSDK(cfg_pkl, data_root)
        sdk.setup(
            portrait_path,
            str(raw_out),
            max_size=max_size,
            sampling_timesteps=sampling_timesteps,
        )
        sdk.setup_Nd(N_d=num_f, fade_in=-1, fade_out=-1, ctrl_info={})
        aud_feat = sdk.wav2feat.wav2feat(audio)
        sdk.audio2motion_queue.put(aud_feat)
        sdk.close()

        tmp_vid = Path(sdk.tmp_output_path)
        if not tmp_vid.exists() or tmp_vid.stat().st_size < 1024:
            raise RuntimeError("Ditto TalkingHead did not produce a valid video file.")

        ffmpeg = _find_ffmpeg()
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(tmp_vid),
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "16",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(output_path),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
            raise RuntimeError(f"FFmpeg encode failed after Ditto: {(proc.stderr or '')[:300]}")

    vram_peak_mb = (
        round(torch.cuda.max_memory_allocated() / (1024 * 1024), 1)
        if torch.cuda.is_available()
        else 0.0
    )
    res_path.write_text(
        json.dumps(
            {
                "animated": True,
                "engine": "ditto_talkinghead",
                "frames": num_f,
                "fps": 25,
                "duration_s": round(duration_s, 3),
                "vram_peak_mb": vram_peak_mb,
                "output_path": str(output_path),
            },
            ensure_ascii=False,
        ),
        encoding="utf-8",
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
