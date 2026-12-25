"""Isolated GPU stereo instrumental soundtrack worker (`facebook/musicgen-stereo-medium` fp16).

Executed inside `C:\\EstudioCineIA_Runtime\\venv\\Scripts\\python.exe` by `LocalMusicClient`.
Generates pure instrumental stereo film scores at 32 kHz (~3.8 GB peak VRAM on RTX 4060) with
smooth fade-in/out and exits cleanly so 0 MiB VRAM remains allocated afterward.
"""

from __future__ import annotations

import json
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
from transformers import AutoProcessor, MusicgenForConditionalGeneration


def _apply_fade_and_normalize(wav: np.ndarray, sr: int) -> np.ndarray:
    """Apply subtle cinema fade-in/out and peak-safe headroom normalization (`<= 0.90`)."""
    out = np.nan_to_num(wav.astype(np.float32), nan=0.0, posinf=0.0, neginf=0.0)
    n_samples = out.shape[0]
    if n_samples == 0:
        return out
    peak = float(np.max(np.abs(out)))
    if peak > 1e-4:
        target_peak = 0.88
        if peak > target_peak or peak < 0.25:
            out = out * (target_peak / peak)
    fade_in_n = min(int(0.35 * sr), n_samples // 4)
    fade_out_n = min(int(0.80 * sr), n_samples // 3)
    if fade_in_n > 1:
        ramp = np.linspace(0.0, 1.0, fade_in_n, dtype=np.float32)
        out[:fade_in_n] *= ramp[:, None] if out.ndim == 2 else ramp
    if fade_out_n > 1:
        ramp = np.linspace(1.0, 0.0, fade_out_n, dtype=np.float32)
        out[-fade_out_n:] *= ramp[:, None] if out.ndim == 2 else ramp
    return np.clip(out, -0.98, 0.98)


def run_job(job_path: Path, result_path: Path) -> None:
    t0 = time.perf_counter()
    job: dict[str, Any] = json.loads(job_path.read_text(encoding="utf-8"))
    model_dir = Path(job["model_dir"])
    output_wav = Path(job["output_wav"])
    prompt = str(job.get("prompt") or "").strip()
    duration_s = max(2.0, float(job.get("duration_s", 8.0)))
    guidance_scale = max(1.5, min(6.0, float(job.get("guidance_scale", 3.0))))
    seed = job.get("seed")

    if not model_dir.exists() or not (model_dir / "model.safetensors").exists():
        raise FileNotFoundError(f"MusicGen model missing in: {model_dir}")
    if not prompt:
        prompt = "cinematic warm atmospheric film underscore, soft strings and subtle piano, instrumental only"

    device_str = "cuda:0" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)
    dtype = torch.float16 if device.type == "cuda" else torch.float32

    if seed is not None:
        seed_int = int(seed) % (2**31 - 1)
        torch.manual_seed(seed_int)
        if device.type == "cuda":
            torch.cuda.manual_seed_all(seed_int)

    processor = AutoProcessor.from_pretrained(str(model_dir), local_files_only=True)
    model = MusicgenForConditionalGeneration.from_pretrained(
        str(model_dir),
        torch_dtype=dtype,
        local_files_only=True,
    ).to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    frame_rate = int(getattr(model.config.audio_encoder, "frame_rate", 50) or 50)
    # Cap single-window generation at 26s (1300 tokens); FFmpeg seamlessly extends longer films
    target_gen_s = min(26.0, duration_s + 0.5)
    max_new_tokens = max(100, min(1350, round(target_gen_s * frame_rate)))

    inputs = processor(text=[prompt], padding=True, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}
    with torch.no_grad():
        audio_values = model.generate(
            **inputs,
            do_sample=True,
            guidance_scale=guidance_scale,
            max_new_tokens=max_new_tokens,
        )

    sr = int(getattr(model.config.audio_encoder, "sampling_rate", 32000) or 32000)
    wav = audio_values[0].detach().float().cpu().numpy()
    if wav.ndim == 2 and wav.shape[0] <= 2:
        wav = wav.T
    wav = _apply_fade_and_normalize(wav, sr)
    if wav.ndim != 2 or wav.shape[1] != 2 or len(wav) < sr or np.max(np.abs(wav)) < 1e-4:
        raise ValueError("MusicGen devolvió audio vacío, silencioso o sin estéreo")

    output_wav.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(output_wav), wav, sr, subtype="PCM_16")

    vram_peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0
    )
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    result_path.write_text(
        json.dumps(
            {
                "ok": True,
                "generated": True,
                "engine": "musicgen_stereo_medium",
                "output_wav": str(output_wav),
                "sample_rate": sr,
                "channels": int(wav.shape[1]) if wav.ndim == 2 else 1,
                "duration_s": round(wav.shape[0] / float(sr), 2),
                "vram_peak_mb": vram_peak_mb,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        ),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: music_worker.py <job.json> <result.json>", file=sys.stderr)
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
        print(f"MUSIC WORKER ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
