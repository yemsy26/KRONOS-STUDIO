"""Isolated GPU subprocess worker (runtime venv): 8 GB VRAM SDXL Character LoRA trainer.

Trains a ComfyUI-compatible SDXL UNet LoRA (`.safetensors`) from a small dataset of synthetic
multi-angle images of a fictional adult avatar:
1. Pre-encodes VAE latents + dual CLIP text embeddings on GPU, then unloads VAE & both CLIP
   encoders completely before UNet training (keeps peak VRAM ~6.2 GB on RTX 4060 8 GB!).
2. Trains UNet LoRA (bf16 + gradient checkpointing + 8-bit AdamW + Min-SNR-5 weighting + cosine LR).
3. Exports standard ComfyUI `LoraLoader`-compatible `.safetensors` weights.

Usage: lora_trainer_worker.py <job.json> <result.json>
"""

from __future__ import annotations

import contextlib
import gc
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any


def _write_progress(path: Path | None, payload: dict[str, Any]) -> None:
    if path is None:
        return
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    except OSError:
        pass


def _prepare_square_tensor(image_path: Path, resolution: int) -> tuple[Any, tuple[int, int], tuple[int, int]]:
    """Center-crop (biasing slightly upward to keep heads intact) & resize to `resolution x resolution`."""
    import numpy as np
    import torch
    from PIL import Image

    with Image.open(image_path) as im:
        rgb = im.convert("RGB")
        ow, oh = rgb.size
        side = min(ow, oh)
        left = (ow - side) // 2
        # Keep top of head, hair crown, and eyes fully intact on portrait and full-body 9:16 images
        if oh > ow:
            top = 0 if (oh / max(1, ow)) >= 1.35 else int((oh - side) * 0.08)
        else:
            top = 0
        cropped = rgb.crop((left, top, left + side, top + side)).resize((resolution, resolution), Image.LANCZOS)
        arr = np.asarray(cropped, dtype=np.float32) / 127.5 - 1.0
        tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
    return tensor, (oh, ow), (top, left)


def _compute_snr_weight(noise_scheduler: Any, timesteps: Any, gamma: float = 5.0) -> Any:
    import torch

    alphas_cumprod = noise_scheduler.alphas_cumprod.to(device=timesteps.device, dtype=torch.float32)
    sqrt_alpha = alphas_cumprod[timesteps] ** 0.5
    sqrt_one_minus = (1.0 - alphas_cumprod[timesteps]) ** 0.5
    snr = (sqrt_alpha / sqrt_one_minus.clamp(min=1e-6)) ** 2
    clipped = torch.minimum(snr, torch.full_like(snr, gamma))
    return clipped / snr.clamp(min=1e-6)


def diffusers_unet_lora_to_kohya(
    unet_lora_state: dict[str, Any],
    *,
    rank: int,
) -> dict[str, Any]:
    """Convert Diffusers/PEFT SDXL UNet LoRA state dict to Kohya format (`lora_unet_*.lora_down/up.weight` + `.alpha`).

    ComfyUI's SDXL `LoraLoader` silently ignores modern diffusers `.lora.down.weight` keys without `.processor.`
    (`0/560` loaded), whereas standard Kohya `lora_unet_<path>.lora_down.weight` + `.alpha` matches `560/560`
    (`100%`) across ComfyUI, A1111, Forge, and Diffusers.
    """
    import torch

    kohya_sd: dict[str, Any] = {}
    seen_bases: set[str] = set()
    for raw_k, tensor in unet_lora_state.items():
        clean_k = raw_k.replace("base_model.model.", "")
        clean_k = clean_k.removeprefix("unet.")
        down_suffix = next((s for s in (".lora.down.weight", ".lora_A.weight", ".lora_down.weight") if clean_k.endswith(s)), "")
        up_suffix = next((s for s in (".lora.up.weight", ".lora_B.weight", ".lora_up.weight") if clean_k.endswith(s)), "")
        if down_suffix:
            base = clean_k[: -len(down_suffix)].replace(".", "_")
            kohya_sd[f"lora_unet_{base}.lora_down.weight"] = (
                tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
            )
            if base not in seen_bases:
                eff_rank = int(tensor.shape[0]) if getattr(tensor, "ndim", 0) >= 1 else int(rank)
                kohya_sd[f"lora_unet_{base}.alpha"] = torch.tensor(float(eff_rank), dtype=torch.float32)
                seen_bases.add(base)
        elif up_suffix:
            base = clean_k[: -len(up_suffix)].replace(".", "_")
            kohya_sd[f"lora_unet_{base}.lora_up.weight"] = (
                tensor.detach().to(device="cpu", dtype=torch.float16).contiguous()
            )
    if not seen_bases:
        raise RuntimeError("No se extrajeron tensores LoRA UNet válidos para exportar a ComfyUI.")
    return kohya_sd


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: lora_trainer_worker.py <job.json> <result.json>\n")
        return 2

    job_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    progress_path = Path(job["progress_file"]) if job.get("progress_file") else None
    cancel_path = Path(job["cancel_file"]) if job.get("cancel_file") else None
    t0 = time.perf_counter()

    try:
        import bitsandbytes as bnb
        import torch
        import torch.nn.functional as F
        from diffusers import DDPMScheduler, StableDiffusionXLPipeline
        from peft import LoraConfig, get_peft_model
        from peft.utils import get_peft_model_state_dict

        if not torch.cuda.is_available():
            raise RuntimeError("Se requiere GPU CUDA para entrenar el LoRA SDXL.")

        ckpt_path = Path(str(job["checkpoint_path"]))
        dataset_dir = Path(str(job["dataset_dir"]))
        out_lora_path = Path(str(job["output_lora_path"]))
        trigger_word = str(job["trigger_word"]).strip()
        steps = max(2, min(1200, int(job.get("steps") or 280)))
        rank = max(4, min(64, int(job.get("rank") or 16)))
        resolution = max(512, min(1024, int(job.get("resolution") or 768)))
        lr = float(job.get("learning_rate") or 1e-4)
        seed = int(job.get("seed") or 42)
        grad_accum = max(1, min(4, int(job.get("grad_accum") or 2)))

        if not ckpt_path.exists():
            raise FileNotFoundError(f"Checkpoint SDXL no encontrado: {ckpt_path}")

        img_files = sorted(
            p for p in dataset_dir.iterdir() if p.is_file() and p.suffix.lower() in (".png", ".jpg", ".jpeg", ".webp")
        )
        if not img_files:
            raise ValueError(f"No hay imágenes de entrenamiento en {dataset_dir}")

        random.seed(seed)
        torch.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        device = torch.device("cuda:0")
        weight_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

        _write_progress(
            progress_path,
            {
                "phase": "load_checkpoint",
                "step": 0,
                "total_steps": steps,
                "message": f"Cargando checkpoint SDXL ({ckpt_path.name})...",
            },
        )

        # Load on CPU first so we never hold VAE + CLIP + UNet in 8 GB VRAM simultaneously!
        pipe = StableDiffusionXLPipeline.from_single_file(
            str(ckpt_path),
            torch_dtype=weight_dtype,
            use_safetensors=True,
            token=False,
        )
        noise_scheduler = DDPMScheduler.from_config(pipe.scheduler.config)

        # ── Phase 1A: Cache VAE latents (VAE on GPU -> CPU -> unload VAE) ──
        _write_progress(
            progress_path,
            {
                "phase": "cache_latents",
                "step": 0,
                "total_steps": steps,
                "message": f"Precalculando latentes de {len(img_files)} ángulos ({resolution}px)...",
            },
        )
        vae = pipe.vae.to(device=device, dtype=torch.float32)
        vae.eval()
        scaling_factor = float(getattr(vae.config, "scaling_factor", 0.13025))

        cached_items: list[dict[str, Any]] = []
        with torch.no_grad():
            for img_p in img_files:
                cap_p = img_p.with_suffix(".txt")
                caption = (
                    cap_p.read_text(encoding="utf-8").strip()
                    if cap_p.exists()
                    else f"photo of {trigger_word}, natural lighting, realistic portrait"
                )
                if trigger_word and trigger_word.lower() not in caption.lower():
                    caption = f"{trigger_word}, {caption}"
                pix, orig_hw, crop_tl = _prepare_square_tensor(img_p, resolution)
                lat = vae.encode(pix.to(device=device, dtype=torch.float32)).latent_dist.sample()
                lat = (lat * scaling_factor).to(device="cpu", dtype=weight_dtype)
                time_ids = torch.tensor(
                    [[orig_hw[0], orig_hw[1], crop_tl[0], crop_tl[1], resolution, resolution]],
                    dtype=weight_dtype,
                )
                cached_items.append({"latent": lat, "caption": caption, "time_ids": time_ids})

        vae.to("cpu")
        del vae
        pipe.vae = None
        gc.collect()
        torch.cuda.empty_cache()

        # ── Phase 1B: Cache dual CLIP embeddings (CLIP-L + CLIP-G on GPU -> CPU -> unload!) ──
        _write_progress(
            progress_path,
            {
                "phase": "cache_text",
                "step": 0,
                "total_steps": steps,
                "message": "Precalculando embeddings CLIP del personaje...",
            },
        )
        pipe.text_encoder.to(device=device, dtype=weight_dtype)
        pipe.text_encoder_2.to(device=device, dtype=weight_dtype)
        pipe.text_encoder.eval()
        pipe.text_encoder_2.eval()
        with torch.no_grad():
            for item in cached_items:
                pe, _, pooled, _ = pipe.encode_prompt(
                    prompt=item["caption"],
                    device=device,
                    num_images_per_prompt=1,
                    do_classifier_free_guidance=False,
                )
                item["prompt_embeds"] = pe.to(device="cpu", dtype=weight_dtype)
                item["pooled_embeds"] = pooled.to(device="cpu", dtype=weight_dtype)

        unet = pipe.unet
        pipe.text_encoder.to("cpu")
        pipe.text_encoder_2.to("cpu")
        del pipe
        gc.collect()
        torch.cuda.empty_cache()

        # ── Phase 2: Train UNet LoRA in bf16 + Gradient Checkpointing + 8-bit AdamW ──
        unet.requires_grad_(False)
        unet.to(device=device, dtype=weight_dtype)
        unet.enable_gradient_checkpointing()
        with contextlib.suppress(Exception):
            unet.enable_xformers_memory_efficient_attention()

        lora_cfg = LoraConfig(
            r=rank,
            lora_alpha=rank,
            init_lora_weights="gaussian",
            target_modules=["to_k", "to_q", "to_v", "to_out.0"],
        )
        unet = get_peft_model(unet, lora_cfg)
        unet.train()

        trainable_params = [p for p in unet.parameters() if p.requires_grad]
        optimizer = bnb.optim.AdamW8bit(trainable_params, lr=lr, weight_decay=1e-2)
        warmup_steps = max(1, min(30, steps // 10))

        def _lr_factor(cur_step: int) -> float:
            if cur_step < warmup_steps:
                return float(cur_step + 1) / float(warmup_steps)
            progress = float(cur_step - warmup_steps) / float(max(1, steps - warmup_steps))
            return 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * progress))

        torch.cuda.reset_peak_memory_stats(device)
        train_t0 = time.perf_counter()
        last_loss = 0.0
        cancelled = False

        _write_progress(
            progress_path,
            {
                "phase": "training",
                "step": 0,
                "total_steps": steps,
                "loss": 0.0,
                "message": f"Entrenando LoRA (rango {rank} · {steps} pasos · 8-bit AdamW)...",
            },
        )

        optimizer.zero_grad(set_to_none=True)
        n_items = len(cached_items)
        for step_idx in range(1, steps + 1):
            if cancel_path is not None and cancel_path.exists():
                cancelled = True
                break

            cur_lr = lr * _lr_factor(step_idx - 1)
            for pg in optimizer.param_groups:
                pg["lr"] = cur_lr

            step_loss_val = 0.0
            for _micro in range(grad_accum):
                sample = cached_items[random.randrange(n_items)]
                latents = sample["latent"].to(device=device, dtype=weight_dtype)
                prompt_embeds = sample["prompt_embeds"].to(device=device, dtype=weight_dtype)
                pooled_embeds = sample["pooled_embeds"].to(device=device, dtype=weight_dtype)
                time_ids = sample["time_ids"].to(device=device, dtype=weight_dtype)

                noise = torch.randn_like(latents)
                timesteps = torch.randint(
                    0,
                    noise_scheduler.config.num_train_timesteps,
                    (latents.shape[0],),
                    device=device,
                    dtype=torch.long,
                )
                noisy_latents = noise_scheduler.add_noise(latents, noise, timesteps)
                pred = unet(
                    noisy_latents,
                    timesteps,
                    encoder_hidden_states=prompt_embeds,
                    added_cond_kwargs={"text_embeds": pooled_embeds, "time_ids": time_ids},
                ).sample

                target = (
                    noise_scheduler.get_velocity(latents, noise, timesteps)
                    if noise_scheduler.config.prediction_type == "v_prediction"
                    else noise
                )
                per_sample_loss = F.mse_loss(pred.float(), target.float(), reduction="none").mean(dim=[1, 2, 3])
                snr_w = _compute_snr_weight(noise_scheduler, timesteps, gamma=5.0)
                loss = (per_sample_loss * snr_w).mean() / float(grad_accum)
                loss.backward()
                step_loss_val += float(loss.detach().item())

            torch.nn.utils.clip_grad_norm_(trainable_params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            last_loss = step_loss_val

            if step_idx == 1 or step_idx % 5 == 0 or step_idx == steps:
                elapsed = time.perf_counter() - train_t0
                sec_per_step = elapsed / float(step_idx)
                eta_s = round(sec_per_step * (steps - step_idx), 1)
                peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
                _write_progress(
                    progress_path,
                    {
                        "phase": "training",
                        "step": step_idx,
                        "total_steps": steps,
                        "loss": round(last_loss, 4),
                        "eta_s": eta_s,
                        "vram_peak_mb": peak_mb,
                        "message": f"Entrenando LoRA: paso {step_idx}/{steps} · loss {last_loss:.4f} · ETA {int(eta_s // 60)}m {int(eta_s % 60)}s",
                    },
                )

        if cancelled:
            payload = {"ok": False, "cancelled": True, "error": "Entrenamiento LoRA cancelado por el usuario."}
            res_path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
            return 1

        # ── Phase 3: Save ComfyUI/Kohya-native SDXL LoRA `.safetensors` (560/560 matched in ComfyUI!) ──
        _write_progress(
            progress_path,
            {
                "phase": "saving",
                "step": steps,
                "total_steps": steps,
                "loss": round(last_loss, 4),
                "message": f"Guardando LoRA {out_lora_path.name}...",
            },
        )
        out_lora_path.parent.mkdir(parents=True, exist_ok=True)
        from diffusers.utils import convert_state_dict_to_diffusers
        from safetensors.torch import save_file

        unet_lora_state = convert_state_dict_to_diffusers(get_peft_model_state_dict(unet))
        kohya_sd = diffusers_unet_lora_to_kohya(unet_lora_state, rank=rank)
        tmp_lora = out_lora_path.with_suffix(".safetensors.tmp")
        save_file(kohya_sd, str(tmp_lora))
        tmp_lora.replace(out_lora_path)

        peak_mb = round(torch.cuda.max_memory_allocated(device) / (1024 * 1024), 1)
        size_mb = round(out_lora_path.stat().st_size / (1024 * 1024), 2)
        payload = {
            "ok": True,
            "output_lora_path": str(out_lora_path),
            "lora_filename": out_lora_path.name,
            "trigger_word": trigger_word,
            "steps": steps,
            "rank": rank,
            "resolution": resolution,
            "dataset_images": len(img_files),
            "final_loss": round(last_loss, 4),
            "vram_peak_mb": peak_mb,
            "size_mb": size_mb,
            "duration_s": round(time.perf_counter() - t0, 1),
        }
        res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 0
    except Exception as exc:  # noqa: BLE001
        payload = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:500]}
        res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
