"""Populate the disposable model store, checking hashes against the PC's weights."""
import hashlib
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

ROOT = Path("/tmp/kronos/models")
RAM = Path("/dev/shm/kronos")
WAN = "bullerwins/Wan2.2-I2V-A14B-GGUF"
LORA = "Comfy-Org/Wan_2.2_ComfyUI_Repackaged/split_files"
MUSIC = "facebook/musicgen-stereo-medium/2747e613fbaadc43b14257224326ef58c5c11b81"
MODELS = [
    (WAN, "diffusion_models/wan2.2_i2v_high_noise_14B_Q4_K_S.gguf", "f913790aed17a8649c6daa4a6808b1050ad985e131624e169040f0f10aaeb0aa"),
    (WAN, "diffusion_models/wan2.2_i2v_low_noise_14B_Q4_K_S.gguf", "776b4cbfa4a3aec7524191953d0c4d939965f99fc1da8a61ab2fa90c6846bde8"),
    ("city96/umt5-xxl-encoder-gguf", "text_encoders/umt5-xxl-encoder-Q5_K_M.gguf", "eaea358bb438c5d211721a4feecc162000e3636e9cb96f51e216f1f44ebd12ce"),
    (LORA, "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors", "d176c808d6fc461999b68e321efcb7501b20b8c3797523ed0df14f7d1deff11e"),
    (LORA, "loras/wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors", "024f21de095bc8fad9809ded3e9e49a2e170dcf27075da8145ba7d60d8aab7f9"),
    (LORA, "vae/wan_2.1_vae.safetensors", "2fc39d31359a4b0a64f55876d8ff7fa8d780956ae2cb13463b0223e15148976b"),
    ("unsloth/Z-Image-Turbo-GGUF", "diffusion_models/z-image-turbo-Q5_K_M.gguf", "53b6f401c922192403e362e342d84e80b39703a4debd93a45191b4dcee9a1bff"),
    ("Comfy-Org/z_image_turbo/split_files", "vae/ae.safetensors", "afc8e28272cd15db3919bacdb6918ce9c1ed22e96cb12c4d5ed0fba823529e38"),
    ("worstplayer/Z-Image_Qwen_3_4b_text_encoder_GGUF", "text_encoders/Qwen_3_4b-Q6_K.gguf", "f53c054dcefa2d5b78a4a2a7f79460c6ea56bb25128ad87421e2c8c40add6abd"),
    ("Kijai/MMAudio_safetensors", "mmaudio/apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors", "d8ad903a79adc2b29bacfeedabfa3d78b03d36d3b4dcb885c0649fe8c5d763cb"),
    ("Kijai/MMAudio_safetensors", "mmaudio/mmaudio_large_44k_v2_fp16.safetensors", "a61378951ba4e8bfde2e977c0ad8211a7e02e1e92fd6a5b1c258a6464c1d102f"),
    ("Kijai/MMAudio_safetensors", "mmaudio/mmaudio_synchformer_fp16.safetensors", "b8d05128c76da6ee88720a89d25a5f86c603589883d02b53f563c3c66afe3581"),
    ("Kijai/MMAudio_safetensors", "mmaudio/mmaudio_vae_44k_fp16.safetensors", "2598189f081bd10c86975106e5b6e2490168667429a75b52d77671283f245649"),
    ("nvidia/bigvgan_v2_44khz_128band_512x", "mmaudio/nvidia/bigvgan_v2_44khz_128band_512x/bigvgan_generator.pt", "d9fe7ec6bd0b44ed9d66973d5012d8181c1570b01e5c72df51973e241dccd357"),
    ("nvidia/bigvgan_v2_44khz_128band_512x", "mmaudio/nvidia/bigvgan_v2_44khz_128band_512x/config.json", ""),
    ("marduk191/rife", "rife/rife49.pth", "e55fd00f3cc184e3c65961f4bb827a9da022e78eed36b055242c0ac30000d533"),
]


def location(relative):
    # One Q4 expert on disk. The other and its text encoder are memory mapped from RAM.
    return (RAM if "i2v_low_noise_14B" in relative or "umt5-xxl" in relative else ROOT) / relative


def fetch(item):
    repo, relative, expected = item
    path = location(relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and path.stat().st_size:
        if not expected:
            return
        with path.open("rb") as src:
            if hashlib.file_digest(src, "sha256").hexdigest() == expected:
                return
    owner, project, *sub = repo.split("/")
    rev = sub[0] if repo == MUSIC else "main"
    file = "split_files/" + relative if sub == ["split_files"] else path.name
    url = f"https://huggingface.co/{owner}/{project}/resolve/{rev}/{file}"
    partial = path.with_suffix(path.suffix + ".part")
    for attempt in range(4):
        try:
            offset = partial.stat().st_size if partial.exists() else 0
            headers = {"Accept-Encoding": "identity"}
            if offset:
                headers["Range"] = f"bytes={offset}-"
            with requests.get(url, headers=headers, stream=True, timeout=75) as r:
                if r.status_code == 416:
                    partial.unlink(missing_ok=True)
                if r.status_code not in (200, 206):
                    raise OSError(f"HTTP {r.status_code}")
                digest = hashlib.sha256()
                if r.status_code == 206 and offset:
                    with partial.open("rb") as src:
                        digest = hashlib.file_digest(src, "sha256")
                with partial.open("ab" if r.status_code == 206 else "wb") as out:
                    for i, block in enumerate(r.iter_content(2**20), 1):
                        digest.update(block)
                        if i % 64 == 1:
                            if shutil.disk_usage(path.parent).free < 1024**3:
                                raise RuntimeError("Espacio insuficiente")
                            if path.is_relative_to(ROOT) and sum(
                                p.stat().st_size for p in ROOT.rglob("*") if p.is_file()
                            ) + len(block) + 64*2**20 > 16_000_000_000:
                                raise RuntimeError("Límite de 16 GB para pesos en disco")
                        out.write(block)
                        if i % 128 == 0:
                            out.flush()
                            os.fdatasync(out.fileno())
                            os.posix_fadvise(out.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
            if expected and digest.hexdigest() != expected:
                partial.unlink()
                raise OSError("SHA256 incorrecto")
            os.replace(partial, path)
            print("OK", path.name, flush=True)
            return
        except OSError as error:
            print(path.name, type(error).__name__, str(error)[:35], flush=True)
            if attempt == 3:
                raise RuntimeError(relative) from None
            time.sleep(2**attempt)


def stage(relative):
    if relative.startswith("mmaudio/"):
        return "foley"
    if relative.startswith(("music/", "rife/")):
        return "base"
    return "wan" if "wan" in relative or "umt5" in relative else "image"


def prepare(target):
    if target not in {"base", "image", "wan", "foley"}:
        raise ValueError(target)
    music = ["model.safetensors", "config.json", "generation_config.json", "preprocessor_config.json",
             "special_tokens_map.json", "spiece.model", "tokenizer.json", "tokenizer_config.json"]
    entries = [
        (MUSIC, "music/musicgen_stereo_medium/" + name,
         "6523842dae8a5b1003c00eb6a65d7fe753c2063b6ea55e320df8f16057f11771" if name == music[0] else "")
        for name in music
    ] + MODELS
    if target == "wan":
        RAM.mkdir(parents=True, exist_ok=True)
        current = sum(p.stat().st_size for p in RAM.rglob("*") if p.is_file())
        if shutil.disk_usage(RAM).free + current < 14_000_000_000:
            raise RuntimeError("Memoria compartida insuficiente para Wan Q4")
    # Only evict our own manifest entries from the previous stage.
    for _, relative, _ in entries:
        if target != "base" and stage(relative) not in {"base", target}:
            path = location(relative)
            dest = Path("ComfyUI/models") / relative
            if dest.is_symlink() and dest.readlink() == path:
                dest.unlink()
            path.unlink(missing_ok=True)
            path.with_suffix(path.suffix + ".part").unlink(missing_ok=True)
    jobs = [entry for entry in entries if stage(entry[1]) == target]
    with ThreadPoolExecutor(2) as pool:
        list(pool.map(fetch, jobs))
    for _, relative, _ in jobs:
        if relative.startswith("music/"):
            continue
        dest = Path("ComfyUI/models") / relative
        if relative.startswith("rife/"):
            dest = Path("ComfyUI/custom_nodes/ComfyUI-Frame-Interpolation/ckpts") / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.is_symlink():
            dest.symlink_to(location(relative))


if __name__ == "__main__":
    prepare(sys.argv[1])
