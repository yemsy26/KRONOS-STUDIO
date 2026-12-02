# Models, ComfyUI Custom Nodes & Path Setup

**KRONOS STUDIO** never stores AI weights or ComfyUI inside this repository. Instead, it connects to your external local installations via `.env` and ComfyUI's `extra_model_paths.yaml`.

---

## 1. Required & Optional ComfyUI Custom Nodes

Install these inside `<COMFYUI_ROOT>/custom_nodes/`:

| Custom Node | Required? | Purpose | Repository |
| :--- | :--- | :--- | :--- |
| **ComfyUI-GGUF** | **Yes** (for FLUX.1 Kontext) | Loads quantized `.gguf` UNet & T5-XXL encoders (`UnetLoaderGGUF`, `DualCLIPLoaderGGUF`). | `https://github.com/city96/ComfyUI-GGUF` |
| **ComfyUI-Impact-Pack** | Optional (Detailer) | Provides `FaceDetailer` for local face/hand inpaint refinement. | `https://github.com/ltdrdata/ComfyUI-Impact-Pack` |
| **ComfyUI-Impact-Subpack** | Optional (Detailer) | Provides `UltralyticsDetectorProvider` (`bbox/face_yolov8m.pt`, `bbox/hand_yolov8s.pt`). | `https://github.com/ltdrdata/ComfyUI-Impact-Subpack` |

Example installation inside your ComfyUI Python virtual environment:

```bash
cd /path/to/ComfyUI/custom_nodes

# Required for FLUX.1 Kontext GGUF
git clone https://github.com/city96/ComfyUI-GGUF.git

# Optional: Face & Hand Detailer
git clone https://github.com/ltdrdata/ComfyUI-Impact-Pack.git
git clone https://github.com/ltdrdata/ComfyUI-Impact-Subpack.git

# Install lightweight dependencies inside ComfyUI's venv (do NOT overwrite PyTorch CUDA)
/path/to/ComfyUI/venv/bin/pip install gguf piexif segment-anything "ultralytics>=8.3.162"
```

> **Windows Tip:** Pin your existing `torch`, `torchvision`, `torchaudio`, and `opencv-python` versions with `-c constraints.txt` when installing `ultralytics` so `pip` never downgrades your CUDA build.

---

## 2. Model Directory Layout (`COMFYUI_MODELS_ROOT`)

Store active models on an **NVMe SSD** (loading a 6.6 GB SDXL checkpoint from a USB drive adds ~35–45 s per generation vs ~5–8 s from NVMe).

```text
<COMFYUI_MODELS_ROOT>/
├── unet/
│   └── flux1-kontext-dev-Q4_K_M.gguf          # ~6.6 GB · Primary FLUX.1 Kontext Dev UNet
├── text_encoders/
│   ├── clip_l.safetensors                     # ~235 MB · CLIP-L encoder
│   └── t5-v1_1-xxl-encoder-Q5_K_M.gguf        # ~3.2 GB · Quantized T5-XXL encoder
├── vae/
│   └── ae.safetensors                         # ~320 MB · FLUX AutoEncoder VAE
├── checkpoints/                               # Optional · Local SDXL checkpoints
│   └── <your_sdxl_checkpoint>.safetensors     # ~6.5 GB · Any SDXL 1.0 photoreal/anime checkpoint
└── ultralytics/                               # Optional · Impact Pack Face/Hand detectors
    └── bbox/
        ├── face_yolov8m.pt                    # ~50 MB  · Bingsu/adetailer face detector
        └── hand_yolov8s.pt                    # ~22 MB  · Bingsu/adetailer hand detector
```

### Recommended Model Sources
- **FLUX.1 Kontext Dev (`Q4_K_M` GGUF):** Black Forest Labs `FLUX.1-Kontext-dev` GGUF conversions on Hugging Face (search `flux1-kontext-dev-Q4_K_M.gguf`), `clip_l.safetensors`, `t5-v1_1-xxl-encoder-Q5_K_M.gguf`, and `ae.safetensors`.
- **SDXL Checkpoints:** Any SDXL 1.0 `.safetensors` checkpoint (photorealistic or anime) placed in `checkpoints/` or linked via `extra_model_paths.yaml`.
- **YOLO Face & Hand Detectors:** `face_yolov8m.pt` and `hand_yolov8s.pt` from `https://huggingface.co/Bingsu/adetailer`.

---

## 3. ComfyUI `extra_model_paths.yaml` Example

If your models live in a shared folder outside `<COMFYUI_ROOT>/models/`, configure `<COMFYUI_ROOT>/extra_model_paths.yaml`:

```yaml
kronos_nvme_models:
    base_path: /path/to/your/active_models/
    is_default: true
    checkpoints: checkpoints/
    loras: loras/
    vae: vae/
    text_encoders: |
        text_encoders/
        clip/
    diffusion_models: |
        unet/
        diffusion_models/
    controlnet: controlnet/
    upscale_models: upscale_models/
    ultralytics: ultralytics/
    ultralytics_bbox: ultralytics/bbox/
    ultralytics_segm: ultralytics/segm/

# Optional: link an existing Automatic1111 / Forge SDXL checkpoints folder without duplicating files
external_sdxl:
    base_path: /path/to/stable-diffusion-webui/models/
    checkpoints: Stable-diffusion/
```

> Put your NVMe folder **first** with `is_default: true` so ComfyUI always prioritizes the fast NVMe copy when the same checkpoint filename exists in both locations.

---

## 4. Local LLM / VLM Brain Setup

Install at least one local LLM runtime:

### Option A: Ollama (Fast, Lightweight — 4–8 GB)
1. Install Ollama from `https://ollama.com`.
2. Pull a fast text planner or vision model:
   ```bash
   # Fast text-only T2I planner (~4.1 GB)
   ollama pull dolphin-mistral:7b

   # Vision-capable planner for image editing (~6 GB)
   ollama pull qwen2.5vl:7b
   ```
3. KRONOS STUDIO automatically forces `keep_alive: 0` on every Ollama call so GPU VRAM is freed immediately before ComfyUI starts.

### Option B: LM Studio (High-Quality VLMs & Multimodal Editing)
1. Install LM Studio (`https://lmstudio.ai`) and enable the `lms` CLI (`lms bootstrap`).
2. Start the local API server (`lms server start` — KRONOS auto-discovers the active port via `lms status`).
3. Download a vision-capable model (e.g., Gemma 4 VLM or Qwen VL).
4. KRONOS STUDIO enforces `LMSTUDIO_CONTEXT_LENGTH=8192` on load and runs `lms unload --all` before every ComfyUI job so 8 GB VRAM GPUs never run out of memory.

---

## 5. Verifying Your Setup

After starting KRONOS STUDIO (`http://127.0.0.1:8090`), inspect the live discovery endpoints:

```bash
curl http://127.0.0.1:8090/api/system/status
curl http://127.0.0.1:8090/api/system/models
curl http://127.0.0.1:8090/api/system/profiles
```

In `/api/system/profiles`, confirm:
- `image_engines`: `flux_kontext` (`available: true`) and optionally `sdxl_checkpoint` (`available: true`).
- `detailer`: `available: true`, `face_ready: true`, `hand_ready: true` (when Impact Pack + YOLO models are installed).
