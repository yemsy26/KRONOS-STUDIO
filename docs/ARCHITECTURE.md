# KRONOS STUDIO — Technical Architecture

This document describes the internal architecture of **KRONOS STUDIO (V1)** so contributors and operators can understand every stage of the pipeline, memory guarantees, persistence schema, and extension points for future V2 video engines.

---

## 1. End-to-End Generation Pipeline

Every generation submitted via `POST /api/chats/{chat_id}/generate` executes asynchronously inside `JobManager` (`backend/api/deps.py`) and `KronosOrchestrator.run_generation()` (`backend/core/orchestrator.py`), publishing live Server-Sent Events (SSE) on `GET /api/jobs/{job_id}/events`.

### Stage Sequence & Mutual-Exclusion Barrier

| Stage | Component | Purpose |
| :--- | :--- | :--- |
| `vram_prepare` | `VRAMManager.prepare_for_llm()` | Releases ComfyUI GPU VRAM (`free_memory=False` for light Ollama to keep RAM model cache warm; `free_memory=True` for LM Studio). |
| `llm_plan` | `PromptTranslator.translate()` | Calls LM Studio (context capped at `8192`, `max_tokens=2048`, `<think>` & `reasoning_content` recovery) or Ollama (`keep_alive: 0`, native JSON grammar, `repeat_penalty=1.18`) to emit a validated English `PromptPlan`. |
| `vram_release_llm` | `VRAMManager.prepare_for_comfyui()` | Explicitly unloads LM Studio (`lms unload --all`) and Ollama (`keep_alive: 0`), polls `nvidia-smi` + `psutil` until free VRAM (`>= 5500 MiB`) and free RAM (`>= 6000 MiB`) thresholds are satisfied. |
| `comfy_boot` | `ComfyUIClient.ensure_running()` | Connects to existing ComfyUI (`127.0.0.1:8188`) or auto-spawns ComfyUI with `--lowvram --reserve-vram 0.75 --preview-method none`. |
| `comfy_execute` | `FluxKontextWorkflowBuilder` + `ComfyUIClient.execute()` | Builds deterministic workflow graph, validates node wiring, streams per-step WebSocket progress (`Muestreando`, `Refinado Hi-Res`, `Refinando rostro`, `Refinando manos`), and persists output PNG to `data/outputs/`. |
| `post_cleanup` | `VRAMManager.release_comfyui()` | Unloads ComfyUI VRAM (`unload_models=True`; purges RAM cache when pairing with LM Studio). |

---

## 2. Prompt Translation & Scene Coherence (`backend/llm/prompt_translator.py`)

1. **Framing & Posture Detection:**
   - `detect_framing_intent()` classifies aspect ratio (`square`, `portrait`, `landscape`, `full_body`).
   - `detect_posture()` distinguishes `standing`, `lying`, and `seated` so reclining/seated full-body prompts never receive contradictory `"standing / floor"` anchors.
2. **Engine-Specific Canvas & Guardrails:**
   - **FLUX.1 Kontext Dev:** `full_body` uses `704×1280` (`fast`/`balanced`) or `768×1344` (`quality`); `ModelSamplingFlux` adjusts timestep shift to exact `width × height` with `euler/beta`.
   - **SDXL Checkpoints:** Native 1 MP from `fast` onward (`1024×1024`, `832×1216`, `1216×832`); universal quality negatives always applied while full-body framing negatives (`cropped head, headless, out of frame, close-up, cut-off feet`) are scoped strictly to `is_full_body == True`.
3. **Selective Conversation History (`is_followup_refinement`):**
   - Edit mode and explicit follow-up refinements (`"ahora cambia..."`, `"la imagen anterior..."`) include the last 4 turns; standalone T2I requests start with a clean context to prevent cross-turn background bleed.
4. **English Validation & Repair:**
   - `validate_english_visual_prompt()` rejects Spanish prose or conversational meta-text (`"Generaré una imagen..."`, `"I will generate..."`) and performs a focused repair pass.

---

## 3. Deterministic ComfyUI Workflows (`workflows/image/` & `workflow_builder.py`)

All graphs are built from versioned JSON templates under `workflows/image/` and validated via `validate_graph()` before submission:

| Template | Engine & Mode | Key Nodes |
| :--- | :--- | :--- |
| `flux_kontext_t2i.json` | FLUX.1 Kontext T2I | `UnetLoaderGGUF` → `ModelSamplingFlux` → `DualCLIPLoaderGGUF` → `FluxGuidance` → `KSampler` (`euler`/`beta`) |
| `flux_kontext_edit.json` | FLUX.1 Kontext Edit | Adds `LoadImage` → `FluxKontextImageScale` → `VAEEncode` → `ReferenceLatent` |
| `sdxl_t2i.json` | SDXL T2I (`fast` / `balanced`) | `CheckpointLoaderSimple` → optional spliced `PerturbedAttentionGuidance (PAG)` → `KSampler` |
| `sdxl_t2i_hires.json` | SDXL T2I (`quality`) | Pass 1 (`30p` + `PAG 2.5`) → `VAEDecode` → `ImageScaleBy (1.25× Lanczos)` → `VAEEncode` → Pass 2 (`10p`, `denoise=0.35`) |
| `sdxl_img2img.json` | SDXL Edit & Surgical Fix | Global `ImageScaleToTotalPixels` + `KSampler` (profile-adaptive `denoise`) **or** surgical `enhance_fix` bypass feeding `LoadImage` directly into `FaceDetailer` |

### Dynamic Face & Hand Detailer Splicing (`_splice_detailer`)
- Reserved node IDs `"20"`/`"21"` (face YOLO + `FaceDetailer`) and `"22"`/`"23"` (hand YOLO + `FaceDetailer`) splice cleanly after the final `VAEDecode` (or directly after `LoadImage` for surgical `enhance_fix`).
- Uses BBOX detection with `feather=20` and `noise_mask_feather=20` (no heavy SAM model required on 8 GB VRAM).
- At runtime, `ComfyUIClient.get_detailer_capabilities()` inspects `/object_info/FaceDetailer` and `/object_info/UltralyticsDetectorProvider`; if missing, execution degrades gracefully with `enable_detailer=False`.

---

## 4. Persistence Schema (`backend/db/schema.sql`)

SQLite operates in `WAL` journal mode with `foreign_keys = ON`:
- `chats`: persistent conversation threads with last selected `brain_provider`, `brain_model`, `profile_id`.
- `messages`: user/assistant messages linked to optional `input_asset_id`.
- `assets`: validated uploads and generated outputs (`asset_type` supports `'image'` and `'video'` for V2), storing relative `file_path`, `sha256`, dimensions, and MIME type.
- `generations`: full prompt audit trail (`positive_prompt`, `negative_prompt`, `edit_instruction`, `llm_reasoning`, `params_json`, `engine_name`, `checkpoint_name`, `modality`, `status`, `total_duration_ms`).
- `generation_stages`: granular timing and hardware snapshots per stage (`vram_prepare` through `post_cleanup`).

---

## 5. V2 Readiness (Video Abstraction)

Without adding video bloat into V1:
- `BaseMediaEngine` (`backend/image_engine/base.py`) declares `modality: Literal["image", "video"]`.
- `assets.asset_type` and `generations.modality` already support `'video'`.
- `workflows/` is organized by modality (`workflows/image/`), ready for a sibling `workflows/video/` engine (e.g., Wan 2.2 / FramePack) sharing the exact same `VRAMManager`, SQLite repository, and SSE progress protocol.
