# Changelog

All notable changes to **KRONOS STUDIO** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.1.0] - 2026-12-02

### Added
- **Smart `Auto` vs `Manual` Studio Panel (`Composer.tsx`):** Clean segmented `Auto | Manual` mode persisted in `localStorage`. When `Auto` is active, manual profile pills, `Off | Rostro | Rostro+Manos`, and `Parámetros` stay hidden behind a compact automatic status indicator; disabling `Auto` reveals all manual overrides immediately.
- **Intelligent Auto Hand & Foot Anatomy Resolver (`resolve_auto_anatomy_plan`):** Context-aware activation across prompt intent, posture, framing, engine, and preset — skips unnecessary passes on non-human scenes and `Ágil`, enables `Face/Hand Detailer` automatically when needed (`Estándar`/`Máxima` full-body or hand-focused scenes), applies zero-cost positive/negative foot & hand guards (`five toes, natural foot anatomy`, `extra toes, polydactyly, deformed foot`, `mutated hands`), disambiguates Spanish `"dedos de los pies"` from hand cues, and uses `denoise=0.62` (or `0.82` masked) for foot/deformity repairs.
- **2-Stage Spanish Typo-Tolerant Pre-Translator:** Stage 1 deterministic + Damerau-Levenshtein normalizer (`< 1 ms`) paired with Stage 2 warm contextual Spanish proofreader (`proofread_spanish` in `OllamaClient` with `think: false` + matching `num_ctx` and `LMStudioClient`, `0` extra VRAM), persisted as `interpreted_spanish` and visible in the UI diagnostic panel (`Intención interpretada (ES → Pre-traducción)`).
- **Agentic Guard, Auto Profile Routing & SQLite Scene Memory (`agent_guard.py`):** Automatic profile routing (`profile_id="auto"`), anti-duplicate single-subject vertical framing (`832×1216` + `solo` + `2girls` negative guards), hallucination audit/repair loop, dedicated per-region CLIP prompts for `FaceDetailer`, and origin-generation scene recall for no-vision edits.
- **Surgical Masked Inpainting (`sdxl_inpaint_masked.json` + `MaskEditorModal.tsx`):** Interactive brush mask editor using `DifferentialDiffusion` + `ImageCropByMaskAndResize` + `ImageUncropByMask` + `GrowMaskWithBlur` so unmasked pixels remain 100% pixel-locked while masked crops regenerate at 1024 px.
- **Expanded Offline Test Suite:** 33 offline unit and FastAPI/SSE integration tests passing with `pytest` and `ruff`.

## [1.0.0] - 2026-12-01

### Added
- **Multi-thread persistent local studio:** FastAPI + SSE backend with SQLite WAL persistence (`chats`, `messages`, `assets`, `generations`, `generation_stages`) and React 19 + TypeScript + Vite + Tailwind CSS v4 interface.
- **Strict VRAM/RAM mutual-exclusion manager (`VRAMManager`):** Safe orchestration for 8 GB VRAM GPUs with automatic LLM unloading (`lms unload --all`, context cap `8192`, Ollama `keep_alive: 0`) before ComfyUI execution, plus smart ComfyUI cache retention for lightweight Ollama pairings and manual `Liberar VRAM` endpoint.
- **Dual local LLM/VLM brain support:** Automatic discovery and switching between **LM Studio** (including multimodal VLMs and `<think>` / `reasoning_content` recovery) and **Ollama** (native JSON grammar + anti-loop repetition penalty).
- **Dual ComfyUI image engines:**
  - **FLUX.1 Kontext Dev (`Q4_K_M` GGUF)** with `ModelSamplingFlux`, `beta` scheduler, and `ReferenceLatent` guided editing.
  - **Local SDXL Checkpoints** with real CFG, scoped `negative_prompt` guards, `PerturbedAttentionGuidance (PAG)` in `Estándar`, and 2-pass `1.25×` Hi-Res Polish (`ImageScaleBy` + `VAEEncode`) in `Máxima`.
- **Modular Face & Hand Detailer (Impact Pack + Ultralytics YOLOv8):** Optional `Off | Rostro | Rostro+Manos` selector (`Off` by default across all presets) with automatic capability detection, surgical crop-only detailing in `Corregir / Mejorar`, and graceful fallback when Impact Pack is absent.
- **Six specialized creative profiles:** `Realismo`, `Anime`, `Real → Anime`, `Anime → Real`, `Objetos / Ropa`, and `Corregir / Mejorar`, with posture-coherent full-body framing (`standing`, `lying`, `seated`), selective T2I conversation history, and adaptive per-profile SDXL `img2img` denoise.
- **Full prompt & stage diagnostics:** Open-by-default inspection card displaying final positive/negative prompts, recipe badges (`PAG`, `Hi-Res 1.25×`, `FaceDetailer`, `Seed`), proportional per-stage timing bars, before/after comparison slider, and one-click Windows launchers (`INICIAR_KRONOS.bat`, `start_kronos.ps1`).
- **Automated test suite:** 28 offline unit and FastAPI/SSE integration tests passing with `pytest` and `ruff`.
