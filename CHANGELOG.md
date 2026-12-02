# Changelog

All notable changes to **KRONOS STUDIO** are documented in this file.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/) and [Semantic Versioning](https://semver.org/).

## [1.0.0] - 2026-12-01

### Added
- **Multi-thread persistent local studio:** FastAPI + SSE backend with SQLite WAL persistence (`chats`, `messages`, `assets`, `generations`, `generation_stages`) and React 19 + TypeScript + Vite + Tailwind CSS v4 interface.
- **Strict VRAM/RAM mutual-exclusion manager (`VRAMManager`):** Safe orchestration for 8 GB VRAM GPUs with automatic LLM unloading (`lms unload --all`, context cap `8192`, Ollama `keep_alive: 0`) before ComfyUI execution, plus smart ComfyUI cache retention for lightweight Ollama pairings and manual `Liberar VRAM` endpoint.
- **Dual local LLM/VLM brain support:** Automatic discovery and switching between **LM Studio** (including multimodal VLMs and `<think>` / `reasoning_content` recovery) and **Ollama** (native JSON grammar + anti-loop repetition penalty).
- **Dual ComfyUI image engines:**
  - **FLUX.1 Kontext Dev (`Q4_K_M` GGUF)** with `ModelSamplingFlux`, `beta` scheduler, and `ReferenceLatent` guided editing.
  - **Local SDXL Checkpoints** with real CFG, scoped `negative_prompt` guards, `PerturbedAttentionGuidance (PAG)` in `Estándar`, and 2-pass `1.25×` Hi-Res Polish (`ImageScaleBy` + `VAEEncode`) in `Máxima`.
- **Modular Face & Hand Detailer (Impact Pack + Ultralytics YOLOv8):** Optional `Auto | Off | Rostro | Rostro+Manos` selector with automatic capability detection, post-Hi-Res chaining in SDXL `Máxima`, surgical crop-only detailing in `Corregir / Mejorar`, and graceful fallback when Impact Pack is absent.
- **Six specialized creative profiles:** `Realismo`, `Anime`, `Real → Anime`, `Anime → Real`, `Objetos / Ropa`, and `Corregir / Mejorar`, with posture-coherent full-body framing (`standing`, `lying`, `seated`), selective T2I conversation history, and adaptive per-profile SDXL `img2img` denoise.
- **Full prompt & stage diagnostics:** Open-by-default inspection card displaying final positive/negative prompts, recipe badges (`PAG`, `Hi-Res 1.25×`, `FaceDetailer`, `Seed`), proportional per-stage timing bars, before/after comparison slider, and one-click Windows launchers (`INICIAR_KRONOS.bat`, `start_kronos.ps1`).
- **Automated test suite:** 28 offline unit and FastAPI/SSE integration tests passing with `pytest` and `ruff`.
