# Contributing to KRONOS STUDIO

Thanks for your interest in contributing to **KRONOS STUDIO**.

## Development Setup

1. **Python backend (Python 3.12+):**
   ```bash
   uv sync --python 3.12
   # or with pip:
   python -m venv .venv
   pip install -e ".[dev]"
   ```
2. **Frontend (Node.js 20+):**
   ```bash
   cd frontend
   npm install
   npm run build
   ```
3. **Configuration:**
   Copy `.env.example` to `.env` and point `COMFYUI_*`, `LMSTUDIO_*`, and `OLLAMA_*` variables to your local runtimes. Never commit `.env`, SQLite databases, generated media, or model weights.

## Quality Checks (Required Before Opening a PR)

Run all three checks locally and confirm zero errors:

```bash
# 1. Python linting
ruff check backend tests

# 2. Offline unit & API test suite (does not require GPU/models)
pytest -v -m "not live"

# 3. TypeScript & Vite production build
cd frontend && npm run build
```

If you have a live local GPU environment with LM Studio/Ollama and ComfyUI running, you can optionally run live integration tests:

```bash
pytest -v -m live
```

## Guidelines

- Keep PRs focused and small; include unit tests for any new workflow, translator rule, or API endpoint.
- Respect VRAM/RAM mutual-exclusion guardrails (`backend/core/vram_manager.py`) so 8 GB VRAM GPUs remain stable.
- Do not add personal paths, credentials, generated images, or model binaries.
- All contributions are submitted under the **Apache License 2.0** (see [LICENSE](LICENSE)).
