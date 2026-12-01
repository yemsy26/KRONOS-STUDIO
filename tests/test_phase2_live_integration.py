"""Phase 2 LIVE integration tests against real RTX 4060, LM Studio (ctx 8192), and Ollama."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageDraw

from backend.config import get_settings
from backend.core.vram_manager import VRAMManager
from backend.llm import LMStudioClient, OllamaClient, PromptTranslator


@pytest.mark.live
async def test_live_telemetry_and_engine_discovery() -> None:
    settings = get_settings()
    vram = VRAMManager(settings)
    snap = await vram.get_snapshot()

    assert snap.gpu.available is True
    assert "4060" in snap.gpu.name
    assert snap.gpu.vram_total_mb >= 8000
    assert snap.ram.ram_total_mb >= 30000

    ollama = OllamaClient(settings)
    o_health = await ollama.health()
    assert o_health.online is True
    o_rel = await vram.release_ollama()
    assert o_rel.released is True

    lms = LMStudioClient(settings)
    l_health = await lms.health()
    assert l_health.online is True
    models = await lms.list_models()
    model_ids = [m.id for m in models]

    # Must include usable VLMs and exclude embeddings / unrunnable 1T draft
    assert settings.lmstudio_default_model in model_ids
    assert "text-embedding-nomic-embed-text-v1.5" not in model_ids
    assert "mistral-large-4-1t-a52b" not in model_ids
    default_meta = next(m for m in models if m.id == settings.lmstudio_default_model)
    assert default_meta.supports_vision is True


@pytest.mark.live
async def test_live_lmstudio_ctx_8192_t2i_vision_edit_and_vram_release(tmp_path: Path) -> None:
    """End-to-end live verification:
    1. Prepare GPU for LLM.
    2. Enforce LM Studio load at context <= 8192 (reloading if 65536 was active).
    3. Translate Spanish T2I prompt (realism).
    4. Translate Spanish Vision Edit prompt with real attached image (objects_apparel).
    5. Execute `prepare_for_comfyui()` barrier (`lms unload --all`) and verify real VRAM/RAM release.
    """
    settings = get_settings()
    vram = VRAMManager(settings)
    lms = LMStudioClient(settings)
    translator = PromptTranslator()

    await vram.prepare_for_llm("lmstudio")
    model_id = settings.lmstudio_default_model

    # 1. Text-to-Image translation
    t2i_plan = await translator.translate(
        client=lms,
        model_id=model_id,
        user_prompt="Un café artesanal minimalista en Tokio bajo lluvia suave de noche, estilo cine.",
        profile_id="realism",
        context_length=8192,
    )
    assert t2i_plan.mode == "t2i"
    assert t2i_plan.used_vision is False
    assert t2i_plan.context_length is not None and t2i_plan.context_length <= 8192
    assert len(t2i_plan.positive_prompt) >= 20
    assert t2i_plan.negative_prompt != ""
    assert t2i_plan.assistant_reply != ""
    assert t2i_plan.params.seed > 0

    # Verify live `lms ps --json` reports contextLength == 8192
    loaded_ps = await vram.list_lmstudio_loaded_models()
    assert len(loaded_ps) == 1
    assert int(loaded_ps[0]["contextLength"]) == 8192

    # 2. Vision Image-to-Edit translation with a crisp synthetic reference image
    ref_img = tmp_path / "red_cube_scene.png"
    canvas = Image.new("RGB", (512, 512), (24, 58, 128))  # deep blue studio background
    draw = ImageDraw.Draw(canvas)
    draw.rectangle([156, 156, 356, 356], fill=(215, 35, 35), outline=(255, 220, 220), width=4)
    canvas.save(ref_img)

    edit_plan = await translator.translate(
        client=lms,
        model_id=model_id,
        user_prompt="Cambia el objeto rojo del centro por una taza de cerámica blanca mate conservando el fondo azul.",
        profile_id="objects_apparel",
        input_image_path=ref_img,
        context_length=8192,
    )
    assert edit_plan.mode == "edit"
    assert edit_plan.used_vision is True
    assert edit_plan.context_length == 8192
    assert edit_plan.edit_instruction != ""
    assert len(edit_plan.positive_prompt) >= 20

    # 3. Real mutual-exclusion memory release barrier before ComfyUI
    comfy_prep = await vram.prepare_for_comfyui(enforce_thresholds=True)
    assert comfy_prep["thresholds_met"] is True
    assert await vram.list_lmstudio_loaded_models() == []
    assert await vram.list_ollama_running_models() == []

    after_snap = comfy_prep["snapshot"]
    assert after_snap["gpu"]["vram_free_mb"] >= settings.vram_min_free_mb_for_comfy
    assert after_snap["ram"]["ram_available_mb"] >= settings.ram_min_free_mb_for_comfy
    print(
        "\n[LIVE PHASE 2 SUMMARY]\n"
        f"  Model: {model_id} (ctx={t2i_plan.context_length})\n"
        f"  T2I ({t2i_plan.llm_duration_ms}ms): {t2i_plan.positive_prompt[:140]}...\n"
        f"  Vision Edit ({edit_plan.llm_duration_ms}ms): {edit_plan.positive_prompt[:140]}...\n"
        f"  Post-unload VRAM free: {after_snap['gpu']['vram_free_mb']} MiB / "
        f"{after_snap['gpu']['vram_total_mb']} MiB | "
        f"RAM avail: {after_snap['ram']['ram_available_mb']} MiB"
    )
