"""Phase 3 LIVE end-to-end test on real RTX 4060: LM Studio (ctx 8192) -> VRAM barrier -> ComfyUI FLUX.1 Kontext (T2I + Edit)."""

from __future__ import annotations

from pathlib import Path

import pytest
from PIL import Image, ImageStat

from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.vram_manager import VRAMManager
from backend.db import Database, KronosRepository
from backend.image_engine import ComfyUIClient, PipelineProgressEvent


def _image_rgb_stddev(path: Path) -> float:
    with Image.open(path) as img:
        stat = ImageStat.Stat(img.convert("RGB"))
        return sum(stat.stddev) / 3.0


@pytest.mark.live
async def test_live_end_to_end_t2i_and_edit_on_rtx4060(tmp_path: Path) -> None:
    """Real full-stack test:
    1. T2I from scratch (Spanish prompt -> Gemma 4 26B VLM ctx=8192 -> lms unload -> ComfyUI auto-start --lowvram -> FLUX.1 Kontext Dev Q4_K_M -> PNG + SQLite stages + POST /free).
    2. Edit / Real->Anime on the real generated photo (Vision VLM ctx=8192 -> lms unload -> /upload/image -> FLUX.1 Kontext Edit with FluxKontextImageScale + ReferenceLatent -> PNG + SQLite stages + POST /free).
    """
    settings = Settings(
        kronos_data_dir=tmp_path / "live_data",
        comfyui_lowvram=True,
        comfyui_reserve_vram_gb=0.75,
        comfyui_auto_start=True,
        comfyui_free_after_generation=True,
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    vram = VRAMManager(settings)
    comfy = ComfyUIClient(settings)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        image_engine=comfy,
    )

    chat = repo.create_chat(
        title="Live E2E FLUX.1 Kontext",
        brain_provider="lmstudio",
        brain_model=settings.lmstudio_default_model,
        profile_id="realism",
    )

    try:
        # ── 1. REAL TEXT-TO-IMAGE (1024x1024, 16 steps) ────────────────────
        t2i_events: list[PipelineProgressEvent] = []
        t2i_res = await orch.run_generation(
            chat_id=chat["id"],
            user_prompt=(
                "Un zorro rojo sentado sobre un banco de madera en un bosque otoñal "
                "al atardecer con luz dorada natural, retrato fotográfico con lente 85mm."
            ),
            profile_id="realism",
            param_overrides={"width": 1024, "height": 1024, "steps": 16, "guidance": 2.5},
            progress_callback=t2i_events.append,
        )

        assert t2i_res.generation["status"] == "completed"
        assert t2i_res.output_asset is not None
        t2i_path = settings.data_path / t2i_res.output_asset["file_path"]
        assert t2i_path.exists()
        assert t2i_res.output_asset["width"] == 1024
        assert t2i_res.output_asset["height"] == 1024
        t2i_std = _image_rgb_stddev(t2i_path)
        assert t2i_std > 15.0, f"T2I image appears blank/flat (stddev={t2i_std:.2f})"
        assert any(e.step is not None and e.total_steps == 16 for e in t2i_events)
        assert len(t2i_res.generation["stages"]) == 6

        # ── 2. REAL IMAGE-TO-EDIT (Real -> Anime on generated fox photo) ──
        upload = orch.register_upload(
            chat_id=chat["id"],
            content_bytes=t2i_path.read_bytes(),
            original_filename="zorro_t2i.png",
        )
        edit_events: list[PipelineProgressEvent] = []
        edit_res = await orch.run_generation(
            chat_id=chat["id"],
            user_prompt=(
                "Transforma esta fotografía en una ilustración estilo anime japonés moderno "
                "de alta calidad conservando exactamente el zorro, su pose, el banco de madera "
                "y el bosque otoñal."
            ),
            profile_id="real_to_anime",
            input_asset_id=upload["id"],
            param_overrides={"steps": 16, "guidance": 2.5},
            progress_callback=edit_events.append,
        )

        assert edit_res.generation["status"] == "completed"
        assert edit_res.generation["mode"] == "edit"
        assert edit_res.output_asset is not None
        edit_path = settings.data_path / edit_res.output_asset["file_path"]
        assert edit_path.exists()
        assert edit_res.output_asset["sha256"] != upload["sha256"]
        edit_std = _image_rgb_stddev(edit_path)
        assert edit_std > 15.0, f"Edited image appears blank/flat (stddev={edit_std:.2f})"
        assert any(e.step is not None and e.total_steps == 16 for e in edit_events)
        assert len(edit_res.generation["stages"]) == 6

        # Verify post-generation VRAM/RAM cleanliness while ComfyUI is idle
        final_snap = await vram.get_snapshot()
        assert await vram.list_lmstudio_loaded_models() == []
        assert final_snap.gpu.vram_free_mb >= 5500

        t2i_stages = {s["stage_name"]: s["duration_ms"] for s in t2i_res.generation["stages"]}
        edit_stages = {s["stage_name"]: s["duration_ms"] for s in edit_res.generation["stages"]}
        print(
            "\n[LIVE PHASE 3 E2E SUMMARY]\n"
            f"  T2I  : {t2i_res.output_asset['width']}x{t2i_res.output_asset['height']} "
            f"({t2i_res.output_asset['size_bytes'] // 1024} KB, stddev={t2i_std:.1f}) "
            f"total={t2i_res.total_duration_ms}ms | stages={t2i_stages}\n"
            f"  EDIT : {edit_res.output_asset['width']}x{edit_res.output_asset['height']} "
            f"({edit_res.output_asset['size_bytes'] // 1024} KB, stddev={edit_std:.1f}) "
            f"total={edit_res.total_duration_ms}ms | stages={edit_stages}\n"
            f"  FINAL MEMORY: VRAM free={final_snap.gpu.vram_free_mb}/{final_snap.gpu.vram_total_mb} MiB | "
            f"RAM avail={final_snap.ram.ram_available_mb} MiB"
        )
    finally:
        comfy.stop_managed_process()
