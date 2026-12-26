"""Phase 1 verification suite: configuration, external runtime check, and SQLite WAL persistence."""

from __future__ import annotations

import sqlite3
from pathlib import Path

import pytest

from backend.config import Settings
from backend.db import CURRENT_SCHEMA_VERSION, Database, KronosRepository


def test_settings_defaults_and_comfyui_asset_verification(tmp_path: Path) -> None:
    comfy_root = tmp_path / "ComfyUI"
    comfy_root.mkdir()
    comfy_py = tmp_path / "python.exe"
    comfy_py.write_text("", encoding="utf-8")
    models_root = tmp_path / "models"
    for rel in (
        "unet/flux1-kontext-dev-Q4_K_M.gguf",
        "text_encoders/clip_l.safetensors",
        "text_encoders/t5-v1_1-xxl-encoder-Q5_K_M.gguf",
        "vae/ae.safetensors",
        "checkpoints/demo_sdxl.safetensors",
        "ultralytics/bbox/face_yolov8m.pt",
        "ultralytics/bbox/hand_yolov8s.pt",
    ):
        p = models_root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("", encoding="utf-8")
    (comfy_root / "custom_nodes" / "ComfyUI-Impact-Pack").mkdir(parents=True)
    (comfy_root / "custom_nodes" / "ComfyUI-Impact-Subpack").mkdir(parents=True)

    settings = Settings(
        _env_file=None,
        comfyui_root=comfy_root,
        comfyui_python=comfy_py,
        comfyui_models_root=models_root,
        sdxl_extra_checkpoints_dir=None,
    )
    assert settings.lmstudio_context_length == 8192
    assert settings.comfyui_lowvram is True
    assert settings.flux_kontext_unet == "flux1-kontext-dev-Q4_K_M.gguf"

    assets = settings.verify_comfyui_assets()
    missing = [k for k, v in assets.items() if not v["exists"]]
    assert missing == [], f"Missing expected ComfyUI/FLUX assets: {missing}"
    assert settings.list_local_sdxl_checkpoints() == ["demo_sdxl.safetensors"]

    detailer = settings.detect_local_detailer_models()
    assert detailer["available"] is True
    assert detailer["face_ready"] is True
    assert detailer["hand_ready"] is True


def test_database_wal_mode_and_idempotent_init(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos_test.db")
    info_first = db.initialize()
    info_second = db.initialize()

    assert info_first["journal_mode"] == "wal"
    assert info_first["foreign_keys"] is True
    assert info_first["schema_version"] == CURRENT_SCHEMA_VERSION
    assert info_first["tables"] == [
        "assets",
        "chat_daily_episodes",
        "chat_series_showrunners",
        "chats",
        "generation_stages",
        "generations",
        "messages",
        "schema_migrations",
        "series_entities",
        "series_episodes",
        "series_voices",
    ]
    assert info_second == info_first


def test_chat_crud_rename_and_archive(tmp_path: Path) -> None:
    db = Database(tmp_path / "chats.db")
    db.initialize()
    repo = KronosRepository(db)

    c1 = repo.create_chat(
        title="Retratos realistas",
        brain_provider="lmstudio",
        brain_model="gemma-4-26b-a4b-it",
        profile_id="realism",
    )
    c2 = repo.create_chat(
        title="Anime estudio",
        brain_provider="ollama",
        brain_model="qwen2.5vl:7b",
        profile_id="anime",
    )

    renamed = repo.update_chat(c1["id"], title="Retratos editoriales 85mm", profile_id="enhance_fix")
    assert renamed is not None
    assert renamed["title"] == "Retratos editoriales 85mm"
    assert renamed["profile_id"] == "enhance_fix"

    with pytest.raises(ValueError):
        repo.update_chat(c1["id"], title="   ")

    # Archive c2 and verify default listing excludes archived threads
    repo.update_chat(c2["id"], is_archived=True)
    active = repo.list_chats(include_archived=False)
    all_chats = repo.list_chats(include_archived=True)
    assert [c["id"] for c in active] == [c1["id"]]
    assert len(all_chats) == 2


def test_full_generation_lifecycle_stages_and_cascade(tmp_path: Path) -> None:
    db = Database(tmp_path / "lifecycle.db")
    db.initialize()
    repo = KronosRepository(db)

    chat = repo.create_chat(
        title="Transformación Real a Anime",
        brain_provider="lmstudio",
        brain_model="qwen3.6-35b-a3b",
        profile_id="real_to_anime",
    )
    upload = repo.create_asset(
        chat_id=chat["id"],
        role="upload",
        file_path="uploads/source.png",
        original_filename="foto.png",
        mime_type="image/png",
        width=1024,
        height=1024,
        size_bytes=204800,
        sha256="abc123",
    )
    user_msg = repo.add_message(
        chat_id=chat["id"],
        role="user",
        content="Pasa esta foto a estilo anime manteniendo el rostro y la chaqueta.",
        input_asset_id=upload["id"],
    )
    gen = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=user_msg["id"],
        mode="edit",
        brain_provider="lmstudio",
        brain_model="qwen3.6-35b-a3b",
        profile_id="real_to_anime",
        input_asset_id=upload["id"],
        params={"steps": 20, "guidance": 2.5, "seed": 424242},
    )

    stage_names = [
        "vram_prepare",
        "llm_plan",
        "vram_release_llm",
        "comfy_boot",
        "comfy_execute",
        "post_cleanup",
    ]
    for idx, name in enumerate(stage_names, start=1):
        st = repo.start_stage(
            generation_id=gen["id"],
            stage_name=name,
            vram_used_mb=500 * idx,
            ram_used_mb=8000 + 200 * idx,
        )
        finished = repo.finish_stage(
            st["id"],
            status="completed",
            duration_ms=250 * idx,
            details={"step_index": idx},
        )
        assert finished is not None
        assert finished["status"] == "completed"
        assert finished["duration_ms"] == 250 * idx

    output = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        file_path="outputs/result.png",
        mime_type="image/png",
        width=1024,
        height=1024,
        size_bytes=512000,
        sha256="def456",
    )
    assistant_msg = repo.add_message(
        chat_id=chat["id"],
        role="assistant",
        content="Transformación completada con FLUX.1 Kontext Dev.",
    )
    completed = repo.update_generation(
        gen["id"],
        status="completed",
        assistant_message_id=assistant_msg["id"],
        positive_prompt="Transform into high quality anime illustration, preserve face and jacket.",
        negative_prompt="blurry, distorted anatomy",
        edit_instruction="Convert portrait to crisp modern anime style while preserving identity.",
        llm_reasoning="Detected portrait with denim jacket; preserved pose and lighting.",
        output_asset_id=output["id"],
        total_duration_ms=5250,
        completed=True,
    )
    assert completed is not None
    assert completed["status"] == "completed"
    assert completed["completed_at"] is not None

    thread = repo.get_chat_thread(chat["id"])
    assert thread is not None
    assert len(thread["messages"]) == 2
    assert thread["messages"][0]["input_asset"]["id"] == upload["id"]
    assert thread["messages"][1]["generation"]["id"] == gen["id"]
    assert thread["messages"][1]["generation"]["output_asset"]["id"] == output["id"]
    assert len(thread["messages"][1]["generation"]["stages"]) == 6
    assert thread["messages"][1]["generation"]["params"]["seed"] == 424242

    # Verify ON DELETE CASCADE removes all child records cleanly
    assert repo.delete_chat(chat["id"]) is True
    assert repo.get_chat(chat["id"]) is None
    assert repo.get_generation(gen["id"]) is None
    assert repo.get_asset(upload["id"]) is None
    with db.read_connection() as conn:
        stage_count = conn.execute("SELECT COUNT(*) FROM generation_stages").fetchone()[0]
        msg_count = conn.execute("SELECT COUNT(*) FROM messages").fetchone()[0]
    assert stage_count == 0
    assert msg_count == 0


def test_schema_check_constraints_reject_invalid_values(tmp_path: Path) -> None:
    db = Database(tmp_path / "constraints.db")
    db.initialize()
    repo = KronosRepository(db)

    with pytest.raises(sqlite3.IntegrityError):
        repo.create_chat(title="Invalid provider", brain_provider="openai")

    chat = repo.create_chat(title="Valid chat")
    with pytest.raises(sqlite3.IntegrityError):
        repo.create_generation(
            chat_id=chat["id"],
            brain_provider="lmstudio",
            brain_model="qwen3.6-35b-a3b",
            profile_id="realism",
            modality="audio",
        )
