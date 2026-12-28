"""Phase 39 tests: Organized date+category output folders, open-folder API, delete-asset disk/DB cleanup,
and legacy flat output reorganization."""

from __future__ import annotations

import os
from datetime import datetime
from pathlib import Path

from fastapi.testclient import TestClient

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.core.output_organizer import (
    build_organized_output_path,
    reorganize_legacy_flat_outputs,
)
from backend.db import Database, KronosRepository
from backend.main import create_app


def test_build_organized_output_path_groups_by_date_and_category(tmp_path: Path) -> None:
    data_dir = tmp_path / "data"
    dt = datetime(2026, 12, 26, 9, 45, 0)
    abs_mp4, rel_mp4 = build_organized_output_path(
        data_dir=data_dir,
        category="historias_chat",
        title_or_prompt="El Espejo del Baño",
        gen_id="abcdef1234567890",
        ext=".mp4",
        created_dt=dt,
    )
    assert abs_mp4.parent == (data_dir / "outputs" / "2026-12-26" / "historias_chat").resolve()
    assert abs_mp4.parent.exists()
    assert rel_mp4 == "outputs/2026-12-26/historias_chat/0945_el_espejo_del_bano_abcdef.mp4"

    abs_cov, rel_cov = build_organized_output_path(
        data_dir=data_dir,
        category="historias_chat",
        title_or_prompt="El Espejo del Baño",
        gen_id="abcdef1234567890",
        ext=".png",
        suffix="portada",
        created_dt=dt,
    )
    assert abs_cov.parent == abs_mp4.parent
    assert rel_cov.endswith("_portada.png")


def test_open_folder_delete_asset_and_legacy_reorganize_endpoints(
    tmp_path: Path, monkeypatch
) -> None:
    monkeypatch.setenv("KRONOS_DISABLE_OS_OPEN", "1")
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    chat = repo.create_chat(title="Carpeta Test", brain_provider="ollama", brain_model="stub")

    # Seed a legacy flat video + cover directly inside `data/outputs/`
    legacy_vid = settings.outputs_dir / "legacy123.mp4"
    legacy_vid.write_bytes(b"FAKE_MP4_DATA_1234567890")
    legacy_cov = settings.outputs_dir / "legacy123_cover.png"
    legacy_cov.write_bytes(b"FAKE_PNG_DATA_1234567890")

    vid_asset = repo.create_asset(
        chat_id=chat["id"],
        asset_type="video",
        role="output",
        file_path="outputs/legacy123.mp4",
        original_filename="legacy123.mp4",
        mime_type="video/mp4",
        width=1080,
        height=1920,
        size_bytes=legacy_vid.stat().st_size,
        sha256="a" * 64,
    )
    cov_asset = repo.create_asset(
        chat_id=chat["id"],
        asset_type="image",
        role="reference",
        file_path="outputs/legacy123_cover.png",
        original_filename="legacy123_cover.png",
        mime_type="image/png",
        width=1080,
        height=1920,
        size_bytes=legacy_cov.stat().st_size,
        sha256="b" * 64,
    )
    gen = repo.create_generation(
        chat_id=chat["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="stub",
        profile_id="auto",
    )
    repo.update_generation(
        gen["id"],
        status="completed",
        output_asset_id=vid_asset["id"],
        positive_prompt="Historia del Pasillo",
        params={
            "creative_format": "chat_story",
            "chat_story": True,
            "story_title": "Historia del Pasillo",
            "thumbnail_asset_id": cov_asset["id"],
            "thumbnail_url": f"/api/assets/{cov_asset['id']}/file",
        },
        completed=True,
    )

    # Also seed a cached social export for this asset
    exports_dir = settings.data_path / "exports"
    exports_dir.mkdir(parents=True, exist_ok=True)
    cached_exp = exports_dir / f"{vid_asset['id']}_vertical.mp4"
    cached_exp.write_bytes(b"EXPORT_DATA")

    # Run legacy reorganization -> moves both video & cover into `outputs/<YYYY-MM-DD>/historias_chat/`!
    reorg = reorganize_legacy_flat_outputs(db, settings.data_path)
    assert reorg["moved"] == 2
    assert not legacy_vid.exists()
    assert not legacy_cov.exists()

    updated_vid = repo.get_asset(vid_asset["id"])
    assert updated_vid is not None
    assert "/historias_chat/" in updated_vid["file_path"]
    organized_vid_abs = settings.data_path / updated_vid["file_path"]
    assert organized_vid_abs.exists()

    container = AppContainer(settings=settings, db=db, repo=repo)
    app = create_app(container=container)
    with TestClient(app) as client:
        # 1. File still serves over HTTP from organized subfolder!
        r_file = client.get(f"/api/assets/{vid_asset['id']}/file")
        assert r_file.status_code == 200
        assert r_file.content == b"FAKE_MP4_DATA_1234567890"

        # 2. Open asset folder highlights exact organized file without duplicating!
        r_open = client.post(f"/api/assets/{vid_asset['id']}/open-folder")
        assert r_open.status_code == 200
        body_open = r_open.json()
        assert body_open["opened"] is True
        assert body_open["simulated"] is True
        assert Path(body_open["path"]) == organized_vid_abs.resolve()

        # 3. Open root outputs folder works!
        r_root = client.post("/api/system/outputs/open-folder")
        assert r_root.status_code == 200
        assert r_root.json()["opened"] is True

        # 4. Delete asset removes video + companion cover + cached export from disk & SQLite, cleaning empty dirs!
        r_del = client.delete(f"/api/assets/{vid_asset['id']}")
        assert r_del.status_code == 200
        del_data = r_del.json()
        assert del_data["deleted"] is True
        assert del_data["removed_files"] == 3  # video + cover + cached export
        assert not organized_vid_abs.exists()
        assert not cached_exp.exists()
        assert not organized_vid_abs.parent.exists()  # empty category dir cleaned up!
        assert repo.get_asset(vid_asset["id"]) is None
        assert repo.get_asset(cov_asset["id"]) is None
        # Generation row stays intact with output_asset_id=None (no crash in chat thread!)
        gen_after = repo.get_generation(gen["id"])
        assert gen_after is not None
        assert gen_after["output_asset_id"] is None
        assert "thumbnail_asset_id" not in gen_after["params"]
        assert os.environ.get("KRONOS_DISABLE_OS_OPEN") == "1"


def test_windows_explorer_select_handles_spaces_in_path(tmp_path: Path, monkeypatch) -> None:
    """Ensure paths containing spaces (like 'KRONOS STUDIO') pass raw `explorer.exe /select,\"...\"`."""
    from backend.core import output_organizer

    data_dir = tmp_path / "KRONOS STUDIO" / "data"
    vid = data_dir / "outputs" / "2026-12-27" / "historias_chat" / "1839_demo.mp4"
    vid.parent.mkdir(parents=True, exist_ok=True)
    vid.write_bytes(b"MP4")

    monkeypatch.delenv("KRONOS_DISABLE_OS_OPEN", raising=False)
    monkeypatch.setattr(output_organizer.sys, "platform", "win32")
    captured: list[object] = []

    def _fake_popen(cmd, *args, **kwargs):
        captured.append(cmd)

    monkeypatch.setattr(output_organizer.subprocess, "Popen", _fake_popen)
    res = output_organizer.open_path_in_file_manager(data_dir=data_dir, target_path=vid, select_file=True)
    assert res["opened"] is True
    assert len(captured) == 1
    cmd_str = captured[0]
    assert isinstance(cmd_str, str)
    assert cmd_str.startswith('explorer.exe /select,"')
    assert "KRONOS STUDIO" in cmd_str
    assert cmd_str.endswith('.mp4"')

