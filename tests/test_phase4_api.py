"""Phase 4 FastAPI REST + SSE streaming + file serving verification suite."""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.main import create_app
from tests.test_phase3_engine_and_orchestrator import StubImageEngine, StubLLM, StubVRAMManager


def _build_test_app(tmp_path: Path, *, cancel_on_execute: bool = False) -> tuple[Any, AppContainer]:
    mock_comfy = tmp_path / "mock_comfy"
    (mock_comfy / "custom_nodes" / "ComfyUI-Impact-Pack").mkdir(parents=True)
    (mock_comfy / "custom_nodes" / "ComfyUI-Impact-Subpack").mkdir(parents=True)
    mock_models = tmp_path / "mock_models"
    (mock_models / "checkpoints").mkdir(parents=True)
    (mock_models / "checkpoints" / "demo_sdxl_photoreal.safetensors").write_text("", encoding="utf-8")
    (mock_models / "ultralytics" / "bbox").mkdir(parents=True)
    (mock_models / "ultralytics" / "bbox" / "face_yolov8m.pt").write_text("", encoding="utf-8")
    (mock_models / "ultralytics" / "bbox" / "hand_yolov8s.pt").write_text("", encoding="utf-8")

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "api_data",
        comfyui_root=mock_comfy,
        comfyui_models_root=mock_models,
        sdxl_default_checkpoint="demo_sdxl_photoreal.safetensors",
        sdxl_extra_checkpoints_dir=None,
    )
    settings.ensure_data_dirs()
    vram = StubVRAMManager(settings)
    llm = StubLLM()
    engine = StubImageEngine(cancel_on_execute=cancel_on_execute)
    container = AppContainer(
        settings=settings,
        vram=vram,
        lmstudio=llm,
        ollama=llm,
        image_engine=engine,
    )
    app = create_app(container=container)
    return app, container


def _make_png_bytes(color: tuple[int, int, int] = (210, 80, 40)) -> bytes:
    buf = io.BytesIO()
    Image.new("RGB", (512, 512), color).save(buf, format="PNG")
    return buf.getvalue()


def _parse_sse(raw_body: str) -> list[tuple[str, dict[str, Any]]]:
    events: list[tuple[str, dict[str, Any]]] = []
    for block in raw_body.strip().split("\n\n"):
        if not block.strip() or block.startswith(":"):
            continue
        event_name = "message"
        data_lines: list[str] = []
        for line in block.splitlines():
            if line.startswith("event:"):
                event_name = line.split(":", 1)[1].strip()
            elif line.startswith("data:"):
                data_lines.append(line.split(":", 1)[1].strip())
        if data_lines:
            events.append((event_name, json.loads("\n".join(data_lines))))
    return events


async def test_system_status_telemetry_models_profiles_and_vram_free(tmp_path: Path) -> None:
    app, container = _build_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        status = await client.get("/api/system/status")
        assert status.status_code == 200
        body = status.json()
        assert body["config"]["primary_image_model"] == "flux1-kontext-dev-Q4_K_M.gguf"
        assert body["config"]["lmstudio_context_length"] == 8192
        assert body["engines"]["comfyui"]["online"] is True

        tel = await client.get("/api/system/telemetry")
        assert tel.status_code == 200
        assert tel.json()["gpu"]["available"] is True

        models = await client.get("/api/system/models")
        assert models.status_code == 200
        assert len(models.json()["lmstudio"]) == 1
        assert models.json()["lmstudio"][0]["supports_vision"] is True

        profiles = await client.get("/api/system/profiles")
        assert profiles.status_code == 200
        prof_body = profiles.json()
        assert len(prof_body["profiles"]) == 6
        engine_ids = [e["id"] for e in prof_body["image_engines"]]
        assert engine_ids == ["z_image_turbo", "flux_kontext", "sdxl_checkpoint"]
        sdxl_meta = next(e for e in prof_body["image_engines"] if e["id"] == "sdxl_checkpoint")
        assert sdxl_meta["available"] is True
        assert "demo_sdxl_photoreal.safetensors" in sdxl_meta["checkpoints"]
        assert prof_body["detailer"]["available"] is True
        assert prof_body["detailer"]["face_ready"] is True
        assert prof_body["detailer"]["hand_ready"] is True

        free = await client.post("/api/system/vram/free")
        assert free.status_code == 200
        assert free.json()["owner"] == "idle"
    await container.shutdown()


async def test_chat_crud_upload_sse_t2i_edit_and_file_cleanup(tmp_path: Path) -> None:
    app, container = _build_test_app(tmp_path)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        # 1. Create, rename, search chat
        created = await client.post(
            "/api/chats",
            json={
                "title": "Estudio Inicial",
                "brain_provider": "lmstudio",
                "brain_model": "stub-vlm",
                "profile_id": "realism",
            },
        )
        assert created.status_code == 201
        chat_id = created.json()["chat"]["id"]

        renamed = await client.patch(f"/api/chats/{chat_id}", json={"title": "Editorial Moda 85mm"})
        assert renamed.status_code == 200
        assert renamed.json()["chat"]["title"] == "Editorial Moda 85mm"

        search = await client.get("/api/chats", params={"q": "Editorial"})
        assert search.status_code == 200
        assert [c["id"] for c in search.json()["chats"]] == [chat_id]

        # 2. T2I generation + SSE stream
        gen_resp = await client.post(
            f"/api/chats/{chat_id}/generate",
            json={"prompt": "Un zorro rojo en bosque otoñal", "profile_id": "realism"},
        )
        assert gen_resp.status_code == 202
        job_id = gen_resp.json()["job_id"]

        sse_resp = await client.get(f"/api/jobs/{job_id}/events")
        assert sse_resp.status_code == 200
        parsed_events = _parse_sse(sse_resp.text)
        event_names = [name for name, _ in parsed_events]
        assert "progress" in event_names
        assert event_names[-1] == "completed"
        completed_payload = parsed_events[-1][1]
        out_asset_id = completed_payload["output_asset"]["id"]

        # Serve generated PNG via /api/assets/{id}/file
        out_file = await client.get(f"/api/assets/{out_asset_id}/file")
        assert out_file.status_code == 200
        assert out_file.headers["content-type"].startswith("image/png")
        assert len(out_file.content) > 100

        # 3. Upload reference image & run Edit via SSE
        up_resp = await client.post(
            f"/api/chats/{chat_id}/assets",
            files={"file": ("foto.png", _make_png_bytes(), "image/png")},
        )
        assert up_resp.status_code == 201
        upload_id = up_resp.json()["asset"]["id"]

        bad_up = await client.post(
            f"/api/chats/{chat_id}/assets",
            files={"file": ("bad.png", b"invalid bytes", "image/png")},
        )
        assert bad_up.status_code == 422

        edit_resp = await client.post(
            f"/api/chats/{chat_id}/generate",
            json={
                "prompt": "Convierte a estilo anime moderno conservando pose",
                "profile_id": "real_to_anime",
                "input_asset_id": upload_id,
            },
        )
        assert edit_resp.status_code == 202
        edit_sse = await client.get(f"/api/jobs/{edit_resp.json()['job_id']}/events")
        edit_events = _parse_sse(edit_sse.text)
        assert edit_events[-1][0] == "completed"
        assert edit_events[-1][1]["generation"]["mode"] == "edit"

        # 4. Upload a mask asset (`role=mask`) and run Auto-profile masked inpainting
        mask_up = await client.post(
            f"/api/chats/{chat_id}/assets?role=mask",
            files={"file": ("mask.png", _make_png_bytes((255, 255, 255)), "image/png")},
        )
        assert mask_up.status_code == 201
        assert mask_up.json()["asset"]["role"] == "mask"
        mask_id = mask_up.json()["asset"]["id"]

        mask_gen = await client.post(
            f"/api/chats/{chat_id}/generate",
            json={
                "prompt": "cambia la chaqueta a roja",
                "profile_id": "auto",
                "image_engine": "sdxl_checkpoint",
                "input_asset_id": upload_id,
                "mask_asset_id": mask_id,
            },
        )
        assert mask_gen.status_code == 202
        mask_sse = await client.get(mask_gen.json()["events_url"])
        mask_events = _parse_sse(mask_sse.text)
        assert mask_events[-1][0] == "completed"
        assert mask_events[-1][1]["generation"]["params"]["masked_inpaint"] is True
        assert mask_events[-1][1]["generation"]["params"]["requested_profile"] == "auto"

        # Verify hydrated thread has 3 generations & URL-decorated assets
        thread_resp = await client.get(f"/api/chats/{chat_id}")
        assert thread_resp.status_code == 200
        thread = thread_resp.json()
        assert len(thread["generations"]) == 3
        assert thread["generations"][1]["input_asset"]["url"].startswith("/api/assets/")
        assert thread["generations"][1]["output_asset"]["url"].startswith("/api/assets/")

        # Collect paths before deletion to verify disk cleanup
        saved_paths = [
            container.settings.data_path / g["output_asset"]["file_path"]
            for g in thread["generations"]
        ]
        assert all(p.exists() for p in saved_paths)

        del_resp = await client.delete(f"/api/chats/{chat_id}")
        assert del_resp.status_code == 200
        assert del_resp.json()["deleted"] is True
        assert all(not p.exists() for p in saved_paths)

    await container.shutdown()


async def test_sse_publishes_cancelled_event_cleanly(tmp_path: Path) -> None:
    app, container = _build_test_app(tmp_path, cancel_on_execute=True)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        chat_id = (await client.post("/api/chats", json={"title": "Cancel test"})).json()["chat"]["id"]
        job_id = (
            await client.post(f"/api/chats/{chat_id}/generate", json={"prompt": "Prueba cancelación"})
        ).json()["job_id"]
        sse = await client.get(f"/api/jobs/{job_id}/events")
        events = _parse_sse(sse.text)
        assert events[-1][0] == "cancelled"
    await container.shutdown()
