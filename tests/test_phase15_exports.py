import asyncio
import shutil
import subprocess

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.image_engine import publishing as pub
from backend.main import create_app


@pytest.mark.parametrize(("text", "profiles"), [
    ("Video para TikTok, Instagram Reels y YouTube Shorts", ["vertical"]),
    ("Exporta para YouTube y mi página web", ["landscape", "web"]),
    ("Para TikTok, Instagram y mi página web", ["vertical", "feed", "web"]),
    ("Imagen cuadrada para redes sociales", ["square"]),
    ("Historia de Instagram", ["vertical"]),
    ("Foto para Instagram 4:5", ["feed"]),
    ("Video para YouTube en vertical", ["vertical"]),
    ('El relojero dice "sígueme en TikTok y en mi web"', []),
    ("Retrato con shorts azules junto a una cámara web", []),
    ("Video para redes sociales, solo el original", []),
])
def test_profiles(text, profiles):
    assert pub.targets(text, video=True) == profiles


def test_edits_do_not_bypass_generation():
    assert not pub.export_only("Convierte a estilo anime para Instagram")
    assert not pub.export_only("Convierte a video para TikTok")
    assert not pub.export_only("Exporta el clip sin audio para TikTok")
    assert pub.export_only("Prepáralo para mi página web")


def setup_chat(tmp_path):
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data", comfyui_models_root=tmp_path / "models")
    app = AppContainer(settings=settings)
    chat = app.repo.create_chat(title="Export", brain_provider="ollama", brain_model="", profile_id="auto")
    src = settings.data_path / "outputs" / "logo.png"
    Image.new("RGBA", (600, 240), (250, 20, 20, 160)).save(src)
    asset = app.repo.create_asset(chat_id=chat["id"], role="output", file_path="outputs/logo.png",
                                  mime_type="image/png", width=600, height=240)
    return app, chat["id"], asset, src


def test_download_profiles_and_cleanup(tmp_path):
    app, chat_id, asset, src = setup_chat(tmp_path)
    original = src.read_bytes()
    url = f"/api/chats/{chat_id}/assets/{asset['id']}/exports/"
    web = pub.export_path(app.settings.data_path, asset, "web")
    with TestClient(create_app(app)) as client:
        assert client.post(url + "other").status_code == 422
        assert client.post(url.replace(chat_id, "other") + "web").status_code == 404
        assert client.get(f"/api/assets/{asset['id']}/exports/web").status_code == 404
        first = client.post(url + "web").json()
        with Image.open(web) as im:
            assert im.format == "WEBP" and im.size == (600, 240) and im.getpixel((0, 0))[3] == 160
        stamp = web.stat().st_mtime_ns
        assert client.post(url + "web").json() == first
        assert web.stat().st_mtime_ns == stamp
        response = client.get(first["url"], headers={"Range": "bytes=0-3"})
        assert response.status_code == 206 and response.content == b"RIFF"
        assert response.headers["content-type"] == "image/webp"
        assert client.post(url + "vertical").status_code == 200
        jpg = pub.export_path(app.settings.data_path, asset, "vertical")
        with Image.open(jpg) as im:
            assert im.format == "JPEG" and im.size == (1080, 1920)
            assert im.getpixel((540, 960))[0] > im.getpixel((540, 20))[0]
        assert src.read_bytes() == original
        assert client.delete(f"/api/chats/{chat_id}").status_code == 200
        assert not jpg.exists() and not web.exists()


async def test_chat_export_uses_original_without_models(tmp_path):
    app, chat_id, asset, src = setup_chat(tmp_path)
    original = src.read_bytes()
    result = await app.orchestrator.run_generation(
        chat_id=chat_id, user_prompt="Expórtala para Instagram y web", auto_route=True
    )
    assert result.input_asset["id"] == asset["id"] and result.output_asset is None
    assert result.generation["engine_name"] == "local_export"
    assert app.repo.get_asset_origin_generation(asset["id"]) is None
    thread = app.repo.get_chat_thread(chat_id)
    saved = thread["messages"][-1]["generation"]
    assert [row["profile"] for row in saved["params"]["exports"]] == ["feed", "web"]
    assert saved["stages"][-1]["status"] == "completed"
    assert src.read_bytes() == original


@pytest.mark.skipif(not shutil.which("ffmpeg") or not shutil.which("ffprobe"), reason="FFmpeg requerido")
@pytest.mark.parametrize("audio", [True, False])
async def test_mp4_faststart_audio_and_cpu_fallback(tmp_path, monkeypatch, audio):
    src = tmp_path / "source.mp4"
    tone = ["-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "aac"] if audio else []
    await asyncio.to_thread(subprocess.run, ["ffmpeg", "-loglevel", "error", "-f", "lavfi", "-i",
                    "testsrc2=s=320x180:r=32:d=1", *tone, "-c:v", "libx264", str(src)], check=True)
    original = src.read_bytes()
    asset = {"id": "sample", "asset_type": "video", "file_path": src.name}
    run = asyncio.create_subprocess_exec

    async def no_gpu(*args, **kwargs):
        return await run(*["missing_encoder" if arg == "h264_nvenc" else arg for arg in args], **kwargs)

    monkeypatch.setattr(asyncio, "create_subprocess_exec", no_gpu)
    profile = "web" if audio else "square"
    result = await pub.prepare_export(tmp_path, asset, profile)
    path = pub.export_path(tmp_path, asset, profile)
    meta = pub._probe(path)
    assert result["encoder"] == "libx264"
    assert meta["codec_name"] == "h264" and meta["pix_fmt"] == "yuv420p"
    assert meta["audio"] == ("aac" if audio else None)
    assert meta["seconds"] == pytest.approx(1, abs=1/30) and meta["avg_frame_rate"] == "30/1"
    raw = path.read_bytes()
    assert raw.index(b"moov") < raw.index(b"mdat")
    assert src.read_bytes() == original
