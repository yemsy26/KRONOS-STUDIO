"""Phase 34 tests: In-chat photos, PNG covers & Part 2 continuity, Bible ZIP export/import & Env Doctor."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.config import Settings
from backend.core.env_doctor import run_environment_doctor
from backend.core.orchestrator import KronosOrchestrator
from backend.core.vram_manager import (
    GpuTelemetry,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.db.database import Database
from backend.db.repository import KronosRepository
from backend.db.series_bible import SeriesBibleStore
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.image_engine.chat_story_renderer import (
    render_chat_story_thumbnail,
    render_chat_story_video,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    detect_chat_story_request,
)
from backend.main import create_app


def _write_test_wav(path: Path, duration_s: float = 1.3, freq: float = 380.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(9500 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_in_chat_photo_bubble_and_cover_thumbnail_render(tmp_path: Path) -> None:
    photo = tmp_path / "hallway.png"
    Image.new("RGB", (768, 576), (34, 48, 72)).save(photo)
    av = tmp_path / "tobi.png"
    Image.new("RGB", (256, 256), (220, 110, 45)).save(av)

    chars = [
        ChatCharacterSpec(name="Tobi", slug="tobi", side="left", name_color_hex="#C84B31", gender="male"),
        ChatCharacterSpec(name="Nala", slug="nala", side="right", name_color_hex="#B83280", gender="female"),
    ]
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Tobi", text_es="Escuché algo en el pasillo 😨", timestamp_label="20:00"),
        ChatMessageItem(
            index=1,
            kind="photo",
            speaker="Tobi",
            text_es="Miren la puerta abierta 😱",
            photo_prompt_en="dark hallway door ajar smartphone flash photo",
            timestamp_label="20:00",
        ),
        ChatMessageItem(index=2, kind="message", speaker="Nala", text_es="Sal de ahí ahora mismo", timestamp_label="20:01"),
    ]
    mp4 = tmp_path / "with_photo.mp4"
    info = render_chat_story_video(
        messages=msgs,
        message_durations_s=[1.0, 1.5, 1.0],
        characters=chars,
        avatar_paths={"tobi": av},
        photo_paths={1: photo},
        output_path=mp4,
        work_dir=tmp_path / "work",
        aspect_ratio="9:16",
        layout_mode="viral_strip",
    )
    assert info["rendered"] is True
    assert info["photo_count"] == 1
    assert mp4.exists() and mp4.stat().st_size > 10000

    # High-CTR PNG Cover thumbnail (0 VRAM)
    thumb_916 = render_chat_story_thumbnail(
        output_path=tmp_path / "cover_916.png",
        title_es="La Puerta del Pasillo",
        hook_quote_es="Miren la puerta abierta 😱",
        speaker=chars[0],
        avatar_path=av,
        hero_photo_path=photo,
        genre="horror",
        part_number=2,
        aspect_ratio="9:16",
    )
    assert thumb_916.exists()
    with Image.open(thumb_916) as im:
        assert im.size == (1080, 1920)

    thumb_169 = render_chat_story_thumbnail(
        output_path=tmp_path / "cover_169.png",
        title_es="La Puerta del Pasillo",
        hook_quote_es="Escuché algo en el pasillo 😨",
        speaker=chars[0],
        genre="suspense",
        part_number=1,
        aspect_ratio="16:9",
    )
    with Image.open(thumb_169) as im:
        assert im.size == (1280, 720)


def test_bible_zip_export_import_roundtrip_and_rest_api(tmp_path: Path) -> None:
    # Source PC Bible
    s1 = Settings(_env_file=None, kronos_data_dir=tmp_path / "pc1_data")
    s1.ensure_data_dirs()
    db1 = Database(s1.db_path)
    db1.initialize()
    store1 = SeriesBibleStore(db1, s1.data_path)

    wav = _write_test_wav(tmp_path / "tobi_v.wav", duration_s=2.4)
    av = tmp_path / "tobi_av.png"
    Image.new("RGB", (256, 256), (180, 90, 50)).save(av)

    v = store1.upsert_voice(
        name="Tobi",
        source_kind="recorded",
        source_wav_path=wav,
        ref_text="Hola soy Tobi narrando.",
        gender="male",
        duration_s=2.4,
    )
    store1.upsert_entity(
        name="Tobi",
        kind="character",
        visual_prompt_en="stylized 3D fox wearing headphones",
        source_image_path=av,
        voice_speaker_id=f"voice:{v.slug}",
        gender="male",
    )
    store1.record_episode(
        series_title="La Puerta del Pasillo",
        episode_number=1,
        episode_title="El Ruido",
        topic_summary_es="Tobi escucha pasos.",
        covered_points=["Pasos en el pasillo"],
        presenter_slug="tobi",
        aspect_ratio="9:16",
        format_kind="chat_story",
    )

    # Export via REST API from PC 1
    app1 = create_app(container=AppContainer(settings=s1, db=db1))
    with TestClient(app1) as c1:
        r_exp = c1.get("/api/series/bible/export")
        assert r_exp.status_code == 200
        assert r_exp.headers["content-type"].startswith("application/zip")
        zip_bytes = r_exp.content
        assert len(zip_bytes) > 500

    # Import into a brand-new PC 2 via REST API
    s2 = Settings(_env_file=None, kronos_data_dir=tmp_path / "pc2_data")
    s2.ensure_data_dirs()
    db2 = Database(s2.db_path)
    db2.initialize()
    app2 = create_app(container=AppContainer(settings=s2, db=db2))
    with TestClient(app2) as c2:
        r_imp = c2.post(
            "/api/series/bible/import",
            files={"file": ("backup.zip", zip_bytes, "application/zip")},
        )
        assert r_imp.status_code == 200, r_imp.text
        counts = r_imp.json()
        assert counts == {"imported_entities": 1, "imported_voices": 1, "imported_episodes": 1}

        # Verify restored files & voice binding work immediately on PC 2!
        ents = c2.get("/api/series/entities").json()["entities"]
        assert len(ents) == 1
        assert ents[0]["name"] == "Tobi"
        assert ents[0]["linked_voice_slug"] == "tobi"
        assert c2.get("/api/series/entities/tobi/image").status_code == 200
        assert c2.get("/api/series/voices/tobi/audio").status_code == 200
        eps = c2.get("/api/series/episodes").json()["episodes"]
        assert len(eps) == 1 and eps[0]["format_kind"] == "chat_story"


def test_environment_doctor_report_and_endpoint(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "doc_data", comfyui_models_root=tmp_path / "empty_models")
    settings.ensure_data_dirs()
    report = run_environment_doctor(settings, check_services=False)
    assert "ready" in report and "checks" in report
    keys = {c["key"] for c in report["checks"]}
    assert {"python", "ffmpeg", "gpu", "ram", "image_models", "video_models", "tts_voices", "ditto_avatar"} <= keys

    db = Database(settings.db_path)
    db.initialize()
    app = create_app(container=AppContainer(settings=settings, db=db))
    with TestClient(app) as client:
        r = client.get("/api/system/doctor")
        assert r.status_code == 200
        assert isinstance(r.json()["checks"], list)


class _SpyPart2LLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.sys_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-p2", provider="ollama", display_name="Fake", supports_vision=True)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id, "context_length": 4096}

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_txt = messages[0].content if messages else ""
        self.sys_prompts.append(sys_txt)
        is_part2 = "PART 2" in sys_txt
        payload = {
            "story_title_es": "El Sótano Cerrado",
            "group_name_es": "Nocturnos",
            "hook_quote_es": "Miren lo que apareció detrás de la puerta 😱",
            "music_prompt_en": "",
            "assistant_reply_es": "Parte 2 lista." if is_part2 else "Parte 1 lista.",
            "reasoning_es": "Suspenso con foto enviada en el chat.",
            "characters": [
                {"name": "Tobi", "side": "left", "gender": "male", "avatar_prompt_en": "stylized 3D orange fox wearing turquoise headphones, sunny yellow backdrop, no text", "voice_description": "natural young Latin American male voice"},
                {"name": "Nala", "side": "right", "gender": "female", "avatar_prompt_en": "cute fluffy white Persian cat wearing red beanie, teal backdrop, no text", "voice_description": "lively young Latin American female voice"},
            ],
            "messages": [
                {"kind": "message", "speaker": "Tobi", "text_es": "Sigo escuchando golpes abajo 😨" if is_part2 else "Acabo de bajar al sótano 😨", "timestamp_label": "20:05"},
                {"kind": "photo", "speaker": "Tobi", "text_es": "Miren la foto que tomé 😱", "photo_prompt_en": "candid handheld smartphone flash photo of an old basement wooden door slightly open in dark house, no text", "timestamp_label": "20:05"},
                {"kind": "message", "speaker": "Nala", "text_es": "No entres solo, voy en camino", "timestamp_label": "20:06"},
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=8,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _SpyP2Media(BaseMediaEngine):
    engine_name = "comfyui"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="comfyui", online=True, base_url="http://stub")

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False}

    async def execute(
        self,
        *,
        plan: PromptPlan,
        generation_id: str,
        output_dir: Path,
        input_image_path: Path | None = None,
        mask_image_path: Path | None = None,
        progress_callback: Any = None,
    ) -> MediaExecutionResult:
        self.calls.append(generation_id)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.png"
        Image.new("RGB", (plan.params.width, plan.params.height), (42, 64, 92)).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=5,
            seed=9,
            prompt_id="p34",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyP2VRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-25T18:35:00Z",
        )

    async def _ok(self, t: str) -> MemoryReleaseResult:
        snap = await self.get_snapshot()
        return MemoryReleaseResult(target=t, released=True, duration_ms=1, before=snap, after=snap, actions=[])

    async def prepare_for_llm(self, provider: Any) -> MemoryReleaseResult:
        return await self._ok(str(provider))

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")


class _SpyP2TTS(LocalTTSClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "f5_tts_spanish"}

    async def synthesize_script(
        self,
        *,
        script: Any,
        output_dir: Path,
        voice_references: dict[str, dict[str, str]] | None = None,
        timeout_sec: float = 60.0,
        fast_batch_mode: bool = False,
    ) -> list[SynthesizedLine]:
        output_dir.mkdir(parents=True, exist_ok=True)
        return [
            SynthesizedLine(
                index=idx,
                speaker_id=ln.speaker_id,
                text=ln.text,
                start_s=ln.start_s,
                on_camera=False,
                wav_path=_write_test_wav(output_dir / f"m_{idx:02d}.wav", duration_s=1.1),
                duration_s=1.1,
                sample_rate=24000,
                engine="f5_tts_spanish_clone",
            )
            for idx, ln in enumerate(script.dialogue_lines)
        ]


class _DisabledDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


@pytest.mark.asyncio
async def test_chat_story_in_chat_photos_cover_and_auto_part2_continuation(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    (models_root / "diffusion_models").mkdir(parents=True)
    (models_root / "text_encoders").mkdir(parents=True)
    (models_root / "vae").mkdir(parents=True)
    (models_root / "diffusion_models" / "z-image-turbo-Q5_K_M.gguf").write_bytes(b"z")
    (models_root / "text_encoders" / "Qwen_3_4b-Q6_K.gguf").write_bytes(b"q")
    (models_root / "vae" / "ae.safetensors").write_bytes(b"v")

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_root,
        default_brain_provider="ollama",
        ollama_default_model="fake-p2",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpyPart2LLM()
    media = _SpyP2Media()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpyP2VRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
        tts_client=_SpyP2TTS(settings),
        ditto_client=_DisabledDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    chat = repo.create_chat(title="Sótano", brain_provider="ollama", brain_model="fake-p2")

    # Part 1: generates 2 avatars + 1 in-chat photo + automatic PNG cover + records season episode 1!
    r1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Historia de terror en grupo de WhatsApp sobre un sótano cerrado sin música",
        auto_route=True,
    )
    p1 = r1.generation["params"]
    assert p1["episode_number"] == 1
    assert p1["in_chat_photos"] == 1
    assert p1["thumbnail_asset_id"] is not None
    assert p1["thumbnail_url"].endswith("/file")
    assert len(media.calls) == 3  # 2 avatars + 1 in-chat photo in ONE warm ComfyUI session

    # Part 2 in Auto mode WITHOUT even saying "WhatsApp": auto-detects active chat_story season!
    assert detect_chat_story_request("Haz la parte 2 de esta historia", force_format="chat_story").is_continuation is True
    media.calls.clear()
    r2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz la parte 2 de esta historia sin música",
        auto_route=True,
    )
    p2 = r2.generation["params"]
    assert p2["creative_format"] == "chat_story"
    assert p2["episode_number"] == 2
    assert p2["season_continued"] is True
    assert p2["in_chat_photos"] == 1
    assert p2["thumbnail_asset_id"] is not None
    assert "PART 2" in llm.sys_prompts[-1]
    assert len(media.calls) == 1  # BOTH avatars reused from Biblia -> ONLY the new in-chat photo generated!
