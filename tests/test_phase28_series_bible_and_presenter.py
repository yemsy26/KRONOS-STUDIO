"""Phase 28 tests: Persistent Series Bible, Fixed Talking Presenter, 1-Pass Lip-Sync & PiP."""

from __future__ import annotations

import json
import math
import shutil
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.audio_engine.lipsync_client import LocalLipSyncClient
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.config import Settings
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
from backend.db.series_bible import SeriesBibleStore, detect_explicit_save_entity_command
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.image_engine.presenter_engine import (
    compose_pip_overlay,
    create_presenter_studio_loop,
    loop_video_to_duration,
    slice_video_segment,
)
from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.agent_guard import resolve_autonomous_route
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.series_director import (
    _sanitize_narration_es,
    detect_series_or_educational_request,
    extract_named_presenter,
    strip_production_directives_for_script,
)
from backend.main import create_app


def _write_test_wav(path: Path, duration_s: float = 1.4, freq: float = 420.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(11000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_series_bible_crud_matching_and_rest_api(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    store = SeriesBibleStore(db, settings.data_path)

    portrait = tmp_path / "kronos_face.png"
    Image.new("RGB", (512, 768), (38, 65, 110)).save(portrait)
    studio_img = tmp_path / "studio_set.png"
    Image.new("RGB", (768, 512), (24, 30, 48)).save(studio_img)

    # Save character + set and verify independent copies in data/series_bible/
    char = store.upsert_entity(
        name="Profesor Kronos",
        kind="character",
        visual_prompt_en="charismatic adult male professor wearing dark navy blazer",
        source_image_path=portrait,
        gender="male",
    )
    studio = store.upsert_entity(
        name="Estudio Atlas",
        kind="set",
        visual_prompt_en="warm architectural studio with mahogany shelves and brass lamp",
        source_image_path=studio_img,
    )
    assert char.slug == "profesor_kronos"
    assert store.resolve_path(char.reference_image_path) is not None
    assert studio.slug == "estudio_atlas"

    # Match by explicit name (accent-insensitive) AND by natural reuse phrases
    m_char, m_set = store.find_matching_entities(
        "Nuevo episodio con profesor kronos en el estudio atlas explicando física"
    )
    assert m_char is not None and m_char.slug == "profesor_kronos"
    assert m_set is not None and m_set.slug == "estudio_atlas"

    m_char2, m_set2 = store.find_matching_entities(
        "Haz un tutorial con mi presentador en el mismo escenario sobre redes"
    )
    assert m_char2 is not None and m_char2.slug == "profesor_kronos"
    assert m_set2 is not None and m_set2.slug == "estudio_atlas"

    # Explicit save chat commands
    assert detect_explicit_save_entity_command("Guarda este personaje como Dra. Sofia") == (
        "character",
        "Dra. Sofia",
    )
    assert detect_explicit_save_entity_command("Registra el escenario llamado Laboratorio Solar") == (
        "set",
        "Laboratorio Solar",
    )

    # REST API endpoints: list, image preview, delete
    container = AppContainer(settings=settings, db=db)
    app = create_app(container=container)
    with TestClient(app) as client:
        r_list = client.get("/api/series/entities")
        assert r_list.status_code == 200
        payload = r_list.json()
        assert payload["count"] == 2
        kronos_item = next(e for e in payload["entities"] if e["slug"] == "profesor_kronos")
        assert kronos_item["image_url"] == "/api/series/entities/profesor_kronos/image"

        r_img = client.get("/api/series/entities/profesor_kronos/image")
        assert r_img.status_code == 200
        assert len(r_img.content) > 100

        r_del = client.delete("/api/series/entities/estudio_atlas")
        assert r_del.status_code == 200 and r_del.json()["deleted"] is True
        assert store.get_by_slug("estudio_atlas") is None


def test_presenter_detection_name_extraction_and_attached_photo_routing() -> None:
    assert extract_named_presenter(
        "Haz un tutorial con el profesor kronos explicando cómo funciona la memoria"
    ) == "Profesor Kronos"
    assert extract_named_presenter(
        "Video educativo con la presentadora llamada Elena Vance sobre óptica"
    ) == "Elena Vance"

    # Presenter tutorial detects wants_presenter and skips heavy Wan hero_hook by default
    intent = detect_series_or_educational_request(
        "Crea un tutorial para TikTok con el Profesor Kronos explicando en 3 pasos cómo funciona Git"
    )
    assert intent.enabled is True
    assert intent.wants_presenter is True
    assert intent.presenter_name == "Profesor Kronos"
    assert intent.aspect_ratio == "9:16"
    assert intent.include_hero_hook is False

    # Attached image activates presenter hybrid mode ONLY when presenter cue is explicit
    attached_presenter = detect_series_or_educational_request(
        "Usa esta foto como presentador para un tutorial paso a paso sobre Python",
        has_input_media=True,
    )
    assert attached_presenter.enabled is True
    assert attached_presenter.wants_presenter is True
    assert attached_presenter.use_attached_image_as_presenter is True

    # Attached image WITHOUT presenter cue stays disabled (keeps image edit & Fase 1 untouched!)
    assert (
        detect_series_or_educational_request(
            "Haz un tutorial paso a paso",
            has_input_media=True,
        ).enabled
        is False
    )

    # Known saved presenter triggers autonomous video routing even without Wan 2.2
    route = resolve_autonomous_route(
        user_prompt="Nuevo episodio con Profesor Kronos hablando sobre estrellas de neutrones",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        ollama_models=[{"id": "qwen3-vl:8b-instruct", "supports_vision": True}],
        lmstudio_models=[],
        preferred_ollama_model="qwen3-vl:8b-instruct",
        z_image_available=True,
        flux_available=False,
        sdxl_available=False,
        wan14b_available=False,
        wan5b_available=False,
        known_entity_names=("Profesor Kronos",),
    )
    assert route.modality == "video"

    # Production directives ("sin música", "sin subtítulos", "en formato 9:16") must NEVER leak into spoken script
    brief = strip_production_directives_for_script(
        "Haz un tutorial con Profesor Kronos sobre energía solar en formato 9:16 sin música y sin subtítulos"
    )
    assert "sin música" not in brief.lower()
    assert "sin subtítulos" not in brief.lower()
    assert "9:16" not in brief.lower()
    assert "energía solar" in brief.lower()

    nar1 = _sanitize_narration_es("Así funciona la energía solar, explicado sin música ni complicaciones.")
    assert "sin música" not in nar1.lower()
    assert "sin complicaciones" in nar1.lower()

    nar2 = _sanitize_narration_es("Todo explicado de forma clara, sin música de fondo.")
    assert "sin música" not in nar2.lower()
    assert nar2.endswith("clara.")


def test_presenter_studio_loop_slicing_and_pip_overlay(tmp_path: Path) -> None:
    portrait = tmp_path / "host.png"
    Image.new("RGB", (360, 640), (68, 92, 134)).save(portrait)
    bg_img = tmp_path / "broll.png"
    Image.new("RGB", (640, 360), (22, 48, 36)).save(bg_img)

    # 1. Create seamless 2.5s studio loop (0 VRAM)
    loop_mp4 = create_presenter_studio_loop(
        portrait_path=portrait,
        output_path=tmp_path / "loop.mp4",
        width=360,
        height=640,
        duration_s=2.5,
        fps=24,
    )
    assert loop_mp4.exists() and loop_mp4.stat().st_size > 2048

    # 2. Extend loop to 5.0s & slice a 1.8s beat segment
    extended = loop_video_to_duration(
        loop_video=loop_mp4,
        output_path=tmp_path / "extended.mp4",
        duration_s=5.0,
        width=360,
        height=640,
        fps=24,
    )
    meta_ext = probe_video_metadata(extended)
    assert int(meta_ext.get("duration_ms") or 0) >= 4500

    sliced = slice_video_segment(
        video_path=extended,
        output_path=tmp_path / "slice.mp4",
        start_s=1.2,
        duration_s=1.8,
        fps=24,
    )
    assert sliced.exists() and sliced.stat().st_size > 1024

    # 3. Compose rounded Picture-in-Picture over a 16:9 background clip
    bg_clip = create_presenter_studio_loop(
        portrait_path=bg_img,
        output_path=tmp_path / "bg.mp4",
        width=640,
        height=360,
        duration_s=2.0,
        fps=24,
    )
    pip_out = compose_pip_overlay(
        background_video=bg_clip,
        pip_video=sliced,
        output_path=tmp_path / "pip.mp4",
        width=640,
        height=360,
        corner="top_right",
        pip_width_ratio=0.22,
        fps=24,
    )
    meta_pip = probe_video_metadata(pip_out)
    assert pip_out.exists() and pip_out.stat().st_size > 2048
    assert meta_pip.get("width") == 640 and meta_pip.get("height") == 360


class _FakePresenterLLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(
            provider="ollama", online=True, base_url="http://127.0.0.1:11434", available_models_count=1
        )

    async def list_models(self) -> list[LLMModelInfo]:
        return [
            LLMModelInfo(
                id="fake-director",
                provider="ollama",
                display_name="Fake Director",
                supports_vision=True,
            )
        ]

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, Any]:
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
        payload = {
            "series_title_es": "Memoria y Velocidad",
            "visual_style_en": "clean editorial tech macro photography, crisp lighting, rich dark slate tones",
            "presenter_prompt_en": "charismatic professor wearing dark blazer and glasses in a bright modern tech studio",
            "set_prompt_en": "modern dark slate tech studio with warm backlit shelves",
            "music_prompt_en": "soft minimalist electronic documentary pulse, instrumental only",
            "assistant_reply_es": "Episodio con presentador fijo listo.",
            "reasoning_es": "Estructura presentador completo en inicio/cierre y PiP en desarrollo.",
            "beats": [
                {
                    "index": 1,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Bienvenida",
                    "narration_es": "Hoy veremos cómo trabaja la memoria de tu equipo en segundos.",
                    "bullets_es": [],
                    "visual_prompt_en": "Studio opening shot, clean lighting, no text.",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "illustrated_motion",
                    "show_pip_presenter": True,
                    "title_es": "Acceso Rápido",
                    "narration_es": "La memoria almacena los datos activos justo al lado del procesador.",
                    "bullets_es": [],
                    "visual_prompt_en": "Macro close-up of glowing silicon microchip circuit pathways with golden light pulses, with a picture-in-picture host in the corner, no text.",
                    "camera_motion": "pan_right",
                },
                {
                    "index": 3,
                    "kind": "graphic_card",
                    "show_pip_presenter": True,
                    "title_es": "Dos Claves",
                    "narration_es": "Más velocidad reduce esperas y mejora cada programa abierto.",
                    "bullets_es": ["Latencia ultrabaja", "Multitarea fluida"],
                    "visual_prompt_en": "Minimal dark tech backdrop, no text.",
                    "camera_motion": "drift",
                },
                {
                    "index": 4,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Resumen",
                    "narration_es": "Ahora ya conoces por qué la memoria define la fluidez diaria.",
                    "bullets_es": [],
                    "visual_prompt_en": "Closing studio view, clean lighting, no text.",
                    "camera_motion": "zoom_out",
                },
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=20,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _FakePresenterMedia(BaseMediaEngine):
    engine_name = "comfyui"

    def __init__(self) -> None:
        self.calls: list[str] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="comfyui", online=True, base_url="http://127.0.0.1:8188")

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
        color = (70, 105, 155) if "presenter" in generation_id else (28, 72, 68)
        Image.new("RGB", (360, 640), color).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=360,
            height=640,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=10,
            seed=123,
            prompt_id="fake",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _FakeVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="RTX 4060 Mock",
                vram_total_mb=8192,
                vram_used_mb=800,
                vram_free_mb=7392,
            ),
            ram=RamTelemetry(
                ram_total_mb=32768,
                ram_used_mb=10000,
                ram_available_mb=22768,
                ram_percent=30.5,
            ),
            captured_at="2026-12-25T12:00:00Z",
        )

    async def _ok_release(self, target: str) -> MemoryReleaseResult:
        snap = await self.get_snapshot()
        return MemoryReleaseResult(
            target=target,
            released=True,
            duration_ms=1,
            before=snap,
            after=snap,
            actions=[],
        )

    async def prepare_for_llm(self, provider: Any) -> MemoryReleaseResult:
        return await self._ok_release(str(provider))

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> MemoryReleaseResult:
        return await self._ok_release("comfyui")

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        return await self._ok_release("comfyui")


class _FakeTrackingTTS(LocalTTSClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.received_refs_history: list[dict[str, dict[str, str]]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "f5_tts_spanish_clone"}

    async def synthesize_script(
        self,
        *,
        script: Any,
        output_dir: Path,
        timeout_sec: float = 180.0,
        voice_references: dict[str, dict[str, str]] | None = None,
    ) -> list[SynthesizedLine]:
        refs = dict(voice_references or {})
        self.received_refs_history.append(refs)
        out: list[SynthesizedLine] = []
        engine_used = "f5_tts_spanish_clone" if refs else "qwen3_tts_voicedesign"
        for idx, line in enumerate(script.dialogue_lines):
            wav_p = _write_test_wav(output_dir / f"line_{idx:02d}.wav", duration_s=1.2)
            out.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=line.speaker_id,
                    wav_path=wav_p,
                    sample_rate=24000,
                    duration_s=1.2,
                    start_s=line.start_s,
                    text=line.text,
                    on_camera=line.on_camera,
                    engine=engine_used,
                )
            )
        return out


class _FakeSinglePassLipSync(LocalLipSyncClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.call_count = 0
        self.last_intervals: list[tuple[float, float]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "musetalk_v15", "face_restorer_ready": True}

    async def sync_video(
        self,
        *,
        video_path: Path,
        speech_wav_path: Path,
        output_path: Path,
        active_intervals: list[tuple[float, float]] | None = None,
        batch_size: int = 8,
        timeout_sec: float | None = None,
        full_frame_upscale: bool = False,
        shot_starts: list[float] | None = None,
        speakers: list[tuple[str, str]] | None = None,
        opening: Path | None = None,
        anchors: dict[str, int] | None = None,
    ) -> dict[str, Any]:
        self.call_count += 1
        self.last_intervals = list(active_intervals or [])
        assert speech_wav_path.exists() and speech_wav_path.stat().st_size > 44
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(video_path, output_path)
        return {"synced": True, "frames_synced": 90}


@pytest.mark.asyncio
async def test_two_episode_persistent_presenter_single_pass_lipsync_and_chat_save(
    tmp_path: Path,
) -> None:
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
        ollama_default_model="fake-director",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    media = _FakePresenterMedia()
    tts = _FakeTrackingTTS(settings)
    lipsync = _FakeSinglePassLipSync(settings)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_FakeVRAM(settings),
        lmstudio_client=_FakePresenterLLM(),
        ollama_client=_FakePresenterLLM(),
        image_engine=media,
        tts_client=tts,
        lipsync_client=lipsync,
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # ── Episode 1 (Chat 1): Creates presenter "Profesor Kronos", caches loop & voice, 1 MuseTalk pass ──
    chat1 = repo.create_chat(title="Ep 1")
    ep1 = await orch.run_generation(
        chat_id=chat1["id"],
        user_prompt="Haz un tutorial educativo para TikTok con el Profesor Kronos explicando en 2 pasos cómo funciona la RAM sin música",
        auto_route=True,
        quality_preset="fast",
    )
    p1 = ep1.generation["params"]
    assert p1["presenter_mode"] is True
    assert p1["presenter_slug"] == "profesor_kronos"
    assert p1["presenter_reused"] is False
    assert p1["presenter_loop_reused"] is False
    assert p1["presenter_lipsynced"] is True
    assert "picture-in-picture" not in (ep1.generation.get("positive_prompt") or "").lower()
    # Single-pass lip-sync across ALL 4 beats (1 call, NOT 4!)
    assert lipsync.call_count == 1
    assert len(lipsync.last_intervals) == 4
    # Episode 1 rendered 1 presenter portrait + 1 illustrated_motion beat (beat 2) = 2 ComfyUI calls
    assert any("presenter" in c for c in media.calls)
    assert len(media.calls) == 2

    saved = orch.series_bible.get_by_slug("profesor_kronos")
    assert saved is not None
    assert orch.series_bible.resolve_path(saved.reference_image_path) is not None
    assert orch.series_bible.resolve_path(saved.presenter_loop_path) is not None

    # ── Episode 2 (BRAND NEW Chat 2!): Reuses portrait + cached loop + cross-chat voice! ──
    media.calls.clear()
    chat2 = repo.create_chat(title="Ep 2")
    ep2 = await orch.run_generation(
        chat_id=chat2["id"],
        user_prompt="Nuevo episodio para TikTok con Profesor Kronos explicando en 2 pasos cómo funciona un SSD sin música",
        auto_route=True,
        quality_preset="fast",
    )
    p2 = ep2.generation["params"]
    assert p2["presenter_mode"] is True
    assert p2["presenter_slug"] == "profesor_kronos"
    assert p2["presenter_reused"] is True
    assert p2["presenter_loop_reused"] is True
    assert p2["presenter_lipsynced"] is True
    # ZERO presenter portrait renders on Episode 2 — only B-roll beat 2 rendered!
    assert not any("presenter" in c for c in media.calls)
    assert len(media.calls) == 1
    # Still exactly 1 MuseTalk pass for Episode 2 (total = 2 across 2 episodes)
    assert lipsync.call_count == 2
    # Cross-chat voice cloning reference automatically resolved from `series_profesor_kronos`!
    assert len(tts.received_refs_history) == 2
    assert tts.received_refs_history[0] == {}
    assert "presenter_profesor_kronos" in tts.received_refs_history[1]

    # ── Chat 3: Explicit chat command saves attached photo as reusable Series Bible presenter ──
    chat3 = repo.create_chat(title="Guardar personaje")
    buf = tmp_path / "sofia_upload.png"
    Image.new("RGB", (480, 640), (120, 78, 90)).save(buf)
    uploaded = orch.register_upload(
        chat_id=chat3["id"],
        content_bytes=buf.read_bytes(),
        original_filename="sofia.png",
    )
    media.calls.clear()
    save_res = await orch.run_generation(
        chat_id=chat3["id"],
        user_prompt="Guarda este personaje como Dra. Sofia",
        input_asset_id=uploaded["id"],
        auto_route=True,
    )
    assert media.calls == []
    assert save_res.generation["engine_name"] == "series_bible"
    sofia = orch.series_bible.get_by_slug("dra_sofia")
    assert sofia is not None
    assert orch.series_bible.resolve_path(sofia.reference_image_path) is not None
    assert orch.series_bible.resolve_path(sofia.presenter_loop_path) is not None
