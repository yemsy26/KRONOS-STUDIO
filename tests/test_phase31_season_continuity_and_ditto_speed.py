"""Phase 31 tests: Multi-episode season continuity (`series_episodes`), REST API & adaptive Ditto speed."""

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
from backend.image_engine.presenter_engine import create_presenter_studio_loop
from backend.llm.agent_guard import resolve_autonomous_route
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.series_director import detect_series_or_educational_request
from backend.main import create_app


def _write_test_wav(path: Path, duration_s: float = 1.2, freq: float = 420.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(10500 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_series_episodes_store_matching_and_rest_api(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    store = SeriesBibleStore(db, settings.data_path)

    ep1 = store.record_episode(
        series_title="Hardware Desde Cero",
        episode_title="RAM vs SSD",
        topic_summary_es="Diferencia entre memoria y disco.",
        covered_points=["RAM volátil rápida", "SSD permanente"],
        presenter_slug="profesor_kronos",
        visual_style_en="clean dark tech studio photography",
        aspect_ratio="9:16",
        chat_id="chat-a",
    )
    assert ep1.episode_number == 1
    assert ep1.series_slug == "hardware_desde_cero"

    ep2 = store.record_episode(
        series_title="Hardware Desde Cero",
        series_slug=ep1.series_slug,
        episode_title="Memoria Caché L1 L2 L3",
        covered_points=["Niveles de caché dentro de la CPU"],
        presenter_slug="profesor_kronos",
        aspect_ratio="9:16",
        chat_id="chat-a",
    )
    assert ep2.episode_number == 2

    # Match in same chat without naming series
    found_same = store.find_series_for_continuation("Haz el episodio 3 de esta serie", chat_id="chat-a")
    assert [e.episode_number for e in found_same] == [1, 2]

    # Match in brand-new chat by series title
    found_other = store.find_series_for_continuation(
        "Continúa la serie Hardware Desde Cero explicando GPU", chat_id="chat-b"
    )
    assert len(found_other) == 2 and found_other[0].series_slug == "hardware_desde_cero"

    # REST endpoints: list & delete
    container = AppContainer(settings=settings, db=db)
    app = create_app(container=container)
    with TestClient(app) as client:
        r_list = client.get("/api/series/episodes?series_slug=hardware_desde_cero")
        assert r_list.status_code == 200
        assert r_list.json()["count"] == 2

        r_del = client.delete("/api/series/episodes/hardware_desde_cero")
        assert r_del.status_code == 200
        assert r_del.json()["removed_count"] == 2
        assert store.list_episodes(series_slug="hardware_desde_cero") == []


def test_season_continuation_detection_and_autonomous_routing() -> None:
    i1 = detect_series_or_educational_request("Haz el episodio 2 de esta serie explicando la caché")
    assert i1.enabled is True
    assert i1.is_season_continuation is True
    assert i1.requested_episode_number == 2
    assert i1.explicit_aspect_requested is False

    i2 = detect_series_or_educational_request("Continúa la serie con el siguiente capítulo sobre redes")
    assert i2.enabled is True
    assert i2.is_season_continuation is True

    # Autonomous routing sends "Haz el episodio 2 de esta serie" straight to video even without Wan 2.2
    route = resolve_autonomous_route(
        user_prompt="Haz el episodio 2 de esta serie explicando la caché",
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
    )
    assert route.modality == "video"


class _SpySeasonLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-season", provider="ollama", display_name="Fake Season", supports_vision=True)]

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
        self.system_prompts.append(sys_txt)
        is_ep2 = "EPISODE 2" in sys_txt
        payload = {
            "series_title_es": "Hardware Rápido" if not is_ep2 else "Memoria Caché",
            "visual_style_en": "clean dark tech macro photography, crisp warm amber rim lighting",
            "presenter_prompt_en": "calm adult male tech professor in studio",
            "music_prompt_en": "subtle pulse",
            "assistant_reply_es": "Episodio 2 listo." if is_ep2 else "Episodio 1 listo.",
            "reasoning_es": "Continuidad de temporada.",
            "beats": [
                {
                    "index": 1,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Inicio Ep 2" if is_ep2 else "Inicio Ep 1",
                    "narration_es": (
                        "En este segundo episodio exploramos la memoria caché del procesador."
                        if is_ep2
                        else "Hoy conocemos cómo trabajan juntas la memoria RAM y el disco."
                    ),
                    "bullets_es": [],
                    "visual_prompt_en": "Studio view, no text.",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "graphic_card",
                    "card_template": "steps",
                    "card_data": {},
                    "show_pip_presenter": True,
                    "title_es": "Niveles de Caché" if is_ep2 else "Flujo de Datos",
                    "narration_es": (
                        "La caché se divide en tres niveles cada vez más rápidos."
                        if is_ep2
                        else "Los datos pasan del disco hacia la memoria principal."
                    ),
                    "bullets_es": (
                        ["Caché L1 ultrarrápida", "Caché L2 intermedia", "Caché L3 compartida"]
                        if is_ep2
                        else ["Almacenamiento SSD", "Carga en RAM"]
                    ),
                    "visual_prompt_en": "Dark studio backdrop, no text.",
                    "camera_motion": "drift",
                },
                {
                    "index": 3,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Cierre",
                    "narration_es": "Nos vemos en el próximo capítulo con más secretos técnicos.",
                    "bullets_es": [],
                    "visual_prompt_en": "Closing studio view, no text.",
                    "camera_motion": "zoom_out",
                },
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=12,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _SpySeasonMedia(BaseMediaEngine):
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
        Image.new("RGB", (360, 640), (48, 72, 108)).save(out)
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
            seed=5,
            prompt_id="s31",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpySeasonVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="RTX Mock", vram_total_mb=8192, vram_used_mb=600, vram_free_mb=7592),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=9000, ram_available_mb=23768, ram_percent=27.5),
            captured_at="2026-12-25T15:30:00Z",
        )

    async def _ok(self, t: str) -> MemoryReleaseResult:
        s = await self.get_snapshot()
        return MemoryReleaseResult(target=t, released=True, duration_ms=1, before=s, after=s, actions=[])

    async def prepare_for_llm(self, provider: Any) -> MemoryReleaseResult:
        return await self._ok(str(provider))

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")


class _SpySeasonTTS(LocalTTSClient):
    def __init__(self, settings: Settings, line_dur: float = 1.2) -> None:
        super().__init__(settings)
        self.line_dur = line_dur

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
        return [
            SynthesizedLine(
                index=idx,
                speaker_id=ln.speaker_id,
                wav_path=_write_test_wav(output_dir / f"ln_{idx:02d}.wav", duration_s=self.line_dur),
                sample_rate=24000,
                duration_s=self.line_dur,
                start_s=ln.start_s,
                text=ln.text,
                on_camera=ln.on_camera,
                engine="f5_tts_spanish_clone" if voice_references else "qwen3_tts_voicedesign",
            )
            for idx, ln in enumerate(script.dialogue_lines)
        ]


class _SpySpeedDitto(LocalDittoAvatarClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.recorded_calls: list[dict[str, int]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "ditto_talkinghead"}

    async def animate_portrait(
        self,
        *,
        portrait_path: Path,
        speech_wav_path: Path,
        output_path: Path,
        max_size: int = 1280,
        sampling_timesteps: int = 40,
        seed: int = 1024,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        self.recorded_calls.append({"max_size": max_size, "sampling_timesteps": sampling_timesteps})
        dur = max(2.0, self._wav_duration_s(speech_wav_path))
        create_presenter_studio_loop(
            portrait_path=portrait_path,
            output_path=output_path,
            width=360,
            height=640,
            duration_s=dur,
            fps=25,
        )
        return {"animated": True, "engine": "ditto_talkinghead", "frames": int(dur * 25)}


@pytest.mark.asyncio
async def test_season_episode2_inherits_presenter_aspect_and_prior_context(tmp_path: Path) -> None:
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
        ollama_default_model="fake-season",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpySeasonLLM()
    media = _SpySeasonMedia()
    ditto = _SpySpeedDitto(settings)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpySeasonVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
        tts_client=_SpySeasonTTS(settings, line_dur=1.2),
        ditto_client=ditto,
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # Episode 1: TikTok 9:16 with Profesor Kronos
    chat = repo.create_chat(title="Serie Hardware")
    ep1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial para TikTok con el Profesor Kronos sobre cómo funciona la RAM sin música",
        auto_route=True,
        quality_preset="fast",
    )
    p1 = ep1.generation["params"]
    assert p1["episode_number"] == 1
    assert p1["season_continued"] is False
    assert p1["width"] == 1080 and p1["height"] == 1920
    assert ditto.recorded_calls[0] == {"max_size": 1280, "sampling_timesteps": 32}

    # Episode 2: User says ONLY "Haz el episodio 2 de esta serie explicando la caché sin música"
    # (NO mention of Profesor Kronos and NO mention of TikTok/9:16 -> both inherited automatically!)
    media.calls.clear()
    ep2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz el episodio 2 de esta serie explicando la caché sin música",
        auto_route=True,
        quality_preset="fast",
    )
    p2 = ep2.generation["params"]
    assert p2["episode_number"] == 2
    assert p2["season_continued"] is True
    assert p2["series_slug"] == p1["series_slug"]
    assert p2["presenter_slug"] == "profesor_kronos"
    assert p2["presenter_reused"] is True
    assert p2["width"] == 1080 and p2["height"] == 1920
    assert media.calls == []  # 0 ComfyUI renders on Ep 2 (reused portrait + 0-VRAM steps card!)
    assert "SEASON CONTINUITY ACTIVE — THIS IS EPISODE 2" in llm.system_prompts[1]
    assert "RAM" in llm.system_prompts[1]  # Episode 1 covered points injected so Ep 2 doesn't repeat them!
    assert len(orch.series_bible.list_episodes(series_slug=p1["series_slug"])) == 2
