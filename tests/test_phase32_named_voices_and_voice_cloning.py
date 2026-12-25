"""Phase 32 tests: Named reusable voice library, mic/upload voice cleaning, character binding & cloning."""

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
from backend.audio_engine.voice_studio import prepare_voice_sample_wav, probe_wav_info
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
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.series_director import strip_production_directives_for_script
from backend.main import create_app


def _write_test_wav(path: Path, duration_s: float = 2.4, freq: float = 320.0, sr: int = 44100) -> Path:
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            # Modulated tone so silenceremove keeps audio intact
            amp = 10000.0 * (0.75 + 0.25 * math.sin(2.0 * math.pi * 3.0 * i / sr))
            val = int(amp * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_prepare_voice_sample_wav_normalizes_and_rejects_short(tmp_path: Path) -> None:
    src = _write_test_wav(tmp_path / "raw_44k.wav", duration_s=3.2, sr=44100)
    out = tmp_path / "clean_24k.wav"
    res = prepare_voice_sample_wav(input_audio_path=src, output_wav_path=out)
    assert out.exists()
    assert res["sample_rate"] == 24000
    assert 1.0 <= res["duration_s"] <= 12.2

    dur_s, sr = probe_wav_info(out)
    assert sr == 24000
    assert dur_s >= 1.0
    with wave.open(str(out), "rb") as wf:
        assert wf.getnchannels() == 1
        assert wf.getframerate() == 24000

    too_short = _write_test_wav(tmp_path / "tiny.wav", duration_s=0.35, sr=24000)
    with pytest.raises(ValueError, match="demasiado corta"):
        prepare_voice_sample_wav(input_audio_path=too_short, output_wav_path=tmp_path / "tiny_out.wav")


def test_series_bible_named_voices_matching_binding_and_scrubber(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    store = SeriesBibleStore(db, settings.data_path)

    wav1 = _write_test_wav(tmp_path / "carlos.wav", duration_s=3.0, sr=24000)
    wav2 = _write_test_wav(tmp_path / "mivoz.wav", duration_s=4.0, sr=24000)

    v_carlos = store.upsert_voice(
        name="Carlos",
        source_kind="designed",
        source_wav_path=wav1,
        ref_text="Hola, soy Carlos presentando el episodio de hoy.",
        voice_description="Voz masculina grave",
        gender="male",
        duration_s=3.0,
    )
    v_mine = store.upsert_voice(
        name="Mi Voz",
        source_kind="recorded",
        source_wav_path=wav2,
        ref_text="Hola, esta es mi propia voz grabada en estudio.",
        gender="male",
        duration_s=4.0,
    )

    assert len(store.list_voices()) == 2
    assert store.find_matching_voice("Haz un tutorial de Python con la voz de Carlos") == v_carlos
    assert store.find_matching_voice("Crea un video explicando IA usando mi voz") == v_mine
    assert store.find_matching_voice("Haz un video normal sin mencionar ninguna voz") is None

    # Bind voice to a saved character and check cascade unbind on delete
    portrait = tmp_path / "elena.png"
    Image.new("RGB", (256, 256), (40, 60, 90)).save(portrait)
    store.upsert_entity(
        name="Elena",
        kind="character",
        visual_prompt_en="female presenter",
        source_image_path=portrait,
        gender="female",
    )
    bound = store.assign_voice_to_entity("elena", v_carlos.slug)
    assert bound is not None
    assert bound.voice_speaker_id == f"voice:{v_carlos.slug}"
    assert store.resolve_entity_linked_voice(bound) == v_carlos

    assert store.delete_voice(v_carlos.slug) is True
    after_del = store.get_by_slug("elena")
    assert after_del is not None
    assert not after_del.voice_speaker_id.startswith("voice:")
    assert store.resolve_entity_linked_voice(after_del) is None

    # Directive scrubber removes voice directives so narrators never speak them aloud
    cleaned = strip_production_directives_for_script(
        "Haz un video con la voz de Carlos y usa mi voz explicando la gravedad sin música"
    )
    assert "voz de carlos" not in cleaned.lower()
    assert "mi voz" not in cleaned.lower()
    assert "gravedad" in cleaned.lower()


def test_named_voices_rest_api_upload_list_audio_bind_delete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()

    async def _fake_transcribe(**_kwargs: Any) -> str:
        return "Hola, esta es mi muestra grabada para el canal."

    monkeypatch.setattr("backend.api.routes_series.transcribe_voice_sample_offline", _fake_transcribe)

    container = AppContainer(settings=settings, db=db)
    portrait = tmp_path / "sofia.png"
    Image.new("RGB", (256, 256), (60, 80, 120)).save(portrait)
    container.series_bible.upsert_entity(
        name="Sofia",
        kind="character",
        visual_prompt_en="female host",
        source_image_path=portrait,
        gender="female",
    )

    sample_wav = _write_test_wav(tmp_path / "sample.wav", duration_s=3.5, sr=44100)
    app = create_app(container=container)

    with TestClient(app) as client:
        with sample_wav.open("rb") as fh:
            r_up = client.post(
                "/api/series/voices/upload",
                files={"file": ("mi_grabacion.wav", fh, "audio/wav")},
                data={"name": "Mi Voz Estudio", "gender": "male", "source_kind": "recorded"},
            )
        assert r_up.status_code == 200, r_up.text
        body = r_up.json()
        assert body["auto_transcribed"] is True
        voice = body["voice"]
        assert voice["slug"] == "mi_voz_estudio"
        assert voice["audio_url"] == "/api/series/voices/mi_voz_estudio/audio"
        assert voice["sample_rate"] == 24000

        r_list = client.get("/api/series/voices")
        assert r_list.status_code == 200
        assert r_list.json()["count"] == 1
        assert len(r_list.json()["guide_text_es"]) > 15

        r_audio = client.get("/api/series/voices/mi_voz_estudio/audio")
        assert r_audio.status_code == 200
        assert r_audio.headers["content-type"].startswith("audio/wav")
        assert len(r_audio.content) > 4000

        r_bind = client.patch(
            "/api/series/entities/sofia/voice",
            json={"voice_slug": "mi_voz_estudio"},
        )
        assert r_bind.status_code == 200
        assert r_bind.json()["entity"]["linked_voice_slug"] == "mi_voz_estudio"

        r_del = client.delete("/api/series/voices/mi_voz_estudio")
        assert r_del.status_code == 200
        assert client.get("/api/series/voices").json()["count"] == 0
        ents = client.get("/api/series/entities").json()["entities"]
        assert ents[0]["linked_voice_slug"] is None


class _StubVoiceLLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-voice", provider="ollama", display_name="Fake", supports_vision=True)]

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
        payload = {
            "series_title_es": "Voz de Estudio",
            "visual_style_en": "clean dark studio",
            "presenter_prompt_en": "calm tech presenter",
            "music_prompt_en": "",
            "assistant_reply_es": "Tutorial listo.",
            "reasoning_es": "Uso de voz guardada.",
            "beats": [
                {
                    "index": 1,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Intro",
                    "narration_es": "Hoy probamos una voz guardada reutilizable en toda la serie.",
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
                    "title_es": "Ventajas",
                    "narration_es": "Mantiene identidad vocal constante en todos los episodios.",
                    "bullets_es": ["Clonación F5-TTS", "Reutilizable entre chats"],
                    "visual_prompt_en": "Dark studio backdrop, no text.",
                    "camera_motion": "drift",
                },
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=10,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _StubVoiceMedia(BaseMediaEngine):
    engine_name = "comfyui"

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
        output_dir.mkdir(parents=True, exist_ok=True)
        out_p = output_dir / f"{generation_id}.png"
        Image.new("RGB", (640, 360), (22, 34, 52)).save(out_p)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out_p,
            relative_path=f"outputs/{out_p.name}",
            width=640,
            height=360,
            size_bytes=out_p.stat().st_size,
            sha256="0" * 64,
            duration_ms=5,
            seed=7,
            prompt_id="stub-p",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyVoiceTTS(LocalTTSClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.received_refs: list[dict[str, dict[str, str]]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "f5_tts_spanish"}

    async def synthesize_script(
        self,
        *,
        script: Any,
        output_dir: Path,
        voice_references: dict[str, dict[str, str]] | None = None,
        timeout_sec: float = 60.0,
    ) -> list[SynthesizedLine]:
        self.received_refs.append(dict(voice_references or {}))
        output_dir.mkdir(parents=True, exist_ok=True)
        out: list[SynthesizedLine] = []
        for idx, line in enumerate(script.dialogue_lines):
            wav_p = _write_test_wav(output_dir / f"line_{idx:02d}.wav", duration_s=1.2, sr=24000)
            out.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=line.speaker_id,
                    text=line.text,
                    start_s=line.start_s,
                    on_camera=line.on_camera,
                    wav_path=wav_p,
                    duration_s=1.2,
                    sample_rate=24000,
                    engine="f5_tts_spanish",
                )
            )
        return out


class _DisabledDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


class _StubVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=512, vram_free_mb=7680),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8192, ram_available_mb=24576, ram_percent=25.0),
            captured_at="2026-01-01T00:00:00Z",
        )

    async def _ok(self, target: str) -> MemoryReleaseResult:
        snap = await self.get_snapshot()
        return MemoryReleaseResult(target=target, released=True, duration_ms=1, before=snap, after=snap, actions=[])

    async def prepare_for_llm(self, provider: Any) -> MemoryReleaseResult:
        return await self._ok(str(provider))

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")


@pytest.mark.asyncio
async def test_series_pipeline_uses_explicit_and_character_linked_named_voices(tmp_path: Path) -> None:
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
        ollama_default_model="fake-voice",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = _StubVRAM(settings)
    llm = _StubVoiceLLM()
    media = _StubVoiceMedia()
    tts = _SpyVoiceTTS(settings)

    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
        tts_client=tts,
        ditto_client=_DisabledDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # Save named voice "Carlos" + character "Elena" bound to "Mi Voz"
    v_carlos = orch.series_bible.upsert_voice(
        name="Carlos",
        source_kind="designed",
        source_wav_path=_write_test_wav(tmp_path / "carlos.wav", duration_s=2.5, sr=24000),
        ref_text="Hola, soy Carlos narrando con voz clara.",
        gender="male",
        duration_s=2.5,
    )
    v_mine = orch.series_bible.upsert_voice(
        name="Mi Voz",
        source_kind="recorded",
        source_wav_path=_write_test_wav(tmp_path / "mivoz.wav", duration_s=2.5, sr=24000),
        ref_text="Hola, esta es mi propia voz.",
        gender="female",
        duration_s=2.5,
    )
    portrait = tmp_path / "elena_ref.png"
    Image.new("RGB", (640, 360), (45, 55, 75)).save(portrait)
    orch.series_bible.upsert_entity(
        name="Elena",
        kind="character",
        visual_prompt_en="female studio presenter",
        source_image_path=portrait,
        gender="female",
    )
    orch.series_bible.assign_voice_to_entity("elena", v_mine.slug)

    chat = repo.create_chat(title="Prueba Voces", brain_provider="ollama", brain_model="fake-voice")

    # 1) Explicit prompt request: "con la voz de Carlos"
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial explicando cómo funciona la memoria caché con la voz de Carlos sin música",
        modality="video",
        auto_route=True,
    )
    assert res1.generation["status"] == "completed"
    assert res1.generation["params"]["voice_name"] == "Carlos"
    assert res1.generation["params"]["voice_slug"] == "carlos"
    refs1 = tts.received_refs[0]
    assert len(refs1) == 1
    ref_entry_1 = next(iter(refs1.values()))
    assert Path(ref_entry_1["ref_wav"]).name == f"{v_carlos.slug}.wav"
    assert ref_entry_1["ref_text"] == v_carlos.ref_text

    # 2) Character-linked voice inheritance: mention Elena WITHOUT repeating voice name
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial con Elena explicando cómo funciona la memoria RAM sin música",
        modality="video",
        auto_route=True,
    )
    assert res2.generation["status"] == "completed"
    assert res2.generation["params"]["voice_name"] == "Mi Voz"
    assert res2.generation["params"]["voice_slug"] == "mi_voz"
    refs2 = tts.received_refs[1]
    assert len(refs2) == 1
    ref_entry_2 = next(iter(refs2.values()))
    assert Path(ref_entry_2["ref_wav"]).name == f"{v_mine.slug}.wav"
    assert ref_entry_2["ref_text"] == v_mine.ref_text
