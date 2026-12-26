"""Phase 36 tests: 6.5s F5-TTS voice calibration, Spanish phonetic cleaner & editable Character Identity."""

from __future__ import annotations

import io
import json
import math
import sqlite3
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.audio_engine.voice_studio import (
    VOICE_CALIBRATION_SENTENCE_ES,
    sanitize_spanish_dialogue_for_f5,
)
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
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.main import create_app


def _write_test_wav(path: Path, duration_s: float = 5.5, freq: float = 340.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            amp = 9500.0 * (0.75 + 0.25 * math.sin(2.0 * math.pi * 2.5 * i / sr))
            val = int(amp * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_spanish_f5_phonetic_hygiene_and_calibration_sentence() -> None:
    assert "quiero" in VOICE_CALIBRATION_SENTENCE_ES.lower()
    assert "golpe" in VOICE_CALIBRATION_SENTENCE_ES.lower()
    assert 14 <= len(VOICE_CALIBRATION_SENTENCE_ES.split()) <= 20

    # Calms ALL CAPS shouting & strips '!!!' clipping triggers
    c1 = sanitize_spanish_dialogue_for_f5("CORRE YA!!! NO QUIERE ABRIR LA PUERTA!!!")
    assert "!" not in c1
    assert "CORRE" not in c1
    assert "quiere" in c1.lower()

    # Restores opening '¿' and softens ellipsis '…'
    c2 = sanitize_spanish_dialogue_for_f5("Cuál tipo de golpe escuchaste…?")
    assert c2.startswith("¿")
    assert "…" not in c2
    assert "cuál tipo de golpe" in c2.lower()


def test_sqlite_personality_migration_and_character_crud_api(tmp_path: Path) -> None:
    # Simulate an older pre-Phase-36 DB missing `personality_es`
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    raw_conn = sqlite3.connect(settings.db_path)
    raw_conn.execute(
        """
        CREATE TABLE series_entities (
            id TEXT PRIMARY KEY, name TEXT NOT NULL, slug TEXT NOT NULL UNIQUE,
            kind TEXT NOT NULL, visual_prompt_en TEXT NOT NULL DEFAULT '',
            reference_image_path TEXT NOT NULL DEFAULT '', presenter_loop_path TEXT NOT NULL DEFAULT '',
            voice_speaker_id TEXT NOT NULL DEFAULT '', voice_description TEXT NOT NULL DEFAULT '',
            gender TEXT NOT NULL DEFAULT 'neutral', chat_id TEXT,
            created_at TEXT NOT NULL, updated_at TEXT NOT NULL
        );
        """
    )
    raw_conn.commit()
    raw_conn.close()

    # `db.initialize()` cleanly migrates adding `personality_es` without data loss
    db = Database(settings.db_path)
    db.initialize()

    container = AppContainer(settings=settings, db=db)
    v_mateo = container.series_bible.upsert_voice(
        name="Voz Mateo",
        source_kind="recorded",
        source_wav_path=_write_test_wav(tmp_path / "mateo.wav", duration_s=5.5),
        ref_text=VOICE_CALIBRATION_SENTENCE_ES,
        gender="male",
        duration_s=5.5,
    )

    buf = io.BytesIO()
    Image.new("RGB", (256, 256), (40, 120, 180)).save(buf, format="PNG")
    avatar_png = buf.getvalue()

    app = create_app(container=container)
    with TestClient(app) as client:
        # 1. Create custom character with fixed personality, voice, and profile photo
        r_create = client.post(
            "/api/series/entities",
            data={
                "name": "Mateo",
                "personality_es": "El bromista escéptico que nunca cree en fantasmas hasta ver pruebas.",
                "gender": "male",
                "voice_slug": v_mateo.slug,
            },
            files={"avatar": ("mateo.png", avatar_png, "image/png")},
        )
        assert r_create.status_code == 200, r_create.text
        ent = r_create.json()["entity"]
        assert ent["slug"] == "mateo"
        assert "bromista escéptico" in ent["personality_es"]
        assert ent["linked_voice_slug"] == v_mateo.slug
        assert ent["image_url"] == "/api/series/entities/mateo/image"

        # 2. Edit character personality inline via PATCH
        r_patch = client.patch(
            "/api/series/entities/mateo",
            json={"personality_es": "Líder racional que descubre siempre la pista lógica."},
        )
        assert r_patch.status_code == 200
        assert "pista lógica" in r_patch.json()["entity"]["personality_es"]

        # 3. Swap profile photo cleanly
        buf2 = io.BytesIO()
        Image.new("RGB", (256, 256), (180, 60, 40)).save(buf2, format="PNG")
        r_img = client.post(
            "/api/series/entities/mateo/image",
            files={"file": ("mateo_new.png", buf2.getvalue(), "image/png")},
        )
        assert r_img.status_code == 200
        assert client.get("/api/series/entities/mateo/image").status_code == 200


class _SpyCalLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.sys_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-cal", provider="ollama", display_name="Fake", supports_vision=True)]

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
        self.sys_prompts.append(messages[0].content if messages else "")
        payload = {
            "story_title_es": "El Golpe Nocturno",
            "group_name_es": "Vecinos",
            "hook_quote_es": "¿Cuál tipo de golpe escuchaste?",
            "music_prompt_en": "",
            "assistant_reply_es": "Historia lista.",
            "reasoning_es": "Identidades consistentes.",
            "characters": [
                {"name": "Mateo", "side": "left", "gender": "male", "personality_es": "Bromista escéptico", "avatar_prompt_en": "stylized 3D fox with headphones, sunny yellow backdrop, no text", "voice_description": "calm clear adult Latin American Spanish male voice"},
                {"name": "Sofi", "side": "right", "gender": "female", "personality_es": "Líder racional", "avatar_prompt_en": "cute white cat with glasses, teal studio backdrop, no text", "voice_description": "calm clear adult Latin American Spanish female voice"},
            ],
            "messages": [
                {"kind": "message", "speaker": "Mateo", "text_es": "OIGAN!!! Escucharon eso…?", "timestamp_label": "20:00"},
                {"kind": "message", "speaker": "Sofi", "text_es": "Cuál tipo de golpe quiere decir?", "timestamp_label": "20:00"},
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


class _SpyCalMedia(BaseMediaEngine):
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
        out = output_dir / f"{generation_id}.png"
        Image.new("RGB", (512, 512), (40, 60, 80)).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=512,
            height=512,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=5,
            seed=7,
            prompt_id="p36",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyCalVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-25T21:25:00Z",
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


class _SpyCalTTS(LocalTTSClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[tuple[list[str], dict[str, dict[str, str]]]] = []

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
        texts = [ln.text for ln in script.dialogue_lines]
        self.calls.append((texts, dict(voice_references or {})))
        output_dir.mkdir(parents=True, exist_ok=True)
        out: list[SynthesizedLine] = []
        for idx, ln in enumerate(script.dialogue_lines):
            dur = 6.2 if ln.text == VOICE_CALIBRATION_SENTENCE_ES else 1.5
            wav_p = _write_test_wav(output_dir / f"cal_{idx:02d}.wav", duration_s=dur)
            out.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=ln.speaker_id,
                    text=ln.text,
                    start_s=ln.start_s,
                    on_camera=False,
                    wav_path=wav_p,
                    duration_s=dur,
                    sample_rate=24000,
                    engine="qwen3_tts_voicedesign" if not voice_references else "f5_tts_spanish_clone",
                )
            )
        return out


class _DisabledDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


@pytest.mark.asyncio
async def test_chat_story_precalibrates_short_designed_voices_and_injects_personality(tmp_path: Path) -> None:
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
        ollama_default_model="fake-cal",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpyCalLLM()
    tts = _SpyCalTTS(settings)

    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpyCalVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=_SpyCalMedia(),
        tts_client=tts,
        ditto_client=_DisabledDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # Pre-seed an old defective 1.8s designed voice for Mateo + custom fixed personality in Biblia
    av_m = tmp_path / "mateo.png"
    av_s = tmp_path / "sofi.png"
    Image.new("RGB", (256, 256), (40, 80, 120)).save(av_m)
    Image.new("RGB", (256, 256), (120, 40, 80)).save(av_s)
    orch.series_bible.upsert_voice(
        name="Mateo",
        source_kind="designed",
        source_wav_path=_write_test_wav(tmp_path / "short_bad.wav", duration_s=1.85),
        ref_text="Oigan! Escucharon eso?",
        gender="male",
        duration_s=1.85,
    )
    orch.series_bible.upsert_entity(
        name="Mateo",
        kind="character",
        visual_prompt_en="fox avatar",
        source_image_path=av_m,
        voice_speaker_id="voice:mateo",
        personality_es="Escéptico sarcástico que siempre hace chistes nerviosos.",
        gender="male",
    )
    orch.series_bible.upsert_entity(
        name="Sofi",
        kind="character",
        visual_prompt_en="cat avatar",
        source_image_path=av_s,
        voice_speaker_id="chat_sofi",
        personality_es="Líder valiente y analítica que resuelve los misterios.",
        gender="female",
    )

    chat = repo.create_chat(title="Calibracion", brain_provider="ollama", brain_model="fake-cal")
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Historia de terror en grupo de WhatsApp sin música",
        auto_route=True,
        creative_format="chat_story",
    )
    assert res.generation["status"] == "completed"

    # 1. Fixed personalities from Biblia were injected into the director prompt!
    assert "Escéptico sarcástico" in llm.sys_prompts[0]
    assert "Líder valiente y analítica" in llm.sys_prompts[0]

    # 2. First TTS call was 6.5s calibration (for BOTH short-1.85s Mateo and new Sofi!)
    assert len(tts.calls) == 2
    cal_texts, cal_refs = tts.calls[0]
    assert cal_refs == {}
    assert all(t == VOICE_CALIBRATION_SENTENCE_ES for t in cal_texts)

    # 3. Second TTS call was sanitized dialogue cloning BOTH clean calibrated ~6.2s Biblia voices!
    dial_texts, dial_refs = tts.calls[1]
    assert "chat_mateo" in dial_refs and "chat_sofi" in dial_refs
    assert dial_refs["chat_mateo"]["ref_text"] == VOICE_CALIBRATION_SENTENCE_ES
    assert all("!" not in t and "…" not in t and "OIGAN" not in t for t in dial_texts)
    assert any(t.startswith("¿") for t in dial_texts)

    # 4. Saved Mateo voice in Biblia was upgraded from 1.85s to >= 5.0s!
    upgraded_mateo = orch.series_bible.get_voice_by_slug("mateo")
    assert upgraded_mateo is not None and upgraded_mateo.duration_s >= 5.0
