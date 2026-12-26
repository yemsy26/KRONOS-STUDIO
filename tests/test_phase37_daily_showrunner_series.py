"""Phase 37: Daily Series Showrunner ('Chat Terror Adolescente'), anti-repetition engine,
5-block timestamped narrative contract, WhatsApp voice-note bubbles, and REST API tests."""

from __future__ import annotations

import json
import math
import struct
import wave
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.deps import AppContainer
from backend.audio_engine import LocalDittoAvatarClient, LocalTTSClient, SynthesizedLine
from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.vram_manager import (
    GpuTelemetry,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.db import (
    FIVE_BLOCK_TIMESTAMPS,
    ChatShowrunnerStore,
    DailyEpisodeRecord,
    Database,
    KronosRepository,
    SeriesBibleStore,
    compute_rotation_constraints,
)
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.image_engine.chat_story_renderer import render_chat_story_video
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


def _write_wav(path: Path, duration_s: float = 1.6, sr: int = 24000) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    n = int(duration_s * sr)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(9500 * math.sin(2.0 * math.pi * 310.0 * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))
    return path


def test_daily_showrunner_anti_repetition_rotation_across_four_days(tmp_path: Path) -> None:
    db = Database(tmp_path / "showrunner.db")
    db.initialize()
    bible = SeriesBibleStore(db, tmp_path / "data")
    store = ChatShowrunnerStore(db)

    sr = store.seed_default_teen_horror_series(bible)
    assert sr.title == "Chat Terror Adolescente"
    assert [c.slug for c in sr.cast] == ["cami", "teo", "luqui"]
    assert {e.slug for e in bible.list_entities(kind="character")} == {"cami", "teo", "luqui"}

    recorded: list[DailyEpisodeRecord] = []
    for day_i in range(1, 5):
        history = store.list_episodes(sr.slug)
        rot = compute_rotation_constraints(sr, history, today_iso=f"2026-12-{day_i:02d}")
        assert rot.episodio_num == day_i
        if recorded:
            prev = recorded[-1]
            # Strict anti-repetition: never repeat protagonist, phenomenon, or house location on consecutive days!
            assert rot.protagonista_slug != prev.protagonista_problema
            assert rot.fenomeno != prev.fenomeno
            assert rot.ubicacion_casa != prev.ubicacion_casa
            assert rot.blocked_protagonist == prev.protagonista_problema
            assert rot.blocked_phenomenon == prev.fenomeno
            assert rot.blocked_location == prev.ubicacion_casa
            if prev.hubo_invitado:
                assert rot.guest_type != prev.invitado_tipo
        ep = store.record_episode(
            DailyEpisodeRecord(
                showrunner_slug=sr.slug,
                dia=rot.dia,
                episodio_num=rot.episodio_num,
                protagonista_problema=rot.protagonista_slug,
                fenomeno=rot.fenomeno,
                ubicacion_casa=rot.ubicacion_casa,
                hubo_invitado=rot.include_guest,
                invitado_tipo=rot.guest_type,
                invitado_quien="Intruso" if rot.include_guest else "",
                gancho_resumen=f"Gancho único día {day_i}",
                proxima_rotacion=rot.next_suggested_rotation,
            )
        )
        recorded.append(ep)

    # All thematic hashes unique and compact JSON matches contract [B]
    hashes = {ep.firma_tematica_hash for ep in recorded}
    assert len(hashes) == 4
    compact = recorded[0].to_compact_history_entry()
    assert {"dia", "protagonista", "fenomeno", "ubicacion", "invitado", "hash"}.issubset(compact.keys())


def test_teen_chat_shorthand_phonetics_and_voice_note_bubble_render(tmp_path: Path) -> None:
    cleaned = sanitize_spanish_dialogue_for_f5("OIGAN xfa diganme q fue eso xq NO PUEDO DORMIR!!!")
    assert "por favor" in cleaned.lower()
    assert "qué" in cleaned.lower()
    assert "porque" in cleaned.lower()
    assert "NO PUEDO" not in cleaned
    assert "!" not in cleaned

    # Render voice_note + reaction_emoji + standard message in 0-VRAM renderer
    chars = [
        ChatCharacterSpec(name="Teo", slug="teo", side="left", name_color_hex="#1D88B8", gender="male"),
        ChatCharacterSpec(name="Cami", slug="cami", side="right", name_color_hex="#1F8A5B", gender="female"),
    ]
    msgs = [
        ChatMessageItem(
            index=0,
            kind="voice_note",
            speaker="Teo",
            text_es="Escuchen bajito, algo tocó el closet",
            timestamp_label="02:14",
            voice_duration_label="0:05",
            reaction_emoji="😱",
        ),
        ChatMessageItem(
            index=1,
            kind="message",
            speaker="Cami",
            text_es="Si despiertas a tus papás te quitan el celular un mes",
            timestamp_label="02:14",
            reaction_emoji="😂",
        ),
    ]
    out_mp4 = tmp_path / "voice_note_chat.mp4"
    info = render_chat_story_video(
        messages=msgs,
        message_durations_s=[1.8, 1.5],
        characters=chars,
        avatar_paths={},
        output_path=out_mp4,
        work_dir=tmp_path / "work",
        aspect_ratio="9:16",
        layout_mode="viral_strip",
    )
    assert info["rendered"] is True
    assert out_mp4.exists() and out_mp4.stat().st_size > 8000


class _SpyDailyLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://127.0.0.1:11434", loaded_models=["fake-daily"])

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-daily", provider="ollama", display_name="Fake Daily", supports_vision=True)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id, "context_length": context_length or 4096}

    async def unload_all(self) -> bool:
        return True

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.7,
        max_tokens: int = 2000,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_txt = messages[0].content
        self.system_prompts.append(sys_txt)
        payload = {
            "story_title_es": "La Sombra del Pasillo",
            "group_name_es": "Los Tres del Cole",
            "hook_quote_es": "oigan xfa contesten, algo tocó mi puerta 😨",
            "music_prompt_en": "",
            "assistant_reply_es": "Episodio diario listo.",
            "reasoning_es": "5 bloques horror-comedy con voz y foto.",
            "rol_padres_es": "El papá de Teo amenazó con cortar el WiFi si escuchaba un ruido más.",
            "estado_grupo_es": "El grupo quedó en alerta con el misterio abierto hasta mañana.",
            "invitado_quien": "Número Desconocido" if "INCLUDE ROTATING GUEST TODAY" in sys_txt else "",
            "gancho_resumen_es": "Una sombra responde al flash desde el pasillo de madrugada.",
            "characters": [
                {"name": "Cami", "side": "right", "gender": "female"},
                {"name": "Teo", "side": "left", "gender": "male"},
                {"name": "Luqui", "side": "left", "gender": "male"},
            ],
            "messages": [
                {"kind": "message", "speaker": "Teo", "block_label": "0:00-0:45 Gancho", "text_es": "oigan xfa despierten, algo paso aca 😨", "spoken_es": "Oigan, por favor despierten, algo pasó acá."},
                {"kind": "message", "speaker": "Cami", "block_label": "0:45-2:30 Negación/Comedia", "text_es": "Son las 2 AM, si mis papás ven el celular me castigan.", "reaction_emoji": "😂"},
                {"kind": "voice_note", "speaker": "Teo", "block_label": "2:30-5:00 Escalada/Prueba", "text_es": "Escuchen bajito, no puedo hablar duro porque mi mamá duerme al lado.", "spoken_es": "Escuchen bajito, no puedo hablar duro porque mi mamá duerme al lado.", "reaction_emoji": "😱"},
                {"kind": "message", "speaker": "Luqui", "block_label": "5:00-8:00 Caos/Clímax", "text_es": "TRAE SAL DE LA COCINA YA, ESO ES UN PORTAL 💀", "spoken_es": "Trae sal de la cocina ya, eso es un portal."},
                {"kind": "message", "speaker": "Cami", "block_label": "8:00-10:00 Cierre en alto", "text_es": "Espera, ¿por qué se encendió la luz del pasillo si nadie salió? 😰", "reaction_emoji": "💀"},
            ],
        }
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=model_id,
            provider="ollama",
            duration_ms=8,
            context_length=4096,
        )


class _SpyDailyVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-25T21:30:00Z",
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


class _SpyDailyMedia(BaseMediaEngine):
    async def ensure_running(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="comfyui", online=True, base_url="http://127.0.0.1:8188")

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="comfyui", online=True, base_url="http://127.0.0.1:8188")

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
        from PIL import Image

        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.png"
        Image.new("RGB", (256, 256), (40, 80, 120)).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=256,
            height=256,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=5,
            seed=1,
            prompt_id="d37",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyDailyTTS(LocalTTSClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.spoken_texts: list[str] = []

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
        out: list[SynthesizedLine] = []
        for idx, ln in enumerate(script.dialogue_lines):
            self.spoken_texts.append(ln.text)
            dur = 6.2 if not voice_references else 1.5
            wav_p = _write_wav(output_dir / f"ln_{idx:02d}.wav", duration_s=dur)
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
                    engine="f5_tts_spanish_clone" if voice_references else "qwen3_tts_voicedesign",
                )
            )
        return out


class _NoDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


@pytest.mark.asyncio
async def test_daily_showrunner_end_to_end_two_days_and_api_contract(tmp_path: Path) -> None:
    intent = detect_chat_story_request(
        "Genera el episodio de hoy (1 minuto) respetando el historial, rotando roles/fenómenos/ubicaciones",
        force_format="auto",
    )
    assert intent.enabled is True
    assert intent.is_daily_episode is True

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        default_brain_provider="ollama",
        ollama_default_model="fake-daily",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpyDailyLLM()
    tts = _SpyDailyTTS(settings)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpyDailyVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=_SpyDailyMedia(),
        tts_client=tts,
        ditto_client=_NoDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    chat = repo.create_chat(title="Serie Diaria", brain_provider="ollama", brain_model="fake-daily")

    # Day 1 generation -> auto-seeds Chat Terror Adolescente (Cami/Teo/Luqui) + returns exact 4-part contract!
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Genera el episodio de hoy de 1 minuto respetando el historial anti-repetición sin fotos",
        auto_route=True,
        creative_format="auto",
    )
    assert res1.generation["status"] == "completed"
    p1 = res1.generation["params"]
    assert p1["daily_episode"] is True
    assert p1["voice_notes"] >= 1
    c1 = p1["showrunner_contract"]
    assert c1["metadata"]["episodio_num"] == 1
    assert len(c1["guion_bloques"]) == len(FIVE_BLOCK_TIMESTAMPS)
    assert c1["registro_actualizado"]["nuevo_episodio"]["hash"] == c1["metadata"]["firma_tematica_hash"]
    assert "Episodio #1" in res1.assistant_message["content"]
    # Spoken TTS lines never contained raw ALL-CAPS shouting or 'xfa' typos
    assert all("TRAE SAL" not in t and "xfa" not in t.lower() for t in tts.spoken_texts)

    # Day 2 generation -> MUST rotate protagonist, phenomenon, location AND block Day 1's values!
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Genera el episodio de hoy de 1 minuto respetando el historial sin fotos",
        auto_route=True,
        creative_format="auto",
    )
    assert res2.generation["status"] == "completed"
    c2 = res2.generation["params"]["showrunner_contract"]
    assert c2["metadata"]["episodio_num"] == 2
    assert c2["metadata"]["protagonista_problema"] != c1["metadata"]["protagonista_problema"]
    assert c2["metadata"]["fenomeno"] != c1["metadata"]["fenomeno"]
    assert c2["metadata"]["ubicacion_casa"] != c1["metadata"]["ubicacion_casa"]
    assert c2["metadata"]["hubo_invitado"]["activo"] is True
    assert "Bloqueado por anti-repetición" in res2.assistant_message["content"]

    # REST API verification (`/api/series/showrunner`)
    container = AppContainer(
        settings=settings,
        db=db,
        repo=repo,
        vram=_SpyDailyVRAM(settings),
        lmstudio=llm,
        ollama=llm,
        image_engine=_SpyDailyMedia(),
    )
    app = create_app(container=container)
    with TestClient(app) as client:
        r_get = client.get("/api/series/showrunner")
        assert r_get.status_code == 200
        body = r_get.json()
        assert body["seeded"] is True
        assert len(body["history"]) == 2
        assert len(body["history_json"]) == 2
        assert body["next_rotation"]["episodio_num"] == 3
        assert body["next_rotation"]["blocked_protagonist"] == c2["metadata"]["protagonista_problema"]

        ep2_id = body["history"][1]["id"]
        r_del = client.delete(f"/api/series/showrunner/episodes/{ep2_id}")
        assert r_del.status_code == 200
        assert len(r_del.json()["state"]["history"]) == 1
