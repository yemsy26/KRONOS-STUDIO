"""Phase 33 tests: Viral WhatsApp Chat Story engine (0-VRAM 1080p render, multi-voice, multi-act & Format selector)."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.sfx_engine import build_chat_story_sfx_track_wav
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
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.image_engine.chat_story_renderer import render_chat_story_video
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
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    _normalize_characters,
    detect_chat_story_request,
    generate_unique_studio_cast,
    strip_emojis_for_tts,
)


def _write_test_wav(path: Path, duration_s: float = 1.4, freq: float = 360.0) -> Path:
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


def test_chat_story_detection_and_creative_format_routing() -> None:
    i_auto = detect_chat_story_request(
        "Haz una historia de terror en un grupo de WhatsApp entre Mike, Caja y Flora de 5 minutos"
    )
    assert i_auto.enabled is True
    assert i_auto.genre == "horror"
    assert i_auto.aspect_ratio == "9:16"
    assert i_auto.layout_mode == "viral_strip"
    assert i_auto.target_duration_s == 300

    i_yt = detect_chat_story_request(
        "Historia de risa estilo chat de WhatsApp pantalla completa para YouTube de 14 minutos"
    )
    assert i_yt.enabled is True
    assert i_yt.genre == "comedy"
    assert i_yt.aspect_ratio == "16:9"
    assert i_yt.layout_mode == "full_chat"
    assert i_yt.target_duration_s == 840

    # New-cast directive detected cleanly
    i_new = detect_chat_story_request("Historia de WhatsApp con personajes nuevos de 10 minutos")
    assert i_new.wants_new_cast is True
    assert i_new.target_duration_s == 600

    # Unique per-install cast generator: zero third-party names & distinct avatars
    cast_a = generate_unique_studio_cast(count=3)
    cast_b = generate_unique_studio_cast(count=3)
    assert len(cast_a) == 3
    assert {c.name.lower() for c in cast_a}.isdisjoint({"mike", "caja", "flora"})
    assert len({c.avatar_prompt_en for c in cast_a}) == 3
    # Across 6 fresh casts, names vary across installations
    distinct_casts = {tuple(c.name for c in generate_unique_studio_cast(count=3)) for _ in range(6)}
    assert len(distinct_casts) >= 2
    assert len(cast_b) == 3

    # Duplicate or placeholder ('...') LLM avatar prompts get automatically replaced with distinct archetypes
    norm_chars = _normalize_characters(
        [
            {"name": "Tobi", "side": "left", "gender": "male", "avatar_prompt_en": "..."},
            {"name": "Nala", "side": "left", "gender": "female", "avatar_prompt_en": "funny expressive profile photo"},
            {"name": "Rocco", "side": "right", "gender": "male", "avatar_prompt_en": "funny expressive profile photo"},
        ]
    )
    assert len(norm_chars) == 3
    assert all("..." not in c.avatar_prompt_en and len(c.avatar_prompt_en) > 35 for c in norm_chars)
    assert len({c.avatar_prompt_en for c in norm_chars}) == 3

    # Explicit format override works even without mentioning "WhatsApp"
    i_forced = detect_chat_story_request(
        "Dos amigos descubren algo raro en el sótano",
        force_format="chat_story",
    )
    assert i_forced.enabled is True
    assert i_forced.genre == "suspense"

    # Explicit "image" format blocks chat story detection
    assert detect_chat_story_request("Captura de WhatsApp", force_format="image").enabled is False

    # Emoji stripper keeps clean Spanish for TTS
    assert strip_emojis_for_tts("Raro por qué? 😨😱") == "Raro por qué?"

    # Autonomous routing sends WhatsApp story straight to video even without Wan 2.2 checkpoints
    route_chat = resolve_autonomous_route(
        user_prompt="Crea una historia de suspenso en chat de WhatsApp entre 3 amigos",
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
    assert route_chat.modality == "video"

    # Explicit image format keeps modality="image"
    route_img = resolve_autonomous_route(
        user_prompt="Historia de WhatsApp",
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
        wan14b_available=True,
        wan5b_available=True,
        creative_format="image",
    )
    assert route_img.modality == "image"


def test_whatsapp_0vram_renderer_and_sfx(tmp_path: Path) -> None:
    av_caja = tmp_path / "caja.png"
    av_mike = tmp_path / "mike.png"
    av_flora = tmp_path / "flora.png"
    Image.new("RGB", (256, 256), (170, 95, 65)).save(av_caja)
    Image.new("RGB", (256, 256), (90, 180, 75)).save(av_mike)
    Image.new("RGB", (256, 256), (200, 160, 120)).save(av_flora)

    chars = [
        ChatCharacterSpec(name="Caja", slug="caja", side="left", name_color_hex="#C84B31", gender="male"),
        ChatCharacterSpec(name="Mike", slug="mike", side="left", name_color_hex="#1D88B8", gender="male"),
        ChatCharacterSpec(name="Flora", slug="flora", side="right", name_color_hex="#B83280", gender="female"),
    ]
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Caja", text_es="Raro por qué? 😨", timestamp_label="20:00"),
        ChatMessageItem(index=1, kind="message", speaker="Mike", text_es="Porque llevas una semana comiendo brócoli", timestamp_label="20:00"),
        ChatMessageItem(index=2, kind="message", speaker="Mike", text_es="Y tú odias el brócoli", timestamp_label="20:00"),
        ChatMessageItem(index=3, kind="system_event", speaker="", text_es="Mike añadió a Flora", timestamp_label="20:01"),
        ChatMessageItem(index=4, kind="message", speaker="Flora", text_es="Y recoges la mesa 😂", timestamp_label="20:01"),
    ]
    out_mp4 = tmp_path / "whatsapp_viral.mp4"
    info = render_chat_story_video(
        messages=msgs,
        message_durations_s=[1.2, 1.4, 1.2, 1.0, 1.2],
        characters=chars,
        avatar_paths={"caja": av_caja, "mike": av_mike, "flora": av_flora},
        output_path=out_mp4,
        work_dir=tmp_path / "work",
        group_name_es="Amigos",
        aspect_ratio="9:16",
        layout_mode="viral_strip",
        fps=30,
    )
    assert info["rendered"] is True
    assert info["width"] == 1080 and info["height"] == 1920
    assert out_mp4.exists() and out_mp4.stat().st_size > 8000

    meta = probe_video_metadata(out_mp4)
    assert int(meta["width"]) == 1080
    assert int(meta["height"]) == 1920
    assert int(meta["duration_ms"] or 0) >= 5000

    # Procedural WhatsApp notification SFX track (0 VRAM)
    sfx_wav = tmp_path / "sfx.wav"
    sfx_res = build_chat_story_sfx_track_wav(
        duration_s=6.0,
        message_events=[(0.02, "incoming"), (1.22, "incoming"), (2.62, "incoming"), (3.82, "system"), (4.82, "outgoing")],
        output_path=sfx_wav,
    )
    assert sfx_res["created"] is True
    assert sfx_res["event_count"] == 5
    with wave.open(str(sfx_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100


class _SpyChatStoryLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.calls = 0

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-chat", provider="ollama", display_name="Fake Chat", supports_vision=True)]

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
        self.calls += 1
        if self.calls == 1:
            payload = {
                "story_title_es": "El Misterio del Brócoli",
                "group_name_es": "Los Tres",
                "music_prompt_en": "",
                "assistant_reply_es": "Historia viral de WhatsApp lista.",
                "reasoning_es": "Tres voces bien diferenciadas.",
                "characters": [
                    {"name": "Caja", "side": "left", "gender": "male", "avatar_prompt_en": "funny monkey", "voice_description": "male"},
                    {"name": "Mike", "side": "left", "gender": "male", "avatar_prompt_en": "green cyclops", "voice_description": "male"},
                    {"name": "Flora", "side": "right", "gender": "female", "avatar_prompt_en": "cute cat", "voice_description": "female"},
                ],
                "messages": [
                    {"kind": "message", "speaker": "Caja", "text_es": "Raro por qué? 😨", "timestamp_label": "20:00", "pause_after_s": 0.25},
                    {"kind": "message", "speaker": "Mike", "text_es": "Porque llevas una semana comiendo brócoli", "timestamp_label": "20:00", "pause_after_s": 0.20},
                    {"kind": "message", "speaker": "Mike", "text_es": "Y tú odias el brócoli", "timestamp_label": "20:00", "pause_after_s": 0.30},
                    {"kind": "system_event", "speaker": "", "text_es": "Mike añadió a Flora", "timestamp_label": "20:01"},
                    {"kind": "message", "speaker": "Flora", "text_es": "Y recoges la mesa 😂", "timestamp_label": "20:01", "pause_after_s": 0.30},
                ],
            }
        else:
            payload = {
                "messages": [
                    {"kind": "message", "speaker": "Caja", "text_es": "Esperen, escuché un ruido afuera 😱", "timestamp_label": "20:02", "pause_after_s": 0.30},
                    {"kind": "system_event", "speaker": "", "text_es": "Caja salió del grupo", "timestamp_label": "20:02"},
                ]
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


class _SpyChatMedia(BaseMediaEngine):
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
        Image.new("RGB", (512, 512), (55, 85, 115)).save(out)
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
            seed=9,
            prompt_id="c33",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyChatVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-25T16:15:00Z",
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


class _SpyChatTTS(LocalTTSClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.received_refs: list[dict[str, dict[str, str]]] = []
        self.fast_modes: list[bool] = []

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
        self.received_refs.append(dict(voice_references or {}))
        self.fast_modes.append(bool(fast_batch_mode))
        output_dir.mkdir(parents=True, exist_ok=True)
        out: list[SynthesizedLine] = []
        for idx, ln in enumerate(script.dialogue_lines):
            wav_p = _write_test_wav(output_dir / f"msg_{idx:02d}.wav", duration_s=1.2)
            out.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=ln.speaker_id,
                    text=ln.text,
                    start_s=ln.start_s,
                    on_camera=False,
                    wav_path=wav_p,
                    duration_s=1.2,
                    sample_rate=24000,
                    engine="f5_tts_spanish_clone" if ln.speaker_id in (voice_references or {}) else "qwen3_tts_voicedesign",
                )
            )
        return out


class _DisabledDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


@pytest.mark.asyncio
async def test_chat_story_end_to_end_reuses_bible_voices_avatars_and_multi_act(tmp_path: Path) -> None:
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
        ollama_default_model="fake-chat",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpyChatStoryLLM()
    media = _SpyChatMedia()
    tts = _SpyChatTTS(settings)

    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpyChatVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
        tts_client=tts,
        ditto_client=_DisabledDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # Pre-save named voice "Mike" AND saved character avatar for "Caja" in Biblia
    v_mike = orch.series_bible.upsert_voice(
        name="Mike",
        source_kind="recorded",
        source_wav_path=_write_test_wav(tmp_path / "mike_v.wav", duration_s=2.5),
        ref_text="Hola, soy Mike narrando nuestras historias.",
        gender="male",
        duration_s=2.5,
    )
    caja_av = tmp_path / "caja_saved.png"
    Image.new("RGB", (256, 256), (180, 90, 60)).save(caja_av)
    orch.series_bible.upsert_entity(
        name="Caja",
        kind="character",
        visual_prompt_en="monkey meme avatar",
        source_image_path=caja_av,
        gender="male",
    )

    chat = repo.create_chat(title="Historias Chat", brain_provider="ollama", brain_model="fake-chat")

    # Request a 3-minute story via explicit creative_format="chat_story" -> triggers multi-act!
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Crea una historia de terror entre Caja, Mike y Flora de 3 minutos sin música",
        auto_route=True,
        creative_format="chat_story",
    )
    assert res.generation["status"] == "completed"
    params = res.generation["params"]
    assert params["creative_format"] == "chat_story"
    assert params["chat_story"] is True
    assert params["width"] == 1080 and params["height"] == 1920
    assert params["audio_has_dialogue"] is True
    assert params["audio_has_sfx"] is True
    assert params["reused_voices"]["Mike"] == "Mike"
    # Multi-act was triggered (>90s requested) -> LLM called >= 2 times and merged Act 1 + Act 2
    assert llm.calls >= 2
    assert params["message_count"] >= 7
    # Caja's avatar was reused from Biblia -> only Mike & Flora needed new avatars (2 calls, not 3)
    assert len(media.calls) == 2
    # Mike's exact Biblia voice WAV was passed to TTS with fast_batch_mode=True
    # (first TTS call pre-calibrates uncalibrated speakers Caja & Flora; dialogue call receives Mike + calibrated refs)
    assert tts.fast_modes and all(tts.fast_modes)
    dial_refs = next(r for r in tts.received_refs if "chat_mike" in r)
    assert dial_refs["chat_mike"]["ref_text"] == v_mike.ref_text
    assert Path(dial_refs["chat_mike"]["ref_wav"]).name == f"{v_mike.slug}.wav"
    # New character voices (Caja, Flora) were automatically persisted into Biblia -> Voces for Episode 2+!
    saved_voice_slugs = {v.slug for v in orch.series_bible.list_voices()}
    assert {"mike", "caja", "flora"}.issubset(saved_voice_slugs)
    # Output MP4 exists on disk and is valid
    out_mp4 = orch.resolve_asset_path(res.output_asset)
    assert out_mp4.exists() and out_mp4.stat().st_size > 10000

    # Episode 2: user passes ONLY a new story idea (no character names) -> recurring cast + avatars + voices reused!
    media.calls.clear()
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz otra historia de suspenso sobre una puerta oculta en el sótano sin música",
        auto_route=True,
        creative_format="chat_story",
    )
    assert res2.generation["status"] == "completed"
    p2 = res2.generation["params"]
    assert p2["recurring_cast_reused"] is True
    assert len(media.calls) == 0  # ALL 3 avatars reused from Biblia!
    assert set(p2["reused_voices"].keys()) >= {"Caja", "Mike", "Flora"}
