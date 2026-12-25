"""Phase 35 tests: `Reto Viral Pro` cinematic Facebook Reels/YouTube challenge engine."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.sfx_engine import build_challenge_sfx_track_wav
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
from backend.image_engine.challenge_renderer import (
    render_challenge_round_clip,
    render_challenge_thumbnail,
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
from backend.llm.challenge_director import (
    ChallengeRound,
    _sanitize_meta_copy,
    detect_viral_challenge_request,
)


def _write_test_wav(path: Path, duration_s: float = 1.4, freq: float = 370.0) -> Path:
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


def test_viral_challenge_detection_meta_copy_and_routing() -> None:
    i1 = detect_viral_challenge_request("Haz un reto viral de misterio detective de 3 niveles para Facebook Reels")
    assert i1.enabled is True
    assert i1.category == "detective_mystery"
    assert i1.aspect_ratio == "9:16"
    assert i1.target_rounds == 3

    i2 = detect_viral_challenge_request("Reto de 3 puertas de supervivencia largo para YouTube")
    assert i2.enabled is True
    assert i2.category == "survival_doors"
    assert i2.aspect_ratio == "16:9"
    assert i2.target_rounds == 5

    i3 = detect_viral_challenge_request("Maratón de trivia de 5 minutos", force_format="viral_challenge")
    assert i3.enabled is True
    assert i3.category == "cinema_quiz"
    assert i3.target_rounds >= 10

    assert detect_viral_challenge_request("Reto de lógica", force_format="image").enabled is False

    # Meta engagement-bait scrubber strips penalized phrases cleanly
    cleaned = _sanitize_meta_copy("Comenta ya cuál puerta eliges y dale like antes del cero")
    assert "comenta ya" not in cleaned.lower()
    assert "dale like" not in cleaned.lower()
    assert "puerta" in cleaned.lower()

    # Autonomous routing routes viral challenge straight to video even without Wan 2.2 checkpoints
    route = resolve_autonomous_route(
        user_prompt="Crea un reto viral de mito o verdad de 3 rondas para Facebook",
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


def test_challenge_1080p_round_renderer_thumbnail_and_sfx(tmp_path: Path) -> None:
    scene = tmp_path / "scene.png"
    Image.new("RGB", (768, 1344), (36, 44, 68)).save(scene)

    rnd = ChallengeRound(
        index=1,
        difficulty_es="EXPERTO",
        badge_es="3 PUERTAS",
        question_screen_es="¿Qué puerta eliges para sobrevivir?",
        question_narration_es="Tres puertas mortales frente a ti. ¿Cuál eliges?",
        options=["A) Lava hirviendo", "B) León sin comer 3 meses", "C) Rayos láser"],
        correct_option_index=1,
        answer_short_es="B) El león ya no está vivo",
        reveal_narration_es="Es la B, un león sin comer tres meses ya murió.",
        visual_prompt_en="three stone doors cinematic lighting, no text",
        countdown_s=3,
    )
    out_mp4 = tmp_path / "round1.mp4"
    info = render_challenge_round_clip(
        scene_image_path=scene,
        rnd=rnd,
        total_rounds=3,
        setup_s=1.8,
        countdown_s=3,
        reveal_s=2.2,
        output_path=out_mp4,
        work_dir=tmp_path / "hud",
        width=1080,
        height=1920,
        fps=30,
    )
    assert out_mp4.exists() and out_mp4.stat().st_size > 10000
    assert info["countdown_start_s"] == 1.8
    assert info["reveal_start_s"] == 4.8

    meta = probe_video_metadata(out_mp4)
    assert int(meta["width"]) == 1080 and int(meta["height"]) == 1920

    # Cover PNG thumbnail (0 VRAM)
    thumb = render_challenge_thumbnail(
        output_path=tmp_path / "cover.png",
        title_es="Solo 1 de Cada 10 Supera Esto",
        hook_question_es=rnd.question_screen_es,
        hero_image_path=scene,
        badge_es="3 PUERTAS",
        aspect_ratio="9:16",
    )
    assert thumb.exists()
    with Image.open(thumb) as im:
        assert im.size == (1080, 1920)

    # Game-show tick-tock / riser / ding / whoosh SFX (0 VRAM)
    sfx_wav = tmp_path / "challenge_sfx.wav"
    sfx_res = build_challenge_sfx_track_wav(
        duration_s=7.0,
        events=[(1.8, "tick"), (2.8, "tock"), (3.8, "tick"), (3.65, "riser"), (4.8, "ding"), (6.5, "whoosh")],
        output_path=sfx_wav,
    )
    assert sfx_res["created"] is True
    assert sfx_res["event_count"] == 6
    with wave.open(str(sfx_wav), "rb") as wf:
        assert wf.getnchannels() == 2 and wf.getframerate() == 44100


class _SpyChallengeLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.sys_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-ch", provider="ollama", display_name="Fake", supports_vision=True)]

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
            "title_es": "3 Misterios en 5 Segundos",
            "hook_es": "Casi nadie supera el nivel tres antes de cero.",
            "outro_es": "¿Cuántos lograste acertar?",
            "facebook_title_es": "3 Misterios en 5 Segundos",
            "facebook_description_es": "¿Acertaste los tres antes de que terminara el reloj?",
            "facebook_hashtags": ["#RetoMental", "#Misterio", "#Logica", "#Reels"],
            "music_prompt_en": "",
            "assistant_reply_es": "Reto Viral Pro de 3 niveles listo para Facebook Reels.",
            "reasoning_es": "Dificultad progresiva con escenas cinematográficas.",
            "rounds": [
                {
                    "difficulty_es": "FÁCIL",
                    "badge_es": "3 PUERTAS",
                    "question_screen_es": "¿Qué puerta eliges para sobrevivir?",
                    "question_narration_es": "Nivel uno. Tres puertas frente a ti, ¿cuál te salva?",
                    "options": ["A) Lava", "B) León sin comer 3 meses", "C) Rayos"],
                    "correct_option_index": 1,
                    "answer_short_es": "B) León sin comer 3 meses",
                    "reveal_narration_es": "Es la B porque tras tres meses sin comer el león ya no vive.",
                    "visual_prompt_en": "three dramatic stone chamber doors with fire and shadow lighting, 8k photorealistic, no text",
                    "countdown_s": 3,
                },
                {
                    "difficulty_es": "EXPERTO",
                    "badge_es": "DETECTIVE",
                    "question_screen_es": "El mayordomo dice que recogía el correo un domingo. ¿Miente?",
                    "question_narration_es": "Nivel experto. Un robo en domingo y el mayordomo dice que recogía el correo.",
                    "options": ["A) No hay correo en domingo", "B) Llovía fuerte"],
                    "correct_option_index": 0,
                    "answer_short_es": "A) No reparten correo los domingos",
                    "reveal_narration_es": "Es la A, los domingos no se reparte correo postal.",
                    "visual_prompt_en": "opulent vintage mansion hallway golden morning light mystery noir photography, 8k, no text",
                    "countdown_s": 3,
                },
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


class _SpyChallengeMedia(BaseMediaEngine):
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
        Image.new("RGB", (plan.params.width, plan.params.height), (32, 46, 72)).save(out)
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
            seed=7,
            prompt_id="ch35",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _SpyChallengeVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-25T18:55:00Z",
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


class _SpyChallengeTTS(LocalTTSClient):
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
        fast_batch_mode: bool = False,
    ) -> list[SynthesizedLine]:
        self.received_refs.append(dict(voice_references or {}))
        output_dir.mkdir(parents=True, exist_ok=True)
        return [
            SynthesizedLine(
                index=idx,
                speaker_id=ln.speaker_id,
                text=ln.text,
                start_s=ln.start_s,
                on_camera=False,
                wav_path=_write_test_wav(output_dir / f"c_{idx:02d}.wav", duration_s=1.3),
                duration_s=1.3,
                sample_rate=24000,
                engine="f5_tts_spanish_clone",
            )
            for idx, ln in enumerate(script.dialogue_lines)
        ]


class _DisabledDitto(LocalDittoAvatarClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": False}


@pytest.mark.asyncio
async def test_viral_challenge_end_to_end_with_bible_voice_cover_copy_and_anti_repeat(tmp_path: Path) -> None:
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
        ollama_default_model="fake-ch",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpyChallengeLLM()
    media = _SpyChallengeMedia()
    tts = _SpyChallengeTTS(settings)

    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpyChallengeVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
        tts_client=tts,
        ditto_client=_DisabledDitto(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    # Save user's recorded voice "Mi Voz"
    v_mine = orch.series_bible.upsert_voice(
        name="Mi Voz",
        source_kind="recorded",
        source_wav_path=_write_test_wav(tmp_path / "mivoz.wav", duration_s=2.4),
        ref_text="Hola, esta es mi voz para retos virales.",
        gender="male",
        duration_s=2.4,
    )

    chat = repo.create_chat(title="Retos Facebook", brain_provider="ollama", brain_model="fake-ch")
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un reto viral de misterio y 3 puertas con mi voz para Facebook Reels sin música",
        auto_route=True,
        creative_format="viral_challenge",
    )
    assert res.generation["status"] == "completed"
    p = res.generation["params"]
    assert p["creative_format"] == "viral_challenge"
    assert p["viral_challenge"] is True
    assert p["round_count"] == 2
    assert p["width"] == 1080 and p["height"] == 1920
    assert p["voice_name"] == "Mi Voz"
    assert p["thumbnail_asset_id"] is not None
    assert p["audio_has_dialogue"] is True
    assert p["audio_has_sfx"] is True
    assert "Copy listo para Facebook" in res.assistant_message["content"]
    assert len(media.calls) == 2
    assert Path(next(iter(tts.received_refs[0].values()))["ref_wav"]).name == f"{v_mine.slug}.wav"

    # Second challenge automatically receives prior questions in anti-repetition block!
    await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Otro reto viral de lógica sin música",
        auto_route=True,
        creative_format="viral_challenge",
    )
    assert "NEVER REPEAT" in llm.sys_prompts[-1]
    assert "¿Qué puerta eliges para sobrevivir?" in llm.sys_prompts[-1]
