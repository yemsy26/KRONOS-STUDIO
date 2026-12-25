"""Phase 27 tests: Audio-First hybrid social series, tutorials, Ken Burns, graphic cards & karaoke ASS."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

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
from backend.image_engine.motion_engine import (
    render_ken_burns_clip,
    stitch_clips_with_transitions,
)
from backend.image_engine.motion_graphics import (
    render_graphic_card_clip,
    render_lower_third_png,
)
from backend.image_engine.video_post_edit import (
    build_karaoke_ass_document,
    build_word_cues_from_segments,
    burn_karaoke_subtitles_into_video,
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
from backend.llm.series_director import detect_series_or_educational_request, plan_series_episode


def _write_test_wav(path: Path, duration_s: float = 1.6, freq: float = 440.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(12000 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_detect_series_or_educational_request_and_routing() -> None:
    # 1. Tutorial / educational vertical TikTok triggers hybrid Audio-First 9:16
    t_vert = detect_series_or_educational_request(
        "Haz un tutorial educativo para TikTok explicando en 3 pasos cómo funciona la inteligencia artificial"
    )
    assert t_vert.enabled is True
    assert t_vert.format_kind == "tutorial"
    assert t_vert.aspect_ratio == "9:16"
    assert t_vert.beat_count == 5  # intro + 3 steps + outro
    assert t_vert.include_hero_hook is False

    # 2. YouTube mini-series triggers 16:9 with optional hero hook
    t_yt = detect_series_or_educational_request(
        "Crea una mini serie documental de 45 segundos para YouTube sobre los secretos del océano"
    )
    assert t_yt.enabled is True
    assert t_yt.format_kind == "mini_series"
    assert t_yt.aspect_ratio == "16:9"
    assert t_yt.include_hero_hook is True

    # 3. Regular cinema scene or static image must NEVER trigger hybrid series mode
    assert detect_series_or_educational_request(
        'Video realista de una detective bajo la lluvia diciendo "Hola"'
    ).enabled is False
    assert detect_series_or_educational_request(
        "Genera una imagen educativa del sistema solar"
    ).enabled is False
    assert detect_series_or_educational_request(
        "Haz un tutorial paso a paso", has_input_media=True
    ).enabled is False
    assert detect_series_or_educational_request(
        "Tutorial educativo pero solo Wan sin tarjetas"
    ).enabled is False

    # 4. Autonomous route routes tutorial prompt to modality="video" without needing literal word "video"
    route = resolve_autonomous_route(
        user_prompt="Haz un tutorial paso a paso sobre fotografía nocturna",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        ollama_models=[{"id": "qwen3-vl:8b-instruct", "supports_vision": True}],
        lmstudio_models=[],
        preferred_ollama_model="qwen3-vl:8b-instruct",
        z_image_available=True,
        flux_available=True,
        sdxl_available=True,
        wan14b_available=True,
        wan5b_available=False,
    )
    assert route.modality == "video"


def test_motion_engine_graphic_cards_and_karaoke_subtitles(tmp_path: Path) -> None:
    # 1. Render crisp 0-VRAM lower-third & Ken Burns clip from a still image
    still = tmp_path / "scene.png"
    Image.new("RGB", (640, 360), (42, 78, 125)).save(still)
    ov = render_lower_third_png(
        title="Cómo funciona la luz",
        badge="01 / 03",
        width=640,
        height=360,
        output_path=tmp_path / "ov.png",
    )
    assert ov.exists() and ov.stat().st_size > 200

    kb_mp4 = render_ken_burns_clip(
        image_path=still,
        output_path=tmp_path / "kb.mp4",
        duration_s=1.8,
        width=640,
        height=360,
        fps=24,
        motion="zoom_in",
        overlay_png=ov,
    )
    assert kb_mp4.exists() and kb_mp4.stat().st_size > 2048

    # 2. Render 0-VRAM progressive animated graphic card
    card_mp4 = render_graphic_card_clip(
        output_path=tmp_path / "card.mp4",
        series_title="Tutorial KRONOS",
        card_title="3 Claves Esenciales",
        bullets=["Guion Audio-First", "Escenarios 1080p", "Subtítulos dinámicos"],
        duration_s=1.8,
        width=640,
        height=360,
        fps=24,
        backdrop_image=still,
    )
    assert card_mp4.exists() and card_mp4.stat().st_size > 2048

    # 3. Stitch with smooth xfade transition & verify beat windows
    stitched, windows = stitch_clips_with_transitions(
        clip_paths=[card_mp4, kb_mp4],
        output_path=tmp_path / "stitched.mp4",
        transition_s=0.30,
        fps=24,
    )
    assert stitched.exists() and len(windows) == 2
    assert windows[0][0] == 0.0 and windows[1][0] > 1.0
    assert windows[1][1] > windows[0][1]

    # 4. Generate & burn word-by-word karaoke ASS subtitles
    word_cues = build_word_cues_from_segments(
        [(0.2, 1.5, "Aprende tres claves rápidas."), (1.8, 3.0, "Con calidad de estudio.")]
    )
    assert len(word_cues) == 8
    ass_doc = build_karaoke_ass_document(word_cues, width=640, height=360)
    assert "Style: Dynamic," in ass_doc
    assert r"\c&H0024BFEE&" in ass_doc

    sub_res = burn_karaoke_subtitles_into_video(
        video_path=stitched,
        output_path=tmp_path / "subtitled.mp4",
        word_cues=word_cues,
        width=640,
        height=360,
    )
    assert sub_res["burned"] is True
    assert sub_res["word_count"] == 8
    meta = probe_video_metadata(tmp_path / "subtitled.mp4")
    assert meta["width"] == 640 and meta["height"] == 360


class _StubSeriesLLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="qwen3-vl:8b-instruct", provider="ollama", display_name="qwen3-vl:8b-instruct")]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id, "context_length": 4096}

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.35,
        max_tokens: int = 2048,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        payload = {
            "series_title_es": "Secretos del Espacio",
            "visual_style_en": "cinematic science documentary photography, crisp lighting, rich colors",
            "music_prompt_en": "warm ambient science documentary underscore, no vocals",
            "assistant_reply_es": "Listo tu episodio educativo sobre el espacio en 3 bloques sincronizados.",
            "reasoning_es": "Estructura Audio-First combinando tarjeta de resumen y escenas espaciales.",
            "beats": [
                {
                    "index": 1,
                    "kind": "graphic_card",
                    "title_es": "3 Datos del Universo",
                    "narration_es": "Hoy descubrimos tres datos increíbles sobre nuestro universo.",
                    "bullets_es": ["Luz de las estrellas", "Agujeros negros", "Planetas lejanos"],
                    "visual_prompt_en": "Deep space nebula stars glowing softly in dark blue cosmos, no text",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "illustrated_motion",
                    "title_es": "Viaje de la Luz",
                    "narration_es": "La luz del sol tarda ocho minutos en llegar hasta la Tierra.",
                    "bullets_es": [],
                    "visual_prompt_en": "Golden sunlight streaming from the blazing sun toward blue Earth in space, cinematic photography",
                    "camera_motion": "pan_right",
                },
                {
                    "index": 3,
                    "kind": "illustrated_motion",
                    "title_es": "Mundos Lejanos",
                    "narration_es": "Existen miles de planetas orbitando estrellas distantes en nuestra galaxia.",
                    "bullets_es": [],
                    "visual_prompt_en": "Exoplanet with glowing atmosphere orbiting a distant warm star, telescope documentary view",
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


class _StubStillEngine(BaseMediaEngine):
    def __init__(self) -> None:
        self.calls: list[str] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="stub", online=True, base_url="http://stub")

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
        Image.new("RGB", (640, 360), (24 + len(self.calls) * 35, 60, 120)).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=640,
            height=360,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=25,
            seed=123,
            prompt_id="pid",
            workflow_json={},
        )

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def interrupt(self) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_hybrid_series_pipeline_end_to_end_audio_first(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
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
        ollama_default_model="qwen3-vl:8b-instruct",
    )
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Serie Educativa",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )

    llm = _StubSeriesLLM()
    engine = _StubStillEngine()
    vram = VRAMManager(settings=settings)
    snap = MemorySnapshot(
        gpu=GpuTelemetry(available=True, name="RTX 4060", vram_total_mb=8188, vram_used_mb=400, vram_free_mb=7788),
        ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.4),
    )
    monkeypatch.setattr(vram, "get_snapshot", lambda: _async_val(snap))
    monkeypatch.setattr(vram, "prepare_for_llm", lambda p: _async_val({"owner": p, "snapshot": snap.model_dump()}))
    monkeypatch.setattr(vram, "prepare_for_comfyui", lambda **k: _async_val({"owner": "comfyui", "snapshot": snap.model_dump()}))
    monkeypatch.setattr(
        vram,
        "release_comfyui",
        lambda **k: _async_val(MemoryReleaseResult(target="comfyui", released=True, duration_ms=1, before=snap, after=snap)),
    )

    class _StubTTS(LocalTTSClient):
        def detect_capabilities(self) -> dict[str, Any]:
            return {"available": True, "engine": "stub_f5"}

        async def synthesize_script(self, *, script: Any, output_dir: Path, **kwargs: Any) -> list[SynthesizedLine]:
            lines: list[SynthesizedLine] = []
            for idx, ln in enumerate(script.dialogue_lines):
                w = _write_test_wav(output_dir / f"line_{idx}.wav", duration_s=1.4, freq=330 + idx * 80)
                lines.append(
                    SynthesizedLine(
                        index=idx,
                        speaker_id=ln.speaker_id,
                        wav_path=w,
                        sample_rate=24000,
                        duration_s=1.4,
                        start_s=ln.start_s,
                        text=ln.text,
                        on_camera=False,
                    )
                )
            return lines

    # Use smaller test canvas (640x360) for fast unit test execution while exercising real FFmpeg/Pillow/ASS
    orig_kb = render_ken_burns_clip
    orig_gc = render_graphic_card_clip
    orig_ov = render_lower_third_png

    monkeypatch.setattr(
        "backend.core.series_pipeline.render_ken_burns_clip",
        lambda **kw: orig_kb(**{**kw, "width": 640, "height": 360, "fps": 24}),
    )
    monkeypatch.setattr(
        "backend.core.series_pipeline.render_graphic_card_clip",
        lambda **kw: orig_gc(**{**kw, "width": 640, "height": 360, "fps": 24}),
    )
    monkeypatch.setattr(
        "backend.core.series_pipeline.render_lower_third_png",
        lambda **kw: orig_ov(**{**kw, "width": 640, "height": 360}),
    )
    monkeypatch.setattr(
        "backend.core.series_pipeline.transcribe_word_timings_offline",
        lambda **kw: _async_val([]),
    )

    # First verify plan_series_episode directly
    intent = detect_series_or_educational_request("Haz un video educativo sobre 3 datos curiosos del espacio sin música")
    ep_plan = await plan_series_episode(
        client=llm, model_id="qwen3-vl:8b-instruct", user_prompt="video educativo sobre 3 datos curiosos del espacio", intent=intent
    )
    assert len(ep_plan.beats) == 3
    assert ep_plan.beats[0].kind == "graphic_card"

    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=engine,
        tts_client=_StubTTS(settings),
    )
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un video educativo sobre 3 datos curiosos del espacio sin música",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
        auto_route=True,
    )
    assert res.generation["status"] == "completed"
    assert res.generation["engine_name"] == "kronos_hybrid_series"
    assert res.output_asset is not None
    out_mp4 = settings.data_path / res.output_asset["file_path"]
    assert out_mp4.exists() and out_mp4.stat().st_size > 10_000
    # Only the 2 illustrated_motion beats ran ComfyUI (Beat 1 graphic_card used 0 VRAM!)
    assert len(engine.calls) == 2
    assert res.generation["params"]["hybrid_series"] is True
    assert res.generation["params"]["subtitles_burned"] is True
    assert res.generation["params"]["audio_has_dialogue"] is True


async def _async_val(val: Any) -> Any:
    return val
