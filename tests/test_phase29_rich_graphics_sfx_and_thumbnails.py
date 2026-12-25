"""Phase 29 tests: 0-VRAM rich educational templates (comparison/steps/stat/code), micro-SFX & thumbnails."""

from __future__ import annotations

import array
import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.audio_engine.sfx_engine import build_editorial_sfx_track_wav
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.series_pipeline import normalize_spanish_text_for_tts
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
from backend.image_engine.motion_graphics import (
    render_graphic_card_clip,
    render_series_thumbnail,
)
from backend.image_engine.presenter_engine import _prepare_presenter_studio_frame
from backend.image_engine.video_utils import probe_video_metadata
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.series_director import (
    detect_series_or_educational_request,
    extract_named_presenter,
    plan_series_episode,
    strip_production_directives_for_script,
)


def _write_test_wav(path: Path, duration_s: float = 1.3, freq: float = 410.0) -> Path:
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


def test_rich_card_templates_and_automatic_thumbnails(tmp_path: Path) -> None:
    hero = tmp_path / "hero.png"
    Image.new("RGB", (640, 360), (24, 62, 110)).save(hero)
    host = tmp_path / "host.png"
    Image.new("RGB", (360, 480), (96, 74, 62)).save(host)

    # 1. Comparison template (16:9)
    cmp_mp4 = render_graphic_card_clip(
        output_path=tmp_path / "comparison.mp4",
        series_title="Guía Hardware",
        card_title="RAM vs SSD",
        bullets=[],
        duration_s=1.8,
        width=640,
        height=360,
        fps=24,
        backdrop_image=hero,
        template="comparison",
        card_data={
            "left_title": "Memoria RAM",
            "left_items": ["Acceso en nanosegundos", "Temporal al apagar"],
            "right_title": "Disco SSD",
            "right_items": ["Guarda tus archivos", "Alta capacidad permanente"],
        },
    )
    m_cmp = probe_video_metadata(cmp_mp4)
    assert cmp_mp4.exists() and m_cmp["width"] == 640 and m_cmp["height"] == 360

    # 2. Connected steps template (9:16)
    steps_mp4 = render_graphic_card_clip(
        output_path=tmp_path / "steps.mp4",
        series_title="Tutorial Rápido",
        card_title="Flujo en 3 Pasos",
        bullets=["Prepara tus datos", "Entrena el modelo", "Publica el resultado"],
        duration_s=1.8,
        width=360,
        height=640,
        fps=24,
        backdrop_image=hero,
        template="steps",
    )
    m_steps = probe_video_metadata(steps_mp4)
    assert steps_mp4.exists() and m_steps["width"] == 360 and m_steps["height"] == 640

    # 3. Animated KPI stat template (16:9)
    stat_mp4 = render_graphic_card_clip(
        output_path=tmp_path / "stat.mp4",
        series_title="Energía Limpia",
        card_title="Impacto Global",
        bullets=["Reducción de costos en la última década"],
        duration_s=1.8,
        width=640,
        height=360,
        fps=24,
        backdrop_image=hero,
        template="stat",
        card_data={
            "stat_value": "82%",
            "stat_label": "Caída del costo solar desde 2010",
            "stat_percent": 82,
        },
    )
    assert stat_mp4.exists() and stat_mp4.stat().st_size > 2048

    # 4. Syntax-tinted code/terminal template (16:9)
    code_mp4 = render_graphic_card_clip(
        output_path=tmp_path / "code.mp4",
        series_title="Python Práctico",
        card_title="Función Asíncrona",
        bullets=[],
        duration_s=1.8,
        width=640,
        height=360,
        fps=24,
        backdrop_image=hero,
        template="code",
        card_data={
            "code_filename": "main.py",
            "code_lines": [
                "# Carga rápida sin bloquear",
                "async def saludar(nombre):",
                '    return f"Hola {nombre}"',
            ],
        },
    )
    assert code_mp4.exists() and code_mp4.stat().st_size > 2048

    # 5. Automatic YouTube (1280x720) & TikTok (1080x1920) thumbnails
    yt_thumb = render_series_thumbnail(
        output_path=tmp_path / "cover_yt.png",
        title_es="RAM vs SSD Explicado",
        kicker_es="TUTORIAL",
        aspect_ratio="16:9",
        hero_image=hero,
        presenter_image=host,
    )
    with Image.open(yt_thumb) as im_yt:
        assert im_yt.size == (1280, 720)

    tt_thumb = render_series_thumbnail(
        output_path=tmp_path / "cover_tt.png",
        title_es="3 Secretos de Python",
        kicker_es="GUÍA RÁPIDA",
        aspect_ratio="9:16",
        hero_image=hero,
        presenter_image=host,
    )
    with Image.open(tt_thumb) as im_tt:
        assert im_tt.size == (1080, 1920)


def test_editorial_micro_sfx_wav_and_directive_opt_out(tmp_path: Path) -> None:
    sfx_wav = tmp_path / "editorial_sfx.wav"
    res = build_editorial_sfx_track_wav(
        duration_s=8.5,
        beat_windows=[(0.0, 2.5), (2.2, 5.4), (5.1, 8.5)],
        beat_kinds=["presenter_full", "graphic_card", "graphic_card"],
        beat_templates=["bullets", "stat", "comparison"],
        output_path=sfx_wav,
    )
    assert res["created"] is True
    assert res["event_count"] >= 6
    with wave.open(str(sfx_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
        raw = wf.readframes(wf.getnframes())
    samples = array.array("h")
    samples.frombytes(raw)
    peak = max(abs(x) for x in samples)
    assert peak > 1500  # audible non-silent transitions/pops

    # Opt-out via "sin efectos" disables wants_sfx and strips directive from spoken script
    intent = detect_series_or_educational_request(
        "Haz un tutorial paso a paso sobre Git sin efectos y sin música"
    )
    assert intent.enabled is True
    assert intent.wants_sfx is False
    assert intent.wants_music is False
    cleaned = strip_production_directives_for_script(
        "Haz un tutorial sobre Git sin efectos de sonido ni complicaciones"
    )
    assert "sin efectos" not in cleaned.lower()


class _FakePhase3LLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-p3", provider="ollama", display_name="Fake P3", supports_vision=True)]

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
            "series_title_es": "RAM vs SSD en 30 Segundos",
            "visual_style_en": "clean dark tech macro photography, crisp lighting, rich slate tones",
            "music_prompt_en": "minimal modern ambient pulse, instrumental only",
            "assistant_reply_es": "Tutorial comparativo con tarjetas animadas, micro-SFX y portada listo.",
            "reasoning_es": "Combina comparativa, cifra clave y ejemplo de código.",
            "beats": [
                {
                    "index": 1,
                    "kind": "graphic_card",
                    "card_template": "comparison",
                    "card_data": {
                        "left_title": "RAM",
                        "left_items": ["Ultrarrápida", "Temporal"],
                        "right_title": "SSD",
                        "right_items": ["Permanente", "Gran espacio"],
                    },
                    "title_es": "RAM vs SSD",
                    "narration_es": "La memoria RAM trabaja en vivo mientras el SSD guarda tus archivos.",
                    "bullets_es": ["RAM rápida", "SSD permanente"],
                    "visual_prompt_en": "Dark studio tech backdrop, clean, no text.",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "graphic_card",
                    "card_template": "stat",
                    "card_data": {
                        "stat_value": "10×",
                        "stat_label": "Más velocidad de respuesta en memoria activa",
                        "stat_percent": 90,
                    },
                    "title_es": "Salto de Velocidad",
                    "narration_es": "La RAM responde diez veces más rápido que el almacenamiento.",
                    "bullets_es": ["Menos esperas al abrir aplicaciones"],
                    "visual_prompt_en": "Clean dark tech surface, no text.",
                    "camera_motion": "drift",
                },
                {
                    "index": 3,
                    "kind": "illustrated_motion",
                    "card_template": "bullets",
                    "card_data": {},
                    "title_es": "Tu Equipo al Día",
                    "narration_es": "Combinar buena memoria y SSD mantiene tu sistema siempre fluido.",
                    "bullets_es": [],
                    "visual_prompt_en": "Macro photograph of a sleek computer motherboard glowing with warm amber accents, no text.",
                    "camera_motion": "pan_right",
                },
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=15,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _FakePhase3Media(BaseMediaEngine):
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
        Image.new("RGB", (640, 360), (28, 52, 92)).save(out)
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
            duration_ms=10,
            seed=7,
            prompt_id="p3",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _FakePhase3VRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="RTX Mock", vram_total_mb=8192, vram_used_mb=600, vram_free_mb=7592),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=9000, ram_available_mb=23768, ram_percent=27.5),
            captured_at="2026-12-25T13:50:00Z",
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


class _FakePhase3TTS(LocalTTSClient):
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
                wav_path=_write_test_wav(output_dir / f"ln_{idx:02d}.wav", duration_s=1.2),
                sample_rate=24000,
                duration_s=1.2,
                start_s=ln.start_s,
                text=ln.text,
                on_camera=ln.on_camera,
                engine="qwen3_tts_voicedesign",
            )
            for idx, ln in enumerate(script.dialogue_lines)
        ]


@pytest.mark.asyncio
async def test_end_to_end_fase3_episode_with_rich_cards_sfx_and_thumbnail(tmp_path: Path) -> None:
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
        ollama_default_model="fake-p3",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_FakePhase3VRAM(settings),
        lmstudio_client=_FakePhase3LLM(),
        ollama_client=_FakePhase3LLM(),
        image_engine=_FakePhase3Media(),
        tts_client=_FakePhase3TTS(settings),
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    chat = repo.create_chat(title="Fase 3 Test")
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial para YouTube explicando RAM vs SSD sin música",
        auto_route=True,
        quality_preset="fast",
    )
    params = res.generation["params"]
    assert params["hybrid_series"] is True
    assert params["card_templates"] == ["comparison", "stat"]
    assert params["audio_has_sfx"] is True
    assert int(params["audio_sfx_events"]) >= 5
    assert params["thumbnail_asset_id"]
    assert str(params["thumbnail_url"]).startswith("/api/assets/")

    thumb_asset = repo.get_asset(str(params["thumbnail_asset_id"]))
    assert thumb_asset is not None
    thumb_file = orch.resolve_asset_path(thumb_asset)
    assert thumb_file.exists() and thumb_file.stat().st_size > 2000
    with Image.open(thumb_file) as im:
        assert im.size == (1280, 720)


@pytest.mark.asyncio
async def test_cross_aspect_presenter_framing_tts_normalization_and_deterministic_card_promotion(
    tmp_path: Path,
) -> None:
    # 1. Portrait 9:16 ref -> 16:9 canvas must preserve top head pixels (never decapitate!)
    portrait = tmp_path / "vertical_host.png"
    img = Image.new("RGB", (768, 1344), (40, 50, 70))
    # Paint a bright magenta marker in the forehead/eyes band (y = 220..360)
    for y in range(220, 360):
        for x in range(280, 488):
            img.putpixel((x, y), (240, 40, 220))
    img.save(portrait)
    framed = _prepare_presenter_studio_frame(
        portrait, width=1280, height=720, out_path=tmp_path / "framed_16x9.png"
    )
    with Image.open(framed) as out_im:
        assert out_im.size == (1280, 720)
        # Verify the forehead/eyes marker survived inside the upper-center of the 16:9 frame!
        r, g, b = out_im.getpixel((640, 175))
        assert r > 180 and b > 160 and g < 90

    # 2. Presenter name extraction stops at 'comparando'
    assert (
        extract_named_presenter(
            "Haz un tutorial para YouTube con el Profesor Kronos comparando RAM vs SSD"
        )
        == "Profesor Kronos"
    )

    # 3. Spanish TTS normalization converts 90% and 10x into spoken Spanish words
    tts_txt = normalize_spanish_text_for_tts(
        "¡Un estudio muestra que el 90% de los programas son 10× más rápidos!"
    )
    assert "noventa por ciento" in tts_txt
    assert "diez veces" in tts_txt
    assert "%" not in tts_txt and "¡" not in tts_txt

    # 4. Deterministic promotion: even if LLM puts comparison/code/stat as illustrated_motion,
    #    plan_series_episode promotes them to crisp 0-VRAM graphic_card templates!
    class _MisclassifiedLLM(_FakePhase3LLM):
        async def chat(self, **kwargs: Any) -> LLMResponse:
            payload = {
                "series_title_es": "RAM vs SSD",
                "visual_style_en": "clean dark tech studio photography",
                "presenter_prompt_en": "warm-smiling professor in studio",
                "music_prompt_en": "subtle pulse",
                "assistant_reply_es": "Listo.",
                "reasoning_es": "Plan.",
                "beats": [
                    {
                        "index": 1,
                        "kind": "presenter_full",
                        "title_es": "Intro",
                        "narration_es": "Hoy comparamos memoria RAM y disco SSD.",
                        "bullets_es": [],
                        "visual_prompt_en": "Studio host",
                        "camera_motion": "zoom_in",
                    },
                    {
                        "index": 2,
                        "kind": "illustrated_motion",
                        "title_es": "RAM vs SSD",
                        "narration_es": "La RAM guarda datos temporales mientras el SSD almacena archivos.",
                        "bullets_es": [],
                        "visual_prompt_en": "Split screen animation comparing RAM and SSD labels.",
                        "camera_motion": "pan_right",
                    },
                    {
                        "index": 3,
                        "kind": "illustrated_motion",
                        "title_es": "Ejemplo en Python",
                        "narration_es": "Este código muestra cómo trabaja la memoria RAM.",
                        "bullets_es": [],
                        "visual_prompt_en": "Code editor window showing a small Python script.",
                        "camera_motion": "drift",
                    },
                    {
                        "index": 4,
                        "kind": "presenter_full",
                        "title_es": "Cierre",
                        "narration_es": "Usa ambos bien en tu equipo.",
                        "bullets_es": [],
                        "visual_prompt_en": "Studio host closing",
                        "camera_motion": "zoom_out",
                    },
                ],
            }
            return LLMResponse(
                provider="ollama",
                model="fake-p3",
                content=json.dumps(payload, ensure_ascii=False),
                duration_ms=10,
                context_length=4096,
            )

    intent = detect_series_or_educational_request(
        "Haz un tutorial para YouTube con el Profesor Kronos comparando RAM vs SSD y un ejemplo en Python"
    )
    plan = await plan_series_episode(
        client=_MisclassifiedLLM(),
        model_id="fake-p3",
        user_prompt="Haz un tutorial para YouTube con el Profesor Kronos comparando RAM vs SSD y un ejemplo en Python",
        intent=intent,
    )
    assert plan.beats[1].kind == "graphic_card"
    assert plan.beats[1].card_template == "comparison"
    assert plan.beats[1].card_data.get("left_title") == "RAM"
    assert plan.beats[1].card_data.get("right_title") == "SSD"
    assert plan.beats[2].kind == "graphic_card"
    assert plan.beats[2].card_template == "code"
    assert len(plan.beats[2].card_data.get("code_lines") or []) >= 3
    assert "warm-smiling" not in plan.presenter_prompt_en.lower()
    assert "closed mouth" in plan.presenter_prompt_en.lower()

