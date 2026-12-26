"""Phase 38 tests: Story QC Gate (auto-repair & manual bypass), coherent phenomenon/location pairing,
Spanish speech intelligibility scoring, PNG ComfyUI metadata hygiene, and Foto Móvil consistent avatars."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from PIL import Image, PngImagePlugin

from backend.audio_engine.voice_studio import (
    VOICE_CALIBRATION_SENTENCE_ES,
    spanish_speech_similarity,
)
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.social_photo_pipeline import detect_social_photo_request
from backend.core.vram_manager import (
    GpuTelemetry,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.db import (
    ChatShowrunnerStore,
    Database,
    KronosRepository,
    compute_rotation_constraints,
)
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.chat_story_director import (
    ChatStoryIntent,
    is_manual_chat_script_prompt,
    plan_chat_story,
)


def test_coherent_phenomenon_location_pairing_and_voice_cal_length(tmp_path: Path) -> None:
    db = Database(tmp_path / "coh.db")
    db.initialize()
    store = ChatShowrunnerStore(db)
    sr = store.seed_default_teen_horror_series()
    rot = compute_rotation_constraints(sr, [], today_iso="2026-12-26")
    # Episode #1's phenomenon mentions 'Espejo del baño' -> location MUST be the bathroom, never closet!
    assert "baño" in rot.fenomeno.lower()
    assert "baño" in rot.ubicacion_casa.lower()

    # Optimal F5-TTS calibration phrase stays concise (~6s spoken instead of 11s)
    words = VOICE_CALIBRATION_SENTENCE_ES.split()
    assert 12 <= len(words) <= 20

    # Spanish speech similarity flags slurred/clipped TTS accurately while passing clean speech
    good_sim = spanish_speech_similarity(
        "No es un espíritu, es el reflejo que retrasa dos segundos.",
        "No es un espíritu es el reflejo que retrasa dos segundos",
    )
    bad_sim = spanish_speech_similarity(
        "Es un ritual, deben usar sal y velas.",
        "A es un ritu eben sal velas",
    )
    assert good_sim >= 0.90
    assert bad_sim < 0.78


def test_manual_script_detection_and_clean_png_strip(tmp_path: Path) -> None:
    assert is_manual_chat_script_prompt("Usa el guión exacto que te doy abajo") is True
    assert is_manual_chat_script_prompt("Cami: hola\nTeo: que paso\nLuqui: corre ya") is True
    assert is_manual_chat_script_prompt("Genera el episodio de hoy de 1 minuto") is False

    # Verify PNG metadata stripping removes ComfyUI internal 'prompt' chunk cleanly
    dirty_png = tmp_path / "dirty.png"
    meta = PngImagePlugin.PngInfo()
    meta.add_text("prompt", '{"1": {"class_type": "CheckpointLoaderSimple"}}')
    meta.add_text("workflow", '{"nodes": []}')
    Image.new("RGB", (64, 64), (30, 60, 90)).save(dirty_png, format="PNG", pnginfo=meta)

    with Image.open(dirty_png) as im:
        assert "prompt" in im.info
        clean = im.convert("RGB")
        clean.save(dirty_png, format="PNG")
    with Image.open(dirty_png) as im2:
        assert "prompt" not in im2.info and "workflow" not in im2.info


class _FlawedThenFixedStoryLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.calls = 0

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://127.0.0.1:11434", loaded_models=["qc-llm"])

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="qc-llm", provider="ollama", display_name="QC LLM", supports_vision=True)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id}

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
        self.calls += 1
        if self.calls == 1:
            # Deliberately flawed draft: copied cliché opener, weird slang 'cachondeo', too short, no ending
            payload = {
                "story_title_es": "El Espejo Raro",
                "group_name_es": "Los Tres",
                "characters": [
                    {"name": "Cami", "side": "right", "gender": "female"},
                    {"name": "Teo", "side": "left", "gender": "male"},
                    {"name": "Luqui", "side": "left", "gender": "male"},
                ],
                "messages": [
                    {"kind": "message", "speaker": "Cami", "text_es": "No van a creer lo que acaba de pasar 😨"},
                    {"kind": "message", "speaker": "Teo", "text_es": "Nos está jugando al cachondeo"},
                    {"kind": "message", "speaker": "Luqui", "text_es": "Que raro"},
                ],
            }
        else:
            # Repair pass returns complete beginning -> development -> proof -> ending story!
            repaired_lines = [
                {"kind": "message", "speaker": "Cami", "block_label": "0:00-0:45 Gancho", "text_es": "Chicos, me lavé la cara en el baño y mi reflejo tardó dos segundos en moverse 😨"},
                {"kind": "message", "speaker": "Teo", "block_label": "0:00-0:45 Gancho", "text_es": "Eso es sueño puro, son las dos de la madrugada."},
                {"kind": "message", "speaker": "Luqui", "block_label": "0:45-2:30 Negación/Comedia", "text_es": "NO MIRES OTRA VEZ, los espejos con retraso roban la sombra 💀", "spoken_es": "No mires otra vez, los espejos con retraso roban la sombra."},
                {"kind": "message", "speaker": "Cami", "block_label": "0:45-2:30 Negación/Comedia", "text_es": "Si despierto a mi mamá gritando me quita el teléfono todo el mes."},
                {"kind": "voice_note", "speaker": "Cami", "block_label": "2:30-5:00 Escalada/Prueba", "text_es": "Escuchen bajito, levanté la mano derecha y el espejo levantó la izquierda."},
                {"kind": "photo", "speaker": "Cami", "block_label": "2:30-5:00 Escalada/Prueba", "text_es": "Miren la foto del espejo antes de que apague la luz 😱", "photo_prompt_en": "dark dimly lit home bathroom mirror with eerie delayed reflection"},
                {"kind": "message", "speaker": "Teo", "block_label": "5:00-8:00 Caos/Clímax", "text_es": "En la foto tú tienes la mano abajo pero tu reflejo sigue saludando."},
                {"kind": "message", "speaker": "Luqui", "block_label": "5:00-8:00 Caos/Clímax", "text_es": "Sal del baño en silencio y cierra la puerta con llave ya."},
                {"kind": "message", "speaker": "Cami", "block_label": "5:00-8:00 Caos/Clímax", "text_es": "Ya salí al pasillo y cerré el baño sin hacer ruido."},
                {"kind": "message", "speaker": "Teo", "block_label": "8:00-10:00 Cierre en alto", "text_es": "¿Escuchas algo detrás de la puerta ahora?"},
                {"kind": "message", "speaker": "Cami", "block_label": "8:00-10:00 Cierre en alto", "text_es": "Mi mamá acaba de preguntarme por qué seguía cepillándome los dientes adentro del baño... 😨"},
                {"kind": "message", "speaker": "Luqui", "block_label": "8:00-10:00 Cierre en alto", "text_es": "No abras esa puerta hasta que salga el sol mañana."},
            ]
            payload = {
                "story_title_es": "El Reflejo de las Dos",
                "hook_quote_es": "Mi reflejo tardó dos segundos en moverse 😨",
                "rol_padres_es": "La mamá de Cami la vio supuestamente dentro del baño cuando Cami ya estaba afuera.",
                "estado_grupo_es": "Cami cerró el baño hasta el amanecer con el misterio vivo.",
                "messages": repaired_lines,
            }
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_story_qc_gate_repairs_broken_auto_story_and_enforces_no_text_photos() -> None:
    llm = _FlawedThenFixedStoryLLM()
    intent = ChatStoryIntent(enabled=True, genre="horror", target_duration_s=60, wants_photos=True)
    plan = await plan_chat_story(
        llm_client=llm,
        model_id="qc-llm",
        user_prompt="Crea una historia de terror en WhatsApp de 1 minuto sobre un espejo",
        intent=intent,
    )
    assert llm.calls == 2  # Initial flawed draft + 1 Story QC Repair pass!
    assert plan.story_qc["repaired"] is True
    assert plan.story_qc["passed"] is True
    assert len(plan.messages) >= 12
    assert "cachondeo" not in " ".join(m.text_es.lower() for m in plan.messages)
    photo_msgs = [m for m in plan.messages if m.kind == "photo"]
    assert photo_msgs and "no text" in photo_msgs[0].photo_prompt_en.lower()


class _SpySocialVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="Stub RTX", vram_total_mb=8192, vram_used_mb=500, vram_free_mb=7692),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=8000, ram_available_mb=24768, ram_percent=24.0),
            captured_at="2026-12-26T09:00:00Z",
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


class _SpySocialLLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://127.0.0.1:11434", loaded_models=["soc-llm"])

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="soc-llm", provider="ollama", display_name="Social LLM", supports_vision=True)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id}

    async def unload_all(self) -> bool:
        return True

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
        # Force translator fallback or clean JSON plan
        payload = {
            "interpreted_spanish": "Foto de Sofía en el escenario pedido",
            "scene_context": "young Latin American woman Sofía with wavy brown hair in natural daylight",
            "positive_prompt": "candid portrait of young Latin American woman Sofía smiling naturally in sunlit cafe",
            "negative_prompt": "plastic skin, blurry",
            "edit_instruction": "keep the same person from reference and place her on a sunny beach at sunset",
            "assistant_reply": "Foto móvil lista.",
            "reasoning": "Foto orgánica de celular.",
        }
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


class _SpySocialMedia(BaseMediaEngine):
    def __init__(self) -> None:
        self.recorded_calls: list[dict[str, Any]] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine_name="comfyui", online=True, base_url="http://stub")

    async def ensure_running(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine_name="comfyui", online=True, base_url="http://stub")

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
        self.recorded_calls.append(
            {
                "mode": plan.mode,
                "engine": plan.image_engine,
                "width": plan.params.width,
                "height": plan.params.height,
                "positive_prompt": plan.positive_prompt,
                "input_image_path": str(input_image_path) if input_image_path else None,
            }
        )
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.png"
        Image.new("RGB", (plan.params.width, plan.params.height), (120, 140, 165)).save(out)
        return MediaExecutionResult(
            mode=plan.mode,
            engine_name=f"comfyui_{plan.image_engine}",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=out.stat().st_size,
            sha256="1" * 64,
            duration_ms=10,
            seed=42,
            prompt_id="soc38",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


@pytest.mark.asyncio
async def test_social_photo_style_creates_and_locks_avatar_identity_across_scenarios(tmp_path: Path) -> None:
    det = detect_social_photo_request("Foto tomada con móvil de avatar Sofía en una cafetería")
    assert det.enabled is True
    assert det.aspect_ratio == "4:5"
    assert det.width == 896 and det.height == 1120
    assert det.requested_avatar_name == "Sofía"

    models_root = tmp_path / "models"
    (models_root / "diffusion_models").mkdir(parents=True)
    (models_root / "text_encoders").mkdir(parents=True)
    (models_root / "vae").mkdir(parents=True)
    (models_root / "unet").mkdir(parents=True)
    (models_root / "diffusion_models" / "z-image-turbo-Q5_K_M.gguf").write_bytes(b"z")
    (models_root / "text_encoders" / "Qwen_3_4b-Q6_K.gguf").write_bytes(b"q")
    (models_root / "vae" / "ae.safetensors").write_bytes(b"v")
    (models_root / "unet" / "flux1-kontext-dev-Q4_K_M.gguf").write_bytes(b"f")

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_root,
        default_brain_provider="ollama",
        ollama_default_model="soc-llm",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    llm = _SpySocialLLM()
    media = _SpySocialMedia()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_SpySocialVRAM(settings),
        lmstudio_client=llm,
        ollama_client=llm,
        image_engine=media,
    )
    chat = repo.create_chat(title="Avatar Social", brain_provider="ollama", brain_model="soc-llm")

    # Shot 1: Create new smartphone avatar Sofía -> T2I Z-Image 4:5 & auto-saved in Biblia -> Elenco!
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Crea avatar Sofía tomando un café en una terraza soleada",
        auto_route=True,
        creative_format="social_photo",
    )
    assert res1.generation["status"] == "completed"
    assert res1.generation["params"]["creative_format"] == "social_photo"
    assert res1.generation["params"]["identity_locked"] is False
    assert res1.generation["params"]["avatar_name"] == "Sofía"
    assert media.recorded_calls[0]["mode"] == "t2i"
    assert media.recorded_calls[0]["width"] == 896 and media.recorded_calls[0]["height"] == 1120
    assert "smartphone" in media.recorded_calls[0]["positive_prompt"].lower()
    assert orch.series_bible.get_by_slug("sofia") is not None

    # Shot 2: Move Sofía to a totally different location (beach at sunset) WITHOUT attaching any image!
    # System MUST automatically pull Sofía's reference from Biblia and lock her identity via Flux Kontext!
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Sofía ahora caminando en la playa al atardecer en formato vertical 9:16",
        auto_route=True,
        creative_format="social_photo",
    )
    assert res2.generation["status"] == "completed"
    assert res2.generation["params"]["identity_locked"] is True
    assert res2.generation["params"]["aspect_ratio"] == "9:16"
    call2 = media.recorded_calls[1]
    assert call2["mode"] == "edit"
    assert call2["engine"] == "flux_kontext"
    assert call2["input_image_path"] is not None and Path(call2["input_image_path"]).exists()
    assert "exact same person" in call2["positive_prompt"].lower()
