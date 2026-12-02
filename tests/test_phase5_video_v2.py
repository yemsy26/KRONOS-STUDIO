"""Phase V2 unit & API tests for Wan 2.2 TI2V 5B video generation (T2V & I2V)."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any, Self

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.profiles import (
    get_video_recipe,
    list_video_presets,
    snap_video_dimension,
    snap_video_frames,
)
from backend.core.vram_manager import (
    GpuTelemetry,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.db import Database, KronosRepository
from backend.image_engine import (
    BaseMediaEngine,
    ComfyUIClient,
    EngineHealthStatus,
    FluxKontextWorkflowBuilder,
    MediaEngineError,
    MediaExecutionResult,
    ProgressCallback,
    extract_last_frame,
    find_ffmpeg_executable,
    temporary_last_frame,
)
from backend.llm import (
    BaseLLMClient,
    ChatMessageInput,
    GenerationParams,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
    PromptTranslator,
)
from backend.main import create_app


class MockVideoLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self, responses: list[str], *, supports_vision: bool = False) -> None:
        self.responses = list(responses)
        self.supports_vision = supports_vision
        self.calls: list[list[ChatMessageInput]] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(
            provider="ollama",
            online=True,
            base_url="http://127.0.0.1:11434",
            loaded_models=[],
            available_models_count=1,
        )

    async def list_models(self) -> list[LLMModelInfo]:
        return [
            LLMModelInfo(
                id="mock-video-llm",
                provider="ollama",
                display_name="mock-video-llm",
                supports_vision=self.supports_vision,
            )
        ]

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, object]:
        return {"model_id": model_id, "context_length": context_length or 8192}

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
        self.calls.append(messages)
        content = self.responses.pop(0) if self.responses else self.responses[-1]
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=content,
            duration_ms=35,
            context_length=8192,
        )

    async def unload_all(self) -> bool:
        return True


class FakeVideoVRAM(VRAMManager):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.release_comfy_calls: list[bool] = []

    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="RTX 4060 Mock",
                vram_total_mb=8188,
                vram_used_mb=900,
                vram_free_mb=7288,
                gpu_util_pct=5,
            ),
            ram=RamTelemetry(
                ram_total_mb=32768,
                ram_used_mb=12000,
                ram_available_mb=20768,
                ram_percent=36.6,
            ),
        )

    async def prepare_for_llm(self, provider: str) -> dict[str, Any]:
        return {"owner": "llm"}

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> dict[str, Any]:
        snap = await self.get_snapshot()
        return {"owner": "comfyui", "snapshot": snap.model_dump()}

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        self.release_comfy_calls.append(free_memory)
        snap = await self.get_snapshot()
        return MemoryReleaseResult(
            target="comfyui",
            released=True,
            duration_ms=10,
            before=snap,
            after=snap,
            details={"free_memory": free_memory},
        )


class FakeVideoEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

    def __init__(self) -> None:
        self.executed_plans: list[tuple[PromptPlan, Path | None]] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(
            engine_name=self.engine_name,
            modality="video",
            online=True,
            base_url="http://127.0.0.1:8188",
        )

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False, "online": True}

    async def execute(
        self,
        *,
        plan: PromptPlan,
        generation_id: str,
        output_dir: Path,
        input_image_path: Path | None = None,
        mask_image_path: Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> MediaExecutionResult:
        self.executed_plans.append((plan, input_image_path))
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.mp4"
        fake_mp4 = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 64
        out.write_bytes(fake_mp4)
        frames = int(plan.params.frames or 49)
        fps = int(plan.params.fps or 24)
        return MediaExecutionResult(
            modality="video",
            mode="video",
            engine_name="comfyui_wan22",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            mime_type="video/mp4",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=len(fake_mp4),
            sha256=hashlib.sha256(fake_mp4).hexdigest(),
            prompt_id="wan22-mock-001",
            duration_ms=1200,
            duration_ms_media=round((frames / fps) * 1000),
            fps=fps,
            frame_count=frames,
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


def test_video_presets_snapping_and_asset_detection(tmp_path: Path) -> None:
    presets = list_video_presets()
    assert [p.id for p in presets] == ["fast", "balanced", "quality"]
    assert get_video_recipe("fast").resolutions["landscape"] == (768, 448)
    assert get_video_recipe("balanced").frames == 73
    assert get_video_recipe("quality").resolutions["landscape"] == (1280, 704)

    assert snap_video_dimension(450) == 448
    assert snap_video_dimension(1290) == 1280
    assert snap_video_frames(50) == 49
    assert snap_video_frames(75) == 73
    assert snap_video_frames(121) == 121

    # Dual modality clamping: video allows 448 (32px stride), image still clamps to >= 512
    v_params = GenerationParams(width=770, height=450, frames=50, fps=24, shift=8.0)
    assert (v_params.width, v_params.height) == (768, 448)
    assert v_params.frames == 49
    i_params = GenerationParams(width=770, height=400)
    assert i_params.height == 512

    # Local asset discovery detects Wan 2.2 files cleanly
    models_root = tmp_path / "modelos"
    comfy_root = tmp_path / "ComfyUI"
    (models_root / "diffusion_models").mkdir(parents=True)
    (models_root / "text_encoders").mkdir(parents=True)
    (models_root / "vae").mkdir(parents=True)
    (comfy_root / "custom_nodes" / "ComfyUI-VideoHelperSuite").mkdir(parents=True)
    (comfy_root / "custom_nodes" / "ComfyUI-GGUF").mkdir(parents=True)

    settings = Settings(
        kronos_data_dir=tmp_path / "data",
        comfyui_root=comfy_root,
        comfyui_models_root=models_root,
    )
    before = settings.detect_local_video_assets()
    assert before["available"] is False
    assert len(before["missing_files"]) == 3  # type: ignore[arg-type]

    (models_root / "diffusion_models" / settings.wan_video_unet).write_bytes(b"gguf")
    (models_root / "text_encoders" / settings.wan_text_encoder).write_bytes(b"gguf")
    (models_root / "vae" / settings.wan_vae).write_bytes(b"vae")
    after = settings.detect_local_video_assets()
    assert after["available"] is True
    assert after["missing_files"] == []
    assert after["vhs_installed"] is True


def test_workflow_builder_builds_valid_wan22_t2v_i2v_and_native_fallback() -> None:
    builder = FluxKontextWorkflowBuilder(Settings())
    plan = PromptPlan(
        modality="video",
        mode="video",
        video_mode="t2v",
        profile_id="video_wan22",
        video_engine="wan22_ti2v_5b",
        checkpoint_name="Wan2.2-TI2V-5B-Q5_K_M.gguf",
        positive_prompt="Slow cinematic dolly-in on ocean waves crashing on dark volcanic rocks at dusk.",
        negative_prompt="static image, blurry, morphing",
        params=GenerationParams(
            width=768,
            height=448,
            steps=16,
            guidance=5.0,
            seed=4242,
            sampler_name="uni_pc",
            scheduler="simple",
            frames=49,
            fps=24,
            shift=8.0,
        ),
        brain_provider="ollama",
        brain_model="mock",
    )

    # 1. T2V with VHS_VideoCombine
    wf_t2v = builder.build_wan22_video(plan=plan, filename_prefix="kronos_t2v_test", use_vhs=True)
    assert wf_t2v["1"]["class_type"] == "UnetLoaderGGUF"
    assert wf_t2v["2"]["inputs"]["shift"] == 8.0
    assert wf_t2v["3"]["inputs"]["type"] == "wan"
    assert wf_t2v["7"]["class_type"] == "Wan22ImageToVideoLatent"
    assert "start_image" not in wf_t2v["7"]["inputs"]
    assert wf_t2v["7"]["inputs"]["width"] == 768
    assert wf_t2v["7"]["inputs"]["height"] == 448
    assert wf_t2v["7"]["inputs"]["length"] == 49
    assert wf_t2v["8"]["inputs"]["cfg"] == 5.0
    assert wf_t2v["8"]["inputs"]["sampler_name"] == "uni_pc"
    assert wf_t2v["9"]["class_type"] == "VAEDecodeTiled"
    assert wf_t2v["10"]["class_type"] == "VHS_VideoCombine"
    assert wf_t2v["10"]["inputs"]["format"] == "video/h264-mp4"
    assert wf_t2v["10"]["inputs"]["frame_rate"] == 24.0

    # 2. I2V wires LoadImage -> Wan22ImageToVideoLatent.start_image
    wf_i2v = builder.build_wan22_video(
        plan=plan,
        comfy_input_image="kronos_ref_abc.png",
        filename_prefix="kronos_i2v_test",
        use_vhs=True,
    )
    assert wf_i2v["11"]["class_type"] == "LoadImage"
    assert wf_i2v["11"]["inputs"]["image"] == "kronos_ref_abc.png"
    assert wf_i2v["7"]["inputs"]["start_image"] == ["11", 0]

    # 3. Native ComfyUI fallback when VHS_VideoCombine is absent
    wf_native = builder.build_wan22_video(plan=plan, use_vhs=False)
    assert wf_native["10"]["class_type"] == "CreateVideo"
    assert wf_native["12"]["class_type"] == "SaveVideo"
    assert wf_native["12"]["inputs"]["format"] == "mp4"


async def test_prompt_translator_video_t2v_and_i2v_scene_memory_and_aspect(tmp_path: Path) -> None:
    translator = PromptTranslator()

    # 1. T2V fast preset defaults to landscape 768x448, 49f @ 24fps, temporal prompt & clean negative
    fake_t2v = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Slow smooth tracking shot of rain falling over neon Tokyo street, '
                'puddles reflecting warm lanterns, pedestrians walking with umbrellas, subtle handheld motion.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando clip cinematográfico.", "reasoning": "Movimiento continuo."}'
            )
        ]
    )
    plan_t2v = await translator.translate(
        client=fake_t2v,
        model_id="mock-video-llm",
        user_prompt="lluvia cayendo en una calle de Tokio con luces de neón y cámara en movimiento",
        profile_id="auto",
        modality="video",
        quality_preset="fast",
    )
    assert plan_t2v.modality == "video"
    assert plan_t2v.mode == "video"
    assert plan_t2v.video_mode == "t2v"
    assert (plan_t2v.params.width, plan_t2v.params.height) == (768, 448)
    assert plan_t2v.params.frames == 49
    assert plan_t2v.params.fps == 24
    assert plan_t2v.params.shift == 8.0
    assert plan_t2v.params.detailer_mode == "off"
    assert "static image" in plan_t2v.negative_prompt.lower()
    assert "Lead Video Cinematographer" in fake_t2v.calls[0][0].content

    # 2. I2V on a vertical portrait image auto-selects vertical 448x768 & injects SQLite Scene Memory
    portrait_img = tmp_path / "portrait_src.png"
    Image.new("RGB", (832, 1216), (90, 100, 120)).save(portrait_img)
    fake_i2v = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Gentle slow dolly-in as the young blonde woman turns her head '
                'toward the window, soft breeze swaying her hair naturally, warm golden sunlight.", '
                '"negative_prompt": "flicker", "edit_instruction": "Subtle head turn and wind in hair.", '
                '"assistant_reply": "Animando imagen.", "reasoning": "Mantiene encuadre vertical."}'
            )
        ],
        supports_vision=False,
    )
    plan_i2v = await translator.translate(
        client=fake_i2v,
        model_id="mock-video-llm",
        user_prompt="que gire suavemente la cabeza y el viento mueva su pelo",
        profile_id="auto",
        modality="video",
        input_image_path=portrait_img,
        source_scene_prompt="Candid DSLR portrait of a young blonde woman by a sunlit studio window.",
        quality_preset="fast",
    )
    assert plan_i2v.video_mode == "i2v"
    assert (plan_i2v.params.width, plan_i2v.params.height) == (448, 768)
    assert "STARTING SUBJECT CONTEXT" in fake_i2v.calls[0][0].content


async def test_comfyui_client_extracts_mp4_from_vhs_gifs_key(monkeypatch: pytest.MonkeyPatch) -> None:
    fake_mp4 = b"\x00\x00\x00\x18ftypmp42"

    class MockAsyncClient:
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            pass

        async def __aenter__(self) -> Self:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        async def get(self, url: str, params: dict[str, Any] | None = None) -> httpx.Response:
            req = httpx.Request("GET", url, params=params)
            if "/history/" in url:
                return httpx.Response(
                    200,
                    json={
                        "pid-video": {
                            "outputs": {
                                "10": {
                                    "gifs": [
                                        {
                                            "filename": "kronos_wan22_t2v_00001.png",
                                            "subfolder": "",
                                            "type": "output",
                                        },
                                        {
                                            "filename": "kronos_wan22_t2v_00001.mp4",
                                            "subfolder": "",
                                            "type": "output",
                                        },
                                    ]
                                }
                            }
                        }
                    },
                    request=req,
                )
            assert params is not None and params["filename"] == "kronos_wan22_t2v_00001.mp4"
            return httpx.Response(
                200,
                content=fake_mp4,
                headers={"content-type": "video/mp4"},
                request=req,
            )

    monkeypatch.setattr(httpx, "AsyncClient", MockAsyncClient)
    client = ComfyUIClient(Settings())
    data, mime, filename = await client._download_generated_media("pid-video", modality="video")
    assert data == fake_mp4
    assert mime == "video/mp4"
    assert filename.endswith(".mp4")


async def test_orchestrator_and_api_video_pipeline_enforces_ram_purge(tmp_path: Path) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = FakeVideoVRAM(settings)
    llm = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Slow tracking shot of a sailboat gliding across calm turquoise water '
                'at sunset, gentle ripples and billowing white sails.", "negative_prompt": "blurry", '
                '"edit_instruction": "", "assistant_reply": "Generando video.", "reasoning": "Escena marina."}'
            )
        ]
    )
    engine = FakeVideoEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        ollama_client=llm,
        image_engine=engine,
    )
    chat = repo.create_chat(
        title="Video Test",
        brain_provider="ollama",
        brain_model="mock-video-llm",
        profile_id="auto",
    )

    result = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="un velero navegando al atardecer con movimiento suave de cámara",
        modality="video",
        quality_preset="fast",
    )
    assert result.generation["modality"] == "video"
    assert result.generation["mode"] == "video"
    assert result.generation["engine_name"] == "comfyui_wan22"
    assert result.output_asset["asset_type"] == "video"
    assert result.output_asset["mime_type"] == "video/mp4"
    assert result.output_asset["duration_ms"] == 2042
    # CRITICAL RTX 4060 guardrail: video ALWAYS calls release_comfyui(free_memory=True) even with Ollama!
    assert vram.release_comfy_calls == [True]

    # Verify API `/api/system/profiles` exposes video_engines and video_presets cleanly
    container = AppContainer(
        settings=settings,
        db=db,
        repo=repo,
        vram=vram,
        ollama=llm,
        lmstudio=llm,
        image_engine=engine,
    )
    app = create_app(container=container)
    with TestClient(app) as tc:
        prof_resp = tc.get("/api/system/profiles")
        assert prof_resp.status_code == 200
        body = prof_resp.json()
        assert body["video_engines"][0]["id"] == "wan22_ti2v_5b"
        assert len(body["video_presets"]) == 3


async def test_video_auto_vertical_wide_anchor_no_zoom_and_i2v_aspect_preservation(
    tmp_path: Path,
) -> None:
    translator = PromptTranslator()

    # 1. Auto 9:16 vertical across Ágil (448x768), Estándar (544x960), Máxima (704x1280)
    #    for full-body, standing, plano general, short, reel prompts
    vertical_cases = [
        ("una mujer de pie cuerpo completo caminando por la playa", "fast", (448, 768)),
        ("plano general de una bailarina girando suavemente", "balanced", (544, 960)),
        ("reel corto estilo cine de un corredor al amanecer", "quality", (704, 1280)),
        ("video short de una mujer de pie junto a una fuente", "fast", (448, 768)),
    ]
    for prompt_es, preset_id, expected_res in vertical_cases:
        fake = MockVideoLLM(
            responses=[
                (
                    '{"positive_prompt": "Slowly zooming in on a woman walking along the shoreline, '
                    'gentle ocean breeze moving her dress and hair under golden sunset light.", '
                    '"negative_prompt": "blurry", "edit_instruction": "", '
                    '"assistant_reply": "Generando video.", "reasoning": "Vertical."}'
                )
            ]
        )
        plan = await translator.translate(
            client=fake,
            model_id="mock-video-llm",
            user_prompt=prompt_es,
            profile_id="auto",
            modality="video",
            quality_preset=preset_id,
        )
        assert (plan.params.width, plan.params.height) == expected_res

    # 2. Wide full-body anchor + unsolicited zoom-in stripped + anti-crop negatives injected
    fake_zoom_leak = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Camera zooming in to a close-up of a young woman standing on a sunlit '
                'terrace, warm breeze gently moving her hair and skirt.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando video.", "reasoning": "Plano amplio."}'
            )
        ]
    )
    plan_wide = await translator.translate(
        client=fake_zoom_leak,
        model_id="mock-video-llm",
        user_prompt="una mujer de cuerpo completo de pie en una terraza con brisa suave",
        profile_id="auto",
        modality="video",
        quality_preset="balanced",
    )
    assert (plan_wide.params.width, plan_wide.params.height) == (544, 960)
    pos_low = plan_wide.positive_prompt.lower()
    neg_low = plan_wide.negative_prompt.lower()
    assert pos_low.startswith(
        "wide full-body shot, entire figure visible from head to toe, stable framing,"
    )
    assert "zooming in" not in pos_low
    assert "close-up" not in pos_low
    assert "cropped body" in neg_low
    assert "close-up crop" in neg_low
    assert "cut-off head" in neg_low
    assert "cut-off legs" in neg_low
    assert "zooming in" in neg_low
    assert "MANDATORY WIDE FRAMING & NO-ZOOM RULE" in fake_zoom_leak.calls[0][0].content

    # 3. Explicit "sin acercamiento" blocks unsolicited zoom even without "cuerpo completo"
    fake_no_zoom = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Gentle dolly-in on ocean waves breaking on dark volcanic rocks at dusk.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando video.", "reasoning": "Sin zoom."}'
            )
        ]
    )
    plan_no_zoom = await translator.translate(
        client=fake_no_zoom,
        model_id="mock-video-llm",
        user_prompt="olas rompiendo en las rocas al atardecer sin acercamiento",
        profile_id="auto",
        modality="video",
        quality_preset="fast",
    )
    assert (plan_no_zoom.params.width, plan_no_zoom.params.height) == (768, 448)
    assert "dolly-in" not in plan_no_zoom.positive_prompt.lower()
    assert "stable wide framing" in plan_no_zoom.positive_prompt.lower()
    assert "cropped body" in plan_no_zoom.negative_prompt.lower()

    # 4. I2V ALWAYS preserves input image aspect ratio even if prompt mentions 'cuerpo completo / de pie'
    #    and includes strict I2V motion-preservation system instructions
    landscape_img = tmp_path / "wide_scene.png"
    Image.new("RGB", (1216, 832), (80, 120, 150)).save(landscape_img)
    fake_i2v_wide = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Soft ocean breeze gently ripples her hair and dress while water '
                'shimmers behind her, natural subtle blinking and calm breathing, steady camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "Subtle breeze and water motion.", '
                '"assistant_reply": "Animando imagen.", "reasoning": "Mantiene formato horizontal."}'
            )
        ],
        supports_vision=False,
    )
    plan_i2v_wide = await translator.translate(
        client=fake_i2v_wide,
        model_id="mock-video-llm",
        user_prompt="anima su cabello con brisa suave de pie cuerpo completo sin acercamiento",
        profile_id="auto",
        modality="video",
        input_image_path=landscape_img,
        source_scene_prompt="Wide candid photograph of a young woman standing on a sunset beach.",
        quality_preset="fast",
    )
    assert plan_i2v_wide.video_mode == "i2v"
    assert (plan_i2v_wide.params.width, plan_i2v_wide.params.height) == (768, 448)
    assert "STRICT I2V ANTI-DEFORMATION & PRESERVATION RULE" in fake_i2v_wide.calls[0][0].content


async def test_video_i2v_stability_hyperparams_anti_deformation_and_spanish_guard(
    tmp_path: Path,
) -> None:
    translator = PromptTranslator()
    builder = FluxKontextWorkflowBuilder(Settings())

    # 1. Character dance I2V on 'fast' (Ágil): cfg=3.8, shift=5.5, steps>=20,
    #    Spanish leak rejected & repaired into English, controlled-motion anchor & anti-deformation negatives
    char_img = tmp_path / "character.png"
    Image.new("RGB", (704, 704), (240, 210, 60)).save(char_img)
    fake_i2v_char = MockVideoLLM(
        responses=[
            # Pass 1 reproduces exact DB bug: Spanish output slipped through old validator
            (
                '{"positive_prompt": "Un bot esponja realiza movimientos fluidos y coordinados '
                'al preparar una hamburguesa con suavidad y ritmo", "negative_prompt": "blurry", '
                '"edit_instruction": "baile", "assistant_reply": "Animando.", "reasoning": "Bad."}'
            ),
            # Pass 2 (repair): clean English controlled dance motion
            (
                '{"positive_prompt": "The stylized yellow sponge character performs a cheerful gentle '
                'dance in place with smooth rhythmic movement and steady camera framing.", '
                '"negative_prompt": "blurry", "edit_instruction": "Gentle rhythmic dance in place.", '
                '"assistant_reply": "Animando personaje.", "reasoning": "Movimiento controlado."}'
            ),
        ],
        supports_vision=False,
    )
    plan_char = await translator.translate(
        client=fake_i2v_char,
        model_id="mock-video-llm",
        user_prompt="que baile",
        profile_id="auto",
        modality="video",
        input_image_path=char_img,
        source_scene_prompt="Stylized SpongeBob character standing in a kitchen.",
        quality_preset="fast",
    )
    assert len(fake_i2v_char.calls) == 2  # Spanish positive_prompt was caught and repaired!
    assert plan_char.video_mode == "i2v"
    assert plan_char.params.guidance == 3.8
    assert plan_char.params.shift == 5.5
    assert plan_char.params.steps == 20
    pos_low = plan_char.positive_prompt.lower()
    neg_low = plan_char.negative_prompt.lower()
    assert "subtle rhythmic body sway" in pos_low
    assert "gentle arm motion" in pos_low
    assert "stable facial features" in pos_low
    assert "consistent character design and proportions" in pos_low
    for guard in (
        "melted face",
        "distorted eyes",
        "asymmetric eyes",
        "warping geometry",
        "rubbery limbs",
        "morphing character",
        "hallucinated objects",
    ):
        assert guard in neg_low

    # Verify ComfyUI graph wires cfg=3.8 and shift=5.5 cleanly for I2V
    wf_i2v = builder.build_wan22_video(plan=plan_char, comfy_input_image="char.png", use_vhs=True)
    assert wf_i2v["2"]["inputs"]["shift"] == 5.5
    assert wf_i2v["8"]["inputs"]["cfg"] == 3.8
    assert wf_i2v["8"]["inputs"]["steps"] == 20

    # 2. Non-character scenery I2V on 'fast' (Ágil) uses cfg=3.8, shift=5.5, steps=18
    scene_img = tmp_path / "ocean.png"
    Image.new("RGB", (1216, 832), (30, 90, 140)).save(scene_img)
    fake_i2v_scene = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Gentle ocean waves roll calmly onto wet rocks under warm golden '
                'sunset clouds, subtle water reflections shimmering steadily.", '
                '"negative_prompt": "blurry", "edit_instruction": "Calm ocean waves.", '
                '"assistant_reply": "Animando paisaje.", "reasoning": "Movimiento sutil."}'
            )
        ],
        supports_vision=False,
    )
    plan_scene = await translator.translate(
        client=fake_i2v_scene,
        model_id="mock-video-llm",
        user_prompt="olas suaves moviéndose al atardecer",
        profile_id="auto",
        modality="video",
        input_image_path=scene_img,
        quality_preset="fast",
    )
    assert plan_scene.params.guidance == 3.8
    assert plan_scene.params.shift == 5.5
    assert plan_scene.params.steps == 18

    # 3. T2V retains original cfg=5.0, shift=8.0, steps=16 on 'fast'
    fake_t2v = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Steady wide shot of ocean waves breaking gently on volcanic rocks at sunset.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando video.", "reasoning": "T2V base."}'
            )
        ]
    )
    plan_t2v = await translator.translate(
        client=fake_t2v,
        model_id="mock-video-llm",
        user_prompt="olas suaves rompiendo sobre rocas al atardecer",
        profile_id="auto",
        modality="video",
        quality_preset="fast",
    )
    assert plan_t2v.params.guidance == 5.0
    assert plan_t2v.params.shift == 8.0
    assert plan_t2v.params.steps == 16


def _create_test_mp4(dest: Path, *, width: int = 320, height: int = 192, fps: int = 24) -> None:
    """Create a real synthetic MP4 whose initial frames are red and final frames are green."""
    ffmpeg = find_ffmpeg_executable()
    dest.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        ffmpeg,
        "-y",
        "-f",
        "lavfi",
        "-i",
        f"color=c=red:s={width}x{height}:r={fps}:d=0.5",
        "-f",
        "lavfi",
        "-i",
        f"color=c=lime:s={width}x{height}:r={fps}:d=0.15",
        "-filter_complex",
        "[0:v][1:v]concat=n=2:v=1:a=0[v]",
        "-map",
        "[v]",
        "-c:v",
        "libx264",
        "-pix_fmt",
        "yuv420p",
        str(dest),
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    assert res.returncode == 0, f"ffmpeg test fixture failed: {res.stderr}"


def test_extract_last_frame_ffmpeg_accuracy_validation_and_cleanup(tmp_path: Path) -> None:
    clip = tmp_path / "two_color.mp4"
    _create_test_mp4(clip, width=320, height=192, fps=24)

    # 1. Exact last frame extracted (green, NOT initial red) & dimensions match
    temp_dir = tmp_path / "temp_frames"
    extracted = extract_last_frame(clip, temp_dir=temp_dir)
    try:
        assert extracted.exists()
        assert extracted.parent == temp_dir
        with Image.open(extracted) as img:
            assert img.size == (320, 192)
            r, g, b = img.convert("RGB").getpixel((160, 96))
            assert g > 180 and r < 80 and b < 80, f"Expected green final frame, got RGB=({r},{g},{b})"
    finally:
        extracted.unlink(missing_ok=True)

    # 2. Context manager guarantees temp file removal even on error
    leaked_path: Path | None = None
    with (
        pytest.raises(RuntimeError, match="boom"),
        temporary_last_frame(clip, temp_dir=temp_dir) as frame_path,
    ):
        leaked_path = frame_path
        assert frame_path.exists()
        raise RuntimeError("boom")
    assert leaked_path is not None and not leaked_path.exists()

    # 3. Missing & empty/corrupt clips raise clear errors without leaving temp files
    with pytest.raises(FileNotFoundError):
        extract_last_frame(tmp_path / "missing.mp4", temp_dir=temp_dir)

    empty_clip = tmp_path / "empty.mp4"
    empty_clip.write_bytes(b"")
    with pytest.raises(MediaEngineError):
        extract_last_frame(empty_clip, temp_dir=temp_dir)

    corrupt_clip = tmp_path / "corrupt.mp4"
    corrupt_clip.write_bytes(b"not a real mp4 file")
    with pytest.raises(MediaEngineError):
        extract_last_frame(corrupt_clip, temp_dir=temp_dir)
    assert list(temp_dir.glob("*.png")) == []


async def test_video_scene_continuation_preserves_resolution_fps_and_cleans_temp_frame(
    tmp_path: Path,
) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = FakeVideoVRAM(settings)

    chat = repo.create_chat(
        title="Continuation Test",
        brain_provider="ollama",
        brain_model="mock-video-llm",
        profile_id="auto",
    )

    # Create a real 960x544 @ 24fps parent video clip in data/outputs/
    parent_mp4 = settings.outputs_dir / "parent_clip.mp4"
    _create_test_mp4(parent_mp4, width=960, height=544, fps=24)
    parent_bytes = parent_mp4.read_bytes()
    parent_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="video",
        file_path="outputs/parent_clip.mp4",
        original_filename="parent_clip.mp4",
        mime_type="video/mp4",
        width=960,
        height=544,
        duration_ms=650,
        size_bytes=len(parent_bytes),
        sha256=hashlib.sha256(parent_bytes).hexdigest(),
    )
    user_m1 = repo.add_message(chat_id=chat["id"], role="user", content="velero al atardecer")
    asst_m1 = repo.add_message(chat_id=chat["id"], role="assistant", content="Video generado.")
    g1 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=user_m1["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="mock-video-llm",
        profile_id="video_wan22",
        engine_name="comfyui_wan22",
        checkpoint_name="Wan2.2-TI2V-5B-Q5_K_M.gguf",
    )
    repo.update_generation(
        g1["id"],
        status="completed",
        assistant_message_id=asst_m1["id"],
        positive_prompt="Wide cinematic tracking shot of a white sailboat gliding over calm sunset ocean.",
        output_asset_id=parent_asset["id"],
        params={"modality": "video", "video_mode": "t2v", "width": 960, "height": 544, "fps": 24, "frames": 73},
        completed=True,
    )

    llm = MockVideoLLM(
        responses=[
            (
                '{"positive_prompt": "Continuing smoothly from the last frame, the white sailboat gently '
                'turns into the warm sunset breeze while ripples shimmer steadily across the water.", '
                '"negative_prompt": "blurry", "edit_instruction": "Continue sailboat gliding smoothly.", '
                '"assistant_reply": "Continuando escena desde el último cuadro.", '
                '"reasoning": "Continuidad temporal y de luz."}'
            )
        ],
        supports_vision=False,
    )

    observed_input_sizes: list[tuple[int, int]] = []
    observed_input_paths: list[Path] = []

    class SpyVideoEngine(FakeVideoEngine):
        async def execute(
            self,
            *,
            plan: PromptPlan,
            generation_id: str,
            output_dir: Path,
            input_image_path: Path | None = None,
            mask_image_path: Path | None = None,
            progress_callback: ProgressCallback | None = None,
        ) -> MediaExecutionResult:
            assert input_image_path is not None and input_image_path.exists()
            assert input_image_path.suffix == ".png"
            observed_input_paths.append(input_image_path)
            with Image.open(input_image_path) as img:
                observed_input_sizes.append(img.size)
            return await super().execute(
                plan=plan,
                generation_id=generation_id,
                output_dir=output_dir,
                input_image_path=input_image_path,
                mask_image_path=mask_image_path,
                progress_callback=progress_callback,
            )

    engine = SpyVideoEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        ollama_client=llm,
        image_engine=engine,
    )

    # Even on preset 'fast' (normally 768x448) and a conflicting aspect_ratio override,
    # continuation MUST lock to parent clip's 960x544 @ 24fps while using active preset's 49 frames!
    result = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="el velero gira suavemente hacia el horizonte mientras cambia la brisa",
        modality="video",
        input_asset_id=parent_asset["id"],
        quality_preset="fast",
        param_overrides={"aspect_ratio": "portrait"},
    )

    assert observed_input_sizes == [(960, 544)]
    assert len(observed_input_paths) == 1
    # Temp extracted PNG must be cleaned up automatically after generation finishes
    assert not observed_input_paths[0].exists()
    assert list(settings.temp_dir.glob("*.png")) == []

    executed_plan, _ = engine.executed_plans[0]
    assert executed_plan.video_mode == "i2v"
    assert (executed_plan.params.width, executed_plan.params.height) == (960, 544)
    assert executed_plan.params.fps == 24
    assert executed_plan.params.frames == 49
    assert executed_plan.params.guidance == 3.8
    assert executed_plan.params.shift == 5.5
    assert "MODE: SEAMLESS SCENE CONTINUATION" in llm.calls[0][0].content
    assert "seamless continuation from the previous shot" in executed_plan.positive_prompt.lower()
    neg_low = executed_plan.negative_prompt.lower()
    assert "scene cut" in neg_low
    assert "jump cut" in neg_low
    assert "melted face" in neg_low

    assert result.generation["params"]["is_continuation"] is True
    assert result.generation["params"]["source_video_asset_id"] == parent_asset["id"]
    assert (result.output_asset["width"], result.output_asset["height"]) == (960, 544)
    assert vram.release_comfy_calls == [True]

    # API guard: attaching a video clip while in modality='image' must return HTTP 422
    container = AppContainer(
        settings=settings,
        db=db,
        repo=repo,
        vram=vram,
        ollama=llm,
        lmstudio=llm,
        image_engine=engine,
    )
    app = create_app(container=container)
    with TestClient(app) as tc:
        bad_resp = tc.post(
            f"/api/chats/{chat['id']}/generate",
            json={
                "prompt": "edita este clip como foto",
                "modality": "image",
                "input_asset_id": parent_asset["id"],
            },
        )
        assert bad_resp.status_code == 422
