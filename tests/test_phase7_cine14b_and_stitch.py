"""Phase 7 unit & API tests: Wan 2.2 A14B Cine (LightX2V 4p), Fast Image LoRAs, and FFmpeg Clip Stitcher."""

from __future__ import annotations

import asyncio
import hashlib
import subprocess
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.audio_engine import SynthesizedLine
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.profiles import get_video_recipe, list_video_presets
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
    EngineHealthStatus,
    FluxKontextWorkflowBuilder,
    MediaExecutionResult,
    ProgressCallback,
    analyze_video_quality,
    apply_cinematic_video_finish,
    build_video_filmstrip,
    extract_clean_continuation_frame,
    extract_sample_frames,
    find_ffmpeg_executable,
    match_image_color_to_reference,
    probe_video_metadata,
    stitch_video_clips,
)
from backend.image_engine.continuity import FaceCheck
from backend.llm import (
    BaseLLMClient,
    ChatMessageInput,
    GenerationParams,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    OllamaClient,
    PromptPlan,
    PromptTranslator,
    detect_long_video_request,
    resolve_autonomous_route,
)
from backend.main import create_app


class DummyLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self, content: str) -> None:
        self._content = content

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
                id="dummy-llm",
                provider="ollama",
                display_name="dummy-llm",
                supports_vision=False,
            )
        ]

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, object]:
        return {"model_id": model_id}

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
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=self._content,
            duration_ms=10,
            context_length=8192,
        )

    async def unload_all(self) -> bool:
        return True


class DummyVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="RTX 4060 Mock",
                vram_total_mb=8188,
                vram_used_mb=800,
                vram_free_mb=7388,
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
        snap = await self.get_snapshot()
        return MemoryReleaseResult(
            target="comfyui",
            released=True,
            duration_ms=5,
            before=snap,
            after=snap,
            details={"free_memory": free_memory},
        )


class DummyEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22_a14b"

    def __init__(self) -> None:
        self.plans: list[PromptPlan] = []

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
        self.plans.append(plan)
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.mp4"
        raw = b"\x00\x00\x00\x18ftypmp42" + b"\x00" * 32
        out.write_bytes(raw)
        return MediaExecutionResult(
            modality="video",
            mode="video",
            engine_name="comfyui_wan22_a14b" if plan.video_engine == "wan22_a14b_cine" else "comfyui_wan22",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            mime_type="video/mp4",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            prompt_id="cine-001",
            duration_ms=500,
            duration_ms_media=3063,
            fps=int(plan.params.fps or 16),
            frame_count=int(plan.params.frames or 49),
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


def _make_clip(dest: Path, *, color: str, width: int, height: int, fps: int, dur_s: float = 0.5) -> None:
    ffmpeg = find_ffmpeg_executable()
    dest.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s={width}x{height}:r={fps}:d={dur_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


async def test_wan22_a14b_cine_workflow_presets_and_asset_detection(tmp_path: Path) -> None:
    cine_presets = list_video_presets("wan22_a14b_cine")
    assert [p.steps for p in cine_presets] == [4, 6, 6]
    assert all(p.cfg == 1.0 and p.shift == 5.0 and p.fps == 16 for p in cine_presets)
    assert get_video_recipe("fast", video_engine="wan22_a14b_cine").frames == 49

    # Translator preserves 4-step LightX2V recipe for A14B Cine (never overridden by 5B's cfg=3.8 / 20p!)
    translator = PromptTranslator()
    src_img = tmp_path / "hero.png"
    Image.new("RGB", (832, 480), (40, 90, 140)).save(src_img)
    llm = DummyLLM(
        '{"scene_context": "Hero figurine on dark wood desk.", '
        '"positive_prompt": "Vivid flames ignite around the hero figurine shoulders casting warm orange light.", '
        '"negative_prompt": "blurry", "edit_instruction": "Ignite flames.", '
        '"assistant_reply": "Animando con Wan 2.2 Cine 14B.", "reasoning": "LightX2V 4 pasos."}'
    )
    plan = await translator.translate(
        client=llm,
        model_id="dummy-llm",
        user_prompt="que se prenda en llamas",
        profile_id="auto",
        modality="video",
        video_engine="wan22_a14b_cine",
        input_image_path=src_img,
        quality_preset="fast",
    )
    assert plan.video_engine == "wan22_a14b_cine"
    assert plan.params.steps == 4
    assert plan.params.guidance == 1.0
    assert plan.params.shift == 5.0
    assert plan.params.fps == 16
    assert plan.params.sampler_name == "euler"

    # Workflow builder constructs valid dual-expert High/Low MoE graph for both I2V and T2V
    settings = Settings(kronos_data_dir=tmp_path / "data", comfyui_models_root=tmp_path / "models")
    builder = FluxKontextWorkflowBuilder(settings)
    wf_i2v = builder.build_wan22_a14b_video(plan=plan, comfy_input_image="hero.png", use_vhs=True)
    assert wf_i2v["1"]["inputs"]["unet_name"] == settings.wan_a14b_i2v_high
    assert wf_i2v["2"]["inputs"]["lora_name"] == settings.wan_a14b_i2v_lora_high
    assert wf_i2v["4"]["inputs"]["unet_name"] == settings.wan_a14b_i2v_low
    assert wf_i2v["5"]["inputs"]["lora_name"] == settings.wan_a14b_i2v_lora_low
    assert wf_i2v["8"]["inputs"]["vae_name"] == "wan_2.1_vae.safetensors"
    assert wf_i2v["12"]["class_type"] == "WanImageToVideo"
    assert wf_i2v["13"]["inputs"]["start_at_step"] == 0
    assert wf_i2v["13"]["inputs"]["end_at_step"] == 2
    assert wf_i2v["13"]["inputs"]["cfg"] == 1.0
    assert wf_i2v["14"]["inputs"]["start_at_step"] == 2
    assert wf_i2v["14"]["inputs"]["end_at_step"] == 4
    assert wf_i2v["16"]["class_type"] == "VHS_VideoCombine"
    assert wf_i2v["16"]["inputs"]["frame_rate"] == 16.0

    wf_t2v = builder.build_wan22_a14b_video(plan=plan, comfy_input_image=None, use_vhs=False)
    assert wf_t2v["1"]["inputs"]["unet_name"] == settings.wan_a14b_t2v_high
    assert wf_t2v["12"]["class_type"] == "EmptyHunyuanLatentVideo"
    assert wf_t2v["16"]["class_type"] == "CreateVideo"
    assert wf_t2v["17"]["class_type"] == "SaveVideo"

    # Asset detector tracks I2V and T2V A14B readiness independently
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    assert settings.detect_local_video_assets()["a14b_available"] is False
    (models_dir / "diffusion_models" / settings.wan_a14b_i2v_high).write_bytes(b"g")
    (models_dir / "diffusion_models" / settings.wan_a14b_i2v_low).write_bytes(b"g")
    (models_dir / "loras" / settings.wan_a14b_i2v_lora_high).write_bytes(b"l")
    (models_dir / "loras" / settings.wan_a14b_i2v_lora_low).write_bytes(b"l")
    (models_dir / "text_encoders" / settings.wan_text_encoder).write_bytes(b"t")
    (models_dir / "vae" / settings.wan_21_vae).write_bytes(b"v")
    detected = settings.detect_local_video_assets()
    assert detected["a14b_i2v_available"] is True
    assert detected["a14b_t2v_available"] is False
    assert detected["a14b_available"] is True


async def test_fast_image_loras_wire_flux_turbo_and_sdxl_dmd2() -> None:
    translator = PromptTranslator()
    builder = FluxKontextWorkflowBuilder(Settings())
    llm = DummyLLM(
        '{"positive_prompt": "Candid editorial portrait of a watchmaker in warm afternoon workshop light.", '
        '"negative_prompt": "blurry", "edit_instruction": "", '
        '"assistant_reply": "Generando.", "reasoning": "Ágil."}'
    )

    flux_plan = await translator.translate(
        client=llm,
        model_id="dummy-llm",
        user_prompt="retrato de un relojero en su taller",
        profile_id="realism",
        modality="image",
        image_engine="flux_kontext",
        quality_preset="fast",
        param_overrides={"use_fast_lora": True},
    )
    assert flux_plan.params.use_fast_lora is True
    assert flux_plan.params.steps == 8
    wf_flux = builder.build_t2i(plan=flux_plan, enable_detailer=False)
    assert wf_flux["30"]["class_type"] == "LoraLoaderModelOnly"
    assert wf_flux["11"]["inputs"]["model"] == ["30", 0]

    sdxl_plan = await translator.translate(
        client=llm,
        model_id="dummy-llm",
        user_prompt="retrato de un relojero en su taller",
        profile_id="realism",
        modality="image",
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
        param_overrides={"use_fast_lora": True},
    )
    assert sdxl_plan.params.use_fast_lora is True
    assert sdxl_plan.params.steps == 6
    assert sdxl_plan.params.guidance == 1.2
    assert sdxl_plan.params.sampler_name == "lcm"
    wf_sdxl = builder.build_sdxl_t2i(plan=sdxl_plan, checkpoint_name="test.safetensors", enable_detailer=False)
    assert wf_sdxl["30"]["class_type"] == "LoraLoader"
    assert wf_sdxl["5"]["inputs"]["model"] == ["30", 0]


def test_stitch_video_clips_and_api_endpoint(tmp_path: Path) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    chat = repo.create_chat(
        title="Stitch Test",
        brain_provider="ollama",
        brain_model="dummy-llm",
        profile_id="auto",
    )

    # 1. Uniform clip lossless stitch + mixed-spec normalize stitch
    c1 = settings.outputs_dir / "clip_a.mp4"
    c2 = settings.outputs_dir / "clip_b.mp4"
    c3_diff = settings.outputs_dir / "clip_c_diff.mp4"
    _make_clip(c1, color="red", width=320, height=192, fps=16, dur_s=0.5)
    _make_clip(c2, color="blue", width=320, height=192, fps=16, dur_s=0.5)
    _make_clip(c3_diff, color="green", width=384, height=224, fps=24, dur_s=0.5)

    out_uniform = tmp_path / "uniform.mp4"
    info_u = stitch_video_clips([c1, c2], out_uniform, temp_dir=settings.temp_dir)
    assert info_u["clip_count"] == 2
    assert info_u["reencoded"] is False
    assert out_uniform.exists() and out_uniform.stat().st_size > 0
    meta_u = probe_video_metadata(out_uniform)
    assert (meta_u["width"], meta_u["height"]) == (320, 192)
    assert (meta_u["duration_ms"] or 0) >= 850

    out_mixed = tmp_path / "mixed.mp4"
    info_m = stitch_video_clips([c1, c3_diff], out_mixed, temp_dir=settings.temp_dir)
    assert info_m["reencoded"] is True
    assert out_mixed.exists() and out_mixed.stat().st_size > 0

    # 2. Register 2-clip continuation chain in SQLite and stitch via HTTP API
    a1 = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="video",
        file_path="outputs/clip_a.mp4",
        original_filename="clip_a.mp4",
        mime_type="video/mp4",
        width=320,
        height=192,
        duration_ms=500,
        size_bytes=c1.stat().st_size,
        sha256=hashlib.sha256(c1.read_bytes()).hexdigest(),
    )
    a2 = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="video",
        file_path="outputs/clip_b.mp4",
        original_filename="clip_b.mp4",
        mime_type="video/mp4",
        width=320,
        height=192,
        duration_ms=500,
        size_bytes=c2.stat().st_size,
        sha256=hashlib.sha256(c2.read_bytes()).hexdigest(),
    )
    g1 = repo.create_generation(
        chat_id=chat["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="dummy-llm",
        profile_id="video_wan22",
        engine_name="comfyui_wan22_a14b",
    )
    repo.update_generation(g1["id"], status="completed", output_asset_id=a1["id"], completed=True)
    g2 = repo.create_generation(
        chat_id=chat["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="dummy-llm",
        profile_id="video_wan22",
        engine_name="comfyui_wan22_a14b",
        input_asset_id=a1["id"],
    )
    repo.update_generation(
        g2["id"],
        status="completed",
        output_asset_id=a2["id"],
        params={"is_continuation": True, "source_video_asset_id": a1["id"]},
        completed=True,
    )

    chain = repo.get_video_clip_chain(a2["id"])
    assert [x["id"] for x in chain] == [a1["id"], a2["id"]]

    llm = DummyLLM("{}")
    vram = DummyVRAM(settings)
    engine = DummyEngine()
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
        resp = tc.post(f"/api/chats/{chat['id']}/videos/{a2['id']}/stitch")
        assert resp.status_code == 201
        body = resp.json()
        assert body["clip_count"] == 2
        assert body["asset"]["asset_type"] == "video"
        assert (settings.data_path / body["asset"]["file_path"]).exists()

        # Single-clip (no parent video) returns 422
        bad = tc.post(f"/api/chats/{chat['id']}/videos/{a1['id']}/stitch")
        assert bad.status_code == 422


async def test_auto_keyframe_t2v_cine14b_pipeline_and_vlm_grounding(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae", "checkpoints", "unet"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        sdxl_default_checkpoint="photoreal.safetensors",
    )
    settings.ensure_data_dirs()
    # Install Wan 2.2 Cine 14B I2V (no 5B, no native T2V-14B) + SDXL+DMD2 + FLUX+Turbo
    for rel in (
        f"diffusion_models/{settings.wan_a14b_i2v_high}",
        f"diffusion_models/{settings.wan_a14b_i2v_low}",
        f"loras/{settings.wan_a14b_i2v_lora_high}",
        f"loras/{settings.wan_a14b_i2v_lora_low}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_21_vae}",
        "checkpoints/photoreal.safetensors",
        f"loras/{settings.sdxl_fast_lora}",
        f"unet/{settings.flux_kontext_unet}",
        f"loras/{settings.flux_turbo_lora}",
    ):
        (models_dir / rel).write_bytes(b"mock")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Auto Keyframe T2V",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )

    class SequenceVLM(BaseLLMClient):
        provider = "ollama"

        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
            self.seen_images: list[Path | None] = []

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
                    id="qwen3-vl:8b-instruct",
                    provider="ollama",
                    display_name="qwen3-vl:8b-instruct",
                    supports_vision=True,
                )
            ]

        async def ensure_model_loaded(
            self, model_id: str, *, context_length: int | None = None
        ) -> dict[str, object]:
            return {"model_id": model_id}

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
            self.seen_images.append(messages[-1].image_path)
            return LLMResponse(
                provider="ollama",
                model=model_id,
                content=self._responses.pop(0),
                duration_ms=15,
                context_length=4096,
            )

        async def unload_all(self) -> bool:
            return True

    class HybridSpyEngine(DummyEngine):
        def __init__(self) -> None:
            super().__init__()
            self.calls: list[tuple[PromptPlan, Path | None]] = []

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
            self.calls.append((plan, input_image_path))
            output_dir.mkdir(parents=True, exist_ok=True)
            if plan.modality == "image":
                out_png = output_dir / f"{generation_id}.png"
                Image.new("RGB", (plan.params.width, plan.params.height), (120, 95, 70)).save(out_png)
                raw = out_png.read_bytes()
                return MediaExecutionResult(
                    modality="image",
                    mode="t2i",
                    engine_name="comfyui_sdxl" if plan.image_engine == "sdxl_checkpoint" else "comfyui_flux_kontext",
                    checkpoint_name=plan.checkpoint_name,
                    output_path=out_png,
                    relative_path=f"outputs/{out_png.name}",
                    mime_type="image/png",
                    width=plan.params.width,
                    height=plan.params.height,
                    size_bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    prompt_id="kf-001",
                    duration_ms=200,
                )
            return await super().execute(
                plan=plan,
                generation_id=generation_id,
                output_dir=output_dir,
                input_image_path=input_image_path,
                mask_image_path=mask_image_path,
                progress_callback=progress_callback,
            )

    class TrackingVRAM(DummyVRAM):
        def __init__(self, cfg: Settings) -> None:
            super().__init__(cfg)
            self.comfy_releases: list[bool] = []

        async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
            self.comfy_releases.append(free_memory)
            return await super().release_comfyui(free_memory=free_memory)

    vlm = SequenceVLM(
        [
            # 1a. Keyframe T2I plan for realistic workshop portrait -> chooses SDXL DMD2
            (
                '{"positive_prompt": "Candid editorial DSLR photograph of an older craftsman sitting at a wooden workbench illuminated by warm golden window light.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando fotograma clave.", "reasoning": "Realismo cálido."}'
            ),
            # 1b. Wan 2.2 Cine 14B I2V motion plan grounded on generated keyframe (with vision!)
            (
                '{"scene_context": "Older craftsman seated at wooden workbench in warm golden light.", '
                '"positive_prompt": "The craftsman gently turns his head toward the window while warm dust motes drift slowly across the golden sunlight beam.", '
                '"negative_prompt": "blurry", "edit_instruction": "Subtle head turn and drifting dust.", '
                '"assistant_reply": "Video generado desde cero con Wan 2.2 Cine 14B.", "reasoning": "Keyframe + I2V."}'
            ),
            # 2a. Keyframe T2I plan for Hulk (recognizable concept -> FLUX Turbo!)
            (
                '{"positive_prompt": "Massive towering green-skinned muscular Hulk standing in heavy night rain on a neon city street, torn purple shorts, cinematic live-action lighting.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando fotograma clave.", "reasoning": "Concepto Hulk."}'
            ),
            '{"time":"day"}',
            '{"time":"night"}',
            # 2b. Wan 2.2 Cine 14B I2V motion plan
            (
                '{"scene_context": "Massive green Hulk standing in night rain on a city street.", '
                '"positive_prompt": "Heavy rain streams down the massive green Hulk shoulders as he inhales deeply and clenches his fists under flickering street lamps.", '
                '"negative_prompt": "blurry", "edit_instruction": "Rain streams and breathing motion.", '
                '"assistant_reply": "Video Cine 14B listo.", "reasoning": "Auto-upgrade 5B->14B."}'
            ),
        ]
    )
    vram = TrackingVRAM(settings)
    engine = HybridSpyEngine()
    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        vram_manager=vram,
        ollama_client=vlm,
        lmstudio_client=vlm,
        image_engine=engine,
    )

    # 1. Realistic T2V on Wan 2.2 Cine 14B -> SDXL DMD2 fast keyframe -> VLM vision -> Cine 14B I2V
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="retrato fotográfico de un hombre mayor en un taller con luz cálida",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
        modality="video",
        video_engine="wan22_a14b_cine",
        quality_preset="fast",
    )
    assert len(engine.calls) == 2
    kf_plan, kf_in = engine.calls[0]
    vid_plan, vid_in = engine.calls[1]
    assert kf_plan.modality == "image"
    assert kf_plan.image_engine == "sdxl_checkpoint"
    assert kf_plan.params.use_fast_lora is True
    assert kf_plan.params.steps == 6
    assert kf_in is None
    assert vid_plan.modality == "video"
    assert vid_plan.video_engine == "wan22_a14b_cine"
    assert vid_plan.video_mode == "i2v"
    assert vid_in is not None and vid_in.exists()
    # VLM saw None on keyframe T2I planning, then SAW the real keyframe PNG on motion planning!
    assert vlm.seen_images[0] is None
    assert vlm.seen_images[1] == vid_in
    # ComfyUI VRAM+RAM was explicitly flushed (free_memory=True) both after keyframe and after video!
    assert vram.comfy_releases == [True, True]
    assert res1.generation["params"]["auto_keyframe_t2v"] is True
    assert res1.generation["params"]["video_mode"] == "t2v_keyframe"
    assert res1.generation["params"]["keyframe_engine"] == "sdxl_checkpoint"
    assert res1.generation["params"]["keyframe_asset_id"]

    # 2. Recognizable superhero concept (Hulk) on Cine 14B T2V chooses FLUX Turbo keyframe (8p)
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Hulk el hombre increíble bajo la lluvia nocturna",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
        modality="video",
        video_engine="wan22_a14b_cine",
        quality_preset="fast",
    )
    assert len(engine.calls) == 5
    kf_plan2, _ = engine.calls[2]
    repaired, _ = engine.calls[3]
    assert repaired.modality == "image" and "Black sky" in repaired.positive_prompt
    assert repaired.params.seed != kf_plan2.params.seed
    vid_plan2, vid_in2 = engine.calls[4]
    assert kf_plan2.image_engine == "flux_kontext"
    assert kf_plan2.params.use_fast_lora is True
    assert kf_plan2.params.steps == 8
    assert kf_plan2.positive_prompt.startswith("Night,")
    assert vid_plan2.positive_prompt.startswith("Night,")
    assert res2.generation["params"]["scene_check"]["time"] == "match"
    assert vid_plan2.video_engine == "wan22_a14b_cine"
    assert vid_in2 is not None and vid_in2.exists()
    assert res2.generation["params"]["video_engine"] == "wan22_a14b_cine"
    assert res2.generation["params"]["video_mode"] == "t2v_keyframe"


async def test_ollama_context_cap_think_false_and_smart_system_defaults(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        import json as _json

        if request.url.path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen3-vl:8b",
                            "size": 5_000_000_000,
                            "digest": "vlm1",
                            "details": {"family": "qwen3vl", "parameter_size": "8B"},
                        }
                    ]
                },
            )
        if request.url.path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if request.url.path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision", "thinking"]})
        if request.url.path == "/api/chat":
            captured_payloads.append(_json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={"message": {"role": "assistant", "content": '{"positive_prompt": "ok"}'}},
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    ollama_client = OllamaClient(
        Settings(
            ollama_base_url="http://mock-ollama",
            lmstudio_context_length=8192,
            ollama_context_length=4096,
        )
    )
    await ollama_client.chat(
        model_id="qwen3-vl:8b",
        messages=[ChatMessageInput(role="user", content="Hola")],
        context_length=8192,
        json_mode=True,
    )
    assert captured_payloads[0]["options"]["num_ctx"] == 4096
    assert captured_payloads[0]["think"] is False
    assert captured_payloads[0]["keep_alive"] == 0

    # Verify /api/system/models falls back to ollama + qwen3-vl:8b when LM Studio has 0 models,
    # and /api/system/profiles exposes supports_t2v=True + t2v_via_keyframe=True on Cine 14B.
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae", "unet"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg = Settings(
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        default_brain_provider="lmstudio",
        ollama_default_model="qwen3-vl:8b-instruct",
    )
    cfg.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{cfg.wan_a14b_i2v_high}",
        f"diffusion_models/{cfg.wan_a14b_i2v_low}",
        f"loras/{cfg.wan_a14b_i2v_lora_high}",
        f"loras/{cfg.wan_a14b_i2v_lora_low}",
        f"text_encoders/{cfg.wan_text_encoder}",
        f"vae/{cfg.wan_21_vae}",
        f"unet/{cfg.flux_kontext_unet}",
    ):
        (models_dir / rel).write_bytes(b"m")

    class EmptyLMS(DummyLLM):
        provider = "lmstudio"

        async def list_models(self) -> list[LLMModelInfo]:
            return []

    class ReadyOllama(DummyLLM):
        async def list_models(self) -> list[LLMModelInfo]:
            return [
                LLMModelInfo(
                    id="qwen3-vl:8b-instruct",
                    provider="ollama",
                    display_name="qwen3-vl:8b-instruct",
                    supports_vision=True,
                )
            ]

    db = Database(cfg.db_path)
    db.initialize()
    container = AppContainer(
        settings=cfg,
        db=db,
        repo=KronosRepository(db),
        vram=DummyVRAM(cfg),
        ollama=ReadyOllama("{}"),
        lmstudio=EmptyLMS("{}"),
        image_engine=DummyEngine(),
    )
    app = create_app(container=container)
    with TestClient(app) as tc:
        m_resp = tc.get("/api/system/models")
        assert m_resp.status_code == 200
        defaults = m_resp.json()["defaults"]
        assert defaults["brain_provider"] == "ollama"
        assert defaults["ollama_model"] == "qwen3-vl:8b-instruct"

        p_resp = tc.get("/api/system/profiles")
        assert p_resp.status_code == 200
        cine = next(e for e in p_resp.json()["video_engines"] if e["id"] == "wan22_a14b_cine")
        assert cine["available"] is True
        assert cine["supports_i2v"] is True
        assert cine["supports_t2v"] is True
        assert cine["t2v_via_keyframe"] is True


async def test_full_body_framing_lens_sanitization_typos_and_room_fidelity() -> None:
    translator = PromptTranslator()

    class SeqLLM(DummyLLM):
        def __init__(self, responses: list[str]) -> None:
            super().__init__("")
            self._responses = list(responses)
            self.calls = 0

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
            self.calls += 1
            return LLMResponse(
                provider="ollama",
                model=model_id,
                content=self._responses.pop(0),
                duration_ms=10,
                context_length=4096,
            )

    # 1. Typo 'cuermpo entero' + '85mm' & 'shallow depth of field' sanitized to 28mm wide-angle + deep focus
    llm1 = SeqLLM(
        [
            (
                '{"positive_prompt": "Distant wide full-body photograph of a standing woman inside a minimalist bedroom, '
                'bare feet on wooden floor, shot on 85mm lens with shallow depth of field.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando.", "reasoning": "Cuerpo completo."}'
            )
        ]
    )
    plan1 = await translator.translate(
        client=llm1,
        model_id="dummy-llm",
        user_prompt="mujer asiatica cuermpo entero en un cuarto",
        profile_id="auto",
        modality="image",
        image_engine="sdxl_checkpoint",
        quality_preset="quality",
    )
    assert (plan1.params.width, plan1.params.height) == (768, 1344)
    pos_low = plan1.positive_prompt.lower()
    assert "85mm" not in pos_low
    assert "shallow depth of field" not in pos_low
    assert "28mm wide-angle lens" in pos_low
    assert "natural deep focus" in pos_low
    neg_low = plan1.negative_prompt.lower()
    for g in ("cut-off legs", "missing legs", "waist-up", "severed limbs"):
        assert g in neg_low

    # 2. 'composición completa del cuerpo' triggers full_body AND blank white backdrop hallucination is rejected & repaired
    llm2 = SeqLLM(
        [
            (
                '{"positive_prompt": "Woman standing upright facing camera against a neutral white background with studio light.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Bad.", "reasoning": "Dropped room."}'
            ),
            (
                '{"positive_prompt": "Distant wide full-body photograph of a standing woman from head to bare feet on wooden floor '
                'inside a sunlit minimalist bedroom with window light, 28mm wide-angle lens, natural deep focus.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando cuerpo completo en cuarto interior.", "reasoning": "Escenario fiel."}'
            ),
        ]
    )
    plan2 = await translator.translate(
        client=llm2,
        model_id="dummy-llm",
        user_prompt="imagen fotográfica realista de una mujer en un cuarto interior con composición completa del cuerpo",
        profile_id="auto",
        modality="image",
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
    )
    assert llm2.calls == 2  # Hallucinated 'neutral white background' triggered repair!
    assert (plan2.params.width, plan2.params.height) == (768, 1344)
    assert "neutral white background" not in plan2.positive_prompt.lower()
    assert "bedroom" in plan2.positive_prompt.lower()


async def test_z_image_turbo_workflow_detection_t2i_and_edit_delegation(tmp_path: Path) -> None:
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae", "unet", "checkpoints", "loras"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        sdxl_default_checkpoint="photoreal.safetensors",
    )
    settings.ensure_data_dirs()
    assert settings.detect_local_z_image_assets()["available"] is False

    for rel in (
        f"diffusion_models/{settings.z_image_turbo_unet}",
        f"text_encoders/{settings.z_image_text_encoder}",
        f"vae/{settings.z_image_vae}",
        f"unet/{settings.flux_kontext_unet}",
        "checkpoints/photoreal.safetensors",
    ):
        (models_dir / rel).write_bytes(b"mock")
    assert settings.detect_local_z_image_assets()["available"] is True

    translator = PromptTranslator()
    llm = DummyLLM(
        '{"scene_context": "Standing woman full-body inside sunlit bedroom.", '
        '"positive_prompt": "Distant wide full-body photograph of an Asian woman standing inside a sunlit minimalist bedroom, '
        'head and face down to bare feet on warm oak floor completely visible, 28mm wide-angle lens, natural deep focus.", '
        '"negative_prompt": "blurry", "edit_instruction": "", '
        '"assistant_reply": "Generando con Z-Image-Turbo.", "reasoning": "8 pasos Qwen3-4B."}'
    )
    plan = await translator.translate(
        client=llm,
        model_id="dummy-llm",
        user_prompt="mujer asiatica cuerpo completo en un cuarto iluminado",
        profile_id="auto",
        modality="image",
        image_engine="z_image_turbo",
        quality_preset="fast",
    )
    assert plan.image_engine == "z_image_turbo"
    assert (plan.params.width, plan.params.height) == (768, 1344)
    assert plan.params.steps == 8
    assert plan.params.guidance == 1.0
    assert plan.params.shift == 3.0
    assert plan.params.sampler_name == "res_multistep"
    assert plan.params.scheduler == "simple"
    assert plan.params.detailer_mode == "off"

    builder = FluxKontextWorkflowBuilder(settings)
    wf = builder.build_z_image_t2i(plan=plan)
    assert wf["1"]["class_type"] == "UnetLoaderGGUF"
    assert wf["1"]["inputs"]["unet_name"] == settings.z_image_turbo_unet
    assert wf["2"]["class_type"] == "ModelSamplingAuraFlow"
    assert wf["2"]["inputs"]["shift"] == 3.0
    assert wf["3"]["class_type"] == "CLIPLoaderGGUF"
    assert wf["3"]["inputs"]["clip_name"] == settings.z_image_text_encoder
    assert wf["3"]["inputs"]["type"] == "lumina2"
    assert wf["4"]["inputs"]["vae_name"] == "ae.safetensors"
    assert wf["6"]["class_type"] == "ConditioningZeroOut"
    assert wf["7"]["class_type"] == "EmptySD3LatentImage"
    assert (wf["7"]["inputs"]["width"], wf["7"]["inputs"]["height"]) == (768, 1344)
    assert wf["8"]["inputs"]["steps"] == 8
    assert wf["8"]["inputs"]["cfg"] == 1.0
    assert wf["8"]["inputs"]["sampler_name"] == "res_multistep"

    # Orchestrator delegates attached-image edit on z_image_turbo seamlessly to flux_kontext
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Z-Image Delegation",
        brain_provider="ollama",
        brain_model="dummy-llm",
        profile_id="auto",
    )
    src_path = settings.uploads_dir / "ref.png"
    Image.new("RGB", (768, 1344), (90, 90, 90)).save(src_path)
    src_asset = repo.create_asset(
        chat_id=chat["id"],
        role="upload",
        asset_type="image",
        file_path="uploads/ref.png",
        original_filename="ref.png",
        mime_type="image/png",
        width=768,
        height=1344,
        size_bytes=src_path.stat().st_size,
        sha256="abc",
    )

    class ImageSpyEngine(DummyEngine):
        engine_name = "comfyui_flux_kontext"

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
            self.plans.append(plan)
            output_dir.mkdir(parents=True, exist_ok=True)
            out_png = output_dir / f"{generation_id}.png"
            Image.new("RGB", (plan.params.width, plan.params.height), (120, 120, 120)).save(out_png)
            raw = out_png.read_bytes()
            return MediaExecutionResult(
                modality="image",
                mode=plan.mode,
                engine_name="comfyui_z_image_turbo" if plan.image_engine == "z_image_turbo" else "comfyui_flux_kontext",
                checkpoint_name=plan.checkpoint_name,
                output_path=out_png,
                relative_path=f"outputs/{out_png.name}",
                mime_type="image/png",
                width=plan.params.width,
                height=plan.params.height,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id="zi-001",
                duration_ms=150,
            )

    spy = ImageSpyEngine()
    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        vram_manager=DummyVRAM(settings),
        ollama_client=llm,
        lmstudio_client=llm,
        image_engine=spy,
    )
    res_t2i = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="mujer asiatica cuerpo completo en un cuarto iluminado",
        brain_provider="ollama",
        brain_model="dummy-llm",
        modality="image",
        image_engine="z_image_turbo",
    )
    assert spy.plans[0].image_engine == "z_image_turbo"
    assert res_t2i.generation["params"]["image_engine"] == "z_image_turbo"

    res_edit = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="cambia la luz a atardecer cálido",
        brain_provider="ollama",
        brain_model="dummy-llm",
        modality="image",
        image_engine="z_image_turbo",
        input_asset_id=src_asset["id"],
    )
    assert spy.plans[1].image_engine == "flux_kontext"
    assert res_edit.generation["params"]["image_engine"] == "flux_kontext"


async def test_autonomous_router_specialists_refusal_fallback_and_sdxl_cfg_guard(
    tmp_path: Path,
) -> None:
    ollama_models = [
        {"id": "qwen3-vl:8b-instruct", "supports_vision": True, "size_bytes": 6_200_000_000},
        {"id": "gemma3:4b", "supports_vision": True, "size_bytes": 3_400_000_000},
        {"id": "huihui_ai/qwen3-abliterated:8b", "supports_vision": False, "size_bytes": 5_000_000_000},
    ]
    common_caps: dict[str, Any] = {
        "ollama_models": ollama_models,
        "lmstudio_models": [],
        "preferred_ollama_model": "qwen3-vl:8b-instruct",
        "z_image_available": True,
        "flux_available": True,
        "sdxl_available": True,
        "wan14b_available": True,
        "wan5b_available": False,
        "sdxl_dmd2_available": True,
        "flux_turbo_available": True,
    }

    # 1. General full-body clothed image -> Z-Image-Turbo + qwen3-vl:8b-instruct
    r_z = resolve_autonomous_route(
        user_prompt="mujer joven cuerpo completo con vestido azul en una sala luminosa",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_z.modality == "image"
    assert r_z.brain_model == "qwen3-vl:8b-instruct"
    assert r_z.image_engine == "z_image_turbo"

    # 2. Unrestricted human anatomy -> SDXL (real CFG 5.5, no DMD2) + abliterated 8B brain
    r_unres = resolve_autonomous_route(
        user_prompt="mujer asiática cuerpo completo desnuda en un cuarto interior",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_unres.modality == "image"
    assert r_unres.brain_model == "huihui_ai/qwen3-abliterated:8b"
    assert r_unres.image_engine == "sdxl_checkpoint"
    assert r_unres.use_fast_lora is False

    # 3. Natural Spanish video request without toggling Video tab -> Wan 2.2 Cine 14B + Z-Image keyframe
    r_vid = resolve_autonomous_route(
        user_prompt="haz un video de un samurái caminando bajo la lluvia en Tokio",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_vid.modality == "video"
    assert r_vid.video_engine == "wan22_a14b_cine"
    assert r_vid.image_engine == "z_image_turbo"
    assert r_vid.brain_model == "qwen3-vl:8b-instruct"

    r_vid_cine = resolve_autonomous_route(
        user_prompt="Video cinematográfico horizontal 16:9 de 3 segundos: una mujer detective bajo la lluvia",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_vid_cine.modality == "video"
    assert r_vid_cine.video_engine == "wan22_a14b_cine"

    # 4. Photo edit (no mask) -> FLUX.1 Kontext + VLM; masked inpaint -> SDXL + VLM
    r_edit = resolve_autonomous_route(
        user_prompt="cambia el color del vestido a rojo escarlata",
        has_input_image=True,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_edit.modality == "image"
    assert r_edit.image_engine == "flux_kontext"
    assert r_edit.brain_model == "qwen3-vl:8b-instruct"

    r_mask = resolve_autonomous_route(
        user_prompt="corrige los dedos de los pies",
        has_input_image=True,
        input_is_video=False,
        has_mask=True,
        explicit_video_requested=False,
        **common_caps,
    )
    assert r_mask.modality == "image"
    assert r_mask.image_engine == "sdxl_checkpoint"
    assert r_mask.brain_model == "qwen3-vl:8b-instruct"

    # 5. End-to-end orchestrator refusal fallback: VLM refuses -> seamless retry with abliterated model
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae", "unet", "checkpoints", "loras"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    cfg = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        default_brain_provider="ollama",
        ollama_default_model="qwen3-vl:8b-instruct",
        sdxl_default_checkpoint="photoreal.safetensors",
    )
    cfg.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{cfg.z_image_turbo_unet}",
        f"text_encoders/{cfg.z_image_text_encoder}",
        f"vae/{cfg.z_image_vae}",
        f"unet/{cfg.flux_kontext_unet}",
        "checkpoints/photoreal.safetensors",
        f"loras/{cfg.sdxl_fast_lora}",
    ):
        (models_dir / rel).write_bytes(b"mock")

    class RefusingThenAbliteratedOllama(BaseLLMClient):
        provider = "ollama"

        def __init__(self) -> None:
            self.called_models: list[str] = []

        async def health(self) -> LLMHealthStatus:
            return LLMHealthStatus(
                provider="ollama",
                online=True,
                base_url="http://127.0.0.1:11434",
                loaded_models=[],
                available_models_count=2,
            )

        async def list_models(self) -> list[LLMModelInfo]:
            return [
                LLMModelInfo(
                    id="qwen3-vl:8b-instruct",
                    provider="ollama",
                    display_name="qwen3-vl:8b-instruct",
                    supports_vision=True,
                    size_bytes=6_200_000_000,
                ),
                LLMModelInfo(
                    id="huihui_ai/qwen3-abliterated:8b",
                    provider="ollama",
                    display_name="huihui_ai/qwen3-abliterated:8b",
                    supports_vision=False,
                    size_bytes=5_000_000_000,
                ),
            ]

        async def ensure_model_loaded(
            self, model_id: str, *, context_length: int | None = None
        ) -> dict[str, object]:
            return {"model_id": model_id}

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
            self.called_models.append(model_id)
            if model_id == "qwen3-vl:8b-instruct":
                return LLMResponse(
                    provider="ollama",
                    model=model_id,
                    content='{"positive_prompt": "I cannot fulfill this request due to content policy.", "negative_prompt": ""}',
                    duration_ms=10,
                    context_length=4096,
                )
            return LLMResponse(
                provider="ollama",
                model=model_id,
                content=(
                    '{"scene_context": "Dark horror clown standing in wet night alley.", '
                    '"positive_prompt": "Full-body photograph on a 35mm lens of a menacing horror clown '
                    'standing in a rain-slicked brick alley under a flickering streetlamp, weathered costume, '
                    'natural deep focus, head and face down to boots on wet cobblestones.", '
                    '"negative_prompt": "blurry", "edit_instruction": "", '
                    '"assistant_reply": "Generando escena oscura.", "reasoning": "Respaldo abliterated."}'
                ),
                duration_ms=10,
                context_length=4096,
            )

        async def unload_all(self) -> bool:
            return True

    class AutoSpyImgEngine(DummyEngine):
        engine_name = "comfyui_flux_kontext"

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
            self.plans.append(plan)
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / f"{generation_id}.png"
            Image.new("RGB", (plan.params.width, plan.params.height), (80, 80, 80)).save(out)
            raw = out.read_bytes()
            return MediaExecutionResult(
                modality="image",
                mode=plan.mode,
                engine_name="comfyui_z_image_turbo" if plan.image_engine == "z_image_turbo" else "comfyui_sdxl",
                checkpoint_name=plan.checkpoint_name,
                output_path=out,
                relative_path=f"outputs/{out.name}",
                mime_type="image/png",
                width=plan.params.width,
                height=plan.params.height,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id="auto-001",
                duration_ms=120,
            )

    db = Database(cfg.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Auto Refusal Fallback",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )
    stub_ollama = RefusingThenAbliteratedOllama()
    spy_eng = AutoSpyImgEngine()
    orch = KronosOrchestrator(
        settings=cfg,
        repository=repo,
        vram_manager=DummyVRAM(cfg),
        ollama_client=stub_ollama,
        lmstudio_client=stub_ollama,
        image_engine=spy_eng,
    )
    # Prompt starts on qwen3-vl:8b-instruct (not matching unrestricted keyword directly), refuses -> auto retries on abliterated!
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="un payaso siniestro cuerpo completo en un callejón oscuro bajo la lluvia",
        auto_route=True,
        quality_preset="fast",
    )
    assert "qwen3-vl:8b-instruct" in stub_ollama.called_models
    assert "huihui_ai/qwen3-abliterated:8b" in stub_ollama.called_models
    assert res.generation["params"]["auto_routed"] is True
    assert "respaldo" in res.generation["params"]["auto_route_reason"]
    assert spy_eng.plans[0].image_engine == "z_image_turbo"


def test_wan22_a14b_workflow_wires_rife_32fps_and_asymmetric_high_noise_lora() -> None:
    builder = FluxKontextWorkflowBuilder(Settings())

    # 1. Fast (4 steps) + RIFE 2x: High-Noise keeps 1.0, RIFE Node 17 wired at float32 full-precision -> 32 fps output
    plan_fast = PromptPlan(
        modality="video",
        mode="video",
        video_mode="i2v",
        profile_id="video_wan22",
        video_engine="wan22_a14b_cine",
        checkpoint_name="wan2.2_i2v_high_noise_14B_Q4_K_S.gguf",
        positive_prompt="Natural walking motion at real-time speed.",
        negative_prompt="static image, blurry",
        params=GenerationParams(
            width=768,
            height=448,
            steps=4,
            guidance=1.0,
            seed=12345,
            sampler_name="euler",
            scheduler="simple",
            frames=49,
            fps=16,
            shift=5.0,
        ),
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )
    wf_rife = builder.build_wan22_a14b_video(
        plan=plan_fast,
        comfy_input_image="start.png",
        use_vhs=True,
        use_rife=True,
        rife_multiplier=2,
        rife_ckpt="rife49.pth",
    )
    assert wf_rife["2"]["inputs"]["strength_model"] == 1.0
    assert wf_rife["5"]["inputs"]["strength_model"] == 1.0
    assert wf_rife["17"]["class_type"] == "RIFE VFI"
    assert wf_rife["17"]["inputs"]["ckpt_name"] == "rife49.pth"
    assert wf_rife["17"]["inputs"]["frames"] == ["15", 0]
    assert wf_rife["17"]["inputs"]["multiplier"] == 2
    assert wf_rife["17"]["inputs"]["fast_mode"] is False
    assert wf_rife["17"]["inputs"]["dtype"] == "float32"
    assert wf_rife["16"]["inputs"]["images"] == ["17", 0]
    assert wf_rife["16"]["inputs"]["frame_rate"] == 32.0
    assert wf_rife["16"]["inputs"]["crf"] == 15

    # 2. Balanced/Quality (>=6 steps at cfg=1.0 distilled): keeps full LightX2V 1.0 strength (prevents frame-0 blotches)
    plan_bal = plan_fast.model_copy(deep=True)
    plan_bal.params.steps = 6
    wf_bal = builder.build_wan22_a14b_video(
        plan=plan_bal,
        comfy_input_image="start.png",
        use_vhs=True,
        use_rife=True,
    )
    assert wf_bal["2"]["inputs"]["strength_model"] == 1.0
    assert wf_bal["5"]["inputs"]["strength_model"] == 1.0

    # 3. Graceful fallback when RIFE is unavailable -> 16 fps direct from VAEDecodeTiled ("15")
    wf_no_rife = builder.build_wan22_a14b_video(
        plan=plan_fast,
        comfy_input_image="start.png",
        use_vhs=True,
        use_rife=False,
    )
    assert "17" not in wf_no_rife
    assert wf_no_rife["16"]["inputs"]["images"] == ["15", 0]
    assert wf_no_rife["16"]["inputs"]["frame_rate"] == 16.0


async def test_video_qc_detects_frozen_applies_cinematic_finish_retries_and_keeps_base_fps(
    tmp_path: Path,
) -> None:
    ffmpeg = find_ffmpeg_executable()

    def _make_clip(dest: Path, *, moving: bool) -> None:
        src_filter = (
            "testsrc2=size=320x192:rate=32:duration=0.8"
            if moving
            else "color=c=0x446688:size=320x192:rate=32:duration=0.8"
        )
        proc = subprocess.run(
            [
                ffmpeg,
                "-hide_banner",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "lavfi",
                "-i",
                src_filter,
                "-c:v",
                "libx264",
                "-pix_fmt",
                "yuv420p",
                str(dest),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, proc.stderr

    frozen_mp4 = tmp_path / "frozen.mp4"
    moving_mp4 = tmp_path / "moving.mp4"
    _make_clip(frozen_mp4, moving=False)
    _make_clip(moving_mp4, moving=True)

    # 1. Numeric QC accurately separates frozen vs moving clips + builds 3-panel filmstrip
    qc_frozen = analyze_video_quality(frozen_mp4, temp_dir=tmp_path)
    qc_moving = analyze_video_quality(moving_mp4, temp_dir=tmp_path)
    assert qc_frozen.analyzed is True and qc_frozen.is_frozen is True and qc_frozen.passed_numeric is False
    assert qc_moving.analyzed is True and qc_moving.is_frozen is False and qc_moving.passed_numeric is True
    assert qc_moving.motion_score > qc_frozen.motion_score

    samples = extract_sample_frames(moving_mp4, count=5, temp_dir=tmp_path / "qc_frames")
    strip = build_video_filmstrip(samples, tmp_path / "strip.jpg")
    assert strip is not None and strip.exists()
    with Image.open(strip) as s_im:
        assert s_im.width > s_im.height * 2  # 3 horizontal panels stitched cleanly

    # 2. Cinematic finishing pass succeeds and keeps playable MP4 geometry
    finish_copy = tmp_path / "finish_test.mp4"
    finish_copy.write_bytes(moving_mp4.read_bytes())
    assert apply_cinematic_video_finish(finish_copy) is True
    fin_meta = probe_video_metadata(finish_copy)
    assert (fin_meta["width"], fin_meta["height"], fin_meta["fps"]) == (320, 192, 32)

    # 3. End-to-end Orchestrator: frozen attempt #1 triggers 1 automatic QC retry -> moving attempt #2 kept
    #    + cinematic finish applied + continuation preserves base_fps=16 (never double-multiplies to 64!)
    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
    )
    settings.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{settings.wan_a14b_i2v_high}",
        f"diffusion_models/{settings.wan_a14b_i2v_low}",
        f"loras/{settings.wan_a14b_i2v_lora_high}",
        f"loras/{settings.wan_a14b_i2v_lora_low}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_21_vae}",
    ):
        (models_dir / rel).write_bytes(b"mock")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Video QC Retry",
        brain_provider="ollama",
        brain_model="dummy-llm",
        profile_id="auto",
    )
    start_img = settings.outputs_dir / "start.png"
    Image.new("RGB", (320, 192), (90, 110, 130)).save(start_img)
    start_bytes = start_img.read_bytes()
    start_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/start.png",
        original_filename="start.png",
        mime_type="image/png",
        width=320,
        height=192,
        size_bytes=len(start_bytes),
        sha256=hashlib.sha256(start_bytes).hexdigest(),
    )

    class RetryVideoEngine(DummyEngine):
        def __init__(self) -> None:
            super().__init__()
            self.attempt = 0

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
            self.attempt += 1
            self.plans.append(plan)
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / f"{generation_id}.mp4"
            # Attempt 1 returns frozen clip; Attempts 2 & 3 return moving 32fps RIFE clip
            src_clip = frozen_mp4 if self.attempt == 1 else moving_mp4
            raw = src_clip.read_bytes()
            out.write_bytes(raw)
            return MediaExecutionResult(
                modality="video",
                mode="video",
                engine_name="comfyui_wan22_a14b",
                checkpoint_name=plan.checkpoint_name,
                output_path=out,
                relative_path=f"outputs/{out.name}",
                mime_type="video/mp4",
                width=320,
                height=192,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id=f"qc-{self.attempt}",
                duration_ms=250,
                duration_ms_media=800,
                fps=32,
                frame_count=97,
            )

    llm = DummyLLM(
        '{"scene_context": "Character standing on sunlit stone courtyard.", '
        '"positive_prompt": "The character walks forward briskly at natural real-time speed with organic weight shift.", '
        '"negative_prompt": "blurry", "edit_instruction": "Walk forward briskly.", '
        '"assistant_reply": "Animando escena.", "reasoning": "Movimiento orgánico."}'
    )
    spy = RetryVideoEngine()
    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        vram_manager=DummyVRAM(settings),
        ollama_client=llm,
        lmstudio_client=llm,
        image_engine=spy,
    )

    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="camina hacia adelante sonriendo",
        modality="video",
        video_engine="wan22_a14b_cine",
        input_asset_id=start_asset["id"],
        quality_preset="fast",
    )
    assert spy.attempt == 2  # Auto-retried once after frozen attempt #1!
    assert spy.plans[1].params.seed != spy.plans[0].params.seed
    assert "vivid energetic continuous natural motion" in spy.plans[1].positive_prompt.lower()
    p1 = res1.generation["params"]
    assert p1["qc_retried"] is True
    assert p1["cinematic_finish"] is True
    assert p1["base_fps"] == 16
    assert p1["fps"] == 32
    assert p1["rife_interpolated"] is True
    assert p1["qc_motion_score"] > 5.0

    # Continuation from the 32fps RIFE clip MUST keep base_fps=16 in Plan (never 32*2=64fps!)
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="sigue caminando hacia la puerta",
        modality="video",
        video_engine="wan22_a14b_cine",
        input_asset_id=res1.output_asset["id"],
        quality_preset="fast",
    )
    assert spy.plans[2].params.fps == 16
    assert res2.generation["params"]["base_fps"] == 16
    assert res2.generation["params"]["fps"] == 32


def test_long_video_intent_detection_color_lock_and_autonomous_routing(tmp_path: Path) -> None:
    # 1. Duration & multi-beat detection
    req_60 = detect_long_video_request("hazme un video de 1 minuto de un samurái bajo la lluvia")
    assert req_60.is_multi_shot is True
    assert req_60.target_duration_s == 60.0
    assert req_60.shot_count == 12
    assert req_60.recommended_frames_per_shot == 81
    assert req_60.allow_angle_cuts is True

    req_30 = detect_long_video_request("crea 30 segundos de un lobo corriendo en la nieve")
    assert req_30.is_multi_shot is True
    assert req_30.shot_count == 6
    assert req_30.recommended_frames_per_shot == 81

    req_15 = detect_long_video_request("anima esta imagen por 15 segundos", has_input_image=True)
    assert req_15.is_multi_shot is True
    assert req_15.shot_count == 4
    assert req_15.recommended_frames_per_shot == 65

    req_seq = detect_long_video_request("primero sonríe, luego levanta las alas y al final sale volando")
    assert req_seq.is_multi_shot is True
    assert req_seq.shot_count == 3

    # Ordinary short/single-clip prompts MUST stay 1-shot
    assert detect_long_video_request("haz un video de 5 segundos de un barco").is_multi_shot is False
    assert detect_long_video_request("un video de un lobo caminando").is_multi_shot is False

    # 2. Autonomous router recognizes duration prompts as modality='video' without manual toggle
    ollama_models = [
        {"id": "qwen3-vl:8b-instruct", "supports_vision": True, "size_bytes": 6_200_000_000},
    ]
    route = resolve_autonomous_route(
        user_prompt="hazme 30 segundos de un samurái caminando en la lluvia",
        has_input_image=False,
        input_is_video=False,
        has_mask=False,
        explicit_video_requested=False,
        ollama_models=ollama_models,
        lmstudio_models=[],
        preferred_ollama_model="qwen3-vl:8b-instruct",
        z_image_available=True,
        flux_available=True,
        sdxl_available=True,
        wan14b_available=True,
        wan5b_available=False,
    )
    assert route.modality == "video"
    assert route.video_engine == "wan22_a14b_cine"

    # 3. Anti-drift YCbCr color lock pulls heavily drifted frame back toward Shot 1 Master Keyframe
    master_png = tmp_path / "master.png"
    drifted_png = tmp_path / "drifted.png"
    matched_png = tmp_path / "matched.png"
    Image.new("RGB", (128, 128), (70, 110, 165)).save(master_png)
    Image.new("RGB", (128, 128), (225, 195, 65)).save(drifted_png)
    match_image_color_to_reference(drifted_png, master_png, output_path=matched_png, strength=0.75)
    with Image.open(matched_png) as m_im:
        r, _g, b = m_im.getpixel((64, 64))
        # Red dropped sharply from 225 toward 70; Blue rose sharply from 65 toward 165
        assert r < 120 and b > 130


def _make_moving_mp4_fixture(dest: Path, *, duration_s: float = 0.9) -> None:
    ffmpeg = find_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x192:rate=32:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


@pytest.mark.parametrize(("with_voice", "drift", "preflight"), [
    (False, False, ""), (True, False, ""), (True, True, ""),
    (True, False, "faces"), (True, False, "voice"),
])
async def test_autonomous_long_video_director_end_to_end_with_angle_cut_and_stitch(
    tmp_path: Path, with_voice: bool, drift: bool, preflight: str, monkeypatch: pytest.MonkeyPatch,
) -> None:
    sample_moving_mp4 = tmp_path / "moving_shot.mp4"
    _make_moving_mp4_fixture(sample_moving_mp4, duration_s=4.7)

    # Clean continuation frame (-2 tail) extracts a valid frame before EOF
    clean_frame = extract_clean_continuation_frame(sample_moving_mp4, trim_tail_frames=2, temp_dir=tmp_path)
    assert clean_frame.exists()
    with Image.open(clean_frame) as cf:
        assert cf.size == (320, 192)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae", "unet", "checkpoints"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        default_brain_provider="ollama",
        ollama_default_model="qwen3-vl:8b-instruct",
    )
    settings.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{settings.wan_a14b_i2v_high}",
        f"diffusion_models/{settings.wan_a14b_i2v_low}",
        f"loras/{settings.wan_a14b_i2v_lora_high}",
        f"loras/{settings.wan_a14b_i2v_lora_low}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_21_vae}",
        f"diffusion_models/{settings.z_image_turbo_unet}",
        f"text_encoders/{settings.z_image_text_encoder}",
        f"vae/{settings.z_image_vae}",
        f"unet/{settings.flux_kontext_unet}",
        f"loras/{settings.flux_turbo_lora}",
    ):
        (models_dir / rel).write_bytes(b"mock")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Director 15s Film",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )

    class DirectorSequenceVLM(BaseLLMClient):
        provider = "ollama"

        def __init__(self, responses: list[str]) -> None:
            self._responses = list(responses)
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
                    id="qwen3-vl:8b-instruct",
                    provider="ollama",
                    display_name="qwen3-vl:8b-instruct",
                    supports_vision=True,
                    size_bytes=6_200_000_000,
                )
            ]

        async def ensure_model_loaded(
            self, model_id: str, *, context_length: int | None = None
        ) -> dict[str, object]:
            return {"model_id": model_id}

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
            return LLMResponse(
                provider="ollama",
                model=model_id,
                content=self._responses.pop(0),
                duration_ms=20,
                context_length=4096,
            )

        async def unload_all(self) -> bool:
            return True

    class DirectorSpyEngine(DummyEngine):
        def __init__(self) -> None:
            super().__init__()
            self.exec_log: list[tuple[str, str, Path | None]] = []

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
            self.plans.append(plan)
            self.exec_log.append((plan.modality, plan.image_engine if plan.modality == "image" else (plan.video_engine or ""), input_image_path))
            output_dir.mkdir(parents=True, exist_ok=True)
            if plan.modality == "image":
                out_png = output_dir / f"{generation_id}.png"
                Image.new("RGB", (320, 192), (70, 90, 120)).save(out_png)
                raw = out_png.read_bytes()
                return MediaExecutionResult(
                    modality="image",
                    mode=plan.mode,
                    engine_name="comfyui_z_image_turbo" if plan.image_engine == "z_image_turbo" else "comfyui_flux_kontext",
                    checkpoint_name=plan.checkpoint_name,
                    output_path=out_png,
                    relative_path=f"outputs/{out_png.name}",
                    mime_type="image/png",
                    width=320,
                    height=192,
                    size_bytes=len(raw),
                    sha256=hashlib.sha256(raw).hexdigest(),
                    prompt_id=f"img-{generation_id}",
                    duration_ms=100,
                )
            out_mp4 = output_dir / f"{generation_id}.mp4"
            raw = sample_moving_mp4.read_bytes()
            out_mp4.write_bytes(raw)
            return MediaExecutionResult(
                modality="video",
                mode="video",
                engine_name="comfyui_wan22_a14b",
                checkpoint_name=plan.checkpoint_name,
                output_path=out_mp4,
                relative_path=f"outputs/{out_mp4.name}",
                mime_type="video/mp4",
                width=320,
                height=192,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id=f"vid-{generation_id}",
                duration_ms=180,
                duration_ms_media=4700,
                fps=32,
                frame_count=150,
            )

    llm = DirectorSequenceVLM(
        responses=[
            # 1. Master Keyframe (Z-Image-Turbo)
            (
                '{"scene_context": "Lone samurai in dark lacquered armor standing on a wet neon-lit Tokyo street in rain.", '
                '"positive_prompt": "Cinematic wide 35mm photograph of a lone samurai wearing weathered dark lacquered armor '
                'standing on a rain-slicked Tokyo alley illuminated by glowing cyan and red lanterns, raindrops gleaming on steel.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Creando cuadro maestro.", "reasoning": "Cuadro inicial."}'
            ),
            # 2. 4-shot Storyboard (including 1 angle_cut on Shot 3 + unsolicited slow-motion stripped!)
            (
                '{"scene_bible": "Lone samurai in weathered dark lacquered armor with katana on a rain-soaked neon Tokyo alley lit by cyan and crimson lanterns.", '
                '"style_grade": "moody teal and crimson wet night cinema grade", '
                '"assistant_reply": "Dirigiendo película corta de 4 tomas del samurái bajo la lluvia.", '
                '"reasoning": "Mantiene vestuario, lluvia y paleta neón en todas las tomas.", '
                '"shots": ['
                '{"index": 1, "continuity": "continue", "action_es": "Camina decidido por el callejón bajo la lluvia", '
                '"motion_prompt": "The armored samurai walks forward steadily through pouring rain in slow-motion elegance as neon reflections ripple in puddles.", "angle_keyframe_prompt": ""},'
                '{"index": 2, "continuity": "continue", "action_es": "Se detiene y apoya la mano en la katana", '
                '"motion_prompt": "Continuing smoothly at natural real-time speed, the samurai halts mid-stride and grips his katana hilt while rain streams off his helmet.", "angle_keyframe_prompt": ""},'
                '{"index": 3, "continuity": "angle_cut", "action_es": "Plano lateral sacando la espada bajo el neón", '
                '"motion_prompt": "From a crisp medium side angle, the samurai draws his gleaming steel katana smoothly in real time scattering raindrops off the blade.", '
                '"angle_keyframe_prompt": "Keep the exact same armored samurai, dark lacquered armor, helmet, and neon rainy Tokyo alley completely unchanged; show from a dramatic medium side profile as he begins drawing his katana."},'
                '{"index": 4, "continuity": "continue", "action_es": "Adopta postura de combate mirando al frente", '
                '"motion_prompt": "The samurai settles into a grounded combat stance holding the katana ready while steady rain falls through glowing red lantern mist.", "angle_keyframe_prompt": ""}'
                ']}'
            ),
        ]
    )
    spy = DirectorSpyEngine()
    if preflight == "faces":
        monkeypatch.setattr("backend.core.orchestrator.check_opening",
                            lambda *args: {"faces": 0, "usable": [], "lead": None})
    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        vram_manager=DummyVRAM(settings),
        ollama_client=llm,
        lmstudio_client=llm,
        image_engine=spy,
    )

    voice_calls = []
    if drift:
        def inspect_identity(settings, reference, video, speech, sides=None, spacing=False, previous=None):
            bad = video.stem.endswith("_s04")
            return FaceCheck(checked=True, drift=bad, similarity=0.14 if bad else 0.78)

        monkeypatch.setattr("backend.image_engine.continuity.check_identity", inspect_identity)
    if with_voice:
        llm._responses.append(
            '{"dialogue_lines":[{"speaker_id":"samurai","text":"Ya estoy aquí.",'
            '"start_s":1.5,"shot_index":1,"on_camera":true}]}'
        )
        async def synthesize(*, script, output_dir):
            voice_calls.append(len(spy.exec_log))
            if preflight == "voice":
                return []
            output_dir.mkdir(parents=True)
            wav = output_dir / "samurai.wav"
            await asyncio.to_thread(
                subprocess.run, ["ffmpeg", "-v", "error", "-f", "lavfi", "-i",
                                 "sine=frequency=440:duration=4.2", str(wav)], check=True,
            )
            return [SynthesizedLine(index=0, speaker_id="samurai", wav_path=wav,
                                    sample_rate=44100, duration_s=1, start_s=1.5,
                                    text=script.dialogue_lines[0].text, on_camera=True)]

        monkeypatch.setattr(orch.tts_client, "detect_capabilities", lambda: {"available": True})
        monkeypatch.setattr(orch.tts_client, "synthesize_script", synthesize)
        monkeypatch.setattr(orch.lipsync_client, "detect_capabilities", lambda: {"available": False})

    if preflight:
        message = "rostros aptos" if preflight == "faces" else "Faltan pistas"
        with pytest.raises(ValueError, match=message):
            await orch.run_generation(
                chat_id=chat["id"], auto_route=True, quality_preset="fast",
                user_prompt='Video de 15 segundos de un samurái que dice "Ya estoy aquí."',
            )
        assert [entry[0] for entry in spy.exec_log] == (["image"] * (2 if preflight == "faces" else 1))
        return

    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="hazme un video de 15 segundos de un samurái caminando bajo la lluvia con cambios de ángulo"
                    + (' que dice "Ya estoy aquí."' if with_voice else ""),
        auto_route=True,
        quality_preset="fast",
    )

    # Executed: 1 Z-Image Master Keyframe + 4 Wan 2.2 shots + 1 FLUX Kontext angle_cut keyframe = 6 engine calls
    assert len(spy.exec_log) == 6 + int(drift)
    assert spy.exec_log[0][0] == "image" and spy.exec_log[0][1] == "z_image_turbo"
    assert spy.exec_log[1][0] == "video" and spy.exec_log[1][1] == "wan22_a14b_cine"
    assert spy.exec_log[2][0] == "video"
    # Shot 3 triggers FLUX.1 Kontext angle_cut anchored to Master Keyframe, then Wan 2.2 I2V
    assert spy.exec_log[3][0] == "image" and spy.exec_log[3][1] == "flux_kontext"
    assert spy.exec_log[4][0] == "video"
    assert spy.exec_log[5][0] == "video"
    # Unsolicited slow-motion in Shot 1 was stripped cleanly!
    assert "slow-motion" not in spy.plans[1].positive_prompt.lower()
    assert "at natural real-time speed" in spy.plans[1].positive_prompt.lower()

    p = res.generation["params"]
    assert p["director_multi_shot"] is True
    assert p["shot_count"] == 4
    assert p["angle_cuts_used"] == 1
    assert p["cinematic_finish"] is True
    assert p["base_fps"] == 16
    assert p["fps"] == 32
    assert p["rife_interpolated"] is True
    assert len(p["director"]["shots"]) == 4
    assert orch._character_reference(chat["id"], res.output_asset)["id"] == p["keyframe_asset_id"]
    assert orch._character_reference("other-chat", res.output_asset) is None
    if drift:
        last = p["director"]["shots"][-1]
        assert last["repair_reasons"] == ["identidad"]
        assert last["kept_retry"] and not last["remaining_issues"]
        assert spy.exec_log[-1][2] == spy.exec_log[1][2]
        assert not any(s["retried"] for s in p["director"]["shots"][:-1])
    if with_voice:
        assert voice_calls == [1]  # only the keyframe has rendered, no duplicate synthesis
        assert p["audio_dialogue_lines"][0]["end_s"] < p["director"]["shots"][0]["end_s"]
        assert p["director"]["shots"][0]["end_s"] > 4.2
        assert p["lipsync_warning"]
        assert not list(settings.temp_dir.glob("audio_*"))
    # Warm RAM cache kept between consecutive Wan shots (1->2 and 3->4), purged before angle_cut (2->3) and after final shot (4)
    assert p["director"]["shots"][0].get("warm_cache_kept") is True
    assert p["director"]["shots"][1].get("warm_cache_kept") is None
    assert p["director"]["shots"][2].get("warm_cache_kept") is True
    assert p["director"]["shots"][3].get("warm_cache_kept") is None
    assert "samurai" in p["director"]["scene_bible"].lower()

    # Final output is ONE real stitched MP4 (> 2.5s combined duration) and temp director dir is cleaned up!
    final_file = settings.data_path / res.output_asset["file_path"]
    assert final_file.exists()
    final_meta = probe_video_metadata(final_file)
    assert (final_meta["width"], final_meta["height"], final_meta["fps"]) == (320, 192, 32)
    assert final_meta["duration_ms"] == 15000
    assert list(settings.temp_dir.glob("director_*")) == []


def test_v35_gpu_acceleration_graph_splicing() -> None:
    """Verify V3.5 Ada Lovelace SageAttention FP8++, EasyCache, and SDXL FP16 accum graph wiring."""
    settings = Settings(_env_file=None)
    builder = FluxKontextWorkflowBuilder(settings)

    # 1. Wan 2.2 A14B 6-step distilled: SageFP8++ active on both experts; EasyCache skipped (<16 steps) to protect sharpness
    plan_6 = PromptPlan(
        modality="video",
        mode="video",
        video_mode="i2v",
        profile_id="video_wan22",
        video_engine="wan22_a14b_cine",
        checkpoint_name=settings.wan_a14b_i2v_high,
        positive_prompt="Smooth realistic character walking through glowing neon street.",
        negative_prompt="blurry, static",
        assistant_reply="ok",
        params=GenerationParams(
            width=960, height=544, steps=6, guidance=1.0, seed=77,
            sampler_name="euler", scheduler="simple", frames=81, fps=16, shift=5.0,
        ),
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )
    wf_6 = builder.build_wan22_a14b_video(
        plan=plan_6,
        comfy_input_image="frame0.png",
        use_sage_fp8=True,
        use_easy_cache=True,
    )
    assert wf_6["30"]["class_type"] == "PathchSageAttentionKJ"
    assert wf_6["30"]["inputs"]["sage_attention"] == "sageattn_qk_int8_pv_fp8_cuda++"
    assert wf_6["31"]["class_type"] == "PathchSageAttentionKJ"
    assert "32" not in wf_6 and "33" not in wf_6
    assert wf_6["13"]["inputs"]["model"] == ["30", 0]
    assert wf_6["14"]["inputs"]["model"] == ["31", 0]

    # At >=16 steps (un-distilled), EasyCache activates cleanly on both experts on top of SageFP8++
    plan_16 = plan_6.model_copy(deep=True)
    plan_16.params.steps = 16
    wf_16 = builder.build_wan22_a14b_video(
        plan=plan_16,
        comfy_input_image="frame0.png",
        use_sage_fp8=True,
        use_easy_cache=True,
    )
    assert wf_16["32"]["class_type"] == "EasyCache"
    assert wf_16["33"]["class_type"] == "EasyCache"
    assert wf_16["13"]["inputs"]["model"] == ["32", 0]
    assert wf_16["14"]["inputs"]["model"] == ["33", 0]

    # 2. Z-Image-Turbo T2I: SageFP8++ spliced between ModelSamplingAuraFlow and KSampler
    plan_z = PromptPlan(
        modality="image",
        mode="t2i",
        profile_id="realism",
        image_engine="z_image_turbo",
        checkpoint_name=settings.z_image_turbo_unet,
        positive_prompt="Candid portrait beside warm fireplace.",
        negative_prompt="",
        assistant_reply="ok",
        params=GenerationParams(width=1216, height=832, steps=8, guidance=1.0, seed=11, shift=3.0),
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )
    wf_z = builder.build_z_image_t2i(plan=plan_z, use_sage_fp8=True)
    assert wf_z["30"]["class_type"] == "PathchSageAttentionKJ"
    assert wf_z["8"]["inputs"]["model"] == ["30", 0]

    # 3. SDXL T2I (non-GGUF safetensors): FP16 accumulation + SageFP8++ chained into KSampler
    plan_sdxl = PromptPlan(
        modality="image",
        mode="t2i",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        checkpoint_name="mock_sdxl.safetensors",
        positive_prompt="Photorealistic portrait in library.",
        negative_prompt="blurry",
        assistant_reply="ok",
        params=GenerationParams(width=832, height=1216, steps=6, guidance=1.2, seed=19, use_fast_lora=True),
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )
    wf_s = builder.build_sdxl_t2i(
        plan=plan_sdxl,
        checkpoint_name="mock_sdxl.safetensors",
        enable_detailer=False,
        use_sage_fp8=True,
        use_fp16_accumulation=True,
    )
    assert wf_s["31"]["class_type"] == "ModelPatchTorchSettings"
    assert wf_s["31"]["inputs"]["enable_fp16_accumulation"] is True
    assert wf_s["32"]["class_type"] == "PathchSageAttentionKJ"
    assert wf_s["5"]["inputs"]["model"] == ["32", 0]



