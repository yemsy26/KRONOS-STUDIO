"""Phase 7 unit & API tests: Wan 2.2 A14B Cine (LightX2V 4p), Fast Image LoRAs, and FFmpeg Clip Stitcher."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from fastapi.testclient import TestClient
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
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
    find_ffmpeg_executable,
    probe_video_metadata,
    stitch_video_clips,
)
from backend.llm import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
    PromptTranslator,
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
    assert [p.steps for p in cine_presets] == [4, 6, 8]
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
