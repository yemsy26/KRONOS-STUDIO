"""Phase 3 unit tests: FLUX.1 Kontext workflow builder and full orchestrator lifecycle."""

from __future__ import annotations

import hashlib
import io
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator, is_followup_refinement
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
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    WorkflowValidationError,
)
from backend.llm import (
    BaseLLMClient,
    ChatMessageInput,
    GenerationParams,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)


class StubLLM(BaseLLMClient):
    provider = "lmstudio"

    def __init__(self) -> None:
        self.received_messages: list[list[ChatMessageInput]] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="lmstudio", online=True, base_url="http://stub")

    async def list_models(self) -> list[LLMModelInfo]:
        return [
            LLMModelInfo(
                id="stub-vlm",
                provider="lmstudio",
                display_name="Stub VLM",
                supports_vision=True,
                is_loaded=True,
                loaded_context_length=8192,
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
        self.received_messages.append(messages)
        has_img = any(m.image_path is not None for m in messages)
        if has_img:
            body = (
                '{"positive_prompt": "Transform the photo into crisp modern anime illustration '
                'preserving face, pose, and lighting.", '
                '"negative_prompt": "blurry, deformed hands", '
                '"edit_instruction": "Convert portrait to anime preserving likeness.", '
                '"assistant_reply": "Transformando tu imagen a estilo anime con FLUX.1 Kontext.", '
                '"reasoning": "Observed reference portrait.", '
                '"width": 1024, "height": 1024, "steps": 16, "guidance": 2.5, "seed": 998877}'
            )
        else:
            body = (
                '{"positive_prompt": "Natural candid 85mm photograph of a red fox in an autumn forest.", '
                '"negative_prompt": "cgi, plastic, blurry", '
                '"edit_instruction": "", '
                '"assistant_reply": "Generando fotografía realista del zorro en bosque otoñal.", '
                '"reasoning": "Chosen 85mm natural lighting.", '
                '"width": 1024, "height": 1024, "steps": 16, "guidance": 2.5, "seed": 112233}'
            )
        return LLMResponse(
            provider="lmstudio",
            model=model_id,
            content=body,
            duration_ms=35,
            context_length=8192,
        )

    async def unload_all(self) -> bool:
        return True


class StubVRAMManager(VRAMManager):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls: list[str] = []

    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="Mock RTX 4060",
                vram_total_mb=8188,
                vram_used_mb=200,
                vram_free_mb=7988,
                gpu_util_pct=5,
            ),
            ram=RamTelemetry(
                ram_total_mb=32471,
                ram_used_mb=12000,
                ram_available_mb=20471,
                ram_percent=37.0,
            ),
        )

    async def prepare_for_llm(self, provider: Any) -> dict[str, Any]:
        self.calls.append(f"prepare_for_llm:{provider}")
        self.set_owner("llm")
        return {"owner": "llm", "snapshot": (await self.get_snapshot()).model_dump()}

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> dict[str, Any]:
        self.calls.append("prepare_for_comfyui")
        self.set_owner("comfyui")
        return {
            "owner": "comfyui",
            "thresholds_met": True,
            "snapshot": (await self.get_snapshot()).model_dump(),
        }

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        self.calls.append(f"release_comfyui:{'purge' if free_memory else 'keep_cache'}")
        snap = await self.get_snapshot()
        return MemoryReleaseResult(
            target="comfyui",
            released=True,
            duration_ms=5,
            before=snap,
            after=snap,
            details={"vram_freed_mb": 4200, "free_memory": free_memory},
        )


class StubImageEngine(BaseMediaEngine):
    def __init__(self, *, cancel_on_execute: bool = False) -> None:
        self.cancel_on_execute = cancel_on_execute
        self.interrupted = False
        self.last_plan: PromptPlan | None = None
        self.last_input_path: Path | None = None
        self.last_mask_path: Path | None = None

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(
            engine_name=self.engine_name,
            online=True,
            base_url="http://127.0.0.1:8188",
            version="0.46.0",
        )

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False, "already_running": True, "version": "0.46.0"}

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
        self.last_plan = plan
        self.last_input_path = input_image_path
        self.last_mask_path = mask_image_path
        if self.cancel_on_execute:
            raise MediaGenerationCancelledError("Interrupted during KSampler")

        if progress_callback:
            await progress_callback(
                PipelineProgressEvent(
                    generation_id=generation_id,
                    stage="comfy_execute",
                    status="running",
                    message="Muestreando paso 8/16 (50%)",
                    step=8,
                    total_steps=16,
                    progress_pct=50.0,
                )
            )

        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / f"{generation_id}.png"
        img = Image.new("RGB", (plan.params.width, plan.params.height), (64, 128, 192))
        img.save(dest, format="PNG")
        raw = dest.read_bytes()
        return MediaExecutionResult(
            modality="image",
            mode=plan.mode,
            engine_name=self.engine_name,
            checkpoint_name="flux1-kontext-dev-Q4_K_M.gguf",
            output_path=dest,
            relative_path=f"outputs/{dest.name}",
            mime_type="image/png",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            prompt_id="prompt-stub-001",
            duration_ms=120,
        )

    async def interrupt(self) -> bool:
        self.interrupted = True
        return True

    async def free_memory(self) -> bool:
        return True


def _sample_plan(mode: Any = "t2i") -> PromptPlan:
    return PromptPlan(
        mode=mode,
        profile_id="realism" if mode == "t2i" else "real_to_anime",
        positive_prompt="Detailed cinematic portrait under golden hour light.",
        negative_prompt="blurry, watermark",
        edit_instruction="Transform into anime." if mode == "edit" else "",
        assistant_reply="Generando imagen.",
        params=GenerationParams(width=832, height=1216, steps=18, guidance=2.5, seed=777),
        used_vision=(mode == "edit"),
        brain_provider="lmstudio",
        brain_model="stub-vlm",
    )


def test_workflow_builder_generates_valid_t2i_and_edit_graphs() -> None:
    builder = FluxKontextWorkflowBuilder(Settings())

    t2i_wf = builder.build_t2i(plan=_sample_plan("t2i"), filename_prefix="kronos_t2i_test")
    assert t2i_wf["1"]["class_type"] == "UnetLoaderGGUF"
    assert t2i_wf["1"]["inputs"]["unet_name"] == "flux1-kontext-dev-Q4_K_M.gguf"
    assert t2i_wf["11"]["class_type"] == "ModelSamplingFlux"
    assert t2i_wf["11"]["inputs"]["width"] == 832
    assert t2i_wf["11"]["inputs"]["height"] == 1216
    assert t2i_wf["2"]["inputs"]["type"] == "flux"
    assert t2i_wf["7"]["inputs"]["width"] == 832
    assert t2i_wf["7"]["inputs"]["height"] == 1216
    assert t2i_wf["8"]["inputs"]["model"] == ["11", 0]
    assert t2i_wf["8"]["inputs"]["cfg"] == 1.0
    assert t2i_wf["8"]["inputs"]["seed"] == 777
    assert t2i_wf["10"]["inputs"]["filename_prefix"] == "kronos_t2i_test"

    edit_wf = builder.build_edit(
        plan=_sample_plan("edit"),
        comfy_input_image="kronos_ref_abc.png",
        filename_prefix="kronos_edit_test",
    )
    assert edit_wf["14"]["class_type"] == "ModelSamplingFlux"
    assert edit_wf["4"]["class_type"] == "LoadImage"
    assert edit_wf["4"]["inputs"]["image"] == "kronos_ref_abc.png"
    assert edit_wf["5"]["class_type"] == "FluxKontextImageScale"
    assert edit_wf["9"]["class_type"] == "ReferenceLatent"
    assert edit_wf["11"]["inputs"]["model"] == ["14", 0]
    assert edit_wf["11"]["inputs"]["cfg"] == 1.0
    assert edit_wf["11"]["inputs"]["steps"] == 18

    with pytest.raises(WorkflowValidationError):
        builder.build_edit(plan=_sample_plan("edit"), comfy_input_image="   ")


def test_workflow_builder_generates_valid_sdxl_t2i_and_img2img_graphs() -> None:
    builder = FluxKontextWorkflowBuilder(Settings())
    sdxl_plan = PromptPlan(
        mode="t2i",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        checkpoint_name="unrealvisionXLPhotoreal_cinematicEdition.safetensors",
        positive_prompt="Candid 85mm studio portrait with natural skin pores and crisp daylight.",
        negative_prompt="anime, cartoon, blurry, deformed hands",
        params=GenerationParams(
            width=832,
            height=1216,
            steps=20,
            guidance=5.5,
            seed=4242,
            sampler_name="dpmpp_2m",
            scheduler="karras",
            denoise=1.0,
        ),
        brain_provider="ollama",
        brain_model="dolphin-mistral:7b",
    )

    t2i_wf = builder.build_sdxl_t2i(plan=sdxl_plan, filename_prefix="kronos_sdxl_test")
    assert t2i_wf["1"]["class_type"] == "CheckpointLoaderSimple"
    assert t2i_wf["1"]["inputs"]["ckpt_name"] == "unrealvisionXLPhotoreal_cinematicEdition.safetensors"
    assert "8" not in t2i_wf  # fast mode (pag_scale=0) has zero extra PAG overhead
    assert t2i_wf["2"]["inputs"]["text"] == sdxl_plan.positive_prompt
    assert t2i_wf["3"]["inputs"]["text"] == sdxl_plan.negative_prompt
    assert t2i_wf["4"]["inputs"]["width"] == 832
    assert t2i_wf["4"]["inputs"]["height"] == 1216
    assert t2i_wf["5"]["inputs"]["cfg"] == 5.5
    assert t2i_wf["5"]["inputs"]["sampler_name"] == "dpmpp_2m"
    assert t2i_wf["5"]["inputs"]["scheduler"] == "karras"
    assert t2i_wf["5"]["inputs"]["steps"] == 20

    # Balanced SDXL splices PAG (scale=2.0) into KSampler
    sdxl_pag_plan = sdxl_plan.model_copy(
        update={"params": sdxl_plan.params.model_copy(update={"pag_scale": 2.0, "sampler_name": "dpmpp_2m_sde_gpu"})}
    )
    pag_wf = builder.build_sdxl_t2i(plan=sdxl_pag_plan, filename_prefix="kronos_sdxl_pag")
    assert pag_wf["8"]["class_type"] == "PerturbedAttentionGuidance"
    assert pag_wf["8"]["inputs"]["scale"] == 2.0
    assert pag_wf["5"]["inputs"]["model"] == ["8", 0]

    # Quality SDXL builds full 2-pass Hi-Res Polish graph (1.25x + 10 polish steps)
    sdxl_hires_plan = sdxl_plan.model_copy(
        update={
            "params": sdxl_plan.params.model_copy(
                update={"pag_scale": 2.5, "hires_polish": True, "steps": 30, "sampler_name": "dpmpp_2m_sde_gpu"}
            )
        }
    )
    hires_wf = builder.build_sdxl_t2i(plan=sdxl_hires_plan, filename_prefix="kronos_sdxl_hires")
    assert hires_wf["8"]["class_type"] == "PerturbedAttentionGuidance"
    assert hires_wf["9"]["class_type"] == "ImageScaleBy"
    assert hires_wf["9"]["inputs"]["scale_by"] == 1.25
    assert hires_wf["11"]["class_type"] == "KSampler"
    assert hires_wf["11"]["inputs"]["steps"] == 10
    assert hires_wf["11"]["inputs"]["denoise"] == 0.35

    sdxl_edit_plan = sdxl_plan.model_copy(
        update={
            "mode": "edit",
            "params": sdxl_plan.params.model_copy(update={"denoise": 0.65}),
        }
    )
    img2img_wf = builder.build_sdxl_img2img(
        plan=sdxl_edit_plan,
        comfy_input_image="kronos_ref_sdxl.png",
        filename_prefix="kronos_sdxl_edit_test",
    )
    assert img2img_wf["2"]["inputs"]["image"] == "kronos_ref_sdxl.png"
    assert img2img_wf["3"]["class_type"] == "ImageScaleToTotalPixels"
    assert img2img_wf["6"]["inputs"]["text"] == sdxl_plan.negative_prompt
    assert img2img_wf["7"]["inputs"]["cfg"] == 5.5
    assert img2img_wf["7"]["inputs"]["denoise"] == 0.65


async def test_orchestrator_dispatches_sdxl_checkpoint(tmp_path: Path) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data_sdxl")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    engine = StubImageEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAMManager(settings),
        lmstudio_client=StubLLM(),
        image_engine=engine,
    )
    chat = repo.create_chat(title="SDXL test", brain_provider="lmstudio", brain_model="stub-vlm")

    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Retrato cinematográfico de un relojero en su taller",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        checkpoint_name="unrealvisionXLPhotoreal_cinematicEdition.safetensors",
        quality_preset="fast",
    )
    assert res.generation["status"] == "completed"
    assert res.generation["engine_name"] == "comfyui_sdxl"
    assert res.generation["checkpoint_name"] == "unrealvisionXLPhotoreal_cinematicEdition.safetensors"
    assert engine.last_plan is not None
    assert engine.last_plan.image_engine == "sdxl_checkpoint"
    assert engine.last_plan.params.guidance == 5.5
    assert engine.last_plan.params.sampler_name == "dpmpp_2m"
    assert engine.last_plan.params.scheduler == "karras"
    assert engine.last_plan.params.steps == 20


async def test_automatic_exports_keep_master_after_partial_failure(tmp_path: Path, monkeypatch) -> None:
    from backend.image_engine import publishing

    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    engine = StubImageEngine()
    orch = KronosOrchestrator(repository=repo, settings=settings, vram_manager=StubVRAMManager(settings),
                              lmstudio_client=StubLLM(), image_engine=engine)
    chat = repo.create_chat(title="Social", brain_provider="lmstudio", brain_model="stub-vlm")
    prepare = publishing.prepare_export

    async def fail_one(root, asset, profile):
        if profile == "feed":
            raise OSError("disk full")
        return await prepare(root, asset, profile)

    monkeypatch.setattr(publishing, "prepare_export", fail_one)
    result = await orch.run_generation(chat_id=chat["id"], user_prompt="Una foto de un reloj para Instagram y web")
    assert result.generation["status"] == "completed"
    assert result.output_asset["width"] < result.output_asset["height"]
    assert orch.resolve_asset_path(result.output_asset).is_file()
    assert result.generation["params"]["export_errors"] == ["feed"]
    assert result.generation["params"]["exports"][0]["profile"] == "web"


async def test_orchestrator_end_to_end_t2i_edit_and_stage_persistence(tmp_path: Path) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    vram = StubVRAMManager(settings)
    engine = StubImageEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        lmstudio_client=StubLLM(),
        image_engine=engine,
    )

    chat = repo.create_chat(
        title="Prueba Fase 3",
        brain_provider="lmstudio",
        brain_model="stub-vlm",
        profile_id="realism",
    )

    events: list[PipelineProgressEvent] = []
    t2i_res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Un zorro rojo en bosque otoñal",
        profile_id="realism",
        progress_callback=events.append,
    )

    assert t2i_res.generation["status"] == "completed"
    assert t2i_res.generation["mode"] == "t2i"
    assert t2i_res.output_asset is not None
    assert (settings.data_path / t2i_res.output_asset["file_path"]).exists()
    assert [s["stage_name"] for s in t2i_res.generation["stages"]] == [
        "vram_prepare",
        "llm_plan",
        "vram_release_llm",
        "comfy_boot",
        "comfy_execute",
        "post_cleanup",
    ]
    assert vram.calls == [
        "prepare_for_llm:lmstudio",
        "prepare_for_comfyui",
        "release_comfyui:purge",
    ]
    assert any(ev.step == 8 and ev.total_steps == 16 for ev in events)

    # Register upload & run Edit flow
    buf = io.BytesIO()
    Image.new("RGB", (600, 600), (180, 70, 50)).save(buf, format="PNG")
    upload = orch.register_upload(
        chat_id=chat["id"],
        content_bytes=buf.getvalue(),
        original_filename="retrato.png",
    )
    assert upload["width"] == 600
    assert (settings.data_path / upload["file_path"]).exists()

    with pytest.raises(ValueError):
        orch.register_upload(
            chat_id=chat["id"],
            content_bytes=b"not an image",
            original_filename="corrupt.png",
        )

    edit_res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Pásala a anime manteniendo pose y rostro",
        profile_id="real_to_anime",
        input_asset_id=upload["id"],
    )
    assert edit_res.generation["status"] == "completed"
    assert edit_res.generation["mode"] == "edit"
    assert edit_res.input_asset is not None and edit_res.input_asset["id"] == upload["id"]
    assert engine.last_input_path == settings.data_path / upload["file_path"]
    assert vram.owner == "idle"


async def test_orchestrator_cancellation_cleans_up_state(tmp_path: Path) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data_cancel")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    vram = StubVRAMManager(settings)
    engine = StubImageEngine(cancel_on_execute=True)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        lmstudio_client=StubLLM(),
        image_engine=engine,
    )
    chat = repo.create_chat(title="Cancelación", brain_provider="lmstudio", brain_model="stub-vlm")

    with pytest.raises(MediaGenerationCancelledError):
        await orch.run_generation(chat_id=chat["id"], user_prompt="Paisaje nocturno")

    thread = repo.get_chat_thread(chat["id"])
    assert thread is not None
    assert thread["generations"][0]["status"] == "cancelled"
    assert vram.owner == "idle"


async def test_orchestrator_selective_t2i_history_prevents_scene_bleed(tmp_path: Path) -> None:
    assert is_followup_refinement("una arquitecta cuerpo completo en un estudio") is False
    assert is_followup_refinement("ahora cambia la chaqueta a color azul") is True
    assert is_followup_refinement("mejora la iluminación de la imagen anterior") is True

    settings = Settings(kronos_data_dir=tmp_path / "data_hist")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    llm = StubLLM()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAMManager(settings),
        lmstudio_client=llm,
        image_engine=StubImageEngine(),
    )
    chat = repo.create_chat(title="Historial selectivo", brain_provider="lmstudio", brain_model="stub-vlm")

    # Turn 1: standalone T2I
    await orch.run_generation(chat_id=chat["id"], user_prompt="un gato en un cuarto de informática")
    assert len(llm.received_messages[-1]) == 2  # system + user only

    # Turn 2: fresh unrelated T2I must NOT inherit "cuarto de informática"
    await orch.run_generation(chat_id=chat["id"], user_prompt="un zorro rojo en bosque otoñal")
    assert len(llm.received_messages[-1]) == 2
    assert all("informática" not in m.content for m in llm.received_messages[-1])

    # Turn 3: explicit follow-up refinement MUST include prior context
    await orch.run_generation(chat_id=chat["id"], user_prompt="ahora hazlo de noche bajo lluvia")
    assert len(llm.received_messages[-1]) > 2


def test_workflow_builder_splices_face_hand_detailer_and_surgical_enhance_fix() -> None:
    builder = FluxKontextWorkflowBuilder(Settings())

    # 1. SDXL Hi-Res + Face+Hands Detailer chains after Hi-Res VAEDecode ("12") -> "21" -> "23" -> SaveImage ("7")
    sdxl_hires_plan = PromptPlan(
        mode="t2i",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        checkpoint_name="unrealvisionXLPhotoreal_cinematicEdition.safetensors",
        positive_prompt="Full-body editorial portrait on beach at golden hour.",
        negative_prompt="blurry, deformed hands",
        params=GenerationParams(
            width=832,
            height=1216,
            steps=30,
            guidance=5.5,
            seed=42,
            sampler_name="dpmpp_2m_sde_gpu",
            scheduler="karras",
            pag_scale=2.5,
            hires_polish=True,
            detailer_mode="face_hands",
        ),
        brain_provider="ollama",
        brain_model="dolphin-mistral:7b",
    )
    wf_hires = builder.build_sdxl_t2i(plan=sdxl_hires_plan)
    assert wf_hires["20"]["class_type"] == "UltralyticsDetectorProvider"
    assert wf_hires["20"]["inputs"]["model_name"] == "bbox/face_yolov8m.pt"
    assert wf_hires["21"]["class_type"] == "FaceDetailer"
    assert wf_hires["21"]["inputs"]["image"] == ["12", 0]
    assert wf_hires["22"]["inputs"]["model_name"] == "bbox/hand_yolov8s.pt"
    assert wf_hires["23"]["inputs"]["image"] == ["21", 0]
    assert wf_hires["7"]["inputs"]["images"] == ["23", 0]

    # Graceful disable when runtime lacks Impact Pack
    wf_fallback = builder.build_sdxl_t2i(plan=sdxl_hires_plan, enable_detailer=False)
    assert "20" not in wf_fallback
    assert "21" not in wf_fallback
    assert wf_fallback["7"]["inputs"]["images"] == ["12", 0]

    # 2. Surgical enhance_fix SDXL edit skips global KSampler ("7") and details directly over LoadImage ("2")
    surgical_plan = PromptPlan(
        mode="edit",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        checkpoint_name="unrealvisionXLPhotoreal_cinematicEdition.safetensors",
        positive_prompt="Sharp natural facial features and realistic eyes.",
        negative_prompt="blurry, distorted eyes",
        params=GenerationParams(
            width=1024,
            height=1024,
            steps=20,
            guidance=5.5,
            seed=99,
            sampler_name="dpmpp_2m",
            scheduler="karras",
            denoise=0.38,
            detailer_mode="face",
        ),
        brain_provider="lmstudio",
        brain_model="stub-vlm",
    )
    wf_surgical = builder.build_sdxl_img2img(plan=surgical_plan, comfy_input_image="ref.png")
    assert "7" not in wf_surgical  # No global KSampler re-encoding whole background
    assert wf_surgical["21"]["class_type"] == "FaceDetailer"
    assert wf_surgical["21"]["inputs"]["image"] == ["2", 0]
    assert wf_surgical["21"]["inputs"]["denoise"] == 0.45
    assert wf_surgical["9"]["inputs"]["images"] == ["21", 0]

    # 2b. Foot anatomy repair in enhance_fix keeps global KSampler (denoise 0.62) + stronger hand detailer
    foot_fix_plan = PromptPlan(
        mode="edit",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        checkpoint_name="unrealvisionXLPhotoreal_cinematicEdition.safetensors",
        positive_prompt="Natural reclining pose on bed, five toes, natural foot anatomy.",
        negative_prompt="extra toes, polydactyly, deformed foot",
        params=GenerationParams(
            width=1216,
            height=864,
            steps=30,
            guidance=5.5,
            seed=123,
            sampler_name="dpmpp_2m_sde_gpu",
            scheduler="karras",
            denoise=0.62,
            detailer_mode="face_hands",
        ),
        brain_provider="ollama",
        brain_model="dolphin-mistral:7b",
    )
    wf_foot = builder.build_sdxl_img2img(plan=foot_fix_plan, comfy_input_image="ref.png")
    assert "7" in wf_foot
    assert wf_foot["7"]["inputs"]["denoise"] == 0.62
    assert wf_foot["21"]["inputs"]["image"] == ["8", 0]
    assert wf_foot["23"]["inputs"]["denoise"] == 0.52
    assert wf_foot["23"]["inputs"]["steps"] == 16
    assert wf_foot["23"]["inputs"]["bbox_threshold"] == 0.35
    assert wf_foot["9"]["inputs"]["images"] == ["23", 0]

    # 3. FLUX Edit + FaceDetailer uses dedicated non-ReferenceLatent FluxGuidance ("19") and cfg=1.0
    flux_edit_plan = _sample_plan("edit")
    flux_edit_plan.params.detailer_mode = "face"
    wf_flux = builder.build_edit(plan=flux_edit_plan, comfy_input_image="ref.png")
    assert wf_flux["19"]["class_type"] == "FluxGuidance"
    assert wf_flux["19"]["inputs"]["conditioning"] == ["7", 0]
    assert wf_flux["21"]["inputs"]["positive"] == ["19", 0]
    assert wf_flux["21"]["inputs"]["cfg"] == 1.0
    assert wf_flux["13"]["inputs"]["images"] == ["21", 0]


async def test_masked_inpaint_workflow_dedicated_detailer_prompts_and_scene_memory(
    tmp_path: Path,
) -> None:
    builder = FluxKontextWorkflowBuilder(Settings())

    # 1. Masked SDXL Inpainting graph uses DifferentialDiffusion + Crop/Uncrop with feathered cropped mask
    inpaint_plan = PromptPlan(
        mode="edit",
        profile_id="objects_apparel",
        image_engine="sdxl_checkpoint",
        checkpoint_name="demo_sdxl.safetensors",
        positive_prompt="Natural human feet with five toes, natural foot anatomy, soft bedroom lighting.",
        negative_prompt="extra toes, polydactyly, deformed foot",
        params=GenerationParams(
            width=1024,
            height=1024,
            steps=26,
            guidance=5.5,
            seed=777,
            sampler_name="dpmpp_2m_sde_gpu",
            scheduler="karras",
            denoise=0.82,
            pag_scale=2.0,
            detailer_mode="face_hands",
        ),
        brain_provider="ollama",
        brain_model="dolphin-mistral:7b",
    )
    wf_mask = builder.build_sdxl_inpaint_masked(
        plan=inpaint_plan,
        comfy_input_image="base.png",
        comfy_mask_image="mask.png",
    )
    assert wf_mask["3"]["class_type"] == "LoadImageMask"
    assert wf_mask["3"]["inputs"]["image"] == "mask.png"
    assert wf_mask["5"]["class_type"] == "ImageCropByMaskAndResize"
    assert wf_mask["6"]["class_type"] == "DifferentialDiffusion"
    assert wf_mask["6"]["inputs"]["model"] == ["15", 0]  # PAG spliced cleanly before DifferentialDiffusion
    assert wf_mask["9"]["class_type"] == "InpaintModelConditioning"
    assert wf_mask["9"]["inputs"]["mask"] == ["14", 0]
    assert wf_mask["12"]["class_type"] == "ImageUncropByMask"
    assert wf_mask["12"]["inputs"]["mask"] == ["14", 0]  # Feathered cropped mask, NOT full-size mask
    assert wf_mask["12"]["inputs"]["bbox"] == ["5", 2]
    # Dedicated regional CLIP prompts on SDXL FaceDetailer
    assert wf_mask["24"]["class_type"] == "CLIPTextEncode"
    assert wf_mask["21"]["inputs"]["positive"] == ["24", 0]
    assert wf_mask["26"]["class_type"] == "CLIPTextEncode"
    assert "five natural fingers" in wf_mask["26"]["inputs"]["text"].lower()
    assert wf_mask["23"]["inputs"]["positive"] == ["26", 0]
    assert wf_mask["13"]["inputs"]["images"] == ["23", 0]

    # 2. Orchestrator retrieves SQLite Asset Scene Memory + routes 'auto' + forwards mask_asset_id
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data_mask")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)

    llm = StubLLM()
    engine = StubImageEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAMManager(settings),
        lmstudio_client=llm,
        image_engine=engine,
    )
    chat = repo.create_chat(
        title="Scene Memory & Mask",
        brain_provider="lmstudio",
        brain_model="stub-vlm",
        profile_id="auto",
    )
    # Turn 1 generates an output image stored in SQLite
    t1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="una mujer asiatica en un cuarto de informatica",
        profile_id="auto",
    )
    assert t1.generation["profile_id"] == "realism"
    assert t1.output_asset is not None

    # Upload a white-on-black mask and edit that generated output with profile='auto'
    mask_buf = io.BytesIO()
    Image.new("RGB", (512, 512), (255, 255, 255)).save(mask_buf, format="PNG")
    mask_asset = orch.register_upload(
        chat_id=chat["id"],
        content_bytes=mask_buf.getvalue(),
        original_filename="mask.png",
        role="mask",
    )
    t2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="cambia la chaqueta a azul",
        profile_id="auto",
        input_asset_id=t1.output_asset["id"],
        mask_asset_id=mask_asset["id"],
    )
    assert t2.generation["profile_id"] == "objects_apparel"
    assert t2.generation["params"]["masked_inpaint"] is True
    assert t2.generation["params"]["requested_profile"] == "auto"
    assert engine.last_mask_path == settings.data_path / mask_asset["file_path"]
    # Verify SQLite Asset Scene Memory was injected cleanly for masked inpainting (lighting/style only)
    sys_msg = llm.received_messages[-1][0].content
    assert "SURROUNDING LIGHTING & STYLE CONTEXT" in sys_msg
    assert "CRITICAL MASKED CROP RULE" in sys_msg

    # Verify unmasked edit injects full VERIFIED ORIGINAL IMAGE SCENE
    await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="mejora la iluminación",
        profile_id="auto",
        input_asset_id=t1.output_asset["id"],
    )
    assert "VERIFIED ORIGINAL IMAGE SCENE" in llm.received_messages[-1][0].content



