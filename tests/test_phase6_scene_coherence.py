"""Phase 6 unit tests: scene coherence, multi-hop lineage, recognizable concepts, and effect integration."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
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
    MediaExecutionResult,
    ProgressCallback,
    find_ffmpeg_executable,
    temporary_auto_mask,
    validate_auto_mask_boxes,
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
from backend.llm.agent_guard import (
    detect_scene_effects,
    is_global_image_edit,
    normalize_user_prompt,
    resolve_autonomous_route,
    resolve_recognizable_concept_hints,
)
from backend.llm.prompt_translator import (
    detect_video_dynamic_locomotion,
    detect_video_motion_isolation,
    detect_video_slow_motion,
)


class ScriptedLLM(BaseLLMClient):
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
                id="mock-coherence-llm",
                provider="ollama",
                display_name="mock-coherence-llm",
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
        content = self.responses.pop(0)
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=content,
            duration_ms=25,
            context_length=8192,
        )

    async def unload_all(self) -> bool:
        return True


class FakeVRAM(VRAMManager):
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


class StubVideoEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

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
        payload = b"\x00\x00\x00\x18ftypmp42\x00\x00\x00\x00mp42isom" + b"\x00" * 32
        out.write_bytes(payload)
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
            size_bytes=len(payload),
            sha256=hashlib.sha256(payload).hexdigest(),
            prompt_id="wan22-coherence-001",
            duration_ms=500,
            duration_ms_media=round((frames / fps) * 1000),
            fps=fps,
            frame_count=frames,
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


def _make_mini_mp4(dest: Path, *, width: int = 768, height: int = 448, fps: int = 24) -> None:
    ffmpeg = find_ffmpeg_executable()
    dest.parent.mkdir(parents=True, exist_ok=True)
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"color=c=darkgreen:s={width}x{height}:r={fps}:d=0.4",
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


async def test_new_creation_iconic_concept_blueprint_and_typo_normalization() -> None:
    # 1. Typos like 'muneco de silicon con forma de holk' normalize cleanly & resolve Hulk traits
    normalized, notes = normalize_user_prompt("muneco de silicon con forma de holk")
    assert normalized == "muñeco de silicona con forma de Hulk"
    assert any("holk -> Hulk" in n for n in notes)

    hints = resolve_recognizable_concept_hints("Hulk, el hombre increíble destruyendo una calle")
    assert len(hints) == 1
    assert hints[0][0] == "Hulk"
    assert "green-skinned" in hints[0][1]

    # 2. T2I new creation injects 6-point blueprint, mode alignment, concept hints, and repairs dropped entity
    translator = PromptTranslator()
    llm_t2i = ScriptedLLM(
        responses=[
            # Pass 1 omits Hulk -> must trigger hallucination repair!
            (
                '{"scene_context": "Giant green monster in city street", '
                '"positive_prompt": "Massive green monster standing in a ruined street at night under streetlights.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando escena.", "reasoning": "Intento inicial."}'
            ),
            # Pass 2 (repair) keeps Hulk + full visual traits, scale, pose, framing, lighting & environment
            (
                '{"scene_context": "Colossal green-skinned Hulk in tattered purple shorts roaring in a rainy night street.", '
                '"positive_prompt": "Low-angle cinematic wide shot of the Incredible Hulk, colossal hyper-muscular '
                'green-skinned giant with furrowed brow, wild dark hair, and tattered purple shorts, roaring with '
                'clenched fists amid cracked asphalt and overturned cars on a rain-slicked city street at night, '
                'dramatic neon and streetlight rim illumination through drifting mist.", '
                '"negative_prompt": "cartoon, blurry, deformed hands", "edit_instruction": "", '
                '"assistant_reply": "Generando a Hulk en calle nocturna cinematográfica.", '
                '"reasoning": "Estructura rasgos icónicos, escala colosal, encuadre contrapicado e iluminación coherente."}'
            ),
        ]
    )
    plan_t2i = await translator.translate(
        client=llm_t2i,
        model_id="mock-coherence-llm",
        user_prompt="Hulk, el hombre increíble en una calle destruida de noche bajo lluvia",
        profile_id="auto",
        modality="image",
        quality_preset="fast",
    )
    sys_prompt_t2i = llm_t2i.calls[0][0].content
    assert "NEW CREATION VISUAL ARCHITECTURE (6-POINT BLUEPRINT)" in sys_prompt_t2i
    assert "MODE CAPABILITY ALIGNMENT" in sys_prompt_t2i
    assert "VISUAL CONCEPT REFERENCE" in sys_prompt_t2i
    assert "green-skinned" in sys_prompt_t2i
    assert "WATER & RAIN INTEGRATION" in sys_prompt_t2i
    assert len(llm_t2i.calls) == 2  # Pass 1 omitted Hulk -> repaired automatically
    assert "hulk" in plan_t2i.positive_prompt.lower()
    assert "Colossal green-skinned Hulk" in plan_t2i.scene_context

    # 3. T2V new creation also receives 6-point video blueprint + short-video capability alignment + concept ref
    llm_t2v = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Colossal Incredible Hulk smashing cracked asphalt in a dark rain-swept alley.", '
                '"positive_prompt": "Low-angle continuous tracking shot of the Incredible Hulk, massive muscular '
                'green-skinned giant in tattered purple shorts, slamming clenched fists into wet concrete as rain '
                'and dust burst outward under flickering streetlights, smooth dynamic camera push.", '
                '"negative_prompt": "static image, blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando escena de video de Hulk.", '
                '"reasoning": "Acción continua realizable en clip corto."}'
            )
        ]
    )
    plan_t2v = await translator.translate(
        client=llm_t2v,
        model_id="mock-coherence-llm",
        user_prompt="Hulk, el hombre increíble golpeando el suelo en un callejón oscuro",
        profile_id="auto",
        modality="video",
        quality_preset="fast",
    )
    sys_prompt_t2v = llm_t2v.calls[0][0].content
    assert "NEW CREATION VISUAL ARCHITECTURE (6-POINT VIDEO BLUEPRINT)" in sys_prompt_t2v
    assert "MODE CAPABILITY ALIGNMENT (SHORT VIDEO T2V" in sys_prompt_t2v
    assert "VISUAL CONCEPT REFERENCE" in sys_prompt_t2v
    assert "hulk" in plan_t2v.positive_prompt.lower()
    assert "Incredible Hulk" in plan_t2v.scene_context


async def test_coherent_image_edit_with_fire_effect_respects_scene_and_repairs_omission(
    tmp_path: Path,
) -> None:
    effects = detect_scene_effects("que se prenda en llamas manteniendo el mismo fondo")
    assert [e.effect_id for e in effects] == ["fire"]
    assert effects[0].emits_light is True

    src_img = tmp_path / "hulk_silicone.png"
    Image.new("RGB", (768, 768), (55, 130, 65)).save(src_img)

    translator = PromptTranslator()
    llm_edit = ScriptedLLM(
        responses=[
            # Pass 1 forgets to render flames -> effect audit must reject & retry with attached VLM image!
            (
                '{"scene_context": "Green matte silicone Hulk figurine standing on a dark wooden studio desk.", '
                '"positive_prompt": "Keep the green matte silicone Hulk figurine standing on the dark wooden '
                'studio desk with dramatic studio lighting and sharp focus.", '
                '"negative_prompt": "blurry", "edit_instruction": "Dramatic lighting.", '
                '"assistant_reply": "Editando.", "reasoning": "Faltó fuego."}'
            ),
            # Pass 2 anchors flames onto the existing figurine & describes warm orange firelight on silicone/table
            (
                '{"scene_context": "Green matte silicone Hulk figurine standing on a dark wooden studio desk under soft window light.", '
                '"positive_prompt": "Keep the exact green matte silicone Hulk figurine, its pose, purple shorts, '
                'camera framing, and dark wooden studio desk background strictly unchanged, while vivid flickering '
                'flames and rising glowing embers ignite along the figurine arms and shoulders, casting warm '
                'orange-amber firelight and dynamic reflections across the silicone texture and wooden desk surface.", '
                '"negative_prompt": "blurry, deformed hands, altered background", '
                '"edit_instruction": "Ignite flames along the existing silicone Hulk figurine with realistic orange firelight.", '
                '"assistant_reply": "Aplicando llamas y reflejos de fuego realistas sobre la figura existente.", '
                '"reasoning": "Integra fuego y luz cálida sobre la silicona sin alterar identidad ni escritorio."}'
            ),
        ],
        supports_vision=True,
    )

    plan = await translator.translate(
        client=llm_edit,
        model_id="mock-coherence-llm",
        user_prompt="que se prenda en llamas",
        profile_id="auto",
        modality="image",
        input_image_path=src_img,
        source_scene_prompt=(
            "Candid studio photograph of a matte green silicone collectible Hulk figurine in torn purple "
            "shorts standing on a dark wooden desk with soft natural window light."
        ),
        quality_preset="fast",
    )

    assert len(llm_edit.calls) == 2  # Pass 1 omitted flames -> automatically repaired
    # Vision repair call still attaches the input image so VLM sees real details
    assert llm_edit.calls[0][-1].image_path == src_img
    assert llm_edit.calls[1][-1].image_path == src_img

    sys_prompt = llm_edit.calls[0][0].content
    assert "EXISTING SCENE COHERENCE PROTOCOL" in sys_prompt
    assert "VERIFIED ORIGINAL IMAGE SCENE" in sys_prompt
    assert "FIRE & FLAMES INTEGRATION" in sys_prompt
    assert "flames" in plan.positive_prompt.lower()
    assert "orange-amber firelight" in plan.positive_prompt.lower()
    assert "silicone" in plan.positive_prompt.lower()
    assert "wooden studio desk" in plan.scene_context.lower()


async def test_multihop_video_continuation_keeps_base_scene_lineage_and_fire_lighting(
    tmp_path: Path,
) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = FakeVRAM(settings)

    chat = repo.create_chat(
        title="Lineage Fire Test",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="auto",
    )

    # Hop 1: Base image (silicone Hulk figurine on dark oak tabletop)
    img_path = settings.outputs_dir / "base_hulk.png"
    Image.new("RGB", (768, 448), (40, 120, 50)).save(img_path)
    img_bytes = img_path.read_bytes()
    img_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/base_hulk.png",
        original_filename="base_hulk.png",
        mime_type="image/png",
        width=768,
        height=448,
        size_bytes=len(img_bytes),
        sha256=hashlib.sha256(img_bytes).hexdigest(),
    )
    um1 = repo.add_message(chat_id=chat["id"], role="user", content="muñeco de silicona de Hulk")
    am1 = repo.add_message(chat_id=chat["id"], role="assistant", content="Imagen creada.")
    g1 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=um1["id"],
        modality="image",
        mode="t2i",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="realism",
        engine_name="comfyui_flux_kontext",
    )
    repo.update_generation(
        g1["id"],
        status="completed",
        assistant_message_id=am1["id"],
        positive_prompt=(
            "Candid macro studio photo of a green matte silicone collectible Hulk figurine wearing torn "
            "purple shorts standing on a dark oak workbench, soft window light."
        ),
        output_asset_id=img_asset["id"],
        params={"width": 768, "height": 448},
        completed=True,
    )

    # Hop 2: First I2V video clip (motion-only prompt that doesn't repeat dark oak workbench!)
    clip1_path = settings.outputs_dir / "clip1.mp4"
    _make_mini_mp4(clip1_path, width=768, height=448, fps=24)
    clip1_bytes = clip1_path.read_bytes()
    clip1_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="video",
        file_path="outputs/clip1.mp4",
        original_filename="clip1.mp4",
        mime_type="video/mp4",
        width=768,
        height=448,
        duration_ms=400,
        size_bytes=len(clip1_bytes),
        sha256=hashlib.sha256(clip1_bytes).hexdigest(),
    )
    um2 = repo.add_message(chat_id=chat["id"], role="user", content="se mueve lentamente", input_asset_id=img_asset["id"])
    am2 = repo.add_message(chat_id=chat["id"], role="assistant", content="Video 1 listo.")
    g2 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=um2["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="video_wan22",
        engine_name="comfyui_wan22",
        input_asset_id=img_asset["id"],
    )
    repo.update_generation(
        g2["id"],
        status="completed",
        assistant_message_id=am2["id"],
        positive_prompt="Slow breathing motion and slight clenched-fist tremor with steady camera.",
        output_asset_id=clip1_asset["id"],
        params={"modality": "video", "video_mode": "i2v", "width": 768, "height": 448, "fps": 24, "frames": 49},
        completed=True,
    )

    # Verify lineage recovers BOTH foundational visual scene AND latest action
    lineage = repo.get_asset_scene_lineage(clip1_asset["id"])
    assert lineage["depth"] == 2
    assert "dark oak workbench" in (lineage["base_scene_prompt"] or "")
    assert "BASE VISUAL SCENE:" in (lineage["combined_scene_prompt"] or "")
    assert "LATEST APPLIED ACTION/EDIT:" in (lineage["combined_scene_prompt"] or "")

    # Hop 3: Scene continuation asking "que se prenda en llamas y se ponga en posición de furia"
    llm = ScriptedLLM(
        responses=[
            # Pass 1 omits flames -> video coherence guard rejects and repairs!
            (
                '{"scene_context": "Green silicone Hulk figurine on dark oak workbench.", '
                '"positive_prompt": "The figurine tenses its arms and clenches fists angrily with steady camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "Fierce stance.", '
                '"assistant_reply": "Continuando.", "reasoning": "Faltan llamas."}'
            ),
            # Pass 2 anchors flames + firelight reflection onto the exact silicone figurine & oak desk
            (
                '{"scene_context": "Green matte silicone Hulk figurine in purple shorts on dark oak workbench.", '
                '"positive_prompt": "Continuing directly from the final frame, vivid flickering flames and rising '
                'embers ignite across the green silicone Hulk figurine arms and shoulders as it tenses into a '
                'fierce hunched rage stance, casting warm orange firelight and reflections onto the silicone '
                'muscles and dark oak workbench while keeping framing and proportions stable.", '
                '"negative_prompt": "blurry", '
                '"edit_instruction": "Ignite flames along figurine arms and shift into a fierce rage stance.", '
                '"assistant_reply": "Continuando escena con llamas y luz de fuego sobre la figura.", '
                '"reasoning": "Mantiene figura de silicona y escritorio integrando llamas y luz cálida coherente."}'
            ),
        ],
        supports_vision=False,
    )
    engine = StubVideoEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        ollama_client=llm,
        image_engine=engine,
    )

    result = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="que se prenda en llamas y se ponga en posición de furia",
        modality="video",
        input_asset_id=clip1_asset["id"],
        quality_preset="fast",
    )

    assert len(llm.calls) == 2  # Pass 1 lacked fire/flames -> repaired automatically
    sys_prompt = llm.calls[0][0].content
    assert "MODE: SEAMLESS SCENE CONTINUATION" in sys_prompt
    assert "MODE CAPABILITY ALIGNMENT (SHORT VIDEO CONTINUATION" in sys_prompt
    assert "EXISTING SCENE COHERENCE PROTOCOL" in sys_prompt
    assert "FIRE & FLAMES INTEGRATION" in sys_prompt
    # Base scene from Hop 1 survived Hop 2 via multi-hop lineage!
    assert "dark oak workbench" in sys_prompt
    assert "silicone collectible Hulk figurine" in sys_prompt

    executed_plan = engine.plans[0]
    assert "flames" in executed_plan.positive_prompt.lower()
    assert "dark oak workbench" in executed_plan.positive_prompt.lower()
    # Character figurine gets 20 stable steps in I2V (cfg=3.8, shift=5.5)
    assert executed_plan.params.steps == 20
    assert executed_plan.params.guidance == 3.8
    assert executed_plan.params.shift == 5.5
    # Emissive fire request must NOT contradict itself with 'lighting shift' in negative prompt,
    # while still blocking scene cuts, jump cuts, and character deformation!
    neg_low = executed_plan.negative_prompt.lower()
    assert "lighting shift" not in neg_low
    assert "scene cut" in neg_low
    assert "jump cut" in neg_low
    assert "melted face" in neg_low
    assert result.generation["params"]["is_continuation"] is True
    assert "dark oak workbench" in result.generation["params"]["scene_context"].lower()


async def test_video_isolates_subject_motion_with_static_camera_and_respects_explicit_camera_motion(
    tmp_path: Path,
) -> None:
    translator = PromptTranslator()

    # 1. Helper unit checks: subject-only / looking at camera vs dynamic scenery vs explicit camera moves
    assert detect_video_motion_isolation("que se prenda en llamas mirando a la cámara") == (
        False,
        True,
        True,
    )
    assert detect_video_motion_isolation("olas rompiendo en la orilla al atardecer") == (
        False,
        True,
        False,
    )
    for cam_prompt in (
        "paneo lento alrededor de la figura en llamas",
        "travelling lateral siguiendo al personaje",
        "toma de dron sobre el edificio",
        "acercamiento lento al rostro con zoom",
        "seguimiento dinámico de cámara",
    ):
        assert detect_video_motion_isolation(cam_prompt) == (True, False, False)

    # 2. I2V subject + fire effect WITHOUT camera motion: locks camera & background, strips leaked tracking,
    #    isolates motion strictly to subject/effect, and injects all anti-global-motion negative guards
    src_img = tmp_path / "figurine.png"
    Image.new("RGB", (768, 448), (50, 120, 60)).save(src_img)
    llm_static = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Green silicone Hulk figurine on dark oak desk.", '
                '"positive_prompt": "Slow tracking shot as flickering flames ignite along the silicone '
                'Hulk figurine arms and shoulders with subtle handheld motion, warm orange firelight '
                'reflecting across the figurine muscles and desk.", '
                '"negative_prompt": "blurry", "edit_instruction": "Ignite flames along figurine arms.", '
                '"assistant_reply": "Animando llamas sobre la figura.", "reasoning": "Fuego localizado."}'
            )
        ]
    )
    plan_static = await translator.translate(
        client=llm_static,
        model_id="mock-coherence-llm",
        user_prompt="que se prenda en llamas mirando a la cámara",
        profile_id="auto",
        modality="video",
        input_image_path=src_img,
        source_scene_prompt="Studio photo of green silicone Hulk figurine standing on a dark oak desk.",
        quality_preset="fast",
    )
    sys_static = llm_static.calls[0][0].content
    assert "MANDATORY STATIC CAMERA & SUBJECT-ISOLATED MOTION RULE" in sys_static

    pos_static = plan_static.positive_prompt.lower()
    neg_static = plan_static.negative_prompt.lower()
    assert "tracking shot" not in pos_static
    assert "handheld motion" not in pos_static
    assert "locked-off static camera, fixed camera position, no camera movement" in pos_static
    assert "completely static background, stationary scenery, locked environment, no background drift" in pos_static
    assert "motion isolated strictly to the subject and requested effect" in pos_static
    for guard in (
        "moving background",
        "shifting background",
        "camera shake",
        "handheld jitter",
        "wobbling environment",
        "background drift",
        "full-frame motion",
    ):
        assert guard in neg_static

    # 3. T2V subject action WITHOUT camera motion ALSO locks camera & background by default
    llm_t2v_static = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Candle burning steadily on a wooden desk inside a quiet library.", '
                '"positive_prompt": "A brass candlestick flame flickers gently on an antique oak desk '
                'casting warm amber light onto leather books.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando vela.", "reasoning": "Fondo inmóvil."}'
            )
        ]
    )
    plan_t2v_static = await translator.translate(
        client=llm_t2v_static,
        model_id="mock-coherence-llm",
        user_prompt="una vela con fuego parpadeando sobre un escritorio de madera",
        profile_id="auto",
        modality="video",
        quality_preset="fast",
    )
    assert "locked-off static camera, fixed camera position, no camera movement" in plan_t2v_static.positive_prompt.lower()
    assert "completely static background" in plan_t2v_static.positive_prompt.lower()
    assert "moving background" in plan_t2v_static.negative_prompt.lower()
    assert "full-frame motion" in plan_t2v_static.negative_prompt.lower()

    # 4. Explicit camera movement request is strictly respected (no static locks or contradictory negatives)
    llm_moving = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Green silicone Hulk figurine burning on a dark oak desk.", '
                '"positive_prompt": "Slow cinematic tracking shot orbiting around the burning silicone Hulk '
                'figurine as bright flames and glowing embers swirl around its shoulders, casting dynamic '
                'orange firelight across the wooden studio desk.", '
                '"negative_prompt": "blurry", "edit_instruction": "Orbiting camera around burning figurine.", '
                '"assistant_reply": "Animando con paneo alrededor de la figura.", "reasoning": "Cámara en movimiento pedida."}'
            )
        ]
    )
    plan_moving = await translator.translate(
        client=llm_moving,
        model_id="mock-coherence-llm",
        user_prompt="paneo lento de cámara alrededor de la figura mientras se prende en llamas",
        profile_id="auto",
        modality="video",
        input_image_path=src_img,
        quality_preset="fast",
    )
    assert "MANDATORY STATIC CAMERA & SUBJECT-ISOLATED MOTION RULE" not in llm_moving.calls[0][0].content
    pos_moving = plan_moving.positive_prompt.lower()
    neg_moving = plan_moving.negative_prompt.lower()
    assert "tracking shot" in pos_moving
    assert "no camera movement" not in pos_moving
    assert "completely static background" not in pos_moving
    assert "moving background" not in neg_moving
    assert "camera movement" not in neg_moving
    assert "panning" not in neg_moving


def test_spanish_video_typo_correction_preserves_abriendo_and_fixes_bolando() -> None:
    # 1. Exact Clip 1 regression: 'abriendo' must NEVER be fuzzy-rewritten to 'ardiendo'
    cleaned_clip1, _ = normalize_user_prompt(
        "hacer que se levante moviendo las ala al aire y sonriendo y abriendo las manos"
    )
    assert "abriendo las manos" in cleaned_clip1.lower()
    assert "ardiendo" not in cleaned_clip1.lower()
    assert "las alas" in cleaned_clip1.lower()

    # 2. Exact Clip 2 regression: phonetic Spanish typos for flight/posture normalize cleanly
    cleaned_fly, _ = normalize_user_prompt("ahora sale bolando")
    assert cleaned_fly.lower() == "ahora sale volando"
    cleaned_mangled, _ = normalize_user_prompt("ahora sale boliendo")
    assert cleaned_mangled.lower() == "ahora sale volando"
    cleaned_pose, _ = normalize_user_prompt("se abaja moviendo la sintura")
    assert "agacha" in cleaned_pose.lower()
    assert "cintura" in cleaned_pose.lower()

    # 3. Dynamic flight unlocks static camera & background unless user explicitly locks them
    assert detect_video_dynamic_locomotion("ahora sale volando") is True
    assert detect_video_motion_isolation("ahora sale volando") == (False, False, False)
    assert detect_video_motion_isolation("ahora sale volando con cámara fija y fondo estático") == (
        False,
        True,
        True,
    )
    assert detect_video_slow_motion("ahora sale volando") is False
    assert detect_video_slow_motion("ahora sale volando en cámara lenta") is True


async def test_video_strips_unsolicited_slowmo_circling_camera_and_rejects_hallucinated_flames(
    tmp_path: Path,
) -> None:
    translator = PromptTranslator()
    src_img = tmp_path / "fairy.png"
    Image.new("RGB", (768, 1344), (160, 130, 145)).save(src_img)

    # Pass 1 hallucinates unrequested flames from palms -> rejected by coherence guard;
    # Pass 2 fixes hands/wings but sneaks in 'in slow-motion elegance' and 'camera slowly circles around her waist level'
    llm = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Barefoot woman with translucent pink wings on cobblestone courtyard.", '
                '"positive_prompt": "She rises gracefully as radiant orange flames erupt vividly from both '
                'palms while her pink wings flutter gently.", '
                '"negative_prompt": "blurry", "edit_instruction": "Flames from hands.", '
                '"assistant_reply": "Animando.", "reasoning": "Bad hallucination."}'
            ),
            (
                '{"scene_context": "Barefoot woman with translucent pink wings on cobblestone courtyard.", '
                '"positive_prompt": "She rises gracefully in slow-motion elegance, spreading her translucent '
                'pink wings wide and opening both hands warmly with a joyful smile while camera slowly circles '
                'around her waist level.", '
                '"negative_prompt": "blurry", "edit_instruction": "Rise spreading wings and opening hands.", '
                '"assistant_reply": "Animando la escena.", "reasoning": "Movimiento fiel al pedido."}'
            ),
        ]
    )
    plan = await translator.translate(
        client=llm,
        model_id="mock-coherence-llm",
        user_prompt="hacer que se levante moviendo las ala al aire y sonriendo y abriendo las manos",
        profile_id="auto",
        modality="video",
        input_image_path=src_img,
        source_scene_prompt="Full-body portrait of a barefoot woman with translucent pink wings on cobblestone courtyard.",
        quality_preset="fast",
    )

    assert len(llm.calls) == 2  # Pass 1 rejected for unrequested flames
    assert "abriendo las manos" in plan.interpreted_spanish.lower()
    assert "ardiendo" not in plan.interpreted_spanish.lower()

    pos_low = plan.positive_prompt.lower()
    neg_low = plan.negative_prompt.lower()
    assert "flames erupt" not in pos_low
    assert "slow-motion" not in pos_low
    assert "at natural real-time speed" in pos_low
    assert "circles around" not in pos_low
    assert "locked-off static camera" in pos_low
    assert "slow motion" in neg_low
    assert "sluggish movement" in neg_low

    # Explicit slow-motion request MUST be preserved (not stripped and not put in negative prompt)
    llm_slowmo = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Barefoot woman with pink wings on cobblestone courtyard.", '
                '"positive_prompt": "She opens both hands and spreads her translucent pink wings in '
                'slow-motion elegance as gentle sunlight glints off the feathers.", '
                '"negative_prompt": "blurry", "edit_instruction": "Slow-motion wing spread.", '
                '"assistant_reply": "Animando en cámara lenta.", "reasoning": "Cámara lenta explícita."}'
            )
        ]
    )
    plan_slowmo = await translator.translate(
        client=llm_slowmo,
        model_id="mock-coherence-llm",
        user_prompt="abriendo las manos y moviendo las alas en cámara lenta",
        profile_id="auto",
        modality="video",
        input_image_path=src_img,
        quality_preset="fast",
    )
    assert "slow-motion" in plan_slowmo.positive_prompt.lower()
    assert "slow motion" not in plan_slowmo.negative_prompt.lower()


async def test_video_continuation_flight_uses_scene_context_unlocks_motion_and_enforces_takeoff(
    tmp_path: Path,
) -> None:
    settings = Settings(kronos_data_dir=tmp_path / "data")
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = FakeVRAM(settings)
    chat = repo.create_chat(
        title="Flight Continuation Fidelity",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="auto",
    )

    # Hop 1: Base image of fairy character on courtyard
    img_path = settings.outputs_dir / "fairy_base.png"
    Image.new("RGB", (448, 768), (150, 120, 140)).save(img_path)
    img_bytes = img_path.read_bytes()
    img_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/fairy_base.png",
        original_filename="fairy_base.png",
        mime_type="image/png",
        width=448,
        height=768,
        size_bytes=len(img_bytes),
        sha256=hashlib.sha256(img_bytes).hexdigest(),
    )
    um1 = repo.add_message(chat_id=chat["id"], role="user", content="mujer hada de cuerpo completo")
    am1 = repo.add_message(chat_id=chat["id"], role="assistant", content="Imagen lista.")
    g1 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=um1["id"],
        modality="image",
        mode="t2i",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="auto",
        engine_name="comfyui_z_image",
    )
    repo.update_generation(
        g1["id"],
        status="completed",
        assistant_message_id=am1["id"],
        positive_prompt="Full-body portrait of a barefoot woman with translucent pink wings on a sunlit stone courtyard.",
        output_asset_id=img_asset["id"],
        params={"width": 448, "height": 768},
        completed=True,
    )

    # Hop 2: Clip 1 whose positive_prompt had old fire action, while params.scene_context stores static identity/setting
    clip1_path = settings.outputs_dir / "fairy_clip1.mp4"
    _make_mini_mp4(clip1_path, width=448, height=768, fps=16)
    clip1_bytes = clip1_path.read_bytes()
    clip1_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="video",
        file_path="outputs/fairy_clip1.mp4",
        original_filename="fairy_clip1.mp4",
        mime_type="video/mp4",
        width=448,
        height=768,
        duration_ms=500,
        size_bytes=len(clip1_bytes),
        sha256=hashlib.sha256(clip1_bytes).hexdigest(),
    )
    um2 = repo.add_message(chat_id=chat["id"], role="user", content="se levanta abriendo las manos", input_asset_id=img_asset["id"])
    am2 = repo.add_message(chat_id=chat["id"], role="assistant", content="Clip 1 listo.")
    g2 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=um2["id"],
        modality="video",
        mode="video",
        brain_provider="ollama",
        brain_model="mock-coherence-llm",
        profile_id="video_wan22",
        engine_name="comfyui_wan22_a14b",
        input_asset_id=img_asset["id"],
    )
    repo.update_generation(
        g2["id"],
        status="completed",
        assistant_message_id=am2["id"],
        positive_prompt="Radiant orange flames erupt vividly from both palms as she stands smiling on the stones.",
        output_asset_id=clip1_asset["id"],
        params={
            "modality": "video",
            "video_mode": "i2v",
            "width": 448,
            "height": 768,
            "fps": 16,
            "frames": 49,
            "scene_context": "Barefoot woman with translucent pink wings standing on a sunlit cobblestone courtyard.",
        },
        completed=True,
    )

    # Lineage for video continuation MUST use Clip 1's clean scene_context, NEVER its old flames action!
    lineage = repo.get_asset_scene_lineage(clip1_asset["id"])
    combined_ctx = lineage["combined_scene_prompt"] or ""
    assert "LATEST VISUAL STATE (identity & setting only)" in combined_ctx
    assert "translucent pink wings" in combined_ctx
    assert "radiant orange flames" not in combined_ctx.lower()

    # Hop 3: Continuation with typo 'ahora sale bolando'
    # Pass 1 ignores flying (walking/talking) -> rejected by flight coherence guard!
    # Pass 2 renders decisive real-time takeoff into the sky -> accepted cleanly!
    llm = ScriptedLLM(
        responses=[
            (
                '{"scene_context": "Barefoot woman with translucent pink wings on sunlit courtyard.", '
                '"positive_prompt": "She walks forward calmly along the stone courtyard speaking softly with a warm smile.", '
                '"negative_prompt": "blurry", "edit_instruction": "Walking and talking.", '
                '"assistant_reply": "Continuando.", "reasoning": "No vuela."}'
            ),
            (
                '{"scene_context": "Barefoot woman with translucent pink wings on sunlit courtyard.", '
                '"positive_prompt": "With vigorous wingbeats at natural real-time speed, the barefoot woman '
                'pushes off the cobblestones, lifts off the ground completely, and takes off soaring upward '
                'into the sunlit sky as the camera tilts up smoothly to follow her flight.", '
                '"negative_prompt": "blurry", "edit_instruction": "Take off flying rapidly upward into the sky.", '
                '"assistant_reply": "Continuando escena: el personaje despega volando hacia el cielo.", '
                '"reasoning": "Despegue energético en tiempo real sin bloquear fondo ni cámara."}'
            ),
        ],
        supports_vision=False,
    )
    engine = StubVideoEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        ollama_client=llm,
        image_engine=engine,
    )

    result = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="ahora sale bolando",
        modality="video",
        input_asset_id=clip1_asset["id"],
        quality_preset="fast",
    )

    assert len(llm.calls) == 2  # Pass 1 lacked flying cues -> automatically repaired!
    sys_prompt = llm.calls[0][0].content
    assert "PRIORITY #1 — EXECUTE THE USER'S NEW NEXT ACTION" in sys_prompt
    assert "MANDATORY DYNAMIC LOCOMOTION / FLIGHT ACTION RULE" in sys_prompt
    assert "MANDATORY REAL-TIME SPEED RULE" in sys_prompt
    assert "radiant orange flames" not in sys_prompt.lower()

    executed_plan = engine.plans[0]
    assert executed_plan.interpreted_spanish.lower() == "ahora sale volando"
    pos_low = executed_plan.positive_prompt.lower()
    assert "takes off" in pos_low and "into the sunlit sky" in pos_low
    assert "subtle rhythmic body sway" not in pos_low
    assert "completely static background" not in pos_low
    assert "locked-off static camera" not in pos_low
    assert "flames" not in pos_low
    assert result.generation["params"]["is_continuation"] is True


def test_auto_mask_box_validation_rendering_and_global_edit_detection(tmp_path: Path) -> None:
    # 1. Valid localized boxes (including Qwen-VL dict format) accepted; full-frame & specks rejected
    feet_boxes = validate_auto_mask_boxes([[84, 670, 290, 823], [98, 785, 290, 967]])
    assert feet_boxes == [[84, 670, 290, 823], [98, 785, 290, 967]]
    assert validate_auto_mask_boxes([{"bbox_2d": [450, 128, 607, 259]}]) == [[450, 128, 607, 259]]
    assert validate_auto_mask_boxes([[0, 0, 990, 990]]) == []  # >48% whole-image mask rejected
    assert validate_auto_mask_boxes([[10, 10, 18, 18]]) == []  # tiny degenerate speck rejected

    # 2. Temporary mask PNG matches exact original dimensions, locks unmasked area to black, and cleans up
    temp_dir = tmp_path / "temp_masks"
    seen_path: Path | None = None
    with temporary_auto_mask(feet_boxes, image_size=(1600, 1120), temp_dir=temp_dir) as mask_path:
        seen_path = mask_path
        assert mask_path.exists()
        with Image.open(mask_path) as m_img:
            assert m_img.size == (1600, 1120)
            # Inside foot box -> white (255, 255, 255)
            assert m_img.getpixel((300, 840)) == (255, 255, 255)
            # Far outside foot box (face/upper right) -> black (0, 0, 0)
            assert m_img.getpixel((1200, 250)) == (0, 0, 0)
    assert seen_path is not None and not seen_path.exists()

    # 3. Global vs localized edit classification
    assert is_global_image_edit("los dedos de pies saliern deforme") is False
    assert is_global_image_edit("agrega unos lentes de sol negros") is False
    assert is_global_image_edit("quita el vaso de la mesa") is False
    assert is_global_image_edit("cambia el fondo a una playa al atardecer") is True
    assert is_global_image_edit("que se prenda en llamas") is True
    assert is_global_image_edit("hazlo de noche con lluvia") is True
    assert is_global_image_edit("conviértela en estilo anime") is True

    # 4. Router recognizes nude source scene lineage even if follow-up only says 'los dedos de pies salieron deformes'
    ollama_models = [
        {"id": "qwen3-vl:8b-instruct", "supports_vision": True, "size_bytes": 6_200_000_000},
        {"id": "huihui_ai/qwen3-abliterated:8b", "supports_vision": False, "size_bytes": 5_000_000_000},
    ]
    route = resolve_autonomous_route(
        user_prompt="los dedos de pies saliern deforme",
        has_input_image=True,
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
        source_scene_prompt="Full-length Asian woman reclining nude on a bare mattress in a simple bedroom.",
    )
    assert route.image_engine == "sdxl_checkpoint"
    assert route.brain_model == "qwen3-vl:8b-instruct"
    assert route.fallback_brain_model == "huihui_ai/qwen3-abliterated:8b"
    assert "quirúrgico VLM" in route.reason


async def test_vlm_auto_mask_surgical_inpaint_preserves_image_and_upgrades_engine(
    tmp_path: Path,
) -> None:
    models_dir = tmp_path / "models"
    for sub in ("checkpoints", "unet", "diffusion_models", "text_encoders", "vae", "loras"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        default_brain_provider="ollama",
        ollama_default_model="qwen3-vl:8b-instruct",
        sdxl_default_checkpoint="photoreal.safetensors",
    )
    settings.ensure_data_dirs()
    (models_dir / "checkpoints" / "photoreal.safetensors").write_bytes(b"sdxl")
    (models_dir / "unet" / settings.flux_kontext_unet).write_bytes(b"flux")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    vram = FakeVRAM(settings)
    chat = repo.create_chat(
        title="Surgical Auto-Mask Edit",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )

    # Seed a 1600x1120 parent image (nude reclining figure)
    src_path = settings.outputs_dir / "nude_1600x1120.png"
    Image.new("RGB", (1600, 1120), (210, 195, 180)).save(src_path)
    src_bytes = src_path.read_bytes()
    src_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/nude_1600x1120.png",
        original_filename="nude_1600x1120.png",
        mime_type="image/png",
        width=1600,
        height=1120,
        size_bytes=len(src_bytes),
        sha256=hashlib.sha256(src_bytes).hexdigest(),
    )
    um0 = repo.add_message(chat_id=chat["id"], role="user", content="mujer cuerpo completo desnuda")
    am0 = repo.add_message(chat_id=chat["id"], role="assistant", content="Imagen generada.")
    g0 = repo.create_generation(
        chat_id=chat["id"],
        user_message_id=um0["id"],
        modality="image",
        mode="t2i",
        brain_provider="ollama",
        brain_model="huihui_ai/qwen3-abliterated:8b",
        profile_id="realism",
        engine_name="comfyui_sdxl",
    )
    repo.update_generation(
        g0["id"],
        status="completed",
        assistant_message_id=am0["id"],
        positive_prompt="Full-length Asian woman reclining nude on a bare mattress in a simple bedroom.",
        output_asset_id=src_asset["id"],
        params={"width": 1280, "height": 896, "actual_width": 1600, "actual_height": 1120},
        completed=True,
    )

    class AutoMaskSpyEngine(BaseMediaEngine):
        modality = "image"
        engine_name = "comfyui_sdxl"

        def __init__(self) -> None:
            self.calls: list[tuple[PromptPlan, Path | None, tuple[int, int] | None]] = []

        async def health(self) -> EngineHealthStatus:
            return EngineHealthStatus(
                engine_name=self.engine_name,
                modality="image",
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
            mask_size: tuple[int, int] | None = None
            if mask_image_path is not None:
                assert mask_image_path.exists()
                with Image.open(mask_image_path) as m:
                    mask_size = m.size
            self.calls.append((plan, mask_image_path, mask_size))
            out_w, out_h = (1600, 1120) if mask_size == (1600, 1120) else (1024, 1024)
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / f"{generation_id}.png"
            Image.new("RGB", (out_w, out_h), (210, 195, 180)).save(out)
            raw = out.read_bytes()
            return MediaExecutionResult(
                modality="image",
                mode="edit",
                engine_name="comfyui_sdxl" if plan.image_engine == "sdxl_checkpoint" else "comfyui_flux_kontext",
                checkpoint_name=plan.checkpoint_name,
                output_path=out,
                relative_path=f"outputs/{out.name}",
                mime_type="image/png",
                width=out_w,
                height=out_h,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id="automask-001",
                duration_ms=250,
            )

        async def interrupt(self) -> bool:
            return True

        async def free_memory(self) -> bool:
            return True

    class VisionEditLLM(ScriptedLLM):
        async def list_models(self) -> list[LLMModelInfo]:
            return [
                LLMModelInfo(
                    id="qwen3-vl:8b-instruct",
                    provider="ollama",
                    display_name="qwen3-vl:8b-instruct",
                    supports_vision=True,
                )
            ]

    # Case A: Unmasked feet repair -> VLM auto-mask -> SDXL Masked Inpaint at 1600x1120 (0% drift outside mask!)
    # Case B: Unmasked SFW sunglasses addition -> initially routed to FLUX Kontext -> VLM returns localized box ->
    #         upgraded seamlessly to SDXL Masked Inpaint with full SDXL CFG 5.5 recipe!
    llm = VisionEditLLM(
        responses=[
            (
                '{"scene_context": "Asian woman reclining nude on a white mattress in a minimalist bedroom.", '
                '"positive_prompt": "Keep the exact woman and bedroom unchanged; fix both bare feet cleanly.", '
                '"negative_prompt": "blurry", '
                '"edit_instruction": "Repair deformed toes on both bare feet.", '
                '"edit_region_boxes": [[84, 670, 290, 823], [98, 785, 290, 967]], '
                '"edit_region_label": "feet and toes", '
                '"edit_region_prompt": "Realistic bare Asian woman feet with five natural well-proportioned toes '
                'per foot resting on white mattress under soft window daylight, matching skin tone.", '
                '"assistant_reply": "Corrigiendo únicamente los dedos de los pies manteniendo el resto intacto.", '
                '"reasoning": "Máscara automática sobre ambos pies."}'
            ),
            (
                '{"scene_context": "Portrait of a woman standing in a bright courtyard.", '
                '"positive_prompt": "Keep the exact same woman and background unchanged; add black sunglasses.", '
                '"negative_prompt": "blurry", '
                '"edit_instruction": "Add sleek black sunglasses over her eyes.", '
                '"edit_region_boxes": [[450, 128, 607, 259]], '
                '"edit_region_label": "sunglasses", '
                '"edit_region_prompt": "Sleek black aviator sunglasses with thin metallic frames resting naturally '
                'on the bridge of her nose, soft daylight reflections on lenses.", '
                '"assistant_reply": "Agregando lentes de sol negros únicamente sobre los ojos.", '
                '"reasoning": "Máscara automática sobre ojos y nariz."}'
            ),
        ],
        supports_vision=True,
    )
    spy = AutoMaskSpyEngine()
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=vram,
        ollama_client=llm,
        lmstudio_client=llm,
        image_engine=spy,
    )

    res_feet = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="los dedos de pies saliern deforme",
        input_asset_id=src_asset["id"],
        auto_route=True,
        quality_preset="quality",
    )
    plan_a, mask_path_a, mask_size_a = spy.calls[0]
    assert mask_path_a is not None
    assert not mask_path_a.exists()  # temp auto-mask cleaned up automatically!
    assert mask_size_a == (1600, 1120)
    assert plan_a.image_engine == "sdxl_checkpoint"
    assert plan_a.params.denoise == 0.82
    assert plan_a.params.detailer_mode == "off"
    assert plan_a.params.use_fast_lora is False
    assert "five natural well-proportioned toes" in plan_a.positive_prompt.lower()
    assert "solo single person" not in plan_a.positive_prompt.lower()
    assert "extra head" in plan_a.negative_prompt.lower()
    assert "polydactyly" in plan_a.negative_prompt.lower()
    assert res_feet.generation["params"]["auto_masked"] is True
    assert res_feet.generation["params"]["masked_inpaint"] is True
    assert res_feet.generation["params"]["auto_mask_label"] == "feet and toes"
    assert (res_feet.output_asset["width"], res_feet.output_asset["height"]) == (1600, 1120)

    # Case B: SFW asset without nude context starts on FLUX Kontext, upgrades cleanly to SDXL Masked Inpaint!
    sfw_path = settings.outputs_dir / "sfw_1024.png"
    Image.new("RGB", (1024, 1024), (120, 140, 160)).save(sfw_path)
    sfw_bytes = sfw_path.read_bytes()
    sfw_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/sfw_1024.png",
        original_filename="sfw_1024.png",
        mime_type="image/png",
        width=1024,
        height=1024,
        size_bytes=len(sfw_bytes),
        sha256=hashlib.sha256(sfw_bytes).hexdigest(),
    )
    res_glasses = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="agrega unos lentes de sol negros",
        input_asset_id=sfw_asset["id"],
        auto_route=True,
        quality_preset="fast",
    )
    plan_b, mask_path_b, mask_size_b = spy.calls[1]
    assert mask_path_b is not None and not mask_path_b.exists()
    assert mask_size_b == (1024, 1024)
    assert plan_b.image_engine == "sdxl_checkpoint"
    assert plan_b.params.guidance == 5.5
    assert plan_b.params.sampler_name == "dpmpp_2m"
    assert plan_b.params.denoise == 0.78
    assert plan_b.params.use_fast_lora is False
    assert "sunglasses" in plan_b.positive_prompt.lower()
    assert res_glasses.generation["params"]["auto_masked"] is True
    assert list(settings.temp_dir.glob("kronos_automask_*.png")) == []



