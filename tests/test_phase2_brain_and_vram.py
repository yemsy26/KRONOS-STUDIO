"""Phase 2 unit tests: profiles, JSON extraction/repair, Ollama/LM Studio contracts, VRAM guardrails."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from backend.config import Settings
from backend.core.profiles import get_profile, list_profiles
from backend.core.vram_manager import (
    GpuTelemetry,
    InsufficientMemoryError,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.llm import (
    AUTO_PROFILE_ID,
    BaseLLMClient,
    ChatMessageInput,
    GenerationParams,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    LMStudioClient,
    OllamaClient,
    PromptTranslationError,
    PromptTranslator,
    detect_framing_intent,
    detect_posture,
    encode_image_for_vlm,
    extract_json_object,
    normalize_user_prompt,
    resolve_auto_profile,
    strip_thinking_tags,
    validate_english_visual_prompt,
)
from backend.llm.agent_guard import looks_like_english_only, sanitize_spanish_proofread


class FakeLLMClient(BaseLLMClient):
    provider = "lmstudio"

    def __init__(self, responses: list[str], *, supports_vision: bool = True) -> None:
        self._responses = list(responses)
        self._supports_vision = supports_vision
        self.calls: list[list[ChatMessageInput]] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="lmstudio", online=True, base_url="http://mock")

    async def list_models(self) -> list[LLMModelInfo]:
        return [
            LLMModelInfo(
                id="mock-vlm",
                provider="lmstudio",
                display_name="Mock VLM",
                supports_vision=self._supports_vision,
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
        self.calls.append(messages)
        content = self._responses.pop(0)
        return LLMResponse(
            provider="lmstudio",
            model=model_id,
            content=content,
            duration_ms=42,
            context_length=context_length or 8192,
        )

    async def unload_all(self) -> bool:
        return True


def test_all_six_profiles_registered_and_validated() -> None:
    profiles = list_profiles()
    ids = [p.id for p in profiles]
    assert ids == [
        "realism",
        "anime",
        "real_to_anime",
        "anime_to_real",
        "objects_apparel",
        "enhance_fix",
    ]
    assert get_profile("real_to_anime").recommended_mode == "edit"
    with pytest.raises(ValueError):
        get_profile("nonexistent_profile")


def test_strip_thinking_and_extract_json_variants() -> None:
    raw = (
        "<think>Thinking about lighting and framing...</think>\n"
        "```json\n"
        '{"positive_prompt": "A cinematic portrait of a cyclist at dusk", "width": 1024,}\n'
        "```"
    )
    cleaned, thoughts = strip_thinking_tags(raw)
    assert "Thinking about lighting" in thoughts
    assert "<think>" not in cleaned

    parsed = extract_json_object(raw)
    assert parsed["width"] == 1024
    assert "cyclist" in parsed["positive_prompt"]

    with pytest.raises(PromptTranslationError):
        extract_json_object("No JSON object anywhere here.")


def test_generation_params_snapping_and_clamping() -> None:
    params = GenerationParams(width=1030, height=400, steps=99, guidance=15.0, seed=12345)
    assert params.width == 1024  # snapped to multiple of 16
    assert params.height == 512  # clamped minimum
    assert params.steps == 40
    assert params.guidance == 12.0
    assert params.seed == 12345


def test_encode_image_for_vlm_resizes_large_image(tmp_path: Path) -> None:
    src = tmp_path / "large.png"
    Image.new("RGBA", (2400, 1600), (200, 40, 40, 255)).save(src)
    b64, mime = encode_image_for_vlm(src, max_edge=1024)
    assert mime == "image/jpeg"
    assert len(b64) > 100


async def test_prompt_translator_repairs_malformed_json_and_handles_edit(tmp_path: Path) -> None:
    img = tmp_path / "photo.png"
    Image.new("RGB", (640, 640), (30, 60, 180)).save(img)

    fake = FakeLLMClient(
        responses=[
            "I will return invalid json: {broken",
            (
                '{"positive_prompt": "Convert the portrait to crisp modern anime style while '
                'preserving the subject face, pose, and blue studio backdrop.", '
                '"negative_prompt": "blurry, altered identity", '
                '"edit_instruction": "Transform real portrait into anime preserving identity.", '
                '"assistant_reply": "Convirtiendo tu foto a estilo anime conservando rasgos.", '
                '"reasoning": "Preserved blue background and facial geometry.", '
                '"width": 1024, "height": 1024, "steps": 20, "guidance": 2.5, "seed": null}'
            ),
        ],
        supports_vision=True,
    )
    translator = PromptTranslator()
    plan = await translator.translate(
        client=fake,
        model_id="mock-vlm",
        user_prompt="Pásala a anime conservando el rostro",
        profile_id="real_to_anime",
        input_image_path=img,
    )

    assert len(fake.calls) == 2  # initial + 1 repair retry
    assert plan.mode == "edit"
    assert plan.used_vision is True
    assert plan.params.seed > 0
    assert "anime" in plan.positive_prompt.lower()
    assert plan.edit_instruction != ""


async def test_prompt_translator_raises_after_unrecoverable_json() -> None:
    fake = FakeLLMClient(responses=["not json", "still not json"])
    translator = PromptTranslator()
    with pytest.raises(PromptTranslationError):
        await translator.translate(
            client=fake,
            model_id="mock-vlm",
            user_prompt="Un gato en París",
            profile_id="realism",
        )


async def test_lmstudio_enforces_8192_context_reload_when_loaded_at_65536(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(lmstudio_context_length=8192)
    client = LMStudioClient(settings=settings)

    commands_executed: list[tuple[str, ...]] = []
    ps_states = [
        # Initial check: loaded with 65536 context (must force unload + reload!)
        [{"modelKey": "qwen3.6-35b-a3b", "identifier": "qwen3.6-35b-a3b", "contextLength": 65536}],
        # After unload polling
        [],
        # After load verification: loaded at 8192
        [{"modelKey": "qwen3.6-35b-a3b", "identifier": "qwen3.6-35b-a3b", "contextLength": 8192}],
    ]

    async def fake_run_lms(*args: str, timeout: float = 30.0) -> tuple[int, str, str]:
        commands_executed.append(args)
        return 0, "ok", ""

    async def fake_ps() -> list[dict[str, Any]]:
        return ps_states.pop(0) if ps_states else []

    monkeypatch.setattr(client, "_run_lms", fake_run_lms)
    monkeypatch.setattr(client, "_get_loaded_ps", fake_ps)

    result = await client.ensure_model_loaded("qwen3.6-35b-a3b")
    assert result["reloaded"] is True
    assert result["context_length"] == 8192
    assert ("unload", "--all") in commands_executed
    assert any(cmd[0] == "load" and "-c" in cmd and "8192" in cmd for cmd in commands_executed)


async def test_ollama_chat_forces_keep_alive_zero_and_ctx_limit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path == "/api/tags":
            return httpx.Response(
                200,
                json={
                    "models": [
                        {
                            "name": "qwen2.5vl:7b",
                            "size": 5_000_000_000,
                            "digest": "abc",
                            "details": {"family": "qwen25vl", "parameter_size": "7B"},
                        }
                    ]
                },
            )
        if path == "/api/ps":
            return httpx.Response(200, json={"models": []})
        if path == "/api/show":
            return httpx.Response(200, json={"capabilities": ["completion", "vision"]})
        if path == "/api/chat":
            import json

            captured_payloads.append(json.loads(request.content.decode("utf-8")))
            return httpx.Response(
                200,
                json={
                    "message": {"role": "assistant", "content": '{"positive_prompt": "test"}'},
                    "prompt_eval_count": 10,
                    "eval_count": 15,
                },
            )
        return httpx.Response(404)

    transport = httpx.MockTransport(handler)
    real_async_client = httpx.AsyncClient

    def patched_client(*args: Any, **kwargs: Any) -> httpx.AsyncClient:
        kwargs["transport"] = transport
        return real_async_client(*args, **kwargs)

    monkeypatch.setattr(httpx, "AsyncClient", patched_client)

    client = OllamaClient(
        Settings(_env_file=None, ollama_base_url="http://mock-ollama", lmstudio_context_length=8192)
    )
    resp = await client.chat(
        model_id="qwen2.5vl:7b",
        messages=[ChatMessageInput(role="user", content="Hola")],
        context_length=32768,  # must be clamped to 8192
    )
    assert resp.provider == "ollama"
    assert len(captured_payloads) == 1
    assert captured_payloads[0]["keep_alive"] == 0
    assert captured_payloads[0]["options"]["num_ctx"] == 8192


async def test_vram_manager_raises_when_memory_thresholds_not_met(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    settings = Settings(
        vram_min_free_mb_for_comfy=5500,
        ram_min_free_mb_for_comfy=6000,
        vram_release_poll_timeout_sec=1,
    )
    mgr = VRAMManager(settings=settings)

    low_snap = MemorySnapshot(
        gpu=GpuTelemetry(
            available=True, name="RTX 4060", vram_total_mb=8188, vram_used_mb=6500, vram_free_mb=1688
        ),
        ram=RamTelemetry(
            ram_total_mb=32471, ram_used_mb=29000, ram_available_mb=3471, ram_percent=89.3
        ),
    )

    async def fake_release(target: str) -> MemoryReleaseResult:
        return MemoryReleaseResult(
            target=target,  # type: ignore[arg-type]
            released=True,
            duration_ms=10,
            before=low_snap,
            after=low_snap,
        )

    monkeypatch.setattr(mgr, "release_lmstudio", lambda: fake_release("lmstudio"))
    monkeypatch.setattr(mgr, "release_ollama", lambda: fake_release("ollama"))
    monkeypatch.setattr(mgr, "get_snapshot", lambda: _async_return(low_snap))

    with pytest.raises(InsufficientMemoryError):
        await mgr.prepare_for_comfyui(enforce_thresholds=True)


async def test_rejects_spanish_meta_prompt_and_enforces_portrait_full_body() -> None:
    assert detect_framing_intent("una chica asiatica cuerpo completo en una playa") == ("full_body", True)
    assert detect_framing_intent("retrato vertical 9:16 de un músico") == ("portrait", False)
    assert detect_framing_intent("paisaje amplio horizontal 16:9 al amanecer") == ("landscape", False)
    assert validate_english_visual_prompt(
        "Generaré una imagen de una joven asiática de cuerpo completo en una playa."
    ) is not None
    assert validate_english_visual_prompt(
        "Wide-angle distant full-length photograph of a young East Asian woman standing barefoot on sand."
    ) is None

    fake = FakeLLMClient(
        responses=[
            # Reproduce exact GEN #3 failure: Spanish meta-text + hallucinated 512x512 & 40 steps
            (
                '{"positive_prompt": "Generaré una imagen de una joven asiática de cuerpo completo en una playa.", '
                '"width": 512, "height": 512, "steps": 40}'
            ),
            # Repair pass returns valid English without front-loaded wide framing or DSLR cue
            (
                '{"positive_prompt": "A young East Asian woman standing on sunny golden beach sand near ocean waves.", '
                '"negative_prompt": "anime, cartoon, cropped legs", '
                '"edit_instruction": "", '
                '"assistant_reply": "Generando fotografía real de cuerpo completo en la playa.", '
                '"reasoning": "Encuadre vertical completo."}'
            ),
        ]
    )
    translator = PromptTranslator()
    plan = await translator.translate(
        client=fake,
        model_id="mock-vlm",
        user_prompt="una chica asiatica cuerpo completo en una playa",
        profile_id="realism",
        quality_preset="fast",
    )

    assert len(fake.calls) == 2  # rejected Spanish pass 1 and repaired cleanly
    assert plan.params.width == 704
    assert plan.params.height == 1280  # 9:16 full_body canvas for FLUX.1 Kontext
    assert plan.params.steps == 14  # fast FLUX preset enforced, NOT hallucinated 40
    assert plan.params.scheduler == "beta"
    assert plan.params.guidance == 3.3  # realism T2I guidance
    assert plan.positive_prompt.lower().startswith("distant wide full-body shot, full head")
    assert "ample headroom" in plan.positive_prompt.lower()
    assert "feet" in plan.positive_prompt.lower()
    assert "dslr photograph" in plan.positive_prompt.lower()
    # Ensure few-shot clichés were removed from system prompt
    sys_text = fake.calls[0][0].content.lower()
    assert "sweat-kissed" not in sys_text
    assert "4 meters away" not in sys_text

    # Verify quality preset maps full_body to 768x1344
    fake_q = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Wide-angle 24mm distant full-length DSLR photograph of an architect standing '
                'inside a bright modern studio with sneakers resting on the polished concrete floor.", '
                '"negative_prompt": "cropped legs", "edit_instruction": "", '
                '"assistant_reply": "Generando retrato de cuerpo completo.", "reasoning": "Encuadre 9:16."}'
            )
        ]
    )
    plan_q = await translator.translate(
        client=fake_q,
        model_id="mock-vlm",
        user_prompt="una arquitecta cuerpo completo en un estudio moderno",
        profile_id="realism",
        quality_preset="quality",
    )
    assert (plan_q.params.width, plan_q.params.height) == (768, 1344)
    assert plan_q.params.steps == 26


async def test_full_body_posture_coherence_for_lying_and_seated() -> None:
    # Lying / bed full-body -> landscape aspect + NO "standing" or "visible floor" contradiction
    assert detect_posture("una mujer cuerpo completo acostada en la cama") == "lying"
    assert detect_framing_intent("una mujer cuerpo completo acostada en la cama") == ("landscape", True)

    fake_bed = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Candid photograph of an Asian woman lying relaxed on a sunlit white linen bed '
                'inside a minimalist bedroom, warm morning light through sheer curtains, natural skin texture.", '
                '"negative_prompt": "anime, cropped", "edit_instruction": "", '
                '"assistant_reply": "Generando fotografía de cuerpo completo recostada en la cama.", '
                '"reasoning": "Encuadre horizontal acorde a postura recostada."}'
            )
        ]
    )
    translator = PromptTranslator()
    plan_bed = await translator.translate(
        client=fake_bed,
        model_id="mock-vlm",
        user_prompt="mujer asiatica cuerpo completo en la cama",
        profile_id="realism",
        quality_preset="fast",
    )
    assert (plan_bed.params.width, plan_bed.params.height) == (1152, 768)
    assert "standing" not in plan_bed.positive_prompt.lower()
    assert "visible floor" not in plan_bed.positive_prompt.lower()
    assert "reclining" in plan_bed.positive_prompt.lower()

    # Seated full-body -> portrait aspect (768x1152) + NO "standing"
    assert detect_posture("una mujer cuerpo completo sentada en un sofá") == "seated"
    assert detect_framing_intent("una mujer cuerpo completo sentada en un sofá") == ("portrait", True)

    fake_seat = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Natural DSLR photograph of a woman sitting comfortably on a leather sofa '
                'reading a book inside a warm living room.", '
                '"negative_prompt": "anime, cropped", "edit_instruction": "", '
                '"assistant_reply": "Generando fotografía sentada de cuerpo completo.", '
                '"reasoning": "Encuadre vertical 2:3 para postura sentada."}'
            )
        ]
    )
    plan_seat = await translator.translate(
        client=fake_seat,
        model_id="mock-vlm",
        user_prompt="una mujer cuerpo completo sentada en un sofá",
        profile_id="realism",
        quality_preset="fast",
    )
    assert (plan_seat.params.width, plan_seat.params.height) == (768, 1152)
    assert "standing" not in plan_seat.positive_prompt.lower()
    assert "seated" in plan_seat.positive_prompt.lower()

    # Explicit vertical + lying keeps vertical canvas without injecting "standing"
    assert detect_framing_intent("mujer cuerpo completo en la cama vertical") == ("full_body", True)
    fake_vert_bed = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Natural DSLR photograph of a woman lying on a bed seen from above.", '
                '"negative_prompt": "anime", "edit_instruction": "", '
                '"assistant_reply": "Generando escena vertical recostada.", "reasoning": "Vertical explícito."}'
            )
        ]
    )
    plan_vb = await translator.translate(
        client=fake_vert_bed,
        model_id="mock-vlm",
        user_prompt="mujer cuerpo completo en la cama vertical",
        profile_id="realism",
        quality_preset="fast",
    )
    assert (plan_vb.params.width, plan_vb.params.height) == (704, 1280)
    assert "standing" not in plan_vb.positive_prompt.lower()

    # SDXL full_body uses native 9:16 bucket 768x1344 (1.03 MP, preventing >1.05 MP limb-splitting)
    fake_sdxl = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Candid outdoor photograph of an Asian woman standing in a sunlit garden.", '
                '"negative_prompt": "anime, blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando retrato SDXL cuerpo completo.", "reasoning": "768x1344 SDXL."}'
            ),
            (
                '{"positive_prompt": "Candid outdoor photograph of an Asian woman standing in a sunlit garden.", '
                '"negative_prompt": "anime, blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando retrato SDXL máxima.", "reasoning": "768x1344 SDXL."}'
            ),
        ]
    )
    plan_sdxl_fast = await translator.translate(
        client=fake_sdxl,
        model_id="mock-vlm",
        user_prompt="mujer asiatica cuerpo completo en un jardin",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
    )
    assert (plan_sdxl_fast.params.width, plan_sdxl_fast.params.height) == (768, 1344)
    assert "full head, face and feet" in plan_sdxl_fast.positive_prompt.lower()
    assert "ample headroom" in plan_sdxl_fast.positive_prompt.lower()
    for guard in ("cropped head", "headless", "out of frame", "close-up", "cut-off legs", "waist-up"):
        assert guard in plan_sdxl_fast.negative_prompt.lower()

    plan_sdxl_qual = await translator.translate(
        client=fake_sdxl,
        model_id="mock-vlm",
        user_prompt="mujer asiatica cuerpo completo en un jardin",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        quality_preset="quality",
    )
    assert (plan_sdxl_qual.params.width, plan_sdxl_qual.params.height) == (768, 1344)
    assert plan_sdxl_qual.params.steps == 30
    assert plan_sdxl_qual.params.sampler_name == "dpmpp_2m_sde_gpu"
    assert plan_sdxl_qual.params.pag_scale == 2.5
    assert plan_sdxl_qual.params.hires_polish is True


async def test_sdxl_scoped_guards_adaptive_denoise_and_unclosed_think(tmp_path: Path) -> None:
    # 1. Unclosed <think> tag is stripped safely without losing preceding content
    cleaned, thought = strip_thinking_tags('{"ok": true}\n<think>unfinished thought')
    assert cleaned == '{"ok": true}'
    assert "unfinished thought" in thought

    # 2. SDXL close-up / object prompt must NOT ban 'close-up' or 'cropped head'
    fake_obj = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "Macro studio photograph of a brushed steel mechanical wristwatch '
                'resting on dark slate, crisp reflections and fine dial gears.", '
                '"negative_prompt": "blurry, cgi gloss", "edit_instruction": "", '
                '"assistant_reply": "Generando primer plano de reloj en SDXL.", "reasoning": "Objeto macro."}'
            )
        ]
    )
    translator = PromptTranslator()
    plan_obj = await translator.translate(
        client=fake_obj,
        model_id="mock-vlm",
        user_prompt="primer plano de un reloj mecánico de acero",
        profile_id="objects_apparel",
        image_engine="sdxl_checkpoint",
        quality_preset="balanced",
    )
    assert (plan_obj.params.width, plan_obj.params.height) == (1024, 1024)
    assert plan_obj.params.steps == 26
    assert plan_obj.params.sampler_name == "dpmpp_2m_sde_gpu"
    assert plan_obj.params.pag_scale == 2.0
    assert plan_obj.params.hires_polish is False
    assert "close-up" not in plan_obj.negative_prompt.lower()
    assert "cropped head" not in plan_obj.negative_prompt.lower()
    assert "watermark" in plan_obj.negative_prompt.lower()

    # 3. SDXL Img2Img adaptive denoise per profile (enhance_fix=0.38, objects=0.55, real_to_anime=0.72)
    ref_img = tmp_path / "ref.png"
    Image.new("RGB", (512, 512), (80, 120, 160)).save(ref_img)
    expected_denoise = {
        "enhance_fix": 0.38,
        "objects_apparel": 0.55,
        "real_to_anime": 0.72,
    }
    for prof_id, exp_denoise in expected_denoise.items():
        fake_edit = FakeLLMClient(
            responses=[
                (
                    '{"positive_prompt": "Preserve the exact subject, face, pose, and lighting while '
                    'enhancing sharp facial clarity and natural hands.", '
                    '"negative_prompt": "blurry, distorted hands", '
                    '"edit_instruction": "Refine clarity and hands conservatively.", '
                    '"assistant_reply": "Editando imagen.", "reasoning": "Denoise por perfil."}'
                )
            ],
            supports_vision=False,
        )
        plan_ed = await translator.translate(
            client=fake_edit,
            model_id="mock-vlm",
            user_prompt="mejora el rostro y las manos",
            profile_id=prof_id,
            image_engine="sdxl_checkpoint",
            input_image_path=ref_img,
            quality_preset="fast",
        )
        assert plan_ed.params.denoise == exp_denoise
        assert plan_ed.used_vision is False
        assert "NO-VISION EDIT MODE" in fake_edit.calls[0][0].content


async def test_detailer_mode_resolution_rules(tmp_path: Path) -> None:
    translator = PromptTranslator()
    ref_img = tmp_path / "portrait.png"
    Image.new("RGB", (512, 512), (100, 100, 120)).save(ref_img)

    valid_json = (
        '{"positive_prompt": "Natural editorial DSLR photograph of an architect in a studio '
        'with soft daylight and sharp detail.", "negative_prompt": "blurry", '
        '"edit_instruction": "", "assistant_reply": "Generando.", "reasoning": "Prueba."}'
    )

    async def _run(**kwargs: Any) -> Any:
        fake = FakeLLMClient(responses=[valid_json])
        return await translator.translate(client=fake, model_id="mock-vlm", **kwargs)

    # 1. Option 2: Off by default in ALL T2I presets (fast, balanced, quality) for both SDXL & FLUX
    for engine_id in ("sdxl_checkpoint", "flux_kontext"):
        for preset_id in ("fast", "balanced", "quality"):
            plan_def = await _run(
                user_prompt="retrato realista de una arquitecta",
                profile_id="realism",
                image_engine=engine_id,
                quality_preset=preset_id,
                param_overrides={"detailer_mode": "off"},
            )
            assert plan_def.params.detailer_mode == "off"

    # 2. enhance_fix edit mode on SDXL automatically enables surgical face or face_hands detailing
    p_fix_face = await _run(
        user_prompt="mejora la nitidez del rostro y los ojos",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="fast",
    )
    assert p_fix_face.params.detailer_mode == "face"

    p_fix_hands = await _run(
        user_prompt="corrige el rostro y los dedos de las manos",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="fast",
    )
    assert p_fix_hands.params.detailer_mode == "face_hands"

    # 3. Explicit UI selection ('face' / 'face_hands') honored on any preset or engine
    p_explicit_sdxl = await _run(
        user_prompt="retrato cuerpo completo en estudio",
        profile_id="realism",
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
        param_overrides={"detailer_mode": "face"},
    )
    assert p_explicit_sdxl.params.detailer_mode == "face"

    p_explicit_flux = await _run(
        user_prompt="retrato de un pianista",
        profile_id="realism",
        image_engine="flux_kontext",
        quality_preset="fast",
        param_overrides={"detailer_mode": "face_hands"},
    )
    assert p_explicit_flux.params.detailer_mode == "face_hands"


async def test_foot_and_hand_anatomy_repair_guards_and_denoise(tmp_path: Path) -> None:
    translator = PromptTranslator()
    ref_img = tmp_path / "feet_ref.png"
    Image.new("RGB", (512, 512), (120, 110, 100)).save(ref_img)

    valid_json = (
        '{"positive_prompt": "Preserve the exact subject, pose, bed, and natural lighting while '
        'correcting the feet cleanly.", "negative_prompt": "blurry, watermark", '
        '"edit_instruction": "Fix foot anatomy while preserving the scene.", '
        '"assistant_reply": "Corrigiendo anatomía de pies.", "reasoning": "Ajuste anatómico."}'
    )

    # 1. Foot deformity fix in SDXL edit raises denoise to 0.62, injects foot anatomy positive/negative,
    #    and avoids face-only surgical bypass in enhance_fix.
    fake_foot = FakeLLMClient(responses=[valid_json], supports_vision=False)
    plan_foot = await translator.translate(
        client=fake_foot,
        model_id="mock-llm",
        user_prompt="debo de los pies salen mal formado",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="quality",
    )
    assert plan_foot.params.denoise == 0.62
    assert plan_foot.params.detailer_mode == "off"
    assert "five toes" in plan_foot.positive_prompt.lower()
    assert "natural foot anatomy" in plan_foot.positive_prompt.lower()
    neg_low = plan_foot.negative_prompt.lower()
    assert "extra toes" in neg_low
    assert "polydactyly" in neg_low
    assert "deformed foot" in neg_low

    # 2. Explicit hand deformity repair injects hand anatomy terms and raises denoise
    fake_hand = FakeLLMClient(responses=[valid_json], supports_vision=False)
    plan_hand = await translator.translate(
        client=fake_hand,
        model_id="mock-llm",
        user_prompt="corrige dedos extra de las manos mal formadas",
        profile_id="enhance_fix",
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="balanced",
    )
    assert plan_hand.params.denoise == 0.62
    assert plan_hand.params.detailer_mode == "face_hands"
    assert "five fingers" in plan_hand.positive_prompt.lower()
    assert "polydactyly" in plan_hand.negative_prompt.lower()


async def test_agentic_guard_auto_profile_anti_duplicate_and_hallucination_repair(
    tmp_path: Path,
) -> None:
    # 1. Typo normalization (prevents 'chiba' -> dog and 'otimo prime' omission)
    norm_chica, notes_1 = normalize_user_prompt("chiba rusa blanca en una pisina")
    assert norm_chica == "chica rusa blanca en una piscina"
    assert len(notes_1) == 2

    norm_prime, _ = normalize_user_prompt("tranforme otimo prime")
    assert "Optimus Prime" in norm_prime

    # 2. Auto profile router never routes T2I to edit-only profiles
    assert resolve_auto_profile("tranforme otimo prime", has_input_image=False) == "realism"
    assert resolve_auto_profile("personaje para niños estilo anime", has_input_image=False) == "anime"
    assert resolve_auto_profile("pásala a estilo anime", has_input_image=True) == "real_to_anime"
    assert resolve_auto_profile("corrige los dedos del pie", has_input_image=True) == "enhance_fix"
    assert (
        resolve_auto_profile("cambia el vestido a rojo", has_input_image=True, has_mask=True)
        == "objects_apparel"
    )

    translator = PromptTranslator()

    # 3. Single standing woman in SDXL auto-switches to vertical 832x1216 + solo + anti-duplicate negatives
    fake_single = FakeLLMClient(
        responses=[
            (
                '{"positive_prompt": "A young blonde woman standing beside a sunlit swimming pool, '
                'authentic natural lighting and realistic skin texture.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando retrato.", "reasoning": "Sujeto único."}'
            )
        ]
    )
    plan_single = await translator.translate(
        client=fake_single,
        model_id="mock-8b",
        user_prompt="mujer joven cuerpo delgado con pelo rubio en una pisina",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
    )
    assert plan_single.profile_id == "realism"
    assert (plan_single.params.width, plan_single.params.height) == (832, 1216)
    assert "solo" in plan_single.positive_prompt.lower()
    assert "two people" in plan_single.negative_prompt.lower()
    assert "2girls" in plan_single.negative_prompt.lower()

    # 4. HallucinationGuard rejects GEN #2 style forest/ignored-edit hallucination and triggers repair
    ref_img = tmp_path / "src.png"
    Image.new("RGB", (512, 512), (90, 90, 90)).save(ref_img)
    fake_halluc = FakeLLMClient(
        responses=[
            # Pass 1: reproduces exact GEN #2 failure (hallucinated forest + ignored edit)
            (
                '{"positive_prompt": "African-American woman stands barefoot on sunlit grass near forest edge, '
                'golden hour backlighting.", "negative_prompt": "blurry", '
                '"edit_instruction": "Enhance haze.", "assistant_reply": "Editando.", "reasoning": "Bad."}'
            ),
            # Pass 2 (repair): preserves computer room scene from SQLite Scene Memory + applies edit
            (
                '{"positive_prompt": "Solo young Asian woman standing nude inside the same computer room '
                'preserving her exact face, pose, and desk monitors unchanged, natural indoor lighting.", '
                '"negative_prompt": "clothing, blurry", "edit_instruction": "Remove clothing preserving room.", '
                '"assistant_reply": "Aplicando edición.", "reasoning": "Preserva escena original."}'
            ),
        ],
        supports_vision=False,
    )
    plan_repaired = await translator.translate(
        client=fake_halluc,
        model_id="mock-8b",
        user_prompt="quitar la ropa dejarla desnuda",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        source_scene_prompt="Candid photograph of a young Asian woman standing inside a computer room.",
        quality_preset="balanced",
    )
    assert len(fake_halluc.calls) == 2
    assert "VERIFIED ORIGINAL IMAGE SCENE" in fake_halluc.calls[0][0].content
    assert "computer room" in plan_repaired.positive_prompt.lower()
    assert "forest" not in plan_repaired.positive_prompt.lower()


async def test_spanish_typo_pre_translator_and_interpreted_spanish_chain() -> None:
    # 1. Stage 1 fixes keyboard omissions, insertions, transpositions, and common short visual typos
    noisy = "una mujerr jven rubia acostda en la cmaa cuerppo complto desndua"
    cleaned, notes = normalize_user_prompt(noisy)
    assert cleaned == "una mujer joven rubia acostada en la cama cuerpo completo desnuda"
    assert len(notes) == 7

    cleaned_edit, _ = normalize_user_prompt("cambia el vestdo asul por una chaquta en la cafetria")
    assert cleaned_edit == "cambia el vestido azul por una chaqueta en la cafeteria"

    cleaned_foot, _ = normalize_user_prompt("corije los ddos del pei que slen mal formdos")
    assert cleaned_foot == "corrige los dedos del pie que salen mal formados"

    # 2. Zero false-positive rewrites on valid Spanish minimal pairs, plurals, verbs, and English
    safe_prompts = (
        "una mujer joven de pie en la plaza con falda larga y camisa corta",
        "un plato de comida de manera realista en una mesa de madera",
        "espero que no le falta ningun dedo en sus vestidos y camisas",
        "portrait of a blonde woman standing near a vintage desk in warm lighting",
    )
    for text in safe_prompts:
        out, out_notes = normalize_user_prompt(text)
        assert out == text, f"Unexpected rewrite on safe prompt: {text!r} -> {out!r} ({out_notes})"
        assert out_notes == []

    # 3. Proofreader sanitizer guards against refusals, English drift, expansion, and dropped entities
    assert looks_like_english_only("portrait of a blonde woman wearing a red dress") is True
    assert looks_like_english_only("una mujer rubia con vestido rojo") is False
    assert (
        sanitize_spanish_proofread(
            "una mujer en un cuarto luminoso",
            'Frase corregida: "una mujer en un cuarto luminoso"',
        )
        == "una mujer en un cuarto luminoso"
    )
    assert sanitize_spanish_proofread("una mujer desnuda", "Lo siento, no puedo ayudarte.") is None
    assert (
        sanitize_spanish_proofread(
            "una mujer con vestido rojo",
            "a woman wearing a red dress standing near the window",
        )
        is None
    )
    assert (
        sanitize_spanish_proofread(
            "Transformer Optimus Prime en ciudad",
            "un robot azul en una ciudad",
        )
        is None
    )

    # 4. Stage 2 warm `proofread_spanish` cleans remaining typos BEFORE profile routing, framing & chat()
    class ProofreadingFakeLLM(FakeLLMClient):
        def __init__(self, *, proofread_map: dict[str, str], responses: list[str]) -> None:
            super().__init__(responses=responses)
            self.proofread_map = proofread_map
            self.proofread_calls: list[str] = []

        async def proofread_spanish(
            self,
            *,
            model_id: str,
            text: str,
            context_length: int | None = None,
        ) -> tuple[str, int]:
            self.proofread_calls.append(text)
            return self.proofread_map.get(text, text), 420

    translator = PromptTranslator()
    fake_llm = ProofreadingFakeLLM(
        proofread_map={
            "una mujer joven rubia acostada en una cama con vestido rojo en un cuarto luminoso cuerpo completo": (
                "una mujer joven rubia acostada en una cama con vestido rojo en un cuarto luminoso, cuerpo completo"
            )
        },
        responses=[
            (
                '{"positive_prompt": "Wide full-length candid photograph of a solo young blonde woman lying on a '
                'bed wearing a red dress in a bright sunlit room, entire reclining body visible.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando escena solicitada.", "reasoning": "Encuadre horizontal acostada."}'
            )
        ],
    )
    plan = await translator.translate(
        client=fake_llm,
        model_id="mock-7b",
        user_prompt="una mujerr jven rubia acostda en una cmaa con vestdo rogo en un cuartto luminso cuerppo complto",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
    )
    assert len(fake_llm.proofread_calls) == 1
    assert plan.params.width > plan.params.height
    assert (
        plan.interpreted_spanish
        == "una mujer joven rubia acostada en una cama con vestido rojo en un cuarto luminoso, cuerpo completo"
    )
    # Main chat() call receives the clean Spanish directly (and stays focused on 5-key English JSON)
    assert "vestido rojo" in fake_llm.calls[0][-1].content
    assert plan.llm_duration_ms >= 420

    # 5. Pure English input skips Spanish proofreading completely
    fake_en = ProofreadingFakeLLM(
        proofread_map={},
        responses=[
            (
                '{"positive_prompt": "Candid portrait of a solo blonde woman smiling by a bright window.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Generando retrato.", "reasoning": "Retrato natural."}'
            )
        ],
    )
    plan_en = await translator.translate(
        client=fake_en,
        model_id="mock-7b",
        user_prompt="portrait of a blonde woman smiling by a window",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
    )
    assert fake_en.proofread_calls == []
    assert plan_en.interpreted_spanish == ""


async def test_smart_auto_hand_and_foot_activation_rules(tmp_path: Path) -> None:
    from backend.api.routes_generate import GenerateParamsInput

    # API schema accepts 'auto' alongside manual modes
    parsed_api_params = GenerateParamsInput(detailer_mode="auto")
    assert parsed_api_params.detailer_mode == "auto"

    translator = PromptTranslator()
    ref_img = tmp_path / "auto_ref.png"
    Image.new("RGB", (512, 512), (110, 110, 110)).save(ref_img)

    async def _run(pos: str, **kwargs: Any) -> Any:
        fake = FakeLLMClient(
            responses=[
                (
                    f'{{"positive_prompt": "{pos}", "negative_prompt": "blurry", '
                    '"edit_instruction": "", "assistant_reply": "Listo.", "reasoning": "Auto."}'
                )
            ],
            supports_vision=False,
        )
        return await translator.translate(client=fake, model_id="mock-llm", **kwargs)

    # 1. Non-human scene in SDXL quality + detailer=auto: zero extra detailer or human guards
    p_obj = await _run(
        "Ceramic coffee mug resting on a rustic dark oak table with warm window light.",
        user_prompt="una taza de café sobre un escritorio de madera",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="quality",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_obj.detailer_auto is True
    assert p_obj.params.detailer_mode == "off"
    assert p_obj.anatomy_guards == []

    # 2. Full-body barefoot in SDXL balanced/quality -> auto face_hands + hand & foot guards
    p_full_bal = await _run(
        "Distant wide full-body shot, full head, face and feet completely visible inside the frame, "
        "ample headroom, solo young Asian woman standing barefoot on a sunlit beach.",
        user_prompt="mujer asiática descalza cuerpo completo en la playa",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_full_bal.detailer_auto is True
    assert p_full_bal.params.detailer_mode == "face_hands"
    assert set(p_full_bal.anatomy_guards) == {"face", "hands", "feet"}
    assert "five toes" in p_full_bal.positive_prompt.lower()
    assert "extra toes" in p_full_bal.negative_prompt.lower()
    assert "mutated hands" in p_full_bal.negative_prompt.lower()

    # 3. Same full-body barefoot in 'fast' (Ágil) stays fast (no YOLO pass) but keeps zero-cost guards
    p_full_fast = await _run(
        "Distant wide full-body shot, full head, face and feet completely visible inside the frame, "
        "ample headroom, solo young Asian woman standing barefoot on a sunlit beach.",
        user_prompt="mujer asiática descalza cuerpo completo en la playa",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="fast",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_full_fast.params.detailer_mode == "off"
    assert "hands" in p_full_fast.anatomy_guards
    assert "feet" in p_full_fast.anatomy_guards
    assert "five toes" in p_full_fast.positive_prompt.lower()

    # 4. Full-body wearing boots does NOT inject bare 'five toes'
    p_boots = await _run(
        "Distant wide full-body shot, full head, face and feet completely visible inside the frame, "
        "ample headroom, solo woman standing in leather boots on a city street.",
        user_prompt="mujer cuerpo completo con botas de cuero en la calle",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_boots.params.detailer_mode == "face_hands"
    assert "five toes" not in p_boots.positive_prompt.lower()
    assert "feet" not in p_boots.anatomy_guards

    # 5. Foot-only edit under Auto: no face/hand YOLO bypass, raises denoise to 0.62, injects foot guards
    p_feet_edit = await _run(
        "Preserve the exact subject, pose, and lighting while fixing the bare feet cleanly.",
        user_prompt="corrige los dedos de los pies que salen mal formados",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_feet_edit.profile_id == "enhance_fix"
    assert p_feet_edit.params.detailer_mode == "off"
    assert p_feet_edit.params.denoise == 0.62
    assert p_feet_edit.anatomy_guards == ["feet"]
    assert "five toes" in p_feet_edit.positive_prompt.lower()
    assert "polydactyly" in p_feet_edit.negative_prompt.lower()

    # 6. Combined hands + feet edit under Auto: full KSampler (denoise 0.62) + face_hands + both guards
    p_both_edit = await _run(
        "Preserve exact subject and room while fixing both hands and bare feet cleanly.",
        user_prompt="corrige los dedos de las manos y de los pies mal formados",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_both_edit.params.denoise == 0.62
    assert p_both_edit.params.detailer_mode == "face_hands"
    assert set(p_both_edit.anatomy_guards) == {"face", "hands", "feet"}
    assert "five toes" in p_both_edit.positive_prompt.lower()
    assert "five fingers" in p_both_edit.positive_prompt.lower()

    # 7. Masked local inpaint under Auto locks outside pixels (detailer off) + denoise 0.82
    p_mask_feet = await _run(
        "Natural bare human feet with realistic skin texture and warm indoor light.",
        user_prompt="corrige los dedos del pie",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        input_image_path=ref_img,
        has_mask=True,
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_mask_feet.params.detailer_mode == "off"
    assert p_mask_feet.params.denoise == 0.82
    assert "feet" in p_mask_feet.anatomy_guards

    # 8. Portrait in SDXL: Estándar skips extra detailer; Máxima enables FaceDetailer only
    p_port_bal = await _run(
        "Candid DSLR close portrait of a solo young woman by a window, natural light.",
        user_prompt="retrato de una mujer joven junto a una ventana",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="balanced",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_port_bal.params.detailer_mode == "off"

    p_port_qual = await _run(
        "Candid DSLR close portrait of a solo young woman by a window, natural light.",
        user_prompt="retrato de una mujer joven junto a una ventana",
        profile_id=AUTO_PROFILE_ID,
        image_engine="sdxl_checkpoint",
        quality_preset="quality",
        param_overrides={"detailer_mode": "auto"},
    )
    assert p_port_qual.params.detailer_mode == "face"


async def _async_return(val: Any) -> Any:
    return val
