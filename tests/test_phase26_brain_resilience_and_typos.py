"""Phase 26 tests: phonetic character/superhero normalization, mashup guidance, and Auto brain failover."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from PIL import Image

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.profiles import get_profile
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
from backend.llm.agent_guard import (
    analyze_prompt_intent,
    enforce_costume_swap_blueprint,
    looks_predominantly_english,
    normalize_user_prompt,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMError,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.lmstudio_client import LMStudioClient
from backend.llm.prompt_translator import PromptTranslator
from backend.llm.translation_bridge import (
    LocalTranslationBridge,
    polish_cinema_english,
    protect_quoted_dialogues,
    restore_quoted_dialogues,
)
from backend.main import create_app


class _FakeMediaEngine(BaseMediaEngine):
    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="stub", online=True, base_url="http://stub")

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
        Image.new("RGB", (512, 512), (200, 40, 40)).save(out)
        return MediaExecutionResult(
            mode=plan.mode,
            engine_name="comfyui_flux_kontext",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=512,
            height=512,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=50,
            seed=plan.params.seed or 42,
            prompt_id="stub-pid",
            workflow_json={},
        )

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False}

    async def interrupt(self) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _ConfigurableBrainClient(BaseLLMClient):
    def __init__(
        self,
        provider: str,
        models: list[LLMModelInfo],
        *,
        fail_chat: bool = False,
        fail_list: bool = False,
    ) -> None:
        self.provider = provider  # type: ignore[assignment]
        self._models = models
        self._fail_chat = fail_chat
        self._fail_list = fail_list
        self.chat_calls: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(
            provider=self.provider,
            online=not self._fail_list,
            base_url=f"http://stub-{self.provider}",
            available_models_count=0 if self._fail_list else len(self._models),
        )

    async def list_models(self) -> list[LLMModelInfo]:
        if self._fail_list:
            raise LLMError(f"{self.provider} offline")
        return list(self._models)

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, Any]:
        return {"model_id": model_id, "context_length": context_length or 4096}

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
        self.chat_calls.append(model_id)
        if self._fail_chat:
            raise LLMError(f"{self.provider}:{model_id} load failed")
        payload = {
            "scene_context": "SpongeBob wearing a Spider-Man red-and-blue webbed suit in a city alley.",
            "positive_prompt": (
                "Full-body photo of SpongeBob dressed in Spider-Man's tight crimson red and royal blue "
                "webbed spandex bodysuit covering his rectangular torso, arms, and legs with raised black "
                "web lines, bold black spider emblem on chest, red webbed gloves, red superhero boots, "
                "and red webbed hood framing his cheerful yellow porous face, sunlit brick alleyway."
            ),
            "negative_prompt": "blurry, deformed hands, watermark, text",
            "edit_instruction": "",
            "assistant_reply": "Genero a Bob Esponja con el traje de Spider-Man en un callejón urbano.",
            "reasoning": "Reemplazado el atuendo clásico por el traje icónico de Spider-Man.",
        }
        return LLMResponse(
            provider=self.provider,
            model=model_id,
            content=json.dumps(payload),
            duration_ms=10,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


def test_phonetic_superhero_and_character_typos_and_mashup_rule() -> None:
    raw = "genera una imagen de bob esponga con traje de super herore de esparden man"
    normalized, notes = normalize_user_prompt(raw)
    assert "Bob Esponja" in normalized
    assert "superhéroe" in normalized
    assert "Spider-Man" in normalized
    assert len(notes) >= 3

    intent = analyze_prompt_intent(normalized, mode="t2i")
    assert intent.is_costume_swap is True
    assert intent.costume_wearer_label == "SpongeBob"
    labels = {label for label, _ in intent.concept_hints}
    assert "SpongeBob" in labels
    assert "Spider-Man" in labels
    # Wearer default outfit (brown shorts / red tie) must be stripped during costume swap
    spongebob_traits = dict(intent.concept_hints)["SpongeBob"].lower()
    assert "brown square shorts" not in spongebob_traits
    assert "bob esponja" in intent.required_entities
    assert "spider-man" in intent.required_entities

    translator = PromptTranslator()
    sys_prompt = translator.build_system_prompt(
        profile=get_profile("realism"),
        mode="t2i",
        image_engine="z_image_turbo",
        has_vision=False,
        is_full_body=False,
        posture="standing",
        target_width=1024,
        target_height=1024,
        intent=intent,
    )
    assert "COSTUME-SWAP RULE" in sys_prompt
    assert "unmasked" in sys_prompt.lower()
    assert "red webbed gloves" in sys_prompt

    # Deterministic costume-swap enforcer locks costume-first + unmasked wearer order for both failure modes
    weak_fixed = enforce_costume_swap_blueprint(
        "SpongeBob SquarePants clad in a Spider-Man suit on a city street.",
        intent,
    )
    assert "squarepants" not in weak_fixed.lower()
    assert "entire rectangular torso, arms, and legs are fully covered" in weak_fixed.lower()
    assert "red webbed gloves" in weak_fixed.lower()
    assert "porous yellow sea-sponge face" in weak_fixed.lower()
    assert weak_fixed.lower().find("red webbed gloves") < weak_fixed.lower().find("porous yellow sea-sponge")

    erased_fixed = enforce_costume_swap_blueprint(
        "SpongeBob fully clad in the iconic Spider-Man suit — crimson red spandex torso, "
        "mask covering eyes, royal blue limbs. Bright sunlight on brick alley.",
        intent,
    )
    assert "mask covering eyes" not in erased_fixed.lower()
    assert "porous yellow sea-sponge face" in erased_fixed.lower()
    assert "bright sunlight on brick alley" in erased_fixed.lower()

    already_complete = (
        "Full-body shot of SpongeBob dressed completely in a tight Spider-Man costume. "
        "Entire rectangular torso, arms, and legs are fully covered in red-and-blue webbed spandex "
        "with black spider emblem, red webbed gloves, red superhero boots. Only his cheerful porous "
        "yellow sponge face with big blue eyes and buck teeth is visible emerging from the open hood."
    )
    assert enforce_costume_swap_blueprint(already_complete, intent) == already_complete

    # Predominantly-English reply detector catches English replies even containing accented profile names
    assert looks_predominantly_english(
        "I've revised your prompt by explicitly naming SpongeBob as 'Spider-Man' per Realismo Fotográfico profile."
    ) is True
    assert looks_predominantly_english(
        "Generando imagen de Bob Esponja con el traje de Spider-Man en perfil Realismo Fotográfico."
    ) is False

    # Extra common Spanish phonetic spellings
    assert "Iron Man" in normalize_user_prompt("un traje de airon man")[0]
    assert "Deadpool" in normalize_user_prompt("deadpul en moto")[0]
    assert "Wolverine" in normalize_user_prompt("wolverin con garras")[0]
    assert "Hulk" in normalize_user_prompt("julk verde gigante")[0]
    arana_intent = analyze_prompt_intent("hombre arana saltando entre edificios", mode="t2i")
    assert any(label == "Spider-Man" for label, _ in arana_intent.concept_hints)


@pytest.mark.asyncio
async def test_lmstudio_list_models_rejects_offline_server(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings(_env_file=None, lmstudio_base_url="http://127.0.0.1:19999")
    client = LMStudioClient(settings=settings)

    async def fake_resolve(*, force_refresh: bool = False) -> str:
        return "http://127.0.0.1:19999"

    async def fake_installed() -> list[dict[str, Any]]:
        return [{"type": "llm", "modelKey": "meta/muse-glimmer-1.5", "vision": True}]

    monkeypatch.setattr(client, "resolve_base_url", fake_resolve)
    monkeypatch.setattr(client, "_get_installed_ls", fake_installed)

    with pytest.raises(LLMError, match="offline"):
        await client.list_models()


@pytest.mark.asyncio
async def test_models_endpoint_never_returns_deleted_lmstudio_default(tmp_path: Path) -> None:
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        default_brain_provider="ollama",
        ollama_default_model="deleted-ollama:8b",
        lmstudio_default_model="deleted-gemma-26b",
    )
    ollama = _ConfigurableBrainClient("ollama", [], fail_list=True)
    lmstudio = _ConfigurableBrainClient(
        "lmstudio",
        [
            LLMModelInfo(
                id="meta/muse-glimmer-1.5",
                provider="lmstudio",
                display_name="Muse Glimmer 1.5",
                supports_vision=True,
            )
        ],
    )
    container = AppContainer(
        settings=settings,
        lmstudio=lmstudio,
        ollama=ollama,
        image_engine=_FakeMediaEngine(),
    )
    app = create_app(container=container)
    async with (
        app.router.lifespan_context(app),
        httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client,
    ):
        resp = await client.get("/api/system/models")
        assert resp.status_code == 200
        data = resp.json()
        assert data["defaults"]["brain_provider"] == "lmstudio"
        assert data["defaults"]["lmstudio_model"] == "meta/muse-glimmer-1.5"
        assert data["defaults"]["ollama_model"] == ""
    await container.shutdown()


@pytest.mark.asyncio
async def test_auto_mode_heals_deleted_brain_and_cross_provider_failover(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    models_root = tmp_path / "models"
    (models_root / "unet").mkdir(parents=True)
    (models_root / "unet" / "flux1-kontext-dev-Q4_K_M.gguf").write_bytes(b"stub")

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_root,
        default_brain_provider="ollama",
        ollama_default_model="deleted-ollama:8b",
        lmstudio_default_model="deleted-gemma:26b",
    )
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Auto failover",
        brain_provider="ollama",
        brain_model="deleted-ollama:8b",
        profile_id="auto",
    )

    # Case 1: Ollama has a broken model that raises LLMError -> must fail over to live LM Studio model!
    broken_ollama = _ConfigurableBrainClient(
        "ollama",
        [
            LLMModelInfo(
                id="broken-ollama:8b",
                provider="ollama",
                display_name="broken-ollama:8b",
                supports_vision=True,
            )
        ],
        fail_chat=True,
    )
    healthy_lms = _ConfigurableBrainClient(
        "lmstudio",
        [
            LLMModelInfo(
                id="meta/muse-glimmer-1.5",
                provider="lmstudio",
                display_name="Muse Glimmer 1.5",
                supports_vision=True,
            )
        ],
    )
    engine = _FakeMediaEngine()
    vram = VRAMManager(settings=settings)
    snap = MemorySnapshot(
        gpu=GpuTelemetry(
            available=True,
            name="RTX 4060",
            vram_total_mb=8188,
            vram_used_mb=500,
            vram_free_mb=7688,
            gpu_util_pct=5,
        ),
        ram=RamTelemetry(
            ram_total_mb=32768,
            ram_used_mb=8000,
            ram_available_mb=24768,
            ram_percent=24.4,
        ),
    )
    monkeypatch.setattr(vram, "get_snapshot", lambda: _async_val(snap))
    monkeypatch.setattr(
        vram,
        "prepare_for_llm",
        lambda provider: _async_val({"owner": provider, "snapshot": snap.model_dump()}),
    )
    monkeypatch.setattr(
        vram,
        "prepare_for_comfyui",
        lambda **kwargs: _async_val({"owner": "comfyui", "snapshot": snap.model_dump()}),
    )
    monkeypatch.setattr(
        vram,
        "release_comfyui",
        lambda **kwargs: _async_val(
            MemoryReleaseResult(
                target="comfyui",
                released=True,
                duration_ms=5,
                before=snap,
                after=snap,
                details={},
            )
        ),
    )

    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        lmstudio_client=healthy_lms,
        ollama_client=broken_ollama,
        image_engine=engine,
        vram_manager=vram,
    )
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="genera una imagen de bob esponga con traje de super herore de esparden man",
        brain_provider="ollama",
        brain_model="deleted-ollama:8b",
        profile_id="auto",
        auto_route=True,
    )
    assert res.generation["status"] == "completed"
    assert broken_ollama.chat_calls == ["broken-ollama:8b"]
    assert healthy_lms.chat_calls == ["meta/muse-glimmer-1.5"]
    updated_chat = repo.get_chat(chat["id"])
    assert updated_chat is not None
    assert updated_chat["brain_provider"] == "lmstudio"
    assert updated_chat["brain_model"] == "meta/muse-glimmer-1.5"

    # Case 2: Post-edit resolver heals deleted chat model to live LM Studio model when Ollama is empty
    broken_ollama._models = []
    stale_chat = {"id": chat["id"], "brain_provider": "ollama", "brain_model": "deleted-ollama:8b", "profile_id": "auto"}
    prov, mid, _chain = await orch._resolve_live_brain_for_post_edit(
        chat=stale_chat,
        brain_provider="ollama",
        brain_model="deleted-ollama:8b",
        auto_route=True,
    )
    assert prov == "lmstudio"
    assert mid == "meta/muse-glimmer-1.5"


async def _async_val(value: Any) -> Any:
    return value


def test_translation_bridge_dialogue_protection_and_cinema_idioms(tmp_path: Path) -> None:
    src = 'Haz un video donde la detective dice "Esta ciudad guarda secretos" bajo la lluvia.'
    protected, mapping = protect_quoted_dialogues(src)
    assert '"Esta ciudad guarda secretos"' not in protected
    assert "ZDLGA" in protected
    restored = restore_quoted_dialogues(
        "Make a video where the detective says ZDLGA in the rain.", mapping
    )
    assert '"Esta ciudad guarda secretos"' in restored

    assert "full-body (head to toe)" in polish_cinema_english(
        "generates a full-bodied young woman standing",
        "genera una mujer joven de cuerpo completo de pie",
    )
    assert polish_cinema_english("first plane of a face", "primer plano de un rostro") == "close-up shot of a face"

    # Capabilities report unavailable cleanly when model weights are absent
    settings = Settings(_env_file=None, comfyui_models_root=tmp_path / "models")
    bridge = LocalTranslationBridge(settings)
    caps = bridge.detect_capabilities()
    assert caps["available"] is False
    assert caps["engine"] == "ctranslate2_marian_int8_cpu"


@pytest.mark.asyncio
async def test_prompt_translator_uses_english_bridge_in_and_spanish_out() -> None:
    class _StubBridge(LocalTranslationBridge):
        def __init__(self) -> None:
            self.es2en_calls: list[str] = []
            self.en2es_calls: list[str] = []

        def detect_capabilities(self) -> dict[str, Any]:
            return {"enabled": True, "available": True, "engine": "stub_cpu"}

        async def es_to_en(self, text: str, *, preserve_dialogues: bool = True) -> tuple[str, int]:
            self.es2en_calls.append(text)
            return "Generate an image of SpongeBob wearing a Spider-Man superhero costume", 45

        async def en_to_es(self, text: str) -> tuple[str, int]:
            self.en2es_calls.append(text)
            if "spider-man" in text.lower():
                return "Generando una foto realista de Bob Esponja con traje de Spider-Man.", 40
            return "Mapeo completo del traje rojo y azul preservando el rostro.", 35

    captured_messages: list[list[ChatMessageInput]] = []

    class _EnglishOnlyBrain(_ConfigurableBrainClient):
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
            captured_messages.append(messages)
            return LLMResponse(
                provider="ollama",
                model=model_id,
                content=json.dumps(
                    {
                        "scene_context": "SpongeBob in Spider-Man suit on a sunny city street.",
                        "positive_prompt": (
                            "Full-body shot of SpongeBob dressed completely in Spider-Man's crimson red "
                            "and royal blue webbed bodysuit covering his torso, arms, gloves, legs, and boots "
                            "with black spider chest emblem; cheerful porous yellow sponge face visible."
                        ),
                        "negative_prompt": "blurry, watermark, text",
                        "edit_instruction": "",
                        "assistant_reply": "Generating a realistic photo of SpongeBob wearing a Spider-Man suit.",
                        "reasoning": "Mapped full red-and-blue suit while keeping unmasked face visible.",
                    }
                ),
                duration_ms=25,
                context_length=4096,
            )

    bridge = _StubBridge()
    brain = _EnglishOnlyBrain(
        "ollama",
        [LLMModelInfo(id="english-only:4b", provider="ollama", display_name="english-only:4b")],
    )
    translator = PromptTranslator(translation_bridge=bridge)
    plan = await translator.translate(
        client=brain,
        model_id="english-only:4b",
        user_prompt="genera una imagen de bob esponga con traje de super herore de esparden man",
        profile_id="auto",
        modality="image",
        image_engine="z_image_turbo",
        quality_preset="fast",
    )
    # 1. Input to English-only LLM was translated to clean English & system prompt asked for English reply
    assert len(bridge.es2en_calls) == 1
    assert "Spider-Man" in bridge.es2en_calls[0]
    assert captured_messages[0][0].content.find("<1 English sentence>") != -1
    assert captured_messages[0][-1].content == "Generate an image of SpongeBob wearing a Spider-Man superhero costume"
    # 2. Output reply & reasoning translated cleanly back to Spanish; interpreted_spanish stays Spanish
    assert plan.assistant_reply == "Generando una foto realista de Bob Esponja con traje de Spider-Man."
    assert plan.reasoning == "Mapeo completo del traje rojo y azul preservando el rostro."
    assert "Bob Esponja" in plan.interpreted_spanish
    assert "Spider-Man" in plan.interpreted_spanish

