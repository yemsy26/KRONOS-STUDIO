"""Phase 48 tests: TikTok Creator Personas (timid/extroverted/sarcastic/mentor archetypes),
Ditto-safe smartphone studio scenarios, Niche Anti-Repetition Tutorial Showrunner, routing guard
against chat_story hijack, REST API, and Spanish TTS phonetic sanitization in series tutorials."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient

from backend.api.deps import AppContainer
from backend.config import Settings
from backend.db.creator_personas import (
    PERSONA_ARCHETYPES,
    SAFE_SCENARIO_PRESETS,
    build_creator_daily_prompt,
    build_creator_portrait_prompt,
    build_creator_voice_description,
    list_creator_presets_payload,
)
from backend.db.database import Database
from backend.db.series_bible import SeriesBibleStore
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
)
from backend.llm.chat_story_director import detect_chat_story_request
from backend.llm.series_director import (
    detect_series_or_educational_request,
    plan_series_episode,
)
from backend.main import create_app


def test_creator_presets_and_ditto_safe_smartphone_portrait_prompts() -> None:
    payload = list_creator_presets_payload()
    arch_ids = {a["id"] for a in payload["archetypes"]}
    scen_ids = {s["id"] for s in payload["scenarios"]}
    assert {"timido", "extrovertido", "sarcastico", "mentor_calmado", "curioso_intenso", "amigo_cotidiano"} <= arch_ids
    assert {"cuarto_creador", "escritorio_natural", "auto_estacionado", "cocina_luminosa", "cafeteria_bokeh", "terraza_atardecer"} <= scen_ids
    assert "TikTok" in payload["platforms"]

    prompt_timid = build_creator_portrait_prompt(
        name="Leo",
        gender="male",
        persona_archetype="timido",
        scenario_preset="auto_estacionado",
    )
    low = prompt_timid.lower()
    assert "smartphone" in low
    assert "closed lips" in low
    assert "hands completely out of frame" in low
    assert "no microphone or objects near face" in low
    assert "parked modern car" in low
    assert "shy" in low or "understated" in low

    v_timid = build_creator_voice_description(gender="male", persona_archetype="timido")
    v_extro = build_creator_voice_description(gender="female", persona_archetype="extrovertido")
    assert "zero acting" in v_timid.lower() and "zero breathy" in v_timid.lower()
    assert "zero exaggerated acting" in v_extro.lower() and "everyday speaking voice" in v_extro.lower()
    assert len(PERSONA_ARCHETYPES) >= 6 and len(SAFE_SCENARIO_PRESETS) >= 6


def test_tiktok_tutorial_prompt_routes_to_series_not_chat_story() -> None:
    daily_prompt = build_creator_daily_prompt(
        name="Leo",
        niche_es="Finanzas personales para jóvenes",
        platform_target="TikTok",
        persona_archetype="timido",
    )
    # Must NEVER hijack into WhatsApp chat story!
    chat_intent = detect_chat_story_request(daily_prompt)
    assert chat_intent.enabled is False

    # Even with "video de hoy" + TikTok presenter, must route cleanly to tutorial presenter!
    chat_intent2 = detect_chat_story_request("Genera el video de hoy para TikTok con Leo sobre finanzas")
    assert chat_intent2.enabled is False

    ser_intent = detect_series_or_educational_request(
        daily_prompt,
        known_entity_names=("Leo",),
    )
    assert ser_intent.enabled is True
    assert ser_intent.wants_presenter is True
    assert ser_intent.presenter_name == "Leo"
    assert ser_intent.aspect_ratio == "9:16"
    assert ser_intent.include_hero_hook is False

    # Long prompts (>48 chars before entity name!) must STILL match multi-word presenter names cleanly
    val_prompt = build_creator_daily_prompt(
        name="Valeria Laurent",
        niche_es="Relaciones maduras",
        platform_target="TikTok",
        persona_archetype="mentor_calmado",
    )
    val_intent = detect_series_or_educational_request(val_prompt, known_entity_names=("Valeria Laurent",))
    assert val_intent.wants_presenter is True
    assert val_intent.presenter_name == "Valeria Laurent"
    assert val_intent.include_hero_hook is False

    # Single quotes around Spanish words ('seria') must be stripped so TTS never pauses or mis-stresses 'sería'
    from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5

    assert "'" not in sanitize_spanish_dialogue_for_f5("La intimidad no tiene que ser siempre 'seria'... respira.")


class _CapturingPersonaLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.system_prompts: list[str] = []

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://127.0.0.1:11434", loaded_models=["stub"])

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="stub", provider="ollama", display_name="Stub", supports_vision=False)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id}

    async def unload_all(self) -> bool:
        return True

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.3,
        max_tokens: int = 1200,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.system_prompts.append(messages[0].content)
        body = {
            "series_title_es": "Regla del 50 30 20 sin estrés",
            "visual_style_en": "candid natural smartphone documentary lighting, warm everyday tone",
            "music_prompt_en": "subtle lo-fi warm guitar pulse, instrumental only, no vocals",
            "assistant_reply_es": "Tutorial vertical listo con Leo en su papel tímido.",
            "reasoning_es": "Estructura ágil para TikTok con cortes cortos de presentador.",
            "beats": [
                {
                    "index": 1,
                    "kind": "presenter_full",
                    "title_es": "Perdón por interrumpir",
                    "narration_es": "Oye, perdón que te interrumpa, pero esta regla sencilla me salvó la quincena.",
                    "bullets_es": [],
                    "visual_prompt_en": "Natural home bedroom scene with soft lamp light, no text",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "graphic_card",
                    "card_template": "steps",
                    "title_es": "Tres sobres simples",
                    "narration_es": "Divide tus ingresos en gastos fijos, gustos pequeños y un ahorro intocable.",
                    "bullets_es": ["50% gastos básicos", "30% gustos sin culpa", "20% ahorro automático"],
                    "visual_prompt_en": "Clean minimal wooden desk with notebook and coffee mug, natural daylight, no text",
                    "camera_motion": "pan_right",
                },
                {
                    "index": 3,
                    "kind": "presenter_full",
                    "title_es": "Pruébalo hoy",
                    "narration_es": "No sé si solo me pasaba a mí, pero empezar con poco quita todo el miedo.",
                    "bullets_es": [],
                    "visual_prompt_en": "Natural home bedroom scene with warm lamp glow, no text",
                    "camera_motion": "zoom_out",
                },
            ],
        }
        return LLMResponse(
            content=json.dumps(body, ensure_ascii=False),
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_persona_roleplay_and_niche_anti_repetition_injected_into_director(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos.db")
    db.initialize()
    bible = SeriesBibleStore(db, tmp_path / "data")

    leo = bible.upsert_entity(
        name="Leo",
        kind="character",
        personality_es="Estudiante tímido de 23 años que explica finanzas sin tecnicismos.",
        persona_archetype="timido",
        speech_style_es="Habla bajito, confiesa errores reales y dice 'oye, perdón que te meta esto'.",
        niche_es="Finanzas personales para jóvenes",
        scenario_preset="cuarto_creador",
        platform_target="TikTok",
        gender="male",
    )
    # Record Episode #1 hosted by Leo so Episode #2 receives anti-repetition context!
    bible.record_episode(
        series_title="Finanzas con Leo",
        series_slug="canal_leo",
        episode_number=1,
        episode_title="Cómo evitar gastos hormiga",
        topic_summary_es="Identificar cafés y suscripciones olvidadas.",
        covered_points=["Revisar extracto bancario", "Cancelar suscripciones duplicadas"],
        presenter_slug=leo.slug,
        aspect_ratio="9:16",
        format_kind="tutorial",
    )

    prior_by_leo = bible.list_episodes_by_presenter(leo.slug)
    assert len(prior_by_leo) == 1

    llm = _CapturingPersonaLLM()
    intent = detect_series_or_educational_request(
        build_creator_daily_prompt(
            name=leo.name,
            niche_es=leo.niche_es,
            platform_target=leo.platform_target,
            persona_archetype=leo.persona_archetype,
        ),
        known_entity_names=(leo.name,),
    )
    plan = await plan_series_episode(
        client=llm,
        model_id="stub",
        user_prompt="Genera el tutorial de hoy para TikTok con Leo",
        intent=intent,
        saved_character=leo,
        prior_episodes=prior_by_leo,
    )
    assert plan.episode_number == 2
    assert plan.series_slug == "canal_leo"
    assert plan.wants_presenter is True
    assert "closed lips" in plan.presenter_prompt_en.lower()
    assert llm.system_prompts
    sys_p = llm.system_prompts[0]
    assert "CREATOR PERSONA ROLEPLAY" in sys_p
    assert "REGLAS DE HABLA HUMANA REAL" in sys_p
    assert "Tímido y auténtico" in sys_p
    assert "Finanzas personales para jóvenes" in sys_p
    assert "Cómo evitar gastos hormiga" in sys_p


def test_creator_persona_rest_api_crud_and_presets(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kronos_data_dir=tmp_path / "data")
    app = create_app(container=AppContainer(settings=settings))
    with TestClient(app) as client:
        pr = client.get("/api/series/creator-presets")
        assert pr.status_code == 200
        pr_data = pr.json()
        assert len(pr_data["archetypes"]) >= 6
        assert len(pr_data["scenarios"]) >= 6

        created_res = client.post(
            "/api/series/entities",
            data={
                "name": "Valeria",
                "gender": "female",
                "persona_archetype": "extrovertido",
                "niche_es": "Trucos de productividad e IA",
                "scenario_preset": "auto_estacionado",
                "platform_target": "TikTok",
                "speech_style_es": "Habla con energía directa y ejemplos de oficina",
                "personality_es": "Creadora extrovertida de 26 años que simplifica herramientas digitales",
            },
        )
        assert created_res.status_code == 200
        ent = created_res.json()["entity"]
        assert ent["slug"] == "valeria"
        assert ent["persona_archetype"] == "extrovertido"
        assert ent["niche_es"] == "Trucos de productividad e IA"
        assert ent["scenario_preset"] == "auto_estacionado"
        assert ent["platform_target"] == "TikTok"
        assert "smartphone" in ent["visual_prompt_en"].lower()
        assert "closed lips" in ent["visual_prompt_en"].lower()
        assert "valeria" in ent["daily_tutorial_prompt_es"].lower()
        assert "tiktok" in ent["daily_tutorial_prompt_es"].lower()

        # Patch personality & scenario -> regenerates Ditto-safe portrait prompt automatically
        patched = client.patch(
            "/api/series/entities/valeria",
            json={
                "persona_archetype": "sarcastico",
                "scenario_preset": "cafeteria_bokeh",
                "niche_es": "Errores típicos al emprender",
            },
        )
        assert patched.status_code == 200
        ent2 = patched.json()["entity"]
        assert ent2["persona_archetype"] == "sarcastico"
        assert ent2["scenario_preset"] == "cafeteria_bokeh"
        assert "coffee shop" in ent2["visual_prompt_en"].lower()
        assert ent2["niche_es"] == "Errores típicos al emprender"
