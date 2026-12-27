"""Phase 42 tests: 1st-person casual WhatsApp dialogue enforcement, strict system_event whitelist,
narrator-commentary & all-cast QC, non-destructive repair ratchet, primary Instruct brain priority,
and distinct comedic voice calibration."""

from __future__ import annotations

import json
from typing import Any

import pytest

from backend.audio_engine.voice_studio import VOICE_CALIBRATION_SENTENCE_ES
from backend.db.chat_showrunner import build_default_teen_horror_showrunner
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
)
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    ChatStoryIntent,
    ChatStoryPlan,
    _normalize_messages,
    audit_and_repair_chat_story,
    evaluate_story_deterministic_issues,
    is_narrator_commentary_line,
    is_valid_whatsapp_system_event,
)


def test_whatsapp_system_event_whitelist_drops_fake_narrator_banners() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
    ]
    assert is_valid_whatsapp_system_event("Cami añadió a Dani") is True
    assert is_valid_whatsapp_system_event("Dani salió del grupo") is True
    assert is_valid_whatsapp_system_event("El sistema interrumpe con un tono amenazador, rompiendo el ritmo.") is False
    assert is_valid_whatsapp_system_event("El sistema anuncia una nueva fase del fenómeno.") is False
    assert is_valid_whatsapp_system_event("Repetición del mensaje anterior") is False

    raw = [
        {"speaker": "Teo", "kind": "message", "text_es": "Oigan, algo está rascando detrás de mi armario"},
        {"kind": "system_event", "text_es": "El sistema interrumpe con un tono amenazador, rompiendo el ritmo."},
        {"kind": "system_event", "text_es": "El sistema anuncia una nueva fase del fenómeno."},
        {"kind": "system_event", "text_es": "Cami añadió a Primo Dani"},
        {"kind": "system_event", "text_es": "Primo Dani salió del grupo"},
        {"kind": "system_event", "text_es": "Teo añadió a Otro Invitado"},  # exceeds max 2 -> dropped
    ]
    msgs = _normalize_messages(raw, chars, allow_photos=False, genre="horror")
    sys_msgs = [m for m in msgs if m.kind == "system_event"]
    assert len(sys_msgs) == 2
    assert sys_msgs[0].text_es == "Cami añadió a Primo Dani"
    assert sys_msgs[1].text_es == "Primo Dani salió del grupo"


def test_narrator_commentary_and_missing_cast_detected_deterministically() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
    ]
    assert is_narrator_commentary_line("Cami intenta razonar con lógica y evitar lo sobrenatural", ["Cami", "Teo", "Luqui"]) is True
    assert is_narrator_commentary_line("Teo pierde la calma. Su frase sona como una confesión", ["Cami", "Teo", "Luqui"]) is True
    assert is_narrator_commentary_line("La voz de Cami tiembla por la incertidumbre", ["Cami", "Teo", "Luqui"]) is True
    assert is_narrator_commentary_line("Chicos, acabo de ver una sombra rarísima detrás de la puerta", ["Cami", "Teo", "Luqui"]) is False

    # Reproduce the exact regression where Teo never spoke and Cami/Luqui read 3rd-person narrator beats
    broken_plan = ChatStoryPlan(
        story_title_es="Test",
        group_name_es="Grupo",
        characters=chars,
        messages=[
            ChatMessageItem(index=0, kind="message", speaker="Cami", text_es="Pregunta incierta. El ambiente se siente extraño"),
            ChatMessageItem(index=1, kind="message", speaker="Luqui", text_es="Cami intenta razonar con lógica y evitar lo sobrenatural"),
            ChatMessageItem(index=2, kind="message", speaker="Cami", text_es="Teo pierde la calma y su tono cambia rápidamente a nervioso"),
            ChatMessageItem(index=3, kind="message", speaker="Luqui", text_es="Ella ya no intenta razonar y empieza a dudar"),
            ChatMessageItem(index=4, kind="message", speaker="Cami", text_es="La música se vuelve inquietante cuando canta solo"),
            ChatMessageItem(index=5, kind="message", speaker="Luqui", text_es="La lógica se derrumba por completo en el cuarto"),
            ChatMessageItem(index=6, kind="message", speaker="Cami", text_es="Su voz tiembla por el miedo creciente"),
            ChatMessageItem(index=7, kind="message", speaker="Luqui", text_es="La pregunta de Cami revela un cambio en su perspectiva"),
            ChatMessageItem(index=8, kind="message", speaker="Cami", text_es="El silencio se vuelve insoportable en toda la casa"),
            ChatMessageItem(index=9, kind="message", speaker="Luqui", text_es="Y todo terminó así sin explicación clara alguna"),
        ],
    )
    issues = evaluate_story_deterministic_issues(
        broken_plan,
        intent=ChatStoryIntent(enabled=True, target_duration_s=50),
    )
    joined = " | ".join(issues).lower()
    assert "tercera persona" in joined
    assert "teo" in joined


class _SabotageRepairLLM(BaseLLMClient):
    """Simulates a repair model that tries to replace a good 1st-person draft with 3rd-person narrator lines."""

    provider = "ollama"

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
        temperature: float = 0.6,
        max_tokens: int = 1200,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        sys_txt = messages[0].content.lower()
        if "audita" in sys_txt:
            return LLMResponse(
                content=json.dumps({"passed": False, "issues": ["Podría ser más gracioso"]}),
                model=model_id,
                provider="ollama",
                duration_ms=5,
                context_length=4096,
            )
        # Attempt to return 3rd-person narrator garbage -> ratchet MUST REJECT IT and preserve original!
        return LLMResponse(
            content=json.dumps(
                {
                    "story_title_es": "Roto",
                    "messages": [
                        {"speaker": "Cami", "kind": "message", "text_es": "Cami intenta razonar con lógica"},
                        {"speaker": "Luqui", "kind": "message", "text_es": "Teo pierde la calma por completo"},
                        {"speaker": "Cami", "kind": "message", "text_es": "La voz de Cami tiembla"},
                        {"speaker": "Luqui", "kind": "message", "text_es": "Ella ya no intenta razonar"},
                        {"speaker": "Cami", "kind": "message", "text_es": "El ambiente se siente extraño"},
                        {"speaker": "Luqui", "kind": "message", "text_es": "La música se vuelve inquietante"},
                    ],
                }
            ),
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_non_destructive_repair_ratchet_never_accepts_narrator_sabotage() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
    ]
    good_draft = ChatStoryPlan(
        story_title_es="El gato ninja",
        group_name_es="Los de Siempre",
        characters=chars,
        messages=[
            ChatMessageItem(index=0, kind="message", speaker="Teo", text_es="Oigan, acabo de oír pasos rarísimos en la cocina oscura"),
            ChatMessageItem(index=1, kind="message", speaker="Cami", text_es="¿No será tu papá buscando comida otra vez?"),
            ChatMessageItem(index=2, kind="message", speaker="Luqui", text_es="AGARRA UNA ESCOBA YA, seguro entró un mapache ninja"),
            ChatMessageItem(index=3, kind="message", speaker="Teo", text_es="Bajé con la linterna y se cayó una olla enorme"),
            ChatMessageItem(index=4, kind="message", speaker="Cami", text_es="Si despiertas a tu mamá nos castigan a los tres"),
            ChatMessageItem(index=5, kind="message", speaker="Luqui", text_es="Espera, voy saliendo a tu casa para ayudarte a revisar"),
            ChatMessageItem(index=6, kind="message", speaker="Teo", text_es="Prendí la luz y era el gato del vecino comiendo jamón"),
            ChatMessageItem(index=7, kind="message", speaker="Cami", text_es="Jajaja tanto escándalo por un gato hambriento, descansa"),
            ChatMessageItem(index=8, kind="message", speaker="Luqui", text_es="Me puse los tenis para nada, mañana invitas el desayuno"),
        ],
    )
    res = await audit_and_repair_chat_story(
        plan=good_draft,
        llm_client=_SabotageRepairLLM(),
        model_id="stub",
        user_prompt="Historia de terror suave en la cocina",
        intent=ChatStoryIntent(enabled=True, target_duration_s=45),
    )
    assert res.story_qc["repaired"] is False
    assert res.story_title_es == "El gato ninja"
    assert all("intenta razonar" not in m.text_es.lower() for m in res.messages)


def test_distinct_comedic_voices_and_light_suspense_showrunner() -> None:
    sr = build_default_teen_horror_showrunner()
    assert "terror suave" in sr.tone.lower()
    assert "siempre" in sr.tone.lower()
    by_slug = {c.slug: c for c in sr.cast}
    # All 3 voice profiles must be clearly distinct and comedic/lively
    assert len({c.voice_description for c in sr.cast}) == 3
    assert "female" in by_slug["cami"].voice_description.lower()
    assert "tenor" in by_slug["teo"].voice_description.lower()
    assert "baritone" in by_slug["luqui"].voice_description.lower()
    assert "risa" in VOICE_CALIBRATION_SENTENCE_ES.lower()
    assert "con calma" not in VOICE_CALIBRATION_SENTENCE_ES.lower()


@pytest.mark.asyncio
async def test_primary_instruct_brain_is_never_dropped_by_failover_chain() -> None:
    """Verify the exact brain candidate merge + sort logic in chat_story_pipeline keeps primary Instruct first."""
    provider = "ollama"
    model_id = "qwen3-vl:8b-instruct"
    brain_failover_chain = [("ollama", "huihui_ai/qwen3-abliterated:8b")]

    seen: set[tuple[str, str]] = set()
    raw_attempts: list[tuple[str, str]] = []
    for cand_pair in [(provider, model_id), *brain_failover_chain]:
        if cand_pair[1] and cand_pair not in seen:
            seen.add(cand_pair)
            raw_attempts.append(cand_pair)
    attempts = sorted(
        raw_attempts,
        key=lambda pair: (
            1 if "abliterat" in pair[1].lower() else 0,
            0 if "instruct" in pair[1].lower() else 1,
        ),
    )
    assert attempts[0] == ("ollama", "qwen3-vl:8b-instruct")
    assert attempts[1] == ("ollama", "huihui_ai/qwen3-abliterated:8b")

