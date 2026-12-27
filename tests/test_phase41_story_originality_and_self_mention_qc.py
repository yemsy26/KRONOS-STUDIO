"""Phase 41 tests: Ultra-compact scriptwriter keys, plain-line failover parser,
no self-mention / no metadata-phrase QC, cross-episode originality check, stage-direction stripping,
and Luqui masculine young-guy voice profile."""

from __future__ import annotations

import json
from typing import Any

import pytest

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
    _parse_plain_script_lines,
    evaluate_story_deterministic_issues,
    plan_chat_story,
)


def test_compact_keys_and_bracket_stage_direction_stripping() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
    ]
    raw = [
        {"s": "Cami", "k": "m", "t": "El televisor se prendió solo en la sala 😨"},
        {"s": "Teo", "k": "a", "t": "[Sonido del televisor escribiendo]"},  # pure stage dir -> dropped!
        {"s": "Teo", "k": "a", "t": "[Susurro] Escuchen esto bajito que mis papás duermen", "r": "😱"},
        {"s": "Luqui", "k": "f", "t": "Miren la sala oscura", "p": "dark living room static tv"},
        {"k": "e", "t": "Desconocido se unió al grupo"},
    ]
    msgs = _normalize_messages(raw, chars, allow_photos=True, genre="horror")
    assert len(msgs) == 4  # pure stage-direction audio dropped!
    assert msgs[1].kind == "voice_note"
    assert "[Susurro]" not in msgs[1].text_es
    assert "Escuchen esto bajito" in msgs[1].text_es
    assert msgs[2].kind == "photo"
    assert "no humans" in msgs[2].photo_prompt_en.lower()
    assert msgs[3].kind == "system_event"


def test_plain_line_failover_parser_and_self_mention_originality_qc() -> None:
    plain = """
    Cami: Oigan, mi cuaderno perdido apareció mojado sobre mi escritorio 😨
    [AUDIO] Teo: No puede ser, hoy no llovió en el colegio
    [FOTO: wet school notebook on dark desk at night] Cami: Miren cómo está goteando
    [SISTEMA] Número Desconocido se unió al grupo
    Luqui: Cierra la puerta de tu cuarto ahora mismo
    """
    parsed = _parse_plain_script_lines(plain)
    assert len(parsed) == 5
    assert parsed[0]["s"] == "Cami" and parsed[0]["k"] == "m"
    assert parsed[1]["k"] == "a" and parsed[1]["s"] == "Teo"
    assert parsed[2]["k"] == "f" and "notebook" in parsed[2]["p"]
    assert parsed[3]["k"] == "e"

    # Self-mention and cross-episode repetition detection
    bad_plan = ChatStoryPlan(
        story_title_es="Test",
        group_name_es="Grupo",
        characters=[
            ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
            ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ],
        messages=[
            ChatMessageItem(index=0, kind="message", speaker="Luqui", text_es="Juro que vi a Luqui grabando algo raro en el pasillo"),
            ChatMessageItem(index=1, kind="message", speaker="Cami", text_es="Son las dos de la mañana, si mis papás escuchan vibrar el celular me lo quitan"),
            ChatMessageItem(index=2, kind="message", speaker="Luqui", text_es="El protagonista nunca grabó ese audio"),
            ChatMessageItem(index=3, kind="message", speaker="Cami", text_es="Si riegas sal en el piso tu mamá te va a dar un susto peor"),
        ],
    )
    prior_lines = [
        "Son las dos de la mañana, si mis papás escuchan vibrar el celular me lo quitan un mes",
        "Si riegas sal en el piso tu mamá te va a dar un susto peor que cualquier fantasma",
    ]
    issues = evaluate_story_deterministic_issues(
        bad_plan,
        intent=ChatStoryIntent(enabled=True, target_duration_s=30),
        prior_dialogue_lines=prior_lines,
    )
    joined = " | ".join(issues).lower()
    assert "el protagonista" in joined
    assert "tercera persona" in joined
    assert "repetidos" in joined

    # Luqui voice profile is unmistakably masculine young guy (not high feminine pitch, not old adult bass)
    sr = build_default_teen_horror_showrunner()
    luqui = next(c for c in sr.cast if c.slug == "luqui")
    vd = luqui.voice_description.lower()
    assert "masculine" in vd and "never feminine" in vd


class _BrokenJsonThenPlainLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self) -> None:
        self.calls = 0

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
        self.calls += 1
        if self.calls == 1:
            # Simulate malformed JSON on Call #1 -> must recover via plain-line retry, NEVER static fallback!
            content = "Lo siento, aquí va la historia sin formato válido {{{{"
        elif self.calls == 2:
            content = (
                "Teo: Chicos, me quedé encerrado en el laboratorio de ciencias después del timbre 😨\n"
                "Cami: ¿Cómo te quedaste encerrado si el profesor revisó el salón?\n"
                "Luqui: NO TOQUES LOS FRASCOS, dicen que en ese laboratorio se escuchan pasos de noche\n"
                "Teo: No es broma, alguien acaba de apagar la luz del pasillo desde afuera\n"
                "[AUDIO] Teo: Escuchen bajito, están girando la manija pero nadie contesta cuando grito\n"
                "Cami: Llama al conserje antes de que tus papás se enteren y te castiguen sin salir\n"
                "Teo: Ya llamé pero el teléfono del conserje está sonando adentro de este mismo salón 😱\n"
                "Luqui: Aléjate de la puerta del almacén, el conserje salió hace veinte minutos\n"
                "Cami: Acabo de ver al conserje caminando por la esquina de la escuela, entonces quién está ahí contigo\n"
                "Teo: La luz del laboratorio se prendió sola y hay una mochila escolar nueva en mi pupitre 😰"
            )
        else:
            content = json.dumps({"passed": True, "issues": []})
        return LLMResponse(
            content=content,
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_plain_line_failover_avoids_canned_fallback_when_json_fails() -> None:
    llm = _BrokenJsonThenPlainLLM()
    sr = build_default_teen_horror_showrunner()
    cast = [
        ChatCharacterSpec(name=m.name, slug=m.slug, side=m.side, gender=m.gender, personality_es=m.personality_es)
        for m in sr.cast
    ]
    plan = await plan_chat_story(
        llm_client=llm,
        model_id="stub",
        user_prompt="Historia nueva de estudiantes atrapados en el laboratorio del colegio",
        intent=ChatStoryIntent(enabled=True, genre="horror", target_duration_s=50, wants_photos=False),
        recurring_cast=cast,
    )
    assert llm.calls >= 2
    assert len(plan.messages) == 10
    assert "laboratorio de ciencias" in plan.messages[0].text_es.lower()
    assert "mi abuela decía" not in " ".join(m.text_es.lower() for m in plan.messages)
