"""Phase 43 tests: 2-stage Blueprint + Scene-by-Scene Micro-Burst Engine (5–10 min logic),
original recurring family/neighbor cast universe, micro-burst pause timing, multi-word speaker parser,
and 0-VRAM suspense/comedy piano ambient bed."""

from __future__ import annotations

import json
import wave
from pathlib import Path
from typing import Any

import pytest

from backend.audio_engine.sfx_engine import build_chat_story_ambient_bed_wav
from backend.db.chat_showrunner import (
    RECURRING_SUPPORTING_CAST,
    build_default_teen_horror_showrunner,
    compute_rotation_constraints,
    pick_supporting_cast_for_episode,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
)
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatStoryIntent,
    _normalize_messages,
    _parse_plain_script_lines,
    detect_chat_story_request,
    plan_chat_story,
)


def test_recurring_supporting_cast_universe_is_original_and_rotates() -> None:
    assert len(RECURRING_SUPPORTING_CAST) >= 8
    slugs = {m.slug for m in RECURRING_SUPPORTING_CAST}
    assert len(slugs) == len(RECURRING_SUPPORTING_CAST)
    # Zero plagiarism of reference channel names
    names_low = {m.name.lower() for m in RECURRING_SUPPORTING_CAST}
    assert "mike" not in names_low and "caja" not in names_low and "flora" not in names_low

    ep1_sup = pick_supporting_cast_for_episode(episodio_num=1, guest_type="familiar_o_vecino", include_guest=True, target_duration_s=360)
    ep2_sup = pick_supporting_cast_for_episode(
        episodio_num=2,
        guest_type="familiar_o_vecino",
        include_guest=True,
        target_duration_s=360,
        blocked_names=tuple(m.name for m in ep1_sup),
    )
    assert len(ep1_sup) == 2
    assert len(ep2_sup) == 2
    assert {m.slug for m in ep1_sup}.isdisjoint({m.slug for m in ep2_sup})


def test_microburst_pauses_and_multiword_family_speaker_parsing() -> None:
    raw_plain = """
    Papá de Teo: Teo
    Papá de Teo: No hagas ruido
    Papá de Teo: Cerré con llave tres veces
    Teo: ¿Qué pasó papá?
    Abuela Rosa: Dejen de dramatizar y bajen por pan
    """
    parsed = _parse_plain_script_lines(raw_plain)
    assert len(parsed) == 5
    assert parsed[0]["s"] == "Papá de Teo"
    assert parsed[4]["s"] == "Abuela Rosa"

    chars = [
        ChatCharacterSpec(name="Teo", slug="teo", side="right", gender="male"),
        ChatCharacterSpec(name="Papá de Teo", slug="papa_de_teo", side="left", gender="male"),
        ChatCharacterSpec(name="Abuela Rosa", slug="abuela_rosa", side="left", gender="female"),
    ]
    msgs = _normalize_messages(parsed, chars, allow_photos=False, genre="horror")
    assert msgs[0].speaker == "Papá de Teo"
    # Consecutive burst by same speaker uses snappy 0.15s pause; speaker change uses 0.25s!
    assert msgs[1].pause_after_s == pytest.approx(0.15, abs=0.01)
    assert msgs[2].pause_after_s == pytest.approx(0.15, abs=0.01)
    assert msgs[3].pause_after_s == pytest.approx(0.25, abs=0.01)
    assert msgs[4].speaker == "Abuela Rosa"


def test_zero_vram_ambient_bed_renders_10min_fast(tmp_path: Path) -> None:
    out_wav = tmp_path / "bed_10m.wav"
    res = build_chat_story_ambient_bed_wav(duration_s=600.0, genre="horror", output_path=out_wav)
    assert res["created"] is True
    assert out_wav.exists() and out_wav.stat().st_size > 1_000_000
    with wave.open(str(out_wav), "rb") as wf:
        assert wf.getnchannels() == 2
        assert wf.getframerate() == 44100
        dur = wf.getnframes() / float(wf.getframerate())
        assert 599.5 <= dur <= 600.5

    # Explicit "sin música" flag disables ambient bed
    intent_no = detect_chat_story_request("Historia de WhatsApp de 6 minutos sin música")
    intent_yes = detect_chat_story_request("Historia de WhatsApp de 6 minutos de terror suave")
    assert intent_no.explicit_no_music is True
    assert intent_yes.explicit_no_music is False


class _TwoStageStubLLM(BaseLLMClient):
    """Simulates Stage A (Master Blueprint + 5 immutable facts + scenes) + Stage B (Plain-text scenes)."""

    provider = "ollama"

    def __init__(self) -> None:
        self.calls = 0
        self.scene_prompts: list[str] = []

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
        temperature: float = 0.5,
        max_tokens: int = 1200,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        sys_txt = messages[0].content
        if self.calls == 1:
            bp = {
                "story_title_es": "La alarma de las dos y siete",
                "group_name_es": "Los de Siempre",
                "hook_quote_es": "Papá, ¿por qué está prendido el patio?",
                "rol_padres_es": "Papá de Teo revisó el seguro tres veces antes de acostarse.",
                "estado_grupo_es": "Al final era Don Julio buscando a su tortuga perdida.",
                "invitado_quien": "Papá de Teo",
                "hechos_fijos": [
                    "La puerta del patio tiene doble pasador por dentro.",
                    "Son las 2:07 AM y mamá viaja hasta el jueves.",
                    "Papá de Teo está en la planta baja tomando té.",
                    "Teo está arriba en su cuarto con la ventana abierta.",
                    "La explicación final es la tortuga de Don Julio tocando la reja.",
                ],
                "solucion_final_graciosa": "Era la tortuga gigante de Don Julio golpeando la puerta trasera por lechuga.",
                "escenas": [
                    {"num": 1, "bloque": "0:00-0:45 Gancho", "objetivo": "Se prende la luz del patio", "chiste_clave": "Papá defiende el recibo de luz", "dato_nuevo": "El seguro está puesto"},
                    {"num": 2, "bloque": "2:30-5:00 Escalada/Prueba", "objetivo": "Escuchan golpecitos lentos", "chiste_clave": "Luqui propone tirar arroz", "dato_nuevo": "Solo golpea abajo cerca del piso"},
                    {"num": 3, "bloque": "8:00-10:00 Cierre en alto", "objetivo": "Abren con linterna y ven la tortuga", "chiste_clave": "La tortuga quería lechuga", "dato_nuevo": "Don Julio la venía buscando"},
                ],
            }
            content = json.dumps(bp, ensure_ascii=False)
        else:
            self.scene_prompts.append(sys_txt)
            sc_idx = self.calls - 1
            if sc_idx == 1:
                content = (
                    "Teo: Chicos\n"
                    "Teo: La luz del patio se prendió sola\n"
                    "Cami: Son las dos de la mañana\n"
                    "Cami: Seguro fue el viento\n"
                    "Papá de Teo: Nadie toque nada\n"
                    "Papá de Teo: Yo cerré el pasador doble tres veces\n"
                    "Luqui: Si la luz se prende sola es señal clarísima\n"
                    "Luqui: Apaguen todo antes de que suba el recibo\n"
                    "Papá de Teo: Por fin alguien que piensa en la luz\n"
                    "Teo: Papá, algo tocó el vidrio abajo\n"
                    "Cami: ¿Arriba o pegado al suelo?\n"
                    "Teo: Justo pegado al suelo\n"
                )
            elif sc_idx == 2:
                content = (
                    "Luqui: Entonces es un duende chaparro\n"
                    "Luqui: Trae un sartén ahora mismo\n"
                    "Cami: Luqui, guarda el sartén por favor\n"
                    "Papá de Teo: Estoy en la cocina con mi linterna\n"
                    "Papá de Teo: Escucho tac, tac, tac muy despacio\n"
                    "Teo: No abras todavía papá\n"
                    "Teo: Espera que bajo en pantuflas\n"
                    "Cami: Si es un gato van a quedar en ridículo\n"
                    "Luqui: Yo ya voy saliendo a tu cuadra por si acaso\n"
                    "Papá de Teo: Voy a iluminar por la rendija\n"
                    "Teo: ¿Qué ves abajo?\n"
                    "Papá de Teo: Tiene caparazón\n"
                )
            else:
                content = (
                    "Cami: ¿Dijiste caparazón?\n"
                    "Papá de Teo: Es la tortuga enorme de Don Julio\n"
                    "Papá de Teo: Está mordiendo la manguera\n"
                    "Teo: Todo este susto por una tortuga\n"
                    "Teo: Y yo casi me escondo en el armario\n"
                    "Luqui: Oigan, ya llegué a la esquina con escoba en mano\n"
                    "Cami: Quédate ahí vigilando a la tortuga ninja\n"
                    "Papá de Teo: Le voy a dar una hoja de lechuga\n"
                    "Papá de Teo: Y mañana se la devuelvo a Don Julio\n"
                    "Teo: Papá, mejor ponle una foto de recuerdo\n"
                    "Luqui: Mañana invitan desayuno por hacerme correr\n"
                    "Cami: Buenas noches a todos y cierren bien el patio\n"
                )
        return LLMResponse(
            content=content,
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_two_stage_blueprint_and_scene_writer_preserves_facts_and_length() -> None:
    sr = build_default_teen_horror_showrunner()
    rot = compute_rotation_constraints(sr, [])
    papa = next(m for m in RECURRING_SUPPORTING_CAST if m.slug == "papa_de_teo")
    cast = [
        ChatCharacterSpec(name=m.name, slug=m.slug, side=m.side, gender=m.gender, personality_es=m.personality_es)
        for m in [*sr.cast, papa]
    ]
    llm = _TwoStageStubLLM()
    plan = await plan_chat_story(
        llm_client=llm,
        model_id="stub",
        user_prompt="Episodio diario de 3 minutos con Papá de Teo",
        intent=ChatStoryIntent(enabled=True, genre="horror", target_duration_s=180, wants_photos=False, is_daily_episode=True),
        recurring_cast=cast,
        showrunner=sr,
        rotation=rot,
    )
    assert llm.calls == 4  # 1 blueprint + 3 scene calls (NOT shrunk by a 26-line repair!)
    assert len(plan.hechos_fijos) == 5
    assert len(plan.scene_outline) == 3
    assert 36 <= len(plan.messages) <= 39
    assert plan.story_qc["mode"] == "multi_scene_guard"
    assert plan.story_qc["passed"] is True
    # Every scene received the immutable facts so logic never drifts!
    assert all("doble pasador" in sp.lower() for sp in llm.scene_prompts)
    # All 4 characters (Cami, Teo, Luqui + Papá de Teo) speak!
    speakers = {m.speaker for m in plan.messages}
    assert {"Cami", "Teo", "Luqui", "Papá de Teo"}.issubset(speakers)


def test_long_multi_sentence_bubble_splits_into_snappy_microbursts() -> None:
    from backend.llm.chat_story_director import ChatMessageItem, _split_long_bubbles_to_microbursts

    verbose = [
        ChatMessageItem(
            index=0,
            kind="message",
            speaker="Papá de Teo",
            text_es="No bajes todavía hijo. Cerré la puerta con llave tres veces. El de abajo no soy yo.",
            spoken_es="No bajes todavía hijo. Cerré la puerta con llave tres veces. El de abajo no soy yo.",
            pause_after_s=0.25,
        ),
        ChatMessageItem(
            index=1,
            kind="message",
            speaker="Teo",
            text_es="¿Cómo que no eres tú?",
            spoken_es="¿Cómo que no eres tú?",
            pause_after_s=0.25,
        ),
    ]
    split = _split_long_bubbles_to_microbursts(verbose)
    assert len(split) == 4
    assert split[0].speaker == split[1].speaker == split[2].speaker == "Papá de Teo"
    assert split[0].pause_after_s == pytest.approx(0.15, abs=0.01)
    assert split[1].pause_after_s == pytest.approx(0.15, abs=0.01)
    assert split[2].pause_after_s == pytest.approx(0.25, abs=0.01)
    assert split[3].speaker == "Teo"

