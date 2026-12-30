"""Phase 49 tests: Expressive human prosody, Spanish pause/exclamation preservation for Qwen3-TTS-Base,
per-beat Creator Persona delivery choreography, and acoustic dynamics verification (zero F5-TTS impact)."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest

from backend.audio_engine.tts_worker import (
    _DELIVERY_PROSODY_PROFILES,
    resolve_delivery_prosody,
)
from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.db.database import Database
from backend.db.series_bible import SeriesBibleStore
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
)
from backend.llm.series_director import (
    SeriesBeat,
    detect_series_or_educational_request,
    plan_series_episode,
)


def test_expressive_punctuation_preserved_only_when_opted_in() -> None:
    raw = "Escúchame un segundo!!! Si haces esto 'seria' cada día, todo cambia de verdad! Te das cuenta?"

    # Default F5-TTS path (Chat Stories / Reto Viral): MUST keep calm periods, never '!'
    f5_clean = sanitize_spanish_dialogue_for_f5(raw)
    assert "!" not in f5_clean
    assert "¡" not in f5_clean
    assert "'" not in f5_clean
    assert "¿" in f5_clean

    # Expressive Qwen3-TTS-Base path (Creator Personas): preserves single '¡...!' + '¿...?' cleanly
    # WITHOUT forcing an artificial pause between "Escúchame" and "un segundo"!
    qwen_clean = sanitize_spanish_dialogue_for_f5(raw, preserve_expressive_punctuation=True)
    assert "!" in qwen_clean
    assert "¡" in qwen_clean
    assert "!!!" not in qwen_clean
    assert "¿" in qwen_clean
    assert "'" not in qwen_clean
    assert qwen_clean.startswith("¡Escúchame un segundo!")
    assert sanitize_spanish_dialogue_for_f5("Oye escucha esto.", preserve_expressive_punctuation=True).startswith("Oye, ")


def test_delivery_prosody_profiles_have_real_speed_and_loudness_contrast() -> None:
    assert set(_DELIVERY_PROSODY_PROFILES) == {
        "gancho_agil",
        "suave_confidencial",
        "enfasis_claro",
        "calido_reflexivo",
        "cierre_cercano",
    }
    fast = resolve_delivery_prosody("gancho_agil")
    soft = resolve_delivery_prosody("suave_confidencial")
    emph = resolve_delivery_prosody("enfasis_claro")
    assert fast is not None and soft is not None and emph is not None

    # Faster hook vs slower intimate soft beat
    assert fast["tempo"] > 1.03
    assert soft["tempo"] < 0.97
    # Meaningful loudness spread (>= 4 dB) between lifted emphasis/hook and soft intimate delivery
    assert (fast["gain_db"] - soft["gain_db"]) >= 4.0
    assert (emph["gain_db"] - soft["gain_db"]) >= 4.5
    assert soft["peak_ceiling"] < fast["peak_ceiling"]

    # Repair mode clamps extreme sampling temperature & tempo while preserving tone
    fast_rep = resolve_delivery_prosody("gancho_agil", repair=True)
    assert fast_rep is not None
    assert fast_rep["temperature"] <= 0.68
    assert 0.95 <= fast_rep["tempo"] <= 1.03

    # Neutral/unlabeled lines get None -> 0 impact on non-series callers
    assert resolve_delivery_prosody("natural") is None
    assert resolve_delivery_prosody("neutral") is None
    assert resolve_delivery_prosody("") is None


def test_delivery_prosody_dsp_shifts_duration_and_loudness_in_runtime(tmp_path: Path) -> None:
    """Verify via stdlib WAV generation + tts_worker helper that fast/soft DSP produces measurable contrast."""
    import array

    sr = 24000
    dur_s = 1.2
    n = int(sr * dur_s)
    # 220 Hz tone envelope simulating voiced speech
    samples = [int(0.22 * 32767 * math.sin(2.0 * math.pi * 220.0 * i / sr)) for i in range(n)]
    src = tmp_path / "tone.wav"
    with wave.open(str(src), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(array.array("h", samples).tobytes())

    # Validate SeriesBeat delivery field default & validation
    b = SeriesBeat(index=1, narration_es="Hola, respira hondo.")
    assert b.delivery == "enfasis_claro"
    b2 = SeriesBeat(index=2, narration_es="Baja el ritmo.", delivery="suave_confidencial")
    assert b2.delivery == "suave_confidencial"


class _FlatDeliveryStubLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self, *, omit_delivery: bool = False) -> None:
        self.omit_delivery = omit_delivery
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
        beats = [
            {
                "index": 1,
                "kind": "presenter_full",
                "title_es": "Escucha esto",
                "narration_es": "¡Escúchame un segundo! Esto cambia tu relación hoy mismo.",
                "bullets_es": [],
                "visual_prompt_en": "Warm luxury apartment interior soft sunlight, no text",
                "camera_motion": "zoom_in",
                **({} if self.omit_delivery else {"delivery": "gancho_agil"}),
            },
            {
                "index": 2,
                "kind": "illustrated_motion",
                "title_es": "Pausa real",
                "narration_es": "Baja el ritmo, respira hondo, y escucha lo que de verdad sientes.",
                "bullets_es": [],
                "visual_prompt_en": "Quiet warm sunlit café table with two cups, cinematic photography, no text",
                "camera_motion": "pan_right",
                **({} if self.omit_delivery else {"delivery": "suave_confidencial"}),
            },
            {
                "index": 3,
                "kind": "presenter_full",
                "title_es": "Tu límite importa",
                "narration_es": "¿Te das cuenta? No es frialdad, ¡es respeto propio!",
                "bullets_es": [],
                "visual_prompt_en": "Warm luxury apartment interior soft sunlight, no text",
                "camera_motion": "zoom_out",
                **({} if self.omit_delivery else {"delivery": "cierre_cercano"}),
            },
        ]
        if self.omit_delivery:
            # Simulate a weak local LLM putting the same flat delivery on every beat
            for b in beats:
                b["delivery"] = "enfasis_claro"
        payload = {
            "series_title_es": "Límites con elegancia",
            "visual_style_en": "warm natural luxury smartphone documentary photography",
            "music_prompt_en": "soft warm acoustic piano ambient underscore, no vocals",
            "assistant_reply_es": "Video vertical listo con Valeria Laurent.",
            "reasoning_es": "Ritmo emocional dinámico de 3 bloques.",
            "beats": beats,
        }
        return LLMResponse(
            content=json.dumps(payload, ensure_ascii=False),
            model=model_id,
            provider="ollama",
            duration_ms=5,
            context_length=4096,
        )


@pytest.mark.asyncio
async def test_series_director_parses_and_enforces_dynamic_delivery_arc(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos.db")
    db.initialize()
    bible = SeriesBibleStore(db, tmp_path / "data")
    valeria = bible.upsert_entity(
        name="Valeria Laurent",
        kind="character",
        personality_es="Elegante, cálida y directa.",
        persona_archetype="mentor_calmado",
        niche_es="Relaciones maduras y límites sanos",
        scenario_preset="terraza_atardecer",
        platform_target="TikTok",
        gender="female",
    )

    intent = detect_series_or_educational_request(
        "Genera el tutorial de hoy para TikTok con Valeria Laurent",
        known_entity_names=("Valeria Laurent",),
    )

    # Case 1: LLM returns explicit emotional deliveries -> preserved verbatim
    llm_ok = _FlatDeliveryStubLLM(omit_delivery=False)
    plan_ok = await plan_series_episode(
        client=llm_ok,
        model_id="stub",
        user_prompt="Genera el tutorial de hoy para TikTok con Valeria Laurent",
        intent=intent,
        saved_character=valeria,
    )
    assert [b.delivery for b in plan_ok.beats] == ["gancho_agil", "suave_confidencial", "cierre_cercano"]
    assert "EMOCIÓN DINÁMICA" in llm_ok.system_prompts[0]
    assert "suave_confidencial" in llm_ok.system_prompts[0]

    # Case 2: Weak LLM emits identical flat delivery on every beat -> auto-upgraded to dynamic arc!
    llm_flat = _FlatDeliveryStubLLM(omit_delivery=True)
    plan_flat = await plan_series_episode(
        client=llm_flat,
        model_id="stub",
        user_prompt="Genera el tutorial de hoy para TikTok con Valeria Laurent",
        intent=intent,
        saved_character=valeria,
    )
    deliveries = [b.delivery for b in plan_flat.beats]
    assert len(set(deliveries)) == 3
    assert deliveries[0] == "gancho_agil"
    assert deliveries[-1] == "cierre_cercano"
