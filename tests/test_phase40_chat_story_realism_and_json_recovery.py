"""Phase 40 tests: Truncated JSON salvager, zero-human dark POV in-chat photos,
youthful teenage cast voice profiles, Spanish loanword TTS hygiene, and clean fallback."""

from __future__ import annotations

from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.db.chat_showrunner import (
    build_default_teen_horror_showrunner,
    compute_rotation_constraints,
    get_spooky_pov_photo_prompt,
)
from backend.llm.chat_story_director import (
    ChatStoryIntent,
    _extract_json_object,
    _fallback_chat_story,
    _sanitize_in_chat_photo_prompt,
)


def test_truncated_json_salvager_recovers_completed_messages() -> None:
    truncated = (
        '{"story_title_es": "Ruido en el Techo", "group_name_es": "Los Tres", '
        '"messages": ['
        '{"kind": "message", "speaker": "Teo", "text_es": "Escuchen esto, algo camina arriba"}, '
        '{"kind": "message", "speaker": "Cami", "text_es": "Seguro es el gato del vecino"}, '
        '{"kind": "message", "speaker": "Luqui", "text_es": "NO, el vecino no tiene gato'
    )
    recovered = _extract_json_object(truncated)
    assert recovered is not None
    assert recovered["story_title_es"] == "Ruido en el Techo"
    assert len(recovered["messages"]) == 2
    assert recovered["messages"][0]["speaker"] == "Teo"


def test_zero_human_spooky_pov_photos_strip_people_and_phones() -> None:
    dirty = "candid handheld smartphone flash photo of a blurred man holding a phone in a dark hallway"
    clean = _sanitize_in_chat_photo_prompt(dirty, genre="horror")
    low = clean.lower()
    assert "smartphone" not in low
    assert "holding a phone" not in low
    assert "blurred man" not in low
    assert "no people" in low or "no humans" in low
    assert "no phone in frame" in low
    assert "no text" in low

    pov = get_spooky_pov_photo_prompt(
        "Sombra con zapatillas parada detrás de la puerta del cuarto",
        "Pasillo del segundo piso frente al cuarto de los papás",
    )
    assert "no humans" in pov.lower()
    assert "no phone in frame" in pov.lower()
    assert "smartphone" not in pov.lower()


def test_teen_voice_profiles_loanword_hygiene_and_clean_fallback() -> None:
    sr = build_default_teen_horror_showrunner()
    for member in sr.cast:
        vd = member.voice_description.lower()
        assert "teen" in vd or "adolescent" in vd
        assert "deep resonant adult" not in vd

    # Loanwords map cleanly to natural Spanish for F5-TTS (eliminating '¿Quién pasó el link' -> 'Cuin')
    cleaned = sanitize_spanish_dialogue_for_f5("¿Quién pasó el link del chat con el wifi del closet?")
    low_c = cleaned.lower()
    assert "enlace" in low_c and "link" not in low_c
    assert "internet" in low_c and "wifi" not in low_c
    assert "armario" in low_c and "closet" not in low_c

    # Clean fallback has zero 'portal doméstico' and uses natural Spanish articles ('en el pasillo...')
    rot = compute_rotation_constraints(sr, [], today_iso="2026-12-26")
    fb = _fallback_chat_story(
        "Genera el episodio de hoy",
        ChatStoryIntent(enabled=True, genre="horror", is_daily_episode=True, target_duration_s=120),
        showrunner=sr,
        rotation=rot,
    )
    all_txt = " ".join(m.text_es.lower() for m in fb.messages)
    assert "portal doméstico" not in all_txt
    assert "en el baño" in all_txt or "en el pasillo" in all_txt or "en la " in all_txt
    photo_msgs = [m for m in fb.messages if m.kind == "photo"]
    assert photo_msgs and "smartphone" not in photo_msgs[0].photo_prompt_en.lower()
    assert "no humans" in photo_msgs[0].photo_prompt_en.lower()
