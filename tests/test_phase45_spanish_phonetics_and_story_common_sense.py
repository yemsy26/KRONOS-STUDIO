"""Phase 45 tests: Spanish F5-TTS phonetic hygiene (AM/PM, OMG/OK, stretched letters, laughs, multi-question '¿',
'Quizás'->'Tal vez'), dynamic Audio QC timeout, family ownership rules/cleanup, and WhatsApp spatial distance logic."""

from __future__ import annotations

from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    _build_family_and_distance_rules,
    _fix_family_ownership_slips,
)


def test_spanish_f5_phonetic_hygiene_fixes_am_laughs_stretched_letters_and_questions() -> None:
    # "dos AM" -> "dos de la mañana" (NEVER "dos amo"!)
    s1 = sanitize_spanish_dialogue_for_f5("El espejo está empañado. A las dos AM")
    assert "dos de la mañana" in s1.lower()
    assert " am" not in s1.lower()

    # Stretched chat laughs ("jajajaja") -> natural "Ja, ja," (NEVER "yajajaja"!)
    s2 = sanitize_spanish_dialogue_for_f5("jajajaja qué dramática eres")
    assert s2.startswith("Ja, ja,")
    assert "jajajaja" not in s2.lower()

    # Stretched chat letters ("Daleeee", "másss", "Nooooo") -> clean Spanish words
    s3 = sanitize_spanish_dialogue_for_f5("¿Escrito qué?! Daleeee acércate másss Nooooo")
    assert "daleeee" not in s3.lower() and "dale" in s3.lower()
    assert "másss" not in s3.lower() and "más" in s3.lower()
    assert "nooooo" not in s3.lower()

    # English chat acronyms ("OMG", "OK", "WTF", "online") -> Spanish
    s4 = sanitize_spanish_dialogue_for_f5("OMG ok bro esto es súper creepy online")
    assert "dios mío" in s4.lower()
    assert "bueno" in s4.lower()
    assert "hermano" in s4.lower()
    assert "en línea" in s4.lower()
    assert "omg" not in s4.lower()

    # Multi-question line restores opening '¿' on EVERY question clause (prevents "Kwe onda"!)
    s5 = sanitize_spanish_dialogue_for_f5("Dibujado? Qué onda?")
    assert "¿Dibujado?" in s5
    assert "¿qué onda?" in s5.lower()

    # "Quizás" -> "tal vez" (prevents English Qu->Kw "Kwisás") + breath comma after leading vocative
    s6 = sanitize_spanish_dialogue_for_f5("Quizás sea una broma")
    assert "tal vez" in s6.lower() and "quizás" not in s6.lower()
    s7 = sanitize_spanish_dialogue_for_f5("Cállate Luqui no es gracioso")
    assert s7.startswith("Cállate, Luqui")

    # Pure `!!!!` must become `.`, NEVER a `?` question!
    s8 = sanitize_spanish_dialogue_for_f5("No es un fantasma!!!! Es algo real")
    assert "¿" not in s8 and "?" not in s8
    assert "No es un fantasma. Es algo real" in s8


def test_family_ownership_and_spatial_distance_rules_and_cleanup() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
        ChatCharacterSpec(name="Papá de Teo", slug="papa_de_teo", side="left", gender="male"),
    ]
    rules = _build_family_and_distance_rules(chars, protagonist_name="Cami")
    low = rules.lower()
    assert "casas separadas" in low
    assert "nunca están en la misma habitación" in low
    assert "únicamente el papá de teo" in low
    assert "señor roberto" in low

    # Deterministic cleanup fixes Teo referring to his own dad in 3rd person!
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Teo", text_es="Ya veo al papá de Teo riendo así"),
        ChatMessageItem(index=1, kind="message", speaker="Teo", text_es="Papá de Teo, ¿ya revisaste abajo?"),
        ChatMessageItem(index=2, kind="message", speaker="Cami", text_es="Ojalá el papá de Teo revise el patio"),
    ]
    fixed = _fix_family_ownership_slips(msgs, chars)
    assert "a mi papá" in fixed[0].text_es.lower()
    assert "papá de teo" not in fixed[0].text_es.lower()
    assert fixed[1].text_es.startswith("Papá,")
    # Cami CAN still say "el papá de Teo" because he is Teo's dad, NOT hers!
    assert "el papá de teo" in fixed[2].text_es.lower()
