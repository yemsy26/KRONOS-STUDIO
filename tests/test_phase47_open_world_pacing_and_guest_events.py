"""Phase 47 tests: Open-world teen-life scenarios + 4 rotating ending archetypes, optimal 5-6 min
Facebook daily pacing, deduplicated guest entry/exit with natural spoken announcement, and
expanded F5-TTS Spanish phonetic cleanup."""

from __future__ import annotations

from pathlib import Path

from backend.audio_engine.voice_studio import sanitize_spanish_dialogue_for_f5
from backend.db.chat_showrunner import (
    ENDING_ARCHETYPES,
    ChatShowrunnerStore,
    DailyEpisodeRecord,
    build_default_teen_horror_showrunner,
    compute_rotation_constraints,
    get_spooky_pov_photo_prompt,
)
from backend.db.database import Database
from backend.llm.chat_story_director import (
    ChatCharacterSpec,
    ChatMessageItem,
    _enforce_guest_entrance_and_exit,
    detect_chat_story_request,
)


def test_open_world_showrunner_rotates_locations_and_four_ending_archetypes(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos.db")
    db.initialize()
    store = ChatShowrunnerStore(db)
    sr = store.seed_default_teen_horror_series()

    assert sr.min_duration_s == 270
    assert sr.max_duration_s == 390
    assert len(sr.phenomena_pool) >= 24
    assert len(sr.locations_pool) >= 20
    assert any("panadería" in p.lower() for p in sr.phenomena_pool)
    assert any("niño" in p.lower() for p in sr.phenomena_pool)
    assert any("cine" in p.lower() for p in sr.phenomena_pool)

    # Simulate 4 consecutive daily episodes: each episode rotates to a distinct ending archetype!
    history: list[DailyEpisodeRecord] = []
    seen_endings: list[str] = []
    for day_idx in range(1, 5):
        rot = compute_rotation_constraints(sr, history, today_iso=f"2026-12-{26 + day_idx:02d}")
        seen_endings.append(rot.ending_archetype)
        history.append(
            DailyEpisodeRecord(
                dia=rot.dia,
                episodio_num=rot.episodio_num,
                protagonista_problema=rot.protagonista_slug,
                fenomeno=rot.fenomeno,
                ubicacion_casa=rot.ubicacion_casa,
                hubo_invitado=rot.include_guest,
                invitado_tipo=rot.guest_type,
            )
        )
    assert seen_endings == [a[0] for a in ENDING_ARCHETYPES]
    # Open-world POV photo prompts match non-house scenes cleanly with zero people
    bakery_prompt = get_spooky_pov_photo_prompt("turno cerrando una panadería", "Panadería de barrio")
    assert "bakery" in bakery_prompt.lower() and "no humans" in bakery_prompt.lower()


def test_legacy_house_showrunner_auto_upgrades_to_open_world_on_ep4(tmp_path: Path) -> None:
    db = Database(tmp_path / "kronos.db")
    db.initialize()
    store = ChatShowrunnerStore(db)
    base = build_default_teen_horror_showrunner()
    legacy = base.model_copy(
        update={
            "min_duration_s": 300,
            "max_duration_s": 600,
            "phenomena_pool": base.phenomena_pool[:3],
            "locations_pool": base.locations_pool[:3],
        }
    )
    saved_legacy = store.upsert_showrunner(legacy)
    upgraded = store.upgrade_default_open_world_if_needed(saved_legacy)
    assert upgraded.min_duration_s == 270 and upgraded.max_duration_s == 390
    assert len(upgraded.phenomena_pool) >= 24

    # After 3 home episodes, Episode #4 immediately picks an open-world scenario (e.g. bakery)!
    hist = [
        DailyEpisodeRecord(
            dia=f"2026-12-2{i + 6}",
            episodio_num=i + 1,
            protagonista_problema=["cami", "teo", "luqui"][i],
            fenomeno=upgraded.phenomena_pool[i],
            ubicacion_casa=upgraded.locations_pool[i],
        )
        for i in range(3)
    ]
    rot4 = compute_rotation_constraints(upgraded, hist, today_iso="2026-12-30")
    assert "panadería" in rot4.fenomeno.lower()
    assert "panadería" in rot4.ubicacion_casa.lower()


def test_guest_entrance_announcement_and_single_entry_exit_deduplication() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
        ChatCharacterSpec(name="Tío Beto", slug="tio_beto", side="left", gender="male"),
    ]
    # Simulate Ep 3's exact bug: generic prior line + duplicated "[SISTEMA] Luqui añadió a Tío Beto -" mid-episode!
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Luqui", text_es="Qué miedo, algo suena afuera"),
        ChatMessageItem(index=1, kind="system_event", speaker="", text_es="Luqui añadió a Tío Beto"),
        ChatMessageItem(index=2, kind="message", speaker="Tío Beto", text_es="Aquí voy con mi linterna"),
        ChatMessageItem(index=3, kind="system_event", speaker="", text_es="Luqui añadió a Tío Beto -"),
        ChatMessageItem(index=4, kind="message", speaker="Tío Beto", text_es="Ya revisé todo afuera"),
        ChatMessageItem(index=5, kind="message", speaker="Cami", text_es="Gracias por ayudar"),
    ]
    fixed = _enforce_guest_entrance_and_exit(msgs, chars, protagonist_name="Luqui")
    entries = [m for m in fixed if m.kind == "system_event" and "añadió" in m.text_es.lower()]
    exits = [m for m in fixed if m.kind == "system_event" and "salió" in m.text_es.lower()]
    assert len(entries) == 1
    assert len(exits) == 1
    # Must announce adding Tío Beto right before the single entry system pill!
    entry_idx = fixed.index(entries[0])
    assert entry_idx >= 1
    assert fixed[entry_idx - 1].kind == "message"
    assert "tío beto" in fixed[entry_idx - 1].text_es.lower()
    assert fixed[entry_idx - 1].speaker == "Luqui"


def test_optimal_facebook_daily_duration_and_ep3_phonetic_traps() -> None:
    intent = detect_chat_story_request("Genera el episodio de hoy respetando el historial")
    assert intent.enabled is True and intent.is_daily_episode is True
    assert 270 <= intent.target_duration_s <= 360

    assert "tenis clásicos" in sanitize_spanish_dialogue_for_f5("Le gustaban las All-Stars rojas").lower()
    assert "aló" in sanitize_spanish_dialogue_for_f5("¡Aló, aloo! Aquí voy").lower()
    assert "raro" in sanitize_spanish_dialogue_for_f5("uhhh... qué creepy *manda audio").lower()
    assert "manda audio" not in sanitize_spanish_dialogue_for_f5("Yo tengo algo mejor... *manda audio").lower()
    assert "por favor" in sanitize_spanish_dialogue_for_f5("Tío Beto, porfa calma tu entusiasmo").lower()
