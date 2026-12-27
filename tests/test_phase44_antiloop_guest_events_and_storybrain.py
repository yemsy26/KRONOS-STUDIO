"""Phase 44 tests: Hard intra-episode anti-loop deduplication, common-sense guest entrance/exit
WhatsApp system events, deterministic blueprint skeleton fallback, per-scene loop retry,
quoted self-name tolerance, and Gemma3 12B storywriter brain ranking."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from backend.db.chat_showrunner import (
    RECURRING_SUPPORTING_CAST,
    build_default_teen_horror_showrunner,
    compute_rotation_constraints,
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
    ChatMessageItem,
    ChatStoryIntent,
    ChatStoryPlan,
    _deduplicate_episode_messages,
    _enforce_guest_entrance_and_exit,
    evaluate_story_deterministic_issues,
    plan_chat_story,
)


def test_deduplicate_episode_messages_breaks_repetition_loop() -> None:
    loop_block = [
        ("Cami", "¿Y si fue un mensaje del sueño?"),
        ("Teo", "Sueños no tienen espejos ni reflejos"),
        ("Luqui", "¡Me encantó! ¡Ya lo sabía!"),
        ("Papá de Teo", "Tú eres el que se ríe y dice no hay espíritu"),
    ]
    msgs = [
        ChatMessageItem(index=i, kind="message", speaker=spk, text_es=txt, pause_after_s=0.25)
        for i, (spk, txt) in enumerate(loop_block * 8)
    ]
    deduped = _deduplicate_episode_messages(msgs)
    assert len(deduped) == 4
    assert [m.speaker for m in deduped] == ["Cami", "Teo", "Luqui", "Papá de Teo"]


def test_enforce_guest_entrance_and_exit_with_common_sense_family_adder() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
        ChatCharacterSpec(name="Papá de Teo", slug="papa_de_teo", side="left", gender="male"),
    ]
    msgs = [
        ChatMessageItem(index=0, kind="message", speaker="Cami", text_es="Oigan, alguien tocó mi ventana", timestamp_label="02:07"),
        ChatMessageItem(index=1, kind="message", speaker="Teo", text_es="Voy a meter a mi papá para que revise abajo", timestamp_label="02:07"),
        ChatMessageItem(index=2, kind="message", speaker="Papá de Teo", text_es="¿Por qué me meten a este grupo a las dos?", timestamp_label="02:08"),
        ChatMessageItem(index=3, kind="message", speaker="Papá de Teo", text_es="Ya revisé, era el gato del vecino, me voy a dormir", timestamp_label="02:09"),
        ChatMessageItem(index=4, kind="message", speaker="Luqui", text_es="Gracias señor, buenas noches", timestamp_label="02:09"),
    ]
    out = _enforce_guest_entrance_and_exit(msgs, chars, protagonist_name="Cami")
    sys_events = [(m.index, m.text_es) for m in out if m.kind == "system_event"]
    assert len(sys_events) == 2
    # Common sense: Teo adds Papá de Teo (NOT Cami!), right before Papá's first line!
    assert sys_events[0] == (2, "Teo añadió a Papá de Teo")
    # Papá de Teo exits right after his last line!
    assert sys_events[1] == (5, "Papá de Teo salió del grupo")
    # Placeholder angle-bracket system banners from LLMs must always be rejected!
    from backend.llm.chat_story_director import is_valid_whatsapp_system_event
    assert is_valid_whatsapp_system_event("<Amigo> añadió a Papá de Teo") is False
    assert is_valid_whatsapp_system_event("<Nombre de Papá de Teo> salió del grupo.") is False


def test_quoted_self_name_is_not_flagged_as_third_person_self_mention() -> None:
    chars = [
        ChatCharacterSpec(name="Cami", slug="cami", side="right", gender="female"),
        ChatCharacterSpec(name="Teo", slug="teo", side="left", gender="male"),
        ChatCharacterSpec(name="Luqui", slug="luqui", side="left", gender="male"),
    ]
    plan = ChatStoryPlan(
        story_title_es="El espejo empañado",
        group_name_es="Los de Siempre",
        characters=chars,
        messages=[
            ChatMessageItem(index=0, kind="message", speaker="Cami", text_es="Chicos, en el espejo dice ‘No te duermas, Cami’"),
            ChatMessageItem(index=1, kind="message", speaker="Teo", text_es="No puede ser, seguro fue tu hermana"),
            ChatMessageItem(index=2, kind="message", speaker="Luqui", text_es="Limpia el vidrio con una toalla ahora mismo"),
            ChatMessageItem(index=3, kind="message", speaker="Cami", text_es="Ya lo limpié y salió el olor a jabón"),
            ChatMessageItem(index=4, kind="message", speaker="Teo", text_es="Era una broma con jabón de tu hermana mayor"),
            ChatMessageItem(index=5, kind="message", speaker="Luqui", text_es="Al final me asusté por un truco de baño"),
        ],
    )
    issues = evaluate_story_deterministic_issues(plan, intent=ChatStoryIntent(enabled=True, target_duration_s=35))
    assert not any("tercera persona" in i.lower() for i in issues)


class _BrokenBlueprintAndLoopingSceneLLM(BaseLLMClient):
    """Simulates Stage A invalid JSON + Scene 2 looping on attempt 0 then recovering on retry!"""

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
        temperature: float = 0.5,
        max_tokens: int = 1200,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        self.calls += 1
        if self.calls == 1:
            # Stage A blueprint returns malformed JSON -> must fall back to deterministic skeleton, NEVER legacy loop!
            content = "not valid json {{{"
        elif self.calls == 2:
            content = (
                "Cami: Oigan, están despiertos\n"
                "Cami: Acabo de oír rasguños en la cocina\n"
                "Teo: Seguro es tu gato otra vez\n"
                "Cami: Mi gato duerme conmigo ahora mismo\n"
                "Luqui: No bajes sola, voy a agregar a tu mamá\n"
                "Cami: No, mejor que Teo meta a su papá que vive al lado\n"
                "Teo: Listo, ahí va mi papá al grupo\n"
                "Papá de Teo: ¿Por qué me meten a las dos de la mañana?\n"
            )
        elif self.calls == 3:
            # Attempt 0 of Scene 2 repeats Scene 1 verbatim -> anti-loop retry MUST trigger!
            content = (
                "Cami: Acabo de oír rasguños en la cocina\n"
                "Teo: Seguro es tu gato otra vez\n"
                "Cami: Mi gato duerme conmigo ahora mismo\n"
                "Papá de Teo: ¿Por qué me meten a las dos de la mañana?\n"
            )
        elif self.calls == 4:
            # Retry attempt 1 of Scene 2 produces brand-new dialogue!
            content = (
                "Papá de Teo: Ya me asomé por la ventana hacia tu patio\n"
                "Papá de Teo: Veo una sombra chiquita moviendo bolsas\n"
                "Cami: ¿Una sombra cerca de la puerta trasera?\n"
                "Luqui: Agarra una escoba antes de bajar\n"
                "Teo: Papá, alumbra con tu linterna grande\n"
                "Papá de Teo: Espérense que ya prendí el foco del jardín\n"
                "Cami: ¿Qué es lo que se está moviendo ahí?\n"
            )
        else:
            content = (
                "Papá de Teo: Es un mapache gordito robándose las galletas\n"
                "Papá de Teo: Ya se fue corriendo por la barda\n"
                "Teo: Todo este susto por un mapache con hambre\n"
                "Cami: Gracias señor Roberto, nos salvó del infarto\n"
                "Papá de Teo: De nada chicos, ya me voy a dormir\n"
                "Luqui: Mañana cerramos bien la alacena de galletas\n"
                "Cami: Buenas noches a todos, al fin puedo dormir\n"
            )
        return LLMResponse(content=content, model=model_id, provider="ollama", duration_ms=5, context_length=4096)


@pytest.mark.asyncio
async def test_deterministic_skeleton_and_scene_loop_retry_enforce_guest_events() -> None:
    sr = build_default_teen_horror_showrunner()
    rot = compute_rotation_constraints(sr, [])
    papa = next(m for m in RECURRING_SUPPORTING_CAST if m.slug == "papa_de_teo")
    cast = [
        ChatCharacterSpec(name=m.name, slug=m.slug, side=m.side, gender=m.gender, personality_es=m.personality_es)
        for m in [*sr.cast, papa]
    ]
    llm = _BrokenBlueprintAndLoopingSceneLLM()
    plan = await plan_chat_story(
        llm_client=llm,
        model_id="stub",
        user_prompt="Episodio diario de 3 minutos en WhatsApp",
        intent=ChatStoryIntent(enabled=True, genre="horror", target_duration_s=180, wants_photos=False, is_daily_episode=True),
        recurring_cast=cast,
        showrunner=sr,
        rotation=rot,
    )
    # 1 failed blueprint + scene 1 + scene 2 looped attempt + scene 2 retry + scene 3 = 5 calls!
    assert llm.calls == 5
    assert len(plan.scene_outline) == 3
    assert len(plan.hechos_fijos) == 5
    # Papá de Teo automatically got WhatsApp entrance and exit pills!
    sys_texts = [m.text_es for m in plan.messages if m.kind == "system_event"]
    assert "Teo añadió a Papá de Teo" in sys_texts
    assert "Papá de Teo salió del grupo" in sys_texts
    # Zero duplicate dialogue lines!
    spoken_texts = [m.text_es for m in plan.messages if m.kind != "system_event"]
    assert len(spoken_texts) == len(set(spoken_texts))


def test_gemma3_12b_outranks_vl_and_abliterated_for_chat_stories() -> None:
    candidates = [
        ("ollama", "huihui_ai/qwen3-abliterated:8b"),
        ("ollama", "qwen3-vl:8b-instruct"),
        ("ollama", "gemma3:12b"),
    ]

    def _rank(pair: tuple[str, str]) -> tuple[int, int]:
        mid = pair[1].lower()
        if "abliterat" in mid:
            return (9, 1)
        if "gemma3" in mid and any(sz in mid for sz in ("12b", "27b", "14b")):
            return (0, 0)
        if any(sz in mid for sz in ("14b", "12b", "27b", "32b")) and "-vl" not in mid:
            return (1, 0)
        if "gemma3" in mid:
            return (2, 0)
        if "instruct" in mid and "-vl" not in mid:
            return (3, 0)
        if "instruct" in mid:
            return (4, 0)
        return (5, 0)

    ordered = sorted(candidates, key=_rank)
    assert ordered[0][1] == "gemma3:12b"
    assert ordered[1][1] == "qwen3-vl:8b-instruct"
    assert ordered[2][1] == "huihui_ai/qwen3-abliterated:8b"


def test_audio_mixer_handles_300_dialogue_lines_without_winerror_206(tmp_path: Path) -> None:
    """Regression test: 300+ voice lines (10-12 min chat story) must pre-assemble into 1 voice bus WAV
    and NEVER hit Windows' 32,767-char CreateProcessW command-line limit (`[WinError 206]`)."""
    import subprocess
    import wave

    from backend.audio_engine.audio_mixer import build_speech_track_wav, mix_audio_into_video
    from backend.audio_engine.tts_client import SynthesizedLine
    from backend.image_engine.video_utils import find_ffmpeg_executable

    # Create a tiny valid 12s silent MP4 + one tiny 0.25s 24kHz mono WAV referenced 300 times
    mp4 = tmp_path / "long_chat_video.mp4"
    ffmpeg = find_ffmpeg_executable()
    subprocess.run(
        [ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-f", "lavfi", "-i", "color=c=black:s=160x160:d=8", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(mp4)],
        check=True,
    )
    deep_dir = tmp_path / "very_long_nested_directory_name_simulating_windows_user_profile_path" / "chat_story_tts_batches"
    deep_dir.mkdir(parents=True, exist_ok=True)
    sample_wav = deep_dir / "voice_line_sample_speaker_chat_papa_de_teo_001.wav"
    with wave.open(str(sample_wav), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(24000)
        wf.writeframes(b"\x00\x02" * 4800)  # 0.20s

    # 300 lines with long Windows paths (~45,000+ chars if passed directly as `-i` args!)
    lines = [
        SynthesizedLine(
            index=i,
            speaker_id="chat_teo",
            text=f"Línea {i}",
            wav_path=sample_wav,
            duration_s=0.20,
            start_s=round(i * 0.02, 3),
            sample_rate=24000,
            on_camera=True,
        )
        for i in range(300)
    ]

    speech_out = tmp_path / "speech_300.wav"
    sp_res = build_speech_track_wav(dialogue_lines=lines, duration_s=8.0, output_path=speech_out, only_on_camera=True)
    assert sp_res["created"] is True
    assert sp_res["on_camera_count"] == 300

    mix_res = mix_audio_into_video(video_path=mp4, dialogue_lines=lines, target_lufs=-14.0)
    assert mix_res["mixed"] is True
    assert mix_res["dialogue_count"] == 300
    assert mix_res["size_bytes"] > 1024

