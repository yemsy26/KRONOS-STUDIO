"""Autonomous audio director: detects voice/Foley intent and casts realistic multi-voice scripts."""

from __future__ import annotations

import re
from typing import Any

from pydantic import BaseModel, Field

from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError
from backend.llm.prompt_translator import extract_json_object, visual_directions

from .voice_check import words

MUTE_AUDIO_CUES: tuple[str, ...] = (
    "sin audio",
    "sin sonido",
    "mudo",
    "en silencio",
    "silencioso",
    "no audio",
    "muted",
    "silent video",
    "without sound",
)
DIALOGUE_INTENT_CUES: tuple[str, ...] = (
    "diciendo",
    "dice ",
    "dicen ",
    "diga ",
    "digan ",
    "hablando",
    "habla ",
    "hablan ",
    "narrado",
    "narrando",
    "narrador",
    "narradora",
    "narración",
    "narracion",
    "voz en off",
    "con voz",
    "con voces",
    "dos voces",
    "múltiples voces",
    "multiples voces",
    "varias voces",
    "diálogo",
    "dialogo",
    "conversación",
    "conversacion",
    "conversan",
    "conversando",
    "charlan",
    "susurra",
    "susurrando",
    "grita",
    "gritando",
    "exclama",
    "cuenta una historia",
    "contando",
    "explicando",
    "explica ",
    "anuncio",
    "comercial",
    "spot ",
    "voiceover",
    "narrator",
    "dialogue",
    "speaking",
    "saying",
    "talking",
)
OFF_CAMERA_NARRATION_CUES: tuple[str, ...] = (
    "voz en off",
    "voiceover",
    "voice over",
    "narrado",
    "narrando",
    "narrador",
    "narradora",
    "narración",
    "narracion",
    "locutor",
    "locutora",
    "narrator",
    "announcer",
)
ON_CAMERA_SPEECH_CUES: tuple[str, ...] = (
    "mirando a la cámara",
    "mirando a la camara",
    "a cámara",
    "a camara",
    "hablando",
    "habla ",
    "hablan ",
    "diciendo",
    "dice ",
    "dicen ",
    "diga ",
    "digan ",
    "conversación",
    "conversacion",
    "conversan",
    "conversando",
    "diálogo",
    "dialogo",
    "charlan",
    "responde",
    "pregunta",
    "susurra",
    "susurrando",
    "grita",
    "gritando",
    "exclama",
    "cantando",
    "canta ",
    "sincronizando labios",
    "lip sync",
    "lipsync",
    "boca moviéndose",
    "boca moviendose",
    "mueve los labios",
    "speaking to camera",
    "talking to camera",
    "talking",
    "speaking",
    "saying",
)
OFF_CAMERA_SPEAKER_IDS: frozenset[str] = frozenset(
    {
        "narrador",
        "narradora",
        "narrator",
        "voz_en_off",
        "voiceover",
        "voice_over",
        "locutor",
        "locutora",
        "announcer",
        "off",
    }
)
MUSIC_INTENT_CUES: tuple[str, ...] = (
    "música",
    "musica",
    "banda sonora",
    "fondo musical",
    "banda musical",
    "canción",
    "cancion",
    "melodía",
    "melodia",
    "instrumental",
    "orquesta",
    "orquestal",
    "tráiler",
    "trailer",
    "guitarra",
    "piano",
    "violín",
    "violin",
    "chelo",
    "cello",
    "sintetizador",
    "jazz",
    "lo-fi",
    "lofi",
    "soundtrack",
    "music",
    "score",
)
_QUOTED_SPEECH_RE = re.compile(r'(?:"[^"]{4,}"|«[^»]{4,}»|“[^”]{4,}”)')


class AudioIntent(BaseModel):
    """Autonomous decision on whether a video needs ambient Foley, multi-voice speech, and lip-sync."""

    enabled: bool = True
    wants_foley: bool = True
    wants_dialogue: bool = False
    wants_lipsync: bool = False
    wants_music: bool = False
    reason: str = ""


class VoiceCharacter(BaseModel):
    """Acoustic casting specification for one distinct realistic speaker."""

    speaker_id: str = Field(min_length=1, max_length=40)
    voice_description: str = Field(min_length=10, max_length=320)
    language: str = "Spanish"


class DialogueLine(BaseModel):
    """Timed spoken dialogue or narration line assigned to a cast speaker."""

    speaker_id: str = Field(min_length=1, max_length=40)
    text: str = Field(min_length=2, max_length=420)
    start_s: float = Field(default=0.2, ge=0.0)
    emotion: str = "natural"
    on_camera: bool = False
    shot_index: int | None = Field(default=None, ge=1)
    face_position: str = ""


class AudioScript(BaseModel):
    """Complete audio direction for a video clip or multi-shot sequence."""

    foley_prompt: str = ""
    foley_negative: str = "music, background music, BGM, singing, distorted noise"
    music_prompt: str = ""
    cast: list[VoiceCharacter] = Field(default_factory=list)
    dialogue_lines: list[DialogueLine] = Field(default_factory=list)


def detect_audio_intent(user_prompt: str) -> AudioIntent:
    """Autonomously classify whether a video prompt wants Foley ambience, multi-voice dialogue, or mute."""
    raw = (user_prompt or "").strip()
    if not raw:
        return AudioIntent(enabled=True, wants_foley=True, wants_dialogue=False, reason="Foley ambiental")
    low = f" {raw.lower()} "

    directions = visual_directions(raw).lower()
    # A silent closing reaction must not mute earlier turns or the score.
    mute_scope = re.sub(r"\b(?:al terminar|al final(?:izar)?|[úu]ltima toma|cierre|finalmente)\b"
                        r"[^.!?\n]{0,120}?\b(?:en silencio|silencios[ao])\b", "", directions)
    if any(cue in mute_scope for cue in MUTE_AUDIO_CUES):
        return AudioIntent(
            enabled=False,
            wants_foley=False,
            wants_dialogue=False,
            wants_music=False,
            reason="Silencio pedido explícitamente",
        )

    conversation = bool(re.search(
        r"\b(?:conversa(?:n|r|ndo)?|charla(?:n|r|ndo)?|dialoga(?:n|r|ndo)?|"
        r"platican?|intercambian palabras|voces (?:naturales|realistas|en esp[aá]nol))\b", low
    ))
    wants_dialogue = conversation or any(cue in low for cue in DIALOGUE_INTENT_CUES) or bool(
        _QUOTED_SPEECH_RE.search(raw)
    )
    if re.search(r"\bsin (?:voces|di[aá]logos?|conversaci[oó]n|hablar)\b", low) and not _QUOTED_SPEECH_RE.search(raw):
        wants_dialogue = False
    wants_music = any(cue in low for cue in MUSIC_INTENT_CUES) and not re.search(
        r"\b(?:sin (?:la )?m[uú]sica|sin banda sonora|no music|without music)\b", directions
    )
    has_off_camera_cue = any(cue in low for cue in OFF_CAMERA_NARRATION_CUES)
    has_on_camera_cue = any(cue in low for cue in ON_CAMERA_SPEECH_CUES)
    # Trigger lip-sync when a visible character speaks on screen; keep OFF for pure off-screen narration/voiceover.
    wants_lipsync = bool(wants_dialogue and (has_on_camera_cue or not has_off_camera_cue))

    if wants_dialogue and wants_lipsync:
        reason = "Voces realistas + Lip-Sync + Foley sincronizado"
    elif wants_dialogue:
        reason = "Narración realista en off + Foley sincronizado"
    elif wants_music:
        reason = "Foley ambiental + música"
    else:
        reason = "Foley ambiental sincronizado"
    return AudioIntent(
        enabled=True,
        wants_foley=True,
        wants_dialogue=wants_dialogue,
        wants_lipsync=wants_lipsync,
        wants_music=wants_music,
        reason=reason,
    )


def _default_foley_negative(*, wants_dialogue: bool, wants_music: bool) -> str:
    parts = ["distorted noise", "harsh static", "clipping"]
    if not wants_music:
        parts.extend(("music", "background music", "BGM", "singing"))
    if wants_dialogue:
        parts.extend(
            (
                "human speech",
                "talking",
                "voices",
                "whispering",
                "mumbling",
                "narration",
                "English speech",
                "gibberish",
                "vocal",
                "chatter",
                "laughter",
                "breathing",
                "sighs",
            )
        )
    return ", ".join(parts)


_FOLEY_VOCAL_WORD_SUBS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bwind\s+whispers?\b", re.IGNORECASE), "soft wind blowing"),
    (re.compile(r"\bwhispers?\b|\bwhispering\b", re.IGNORECASE), "soft rustling"),
    (re.compile(r"\bmurmurs?\b|\bmurmuring\b|\bmumbling\b", re.IGNORECASE), "low ambient hum"),
    (
        re.compile(
            r"\b(?:human\s+)?(?:voices?|speech|talking|speaking|narration|chatter|vocals?|singing|sighs?|breathing|laughter)\b",
            re.IGNORECASE,
        ),
        "",
    ),
)


def sanitize_foley_prompt(foley_prompt: str, *, wants_dialogue: bool) -> str:
    """Remove vocal/whisper trigger words from MMAudio prompts so Foley never hallucinates English voices."""
    cleaned = (foley_prompt or "").strip()
    if wants_dialogue and cleaned:
        for pattern, repl in _FOLEY_VOCAL_WORD_SUBS:
            cleaned = pattern.sub(repl, cleaned)
        cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
        cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;")
    if len(cleaned) < 6:
        cleaned = (
            "realistic natural environmental ambience and subtle physical movement foley, no human voices"
            if wants_dialogue
            else "realistic natural environmental ambience and subtle physical movement foley matching the scene"
        )
    elif wants_dialogue and "no human" not in cleaned.lower():
        cleaned = f"{cleaned}, pure environmental foley only"
    return cleaned[:280]


def sanitize_music_prompt(music_prompt: str, *, scene_context: str = "") -> str:
    """Ensure dedicated `MusicGen` prompts stay 100% pure instrumental stereo score with zero vocals."""
    cleaned = re.sub(
        r"\b(?:vocals?|singing|singer|lyrics?|choir\s+singing|rap|spoken\s+word)\b",
        "",
        (music_prompt or "").strip(),
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;")
    if len(cleaned) < 8:
        ctx_low = (scene_context or "").lower()
        if any(w in ctx_low for w in ("rain", "night", "fire", "library", "myster", "dark", "suspens")):
            cleaned = "warm atmospheric cinematic film underscore, soft solo cello and gentle felt piano, mysterious moody pacing"
        elif any(w in ctx_low for w in ("battle", "epic", "war", "hero", "dragon", "sword", "action")):
            cleaned = "epic cinematic orchestral film score, dramatic brass, soaring strings, deep taiko percussion"
        else:
            cleaned = "cinematic warm orchestral underscore, lush strings and subtle piano, emotional film soundtrack"
    if "instrumental" not in cleaned.lower():
        cleaned = f"{cleaned}, instrumental only, no vocals, stereo studio mix"
    return cleaned[:260]


async def plan_audio_script(
    *,
    client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    scene_context: str,
    duration_s: float,
    wants_dialogue: bool,
    wants_lipsync: bool | None = None,
    wants_music: bool = False,
    dedicated_music_available: bool = False,
    shot_actions: list[str] | None = None,
    context_length: int | None = None,
) -> AudioScript:
    """Plan realistic Foley soundscape, dedicated instrumental music score, and timed Spanish dialogue."""
    dur = max(0.5, round(float(duration_s), 3))
    # When dedicated MusicGen handles the soundtrack separately, keep MMAudio Foley 100% music-free!
    foley_allows_music = bool(wants_music and not dedicated_music_available)
    protect_voice = wants_dialogue or detect_audio_intent(user_prompt).wants_dialogue
    default_neg = _default_foley_negative(wants_dialogue=protect_voice, wants_music=foley_allows_music)
    default_on_camera = (
        bool(wants_lipsync)
        if wants_lipsync is not None
        else detect_audio_intent(user_prompt).wants_lipsync
    )
    prompt_low = f" {(user_prompt or '').lower()} "
    narrator_explicitly_on_camera = any(
        cue in prompt_low
        for cue in ("narrador en cámara", "narrador en camara", "narrador mirando", "presentador mirando")
    )

    # Fast deterministic path for short ambient-only clips without dialogue if LLM fails or as baseline
    max_words_total = max(1, int(dur * 2.2))
    shots_summary = (
        "\nSHOT TIMELINE:\n" + "\n".join(f"- Shot {i + 1}: {act}" for i, act in enumerate(shot_actions))
        if shot_actions
        else ""
    )

    dialogue_rules = (
        f"- DIALOGUE & MULTI-VOICE CASTING REQUIRED (total clip duration = {dur}s, max ~{max_words_total} spoken words total):\n"
        "  * Create distinct characters in `cast` (e.g. `narrador`, `guerrera`, `anciano`) whenever multiple speakers or narration apply.\n"
        "  * For each character's `voice_description`, write a rich natural English acoustic description "
        "(age, gender, vocal timbre, pitch, neutral Latin American Spanish or Spain Spanish accent, natural human breathing and pacing — NEVER robotic).\n"
        "  * Write natural, emotionally authentic `dialogue_lines` in Spanish (matching the user's language) with realistic `start_s` timestamps strictly inside `[0.1, duration - 0.8]`.\n"
        "  * For on-camera dialogue beginning in Shot 1, start the first line promptly at `start_s` between `0.3` and `0.65` seconds (NOT 1.5s-2.0s) so the character speaks right away without an awkward silent stare.\n"
        "  * For each line set `on_camera` to `true` ONLY when a visible character on screen physically speaks that line (enables automatic lip-sync), and `false` for off-screen narrators / voiceover.\n"
        "  * For a conversation without quoted lines, invent a coherent exchange IN SPANISH. Use distinct "
        "speaker IDs, alternating short turns. Each reply answers the previous one and advances the same "
        "topic. Match each turn to the visible actor and action in that shot, with shot_index, "
        "on_camera=true and face_position. Never substitute a narrator for an on-screen conversation.\n"
        "  * For two visible speakers use their opening screen sides as face_position (left or right) "
        "consistently for every turn. Use the staging in the visual scene or shot descriptions. "
        "When unspecified leave it empty. Keep the final on-camera line clear of any closing wide shot.\n"
        "  * Preserve any exact quoted lines the user wrote. For a shot timeline, include shot_index "
        "(1-based) for each line and fit it inside the indicated time window. Split longer speeches "
        "at natural pauses into consecutive shots. Use absolute start_s in seconds.\n"
        if wants_dialogue
        else "- NO SPOKEN DIALOGUE requested: set `cast` to `[]` and `dialogue_lines` to `[]`.\n"
    )
    if wants_music and dedicated_music_available:
        music_rule = (
            "- DEDICATED MUSIC SCORE REQUIRED (SEPARATE FROM FOLEY):\n"
            "  * Put ONLY realistic physical Foley & environment sounds in `foley_prompt` (NO music or instruments in `foley_prompt`).\n"
            "  * Write a dedicated 10-28 word ENGLISH instrumental film score prompt in `music_prompt` "
            "(genre, instruments, mood, tempo, e.g. 'warm melancholic solo cello and soft felt piano film underscore, slow atmospheric pacing, instrumental only'). NEVER include vocals or singing.\n"
        )
    elif wants_music:
        music_rule = (
            "- User requested musical score: include atmospheric instrumentation in `foley_prompt` alongside ambient sounds, and leave `music_prompt` empty.\n"
        )
    else:
        music_rule = (
            "- NO music: set `music_prompt` to `\"\"` and describe ONLY realistic physical Foley & environment sounds in `foley_prompt` "
            "(wind, rain, footsteps, fabric rustle, fire crackle, wings flapping, metallic clinks).\n"
        )

    example_id = "personaje" if default_on_camera else "narrador"
    example_visible = "true" if default_on_camera else "false"
    sys_prompt = (
        "You are the Lead Cinema Sound Designer & Voice Casting Director inside KRONOS STUDIO.\n"
        f"Plan synchronized sound design for a {dur}s video clip.\n"
        f"{dialogue_rules}"
        f"{music_rule}"
        "- `foley_prompt` MUST be 10-30 words in concise ENGLISH describing concrete diegetic sounds matching the scene.\n"
        "- Return ONLY ONE strict JSON object with NO markdown fences:\n"
        '{"foley_prompt":"<concise English diegetic SFX & ambience>",'
        '"music_prompt":"<concise English instrumental soundtrack prompt or empty string>",'
        f'"cast":[{{"speaker_id":"{example_id}",'
        '"voice_description":"<English voice timbre/age/pacing description>","language":"Spanish"}],'
        f'"dialogue_lines":[{{"speaker_id":"{example_id}",'
        '"text":"<natural Spanish spoken line>","start_s":0.4,"emotion":"calm","shot_index":1,'
        f'"face_position":"","on_camera":{example_visible}}}]}}'
    )
    user_msg = (
        f"User request: {user_prompt}\n"
        f"Visual scene context: {scene_context[:900]}\n"
        f"Exact video duration: {dur}s{shots_summary}"
    )

    try:
        resp = await client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(role="system", content=sys_prompt),
                ChatMessageInput(role="user", content=user_msg),
            ],
            temperature=0.3,
            max_tokens=min(2600, 900 + 70 * len(shot_actions or [])),
            context_length=context_length or 4096,
            json_mode=(client.provider == "ollama"),
        )
        raw: dict[str, Any] = extract_json_object(resp.content)
    except (LLMError, ValueError, OSError, TimeoutError):
        raw = {}

    foley_prompt = sanitize_foley_prompt(
        str(raw.get("foley_prompt") or ""),
        wants_dialogue=protect_voice,
    )
    music_prompt = (
        sanitize_music_prompt(
            str(raw.get("music_prompt") or ""),
            scene_context=f"{user_prompt} {scene_context}",
        )
        if wants_music and dedicated_music_available
        else ""
    )

    cast: list[VoiceCharacter] = []
    dialogue_lines: list[DialogueLine] = []
    if wants_dialogue:
        cast_ids: set[str] = set()
        for item in raw.get("cast") or []:
            if not isinstance(item, dict):
                continue
            sid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(item.get("speaker_id") or "").strip().lower())[:36]
            vdesc = str(item.get("voice_description") or "").strip()
            lang = str(item.get("language") or "Spanish").strip() or "Spanish"
            if re.search(r"\b(?:espa[ñn]ol|castellano)\b", user_prompt, re.IGNORECASE):
                lang = "Spanish"
            if sid and len(vdesc) >= 10 and sid not in cast_ids:
                cast_ids.add(sid)
                cast.append(VoiceCharacter(speaker_id=sid, voice_description=vdesc[:320], language=lang))

        for item in raw.get("dialogue_lines") or []:
            if not isinstance(item, dict):
                continue
            sid = re.sub(r"[^a-zA-Z0-9_-]", "_", str(item.get("speaker_id") or "").strip().lower())[:36]
            txt = str(item.get("text") or "").strip()
            if not txt or len(txt) < 2:
                continue
            if not sid:
                sid = cast[0].speaker_id if cast else "narrador"
            if sid not in cast_ids:
                cast_ids.add(sid)
                cast.append(
                    VoiceCharacter(
                        speaker_id=sid,
                        voice_description=(
                            "Warm natural adult Spanish speaker in their 30s, realistic cinematic delivery, "
                            "clear articulation and organic breathing pauses."
                        ),
                        language="Spanish",
                    )
                )
            try:
                start_s = max(0.0, min(max(0.0, dur - 0.5), float(item.get("start_s", 0.2))))
            except (TypeError, ValueError):
                start_s = 0.2
            emotion = str(item.get("emotion") or "natural").strip()[:40]
            raw_on_cam = item.get("on_camera")
            is_off_speaker = sid in OFF_CAMERA_SPEAKER_IDS and not narrator_explicitly_on_camera
            if is_off_speaker:
                on_camera = False
            elif isinstance(raw_on_cam, bool):
                on_camera = raw_on_cam
            else:
                on_camera = default_on_camera
            shot = str(item.get("shot_index", ""))
            dialogue_lines.append(
                DialogueLine(
                    shot_index=int(shot) if shot.isdecimal() and 1 <= int(shot) <= len(shot_actions or []) else None,
                    face_position=str(item.get("face_position") or "").lower()[:8],
                    speaker_id=sid,
                    text=txt[:400],
                    start_s=round(start_s, 2),
                    emotion=emotion,
                    on_camera=on_camera,
                )
            )
        dialogue_lines.sort(key=lambda ln: ln.start_s)
        # Keep verbatim lines when explicit speaker labels match the planned cast in order.
        # Unlabelled visual quotes and lines split across shots remain under director control.
        labels = list(re.finditer(
            r'\b([\w-]+)\s*:\s*["«“]([^"»”]{2,420})["»”]', user_prompt,
        ))
        named = [match.groups() for match in labels]
        # Protect a scripted ending only when all named turns are already present.
        # A split speech or an invitation to continue needs the remaining slots.
        ending = user_prompt[labels[-1].end():] if labels else ""
        closed = re.match(r'[\s.,;:!]*(?:al terminar|al final(?:izar)?|fin del di[áa]logo|sin m[áa]s di[áa]logo)\b',
                          ending, re.IGNORECASE)
        if (len(dialogue_lines) > len(named) >= 2 and closed
                and all(name.casefold() == line.speaker_id and words(phrase) == words(line.text)
                        for (name, phrase), line in zip(named, dialogue_lines, strict=False))):
            del dialogue_lines[len(named):]
        if named and [name.casefold() for name, _ in named] == [ln.speaker_id for ln in dialogue_lines]:
            for line, (_, phrase) in zip(dialogue_lines, named, strict=True):
                if len(phrase.strip()) >= 2:
                    line.text = phrase.strip()
            # A silent closing beat must not shift the entire conversation by one shot.
            if (closed and len(shot_actions or []) == len(named) + 1
                    and len({ln.speaker_id for ln in dialogue_lines}) == 2
                    and all(ln.on_camera for ln in dialogue_lines)
                    and not re.search(r"\b(?:toma|plano|escena|minuto|segundo)\s+\d|\d+:\d+|"
                                      r"\b(?:a los|desde los|tras)\s+\d+", user_prompt, re.IGNORECASE)):
                for i, line in enumerate(dialogue_lines):
                    line.shot_index = i + 1
                    line.start_s = round(i * dur / len(shot_actions) + (.4 if not i else .08), 3)

    return AudioScript(
        foley_prompt=foley_prompt,
        foley_negative=default_neg,
        music_prompt=music_prompt,
        cast=cast,
        dialogue_lines=dialogue_lines,
    )
