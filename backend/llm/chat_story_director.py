"""Multi-character WhatsApp-style viral Chat Story director (1–12 min stories, multi-act)."""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.series_bible import slugify_entity_name
from backend.llm.base import BaseLLMClient, ChatMessageInput
from backend.llm.series_director import strip_production_directives_for_script

CreativeFormatId = Literal["auto", "image", "cine_video", "series_tutorial", "chat_story"]
ChatStoryGenre = Literal["suspense", "horror", "comedy", "drama", "mystery"]
ChatStoryLayout = Literal["viral_strip", "full_chat"]

# Authentic WhatsApp group chat sender name colors (high contrast on white & light green)
WHATSAPP_NAME_PALETTE: tuple[str, ...] = (
    "#C84B31",  # terracotta (Caja)
    "#1D88B8",  # azure blue (Mike)
    "#B83280",  # magenta/purple (Flora)
    "#1F8A5B",  # emerald teal
    "#B7791F",  # warm amber
    "#6B46C1",  # deep violet
)

_CHAT_STORY_STRONG_RE = re.compile(
    r"\b("
    r"whatsapp|wasap|wsp|guasa|chat\s+de\s+whatsapp|grupo\s+de\s+whatsapp|"
    r"historia\s+(?:de|en)\s+chat|historia\s+(?:de|en)\s+whatsapp|"
    r"conversaci[oó]n\s+(?:de|en)\s+(?:whatsapp|chat|mensajes)|"
    r"video\s+(?:de|estilo)\s+(?:whatsapp|chat|mensajes)|"
    r"estilo\s+whatsapp|chat\s+grupal|mensajes\s+de\s+whatsapp|"
    r"chat\s+story|texting\s+story"
    r")\b",
    re.IGNORECASE,
)

_HORROR_RE = re.compile(
    r"\b(terror|miedo|fantasma|susto|paranormal|pesadilla|demonio|embrujad|espeluznante|horror)\b",
    re.IGNORECASE,
)
_SUSPENSE_RE = re.compile(
    r"\b(suspenso|misterio|misterios|raro|extrañ|intrig|secreto|desaparec|polic[ií]a|detective|crimen)\b",
    re.IGNORECASE,
)
_COMEDY_RE = re.compile(
    r"\b(risa|comedia|gracios|chistos|divertid|broma|humor|meme|absurd|c[oó]mic)\b",
    re.IGNORECASE,
)
_DRAMA_RE = re.compile(
    r"\b(drama|chisme|infidel|pelea|discusi[oó]n|novi[oa]|ex|familia|traici[oó]n|esc[aá]ndalo)\b",
    re.IGNORECASE,
)
_LANDSCAPE_RE = re.compile(
    r"\b(youtube|horizontal|16\s*:\s*9|panor[aá]mic|apaisad)\b",
    re.IGNORECASE,
)
_FULL_CHAT_RE = re.compile(
    r"\b(pantalla\s+completa|chat\s+completo|ventana\s+completa|cel(?:ular)?\s+completo)\b",
    re.IGNORECASE,
)
_NO_MUSIC_RE = re.compile(
    r"\b(sin\s+m[uú]sica|sin\s+fondo\s+musical|solo\s+voces?|no\s+music)\b",
    re.IGNORECASE,
)
_WANT_MUSIC_RE = re.compile(
    r"\b(con\s+m[uú]sica|m[uú]sica\s+de\s+(?:fondo|suspenso|terror|miedo|comedia)|banda\s+sonora|ambiente\s+musical)\b",
    re.IGNORECASE,
)
_MINUTES_RE = re.compile(r"\b(\d{1,2})\s*(?:minutos?|mins?)\b", re.IGNORECASE)
_SECONDS_RE = re.compile(r"\b(\d{2,3})\s*(?:segundos?|segs?)\b", re.IGNORECASE)
_EMOJI_STRIP_RE = re.compile(
    "["
    "\U0001F300-\U0001FAFF"
    "\U00002600-\U000027BF"
    "\U0000FE00-\U0000FE0F"
    "\U0000200D"
    "]+",
    flags=re.UNICODE,
)


class ChatStoryIntent(BaseModel):
    """Detected intent for a WhatsApp-style viral multi-voice chat story."""

    enabled: bool = False
    genre: ChatStoryGenre = "suspense"
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    layout_mode: ChatStoryLayout = "viral_strip"
    target_duration_s: int = 65
    wants_music: bool = False
    reason: str = ""


class ChatCharacterSpec(BaseModel):
    """One participant in the group chat story."""

    name: str
    slug: str = ""
    side: Literal["left", "right"] = "left"
    name_color_hex: str = "#1D88B8"
    gender: Literal["female", "male", "neutral"] = "neutral"
    avatar_prompt_en: str = ""
    voice_description: str = ""
    linked_voice_slug: str | None = None


class ChatMessageItem(BaseModel):
    """One bubble or group system event in the chat timeline."""

    index: int = 0
    kind: Literal["message", "system_event"] = "message"
    speaker: str = ""
    text_es: str
    spoken_es: str = ""
    timestamp_label: str = "20:00"
    pause_after_s: float = 0.35


class ChatStoryPlan(BaseModel):
    """Full structured multi-voice WhatsApp chat story ready for TTS + 0-VRAM render."""

    story_title_es: str
    group_name_es: str
    genre: ChatStoryGenre = "suspense"
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    layout_mode: ChatStoryLayout = "viral_strip"
    characters: list[ChatCharacterSpec] = Field(default_factory=list)
    messages: list[ChatMessageItem] = Field(default_factory=list)
    music_prompt_en: str = ""
    assistant_reply_es: str = ""
    reasoning_es: str = ""


def strip_emojis_for_tts(text: str) -> str:
    """Remove emojis and stray whitespace so F5-TTS reads natural Spanish cleanly."""
    clean = _EMOJI_STRIP_RE.sub(" ", text or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def detect_chat_story_request(
    user_prompt: str,
    *,
    force_format: CreativeFormatId = "auto",
    has_input_media: bool = False,
    has_mask: bool = False,
) -> ChatStoryIntent:
    """Detect whether the user asked for a viral WhatsApp-style group chat story."""
    raw = (user_prompt or "").strip()
    if force_format in ("image", "cine_video", "series_tutorial"):
        return ChatStoryIntent(enabled=False)

    explicit = force_format == "chat_story"
    matched = bool(_CHAT_STORY_STRONG_RE.search(raw))
    if not explicit and (not matched or has_input_media or has_mask):
        return ChatStoryIntent(enabled=False)

    if _HORROR_RE.search(raw):
        genre: ChatStoryGenre = "horror"
    elif _COMEDY_RE.search(raw):
        genre = "comedy"
    elif _DRAMA_RE.search(raw):
        genre = "drama"
    elif _SUSPENSE_RE.search(raw):
        genre = "suspense"
    else:
        genre = "suspense"

    aspect: Literal["9:16", "16:9"] = "16:9" if _LANDSCAPE_RE.search(raw) else "9:16"
    layout: ChatStoryLayout = "full_chat" if _FULL_CHAT_RE.search(raw) else "viral_strip"

    target_s = 65
    m_min = _MINUTES_RE.search(raw)
    m_sec = _SECONDS_RE.search(raw)
    if m_min:
        target_s = max(30, min(720, int(m_min.group(1)) * 60))
    elif m_sec:
        target_s = max(20, min(720, int(m_sec.group(1))))

    if _NO_MUSIC_RE.search(raw):
        wants_music = False
    elif _WANT_MUSIC_RE.search(raw):
        wants_music = True
    else:
        wants_music = False

    reason = (
        f"Historia de Chat estilo WhatsApp ({genre}, {aspect}, ~{target_s}s)"
        if explicit
        else f"Historia de Chat detectada automáticamente ({genre}, {aspect}, ~{target_s}s)"
    )
    return ChatStoryIntent(
        enabled=True,
        genre=genre,
        aspect_ratio=aspect,
        layout_mode=layout,
        target_duration_s=target_s,
        wants_music=wants_music,
        reason=reason,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _default_voice_desc(gender: Literal["female", "male", "neutral"], idx: int) -> str:
    female_tones = (
        "Expressive young adult Latin American Spanish female voice, natural conversational tone, clear crisp studio mic.",
        "Warm articulate adult Latin American Spanish female voice, lively reactive delivery, clean studio mic.",
    )
    male_tones = (
        "Expressive young adult Latin American Spanish male voice, natural casual conversational tone, clear studio mic.",
        "Deep resonant adult Latin American Spanish male voice, grounded dramatic storytelling tone, crisp studio mic.",
        "Energetic witty Latin American Spanish male voice, fast natural conversational cadence, crisp studio mic.",
    )
    if gender == "female":
        return female_tones[idx % len(female_tones)]
    return male_tones[idx % len(male_tones)]


def _advance_clock(start_hhmm: str, offset_minutes: int) -> str:
    try:
        hh_s, mm_s = start_hhmm.split(":")
        total = (int(hh_s) * 60 + int(mm_s) + max(0, offset_minutes)) % (24 * 60)
        return f"{total // 60:02d}:{total % 60:02d}"
    except (ValueError, AttributeError):
        return "20:00"


def _normalize_characters(
    raw_chars: list[dict[str, Any]],
    *,
    available_voice_names: tuple[str, ...] = (),
) -> list[ChatCharacterSpec]:
    seen_slugs: set[str] = set()
    out: list[ChatCharacterSpec] = []
    voice_by_slug = {slugify_entity_name(v): v for v in available_voice_names if v.strip()}

    for idx, rc in enumerate(raw_chars[:6]):
        if not isinstance(rc, dict):
            continue
        name = str(rc.get("name") or "").strip()[:28]
        if not name:
            continue
        slug = slugify_entity_name(name)
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)
        raw_gender = str(rc.get("gender") or "neutral").strip().lower()
        gender: Literal["female", "male", "neutral"] = (
            "female"
            if raw_gender in ("female", "femenino", "femenina", "mujer")
            else ("male" if raw_gender in ("male", "masculino", "hombre") else "neutral")
        )
        raw_side = str(rc.get("side") or "").strip().lower()
        side: Literal["left", "right"] = "right" if raw_side == "right" else "left"
        color = WHATSAPP_NAME_PALETTE[len(out) % len(WHATSAPP_NAME_PALETTE)]
        avatar_prompt = str(rc.get("avatar_prompt_en") or "").strip()[:220] or (
            f"expressive funny stylized profile avatar portrait of {name}, clean studio lighting, centered face, no text"
        )
        raw_vdesc = str(rc.get("voice_description") or "").strip()[:220]
        v_desc = raw_vdesc if len(raw_vdesc) >= 12 else _default_voice_desc(gender, len(out))
        linked = slug if slug in voice_by_slug else None
        out.append(
            ChatCharacterSpec(
                name=name,
                slug=slug,
                side=side,
                name_color_hex=color,
                gender=gender,
                avatar_prompt_en=avatar_prompt,
                voice_description=v_desc,
                linked_voice_slug=linked,
            )
        )

    if len(out) < 2:
        defaults = [
            ChatCharacterSpec(
                name="Mike",
                slug="mike",
                side="left",
                name_color_hex=WHATSAPP_NAME_PALETTE[1],
                gender="male",
                avatar_prompt_en="funny quirky green cartoon character profile picture, clean studio lighting, no text",
                voice_description=_default_voice_desc("male", 0),
                linked_voice_slug="mike" if "mike" in voice_by_slug else None,
            ),
            ChatCharacterSpec(
                name="Caja",
                slug="caja",
                side="left",
                name_color_hex=WHATSAPP_NAME_PALETTE[0],
                gender="male",
                avatar_prompt_en="funny serious expressive primate meme profile picture, warm light, no text",
                voice_description=_default_voice_desc("male", 1),
                linked_voice_slug="caja" if "caja" in voice_by_slug else None,
            ),
            ChatCharacterSpec(
                name="Flora",
                slug="flora",
                side="right",
                name_color_hex=WHATSAPP_NAME_PALETTE[2],
                gender="female",
                avatar_prompt_en="cute expressive tabby kitten standing funny profile picture, soft light, no text",
                voice_description=_default_voice_desc("female", 0),
                linked_voice_slug="flora" if "flora" in voice_by_slug else None,
            ),
        ]
        for d in defaults:
            if d.slug not in seen_slugs and len(out) < 3:
                out.append(d)
                seen_slugs.add(d.slug)

    # Ensure at least one character on left and one on right for authentic WhatsApp visual contrast
    if not any(c.side == "right" for c in out) and len(out) >= 2:
        out[-1] = out[-1].model_copy(update={"side": "right"})
    if not any(c.side == "left" for c in out):
        out[0] = out[0].model_copy(update={"side": "left"})
    return out


def _normalize_messages(
    raw_msgs: list[dict[str, Any]],
    characters: list[ChatCharacterSpec],
    *,
    start_index: int = 0,
    start_clock: str = "20:00",
) -> list[ChatMessageItem]:
    char_by_low = {c.name.lower(): c.name for c in characters}
    char_by_slug = {c.slug: c.name for c in characters}
    default_speakers = [c.name for c in characters]
    out: list[ChatMessageItem] = []

    for i, rm in enumerate(raw_msgs):
        if not isinstance(rm, dict):
            continue
        raw_kind = str(rm.get("kind") or "message").strip().lower()
        kind: Literal["message", "system_event"] = (
            "system_event" if raw_kind in ("system_event", "system", "event") else "message"
        )
        text_es = re.sub(r"\s+", " ", str(rm.get("text_es") or rm.get("text") or "").strip())
        if not text_es:
            continue
        text_es = text_es[:180]
        raw_spk = str(rm.get("speaker") or "").strip()
        if kind == "system_event":
            speaker = ""
            spoken_es = ""
            pause_s = 0.55
        else:
            speaker = (
                char_by_low.get(raw_spk.lower())
                or char_by_slug.get(slugify_entity_name(raw_spk))
                or default_speakers[(start_index + len(out)) % len(default_speakers)]
            )
            spoken_es = strip_emojis_for_tts(text_es) or text_es
            raw_pause = rm.get("pause_after_s")
            try:
                pause_s = max(0.18, min(1.10, float(raw_pause))) if raw_pause is not None else 0.32
            except (TypeError, ValueError):
                pause_s = 0.32
        ts_raw = str(rm.get("timestamp_label") or "").strip()
        if not re.match(r"^\d{1,2}:\d{2}$", ts_raw):
            ts_raw = _advance_clock(start_clock, (start_index + len(out)) // 6)
        out.append(
            ChatMessageItem(
                index=start_index + len(out),
                kind=kind,
                speaker=speaker,
                text_es=text_es,
                spoken_es=spoken_es,
                timestamp_label=ts_raw,
                pause_after_s=pause_s,
            )
        )
    return out


def _fallback_chat_story(
    user_prompt: str,
    intent: ChatStoryIntent,
    *,
    available_voice_names: tuple[str, ...] = (),
) -> ChatStoryPlan:
    clean_topic = strip_production_directives_for_script(user_prompt)[:90] or "algo inexplicable"
    chars = _normalize_characters([], available_voice_names=available_voice_names)
    c0, c1, c2 = chars[0].name, chars[1].name, chars[-1].name

    if intent.genre == "comedy":
        raw_lines = [
            {"kind": "message", "speaker": c1, "text_es": "Oigan, tengo que contarles algo urgente 😂"},
            {"kind": "message", "speaker": c0, "text_es": "¿Qué hiciste ahora?"},
            {"kind": "message", "speaker": c0, "text_es": "Siempre empiezas así cuando algo sale mal"},
            {"kind": "message", "speaker": c2, "text_es": "Cuenta rápido que me estoy muriendo de risa 👀"},
            {"kind": "message", "speaker": c1, "text_es": f"Resulta que intenté resolver lo de {clean_topic}"},
            {"kind": "message", "speaker": c1, "text_es": "Y terminé haciendo todo exactamente al revés 😭"},
            {"kind": "message", "speaker": c0, "text_es": "No puede ser verdad, dime que estás bromeando"},
            {"kind": "message", "speaker": c2, "text_es": "Clásico tuyo, ahora te toca invitar la cena 😂"},
        ]
    else:
        raw_lines = [
            {"kind": "message", "speaker": c1, "text_es": "Oigan, ¿están despiertos? Acaba de pasar algo rarísimo 😨"},
            {"kind": "message", "speaker": c0, "text_es": "¿Raro por qué?"},
            {"kind": "message", "speaker": c1, "text_es": f"Sobre {clean_topic}, escuché pasos en el pasillo"},
            {"kind": "message", "speaker": c1, "text_es": "Pero estoy completamente solo en casa 😱"},
            {"kind": "message", "speaker": c2, "text_es": "No bromees con eso, cierra la puerta con llave ya"},
            {"kind": "system_event", "text_es": f"{c0} añadió a Desconocido"},
            {"kind": "message", "speaker": c0, "text_es": "Yo no añadí a nadie al grupo... 😰"},
            {"kind": "system_event", "text_es": "Desconocido salió del grupo"},
            {"kind": "message", "speaker": c2, "text_es": "Sal de esa casa ahora mismo, voy en camino"},
        ]

    messages = _normalize_messages(raw_lines, chars)
    return ChatStoryPlan(
        story_title_es=clean_topic[:54].title(),
        group_name_es="El Grupo de Siempre",
        genre=intent.genre,
        aspect_ratio=intent.aspect_ratio,
        layout_mode=intent.layout_mode,
        characters=chars,
        messages=messages,
        music_prompt_en=(
            "subtle dark suspense ambient drone, very soft tension pad, no vocals"
            if intent.wants_music and intent.genre in ("horror", "suspense", "mystery")
            else ("light quirky playful marimba background beat, very soft" if intent.wants_music else "")
        ),
        assistant_reply_es="Historia de chat lista con voces separadas por personaje y burbujas sincronizadas.",
        reasoning_es="Guión de respaldo multi-personaje estilo WhatsApp.",
    )


async def plan_chat_story(
    *,
    llm_client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: ChatStoryIntent,
    available_voice_names: tuple[str, ...] = (),
    known_character_names: tuple[str, ...] = (),
) -> ChatStoryPlan:
    """Plan a punchy viral Spanish WhatsApp group chat story (supports 1 to 12 min via multi-act chaining)."""
    clean_prompt = strip_production_directives_for_script(user_prompt) or user_prompt.strip()

    # Estimate total messages: ~3.6s per punchy WhatsApp line (speech + beat pause)
    est_total_msgs = max(10, min(160, round(intent.target_duration_s / 3.8)))
    # Multi-act chaining keeps every LLM response well within token limits even for 12-minute stories!
    max_per_act = 22
    num_acts = max(1, min(8, (est_total_msgs + max_per_act - 1) // max_per_act))
    msgs_per_act = max(10, min(max_per_act, round(est_total_msgs / num_acts)))

    voice_hint = (
        f"\nSaved reusable voices in Biblia (prefer reusing these names if user mentioned them): {', '.join(available_voice_names[:10])}"
        if available_voice_names
        else ""
    )
    char_hint = (
        f"\nSaved characters in Biblia (reuse exact names if mentioned): {', '.join(known_character_names[:10])}"
        if known_character_names
        else ""
    )

    genre_rules = {
        "horror": "Escalating creepiness, eerie real-life WhatsApp horror twist, goosebumps ending.",
        "suspense": "Gripping mystery/suspense with sharp plot twists, unexpected clues, and cliffhanger payoff.",
        "comedy": "Fast hilarious banter, witty comebacks, escalating absurd misunderstandings, punchy comedy timing.",
        "drama": "Juicy high-stakes group chat drama, shocking reveals, sharp emotional reactions.",
        "mystery": "Intriguing detective-style group clues leading to an unexpected revelation.",
    }[intent.genre]

    sys_act1 = (
        "You are a top viral Spanish WhatsApp Chat Story scriptwriter (like @whatsupmike.ig).\n"
        "Write an ultra-engaging, natural, spoken Spanish group-chat conversation between 2 to 4 friends.\n"
        f"GENRE: {intent.genre} — {genre_rules}\n"
        f"ACT STRUCTURE: This is Act 1 of {num_acts}. Target {msgs_per_act} messages in this act.\n"
        "STRICT RULES:\n"
        "1. Write ONLY natural, punchy Spanish WhatsApp lines (4 to 16 words per bubble — fast back-and-forth!).\n"
        "2. Frequently let one speaker send 2 consecutive short messages in a row (for realistic stacked WhatsApp bubbles!).\n"
        "3. Use expressive emojis sparingly on ~35% of bubbles (😨 😱 😂 😭 💀 👀 😡 🤔 😰).\n"
        "4. You may include 1–2 dramatic `system_event` items when it fits the plot (e.g., '\"Mike añadió a Carlos\"', '\"Carlos salió del grupo\"', '\"Flora eliminó a Caja\"').\n"
        "5. NEVER mention music, format, resolution, or production commands in any chat line.\n"
        "6. Set exactly ONE main participant with `side: \"right\"` and the other 1–3 participants with `side: \"left\"`.\n"
        f"{voice_hint}{char_hint}\n\n"
        "Return ONLY valid JSON with exact schema:\n"
        "{\n"
        '  "story_title_es": "Short catchy title (3-6 words)",\n'
        '  "group_name_es": "WhatsApp group name (2-4 words)",\n'
        '  "music_prompt_en": "",\n'
        '  "assistant_reply_es": "1 short enthusiastic Spanish sentence summarizing the story",\n'
        '  "reasoning_es": "1 short Spanish sentence on cast & pacing",\n'
        '  "characters": [\n'
        '    {"name": "Caja", "side": "left", "gender": "male", "avatar_prompt_en": "funny expressive profile photo", "voice_description": "natural young Latin American male voice"},\n'
        '    {"name": "Mike", "side": "left", "gender": "male", "avatar_prompt_en": "...", "voice_description": "..."},\n'
        '    {"name": "Flora", "side": "right", "gender": "female", "avatar_prompt_en": "...", "voice_description": "..."}\n'
        "  ],\n"
        '  "messages": [\n'
        '    {"kind": "message", "speaker": "Caja", "text_es": "Raro por qué? 😨", "timestamp_label": "20:00", "pause_after_s": 0.30},\n'
        '    {"kind": "message", "speaker": "Mike", "text_es": "Porque llevas una semana sin salir", "timestamp_label": "20:00", "pause_after_s": 0.22},\n'
        '    {"kind": "message", "speaker": "Mike", "text_es": "Y anoche te vi en la calle 😱", "timestamp_label": "20:00", "pause_after_s": 0.45},\n'
        '    {"kind": "system_event", "speaker": "", "text_es": "Mike añadió a Desconocido", "timestamp_label": "20:01"}\n'
        "  ]\n"
        "}"
    )

    try:
        res1 = await llm_client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(role="system", content=sys_act1),
                ChatMessageInput(role="user", content=clean_prompt),
            ],
            temperature=0.72,
            max_tokens=2400,
            json_mode=True,
        )
        data1 = _extract_json_object(res1.content)
    except Exception:  # noqa: BLE001 - safe fallback
        data1 = None

    if not data1 or not isinstance(data1.get("messages"), list) or not data1["messages"]:
        return _fallback_chat_story(
            user_prompt,
            intent,
            available_voice_names=available_voice_names,
        )

    characters = _normalize_characters(
        data1.get("characters") if isinstance(data1.get("characters"), list) else [],
        available_voice_names=available_voice_names,
    )
    all_messages = _normalize_messages(data1["messages"], characters, start_index=0, start_clock="20:00")

    # Multi-act continuation for longer stories (3 to 12 minutes!)
    for act_num in range(2, num_acts + 1):
        is_final = act_num == num_acts
        recent_tail = "\n".join(
            f"- [{m.timestamp_label}] {m.speaker or 'SISTEMA'}: {m.text_es}"
            for m in all_messages[-6:]
        )
        last_clock = all_messages[-1].timestamp_label if all_messages else "20:02"
        cast_names = ", ".join(c.name for c in characters)
        sys_cont = (
            f"Continue the SAME Spanish WhatsApp Chat Story seamlessly.\n"
            f"ACT {act_num} OF {num_acts}. "
            f"{'Bring the story to a memorable twist and final punchline/cliffhanger.' if is_final else 'Escalate tension/humor naturally with new plot twists and keep viewers hooked.'}\n"
            f"Target {msgs_per_act} NEW messages. Use ONLY these exact character names: {cast_names}.\n"
            f"Continue timestamps naturally from {last_clock}.\n"
            "You may add 1 dramatic `system_event` if relevant (e.g. someone added/removed/left).\n"
            'Return ONLY valid JSON: {"messages": [{"kind": "message"|"system_event", "speaker": "...", "text_es": "...", "timestamp_label": "20:03", "pause_after_s": 0.30}]}'
        )
        try:
            res_act = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=sys_cont),
                    ChatMessageInput(
                        role="user",
                        content=f"Premisa original: {clean_prompt}\nÚltimos mensajes:\n{recent_tail}",
                    ),
                ],
                temperature=0.72,
                max_tokens=2200,
                json_mode=True,
            )
            data_act = _extract_json_object(res_act.content)
            if data_act and isinstance(data_act.get("messages"), list):
                more = _normalize_messages(
                    data_act["messages"],
                    characters,
                    start_index=len(all_messages),
                    start_clock=_advance_clock(last_clock, 1),
                )
                all_messages.extend(more)
        except Exception:  # noqa: BLE001 - keep acts already generated cleanly
            break

    if not all_messages:
        return _fallback_chat_story(
            user_prompt,
            intent,
            available_voice_names=available_voice_names,
        )

    music_prompt = ""
    if intent.wants_music:
        music_prompt = str(data1.get("music_prompt_en") or "").strip()[:180] or (
            "subtle dark suspense ambient pad, soft low tension, no vocals"
            if intent.genre in ("horror", "suspense", "mystery")
            else "light playful background rhythm, soft studio volume, no vocals"
        )

    return ChatStoryPlan(
        story_title_es=str(data1.get("story_title_es") or "Historia de Chat").strip()[:64],
        group_name_es=str(data1.get("group_name_es") or "El Grupo").strip()[:40],
        genre=intent.genre,
        aspect_ratio=intent.aspect_ratio,
        layout_mode=intent.layout_mode,
        characters=characters,
        messages=all_messages,
        music_prompt_en=music_prompt,
        assistant_reply_es=(
            str(data1.get("assistant_reply_es") or "").strip()[:220]
            or "Historia de chat lista con voces separadas y burbujas sincronizadas."
        ),
        reasoning_es=str(data1.get("reasoning_es") or "").strip()[:240],
    )
