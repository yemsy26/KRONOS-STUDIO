"""Multi-character WhatsApp-style viral Chat Story director (1–16 min stories, unique per-install cast)."""

from __future__ import annotations

import json
import re
import secrets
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
    "#C84B31",  # terracotta
    "#1D88B8",  # azure blue
    "#B83280",  # magenta/purple
    "#1F8A5B",  # emerald teal
    "#B7791F",  # warm amber
    "#6B46C1",  # deep violet
)

# Large original pools so every KRONOS STUDIO PC installation creates its own unique cast (zero plagiarism!)
_MALE_ORIGINAL_NAMES: tuple[str, ...] = (
    "Tobi", "Beto", "Rocco", "Lucho", "Dante", "Gabo", "Santi", "Tito", "Kiko", "Chalo",
    "Milo", "Teo", "Fede", "Nano", "Bruno", "Keno", "Rafa", "Pipo", "Lalo", "Tavo",
    "Basti", "Ciro", "Vico", "Rami", "Jota", "Elio", "Nando", "Tomi", "Pol", "Chema",
)
_FEMALE_ORIGINAL_NAMES: tuple[str, ...] = (
    "Nala", "Kira", "Zoe", "Mimi", "Luna", "Nora", "Vero", "Cloe", "Fabi", "Maya",
    "Pia", "Romi", "Bia", "Sofi", "Yoli", "Cami", "Gala", "Lola", "Tere", "Majo",
    "Dina", "Vale", "Cata", "Meli", "Lia", "Belen", "Ines", "Maru", "Gina", "Sari",
)

# Visually distinct profile-avatar archetypes — NEVER share subject, species, or palette inside one cast!
_DISTINCT_AVATAR_ARCHETYPES: tuple[str, ...] = (
    "cute expressive stylized 3D orange fox wearing bright turquoise headphones, sunny yellow studio backdrop, square profile avatar, sharp focus, no text",
    "funny cool 3D green tree frog wearing thick round black nerd glasses and hoodie, soft lavender studio backdrop, centered face profile photo, no text",
    "expressive fluffy white Persian cat wearing a tiny red beanie, warm teal studio backdrop, crisp stylized 3D avatar portrait, no text",
    "quirky stylized 3D retro silver robot with big glowing amber eyes and antenna, deep cobalt blue backdrop, centered square avatar, no text",
    "cheeky 3D red panda holding a tiny coffee mug looking surprised, mint green studio backdrop, clean Pixar-inspired profile avatar, no text",
    "cool stylized 3D corgi dog wearing vintage aviator sunglasses and denim collar, warm coral orange backdrop, centered square avatar, no text",
    "expressive stylized 3D purple owl wearing a detective cap looking suspicious, cream pastel studio backdrop, sharp portrait avatar, no text",
    "funny stylized 3D chubby raccoon wearing a yellow raincoat hood, clean sky blue backdrop, expressive centered profile avatar, no text",
    "playful stylized 3D baby astronaut helmet with cute expressive cartoon face inside, starry indigo backdrop, crisp square profile photo, no text",
    "quirky stylized 3D capybara looking ultra calm with a tiny tangerine on its head, soft sage green backdrop, centered profile avatar, no text",
    "expressive stylized 3D Shiba Inu dog smirking with a red bandana, bright peach backdrop, crisp square profile portrait, no text",
    "cute stylized 3D little purple octopus wearing a tiny chef hat, soft turquoise studio backdrop, expressive centered profile avatar, no text",
    "cool stylized 3D penguin wearing bright orange winter earmuffs, crisp icy pastel blue backdrop, centered square profile avatar, no text",
    "expressive stylized 3D koala wearing round tortoiseshell glasses, warm mustard yellow backdrop, sharp square profile avatar, no text",
    "funny stylized 3D little ghost wearing a backwards baseball cap, deep magenta studio backdrop, centered square profile avatar, no text",
    "stylish stylized 3D hedgehog with tiny sneakers and blue scarf, soft apricot studio backdrop, crisp centered profile avatar, no text",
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

_NEW_CAST_RE = re.compile(
    r"\b(nuevo\s+elenco|personajes\s+nuevos|otros\s+personajes|cambia(?:r)?\s+(?:los\s+)?personajes|elenco\s+nuevo)\b",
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
    wants_new_cast: bool = False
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


def _default_voice_desc(gender: Literal["female", "male", "neutral"], idx: int) -> str:
    female_tones = (
        "Expressive young adult Latin American Spanish female voice, natural lively conversational tone, crisp studio mic.",
        "Warm articulate adult Latin American Spanish female voice, reactive storytelling cadence, clean studio mic.",
        "Playful energetic Latin American Spanish female voice, clear bright delivery, crisp studio mic.",
    )
    male_tones = (
        "Expressive young adult Latin American Spanish male voice, natural casual conversational tone, crisp studio mic.",
        "Deep resonant adult Latin American Spanish male voice, grounded dramatic storytelling cadence, crisp studio mic.",
        "Energetic witty Latin American Spanish male voice, brisk natural conversational rhythm, crisp studio mic.",
    )
    if gender == "female":
        return female_tones[idx % len(female_tones)]
    return male_tones[idx % len(male_tones)]


def generate_unique_studio_cast(
    *,
    count: int = 3,
    exclude_slugs: set[str] | None = None,
    available_voice_names: tuple[str, ...] = (),
) -> list[ChatCharacterSpec]:
    """Generate a brand-new, randomly sampled, plagiarism-free cast with mutually distinct avatars."""
    excluded = set(exclude_slugs or ())
    voice_by_slug = {slugify_entity_name(v): v for v in available_voice_names if v.strip()}

    rng = secrets.SystemRandom()
    males = [n for n in _MALE_ORIGINAL_NAMES if slugify_entity_name(n) not in excluded]
    females = [n for n in _FEMALE_ORIGINAL_NAMES if slugify_entity_name(n) not in excluded]
    rng.shuffle(males)
    rng.shuffle(females)
    archetypes = list(_DISTINCT_AVATAR_ARCHETYPES)
    rng.shuffle(archetypes)

    # Balanced mix (e.g. 2 male + 1 female, or 2 female + 1 male) chosen randomly per install!
    pattern: list[Literal["male", "female"]] = (
        ["male", "male", "female", "male"] if rng.random() < 0.5 else ["female", "male", "female", "male"]
    )
    out: list[ChatCharacterSpec] = []
    m_i = 0
    f_i = 0
    n_target = max(2, min(4, count))
    for i in range(n_target):
        g = pattern[i % len(pattern)]
        if g == "female" and f_i < len(females):
            name = females[f_i]
            f_i += 1
        elif m_i < len(males):
            name = males[m_i]
            m_i += 1
            g = "male"
        else:
            name = f"Amigo{i + 1}"
        slug = slugify_entity_name(name)
        side: Literal["left", "right"] = "right" if i == n_target - 1 else "left"
        out.append(
            ChatCharacterSpec(
                name=name,
                slug=slug,
                side=side,
                name_color_hex=WHATSAPP_NAME_PALETTE[i % len(WHATSAPP_NAME_PALETTE)],
                gender=g,
                avatar_prompt_en=archetypes[i % len(archetypes)],
                voice_description=_default_voice_desc(g, i),
                linked_voice_slug=slug if slug in voice_by_slug else None,
            )
        )
    return out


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
        # Supports long 10–14+ minute viral stories (capped safely at 16 min = 960s)
        target_s = max(30, min(960, int(m_min.group(1)) * 60))
    elif m_sec:
        target_s = max(20, min(960, int(m_sec.group(1))))

    if _NO_MUSIC_RE.search(raw):
        wants_music = False
    elif _WANT_MUSIC_RE.search(raw):
        wants_music = True
    else:
        wants_music = False

    wants_new_cast = bool(_NEW_CAST_RE.search(raw))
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
        wants_new_cast=wants_new_cast,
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


def _advance_clock(start_hhmm: str, offset_minutes: int) -> str:
    try:
        hh_s, mm_s = start_hhmm.split(":")
        total = (int(hh_s) * 60 + int(mm_s) + max(0, offset_minutes)) % (24 * 60)
        return f"{total // 60:02d}:{total % 60:02d}"
    except (ValueError, AttributeError):
        return "20:00"


def _is_generic_or_duplicate_avatar_prompt(prompt: str, used_prompts: list[str]) -> bool:
    clean = re.sub(r"[^a-z0-9 ]+", " ", (prompt or "").lower()).strip()
    words = clean.split()
    if len(clean) < 28 or len(words) < 5:
        return True
    if "..." in (prompt or "") or clean.startswith("funny expressive profile"):
        return True
    tok_set = set(words)
    for prev in used_prompts:
        prev_set = set(re.sub(r"[^a-z0-9 ]+", " ", prev.lower()).split())
        if not prev_set:
            continue
        overlap = len(tok_set & prev_set) / float(max(1, min(len(tok_set), len(prev_set))))
        if overlap >= 0.65:
            return True
    return False


def _normalize_characters(
    raw_chars: list[dict[str, Any]],
    *,
    preferred_cast: list[ChatCharacterSpec] | None = None,
    available_voice_names: tuple[str, ...] = (),
) -> list[ChatCharacterSpec]:
    seen_slugs: set[str] = set()
    used_avatar_prompts: list[str] = []
    out: list[ChatCharacterSpec] = []
    voice_by_slug = {slugify_entity_name(v): v for v in available_voice_names if v.strip()}
    pref_by_slug = {c.slug: c for c in (preferred_cast or [])}

    rng = secrets.SystemRandom()
    archetypes = list(_DISTINCT_AVATAR_ARCHETYPES)
    rng.shuffle(archetypes)
    arch_idx = 0

    for rc in raw_chars[:6]:
        if not isinstance(rc, dict):
            continue
        name = str(rc.get("name") or "").strip()[:28]
        if not name:
            continue
        slug = slugify_entity_name(name)
        if slug in seen_slugs:
            continue
        seen_slugs.add(slug)

        # If this character is already in the user's recurring studio cast, preserve their identity & voice!
        if slug in pref_by_slug:
            existing = pref_by_slug[slug]
            color = WHATSAPP_NAME_PALETTE[len(out) % len(WHATSAPP_NAME_PALETTE)]
            out.append(existing.model_copy(update={"name_color_hex": color}))
            used_avatar_prompts.append(existing.avatar_prompt_en)
            continue

        raw_gender = str(rc.get("gender") or "neutral").strip().lower()
        gender: Literal["female", "male", "neutral"] = (
            "female"
            if raw_gender in ("female", "femenino", "femenina", "mujer")
            else ("male" if raw_gender in ("male", "masculino", "hombre") else "neutral")
        )
        raw_side = str(rc.get("side") or "").strip().lower()
        side: Literal["left", "right"] = "right" if raw_side == "right" else "left"
        color = WHATSAPP_NAME_PALETTE[len(out) % len(WHATSAPP_NAME_PALETTE)]

        cand_avatar = str(rc.get("avatar_prompt_en") or "").strip()[:240]
        if _is_generic_or_duplicate_avatar_prompt(cand_avatar, used_avatar_prompts):
            cand_avatar = archetypes[arch_idx % len(archetypes)]
            arch_idx += 1
        used_avatar_prompts.append(cand_avatar)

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
                avatar_prompt_en=cand_avatar,
                voice_description=v_desc,
                linked_voice_slug=linked,
            )
        )

    if len(out) < 2:
        fillers = list(preferred_cast or []) or generate_unique_studio_cast(
            count=3,
            exclude_slugs=seen_slugs,
            available_voice_names=available_voice_names,
        )
        for d in fillers:
            if d.slug not in seen_slugs and len(out) < 3:
                out.append(
                    d.model_copy(
                        update={"name_color_hex": WHATSAPP_NAME_PALETTE[len(out) % len(WHATSAPP_NAME_PALETTE)]}
                    )
                )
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

    for rm in raw_msgs:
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
    preferred_cast: list[ChatCharacterSpec] | None = None,
    available_voice_names: tuple[str, ...] = (),
) -> ChatStoryPlan:
    clean_topic = strip_production_directives_for_script(user_prompt)[:90] or "algo inexplicable"
    chars = list(preferred_cast or []) or generate_unique_studio_cast(
        count=3,
        available_voice_names=available_voice_names,
    )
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
        reasoning_es="Guión multi-personaje original estilo WhatsApp.",
    )


async def plan_chat_story(
    *,
    llm_client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: ChatStoryIntent,
    recurring_cast: list[ChatCharacterSpec] | None = None,
    available_voice_names: tuple[str, ...] = (),
    known_character_names: tuple[str, ...] = (),
) -> ChatStoryPlan:
    """Plan a punchy viral Spanish WhatsApp group chat story (1 to 16 min via multi-act chaining).

    - Reuses `recurring_cast` automatically for channel consistency unless user asks for a new cast
      or names custom characters in the prompt.
    - When creating a brand-new cast, injects unique randomly sampled names & distinct avatar
      archetypes so every PC installation creates a 100% original channel identity.
    """
    clean_prompt = strip_production_directives_for_script(user_prompt) or user_prompt.strip()

    # Estimate total messages: ~4.0s per punchy WhatsApp line (speech + beat pause)
    est_total_msgs = max(10, min(240, round(intent.target_duration_s / 4.0)))
    # Multi-act chaining keeps every LLM response crisp even for 10–16 minute stories!
    max_per_act = 22
    num_acts = max(1, min(12, (est_total_msgs + max_per_act - 1) // max_per_act))
    msgs_per_act = max(10, min(max_per_act, round(est_total_msgs / num_acts)))

    # Decide seed cast: reuse user's recurring studio cast unless user explicitly asked for a new cast
    seed_cast: list[ChatCharacterSpec] = (
        list(recurring_cast)
        if (recurring_cast and len(recurring_cast) >= 2 and not intent.wants_new_cast)
        else generate_unique_studio_cast(
            count=3,
            available_voice_names=available_voice_names,
        )
    )
    using_recurring = bool(recurring_cast and len(recurring_cast) >= 2 and not intent.wants_new_cast)

    cast_json_lines = ",\n".join(
        json.dumps(
            {
                "name": c.name,
                "side": c.side,
                "gender": c.gender,
                "avatar_prompt_en": c.avatar_prompt_en,
                "voice_description": c.voice_description,
            },
            ensure_ascii=False,
        )
        for c in seed_cast
    )
    cast_directive = (
        "RECURRING CHANNEL CAST (IMPORTANT FOR AUDIENCE CONSISTENCY):\n"
        f"Unless the user explicitly named different people in their prompt, KEEP these exact recurring protagonists "
        f"({', '.join(c.name for c in seed_cast)}) so viewers recognize the same recurring voices and profile icons!\n"
        "You may add a temporary guest character if the user's story asks for one."
        if using_recurring
        else "ORIGINAL CAST FOR THIS CHANNEL:\n"
        f"Use the original character names provided below ({', '.join(c.name for c in seed_cast)}) — or the exact names "
        "requested by the user if they explicitly named people in their prompt. NEVER reuse cliché third-party viral names.\n"
        "Each character MUST have a COMPLETELY DIFFERENT, unique `avatar_prompt_en` (different animal/character/style and different background color) — NEVER copy '...' or repeat prompts!"
    )

    voice_hint = (
        f"\nSaved reusable voices in Biblia: {', '.join(available_voice_names[:10])}"
        if available_voice_names
        else ""
    )
    char_hint = (
        f"\nSaved characters in Biblia: {', '.join(known_character_names[:10])}"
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

    c0_name = seed_cast[0].name
    c1_name = seed_cast[1].name
    sys_act1 = (
        "You are an original viral Spanish WhatsApp Chat Story scriptwriter.\n"
        "Follow the user's exact story idea, plot twists, and tone faithfully in natural spoken Spanish.\n"
        f"GENRE: {intent.genre} — {genre_rules}\n"
        f"ACT STRUCTURE: This is Act 1 of {num_acts}. Target {msgs_per_act} messages in this act.\n"
        f"{cast_directive}\n"
        "STRICT RULES:\n"
        "1. Write ONLY natural, punchy Spanish WhatsApp lines (5 to 18 words per bubble — fast back-and-forth!).\n"
        "2. Frequently let one speaker send 2 consecutive short messages in a row (for realistic stacked WhatsApp bubbles).\n"
        "3. Use expressive emojis sparingly on ~35% of bubbles (😨 😱 😂 😭 💀 👀 😡 🤔 😰).\n"
        "4. Include 1–2 dramatic `system_event` items when it fits the plot (e.g., adding/removing someone or someone leaving the group).\n"
        "5. NEVER mention music, video duration, format, resolution, or production commands in any chat line.\n"
        "6. Set exactly ONE main participant with `side: \"right\"` and the other participants with `side: \"left\"`.\n"
        "7. Every character MUST have a detailed English `avatar_prompt_en` (>35 chars) and distinct English `voice_description` (>20 chars).\n"
        f"{voice_hint}{char_hint}\n\n"
        "Return ONLY valid JSON with exact schema:\n"
        "{\n"
        '  "story_title_es": "Short catchy title (3-6 words)",\n'
        '  "group_name_es": "Original WhatsApp group name (2-4 words)",\n'
        '  "music_prompt_en": "",\n'
        '  "assistant_reply_es": "1 short enthusiastic Spanish sentence summarizing the story",\n'
        '  "reasoning_es": "1 short Spanish sentence on cast & pacing",\n'
        f'  "characters": [\n{cast_json_lines}\n  ],\n'
        '  "messages": [\n'
        f'    {{"kind": "message", "speaker": "{c0_name}", "text_es": "No van a creer lo que acaba de pasar 😨", "timestamp_label": "20:00", "pause_after_s": 0.30}},\n'
        f'    {{"kind": "message", "speaker": "{c1_name}", "text_es": "¿Qué pasó ahora? Cuenta rápido", "timestamp_label": "20:00", "pause_after_s": 0.25}}\n'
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
            max_tokens=2600,
            json_mode=True,
        )
        data1 = _extract_json_object(res1.content)
    except Exception:  # noqa: BLE001 - safe fallback
        data1 = None

    if not data1 or not isinstance(data1.get("messages"), list) or not data1["messages"]:
        return _fallback_chat_story(
            user_prompt,
            intent,
            preferred_cast=seed_cast,
            available_voice_names=available_voice_names,
        )

    characters = _normalize_characters(
        data1.get("characters") if isinstance(data1.get("characters"), list) else [],
        preferred_cast=seed_cast,
        available_voice_names=available_voice_names,
    )
    all_messages = _normalize_messages(data1["messages"], characters, start_index=0, start_clock="20:00")

    # Multi-act continuation for longer stories (3 to 16 minutes!)
    for act_num in range(2, num_acts + 1):
        is_final = act_num == num_acts
        recent_tail = "\n".join(
            f"- [{m.timestamp_label}] {m.speaker or 'SISTEMA'}: {m.text_es}"
            for m in all_messages[-8:]
        )
        last_clock = all_messages[-1].timestamp_label if all_messages else "20:02"
        cast_names = ", ".join(c.name for c in characters)
        sys_cont = (
            f"Continue the SAME Spanish WhatsApp Chat Story seamlessly.\n"
            f"ACT {act_num} OF {num_acts}. "
            f"{'Bring the story to a memorable twist and final punchline/cliffhanger.' if is_final else 'Develop new twists, escalating tension/humor, and keep viewers deeply hooked without repeating earlier lines.'}\n"
            f"Target {msgs_per_act} NEW messages. Use ONLY these exact character names: {cast_names}.\n"
            f"Continue timestamps naturally from {last_clock}.\n"
            "You may add 1 dramatic `system_event` if relevant (someone added/removed/left).\n"
            'Return ONLY valid JSON: {"messages": [{"kind": "message"|"system_event", "speaker": "...", "text_es": "...", "timestamp_label": "20:03", "pause_after_s": 0.30}]}'
        )
        try:
            res_act = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=sys_cont),
                    ChatMessageInput(
                        role="user",
                        content=f"Premisa original del usuario: {clean_prompt}\nÚltimos mensajes:\n{recent_tail}",
                    ),
                ],
                temperature=0.72,
                max_tokens=2400,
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
            preferred_cast=seed_cast,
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
            or "Historia de chat lista con elenco original, voces consistentes y burbujas sincronizadas."
        ),
        reasoning_es=str(data1.get("reasoning_es") or "").strip()[:240],
    )
