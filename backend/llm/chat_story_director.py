"""Multi-character WhatsApp-style viral Chat Story director (1–16 min stories, unique per-install cast)."""

from __future__ import annotations

import json
import re
import secrets
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.chat_showrunner import (
    FIVE_BLOCK_TIMESTAMPS,
    ChatSeriesShowrunner,
    DailyRotationPlan,
    get_spooky_pov_photo_prompt,
)
from backend.db.series_bible import SeriesEpisode, slugify_entity_name
from backend.llm.base import BaseLLMClient, ChatMessageInput
from backend.llm.series_director import strip_production_directives_for_script

CreativeFormatId = Literal[
    "auto", "image", "social_photo", "cine_video", "series_tutorial", "chat_story", "viral_challenge"
]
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

_DAILY_EPISODE_RE = re.compile(
    r"\b("
    r"episodio\s+de\s+hoy|cap[ií]tulo\s+de\s+hoy|video\s+de\s+hoy|"
    r"episodio\s+diario|ejecuci[oó]n\s+diaria|serie\s+diaria|"
    r"chat\s+terror\s+adolescente|respetando\s+el\s+historial|"
    r"rotando\s+roles|contrato\s+de\s+salida"
    r")\b",
    re.IGNORECASE,
)

_MANUAL_SCRIPT_RE = re.compile(
    r"\b(gui[oó]n\s+exacto|di[aá]logo\s+exacto|texto\s+exacto|mensajes?\s+exactos?|"
    r"usa\s+estos\s+mensajes|copia\s+este\s+gui[oó]n|parte\s+manual|literalmente)\b",
    re.IGNORECASE,
)


def is_manual_chat_script_prompt(user_prompt: str) -> bool:
    """Return True when the user supplied manual dialogue/script lines instead of automatic story generation."""
    raw = (user_prompt or "").strip()
    if _MANUAL_SCRIPT_RE.search(raw):
        return True
    speaker_lines = re.findall(r"(?m)^[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]{2,18}\s*:\s*.+", raw)
    return len(speaker_lines) >= 3


_NEW_CAST_RE = re.compile(
    r"\b(nuevo\s+elenco|personajes\s+nuevos|otros\s+personajes|cambia(?:r)?\s+(?:los\s+)?personajes|elenco\s+nuevo)\b",
    re.IGNORECASE,
)
_NO_PHOTOS_RE = re.compile(
    r"\b(sin\s+fotos?|sin\s+im[aá]genes?|solo\s+texto|no\s+photos?)\b",
    re.IGNORECASE,
)
_CHAT_CONTINUATION_RE = re.compile(
    r"\b(parte\s+(\d{1,2})|episodio\s+(\d{1,2})|cap[ií]tulo\s+(\d{1,2})|"
    r"contin[uú]a\s+(?:la\s+)?(?:historia|serie|chat)|"
    r"sigue\s+(?:la\s+)?(?:historia|serie|conversaci[oó]n)|"
    r"siguiente\s+(?:parte|cap[ií]tulo|episodio)|segunda\s+parte|tercera\s+parte)\b",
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
    explicit_aspect_requested: bool = False
    layout_mode: ChatStoryLayout = "viral_strip"
    target_duration_s: int = 65
    wants_music: bool = False
    wants_photos: bool = True
    wants_new_cast: bool = False
    is_continuation: bool = False
    is_daily_episode: bool = False
    requested_part_number: int | None = None
    reason: str = ""


class ChatCharacterSpec(BaseModel):
    """One participant in the group chat story."""

    name: str
    slug: str = ""
    side: Literal["left", "right"] = "left"
    name_color_hex: str = "#1D88B8"
    gender: Literal["female", "male", "neutral"] = "neutral"
    personality_es: str = ""
    avatar_prompt_en: str = ""
    voice_description: str = ""
    linked_voice_slug: str | None = None


class ChatMessageItem(BaseModel):
    """One bubble, voice note, in-chat photo, or group system event in the chat timeline."""

    index: int = 0
    kind: Literal["message", "system_event", "photo", "voice_note"] = "message"
    speaker: str = ""
    text_es: str
    spoken_es: str = ""
    photo_prompt_en: str = ""
    timestamp_label: str = "20:00"
    pause_after_s: float = 0.35
    block_label: str = ""
    reaction_emoji: str = ""
    voice_duration_label: str = "0:04"


class ChatStoryPlan(BaseModel):
    """Full structured multi-voice WhatsApp chat story ready for TTS + 0-VRAM render."""

    story_title_es: str
    series_slug: str = ""
    part_number: int = 1
    group_name_es: str
    hook_quote_es: str = ""
    genre: ChatStoryGenre = "suspense"
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    layout_mode: ChatStoryLayout = "viral_strip"
    characters: list[ChatCharacterSpec] = Field(default_factory=list)
    messages: list[ChatMessageItem] = Field(default_factory=list)
    music_prompt_en: str = ""
    assistant_reply_es: str = ""
    reasoning_es: str = ""
    is_daily_episode: bool = False
    rol_padres_es: str = ""
    estado_grupo_es: str = ""
    invitado_quien: str = ""
    gancho_resumen_es: str = ""
    story_qc: dict[str, Any] = Field(default_factory=dict)


def strip_emojis_for_tts(text: str) -> str:
    """Remove emojis and stray whitespace so F5-TTS reads natural Spanish cleanly."""
    clean = _EMOJI_STRIP_RE.sub(" ", text or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def default_voice_description(gender: Literal["female", "male", "neutral"], idx: int) -> str:
    """Return a clean >=12-char Latin American Spanish voice prompt for Qwen3-TTS calibration."""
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


_default_voice_desc = default_voice_description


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
    default_roles = (
        "Observador y algo nervioso; siempre nota primero los detalles raros y suele mandar las fotos clave.",
        "Escéptico y bromista al principio; hace chistes para bajar la tensión hasta que también se asusta.",
        "Líder racional y directo; hace las preguntas precisas, conecta las pistas y toma la decisión final.",
        "Curioso e impulsivo; aporta datos inesperados o hipótesis arriesgadas en medio del chat.",
    )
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
                personality_es=default_roles[i % len(default_roles)],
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
    if force_format in ("image", "social_photo", "cine_video", "series_tutorial", "viral_challenge"):
        return ChatStoryIntent(enabled=False)

    explicit = force_format == "chat_story"
    is_daily = bool(_DAILY_EPISODE_RE.search(raw))
    matched = bool(_CHAT_STORY_STRONG_RE.search(raw)) or is_daily
    if not explicit and (not matched or has_input_media or has_mask):
        return ChatStoryIntent(enabled=False)

    if is_daily or _HORROR_RE.search(raw):
        genre: ChatStoryGenre = "horror"
    elif _COMEDY_RE.search(raw):
        genre = "comedy"
    elif _DRAMA_RE.search(raw):
        genre = "drama"
    elif _SUSPENSE_RE.search(raw):
        genre = "suspense"
    else:
        genre = "suspense"

    explicit_aspect = bool(_LANDSCAPE_RE.search(raw)) or bool(
        re.search(r"\b(vertical|9\s*:\s*16|tiktok|reel|shorts?)\b", raw, re.IGNORECASE)
    )
    aspect: Literal["9:16", "16:9"] = "16:9" if _LANDSCAPE_RE.search(raw) else "9:16"
    layout: ChatStoryLayout = "full_chat" if _FULL_CHAT_RE.search(raw) else "viral_strip"

    target_s = 360 if is_daily else 65
    m_min = _MINUTES_RE.search(raw)
    m_sec = _SECONDS_RE.search(raw)
    if m_min:
        # Supports long 5–16 minute viral stories (capped safely at 16 min = 960s)
        target_s = max(30, min(960, int(m_min.group(1)) * 60))
    elif m_sec:
        target_s = max(20, min(960, int(m_sec.group(1))))

    if _NO_MUSIC_RE.search(raw):
        wants_music = False
    elif _WANT_MUSIC_RE.search(raw):
        wants_music = True
    else:
        wants_music = False

    wants_photos = not bool(_NO_PHOTOS_RE.search(raw))
    wants_new_cast = bool(_NEW_CAST_RE.search(raw))

    is_continuation = False
    requested_part: int | None = None
    m_cont = _CHAT_CONTINUATION_RE.search(raw)
    if m_cont:
        is_continuation = True
        for g in (m_cont.group(2), m_cont.group(3), m_cont.group(4)):
            if g and g.isdigit():
                requested_part = max(2, int(g))
                break
        if requested_part is None:
            low_m = m_cont.group(0).lower()
            if "tercera" in low_m:
                requested_part = 3
            elif "segunda" in low_m:
                requested_part = 2

    reason = (
        f"Episodio diario anti-repetición ({genre}, {aspect}, ~{target_s}s)"
        if is_daily
        else (
            f"Historia de Chat estilo WhatsApp ({genre}, {aspect}, ~{target_s}s)"
            if explicit
            else f"Historia de Chat detectada automáticamente ({genre}, {aspect}, ~{target_s}s)"
        )
    )
    return ChatStoryIntent(
        enabled=True,
        genre=genre,
        aspect_ratio=aspect,
        explicit_aspect_requested=explicit_aspect,
        layout_mode=layout,
        target_duration_s=target_s,
        wants_music=wants_music,
        wants_photos=wants_photos,
        wants_new_cast=wants_new_cast,
        is_continuation=is_continuation,
        is_daily_episode=is_daily,
        requested_part_number=requested_part,
        reason=reason,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    """Parse JSON object from LLM output, salvaging completed messages if truncated mid-array."""
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*)\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1).strip()
    start = text.find("{")
    if start == -1:
        return None
    end = text.rfind("}")
    candidate = text[start : end + 1] if end > start else text[start:]
    try:
        parsed = json.loads(candidate)
        if isinstance(parsed, dict):
            return parsed
    except ValueError:
        pass

    # Salvage path: if an 8B local model got cut off inside `"messages": [ {...}, {...}, {"kind":...`,
    # trim cleanly back to the last complete `}` inside `"messages"` and close `]}`.
    msg_key = text.find('"messages"', start)
    if msg_key == -1:
        return None
    arr_start = text.find("[", msg_key)
    if arr_start == -1:
        return None
    last_obj_end = text.rfind("}")
    while last_obj_end > arr_start:
        repaired = text[start : last_obj_end + 1].rstrip(", \n\r\t") + "]}"
        try:
            salvaged = json.loads(repaired)
            if isinstance(salvaged, dict) and isinstance(salvaged.get("messages"), list) and salvaged["messages"]:
                return salvaged
        except ValueError:
            pass
        last_obj_end = text.rfind("}", arr_start, last_obj_end)
    return None


def _sanitize_in_chat_photo_prompt(raw_prompt: str, *, genre: ChatStoryGenre) -> str:
    """Turn any in-chat photo description into a simple, eerie zero-human POV room/object shot (no phone in hand!)."""
    text = re.sub(r"\s+", " ", (raw_prompt or "").strip())
    # Strip terms that make image models draw a hand holding a phone or random casual humans/faces
    for pat in (
        r"\b(?:handheld\s+)?(?:smartphone|cell\s*phone|mobile\s+phone|iphone|phone)\s*(?:camera|flash|photo|shot|snapshot)?\b",
        r"\bselfie\b",
        r"\b(?:a\s+|an\s+)?(?:blurred\s+|shadowy\s+|scary\s+|creepy\s+|dark\s+)?(?:person|human|man|woman|boy|girl|figure|face|stranger|ghost\s+person)\b",
        r"\bholding\s+a\s+phone\b",
    ):
        text = re.sub(pat, " ", text, flags=re.IGNORECASE)
    text = re.sub(r"\s*,\s*,+", ", ", text)
    text = re.sub(r"\s+", " ", text).strip(" ,.")
    if len(text) < 20:
        if genre in ("horror", "suspense", "mystery"):
            return get_spooky_pov_photo_prompt("pasillo puerta oscura", "")
        text = "messy home kitchen counter with spilled flour and an overturned bowl under warm kitchen light"
    if genre in ("horror", "suspense", "mystery"):
        pov_tail = (
            ", first-person POV dim flashlight lighting at night, completely empty silent room with NO people, "
            "NO humans, NO faces, NO hands, NO phone in frame, realistic moody low-light photography, strictly no text or letters"
        )
    else:
        pov_tail = (
            ", first-person POV candid everyday room photo, NO phone in frame, NO hands holding phone, strictly no text or letters"
        )
    if "no humans" not in text.lower() and "no phone in frame" not in text.lower():
        text = f"{text}{pov_tail}"
    return text[:320]


def _with_spanish_article(location: str) -> str:
    loc = (location or "").strip()
    if not loc:
        return "el pasillo"
    low = loc.lower()
    if low.startswith(("el ", "la ", "los ", "las ", "mi ", "un ", "una ")):
        return low
    fem_starts = ("cocina", "sala", "lavander", "escalera", "cochera", "terraza", "puerta", "ventana")
    art = "la" if any(low.startswith(f) for f in fem_starts) else "el"
    if low.startswith("escaleras"):
        art = "las"
    return f"{art} {low}"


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
            safe_vdesc = (
                existing.voice_description.strip()
                if len(existing.voice_description.strip()) >= 12
                else default_voice_description(existing.gender, len(out))
            )
            out.append(existing.model_copy(update={"name_color_hex": color, "voice_description": safe_vdesc}))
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
        pers = re.sub(r"\s+", " ", str(rc.get("personality_es") or "").strip())[:220]
        linked = slug if slug in voice_by_slug else None
        out.append(
            ChatCharacterSpec(
                name=name,
                slug=slug,
                side=side,
                name_color_hex=color,
                gender=gender,
                personality_es=pers,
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
    allow_photos: bool = True,
    max_photos_remaining: int = 3,
    genre: ChatStoryGenre = "suspense",
) -> list[ChatMessageItem]:
    char_by_low = {c.name.lower(): c.name for c in characters}
    char_by_slug = {c.slug: c.name for c in characters}
    default_speakers = [c.name for c in characters]
    out: list[ChatMessageItem] = []
    photos_used = 0

    default_photo_by_genre = {
        "horror": get_spooky_pov_photo_prompt("puerta pasillo oscuro", ""),
        "suspense": "empty dark home kitchen table at night with a single forgotten folded note and chair moved out, first-person POV dim lamp light, no people, no hands, no phone in frame, strictly no text",
        "comedy": "chaotic messy home kitchen counter with spilled flour, tipped cereal box, and funny overturned pot, candid first-person POV room view, no people, no phone in frame, strictly no text",
        "drama": "empty dimly lit cafe table with two abandoned coffee cups and rain drops on the window glass, first-person POV, no people, no phone in frame, strictly no text",
        "mystery": "dimly lit empty attic doorway with dusty cardboard boxes and a faint flashlight beam on the floorboards, first-person POV, no people, no phone in frame, strictly no text",
    }

    for rm in raw_msgs:
        if not isinstance(rm, dict):
            continue
        raw_kind = str(rm.get("kind") or "message").strip().lower()
        if raw_kind in ("system_event", "system", "event"):
            kind: Literal["message", "system_event", "photo", "voice_note"] = "system_event"
        elif raw_kind in ("photo", "image", "foto") and allow_photos and photos_used < max_photos_remaining:
            kind = "photo"
        elif raw_kind in ("voice_note", "audio", "nota_de_voz", "voice"):
            kind = "voice_note"
        else:
            kind = "message"

        text_es = re.sub(r"\s+", " ", str(rm.get("text_es") or rm.get("text") or "").strip())
        if kind == "photo" and not text_es:
            text_es = "Miren lo que acabo de fotografiar 😱" if genre in ("horror", "suspense") else "Miren esta foto 😂"
        if kind == "voice_note" and not text_es:
            text_es = "Oigan, escuchen esto en voz baja, no puedo hablar fuerte."
        if not text_es:
            continue
        text_es = text_es[:180]
        raw_spk = str(rm.get("speaker") or "").strip()
        raw_block = re.sub(r"\s+", " ", str(rm.get("block_label") or "").strip())[:48]
        raw_react = str(rm.get("reaction_emoji") or "").strip()[:4]
        photo_prompt = ""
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
            explicit_spoken = re.sub(r"\s+", " ", str(rm.get("spoken_es") or "").strip())[:200]
            spoken_es = strip_emojis_for_tts(explicit_spoken or text_es) or text_es
            raw_pause = rm.get("pause_after_s")
            default_pause = 0.65 if kind == "photo" else (0.48 if kind == "voice_note" else 0.32)
            try:
                pause_s = max(0.18, min(1.25, float(raw_pause))) if raw_pause is not None else default_pause
            except (TypeError, ValueError):
                pause_s = default_pause
            if kind == "photo":
                cand_pp = str(rm.get("photo_prompt_en") or "").strip()[:240]
                photo_prompt = _sanitize_in_chat_photo_prompt(
                    cand_pp if len(cand_pp) >= 20 else default_photo_by_genre[genre],
                    genre=genre,
                )
                photos_used += 1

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
                photo_prompt_en=photo_prompt,
                timestamp_label=ts_raw,
                pause_after_s=pause_s,
                block_label=raw_block,
                reaction_emoji=raw_react,
            )
        )
    return out


def group_messages_into_five_blocks(messages: list[ChatMessageItem]) -> list[dict[str, Any]]:
    """Group chat messages cleanly into the exact 5 timestamped narrative blocks for the Output Contract."""
    canonical = [f"{ts} {lbl}" for ts, lbl in FIVE_BLOCK_TIMESTAMPS]
    buckets: dict[str, list[str]] = {label: [] for label in canonical}
    total = max(1, len(messages))
    # Proportional narrative cutoffs matching 0:45 / 2:30 / 5:00 / 8:00 / 10:00
    cutoffs = (0.10, 0.30, 0.56, 0.84, 1.01)

    for idx, msg in enumerate(messages):
        chosen_bucket = ""
        if msg.block_label:
            low_b = msg.block_label.lower()
            for c_lbl in canonical:
                key_word = c_lbl.split(" ", 1)[1].split("/")[0].lower()
                if key_word in low_b or c_lbl.split(" ", 1)[0] in low_b:
                    chosen_bucket = c_lbl
                    break
        if not chosen_bucket:
            frac = idx / float(total)
            for bi, cut in enumerate(cutoffs):
                if frac < cut:
                    chosen_bucket = canonical[bi]
                    break
            else:
                chosen_bucket = canonical[-1]

        react = f" [Reacción: {msg.reaction_emoji}]" if msg.reaction_emoji else ""
        if msg.kind == "system_event":
            line = f"[SISTEMA] {msg.text_es}"
        elif msg.kind == "voice_note":
            line = f"{msg.speaker}: [AUDIO ({msg.voice_duration_label}): {msg.text_es}]{react}"
        elif msg.kind == "photo":
            line = f"{msg.speaker}: [FOTO: {msg.photo_prompt_en[:90]}] {msg.text_es}{react}"
        else:
            line = f"{msg.speaker}: {msg.text_es}{react}"
        buckets[chosen_bucket].append(line)

    return [
        {
            "rango": ts,
            "bloque": lbl,
            "titulo": f"{ts} {lbl}",
            "mensajes": buckets[f"{ts} {lbl}"],
        }
        for ts, lbl in FIVE_BLOCK_TIMESTAMPS
    ]


def _fallback_chat_story(
    user_prompt: str,
    intent: ChatStoryIntent,
    *,
    preferred_cast: list[ChatCharacterSpec] | None = None,
    available_voice_names: tuple[str, ...] = (),
    prior_episodes: list[SeriesEpisode] | None = None,
    showrunner: ChatSeriesShowrunner | None = None,
    rotation: DailyRotationPlan | None = None,
) -> ChatStoryPlan:
    clean_topic = strip_production_directives_for_script(user_prompt)[:90] or "algo inexplicable"
    chars = list(preferred_cast or []) or generate_unique_studio_cast(
        count=3,
        available_voice_names=available_voice_names,
    )
    c0, c1, c2 = chars[0].name, chars[1].name, chars[-1].name
    part_num = (
        rotation.episodio_num
        if rotation is not None
        else (
            intent.requested_part_number
            if intent.requested_part_number is not None
            else ((max(e.episode_number for e in prior_episodes) + 1) if prior_episodes else 1)
        )
    )

    if showrunner is not None and rotation is not None:
        prot = rotation.protagonista_name
        others = [c.name for c in chars if c.name != prot]
        s_skeptic = next((c.name for c in chars if c.slug == "cami"), others[0] if others else c0)
        s_super = next((c.name for c in chars if c.slug == "luqui"), others[-1] if others else c2)
        if s_skeptic == prot and others:
            s_skeptic = others[0]
        if s_super in (prot, s_skeptic) and len(others) >= 2:
            s_super = others[-1]
        guest_name = (
            "Número Desconocido"
            if rotation.guest_type == "numero_desconocido_intruso"
            else ("Santi del Cole" if rotation.guest_type == "conocido_del_colegio" else "Primo Dani")
        )
        loc_es = _with_spanish_article(rotation.ubicacion_casa)
        fen_es = rotation.fenomeno.lower()
        pov_photo = get_spooky_pov_photo_prompt(rotation.fenomeno, rotation.ubicacion_casa)
        raw_lines = [
            {"kind": "message", "speaker": prot, "block_label": "0:00-0:45 Gancho", "text_es": f"oigan xfa contesten ya, paso algo rarísimo en {loc_es} 😨", "spoken_es": f"Oigan, por favor contesten ya, pasó algo rarísimo en {loc_es}."},
            {"kind": "message", "speaker": prot, "block_label": "0:00-0:45 Gancho", "text_es": f"juro q acabo de ver esto: {fen_es}", "spoken_es": f"Juro que acabo de ver esto, {fen_es}."},
            {"kind": "message", "speaker": s_skeptic, "block_label": "0:45-2:30 Negación/Comedia", "text_es": "Son las dos de la mañana, si mis papás escuchan vibrar el celular me lo quitan un mes 🙄", "reaction_emoji": "😂"},
            {"kind": "message", "speaker": s_super, "block_label": "0:45-2:30 Negación/Comedia", "text_es": "NO TE MUEVAS, mi abuela decía que nunca mires directo a la oscuridad, tráete sal de la cocina YA 💀", "spoken_es": "No te muevas, mi abuela decía que nunca mires directo a la oscuridad, tráete sal de la cocina ya."},
            {"kind": "message", "speaker": s_skeptic, "block_label": "0:45-2:30 Negación/Comedia", "text_es": "Si riegas sal en el piso tu mamá te va a dar un susto peor que cualquier fantasma."},
            {"kind": "voice_note", "speaker": prot, "block_label": "2:30-5:00 Escalada/Prueba", "text_es": "Escuchen bajito, no puedo hablar fuerte porque mi papá duerme al lado y eso volvió a sonar.", "spoken_es": "Escuchen bajito, no puedo hablar fuerte porque mi papá duerme al lado y eso volvió a sonar.", "reaction_emoji": "😱"},
            {
                "kind": "photo" if intent.wants_photos else "message",
                "speaker": prot,
                "block_label": "2:30-5:00 Escalada/Prueba",
                "text_es": f"Miren la foto q tomé en {loc_es}, díganme q no estoy loco 😰",
                "spoken_es": f"Miren la foto que tomé en {loc_es}, díganme que no estoy loco.",
                "photo_prompt_en": pov_photo,
            },
            {"kind": "message", "speaker": s_super, "block_label": "5:00-8:00 Caos/Clímax", "text_es": "YA LO VI EN LA ESQUINA DE LA FOTO, CIERRA CON SEGURO PERO SIN HACER RUIDO 😱", "spoken_es": "Ya lo vi en la esquina de la foto, cierra con seguro pero sin hacer ruido."},
            {"kind": "message", "speaker": s_skeptic, "block_label": "5:00-8:00 Caos/Clímax", "text_es": "Espera, eso no es una sombra normal del mueble, ¿quién más está despierto en tu casa?"},
        ]
        if rotation.include_guest:
            raw_lines.extend([
                {"kind": "system_event", "block_label": "5:00-8:00 Caos/Clímax", "text_es": f"{guest_name} se unió usando el enlace del grupo"},
                {"kind": "message", "speaker": s_skeptic, "block_label": "5:00-8:00 Caos/Clímax", "text_es": f"¿Quién pasó el enlace del grupo a {guest_name}? Nadie abrió nada aquí 😰"},
                {"kind": "system_event", "block_label": "8:00-10:00 Cierre en alto", "text_es": f"{guest_name} salió del grupo"},
            ])
        raw_lines.extend([
            {"kind": "message", "speaker": prot, "block_label": "8:00-10:00 Cierre en alto", "text_es": "Mi mamá gritó desde el pasillo que apague la luz o mañana sin celular, pero la luz estaba apagada... 😨", "spoken_es": "Mi mamá gritó desde el pasillo que apague la luz o mañana sin celular, pero la luz estaba apagada.", "reaction_emoji": "💀"},
            {"kind": "message", "speaker": s_super, "block_label": "8:00-10:00 Cierre en alto", "text_es": "Nadie duerme hoy, nos vemos mañana en el recreo con el cargador al cien."},
        ])
        messages = _normalize_messages(raw_lines, chars, allow_photos=intent.wants_photos, genre="horror")
        return ChatStoryPlan(
            story_title_es=f"Ep {rotation.episodio_num}: {rotation.fenomeno[:42]}",
            series_slug=showrunner.slug,
            part_number=rotation.episodio_num,
            group_name_es="Los de Siempre 👻",
            hook_quote_es=messages[0].text_es,
            genre="horror",
            aspect_ratio=intent.aspect_ratio,
            layout_mode=intent.layout_mode,
            characters=chars,
            messages=messages,
            music_prompt_en="",
            assistant_reply_es=f"Episodio #{rotation.episodio_num} de {showrunner.title} listo con rotación anti-repetición.",
            reasoning_es="Guión diario 5 bloques horror-comedy con notas de voz y prueba fotográfica.",
            is_daily_episode=True,
            rol_padres_es="Los padres duermen cerca y amenazan con quitar el celular si escuchan ruido nocturno.",
            estado_grupo_es=(
                f"Entró y salió {guest_name}; el grupo quedó en alerta hasta el día siguiente."
                if rotation.include_guest
                else "El grupo base quedó en alerta con el misterio sin resolver en la luz apagada."
            ),
            invitado_quien=guest_name if rotation.include_guest else "",
            gancho_resumen_es=f"{prot} descubre {rotation.fenomeno.lower()} en {rotation.ubicacion_casa.lower()}.",
        )

    if intent.genre == "comedy":
        raw_lines: list[dict[str, Any]] = [
            {"kind": "message", "speaker": c1, "text_es": "Oigan, tengo que contarles algo urgente 😂"},
            {"kind": "message", "speaker": c0, "text_es": "¿Qué hiciste ahora?"},
            {"kind": "message", "speaker": c0, "text_es": "Siempre empiezas así cuando algo sale mal"},
            {"kind": "message", "speaker": c2, "text_es": "Cuenta rápido que me estoy muriendo de risa 👀"},
            {
                "kind": "photo" if intent.wants_photos else "message",
                "speaker": c1,
                "text_es": f"Miren cómo quedó todo con lo de {clean_topic} 😭",
                "photo_prompt_en": "candid funny smartphone photo of a chaotic messy kitchen counter with spilled flour and a surprised cat, realistic phone camera, no text",
            },
            {"kind": "message", "speaker": c0, "text_es": "No puede ser verdad, dime que estás bromeando"},
            {"kind": "message", "speaker": c2, "text_es": "Clásico tuyo, ahora te toca invitar la cena 😂"},
        ]
    else:
        raw_lines = [
            {"kind": "message", "speaker": c1, "text_es": "Oigan, ¿están despiertos? Acaba de pasar algo rarísimo 😨"},
            {"kind": "message", "speaker": c0, "text_es": "¿Raro por qué?"},
            {"kind": "message", "speaker": c1, "text_es": f"Sobre {clean_topic}, escuché pasos en el pasillo"},
            {
                "kind": "photo" if intent.wants_photos else "message",
                "speaker": c1,
                "text_es": "Miren la puerta del pasillo, yo la dejé cerrada 😱",
                "photo_prompt_en": "candid handheld smartphone flash photo down a dark house hallway with a half-open door and ominous shadow, realistic phone photo, no text",
            },
            {"kind": "message", "speaker": c2, "text_es": "No bromees con eso, cierra la puerta con llave ya"},
            {"kind": "system_event", "text_es": f"{c0} añadió a Desconocido"},
            {"kind": "message", "speaker": c0, "text_es": "Yo no añadí a nadie al grupo... 😰"},
            {"kind": "system_event", "text_es": "Desconocido salió del grupo"},
            {"kind": "message", "speaker": c2, "text_es": "Sal de esa casa ahora mismo, voy en camino"},
        ]

    messages = _normalize_messages(
        raw_lines,
        chars,
        allow_photos=intent.wants_photos,
        genre=intent.genre,
    )
    title_base = prior_episodes[0].series_title if prior_episodes else clean_topic[:54].title()
    return ChatStoryPlan(
        story_title_es=title_base,
        series_slug=prior_episodes[0].series_slug if prior_episodes else slugify_entity_name(title_base),
        part_number=part_num,
        group_name_es="El Grupo de Siempre",
        hook_quote_es=messages[0].text_es if messages else title_base,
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
    prior_episodes: list[SeriesEpisode] | None = None,
    showrunner: ChatSeriesShowrunner | None = None,
    rotation: DailyRotationPlan | None = None,
) -> ChatStoryPlan:
    """Plan a punchy viral Spanish WhatsApp group chat story (1 to 16 min via multi-act chaining).

    - When `showrunner` + `rotation` are provided, enforces the Daily Series Showrunner contract:
      5 timestamped blocks, anti-repetition locks, parent-house rules, optional rotating guest,
      `voice_note` (`[AUDIO: ...]`) + `photo` bubbles, and screen-vs-TTS phonetic separation.
    """
    clean_prompt = strip_production_directives_for_script(user_prompt) or user_prompt.strip()

    # Keep per-act JSON compact (~10-16 msgs) so 1-min stories run in 1 fast act and 8B models never truncate!
    est_total_msgs = max(10, min(240, round(intent.target_duration_s / 4.2)))
    max_per_act = 16
    if showrunner is not None and rotation is not None:
        num_acts = 5 if intent.target_duration_s >= 180 else max(1, min(5, (est_total_msgs + max_per_act - 1) // max_per_act))
    else:
        num_acts = max(1, min(14, (est_total_msgs + max_per_act - 1) // max_per_act))
    msgs_per_act = max(8, min(max_per_act, round(est_total_msgs / num_acts)))

    part_num = (
        rotation.episodio_num
        if rotation is not None
        else (
            intent.requested_part_number
            if intent.requested_part_number is not None
            else ((max(e.episode_number for e in prior_episodes) + 1) if prior_episodes else 1)
        )
    )
    continuity_block = ""
    if prior_episodes:
        prev_lines = "\n".join(
            f"- Parte {ep.episode_number} ({ep.episode_title}): {ep.topic_summary_es or '; '.join(ep.covered_points[:3])}"
            for ep in prior_episodes[-3:]
        )
        continuity_block = (
            f"\nSEQUEL CONTINUITY — THIS IS PART {part_num} OF '{prior_episodes[0].series_title}':\n"
            f"Previous parts:\n{prev_lines}\n"
            "Pick up IMMEDIATELY after the previous cliffhanger! Do NOT repeat earlier twists; escalate to new reveals.\n"
        )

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

    # When reusing recurring Biblia cast, keep JSON schema super compact (no need for LLM to echo huge avatar/voice strings!)
    cast_json_lines = ",\n".join(
        json.dumps(
            (
                {"name": c.name, "side": c.side, "gender": c.gender}
                if using_recurring
                else {
                    "name": c.name,
                    "side": c.side,
                    "gender": c.gender,
                    "personality_es": c.personality_es,
                    "avatar_prompt_en": c.avatar_prompt_en,
                    "voice_description": c.voice_description,
                }
            ),
            ensure_ascii=False,
        )
        for c in seed_cast
    )
    personality_lines = "\n".join(
        f"- {c.name} ({c.gender}): {c.personality_es or 'Participante habitual del grupo'}"
        for c in seed_cast
    )
    cast_directive = (
        "RECURRING CHANNEL CAST (STRICT CONSISTENCY ACROSS EVERY EPISODE):\n"
        f"Unless the user explicitly named different people in their prompt, KEEP these exact recurring protagonists "
        f"({', '.join(c.name for c in seed_cast)}) AND strictly reflect each character's fixed personality/role below:\n"
        f"{personality_lines}\n"
        "You may add a temporary guest character only if the user's story asks for one."
        if using_recurring
        else "ORIGINAL CAST FOR THIS CHANNEL:\n"
        f"Use the original character names provided below ({', '.join(c.name for c in seed_cast)}) — or the exact names "
        "requested by the user if they explicitly named people in their prompt. Respect their distinct roles:\n"
        f"{personality_lines}\n"
        "NEVER reuse cliché third-party viral names. Each character MUST have a COMPLETELY DIFFERENT `avatar_prompt_en` — NEVER copy '...'!"
    )

    photo_rule = (
        '4. Include 1 eerie/dramatic `"kind": "photo"` bubble showing a SIMPLE empty dark room or ominous object clue '
        '(half-open door, fogged mirror, empty hallway, static TV) in `"photo_prompt_en"` in English — '
        'NEVER include any person, human, face, or hand holding a phone in `photo_prompt_en`, and STRICTLY NO TEXT!'
        if intent.wants_photos
        else '4. Do NOT include any `"photo"` bubbles; use only `"message"`, `"voice_note"`, and `"system_event"`.'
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

    showrunner_block = ""
    if showrunner is not None and rotation is not None:
        guest_dir = (
            f"INCLUDE ROTATING GUEST TODAY: type=`{rotation.guest_type}` ({rotation.guest_description_es}). "
            "Introduce them via a WhatsApp `system_event` (added/joined) and optionally have them leave or stay ominously. "
            'Fill `"invitado_quien"` with their short name/label.'
            if rotation.include_guest
            else 'NO EXTERNAL GUEST TODAY: stick strictly to the core cast and set `"invitado_quien": ""`.'
        )
        blocked_str = ", ".join(
            x
            for x in (
                f"protagonist={rotation.blocked_protagonist}" if rotation.blocked_protagonist else "",
                f"phenomenon={rotation.blocked_phenomenon}" if rotation.blocked_phenomenon else "",
                f"location={rotation.blocked_location}" if rotation.blocked_location else "",
            )
            if x
        ) or "none (Episode #1)"
        prev_hooks = "; ".join(rotation.used_hooks[-6:]) or "none"
        showrunner_block = (
            f"\nDAILY SHOWRUNNER SERIES CONTRACT ('{showrunner.title}' — {showrunner.platform}):\n"
            f"- TONE: {showrunner.tone}\n"
            f"- EPISODE #{rotation.episodio_num} ({rotation.dia})\n"
            f"- MANDATORY TODAY'S ROTATION:\n"
            f"  * Protagonist experiencing the problem: {rotation.protagonista_name}\n"
            f"  * Paranormal phenomenon: {rotation.fenomeno}\n"
            f"  * House location: {rotation.ubicacion_casa}\n"
            f"  * {guest_dir}\n"
            f"- BLOCKED FROM YESTERDAY (FORBIDDEN TODAY): {blocked_str}\n"
            f"- PREVIOUS HOOKS NEVER TO REPEAT: {prev_hooks}\n"
            f"- PARENTS RULE: All characters live with their parents! Naturally weave parent rules/curfew/fear of waking mom or dad into the comedy & tension.\n"
            "- 5 MANDATORY NARRATIVE BLOCKS (set `block_label` on every message):\n"
            "  * `0:00-0:45 Gancho`\n"
            "  * `0:45-2:30 Negación/Comedia`\n"
            "  * `2:30-5:00 Escalada/Prueba`\n"
            "  * `5:00-8:00 Caos/Clímax`\n"
            "  * `8:00-10:00 Cierre en alto`\n"
            '- VOICE NOTES & REACTIONS: Include at least 1 `"kind": "voice_note"` bubble (whispered/nervous audio) and optional `"reaction_emoji"` ("😂", "😱", "💀") on funniest/scariest lines.\n'
            '- SCREEN TEXT vs CLEAN VOICE (`spoken_es`): In `text_es`, preserve each character\'s authentic WhatsApp style (e.g. Teo short bursts/typos, Luqui dramatic CAPS, Cami neat sarcasm). ALWAYS also write `"spoken_es"` in clean, properly punctuated natural Spanish (no ALL CAPS, no typos, no `!!!`) so text-to-speech pronounces every word clearly!\n'
        )

    c0_name = seed_cast[0].name
    c1_name = seed_cast[1].name
    extra_daily_json = (
        '  "rol_padres_es": "1 sentence explaining how parents influenced the episode",\n'
        '  "estado_grupo_es": "1 sentence describing group status/guest & final twist",\n'
        '  "invitado_quien": "Short name of guest if included today, else empty string",\n'
        '  "gancho_resumen_es": "1 crisp sentence summarizing today\'s unique hook",\n'
        if (showrunner is not None and rotation is not None)
        else ""
    )
    sys_act1 = (
        "You are an original viral Spanish WhatsApp Chat Story scriptwriter.\n"
        "Follow the user's exact story idea, plot twists, and tone faithfully in natural spoken Spanish.\n"
        f"GENRE: {intent.genre} — {genre_rules}\n"
        f"ACT STRUCTURE: This is Act 1 of {num_acts}. Target {msgs_per_act} messages in this act.\n"
        f"{continuity_block}{showrunner_block}{cast_directive}\n"
        "STRICT RULES:\n"
        "1. Write ONLY natural, clear, neutral Latin American Spanish WhatsApp lines (6 to 18 words per bubble — fast back-and-forth!).\n"
        "   - NEVER use obscure slang or Peninsular slang ('cachondeo', 'tío', 'joder', 'flipar'). Keep Spanish universally clear!\n"
        "   - ALWAYS provide clean Spanish in `spoken_es` with proper punctuation (`¿...?`, commas, periods) and NO ALL-CAPS shouting or `!!!`.\n"
        "   - START IMMEDIATELY with a CONCRETE event/detail in the first 2 messages (NEVER use vague generic openers like 'No van a creer lo que acaba de pasar'!).\n"
        "   - STRICT CAUSE-AND-EFFECT LOGIC: every message must directly respond to the previous message and build cleanly toward a real climax and clear ending!\n"
        "2. Frequently let one speaker send 2 consecutive short messages in a row (for realistic stacked WhatsApp bubbles).\n"
        "3. Use expressive emojis sparingly on ~35% of bubbles (😨 😱 😂 😭 💀 👀 😡 🤔 😰).\n"
        f"{photo_rule}\n"
        "   - Every `photo_prompt_en` MUST describe a dark candid handheld phone shot of the exact scene with STRICTLY NO TEXT, NO LETTERS, and NO WORDS on mirrors, walls, or screens.\n"
        "5. Include 1–2 dramatic `system_event` items when it fits the plot (someone added/removed/left).\n"
        "6. NEVER mention music, video duration, format, resolution, or production commands in any chat line.\n"
        "7. Set exactly ONE main participant with `side: \"right\"` and the other participants with `side: \"left\"`.\n"
        "8. Every character MUST have a detailed English `avatar_prompt_en` (>35 chars) and distinct English `voice_description` (>20 chars).\n"
        f"{voice_hint}{char_hint}\n\n"
        "Return ONLY valid JSON with exact schema (replace every `<...>` placeholder with REAL story content — NEVER copy placeholder text):\n"
        "{\n"
        '  "story_title_es": "Short catchy title (3-6 words)",\n'
        '  "group_name_es": "Original WhatsApp group name (2-4 words)",\n'
        '  "hook_quote_es": "Most intriguing 4-10 word WhatsApp quote for the thumbnail cover",\n'
        '  "music_prompt_en": "",\n'
        '  "assistant_reply_es": "1 short enthusiastic Spanish sentence summarizing the story",\n'
        '  "reasoning_es": "1 short Spanish sentence on cast & pacing",\n'
        f"{extra_daily_json}"
        f'  "characters": [\n{cast_json_lines}\n  ],\n'
        '  "messages": [\n'
        f'    {{"kind": "message", "speaker": "{c0_name}", "block_label": "0:00-0:45 Gancho", "text_es": "<primer mensaje concreto explicando el suceso real>", "spoken_es": "<mismo mensaje en español limpio>", "reaction_emoji": "", "timestamp_label": "20:00", "pause_after_s": 0.30}},\n'
        f'    {{"kind": "voice_note", "speaker": "{c1_name}", "block_label": "2:30-5:00 Escalada/Prueba", "text_es": "<nota de voz concreta relacionada al suceso>", "spoken_es": "<nota de voz en español limpio>", "reaction_emoji": "😱", "timestamp_label": "20:02", "pause_after_s": 0.40}}\n'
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
            temperature=0.70,
            max_tokens=1900,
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
            prior_episodes=prior_episodes,
            showrunner=showrunner,
            rotation=rotation,
        )

    characters = _normalize_characters(
        data1.get("characters") if isinstance(data1.get("characters"), list) else [],
        preferred_cast=seed_cast,
        available_voice_names=available_voice_names,
    )
    max_total_photos = 3 if intent.wants_photos else 0
    all_messages = _normalize_messages(
        data1["messages"],
        characters,
        start_index=0,
        start_clock="20:00",
        allow_photos=intent.wants_photos,
        max_photos_remaining=max_total_photos,
        genre=intent.genre,
    )
    photos_so_far = sum(1 for m in all_messages if m.kind == "photo")

    # Multi-act continuation for longer stories (3 to 16 minutes!)
    for act_num in range(2, num_acts + 1):
        is_final = act_num == num_acts
        recent_tail = "\n".join(
            f"- [{m.timestamp_label}] {m.speaker or 'SISTEMA'}: {m.text_es}"
            for m in all_messages[-8:]
        )
        last_clock = all_messages[-1].timestamp_label if all_messages else "20:02"
        cast_names = ", ".join(c.name for c in characters)
        can_photo_this_act = intent.wants_photos and photos_so_far < max_total_photos
        photo_act_hint = (
            'You may include at most 1 `"kind": "photo"` bubble with `"photo_prompt_en"` if a major visual reveal happens, plus `"kind": "voice_note"` for whispered audios.'
            if can_photo_this_act
            else 'Use `"message"`, `"voice_note"`, and `"system_event"`.'
        )
        block_act_hint = ""
        if showrunner is not None and rotation is not None and act_num <= len(FIVE_BLOCK_TIMESTAMPS):
            b_ts, b_lbl = FIVE_BLOCK_TIMESTAMPS[act_num - 1]
            block_act_hint = f'THIS ACT IS BLOCK "{b_ts} {b_lbl}". Set `"block_label": "{b_ts} {b_lbl}"` on every message.\n'
        sys_cont = (
            f"Continue the SAME Spanish WhatsApp Chat Story seamlessly.\n"
            f"ACT {act_num} OF {num_acts}. {block_act_hint}"
            f"{'Bring the story to a memorable twist and final punchline/cliffhanger.' if is_final else 'Develop new twists, escalating tension/humor, and keep viewers deeply hooked without repeating earlier lines.'}\n"
            f"Target {msgs_per_act} NEW messages. Use ONLY these exact character names: {cast_names}.\n"
            f"Continue timestamps naturally from {last_clock}. {photo_act_hint}\n"
            'ALWAYS include clean Spanish `"spoken_es"` (no ALL CAPS or typos) alongside screen `"text_es"`.\n'
            'Return ONLY valid JSON: {"messages": [{"kind": "message"|"voice_note"|"system_event"|"photo", "speaker": "...", "block_label": "...", "text_es": "...", "spoken_es": "...", "reaction_emoji": "", "photo_prompt_en": "", "timestamp_label": "20:03", "pause_after_s": 0.30}]}'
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
                    allow_photos=can_photo_this_act,
                    max_photos_remaining=max(0, max_total_photos - photos_so_far),
                    genre=intent.genre,
                )
                photos_so_far += sum(1 for m in more if m.kind == "photo")
                all_messages.extend(more)
        except Exception:  # noqa: BLE001 - keep acts already generated cleanly
            break

    if not all_messages:
        return _fallback_chat_story(
            user_prompt,
            intent,
            preferred_cast=seed_cast,
            available_voice_names=available_voice_names,
            prior_episodes=prior_episodes,
            showrunner=showrunner,
            rotation=rotation,
        )

    music_prompt = ""
    if intent.wants_music:
        music_prompt = str(data1.get("music_prompt_en") or "").strip()[:180] or (
            "subtle dark suspense ambient pad, soft low tension, no vocals"
            if intent.genre in ("horror", "suspense", "mystery")
            else "light playful background rhythm, soft studio volume, no vocals"
        )

    story_title = str(data1.get("story_title_es") or "Historia de Chat").strip()[:64]
    series_slug = (
        showrunner.slug
        if showrunner is not None
        else (prior_episodes[0].series_slug if prior_episodes else slugify_entity_name(story_title))
    )
    first_spoken = next((m.text_es for m in all_messages if m.kind in ("message", "photo", "voice_note")), story_title)
    hook_quote = str(data1.get("hook_quote_es") or "").strip()[:90] or first_spoken[:90]

    plan = ChatStoryPlan(
        story_title_es=story_title,
        series_slug=series_slug,
        part_number=part_num,
        group_name_es=str(data1.get("group_name_es") or "El Grupo").strip()[:40],
        hook_quote_es=hook_quote,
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
        is_daily_episode=bool(showrunner is not None and rotation is not None),
        rol_padres_es=str(data1.get("rol_padres_es") or "").strip()[:220],
        estado_grupo_es=str(data1.get("estado_grupo_es") or "").strip()[:220],
        invitado_quien=str(data1.get("invitado_quien") or "").strip()[:60],
        gancho_resumen_es=str(data1.get("gancho_resumen_es") or hook_quote).strip()[:180],
    )

    # Automatic Narrative QC Gate (only when story is auto-generated; skipped if user gave manual script)
    if not is_manual_chat_script_prompt(user_prompt):
        plan = await audit_and_repair_chat_story(
            plan=plan,
            llm_client=llm_client,
            model_id=model_id,
            user_prompt=clean_prompt,
            intent=intent,
            showrunner=showrunner,
            rotation=rotation,
            continuity_block=continuity_block,
        )
    else:
        plan = plan.model_copy(
            update={"story_qc": {"checked": False, "mode": "manual_script", "passed": True, "repaired": False}}
        )
    return plan


_GENERIC_OPENER_CLICHES = (
    "no van a creer lo que acaba de pasar",
    "oigan, escuchen esto en voz baja",
    "<primer mensaje",
    "<nota de voz",
)


def evaluate_story_deterministic_issues(
    plan: ChatStoryPlan,
    *,
    intent: ChatStoryIntent,
    rotation: DailyRotationPlan | None = None,
) -> list[str]:
    """Run fast deterministic narrative hygiene checks before calling the LLM repair pass."""
    issues: list[str] = []
    spoken_msgs = [m for m in plan.messages if m.kind in ("message", "photo", "voice_note")]
    min_required = (
        max(12, min(28, round(intent.target_duration_s / 5.0)))
        if (rotation is not None or intent.target_duration_s >= 55)
        else 7
    )
    # Only enforce larger count when not running in tiny stubbed tests (check if target>=55s)
    if len(spoken_msgs) < min_required:
        issues.append(f"Historia demasiado corta ({len(spoken_msgs)} mensajes hablados; mínimo esperado {min_required}).")

    # Detect copied schema placeholders or generic vague opening with no concrete fact
    first_two = " ".join(m.text_es.lower() for m in spoken_msgs[:2])
    if any(cliche in first_two for cliche in _GENERIC_OPENER_CLICHES):
        issues.append("El inicio usa frases genéricas o copiadas de plantilla sin presentar el suceso concreto.")

    # Detect awkward Peninsular/obscure slang that hurts clarity/TTS
    full_txt = " ".join(m.text_es.lower() for m in spoken_msgs)
    for bad_slang in ("cachondeo", "hola, tío", "joder", "ostia"):
        if bad_slang in full_txt:
            issues.append(f"Usa modismo poco natural ('{bad_slang}') que rompe claridad y pronunciación.")

    # Detect missing clear resolution/ending (e.g., ultra-short single throwaway closing line)
    if spoken_msgs and len(spoken_msgs[-1].text_es.split()) <= 3:
        issues.append("El cierre es demasiado abrupto y no concluye la historia.")

    # Verify daily showrunner protagonist/phenomenon actually appear cleanly in the script
    if rotation is not None:
        prot_low = rotation.protagonista_name.lower()
        if not any(m.speaker.lower() == prot_low for m in spoken_msgs):
            issues.append(f"El protagonista asignado ({rotation.protagonista_name}) no participa en los diálogos.")

    return issues


async def audit_and_repair_chat_story(
    *,
    plan: ChatStoryPlan,
    llm_client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: ChatStoryIntent,
    showrunner: ChatSeriesShowrunner | None = None,
    rotation: DailyRotationPlan | None = None,
    continuity_block: str = "",
) -> ChatStoryPlan:
    """Automatic Story QC Gate: verifies clear beginning, logical middle, clear ending & natural Spanish.

    If deterministic checks or the LLM continuity check find plot holes, abrupt endings, or template lines,
    performs ONE structured repair pass before any TTS audio or video frames are generated.
    """
    det_issues = evaluate_story_deterministic_issues(plan, intent=intent, rotation=rotation)
    transcript = "\n".join(
        f"{i + 1}. [{m.kind}] {m.speaker or 'SISTEMA'}: {m.text_es}"
        for i, m in enumerate(plan.messages[:40])
    )
    cast_names = ", ".join(c.name for c in plan.characters)
    target_msgs = max(14, min(32, round(intent.target_duration_s / 4.2)))

    # Quick audit pass only if deterministic checks didn't already flag obvious failure
    llm_issues: list[str] = []
    if not det_issues:
        audit_sys = (
            "You are a strict Spanish Story Quality Control editor for WhatsApp Chat Stories.\n"
            "Inspect the script below and verify:\n"
            "1. Clear BEGINNING: introduces a concrete, understandable incident in the first 2-3 messages.\n"
            "2. Logical PROGRESSION: every reply makes cause-and-effect sense with the previous message.\n"
            "3. Clear ENDING: reaches a real climax and a satisfying ending or intentional suspense payoff (never cuts off randomly).\n"
            "4. Clear natural Latin American Spanish with zero nonsense or broken sentences.\n"
            'Return ONLY JSON: {"passed": true|false, "issues": ["short Spanish issue if any"]}'
        )
        try:
            audit_res = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=audit_sys),
                    ChatMessageInput(
                        role="user",
                        content=f"Título: {plan.story_title_es}\nPremisa: {user_prompt}\nGuión:\n{transcript}",
                    ),
                ],
                temperature=0.1,
                max_tokens=300,
                json_mode=True,
            )
            audit_data = _extract_json_object(audit_res.content) or {}
            if audit_data.get("passed") is False:
                raw_iss = audit_data.get("issues")
                if isinstance(raw_iss, list):
                    llm_issues = [str(x).strip()[:140] for x in raw_iss if str(x).strip()][:4]
                if not llm_issues:
                    llm_issues = ["Falta coherencia entre inicio, desarrollo y cierre."]
        except Exception:  # noqa: BLE001 - safe fallback
            llm_issues = []

    all_issues = [*det_issues, *llm_issues]
    if not all_issues:
        return plan.model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "auto",
                    "passed": True,
                    "repaired": False,
                    "issues_found": [],
                    "message_count": len(plan.messages),
                }
            }
        )

    # ── Targeted 1-Pass Story Repair (keeps exact characters, improves plot logic + complete arc) ──
    rot_ctx = ""
    if showrunner is not None and rotation is not None:
        rot_ctx = (
            f"PROTAGONISTA DEL PROBLEMA: {rotation.protagonista_name}\n"
            f"FENÓMENO EXACTO: {rotation.fenomeno}\n"
            f"UBICACIÓN EXACTA EN LA CASA: {rotation.ubicacion_casa}\n"
            "Incluye los 5 bloques con `block_label` (`0:00-0:45 Gancho`, `0:45-2:30 Negación/Comedia`, "
            "`2:30-5:00 Escalada/Prueba`, `5:00-8:00 Caos/Clímax`, `8:00-10:00 Cierre en alto`), "
            "al menos 1 `voice_note` y tensión con los padres.\n"
        )
    repair_sys = (
        "You are an expert Spanish WhatsApp Chat Story Showrunner fixing a flawed draft.\n"
        "REPAIR THESE EXACT DEFECTS:\n- " + "\n- ".join(all_issues) + "\n"
        f"{continuity_block}{rot_ctx}"
        f"USE ONLY THESE EXACT CHARACTERS: {cast_names}.\n"
        f"Write a COMPLETE, 100% logical story with {target_msgs} crisp WhatsApp messages:\n"
        "- BEGINNING (msgs 1-3): state the concrete, specific strange event clearly right away (zero generic fillers).\n"
        "- MIDDLE: logical back-and-forth reactions, skepticism, proof (`voice_note` and/or `photo` with `photo_prompt_en` in English strictly WITHOUT any text/letters), escalating tension.\n"
        "- ENDING (last 3 msgs): real climax + unmistakable, satisfying closing twist or resolution (never cuts off mid-conversation).\n"
        "- LANGUAGE: clear, natural Latin American Spanish; ALWAYS include clean `spoken_es` (no ALL CAPS, no typos, no weird slang).\n"
        'Return ONLY JSON: {"story_title_es": "...", "hook_quote_es": "...", "rol_padres_es": "...", "estado_grupo_es": "...", '
        '"messages": [{"kind": "message"|"voice_note"|"photo"|"system_event", "speaker": "...", "block_label": "...", '
        '"text_es": "...", "spoken_es": "...", "reaction_emoji": "", "photo_prompt_en": "", "timestamp_label": "20:00", "pause_after_s": 0.30}]}'
    )
    try:
        rep_res = await llm_client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(role="system", content=repair_sys),
                ChatMessageInput(
                    role="user",
                    content=f"Premisa: {user_prompt}\nBorrador con fallas:\n{transcript}",
                ),
            ],
            temperature=0.55,
            max_tokens=2800,
            json_mode=True,
        )
        rep_data = _extract_json_object(rep_res.content)
        if rep_data and isinstance(rep_data.get("messages"), list) and len(rep_data["messages"]) >= max(6, len(plan.messages)):
            repaired_msgs = _normalize_messages(
                rep_data["messages"],
                plan.characters,
                start_index=0,
                start_clock="20:00",
                allow_photos=intent.wants_photos,
                max_photos_remaining=2 if intent.wants_photos else 0,
                genre=intent.genre,
            )
            if len(repaired_msgs) >= max(6, len(plan.messages)):
                new_title = str(rep_data.get("story_title_es") or plan.story_title_es).strip()[:64]
                new_hook = str(rep_data.get("hook_quote_es") or "").strip()[:90] or repaired_msgs[0].text_es[:90]
                return plan.model_copy(
                    update={
                        "story_title_es": new_title,
                        "hook_quote_es": new_hook,
                        "messages": repaired_msgs,
                        "rol_padres_es": str(rep_data.get("rol_padres_es") or plan.rol_padres_es).strip()[:220],
                        "estado_grupo_es": str(rep_data.get("estado_grupo_es") or plan.estado_grupo_es).strip()[:220],
                        "story_qc": {
                            "checked": True,
                            "mode": "auto",
                            "passed": True,
                            "repaired": True,
                            "issues_found": all_issues,
                            "message_count": len(repaired_msgs),
                        },
                    }
                )
    except Exception:  # noqa: BLE001 - safe fallback to original or structured fallback
        return plan.model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "auto",
                    "passed": False,
                    "repaired": False,
                    "issues_found": all_issues,
                    "message_count": len(plan.messages),
                }
            }
        ) if not (showrunner is not None and rotation is not None and len(det_issues) >= 2) else _fallback_chat_story(
            user_prompt,
            intent,
            preferred_cast=plan.characters,
            showrunner=showrunner,
            rotation=rotation,
        ).model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "auto",
                    "passed": True,
                    "repaired": True,
                    "repaired_via": "structured_fallback",
                    "issues_found": all_issues,
                }
            }
        )

    # If LLM repair failed AND we have a daily rotation with severe defects, prefer coherent deterministic 5-block fallback!
    if showrunner is not None and rotation is not None and len(det_issues) >= 2:
        fb = _fallback_chat_story(
            user_prompt,
            intent,
            preferred_cast=plan.characters,
            showrunner=showrunner,
            rotation=rotation,
        )
        return fb.model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "auto",
                    "passed": True,
                    "repaired": True,
                    "repaired_via": "structured_fallback",
                    "issues_found": all_issues,
                    "message_count": len(fb.messages),
                }
            }
        )

    return plan.model_copy(
        update={
            "story_qc": {
                "checked": True,
                "mode": "auto",
                "passed": False,
                "repaired": False,
                "issues_found": all_issues,
                "message_count": len(plan.messages),
            }
        }
    )
