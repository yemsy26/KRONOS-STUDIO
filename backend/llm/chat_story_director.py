"""Multi-character WhatsApp-style viral Chat Story director (1–16 min stories, unique per-install cast)."""

from __future__ import annotations

import difflib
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
    "auto",
    "image",
    "social_photo",
    "avatar_studio",
    "cine_video",
    "series_tutorial",
    "chat_story",
    "viral_challenge",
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
    explicit_no_music: bool = False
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
    hechos_fijos: list[str] = Field(default_factory=list)
    scene_outline: list[dict[str, Any]] = Field(default_factory=list)
    story_qc: dict[str, Any] = Field(default_factory=dict)


def strip_emojis_for_tts(text: str) -> str:
    """Remove emojis and stray whitespace so F5-TTS reads natural Spanish cleanly."""
    clean = _EMOJI_STRIP_RE.sub(" ", text or "")
    clean = re.sub(r"\s+", " ", clean).strip()
    return clean


def default_voice_description(gender: Literal["female", "male", "neutral"], idx: int) -> str:
    """Return a clean >=12-char fun, distinct Latin American Spanish voice prompt for Qwen3-TTS calibration."""
    female_tones = (
        "Bright lively 17-year-old Latin American Spanish teenage girl voice, playful witty comedic sass, smiling energetic delivery, crisp studio mic.",
        "Warm upbeat young adult Latin American Spanish female voice, expressive funny storytelling cadence, clean studio mic.",
        "Cheerful cheeky Latin American Spanish female voice, clear bright animated comedic timing, crisp studio mic.",
    )
    male_tones = (
        "Goofy animated 16-year-old Latin American Spanish teenage boy voice, bright lighter youthful tenor pitch, fast funny expressive timing, crisp studio mic.",
        "Unmistakably masculine 18-year-old Latin American Spanish young guy voice, warm fuller comedic baritone, funny theatrical buddy tone, crisp studio mic.",
        "Energetic witty young Latin American Spanish male voice, brisk playful comedic rhythm, crisp studio mic.",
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
    if force_format in ("image", "social_photo", "avatar_studio", "cine_video", "series_tutorial", "viral_challenge"):
        return ChatStoryIntent(enabled=False)

    explicit = force_format == "chat_story"
    strong_chat = bool(_CHAT_STORY_STRONG_RE.search(raw))
    looks_like_tutorial_presenter = bool(
        re.search(r"\b(tutorial|tiktok|tik\s+tok|presentador(?:a)?|nicho|explicando)\b", raw, re.IGNORECASE)
    )
    is_daily = bool(_DAILY_EPISODE_RE.search(raw)) and (strong_chat or not looks_like_tutorial_presenter)
    matched = strong_chat or is_daily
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

    target_s = 330 if is_daily else 65
    m_min = _MINUTES_RE.search(raw)
    m_sec = _SECONDS_RE.search(raw)
    if m_min:
        # Supports long 5–16 minute viral stories (capped safely at 16 min = 960s)
        target_s = max(30, min(960, int(m_min.group(1)) * 60))
    elif m_sec:
        target_s = max(20, min(960, int(m_sec.group(1))))

    explicit_no_music = bool(_NO_MUSIC_RE.search(raw))
    if explicit_no_music:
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
        explicit_no_music=explicit_no_music,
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
        target_cast_len = max(3, min(6, len(fillers)))
        for d in fillers:
            if d.slug not in seen_slugs and len(out) < target_cast_len:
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


_VALID_SYSTEM_EVENT_RE = re.compile(
    r"\b("
    r"añadi[oó]\s+a|agreg[oó]\s+a|elimin[oó]\s+a|sac[oó]\s+a|"
    r"sali[oó]\s+del\s+grupo|abandon[oó]\s+el\s+grupo|se\s+uni[oó]|"
    r"cambi[oó]\s+(?:el\s+nombre|la\s+foto|el\s+[ií]cono|la\s+descripci[oó]n)|"
    r"cre[oó]\s+el\s+grupo|ahora\s+es\s+admin"
    r")\b",
    re.IGNORECASE,
)

_FAKE_SYSTEM_META_RE = re.compile(
    r"\b("
    r"el\s+sistema|interrumpe|anuncia\s+una|nueva\s+fase|repetici[oó]n\s+del|"
    r"tono\s+amenazador|rompiendo\s+el\s+ritmo|la\s+m[uú]sica|el\s+ambiente|"
    r"nivel\s+de\s+tensi[oó]n|escena\s+\d|narrador"
    r")\b",
    re.IGNORECASE,
)

_NARRATOR_COMMENTARY_RE = re.compile(
    r"\b("
    r"intenta\s+razonar|pierde\s+la\s+calma|reacciona\s+con|su\s+frase\s+(?:suena|sona)|"
    r"su\s+tono\s+cambia|la\s+voz\s+de\s+[a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1]+|"
    r"su\s+voz\s+tiembla|el\s+ambiente\s+se\s+siente|la\s+m[uú]sica\s+se\s+vuelve|"
    r"revela\s+un\s+cambio|en\s+su\s+perspectiva|empieza\s+a\s+dudar|"
    r"ella\s+ya\s+no|[\u00e9e]l\s+ya\s+no|la\s+l[oó]gica\s+se\s+derrumba|"
    r"pregunta\s+incierta|confesi[oó]n\s+casi|el\s+sistema\s+interrumpe|"
    r"el\s+sistema\s+anuncia|el\s+silencio\s+se\s+vuelve|evitar\s+lo\s+sobrenatural|"
    r"la\s+pregunta\s+de\s+[a-z\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1]+|"
    r"se\s+da\s+cuenta\s+de\s+que\s+no|mira\s+con\s+temor|responde\s+con\s+nervios"
    r")\b",
    re.IGNORECASE,
)


def is_valid_whatsapp_system_event(text: str) -> bool:
    """Return True ONLY for authentic WhatsApp group notifications (never fake narrator banners or `<placeholder>` text)."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean or len(clean) > 95 or "<" in clean or ">" in clean:
        return False
    if _FAKE_SYSTEM_META_RE.search(clean):
        return False
    return bool(_VALID_SYSTEM_EVENT_RE.search(clean))


def is_narrator_commentary_line(text: str, cast_names: list[str] | tuple[str, ...] = ()) -> bool:
    """Detect 3rd-person narrator/screenplay beats mistakenly emitted as WhatsApp dialogue."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if not clean:
        return False
    if _NARRATOR_COMMENTARY_RE.search(clean):
        return True
    # Catch lines like "Cami intenta...", "Teo pierde...", "Luqui duda...", "Cami responde..."
    for name in cast_names:
        n = name.strip()
        if len(n) < 3:
            continue
        if re.match(
            rf"^{re.escape(n)}\s+(?:intenta|pierde|reacciona|responde|pregunta|habla|duda|act[uú]a|decide|empieza|comienza|trata|cambia|mira|tiembla|confiesa|acepta|niega)\b",
            clean,
            re.IGNORECASE,
        ):
            return True
    return False


def _deduplicate_episode_messages(messages: list[ChatMessageItem]) -> list[ChatMessageItem]:
    """Hard intra-episode anti-loop filter: eliminates repeated lines & short A/B/C/D cycles cleanly."""
    out: list[ChatMessageItem] = []
    seen_norm: list[str] = []
    seen_short: set[tuple[str, str]] = set()
    recent_window: list[str] = []

    for msg in messages:
        if msg.kind == "system_event":
            out.append(msg.model_copy(update={"index": len(out)}))
            continue
        norm = re.sub(r"[^a-z0-9\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1 ]+", " ", msg.text_es.lower())
        norm = re.sub(r"\s+", " ", norm).strip()
        if not norm:
            continue
        # Block exact repeat by same speaker anywhere in the episode for medium+ phrases,
        # or within the last 12 lines for very short exclamations ("¿Qué?", "Exacto")
        pair_key = (msg.speaker.lower(), norm)
        if len(norm) >= 14:
            if pair_key in seen_short:
                continue
            if any(difflib.SequenceMatcher(None, norm, prev).ratio() >= 0.74 for prev in seen_norm[-45:]):
                continue
            seen_short.add(pair_key)
            seen_norm.append(norm)
        else:
            if norm in recent_window[-10:]:
                continue
            recent_window.append(norm)

        same_prev = bool(out) and msg.kind == "message" and out[-1].kind == "message" and out[-1].speaker == msg.speaker
        pause = 0.15 if (same_prev and msg.pause_after_s >= 0.20) else msg.pause_after_s
        out.append(msg.model_copy(update={"index": len(out), "pause_after_s": pause}))
    return out


_FB_OPENING_SOFTENERS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bme\s+van\s+a\s+matar\b", re.IGNORECASE), "me van a castigar"),
    (re.compile(r"\bme\s+va\s+a\s+matar\b", re.IGNORECASE), "me va a regañar"),
    (re.compile(r"\bmatarme\b", re.IGNORECASE), "castigarme"),
    (re.compile(r"\bmaldici[oó]n\b", re.IGNORECASE), "rayos"),
    (re.compile(r"\bdiablos\b", re.IGNORECASE), "rayos"),
    (re.compile(r"\bidiotas?\b", re.IGNORECASE), "exagerados"),
    (re.compile(r"\best[uú]pid[oa]s?\b", re.IGNORECASE), "ridículos"),
    (re.compile(r"\bimb[eé]cil(?:es)?\b", re.IGNORECASE), "despistados"),
)

_SLEEPY_GOODBYE_RE = re.compile(
    r"\b(buenas\s+noches|a\s+dormir|a\s+descansar|descansen|que\s+duerman|"
    r"nos\s+vemos\s+mañana|hasta\s+mañana|infusi[oó]n\s+de\s+manzanilla|dulces\s+sueños|me\s+voy\s+a\s+dormir)\b",
    re.IGNORECASE,
)


def _clean_word_title(text: str, max_chars: int = 58) -> str:
    """Keep episode titles clean on word boundaries (never cut mid-word like '...DETRÁS DEL' or 'empañad')."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars + 1].rsplit(" ", 1)[0].rstrip(" ,.:;-–—")
    # Also strip dangling Spanish prepositions/articles at the very end ("...DETRÁS DEL" -> "...DETRÁS")
    cut = re.sub(r"\s+(?:de|del|la|el|en|por|con|un|una|que|para|a)$", "", cut, flags=re.IGNORECASE).strip()
    return cut if len(cut) >= 10 else clean[:max_chars].rstrip()


def _soften_opening_for_fb_safety(messages: list[ChatMessageItem], *, opening_window: int = 14) -> list[ChatMessageItem]:
    """Keep the first ~30 seconds (Facebook advertiser-suitability scan window) free of harsh triggers."""
    out: list[ChatMessageItem] = []
    spoken_seen = 0
    for msg in messages:
        if msg.kind == "system_event" or spoken_seen >= opening_window:
            out.append(msg)
            continue
        spoken_seen += 1
        txt = msg.text_es
        for pat, repl in _FB_OPENING_SOFTENERS:
            txt = pat.sub(repl, txt)
        if txt != msg.text_es:
            out.append(msg.model_copy(update={"text_es": txt, "spoken_es": strip_emojis_for_tts(txt) or txt}))
        else:
            out.append(msg)
    return out


def _trim_trailing_goodbye_bloat(messages: list[ChatMessageItem]) -> list[ChatMessageItem]:
    """Keep endings punchy for high Facebook retention: trim excessive 'buenas noches / descansen' drag (>3 tail lines)."""
    if len(messages) < 16:
        return messages
    # Inspect the last 10 messages; if >= 4 sleepy goodbye filler lines pile up at the very end, keep max 2!
    tail_start = max(0, len(messages) - 10)
    tail = messages[tail_start:]
    goodbye_idxs = [i for i, m in enumerate(tail) if m.kind != "system_event" and _SLEEPY_GOODBYE_RE.search(m.text_es)]
    if len(goodbye_idxs) < 4:
        return messages
    drop_set = set(goodbye_idxs[2:])  # Keep the first 2 natural closing lines + any system_event exit!
    trimmed = [*messages[:tail_start], *(m for i, m in enumerate(tail) if i not in drop_set)]
    return [m.model_copy(update={"index": k}) for k, m in enumerate(trimmed)]


def _build_family_and_distance_rules(
    characters: list[ChatCharacterSpec],
    protagonist_name: str = "",
) -> str:
    """Build strict spatial-distance (WhatsApp common sense) and family-ownership rules for prompts."""
    core_names = [c.name for c in characters[:3]]
    core_csv = ", ".join(core_names) if core_names else "Cami, Teo, Luqui"
    lines = [
        (
            f"DISTANCIA REAL DE WHATSAPP (OBLIGATORIO): {core_csv} viven en CASAS SEPARADAS con sus propios padres; "
            "NUNCA están en la misma habitación ni sentados al lado usando el celular (no tendría lógica). "
            "Siempre chatean a distancia: el protagonista escribe desde donde le ocurre la situación (su trabajo de medio tiempo, la parada del bus, el parque, el colegio, la calle o su casa), "
            "mientras los otros dos responden a distancia desde sus casas o camino a ayudar. "
            "Solo si un padre/familiar está en la misma casa que su hijo, chatean por estar en cuartos o pisos separados sin hacer ruido."
        )
    ]
    for guest in characters[3:]:
        g_name = guest.name
        g_low = g_name.lower()
        owner = _infer_guest_adder(g_name, core_names, protagonist_name)
        others = [c for c in core_names if c.lower() != owner.lower()]
        others_csv = " y ".join(others) if others else "los demás amigos"
        if "papá de" in g_low or "papa de" in g_low:
            lines.append(
                f"PARENTESCO ESTRICTO: {g_name} (Señor Roberto) es ÚNICAMENTE el papá de {owner} (NO es papá de {others_csv}). "
                f"SOLO {owner} le dice 'papá' o 'mi papá' (NUNCA digas 'el papá de {owner}' cuando habla {owner}). "
                f"{others_csv} SIEMPRE le dicen 'Señor Roberto' o 'tu papá' (JAMÁS le digan 'papá' ni 'mi papá')."
            )
        elif "mamá de" in g_low or "mama de" in g_low:
            lines.append(
                f"PARENTESCO ESTRICTO: {g_name} (Señora Elena) es ÚNICAMENTE la mamá de {owner} (NO es mamá de {others_csv}). "
                f"SOLO {owner} le dice 'mamá' o 'mi mamá' (NUNCA digas 'la mamá de {owner}' cuando habla {owner}). "
                f"{others_csv} SIEMPRE le dicen 'Señora Elena' o 'tu mamá' (JAMÁS le digan 'mamá' ni 'mi mamá')."
            )
        else:
            lines.append(
                f"PARENTESCO ESTRICTO: {g_name} es pariente o conocido cercano de {owner} (NO de todos por igual). "
                f"{others_csv} siempre lo llaman directamente por su nombre ('{g_name}') y de forma natural (NUNCA uses la frase robótica 'tu familiar')."
            )
    return "\n".join(lines) + "\n"


def _fix_family_ownership_slips(
    messages: list[ChatMessageItem],
    characters: list[ChatCharacterSpec],
) -> list[ChatMessageItem]:
    """Deterministically clean obvious parent-reference slips (e.g. Teo saying 'el papá de Teo' -> 'mi papá')."""
    if len(characters) <= 3 or not messages:
        return messages
    core_names = [c.name for c in characters[:3]]
    guest_ownership: list[tuple[str, str, str]] = []  # (guest_name, owner_name, polite_title)
    for g in characters[3:]:
        g_low = g.name.lower()
        owner = _infer_guest_adder(g.name, core_names, core_names[0] if core_names else "")
        if "papá de" in g_low or "papa de" in g_low:
            guest_ownership.append((g.name, owner, "Señor Roberto"))
        elif "mamá de" in g_low or "mama de" in g_low:
            guest_ownership.append((g.name, owner, "Señora Elena"))

    if not guest_ownership:
        return messages

    out: list[ChatMessageItem] = []
    for msg in messages:
        if msg.kind == "system_event":
            out.append(msg)
            continue
        txt = msg.text_es
        spk_low = msg.speaker.strip().lower()
        for g_name, owner, _polite in guest_ownership:
            if spk_low == owner.lower():
                # Owner must NEVER refer to their own parent in 3rd person ("al papá de Teo" -> "a mi papá")
                g_esc = re.escape(g_name)
                txt = re.sub(rf"\b(?:al|el)\s+{g_esc}\b", lambda m: "a mi papá" if m.group(0).lower().startswith("al") else "mi papá", txt, flags=re.IGNORECASE)
                txt = re.sub(rf"\b(?:a\s+la|la)\s+{g_esc}\b", lambda m: "a mi mamá" if m.group(0).lower().startswith("a ") else "mi mamá", txt, flags=re.IGNORECASE)
                # Direct vocative by owner ("Papá de Teo, ¿estás ahí?" -> "Papá, ¿estás ahí?")
                short_rel = "Papá" if "pap" in g_name.lower() else "Mamá"
                txt = re.sub(rf"\b{g_esc}\b", short_rel, txt, flags=re.IGNORECASE)
        if txt != msg.text_es:
            out.append(msg.model_copy(update={"text_es": txt, "spoken_es": strip_emojis_for_tts(txt) or txt}))
        else:
            out.append(msg)
    return out


def _infer_guest_adder(guest_name: str, core_names: list[str], protagonist_name: str) -> str:
    """Choose the common-sense friend who adds a family/neighbor guest (e.g. 'Papá de Teo' -> 'Teo')."""
    g_low = guest_name.lower()
    for core in core_names:
        c_low = core.strip().lower()
        if c_low and re.search(rf"\bde\s+{re.escape(c_low)}\b", g_low):
            return core
    if protagonist_name and any(c.lower() == protagonist_name.lower() for c in core_names):
        return protagonist_name
    return core_names[0] if core_names else "Cami"


def _enforce_guest_entrance_and_exit(
    messages: list[ChatMessageItem],
    characters: list[ChatCharacterSpec],
    *,
    protagonist_name: str = "",
) -> list[ChatMessageItem]:
    """Guarantee every recurring family/neighbor guest (characters[3:]) enters ONCE with a clear spoken
    announcement + 'X añadió a Y' system event BEFORE speaking and exits ONCE with 'Y salió del grupo'
    or 'X eliminó a Y' AFTER finishing (strictly deduplicating any mid-story re-additions!).
    """
    if len(characters) <= 3 or not messages:
        return messages
    core_names = [c.name for c in characters[:3]]
    guest_chars = characters[3:]
    msgs = list(messages)

    entry_kws = ("añadió", "anadio", "agregó", "agrego", "se unió", "se unio")
    exit_kws = ("salió", "salio", "eliminó", "elimino", "sacó", "saco", "abandonó", "abandono")

    # 1) Strip duplicate mid-episode entry/exit pills for the SAME guest (even if trailing punctuation differed!)
    seen_entry_guests: set[str] = set()
    seen_exit_guests: set[str] = set()
    dedup_msgs: list[ChatMessageItem] = []
    for m in msgs:
        if m.kind == "system_event":
            clean_ev = m.text_es.strip(" -–—:.,•*")
            ev_low = clean_ev.lower()
            matched_guest = next((g.name.lower() for g in guest_chars if g.name.lower() in ev_low), "")
            if matched_guest:
                if any(k in ev_low for k in entry_kws):
                    if matched_guest in seen_entry_guests:
                        continue
                    seen_entry_guests.add(matched_guest)
                elif any(k in ev_low for k in exit_kws):
                    if matched_guest in seen_exit_guests:
                        continue
                    seen_exit_guests.add(matched_guest)
            dedup_msgs.append(m.model_copy(update={"text_es": clean_ev, "pause_after_s": max(m.pause_after_s, 1.8)}))
        else:
            dedup_msgs.append(m)
    msgs = dedup_msgs

    for guest in guest_chars:
        g_name = guest.name
        g_low = g_name.lower()
        spoken_positions = [
            i for i, m in enumerate(msgs) if m.kind != "system_event" and m.speaker.lower() == g_low
        ]
        if not spoken_positions:
            continue

        adder = _infer_guest_adder(g_name, core_names, protagonist_name)
        first_pos = spoken_positions[0]

        # 2) Ensure entrance pill BEFORE guest's first spoken line
        entry_indices = [
            i
            for i, m in enumerate(msgs[: first_pos + 1])
            if m.kind == "system_event" and g_low in m.text_es.lower() and any(k in m.text_es.lower() for k in entry_kws)
        ]
        if not entry_indices:
            ref_msg = msgs[first_pos]
            entry_item = ChatMessageItem(
                index=0,
                kind="system_event",
                speaker="",
                text_es=f"{adder} añadió a {g_name}",
                spoken_es="",
                timestamp_label=ref_msg.timestamp_label,
                pause_after_s=2.0,
                block_label=ref_msg.block_label,
            )
            msgs.insert(first_pos, entry_item)
            entry_pos = first_pos
        else:
            entry_pos = entry_indices[0]

        # Ensure a clear spoken announcement right BEFORE the entrance pill if none of the prior 3 lines mentions adding them
        prior_window = msgs[max(0, entry_pos - 3) : entry_pos]
        g_first_tok = g_name.split()[0].lower()
        announced = any(
            m.kind != "system_event"
            and any(k in m.text_es.lower() for k in ("añad", "agreg", "meter", "meto", "entrar", "invit", g_low, g_first_tok))
            and any(k in m.text_es.lower() for k in ("grupo", "añad", "agreg", "meter", "meto", "entrar", "ayud"))
            for m in prior_window
        )
        if not announced and entry_pos > 0:
            ref_ev = msgs[entry_pos]
            if "papá de" in g_low or "papa de" in g_low:
                rel_phrase = "mi papá"
            elif "mamá de" in g_low or "mama de" in g_low:
                rel_phrase = "mi mamá"
            elif g_low.startswith(("tío ", "tio ", "tía ", "tia ", "abuela ", "abuelo ", "hermana ", "hermano ", "primo ", "prima ")):
                rel_phrase = f"mi {g_name[0].lower()}{g_name[1:]}"
            else:
                rel_phrase = g_name
            announce_txt = f"Esperen, voy a meter a {rel_phrase} al grupo para que nos ayude"
            msgs.insert(
                entry_pos,
                ChatMessageItem(
                    index=0,
                    kind="message",
                    speaker=adder,
                    text_es=announce_txt,
                    spoken_es=announce_txt,
                    timestamp_label=ref_ev.timestamp_label,
                    pause_after_s=0.35,
                    block_label=ref_ev.block_label,
                ),
            )

        # Recompute guest's last spoken index after possible insertions
        spoken_positions = [
            i for i, m in enumerate(msgs) if m.kind != "system_event" and m.speaker.lower() == g_low
        ]
        last_pos = spoken_positions[-1]
        # 3) Ensure exit pill AFTER guest's last spoken line (remove any premature exit that occurred BEFORE last_pos!)
        msgs = [
            m
            for idx_m, m in enumerate(msgs)
            if not (
                idx_m < last_pos
                and m.kind == "system_event"
                and g_low in m.text_es.lower()
                and any(k in m.text_es.lower() for k in exit_kws)
            )
        ]
        spoken_positions = [
            i for i, m in enumerate(msgs) if m.kind != "system_event" and m.speaker.lower() == g_low
        ]
        last_pos = spoken_positions[-1]
        has_exit = any(
            m.kind == "system_event"
            and g_low in m.text_es.lower()
            and any(k in m.text_es.lower() for k in exit_kws)
            for m in msgs[last_pos:]
        )
        if not has_exit:
            ref_last = msgs[last_pos]
            exit_item = ChatMessageItem(
                index=0,
                kind="system_event",
                speaker="",
                text_es=f"{g_name} salió del grupo",
                spoken_es="",
                timestamp_label=ref_last.timestamp_label,
                pause_after_s=2.0,
                block_label=ref_last.block_label,
            )
            msgs.insert(last_pos + 1, exit_item)

    return [m.model_copy(update={"index": idx}) for idx, m in enumerate(msgs)]


def _build_deterministic_scene_skeleton(
    *,
    num_scenes: int,
    protagonist_name: str,
    phenomenon: str,
    location: str,
    supporting_names: list[str],
    ending_archetype: str = "comedia_cotidiana",
) -> tuple[list[str], str, list[dict[str, Any]]]:
    """Fallback logical scene blueprint when Stage A JSON fails, supporting open-world teen life & 4 ending archetypes."""
    loc_clean = location or "el barrio al anochecer"
    phen_clean = phenomenon or "un encuentro misterioso al caer la noche"
    guest_str = ", ".join(supporting_names) if supporting_names else ""
    ending_sol_map = {
        "comedia_cotidiana": "Todo tenía una causa cotidiana totalmente inofensiva y chistosa (un vecino despistado, mascota o confusión graciosa).",
        "misterio_abierto": "El protagonista vuelve a casa sano y salvo, pero al revisar el último detalle descubren que nadie en el lugar conoce a esa persona y nunca pueden confirmar si fue real.",
        "inocente_sin_darse_cuenta": f"{protagonist_name} sale sano y salvo sin haberse dado cuenta del susto, mientras sus amigos quedan helados atando los cabos reales desde el chat.",
        "susto_con_salida": "Logran salir del lugar sanos y salvos con ayuda mutua e ingenio, dejando el misterio atrás entre nervios y risas.",
    }
    sol = ending_sol_map.get(ending_archetype, ending_sol_map["comedia_cotidiana"])
    facts = [
        f"Los 3 amigos chatean a distancia: {protagonist_name} está en {loc_clean}, mientras los otros dos le responden desde sus casas.",
        f"Situación concreta de hoy: {phen_clean}.",
        "Mantienen reglas reales de adolescentes que viven con sus padres (avisar dónde están, hora de llegada, batería del celular).",
        (
            f"{guest_str} NO está en el grupo al inicio; entra cuando uno anuncia que lo va a meter y sale o lo sacan antes del cierre."
            if guest_str
            else "Los tres amigos se apoyan en tiempo real por WhatsApp a distancia."
        ),
        f"Desenlace planeado ({ending_archetype}): {sol}",
    ]
    templates = [
        ("0:00-0:45 Gancho", f"{protagonist_name} cuenta en ráfagas cortas algo rarísimo que acaba de pasar en {loc_clean}", "Los amigos se burlan pensando que exagera", "Aparece el primer detalle concreto que no encaja"),
        ("0:45-2:30 Negación/Comedia", "Los amigos hacen preguntas lógicas para buscar explicación normal", "Broma cotidiana adolescente sobre el horario o los padres", f"Deciden pedir ayuda{(' y anuncian que meten a ' + guest_str + ' al grupo') if guest_str else ''}"),
        ("2:30-5:00 Escalada/Prueba", "Ocurre un segundo dato inesperado que contradice la explicación fácil", "Humor seco para bajar los nervios", "Confirmación de un detalle inquietante en el lugar"),
        ("5:00-8:00 Caos/Clímax", "Idean un plan rápido e ingenioso para comprobar qué pasa o salir de ahí", "Idea ocurrente pero útil en medio del apuro", "Momento clave del descubrimiento"),
        ("8:00-10:00 Cierre en alto", f"Resolución según arquetipo ({ending_archetype}): {sol}", "Remate breve e inolvidable entre amigos", f"{(guest_str + ' sale o es sacado del grupo; ') if guest_str else ''}cierre ágil en alto"),
    ]
    scenes: list[dict[str, Any]] = []
    for i in range(num_scenes):
        t_idx = min(len(templates) - 1, (i * len(templates)) // max(1, num_scenes))
        blk, obj, joke, clue = templates[t_idx]
        scenes.append({"num": i + 1, "bloque": blk, "objetivo": obj, "chiste_clave": joke, "dato_nuevo": clue})
    return facts, sol, scenes


def _split_long_bubbles_to_microbursts(messages: list[ChatMessageItem]) -> list[ChatMessageItem]:
    """Split verbose multi-sentence chat bubbles (>=11 words) into crisp 2–9 word WhatsApp micro-bursts.

    Gives local 8B models the exact stacked burst rhythm of viral WhatsApp stories (`0.15s` same-speaker gap)
    and dramatically improves F5-TTS Spanish articulation on short phrases.
    """
    out: list[ChatMessageItem] = []
    for msg in messages:
        if msg.kind != "message" or len(msg.text_es.split()) < 11:
            same = bool(out) and msg.kind == "message" and out[-1].kind == "message" and out[-1].speaker == msg.speaker
            pause = 0.15 if (same and msg.pause_after_s >= 0.20) else msg.pause_after_s
            out.append(msg.model_copy(update={"index": len(out), "pause_after_s": pause}))
            continue
        # Split cleanly on sentence punctuation (`. `, `? `, `! `, `... `, ` — `) keeping punctuation attached
        parts = [p.strip() for p in re.split(r"(?<=[.!?…])\s+|\s+—\s+", msg.text_es) if p.strip()]
        merged: list[str] = []
        for p in parts:
            if merged and len(p.split()) <= 2 and len(merged[-1].split()) <= 6:
                merged[-1] = f"{merged[-1]} {p}"
            else:
                merged.append(p)
        if len(merged) <= 1:
            same = bool(out) and out[-1].kind == "message" and out[-1].speaker == msg.speaker
            pause = 0.15 if (same and msg.pause_after_s >= 0.20) else msg.pause_after_s
            out.append(msg.model_copy(update={"index": len(out), "pause_after_s": pause}))
            continue
        for pi, seg in enumerate(merged[:3]):
            clean_spoken = strip_emojis_for_tts(seg) or seg
            is_last_seg = pi == min(len(merged), 3) - 1
            out.append(
                msg.model_copy(
                    update={
                        "index": len(out),
                        "text_es": seg[:160],
                        "spoken_es": clean_spoken[:180],
                        "pause_after_s": msg.pause_after_s if is_last_seg else 0.15,
                        "reaction_emoji": msg.reaction_emoji if is_last_seg else "",
                    }
                )
            )
    return out


def _normalize_messages(
    raw_msgs: list[dict[str, Any]],
    characters: list[ChatCharacterSpec],
    *,
    start_index: int = 0,
    start_clock: str = "20:00",
    allow_photos: bool = True,
    max_photos_remaining: int = 3,
    max_system_events_remaining: int = 2,
    genre: ChatStoryGenre = "suspense",
) -> list[ChatMessageItem]:
    char_by_low = {c.name.lower(): c.name for c in characters}
    char_by_slug = {c.slug: c.name for c in characters}
    default_speakers = [c.name for c in characters]
    out: list[ChatMessageItem] = []
    photos_used = 0
    system_events_used = 0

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
        raw_kind = str(rm.get("kind") or rm.get("k") or "message").strip().lower()
        if raw_kind in ("system_event", "system", "event", "e", "s"):
            kind: Literal["message", "system_event", "photo", "voice_note"] = "system_event"
        elif raw_kind in ("photo", "image", "foto", "f", "p") and allow_photos and photos_used < max_photos_remaining:
            kind = "photo"
        elif raw_kind in ("voice_note", "audio", "nota_de_voz", "voice", "a", "v"):
            kind = "voice_note"
        else:
            kind = "message"

        text_es = re.sub(r"\s+", " ", str(rm.get("text_es") or rm.get("t") or rm.get("text") or "").strip())
        # Strip stage-direction brackets/asterisks like '[Risa nerviosa]', '*(sonido)*', '*manda audio' so TTS NEVER reads stage notes aloud!
        text_no_brackets = re.sub(r"\[[^\]]{2,70}\]", " ", text_es)
        text_no_brackets = re.sub(r"\*?\([^)]{3,70}\)\*?", " ", text_no_brackets)
        text_no_brackets = re.sub(r"\*[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ,._-]{2,48}\*?", " ", text_no_brackets)
        text_no_brackets = re.sub(r"\s+", " ", text_no_brackets).strip(" ,.-:*")
        if kind != "system_event":
            if text_no_brackets:
                text_es = text_no_brackets
            else:
                # Entire line was a bracketed sound effect like '[Sonido de escritura]' -> skip it cleanly!
                continue
        else:
            text_es = text_es.strip(" -–—:.,•*")
        if kind == "photo" and not text_es:
            text_es = "Miren lo que acabo de fotografiar 😱" if genre in ("horror", "suspense") else "Miren esta foto 😂"
        if kind == "voice_note" and not text_es:
            text_es = "Chicos, escuchen esto en voz baja, no puedo hablar fuerte."
        if not text_es:
            continue
        text_es = text_es[:180]
        raw_spk = str(rm.get("speaker") or rm.get("s") or "").strip()
        raw_block = re.sub(r"\s+", " ", str(rm.get("block_label") or rm.get("b") or "").strip())[:48]
        raw_react = str(rm.get("reaction_emoji") or rm.get("r") or "").strip()[:4]
        photo_prompt = ""
        if kind == "system_event":
            # ONLY allow real WhatsApp group membership/admin pills (never fake "[SISTEMA] El sistema interrumpe...")
            if system_events_used >= max_system_events_remaining or not is_valid_whatsapp_system_event(text_es):
                continue
            system_events_used += 1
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
            same_as_prev = (
                bool(out)
                and kind == "message"
                and out[-1].kind == "message"
                and out[-1].speaker == speaker
            )
            default_pause = (
                0.48
                if kind == "photo"
                else (0.36 if kind == "voice_note" else (0.15 if same_as_prev else 0.25))
            )
            try:
                pause_s = max(0.12, min(1.25, float(raw_pause))) if raw_pause is not None else default_pause
            except (TypeError, ValueError):
                pause_s = default_pause
            if kind == "photo":
                cand_pp = str(rm.get("photo_prompt_en") or rm.get("p") or "").strip()[:240]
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


def _parse_plain_script_lines(raw_text: str) -> list[dict[str, Any]]:
    """Foolproof failover parser for plain-text chat scripts (`Cami: ...`, multi-line `Cami:\n...`, `[AUDIO] Teo: ...`, `[FOTO: ...]`)."""
    items: list[dict[str, Any]] = []
    pending_speaker = ""
    last_speaker = ""
    for raw_ln in (raw_text or "").splitlines():
        ln = raw_ln.strip().lstrip("-*•0123456789.) ").strip()
        if not ln or ln.startswith(("—", "---", "**TÍTULO", "**TITULO", "TÍTULO:", "TITULO:", "FIN")):
            continue
        m_sys = re.match(r"^\[(?:SISTEMA|EVENTO)\]\s*(.+)$", ln, re.IGNORECASE)
        if m_sys:
            items.append({"k": "e", "t": m_sys.group(1).strip()})
            pending_speaker = ""
            continue
        m_aud = re.match(r"^\[AUDIO\]\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 _-]{2,24})\s*:\s*(.+)$", ln, re.IGNORECASE)
        if m_aud:
            spk = m_aud.group(1).strip()
            items.append({"k": "a", "s": spk, "t": m_aud.group(2).strip()})
            last_speaker = spk
            pending_speaker = ""
            continue
        m_pho = re.match(
            r"^\[FOTO\s*:\s*([^\]]+)\]\s*([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 _-]{2,24})\s*:\s*(.+)$",
            ln,
            re.IGNORECASE,
        )
        if m_pho:
            spk = m_pho.group(2).strip()
            items.append(
                {
                    "k": "f",
                    "p": m_pho.group(1).strip(),
                    "s": spk,
                    "t": m_pho.group(3).strip(),
                }
            )
            last_speaker = spk
            pending_speaker = ""
            continue
        m_pho_only = re.match(r"^\[FOTO\s*:\s*([^\]]+)\]\s*$", ln, re.IGNORECASE)
        if m_pho_only:
            items.append(
                {
                    "k": "f",
                    "p": m_pho_only.group(1).strip(),
                    "s": pending_speaker or last_speaker,
                    "t": "Miren esta foto que acabo de tomar 😱",
                }
            )
            pending_speaker = ""
            continue
        m_spk_only = re.match(r"^\*{0,2}([A-Za-zÁÉÍÓÚÜÑáéíóúüñ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ ]{1,24})\*{0,2}\s*:\s*$", ln)
        if m_spk_only:
            cand = re.sub(r"\s+", " ", m_spk_only.group(1)).strip()
            if len(cand.split()) <= 3 and cand.lower() not in ("titulo", "título", "escena", "todos", "sistema", "fin"):
                pending_speaker = cand
            else:
                pending_speaker = ""
            continue
        m_msg = re.match(r"^\*{0,2}([A-Za-zÁÉÍÓÚÜÑáéíóúüñ][A-Za-zÁÉÍÓÚÜÑáéíóúüñ ]{1,24})\*{0,2}\s*:\s*(.+)$", ln)
        if m_msg:
            spk = re.sub(r"\s+", " ", m_msg.group(1)).strip()
            if len(spk.split()) <= 3 and spk.lower() not in ("titulo", "título", "escena", "todos", "sistema"):
                items.append({"k": "m", "s": spk, "t": m_msg.group(2).strip()})
                last_speaker = spk
            pending_speaker = ""
            continue
        if pending_speaker and len(ln) >= 4:
            items.append({"k": "m", "s": pending_speaker, "t": ln})
            last_speaker = pending_speaker
            pending_speaker = ""
    return items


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
            {"kind": "message", "speaker": s_skeptic, "block_label": "5:00-8:00 Caos/Clímax", "text_es": "Tranquilo, ya voy saliendo a tu cuadra con mi hermano para ayudarte a revisar 😅"},
            {"kind": "message", "speaker": prot, "block_label": "8:00-10:00 Cierre en alto", "text_es": "Falsa alarma chicos, prendí la luz y era mi papá comiendo pastel escondido junto al gato 😂", "spoken_es": "Falsa alarma chicos, prendí la luz y era mi papá comiendo pastel escondido junto al gato.", "reaction_emoji": "😂"},
            {"kind": "message", "speaker": s_super, "block_label": "8:00-10:00 Cierre en alto", "text_es": "Me hiciste tirar sal por toda la casa para nada, mañana invitas el desayuno en el recreo 😂"},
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
            reasoning_es="Guión diario 5 bloques de terror suave y comedia entre amigos con solución graciosa.",
            is_daily_episode=True,
            rol_padres_es="Los padres duermen cerca y el susto nocturno termina resuelto de forma graciosa y segura.",
            estado_grupo_es=(
                f"Entró y salió {guest_name}; al final todo se resolvió con risas y sin peligro."
                if rotation.include_guest
                else "El susto se resolvió con una explicación graciosa y todos terminaron riéndose en el grupo."
            ),
            invitado_quien=guest_name if rotation.include_guest else "",
            gancho_resumen_es=f"{prot} se asusta por {rotation.fenomeno.lower()} en {rotation.ubicacion_casa.lower()}, pero todo se resuelve bien.",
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
    prior_dialogue_lines: list[str] | None = None,
) -> ChatStoryPlan:
    """Plan a punchy viral Spanish WhatsApp group chat story (1 to 16 min via multi-act chaining).

    - When `showrunner` + `rotation` are provided, enforces the Daily Series Showrunner contract:
      5 timestamped blocks, anti-repetition locks, parent-house rules, optional rotating guest,
      `voice_note` (`[AUDIO: ...]`) + `photo` bubbles, and screen-vs-TTS phonetic separation.
    """
    clean_prompt = strip_production_directives_for_script(user_prompt) or user_prompt.strip()

    # ── 2-Stage Professional Episode Engine for 2–16 min stories (Blueprint + Scene-by-Scene Micro-Bursts!) ──
    start_clock_base = "02:07" if intent.genre in ("horror", "suspense", "mystery") else "20:00"
    use_two_stage = intent.target_duration_s >= 120
    # Calibrated for real spoken micro-burst timing (~2.45s/bubble after splitting):
    # - Optimal Facebook 5–6 min (330s) -> 5 scenes x 14 base lines -> ~125–145 bubbles (~5:00–6:15 min!)
    # - Longer 8–12 min explicit requests -> scales smoothly up to 8 scenes x 18 lines.
    num_scenes = (
        5
        if (use_two_stage and 240 <= intent.target_duration_s <= 400)
        else (max(3, min(8, round(intent.target_duration_s / 68.0))) if use_two_stage else 1)
    )
    msgs_per_scene = (
        14
        if (use_two_stage and intent.target_duration_s <= 400)
        else (18 if use_two_stage else max(12, min(18, round(intent.target_duration_s / 3.4))))
    )

    # Keep single clean act for short < 2 min videos; multi-act fallback if a 2+ min stubbed LLM returns legacy `"messages"`
    num_acts = max(2, min(6, round(intent.target_duration_s / 70.0))) if use_two_stage else 1
    msgs_per_act = max(12, min(20, round(intent.target_duration_s / 3.5))) if not use_two_stage else 16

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
            f"- Parte {ep.episode_number} ({ep.episode_title}): {ep.topic_summary_es or '; '.join(ep.covered_points[:2])}"
            for ep in prior_episodes[-2:]
        )
        continuity_block = (
            f"PART {part_num} OF '{prior_episodes[0].series_title}'. Pick up right after:\n{prev_lines}\n"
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

    gender_es = {"female": "chica/mujer (ella)", "male": "chico/hombre (él)", "neutral": "neutral"}
    cast_lines = "\n".join(
        f"- {c.name} [{gender_es[c.gender]}]: {c.personality_es[:140] or 'miembro del grupo'}"
        for c in seed_cast
    )
    cast_names_csv = ", ".join(c.name for c in seed_cast)
    supporting_names = [c.name for c in seed_cast[3:]]

    showrunner_block = ""
    ending_archetype = "comedia_cotidiana"
    ending_archetype_desc = (
        "Comedia cotidiana: la tensión sube de verdad pero termina en una explicación 100% realista y graciosísima."
    )
    if showrunner is not None and rotation is not None:
        ending_archetype = rotation.ending_archetype or "comedia_cotidiana"
        ending_archetype_desc = rotation.ending_archetype_desc_es or ending_archetype_desc
        if supporting_names:
            first_sup = supporting_names[0]
            first_adder = _infer_guest_adder(first_sup, [c.name for c in seed_cast[:3]], rotation.protagonista_name)
            guest_line = (
                f"Personajes secundarios hablantes HOY: {', '.join(supporting_names)}. "
                f"SENTIDO COMÚN OBLIGATORIO: {', '.join(supporting_names)} NO están en el grupo al principio — "
                f"primero {first_adder} avisa explícitamente en un mensaje normal ('Esperen, voy a meter a {first_sup} al grupo para que nos ayude'), "
                f"enseguida entra con la línea exacta `[SISTEMA] {first_adder} añadió a {first_sup}` (UNA SOLA VEZ en todo el guion), "
                f"participa con su rol real, y antes del cierre {first_adder} avisa que lo saca o {first_sup} se despide y sale con `[SISTEMA] {first_sup} salió del grupo` o `[SISTEMA] {first_adder} eliminó a {first_sup}`. "
                f"Pon '{', '.join(supporting_names)}' en `invitado_quien`."
            )
        elif rotation.include_guest:
            guest_line = (
                f"Invitado opcional hoy: {rotation.guest_type} (si entra al grupo anuncia antes de agregarlo, usa `kind\":\"system_event\"` solo con 'X añadió a Y' y luego 'Y salió del grupo' o 'X eliminó a Y', y pon su nombre en `invitado_quien`)."
            )
        else:
            guest_line = 'NO hay invitado hoy (`invitado_quien`: ""). NO uses ningún mensaje `system_event`.'
        showrunner_block = (
            f"SERIE: '{showrunner.title}' (Ep #{rotation.episodio_num} · mundo abierto adolescente: 3 amigos estudiantes que viven con sus padres y también trabajan medio tiempo, van al colegio, salen por el barrio, etc.).\n"
            f"PROTAGONISTA DE HOY: {rotation.protagonista_name} (cuenta su situación EN PRIMERA PERSONA).\n"
            f"SITUACIÓN Y ESCENARIO DE HOY: {rotation.fenomeno} · Lugar: {rotation.ubicacion_casa}.\n"
            f"TIPO DE DESENLACE OBLIGATORIO HOY ({ending_archetype}): {ending_archetype_desc} (NUNCA violencia, sangre ni daño físico; todos terminan sanos y salvos).\n"
            f"{guest_line}\n"
            "Dinámica viral: ráfagas cortas de 2–4 burbujas seguidas (2–8 palabras por burbuja), detalles realistas de vida adolescente, humor natural y apoyo real entre amigos.\n"
        )

    photo_rule = (
        'Opcional: incluye como máximo 1 foto (`kind:"photo"`) SOLO si aporta una pista clave (`photo_prompt_en` en inglés de rincón/objeto vacío SIN personas ni texto); si no hace falta, usa puro diálogo ágil.'
        if intent.wants_photos
        else 'NO uses fotos (`kind:"photo"`).'
    )

    c0_name = rotation.protagonista_name if (showrunner is not None and rotation is not None) else seed_cast[0].name
    other_names = [c.name for c in seed_cast if c.name != c0_name]
    c1_name = other_names[0] if other_names else seed_cast[-1].name
    c2_name = other_names[1] if len(other_names) >= 2 else c1_name
    family_distance_rules = _build_family_and_distance_rules(seed_cast, protagonist_name=c0_name)
    daily_keys = (
        '"rol_padres_es":"...", "estado_grupo_es":"...", "invitado_quien":"", "gancho_resumen_es":"...", '
        if (showrunner is not None and rotation is not None)
        else ""
    )
    chars_key = (
        ""
        if using_recurring
        else '"characters":[{"name":"...","side":"left"|"right","gender":"female"|"male","avatar_prompt_en":"..."}], '
    )

    data1: dict[str, Any] | None = None
    hechos_fijos: list[str] = []
    scene_outline: list[dict[str, Any]] = []
    two_stage_messages: list[ChatMessageItem] = []

    # ── STAGE A + B: 2-Stage Blueprint + Scene-by-Scene Plain-Text Micro-Burst Writer (for 2–16 min episodes!) ──
    if use_two_stage:
        blocks_guide = ", ".join(f"{ts} {lbl}" for ts, lbl in FIVE_BLOCK_TIMESTAMPS)
        sys_blueprint = (
            f"Eres el showrunner de una serie viral de historias de WhatsApp en español latino (género: {intent.genre}, vida adolescente de mundo abierto con misterio suave y comedia natural).\n"
            f"Planifica la HOJA MAESTRA LÓGICA de un episodio completo de {num_scenes} escenas (~{round(intent.target_duration_s / 60.0)} min).\n"
            f"{continuity_block}{showrunner_block}{family_distance_rules}"
            f"ELENCO DEL EPISODIO (usa TODOS estos personajes con su personalidad exacta):\n{cast_lines}\n"
            "REGLAS DE LÓGICA INQUEBRANTABLE:\n"
            "1. Define 5 `hechos_fijos` físicos concretos, cotidianos e inmutables (dónde está exactamente cada personaje, hora del día, qué está haciendo y detalles del lugar) para que el episodio NUNCA se contradiga.\n"
            f"2. Diseña un `desenlace_final` que respete EXACTAMENTE el arquetipo de hoy ({ending_archetype}: {ending_archetype_desc}) y conecte TODAS las pistas sin violencia ni daño.\n"
            f"3. Divide la trama en exactamente {num_scenes} escenas consecutivas cubriendo los bloques ({blocks_guide}), donde cada escena aporta 1 pista o giro nuevo + 1 toque de humor adolescente realista.\n"
            "Devuelve SOLO JSON válido:\n"
            f'{{{chars_key}"story_title_es":"...","group_name_es":"...","hook_quote_es":"...",{daily_keys}'
            '"hechos_fijos":["hecho 1","hecho 2","hecho 3","hecho 4","hecho 5"],'
            '"desenlace_final":"...",'
            '"escenas":[{"num":1,"bloque":"0:00-0:45 Gancho","objetivo":"...","chiste_clave":"...","dato_nuevo":"..."}]}'
        )
        bp_data: dict[str, Any] | None = None
        try:
            res_bp = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=sys_blueprint),
                    ChatMessageInput(role="user", content=clean_prompt),
                ],
                temperature=0.45,
                max_tokens=1600,
                json_mode=True,
            )
            bp_data = _extract_json_object(res_bp.content)
        except Exception:  # noqa: BLE001 - safe fallback to standard path below
            bp_data = None

        # Back-compat: if a mocked test LLM returned `"messages"` directly instead of `"escenas"`, honor it immediately!
        if bp_data and isinstance(bp_data.get("messages"), list) and bp_data["messages"] and not bp_data.get("escenas"):
            data1 = bp_data
        else:
            # ALWAYS run Stage B Scene-by-Scene for 2+ min videos (even if Stage A JSON failed, build deterministic skeleton!)
            if bp_data and isinstance(bp_data.get("escenas"), list) and bp_data["escenas"]:
                data1 = bp_data
                hechos_fijos = [str(x).strip()[:160] for x in (bp_data.get("hechos_fijos") or []) if str(x).strip()][:6]
                solucion_final = str(
                    bp_data.get("desenlace_final") or bp_data.get("solucion_final_graciosa") or ""
                ).strip()[:240]
                raw_scenes = [s for s in bp_data["escenas"] if isinstance(s, dict)][:num_scenes]
            else:
                hechos_fijos, solucion_final, raw_scenes = _build_deterministic_scene_skeleton(
                    num_scenes=num_scenes,
                    protagonist_name=c0_name,
                    phenomenon=(rotation.fenomeno if rotation is not None else clean_prompt[:90]),
                    location=(rotation.ubicacion_casa if rotation is not None else "el barrio al anochecer"),
                    supporting_names=supporting_names,
                    ending_archetype=ending_archetype,
                )
                data1 = {
                    "story_title_es": (
                        _clean_word_title(f"Ep {rotation.episodio_num}: {rotation.fenomeno}", max_chars=54)
                        if rotation is not None
                        else _clean_word_title(clean_prompt, max_chars=54)
                    ),
                    "group_name_es": "Los de Siempre",
                    "invitado_quien": ", ".join(supporting_names)[:60],
                }
            scene_outline = raw_scenes

            characters_2s = _normalize_characters(
                data1.get("characters") if isinstance(data1.get("characters"), list) else [],
                preferred_cast=seed_cast,
                available_voice_names=available_voice_names,
            )
            cast_names_2s = [c.name for c in characters_2s]
            facts_text = "\n".join(f"- {f}" for f in hechos_fijos) or "- Todos viven con sus padres y chatean de madrugada."
            max_total_photos_2s = 1 if intent.wants_photos else 0
            photos_used_2s = 0
            seen_norm_list: list[str] = []

            # Stage B: Scene-by-scene plain-text micro-burst writer with anti-loop retry!
            for sc_idx, sc in enumerate(raw_scenes):
                is_first_sc = sc_idx == 0
                is_last_sc = sc_idx == len(raw_scenes) - 1
                sc_block = str(sc.get("bloque") or FIVE_BLOCK_TIMESTAMPS[min(len(FIVE_BLOCK_TIMESTAMPS) - 1, (sc_idx * len(FIVE_BLOCK_TIMESTAMPS)) // max(1, len(raw_scenes)))][0]).strip()
                sc_obj = str(sc.get("objetivo") or "").strip()[:180]
                sc_joke = str(sc.get("chiste_clave") or "").strip()[:160]
                sc_clue = str(sc.get("dato_nuevo") or "").strip()[:160]
                guest_stage_hint = ""
                if supporting_names:
                    first_sup = supporting_names[0]
                    first_adder = _infer_guest_adder(first_sup, [c.name for c in characters_2s[:3]], c0_name)
                    if is_first_sc:
                        guest_stage_hint = (
                            f"En esta escena 1, {first_sup} aún NO está en el grupo: si entra aquí, {first_adder} primero lo anuncia "
                            f"('Esperen, voy a meter a {first_sup} al grupo') y enseguida escribe literalmente: `[SISTEMA] {first_adder} añadió a {first_sup}`.\n"
                        )
                    elif is_last_sc:
                        guest_stage_hint = (
                            f"Antes del remate final, {first_adder} avisa que lo saca ('Bueno ya saco a {first_sup} del grupo') o {first_sup} se despide "
                            f"y sale literalmente con: `[SISTEMA] {first_sup} salió del grupo` o `[SISTEMA] {first_adder} eliminó a {first_sup}`.\n"
                        )
                    else:
                        guest_stage_hint = f"{first_sup} YA está dentro del grupo desde antes: PROHIBIDO volver a poner `[SISTEMA]` ni volver a agregarlo.\n"
                next_hint = (
                    f"Cierre OBLIGATORIO y ÁGIL de esta última escena siguiendo el desenlace ({ending_archetype}: {solucion_final}) en MÁXIMO 2–3 burbujas finales con impacto o humor (PROHIBIDO alargar con despedidas largas de 'buenas noches / a dormir / descansen')."
                    if is_last_sc
                    else f"Deja el puente perfecto para la siguiente escena ({str(raw_scenes[sc_idx + 1].get('objetivo') or '')[:110]})."
                )
                tail_ctx = (
                    "Últimas burbujas de la escena anterior (continúa EXACTAMENTE desde aquí con ideas 100% NUEVAS, PROHIBIDO repetir frases anteriores):\n"
                    + "\n".join(f"{m.speaker or 'SISTEMA'}: {m.text_es}" for m in two_stage_messages[-6:])
                    if two_stage_messages
                    else (
                        f"GANCHO EN 3 SEGUNDOS (CRÍTICO): Arranca en el mensaje 1 y 2 con {c0_name} soltando un hecho concreto e irresistible en ráfaga "
                        "(PROHIBIDO empezar con saludos flojos como '¿Escucharon eso?', 'Hola chicos' o '¿Están despiertos?'). "
                        "Evita palabras bruscas ('matar', 'maldición', 'idiotas') en los primeros mensajes."
                    )
                )
                photo_sc_hint = (
                    "Opcional: puedes poner máximo 1 línea `[FOTO: <descripción en inglés de rincón vacío sin personas ni texto>] Nombre: texto` si suma a la pista."
                    if (intent.wants_photos and photos_used_2s < max_total_photos_2s and sc_idx == len(raw_scenes) // 2)
                    else "NO incluyas fotos ni audios largos; usa diálogo puro ágil."
                )
                sys_scene = (
                    f"Eres guionista experto de historias virales de WhatsApp en español latino. ESCENA {sc_idx + 1} de {len(raw_scenes)} ({sc_block}).\n"
                    f"PERSONAJES EXACTOS (usa SOLO estos nombres exactos y respeta su personalidad):\n{cast_lines}\n"
                    f"{family_distance_rules}"
                    f"HECHOS FIJOS INMUTABLES (NUNCA los contradigas):\n{facts_text}\n"
                    f"OBJETIVO DE ESTA ESCENA: {sc_obj}\n"
                    f"PISTA/DATO NUEVO: {sc_clue}\n"
                    f"HUMOR COTIDIANO CLAVE: {sc_joke}\n"
                    f"{guest_stage_hint}{next_hint}\n"
                    f"REGLAS DE FORMATO VIRAL ({msgs_per_scene} burbujas ultracortas):\n"
                    "1. MICRO-RÁFAGAS REALES: Cada burbuja mide solo 2 a 8 palabras en español latino neutro (tuteo: 'tú', 'dime', 'manda'; PROHIBIDO mezclar voseo 'vos/sos/contá/acá', PROHIBIDO anglicismos como 'OMG', 'OK', 'AM', 'WTF', 'creepy', 'All-Stars', PROHIBIDO letras repetidas como 'Daleeee', 'aloo', 'uhhh', PROHIBIDO puntos suspensivos '...' en exceso). Haz ráfagas de 2 a 4 burbujas seguidas del MISMO personaje.\n"
                    "2. CONVERSACIÓN 100% EN PRIMERA PERSONA: PROHIBIDO narrar en 3ª persona ('Cami intenta...', 'Teo pierde la calma...'), PROHIBIDO acotaciones entre corchetes `[...]`, paréntesis `(...)` o asteriscos `*manda audio*`, PROHIBIDO repetir frases o chistes de escenas anteriores.\n"
                    "3. Humor realista y cotidiano (sueño, comida, miedo a despertar a los papás, escoba, linterna), casi SIN emojis y en minúsculas normales de chat.\n"
                    f"4. {photo_sc_hint}\n"
                    "Escribe SOLO las líneas del chat (una por línea, sin JSON ni títulos), formato exacto:\n"
                    f"{c0_name}: mensaje muy corto\n"
                    f"{c0_name}: segunda burbuja corta de la ráfaga\n"
                    f"{c1_name}: respuesta corta y graciosa"
                )
                for attempt_sc in range(2):
                    try:
                        sc_prompt_user = (
                            tail_ctx
                            if attempt_sc == 0
                            else f"{tail_ctx}\nIMPORTANTE: Tu intento anterior repitió frases. Escribe diálogos 100% NUEVOS avanzando la historia hacia '{sc_obj}'."
                        )
                        res_sc = await llm_client.chat(
                            model_id=model_id,
                            messages=[
                                ChatMessageInput(role="system", content=sys_scene),
                                ChatMessageInput(role="user", content=sc_prompt_user),
                            ],
                            temperature=0.52 if attempt_sc == 0 else 0.66,
                            max_tokens=1150,
                            json_mode=False,
                        )
                        parsed_sc = _parse_plain_script_lines(res_sc.content)
                        if not parsed_sc:
                            j_sc = _extract_json_object(res_sc.content)
                            if j_sc and isinstance(j_sc.get("messages"), list):
                                parsed_sc = j_sc["messages"]
                        if not parsed_sc:
                            continue
                        cur_clock = (
                            _advance_clock(two_stage_messages[-1].timestamp_label, 1)
                            if two_stage_messages
                            else start_clock_base
                        )
                        norm_sc = _normalize_messages(
                            parsed_sc,
                            characters_2s,
                            start_index=len(two_stage_messages),
                            start_clock=cur_clock,
                            allow_photos=(intent.wants_photos and photos_used_2s < max_total_photos_2s),
                            max_photos_remaining=max(0, max_total_photos_2s - photos_used_2s),
                            max_system_events_remaining=2 if (supporting_names or (rotation and rotation.include_guest)) else 0,
                            genre=intent.genre,
                        )
                        accepted_sc: list[ChatMessageItem] = []
                        dup_hits = 0
                        local_norms = list(seen_norm_list)
                        for m in norm_sc:
                            if m.kind != "system_event" and is_narrator_commentary_line(m.text_es, cast_names_2s):
                                continue
                            norm_key = re.sub(r"[^a-z0-9\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1 ]+", " ", m.text_es.lower()).strip()
                            if m.kind != "system_event" and len(norm_key) >= 14:
                                if any(difflib.SequenceMatcher(None, norm_key, prev).ratio() >= 0.74 for prev in local_norms[-45:]):
                                    dup_hits += 1
                                    continue
                                local_norms.append(norm_key)
                            accepted_sc.append(m.model_copy(update={"block_label": m.block_label or sc_block}))

                        # If scene looped (>30% duplicates or <6 unique lines) on attempt 0, retry once cleanly!
                        total_cand = max(1, len(accepted_sc) + dup_hits)
                        if attempt_sc == 0 and (len(accepted_sc) < 6 or (dup_hits / float(total_cand)) > 0.30):
                            continue

                        for m in accepted_sc:
                            two_stage_messages.append(m.model_copy(update={"index": len(two_stage_messages)}))
                            if m.kind == "photo":
                                photos_used_2s += 1
                            elif m.kind != "system_event":
                                nk = re.sub(r"[^a-z0-9\u00e1\u00e9\u00ed\u00f3\u00fa\u00fc\u00f1 ]+", " ", m.text_es.lower()).strip()
                                if len(nk) >= 14:
                                    seen_norm_list.append(nk)
                        break
                    except Exception:  # noqa: BLE001 - preserve all scenes already written cleanly
                        if attempt_sc == 1:
                            break

            if two_stage_messages:
                two_stage_messages = _fix_family_ownership_slips(two_stage_messages, characters_2s)
                two_stage_messages = _soften_opening_for_fb_safety(two_stage_messages)
                two_stage_messages = _deduplicate_episode_messages(two_stage_messages)
                two_stage_messages = _split_long_bubbles_to_microbursts(two_stage_messages)
                two_stage_messages = _enforce_guest_entrance_and_exit(
                    two_stage_messages,
                    characters_2s,
                    protagonist_name=c0_name,
                )
                two_stage_messages = _trim_trailing_goodbye_bloat(two_stage_messages)
                data1["messages"] = []  # Signal handled via `two_stage_messages`

    # ── Single-Stage Micro-Burst Path (for short < 2 min videos OR fallback if blueprint wasn't used) ──
    if not two_stage_messages and (not data1 or not isinstance(data1.get("messages"), list) or not data1["messages"]):
        sys_act1 = (
            f"Eres un guionista experto de historias virales de WhatsApp en español latino (género: {intent.genre}, estilo terror suave + comedia seca).\n"
            f"ACTO 1 de {num_acts}. Inventa una historia 100% NUEVA y chistosa con {msgs_per_act} burbujas ultracortas de WhatsApp.\n"
            f"{continuity_block}{showrunner_block}{family_distance_rules}"
            f"PERSONAJES DEL GRUPO (TODOS deben participar con su personalidad):\n{cast_lines}\n"
            "REGLAS OBLIGATORIAS (CUMPLE TODAS):\n"
            "1. MICRO-RÁFAGAS EN PRIMERA PERSONA: Cada `text_es` mide solo 2 a 10 palabras en español latino neutro (tuteo: 'tú', 'dime', 'manda'; evita 'OMG', 'OK', 'AM', 'WTF' y letras alargadas como 'Daleeee'). Haz ráfagas de 2 a 3 burbujas seguidas del mismo hablante con casi CERO emojis.\n"
            "2. PROHIBIDO NARRAR EN TERCERA PERSONA: JAMÁS escribas descripciones como 'Cami intenta razonar', 'Teo pierde la calma', 'La voz de Cami tiembla' ni 'El sistema interrumpe'.\n"
            "3. DEDUCCIÓN LÓGICA + TERROR SUAVE CON SOLUCIÓN: Empieza directo con un problema concreto -> los amigos/familia hacen preguntas lógicas, bromas secas en el pico de tensión y uno ofrece ayudar -> NUNCA pasa nada grave y al final todo se soluciona con una explicación lógica y graciosa.\n"
            "4. MENSAJES LIMPIOS: Casi todo `kind:\"message\"`, máximo 1 `kind:\"voice_note\"` corto (cero corchetes `[...]` ni paréntesis `(...)`). NO inventes `system_event` salvo entrada/salida real ('X añadió a Y').\n"
            "5. Nadie se menciona a sí mismo por su nombre ni dice 'el protagonista', 'cachondeo', 'tío' o 'joder'.\n"
            f"6. {photo_rule}\n"
            f'Devuelve SOLO JSON válido:\n{{{chars_key}"story_title_es":"...","group_name_es":"...","hook_quote_es":"...",{daily_keys}'
            '"messages":['
            f'{{"speaker":"{c0_name}","kind":"message","text_es":"<burbuja muy corta 1 en 1ra persona>"}},'
            f'{{"speaker":"{c0_name}","kind":"message","text_es":"<burbuja corta 2 de la misma ráfaga>"}},'
            f'{{"speaker":"{c1_name}","kind":"message","text_es":"<reacción corta y graciosa en 1ra persona>"}},'
            f'{{"speaker":"{c2_name}","kind":"message","text_es":"<comentario lógico o chistoso en 1ra persona>"}}'
            "]}"
        )

        try:
            res1 = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=sys_act1),
                    ChatMessageInput(role="user", content=clean_prompt),
                ],
                temperature=0.48,
                max_tokens=1800,
                json_mode=True,
            )
            data1 = _extract_json_object(res1.content)
        except Exception:  # noqa: BLE001 - retry via plain-line script format below
            data1 = None

        # Foolproof plain-line LLM retry if JSON failed — NEVER drops to static repeated template when Brain is online!
        if not data1 or not isinstance(data1.get("messages"), list) or not data1["messages"]:
            plain_sys = (
                f"Escribe {msgs_per_act} burbujas ultracortas (2–9 palabras cada una) de un grupo de WhatsApp entre {cast_names_csv} en español latino.\n"
                f"{showrunner_block}"
                "REGLAS: Conversación 100% en PRIMERA persona con ráfagas de 2–3 burbujas seguidas (PROHIBIDO narrar como 'Cami intenta...' o 'El sistema...'). "
                "Terror suave y humor seco: deducción lógica, bromas, uno ayuda y AL FINAL todo se soluciona con algo gracioso.\n"
                "Formato exacto (una línea por burbuja, sin JSON):\n"
                f"{c0_name}: mensaje muy corto\n"
                f"{c0_name}: segunda línea corta de la ráfaga\n"
                f"{c1_name}: respuesta corta y chistosa"
            )
            try:
                res_plain = await llm_client.chat(
                    model_id=model_id,
                    messages=[
                        ChatMessageInput(role="system", content=plain_sys),
                        ChatMessageInput(role="user", content=clean_prompt),
                    ],
                    temperature=0.62,
                    max_tokens=1400,
                    json_mode=False,
                )
                plain_msgs = _parse_plain_script_lines(res_plain.content)
                if len(plain_msgs) >= 4:
                    data1 = {
                        "story_title_es": (
                            f"Ep {rotation.episodio_num}: {rotation.fenomeno[:38]}"
                            if rotation is not None
                            else clean_prompt[:48]
                        ),
                        "group_name_es": "Los del Salón",
                        "messages": plain_msgs,
                    }
            except Exception:  # noqa: BLE001 - final safety net below
                data1 = None

    if not two_stage_messages and (not data1 or not isinstance(data1.get("messages"), list) or not data1["messages"]):
        return _fallback_chat_story(
            user_prompt,
            intent,
            preferred_cast=seed_cast,
            available_voice_names=available_voice_names,
            prior_episodes=prior_episodes,
            showrunner=showrunner,
            rotation=rotation,
        )

    assert data1 is not None
    characters = _normalize_characters(
        data1.get("characters") if isinstance(data1.get("characters"), list) else [],
        preferred_cast=seed_cast,
        available_voice_names=available_voice_names,
    )
    max_total_photos = 2 if intent.wants_photos else 0
    if two_stage_messages:
        all_messages = two_stage_messages
        photos_so_far = sum(1 for m in all_messages if m.kind == "photo")
    else:
        all_messages = _normalize_messages(
            data1["messages"],
            characters,
            start_index=0,
            start_clock=start_clock_base,
            allow_photos=intent.wants_photos,
            max_photos_remaining=max_total_photos,
            genre=intent.genre,
        )
        photos_so_far = sum(1 for m in all_messages if m.kind == "photo")

    # Legacy multi-act continuation ONLY if not already generated via 2-Stage Blueprint+Scene engine
    if not two_stage_messages:
        for act_num in range(2, num_acts + 1):
            is_final = act_num == num_acts
            recent_tail = "\n".join(
                f"- {m.speaker or 'SISTEMA'}: {m.text_es}"
                for m in all_messages[-6:]
            )
            last_clock = all_messages[-1].timestamp_label if all_messages else start_clock_base
            cast_names = ", ".join(c.name for c in characters)
            can_photo_this_act = intent.wants_photos and photos_so_far < max_total_photos
            photo_act_hint = (
                'Puedes incluir 1 foto (`kind:"photo"`) con `photo_prompt_en` en inglés (solo lugar/objeto oscuro SIN personas ni texto).'
                if can_photo_this_act
                else 'Usa solo `kind:"message"` y máximo 1 `kind:"voice_note"`. NO inventes eventos de sistema.'
            )
            block_act_hint = ""
            if showrunner is not None and rotation is not None and act_num <= len(FIVE_BLOCK_TIMESTAMPS):
                b_ts, b_lbl = FIVE_BLOCK_TIMESTAMPS[act_num - 1]
                block_act_hint = f'Bloque "{b_ts} {b_lbl}". '
            sys_cont = (
                f"Continúa la MISMA conversación casual de WhatsApp sin repetir líneas. ACTO {act_num}/{num_acts}. {block_act_hint}"
                f"{'Resuelve el misterio con una explicación graciosa y segura (nada grave pasa) y cierra con risas entre todos.' if is_final else 'Sube el susto ligero con micro-ráfagas cortas y bromas secas.'}\n"
                f"Escribe {msgs_per_act} burbujas cortas (2–10 palabras) en PRIMERA persona usando a TODOS: {cast_names}. {photo_act_hint}\n"
                "PROHIBIDO narrar en 3ra persona ('Cami intenta...', 'Teo pierde la calma...') ni inventar mensajes de sistema.\n"
                'Devuelve SOLO JSON: {"messages":[{"speaker":"...","kind":"message"|"voice_note"|"photo","text_es":"...","reaction_emoji":"","photo_prompt_en":""}]}'
            )
            try:
                res_act = await llm_client.chat(
                    model_id=model_id,
                    messages=[
                        ChatMessageInput(role="system", content=sys_cont),
                        ChatMessageInput(
                            role="user",
                            content=f"Título: {data1.get('story_title_es', '')}\nÚltimos mensajes:\n{recent_tail}",
                        ),
                    ],
                    temperature=0.55,
                    max_tokens=1600,
                    json_mode=True,
                )
                data_act = _extract_json_object(res_act.content)
                raw_more = data_act.get("messages") if (data_act and isinstance(data_act.get("messages"), list)) else _parse_plain_script_lines(res_act.content)
                if raw_more:
                    more = _normalize_messages(
                        raw_more,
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
        if all_messages:
            all_messages = _soften_opening_for_fb_safety(all_messages)
        if all_messages and len(all_messages) > 12:
            all_messages = _deduplicate_episode_messages(all_messages)
        if all_messages and len(characters) > 3:
            all_messages = _enforce_guest_entrance_and_exit(
                all_messages,
                characters,
                protagonist_name=c0_name,
            )
        if all_messages:
            all_messages = _trim_trailing_goodbye_bloat(all_messages)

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

    story_title = _clean_word_title(str(data1.get("story_title_es") or "Historia de Chat"), max_chars=58)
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
        invitado_quien=(
            str(data1.get("invitado_quien") or "").strip()[:60]
            or (", ".join(supporting_names)[:60] if supporting_names else "")
        ),
        gancho_resumen_es=str(data1.get("gancho_resumen_es") or hook_quote).strip()[:180],
        hechos_fijos=hechos_fijos,
        scene_outline=scene_outline,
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
            prior_dialogue_lines=prior_dialogue_lines,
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
    "<inicio concreto",
)


def evaluate_story_deterministic_issues(
    plan: ChatStoryPlan,
    *,
    intent: ChatStoryIntent,
    rotation: DailyRotationPlan | None = None,
    prior_dialogue_lines: list[str] | None = None,
) -> list[str]:
    """Run fast deterministic narrative, self-mention, gender & cross-episode originality checks."""
    issues: list[str] = []
    spoken_msgs = [m for m in plan.messages if m.kind in ("message", "photo", "voice_note")]
    min_required = (
        max(10, min(22, round(intent.target_duration_s / 5.5)))
        if (rotation is not None or intent.target_duration_s >= 55)
        else 6
    )
    if len(spoken_msgs) < min_required:
        issues.append(f"Historia demasiado corta ({len(spoken_msgs)} mensajes; mínimo {min_required}).")

    first_two = " ".join(m.text_es.lower() for m in spoken_msgs[:2])
    if any(cliche in first_two for cliche in _GENERIC_OPENER_CLICHES):
        issues.append("El inicio usa frases genéricas o plantilla sin presentar el suceso concreto.")

    full_txt = " ".join(m.text_es.lower() for m in spoken_msgs)
    for bad_slang in ("cachondeo", "hola, tío", "joder", "ostia", "portal doméstico", "el protagonista", "la protagonista"):
        if bad_slang in full_txt:
            issues.append(f"Aparece frase artificial o de metadatos ('{bad_slang}') en el diálogo.")

    # Self-mention in 3rd person: speaker must NEVER talk about themselves using their own name
    # (ignoring quoted text like reading `'No te duermas, Cami'` written by someone else!)
    for m in spoken_msgs:
        spk_low = m.speaker.strip().lower()
        txt_unquoted = re.sub(r"['‘’\"“”][^'‘’\"“”]{2,90}['‘’\"“”]", " ", m.text_es.lower())
        if (
            spk_low
            and len(spk_low) >= 3
            and re.search(rf"\b{re.escape(spk_low)}\b", txt_unquoted)
            and not re.search(rf"\bsoy\s+{re.escape(spk_low)}\b", txt_unquoted)
        ):
            issues.append(f"{m.speaker} se menciona a sí mismo en tercera persona ('{m.text_es[:50]}').")
            break

    # Narrator / 3rd-person screenplay beat detector (NEVER allow "Cami intenta razonar" or "Teo pierde la calma"!)
    cast_names_list = [c.name for c in plan.characters]
    narrator_hits = [m.text_es[:55] for m in spoken_msgs if is_narrator_commentary_line(m.text_es, cast_names_list)]
    if narrator_hits:
        issues.append(
            f"El guión usa narración en tercera persona en vez de mensajes reales de chat ({len(narrator_hits)} líneas, ej: '{narrator_hits[0]}')."
        )

    # All-cast participation check: when 3 friends are in the group and story has >= 9 lines, everyone MUST speak!
    if len(plan.characters) >= 3 and len(spoken_msgs) >= 9:
        spoken_by_low = {m.speaker.strip().lower() for m in spoken_msgs if m.speaker.strip()}
        missing = [c.name for c in plan.characters[:3] if c.name.strip().lower() not in spoken_by_low]
        if missing:
            issues.append(
                f"Faltan personajes por hablar en el grupo ({', '.join(missing)}); todos los amigos deben conversar."
            )

    # Reject any non-WhatsApp fake system events that slipped past normalization
    bad_sys = [m.text_es[:50] for m in plan.messages if m.kind == "system_event" and not is_valid_whatsapp_system_event(m.text_es)]
    if bad_sys:
        issues.append(f"Hay avisos falsos de sistema que no son eventos de WhatsApp ('{bad_sys[0]}').")

    # Cross-episode originality check: reject if >= 2 lines recycle prior episode dialogue!
    if prior_dialogue_lines:
        prev_norm = [re.sub(r"[^a-z0-9 ]+", "", p.lower()).strip() for p in prior_dialogue_lines if len(p) >= 14]
        dup_count = 0
        for m in spoken_msgs:
            cur_norm = re.sub(r"[^a-z0-9 ]+", "", m.text_es.lower()).strip()
            if len(cur_norm) < 14:
                continue
            if any(difflib.SequenceMatcher(None, cur_norm, pn).ratio() >= 0.72 for pn in prev_norm):
                dup_count += 1
        if dup_count >= 2:
            issues.append(f"Se detectaron {dup_count} diálogos repetidos de episodios anteriores; escribe una trama 100% nueva.")

    if spoken_msgs and len(spoken_msgs[-1].text_es.split()) <= 3:
        issues.append("El cierre es demasiado abrupto y no concluye la historia.")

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
    prior_dialogue_lines: list[str] | None = None,
) -> ChatStoryPlan:
    """Automatic Story QC Gate: verifies 1st-person casual dialogue, all-cast participation,
    safe/funny resolution, zero self-mentions, and zero narrator commentary.

    Non-destructive ratchet: NEVER overwrites a cleaner draft with a worse repair!
    """
    det_issues = evaluate_story_deterministic_issues(
        plan,
        intent=intent,
        rotation=rotation,
        prior_dialogue_lines=prior_dialogue_lines,
    )

    # Long / multi-scene episodes (2+ scenes or >=35 bubbles): clean deterministically without EVER
    # letting a single-shot 26-line LLM repair truncate a multi-scene episode down to 1 minute!
    if len(plan.messages) >= 35 or len(plan.scene_outline) >= 2:
        cast_names_clean = [c.name for c in plan.characters]
        cleaned: list[ChatMessageItem] = []
        for m in plan.messages:
            if m.kind == "system_event" and not is_valid_whatsapp_system_event(m.text_es):
                continue
            if m.kind != "system_event" and is_narrator_commentary_line(m.text_es, cast_names_clean):
                continue
            cleaned.append(m.model_copy(update={"index": len(cleaned)}))
        cleaned = _fix_family_ownership_slips(cleaned, plan.characters)
        cleaned = _deduplicate_episode_messages(cleaned)
        cleaned = _enforce_guest_entrance_and_exit(
            cleaned,
            plan.characters,
            protagonist_name=(rotation.protagonista_name if rotation is not None else ""),
        )
        cleaned_plan = plan.model_copy(update={"messages": cleaned}) if len(cleaned) >= 12 else plan
        rem_det = evaluate_story_deterministic_issues(
            cleaned_plan,
            intent=intent,
            rotation=rotation,
            prior_dialogue_lines=prior_dialogue_lines,
        )
        return cleaned_plan.model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "multi_scene_guard",
                    "passed": len(rem_det) == 0,
                    "repaired": len(cleaned) != len(plan.messages),
                    "issues_found": det_issues,
                    "remaining_issues": rem_det,
                    "message_count": len(cleaned_plan.messages),
                    "scene_count": len(cleaned_plan.scene_outline),
                    "fact_count": len(cleaned_plan.hechos_fijos),
                }
            }
        )
    transcript = "\n".join(
        f"{i + 1}. {m.speaker or 'SISTEMA'}: {m.text_es}"
        for i, m in enumerate(plan.messages[:36])
    )
    cast_names = ", ".join(c.name for c in plan.characters)
    target_msgs = max(12, min(26, round(intent.target_duration_s / 4.5)))

    llm_issues: list[str] = []
    if not det_issues:
        audit_sys = (
            "Audita esta conversación de WhatsApp entre amigos en español latino.\n"
            "Verifica: 1) TODOS hablan en 1ra persona como amigos reales (cero narración en 3ra persona ni avisos falsos de sistema), "
            "2) inicio concreto y causa-efecto clara sin que nadie se mencione a sí mismo, "
            "3) terror suave / comedia con solución clara y graciosa al final (sin tragedias graves ni cortes bruscos).\n"
            'Devuelve SOLO JSON: {"passed": true|false, "issues": ["fallo breve si existe"]}'
        )
        try:
            audit_res = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=audit_sys),
                    ChatMessageInput(
                        role="user",
                        content=f"Título: {plan.story_title_es}\nGuión:\n{transcript}",
                    ),
                ],
                temperature=0.1,
                max_tokens=220,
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

    rot_ctx = ""
    if showrunner is not None and rotation is not None:
        rot_ctx = (
            f"Protagonista hoy: {rotation.protagonista_name} (habla EN PRIMERA PERSONA 'yo/me/mi'). "
            f"Situación de hoy (terror suave que se resuelve de forma graciosa y segura): {rotation.fenomeno} en {rotation.ubicacion_casa}.\n"
        )
    c0 = rotation.protagonista_name if (showrunner is not None and rotation is not None) else plan.characters[0].name
    others = [c.name for c in plan.characters if c.name != c0]
    c1 = others[0] if others else plan.characters[-1].name
    c2 = others[1] if len(others) >= 2 else c1

    def _build_candidate(raw_msgs: list[dict[str, Any]], rep_meta: dict[str, Any] | None) -> ChatStoryPlan | None:
        repaired_msgs = _normalize_messages(
            raw_msgs,
            plan.characters,
            start_index=0,
            start_clock="20:00",
            allow_photos=intent.wants_photos,
            max_photos_remaining=2 if intent.wants_photos else 0,
            genre=intent.genre,
        )
        if len(repaired_msgs) < 6:
            return None
        new_title = (
            str(rep_meta.get("story_title_es") or plan.story_title_es).strip()[:64]
            if rep_meta
            else plan.story_title_es
        )
        new_hook = (
            str(rep_meta.get("hook_quote_es") or "").strip()[:90]
            if rep_meta
            else ""
        ) or repaired_msgs[0].text_es[:90]
        return plan.model_copy(
            update={
                "story_title_es": new_title,
                "hook_quote_es": new_hook,
                "messages": repaired_msgs,
                "rol_padres_es": (
                    str(rep_meta.get("rol_padres_es") or plan.rol_padres_es).strip()[:220]
                    if rep_meta
                    else plan.rol_padres_es
                ),
                "estado_grupo_es": (
                    str(rep_meta.get("estado_grupo_es") or plan.estado_grupo_es).strip()[:220]
                    if rep_meta
                    else plan.estado_grupo_es
                ),
            }
        )

    def _accepts_candidate(cand: ChatStoryPlan | None) -> tuple[bool, list[str]]:
        if cand is None:
            return False, ["empty"]
        cand_det = evaluate_story_deterministic_issues(
            cand,
            intent=intent,
            rotation=rotation,
            prior_dialogue_lines=prior_dialogue_lines,
        )
        # Never accept a repair that introduces narrator commentary!
        if any("tercera persona" in x.lower() for x in cand_det):
            return False, cand_det
        if not det_issues:
            # Original draft had 0 deterministic issues (LLM audit wanted polish): repair must also have 0!
            return len(cand_det) == 0, cand_det
        return len(cand_det) < len(det_issues), cand_det

    # ── Pass 1: Explicit 1st-person JSON repair (clear long keys so 8B models NEVER narrate!) ──
    repair_sys = (
        "Reescribe esta conversación de WhatsApp entre 3 amigos estudiantes en español latino natural.\n"
        "FALLOS A CORREGIR:\n- " + "\n- ".join(all_issues) + "\n"
        f"{continuity_block}{rot_ctx}"
        f"PERSONAJES EXACTOS (TODOS deben hablar): {cast_names}. Escribe {target_msgs} mensajes cortos y divertidos.\n"
        "REGLAS ESTRICTAS:\n"
        "- Cada `text_es` es un MENSAJE REAL EN PRIMERA PERSONA ('Oigan, escuché un ruido...', 'Jaja seguro es tu gato').\n"
        "- PROHIBIDO narrar en 3ra persona ('Cami intenta razonar', 'Teo pierde la calma', 'El sistema interrumpe').\n"
        "- Terror suave + comedia: los amigos se preocupan, bromean, uno ayuda y AL FINAL todo se soluciona de forma graciosa sin nada grave.\n"
        "- Usa solo `kind:\"message\"`, máximo 1 `kind:\"voice_note\"` y máximo 1 `kind:\"photo\"`. NO inventes mensajes de sistema.\n"
        'Devuelve SOLO JSON válido: {"story_title_es":"...","hook_quote_es":"...","rol_padres_es":"...","estado_grupo_es":"...",'
        '"messages":['
        f'{{"speaker":"{c0}","kind":"message","text_es":"<mensaje original en 1ra persona contando el suceso>"}},'
        f'{{"speaker":"{c1}","kind":"message","text_es":"<reacción natural y divertida de amigo>"}},'
        f'{{"speaker":"{c2}","kind":"message","text_es":"<apoyo gracioso o comentario del tercer amigo>"}}'
        "]}"
    )
    best_cand: ChatStoryPlan | None = None
    best_det: list[str] = det_issues
    try:
        rep_res = await llm_client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(role="system", content=repair_sys),
                ChatMessageInput(
                    role="user",
                    content=f"Premisa: {user_prompt}\nBorrador:\n{transcript}",
                ),
            ],
            temperature=0.58,
            max_tokens=1800,
            json_mode=True,
        )
        rep_data = _extract_json_object(rep_res.content)
        raw_rep_msgs = (
            rep_data.get("messages")
            if (rep_data and isinstance(rep_data.get("messages"), list))
            else _parse_plain_script_lines(rep_res.content)
        )
        if raw_rep_msgs:
            cand = _build_candidate(raw_rep_msgs, rep_data)
            ok, cand_det = _accepts_candidate(cand)
            if ok and cand is not None:
                best_cand, best_det = cand, cand_det
    except Exception:  # noqa: BLE001 - safe fallback to Pass 2 below
        best_cand = None

    # ── Pass 2 (only if Pass 1 failed/stayed broken AND original draft had deterministic errors):
    # Pure `Nombre: mensaje` WhatsApp script — 8B models NEVER drift into 3rd-person narration here!
    if best_cand is None and det_issues:
        plain_repair_sys = (
            f"Escribe {target_msgs} mensajes cortos y chistosos de un grupo de WhatsApp entre {cast_names} en español latino.\n"
            f"{continuity_block}{rot_ctx}"
            "REGLAS: Conversación 100% real en PRIMERA persona entre los 3 amigos (TODOS hablan varias veces). "
            "CERO narración en tercera persona. Terror suave: susto ligero, bromas, un amigo ofrece ayudar y AL FINAL todo se soluciona con algo gracioso.\n"
            "Escribe UNA línea por mensaje, exactamente así (sin JSON ni explicaciones):\n"
            f"{c0}: Oigan, ¿están despiertos? Acabo de escuchar un ruido súper raro aquí\n"
            f"{c1}: ¿Qué pasó ahora? Seguro otra vez te asustaste solo\n"
            f"{c2}: Cuenta rápido antes de que despiertes a tus papás"
        )
        try:
            rep_plain = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=plain_repair_sys),
                    ChatMessageInput(role="user", content=f"Tema: {user_prompt}"),
                ],
                temperature=0.68,
                max_tokens=1500,
                json_mode=False,
            )
            plain_msgs = _parse_plain_script_lines(rep_plain.content)
            if plain_msgs:
                cand2 = _build_candidate(plain_msgs, None)
                ok2, cand2_det = _accepts_candidate(cand2)
                if ok2 and cand2 is not None:
                    best_cand, best_det = cand2, cand2_det
        except Exception:  # noqa: BLE001 - keep original intact
            best_cand = None

    if best_cand is not None:
        return best_cand.model_copy(
            update={
                "story_qc": {
                    "checked": True,
                    "mode": "auto",
                    "passed": len(best_det) == 0,
                    "repaired": True,
                    "issues_found": all_issues,
                    "remaining_issues": best_det,
                    "message_count": len(best_cand.messages),
                }
            }
        )

    return plan.model_copy(
        update={
            "story_qc": {
                "checked": True,
                "mode": "auto",
                "passed": len(det_issues) == 0,
                "repaired": False,
                "issues_found": all_issues,
                "message_count": len(plan.messages),
            }
        }
    )
