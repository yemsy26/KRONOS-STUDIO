"""Autonomous Audio-First director for social-media mini-series, educational videos, and tutorials.

Plans multi-topic, multi-scene episodes (hooks, narrated visual B-roll beats, and 0-VRAM graphic
cards with steps/bullets) so 30s-180s videos render 5x-10x faster than full diffusion video while
keeping 1080p visual crispness and exact voice-to-scene synchronization.
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.creator_personas import (
    build_creator_portrait_prompt,
    get_persona_archetype,
    get_scenario_preset,
)
from backend.db.series_bible import SeriesEntity, SeriesEpisode, slugify_entity_name
from backend.image_engine.motion_graphics import CardTemplate
from backend.llm.agent_guard import (
    STATIC_IMAGE_INTENT_CUES,
    looks_like_english_only,
    looks_predominantly_english,
)
from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError
from backend.llm.prompt_translator import (
    extract_json_object,
    validate_english_visual_prompt,
)
from backend.llm.translation_bridge import LocalTranslationBridge

BeatKind = Literal["illustrated_motion", "graphic_card", "hero_video", "presenter_full"]
CameraMotionKind = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "drift"]
DeliveryMode = Literal[
    "gancho_agil",
    "suave_confidencial",
    "enfasis_claro",
    "calido_reflexivo",
    "cierre_cercano",
]
_VALID_DELIVERIES: tuple[DeliveryMode, ...] = (
    "gancho_agil",
    "suave_confidencial",
    "enfasis_claro",
    "calido_reflexivo",
    "cierre_cercano",
)

_SERIES_STRONG_CUES: tuple[str, ...] = (
    "tutorial",
    "video educativo",
    "vídeo educativo",
    "contenido educativo",
    "educativo",
    "educativa",
    "video explicativo",
    "vídeo explicativo",
    "explicativo",
    "explicativa",
    "paso a paso",
    "guía completa",
    "guia completa",
    "mini serie",
    "miniserie",
    "episodio",
    "documental",
    "datos curiosos",
    "curiosidades sobre",
    "curiosidades de",
    "cómo funciona",
    "como funciona",
    "lección sobre",
    "leccion sobre",
    "clase sobre",
    "curso sobre",
    "hablando de varios",
    "hablando de muchas",
    "varios temas",
    "múltiples temas",
    "multiples temas",
    "explica ",
    "explicando ",
    "enséñame",
    "enseñame",
    "ensename",
    "resumen de",
    "historia de ",
    "top 3",
    "top 4",
    "top 5",
    "top 6",
    "top 7",
    "top 10",
    "3 pasos",
    "4 pasos",
    "5 pasos",
    "3 claves",
    "5 claves",
    "3 cosas",
    "5 cosas",
    "3 secretos",
    "5 secretos",
    "3 consejos",
    "5 consejos",
    "explainer video",
    "educational video",
    "tutorial video",
    "step by step",
    "mini series",
)

_PURE_CINEMA_OPT_OUT_CUES: tuple[str, ...] = (
    "solo wan",
    "animación completa",
    "animacion completa",
    "sin tarjetas",
    "solo cine",
    "toma continua",
    "plano secuencia",
)

_HERO_HOOK_CUES: tuple[str, ...] = (
    "mini serie",
    "miniserie",
    "episodio",
    "con gancho animado",
    "con escena animada",
    "apertura cinematográfica",
    "apertura cinematografica",
    "intro animada",
    "hero hook",
)

_EXPLICIT_HERO_HOOK_CUES: tuple[str, ...] = (
    "con gancho animado",
    "con escena animada",
    "apertura cinematográfica",
    "apertura cinematografica",
    "intro animada",
    "hero hook",
)

_PRESENTER_CUES: tuple[str, ...] = (
    "presentador",
    "presentadora",
    "profesor",
    "profesora",
    "anfitrión",
    "anfitriona",
    "anfitrion",
    "conductor",
    "conductora",
    "hablando a cámara",
    "hablando a camara",
    "explicando a cámara",
    "explicando a camara",
    "en cámara",
    "en camara",
    "avatar",
    "picture in picture",
    "pip",
    "recuadro",
    "en la esquina",
    "mi presentador",
    "mi presentadora",
    "mismo presentador",
    "misma presentadora",
    "mismo personaje",
    "misma personaje",
    "como presentador",
    "como presentadora",
    "este presentador",
    "esta presentadora",
)

_NAME_STOP_WORDS: frozenset[str] = frozenset(
    {
        "en", "sobre", "para", "con", "de", "del", "que", "donde", "cuando",
        "explicando", "hablando", "enseñando", "ensenando", "mostrando", "haciendo",
        "usando", "dando", "contando", "presentando", "narrando", "creando",
        "comparando", "analizando", "revisando", "resumiendo", "demostrando",
        "detallando", "explorando", "versus", "vs",
        "y", "e", "o", "u", "un", "una", "el", "la", "los", "las", "al", "a",
        "por", "como", "este", "esta", "ese", "esa", "mi", "su", "tu",
        "paso", "tutorial", "video", "vídeo", "episodio", "capítulo", "capitulo",
        "fijo", "fija", "virtual", "digital", "realista", "joven", "adulto",
        "hombre", "mujer", "chico", "chica", "femenino", "femenina", "masculino",
        "masculina", "elegante", "carismático", "carismatico", "carismática",
        "carismatica", "amigable", "profesional", "moderno", "moderna", "guardado",
        "guardada", "mismo", "misma", "nuevo", "nueva", "tiktok", "youtube", "reels",
    }
)

_TITLE_PREFIXES: frozenset[str] = frozenset(
    {"profesor", "profesora", "doctor", "doctora", "dr", "dr.", "dra", "dra.", "maestro", "maestra"}
)

_NAMED_PRESENTER_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(
        r"\b(?:presentador(?:a)?|anfitri[oó]n(?:a)?|conductor(?:a)?|personaje|avatar)\s+"
        r"llamad[oa]\s+[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9.]+(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9.]+){0,2})[\"”»]?",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(profesor(?:a)?|doctor(?:a)?|dra\.?|dr\.?|maestr[oa])\s+"
        r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+)?)",
        re.IGNORECASE,
    ),
    re.compile(
        r"\b(?:presentador(?:a)?|anfitri[oó]n(?:a)?|conductor(?:a)?|avatar)\s+"
        r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9.]+(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9.]+){0,2})[\"”»]?",
        re.IGNORECASE,
    ),
)

_NAMED_SET_RE = re.compile(
    r"\b(?:escenario|estudio|set)\s+llamad[oa]\s+"
    r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9]+){0,2})[\"”»]?",
    re.IGNORECASE,
)


def _clean_extracted_name(raw_tokens: list[str], *, require_non_title: bool = True) -> str:
    kept: list[str] = []
    for tok in raw_tokens:
        clean = tok.strip(" ,.;:!?\"'“”«»()")
        if not clean:
            break
        low = clean.lower()
        if low in _NAME_STOP_WORDS:
            break
        kept.append(clean)
        if len(kept) >= 3:
            break
    if not kept:
        return ""
    if require_non_title and all(t.lower().rstrip(".") in _TITLE_PREFIXES for t in kept):
        return ""
    formatted = [
        (t[0].upper() + t[1:].lower()) if len(t) > 1 else t.upper()
        for t in kept
    ]
    return " ".join(formatted)


def extract_named_presenter(user_prompt: str) -> str:
    """Extract an explicit presenter name (e.g. 'Profesor Kronos', 'Dra. Sofia') from Spanish text."""
    text = (user_prompt or "").strip()
    if not text:
        return ""
    for idx_p, pat in enumerate(_NAMED_PRESENTER_PATTERNS):
        m = pat.search(text)
        if not m:
            continue
        if idx_p == 1:
            # Title + Name pattern (e.g., Profesor Kronos / Dra. Elena)
            title_tok = m.group(1)
            rest_toks = m.group(2).split()
            cleaned_rest = _clean_extracted_name(rest_toks, require_non_title=True)
            if cleaned_rest:
                t_fmt = title_tok[0].upper() + title_tok[1:].lower()
                return f"{t_fmt} {cleaned_rest}"
            continue
        cleaned = _clean_extracted_name(m.group(1).split(), require_non_title=True)
        if cleaned:
            return cleaned
    return ""


def extract_named_set(user_prompt: str) -> str:
    """Extract an explicit studio/set name when mentioned with 'escenario/estudio llamado X'."""
    m = _NAMED_SET_RE.search(user_prompt or "")
    if not m:
        return ""
    return _clean_extracted_name(m.group(1).split(), require_non_title=False)

_VERTICAL_CUES: tuple[str, ...] = (
    "reels",
    "reel",
    "tiktok",
    "tik tok",
    "shorts",
    "short",
    "vertical",
    "9:16",
    "historias",
    "stories",
)

_HORIZONTAL_CUES: tuple[str, ...] = (
    "youtube",
    "horizontal",
    "16:9",
    "clase",
    "curso",
    "documental",
    "presentación",
    "presentacion",
)

_SEASON_CONTINUATION_CUES: tuple[str, ...] = (
    "siguiente episodio",
    "próximo episodio",
    "proximo episodio",
    "siguiente capítulo",
    "siguiente capitulo",
    "próximo capítulo",
    "proximo capitulo",
    "continúa la serie",
    "continua la serie",
    "continuar la serie",
    "sigue la serie",
    "seguir la serie",
    "segundo episodio",
    "tercer episodio",
    "cuarto episodio",
    "segunda parte",
    "tercera parte",
    "de esta serie",
    "de la serie",
)

_EPISODE_NUM_RE = re.compile(
    r"\b(?:episodio|cap[ií]tulo|parte)\s+(\d{1,2})\b",
    re.IGNORECASE,
)
_MINUTES_RE = re.compile(r"\b(?:(\d+(?:[.,]\d+)?)|un|uno|una|medio)\s*(?:minutos?|mins?\.?)\b", re.IGNORECASE)
_SECONDS_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:segundos?|segs?\.?|seconds?|secs?\.?|s)\b", re.IGNORECASE)
_COUNT_ITEMS_RE = re.compile(
    r"\b(?:top\s+|en\s+)?(\d{1,2})\s*(?:pasos?|puntos?|claves?|cosas?|temas?|datos?|secretos?|consejos?|escenas?|cap[ií]tulos?|secciones?|razones?)\b",
    re.IGNORECASE,
)


class SeriesDirectorIntent(BaseModel):
    """Detected hybrid educational/tutorial/mini-series request."""

    enabled: bool = False
    format_kind: Literal["tutorial", "educational", "mini_series", "social_explainer"] = "educational"
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    target_duration_s: float = 35.0
    beat_count: int = 5
    include_hero_hook: bool = False
    wants_presenter: bool = False
    presenter_name: str = ""
    set_name: str = ""
    use_attached_image_as_presenter: bool = False
    wants_subtitles: bool = True
    wants_music: bool = True
    wants_sfx: bool = True
    wants_thumbnail: bool = True
    wants_cover_intro: bool = True
    is_season_continuation: bool = False
    requested_episode_number: int | None = None
    explicit_aspect_requested: bool = False
    reason: str = ""


class SeriesBeat(BaseModel):
    """Single audio-driven beat inside a hybrid social series or educational episode."""

    index: int = Field(ge=1)
    kind: BeatKind = "illustrated_motion"
    card_template: CardTemplate = "bullets"
    card_data: dict[str, Any] = Field(default_factory=dict)
    title_es: str = ""
    narration_es: str = Field(min_length=3)
    bullets_es: list[str] = Field(default_factory=list)
    visual_prompt_en: str = ""
    camera_motion: CameraMotionKind = "zoom_in"
    show_pip_presenter: bool = False
    delivery: DeliveryMode = "enfasis_claro"


class SeriesPlan(BaseModel):
    """Complete episode blueprint: Spanish narration/cards + coherent English visual prompts."""

    series_title_es: str = Field(min_length=2)
    series_slug: str = ""
    episode_number: int = 1
    visual_style_en: str = "clean cinematic 35mm documentary photography, crisp lighting, rich colors"
    narrator_gender: Literal["female", "male", "neutral"] = "neutral"
    wants_presenter: bool = False
    presenter_name: str = ""
    presenter_prompt_en: str = ""
    set_name: str = ""
    set_prompt_en: str = ""
    music_prompt_en: str = (
        "subtle modern ambient documentary underscore, soft warm synth pads and light pulse, "
        "no vocals, clean background bed"
    )
    wants_music: bool = True
    wants_sfx: bool = True
    wants_subtitles: bool = True
    wants_thumbnail: bool = True
    wants_cover_intro: bool = True
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    assistant_reply_es: str = ""
    reasoning_es: str = ""
    beats: list[SeriesBeat] = Field(min_length=2)


def detect_series_or_educational_request(
    user_prompt: str,
    *,
    has_input_media: bool = False,
    input_is_video: bool = False,
    has_mask: bool = False,
    known_entity_names: tuple[str, ...] = (),
) -> SeriesDirectorIntent:
    """Detect when a chat prompt should run on the fast Audio-First hybrid series/tutorial engine."""
    raw = (user_prompt or "").strip()
    if not raw or input_is_video or has_mask:
        return SeriesDirectorIntent()

    # Strip quoted lines so spoken dialogue inside a cinema scene does not falsely trigger tutorial mode
    low = f" {re.sub(r'\"[^\"]*\"|“[^”]*”|«[^»]*»', ' ', raw.lower())} "
    if any(cue in low for cue in STATIC_IMAGE_INTENT_CUES):
        return SeriesDirectorIntent()
    if any(cue in low for cue in _PURE_CINEMA_OPT_OUT_CUES):
        return SeriesDirectorIntent()

    plain_low = re.sub(
        r"[^a-z0-9]+",
        " ",
        "".join(ch for ch in unicodedata.normalize("NFD", low) if not unicodedata.combining(ch)),
    ).strip()
    matched_known_entity = next(
        (
            name
            for name in known_entity_names
            if name and f" {slugify_entity_name(name).replace('_', ' ')} " in f" {plain_low} "
        ),
        "",
    )
    wants_presenter = (
        any(cue in low for cue in _PRESENTER_CUES)
        or bool(matched_known_entity)
    )
    # When an image is attached, ONLY enter hybrid series mode if the prompt explicitly asks for
    # a presenter/avatar/PiP (so normal image edits & Fase 1 behavior stay 100% untouched).
    if has_input_media and not wants_presenter:
        return SeriesDirectorIntent()

    # Detect explicit season / episode continuation ("haz el episodio 2", "continúa la serie")
    m_ep_num = _EPISODE_NUM_RE.search(low)
    req_ep_num = int(m_ep_num.group(1)) if m_ep_num else None
    is_season_continuation = (
        any(cue in low for cue in _SEASON_CONTINUATION_CUES)
        or (req_ep_num is not None and req_ep_num >= 2)
    )

    # Require explicit educational/tutorial/series/multi-topic cue (or season continuation / saved presenter)
    matched_cue = next((cue for cue in _SERIES_STRONG_CUES if cue in low), None)
    if not matched_cue and is_season_continuation:
        matched_cue = "season_continuation"
    if (
        not matched_cue
        and wants_presenter
        and any(
            k in low
            for k in (
                "capítulo",
                "capitulo",
                "habla sobre",
                "hablando sobre",
                "video sobre",
                "vídeo sobre",
                "video de hoy",
                "vídeo de hoy",
                "contenido de hoy",
                "contenido sobre",
                "nicho",
                "reel",
                "tiktok",
                "shorts",
                "youtube",
            )
        )
    ):
        matched_cue = "presenter_series"
    if not matched_cue:
        return SeriesDirectorIntent()

    presenter_name = matched_known_entity or extract_named_presenter(raw)
    set_name = extract_named_set(raw)

    # Format classification
    if any(k in low for k in ("tutorial", "paso a paso", "guía", "guia", "curso", "cómo funciona", "como funciona")):
        fmt: Literal["tutorial", "educational", "mini_series", "social_explainer"] = "tutorial"
    elif any(k in low for k in ("mini serie", "miniserie", "episodio", "capítulo", "capitulo")):
        fmt = "mini_series"
    elif any(k in low for k in ("reels", "tiktok", "tik tok", "shorts", "top ", "datos curiosos", "curiosidades")):
        fmt = "social_explainer"
    else:
        fmt = "educational"

    # Aspect ratio (social vertical vs YouTube/tutorial horizontal)
    wants_vertical = any(k in low for k in _VERTICAL_CUES) and "youtube" not in low.replace("youtube shorts", "")
    wants_horizontal = any(k in low for k in _HORIZONTAL_CUES)
    explicit_aspect_requested = bool(wants_vertical or wants_horizontal)
    if wants_vertical and not (wants_horizontal and "shorts" not in low):
        aspect: Literal["16:9", "9:16"] = "9:16"
    else:
        aspect = "16:9"

    # Duration & beat count estimation
    total_s = 0.0
    m_min = _MINUTES_RE.search(low)
    if m_min:
        num = m_min.group(1)
        if num:
            total_s += float(num.replace(",", ".")) * 60.0
        elif "medio" in m_min.group(0).lower():
            total_s += 30.0
        else:
            total_s += 60.0
    m_sec = _SECONDS_RE.search(low)
    if m_sec:
        total_s += float(m_sec.group(1).replace(",", "."))

    m_items = _COUNT_ITEMS_RE.search(low)
    explicit_items = int(m_items.group(1)) if m_items else 0

    if explicit_items >= 2:
        # Intro/hook + N items + concise outro, capped cleanly at 10 beats
        beat_count = max(3, min(10, explicit_items + 2))
        target_s = total_s if total_s >= 12.0 else float(beat_count * 6.0)
    elif total_s >= 15.0:
        beat_count = max(3, min(12, round(total_s / 6.5)))
        target_s = min(180.0, total_s)
    else:
        beat_count = 5
        target_s = 32.0

    wants_no_subs = any(k in low for k in ("sin subtítulos", "sin subtitulos", "no subtítulos", "no subtitulos"))
    wants_no_music = any(k in low for k in ("sin música", "sin musica", "solo voz", "sin banda sonora"))
    wants_no_sfx = any(k in low for k in ("sin efectos", "sin sfx", "solo voz"))
    wants_no_cover_intro = any(k in low for k in ("sin portada", "sin intro", "sin carátula", "sin caratula"))
    # In Presenter Mode, Beat 1 is the crisp talking presenter (MuseTalk+GFPGAN); skip heavy Wan 2.2
    # unless the user explicitly requested an animated opening hook.
    if wants_presenter:
        include_hero = any(k in low for k in _EXPLICIT_HERO_HOOK_CUES) and "sin wan" not in low
    else:
        include_hero = any(k in low for k in _HERO_HOOK_CUES) and "sin wan" not in low and "ligero" not in low

    presenter_tag = (
        f" · Presentador '{presenter_name}'"
        if presenter_name
        else (" · Presentador fijo + PiP" if wants_presenter else "")
    )
    return SeriesDirectorIntent(
        enabled=True,
        format_kind=fmt,
        aspect_ratio=aspect,
        target_duration_s=round(target_s, 1),
        beat_count=beat_count,
        include_hero_hook=include_hero,
        wants_presenter=wants_presenter,
        presenter_name=presenter_name,
        set_name=set_name,
        use_attached_image_as_presenter=bool(has_input_media and wants_presenter),
        wants_subtitles=not wants_no_subs,
        wants_music=not wants_no_music,
        wants_sfx=not wants_no_sfx,
        wants_thumbnail=True,
        wants_cover_intro=not wants_no_cover_intro,
        is_season_continuation=is_season_continuation,
        requested_episode_number=req_ep_num,
        explicit_aspect_requested=explicit_aspect_requested,
        reason=(
            f"Auto Híbrido ({fmt} · {beat_count} bloques · {aspect}{presenter_tag}"
            f"{' · Continuación de serie' if is_season_continuation else ''} · Audio-First)"
        ),
    )


def _detect_narrator_gender(user_prompt: str) -> Literal["female", "male", "neutral"]:
    low = f" {(user_prompt or '').lower()} "
    if any(k in low for k in ("narradora", "voz femenina", "voz de mujer", "presentadora", "profesora")):
        return "female"
    if any(k in low for k in ("narrador", "voz masculina", "voz de hombre", "presentador", "profesor")):
        return "male"
    return "neutral"


_PRODUCTION_DIRECTIVE_RE = re.compile(
    r"(?:,?\s*(?:explicad[oa]|narrad[oa]|hech[oa]|grabado|presentad[oa])?\s*(?:y\s+)?)?"
    r"\b(?:sin\s+m[uú]sica(?:\s+de\s+fondo)?|sin\s+banda\s+sonora|sin\s+efectos(?:\s+de\s+sonido)?|"
    r"sin\s+sfx|sin\s+portada|sin\s+intro|sin\s+car[aá]tula|solo\s+voz|"
    r"(?:con|usa(?:ndo)?)\s+mi\s+(?:propia\s+)?voz|"
    r"(?:con\s+la\s+voz(?:\s+de)?|usa(?:ndo)?\s+la\s+voz(?:\s+de)?)\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_-]+(?:\s+[A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9_-]+)?|"
    r"sin\s+subt[ií]tulos?|no\s+subt[ií]tulos?|con\s+subt[ií]tulos?|"
    r"sin\s+wan|modo\s+ligero|(?:en\s+)?formato\s+(?:vertical|horizontal|9:16|16:9)|"
    r"(?:en\s+|con\s+)?picture[- ]in[- ]picture|(?:en\s+|con\s+)?pip)\b",
    re.IGNORECASE,
)

_SIN_MUSICA_NI_RE = re.compile(
    r"\bsin\s+(?:m[uú]sica(?:\s+de\s+fondo)?|banda\s+sonora|subt[ií]tulos?)\s+ni\s+",
    re.IGNORECASE,
)


def strip_production_directives_for_script(text: str) -> str:
    """Remove studio/technical audio or format directives so the narrator never speaks them aloud."""
    out = _SIN_MUSICA_NI_RE.sub("sin ", text or "")
    out = _PRODUCTION_DIRECTIVE_RE.sub(" ", out)
    out = re.sub(r"\s*,\s*(?=[.,!?]|$)", "", out)
    out = re.sub(r"\s+([.,!?])", r"\1", out)
    out = re.sub(r",\s*,+", ", ", out)
    out = re.sub(r"\s+", " ", out).strip(" ,;-")
    return out


def _sanitize_narration_es(text: str) -> str:
    cleaned = re.sub(
        r"\[[^\]]+\]|\([^)]*(?:música|musica|pausa|efecto|voz|plano)[^)]*\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    cleaned = strip_production_directives_for_script(cleaned)
    # Replace em-dashes/semicolons that can trigger early pauses or skips in Spanish TTS
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)
    cleaned = cleaned.replace(";", ",")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"\'«»')
    # Keep each narration beat concise (<= 24 words) so Spanish TTS stays crisp and unclipped
    tokens = cleaned.split(" ")
    if len(tokens) > 24:
        clipped = " ".join(tokens[:24]).rstrip(",:")
        if not clipped.endswith((".", "!", "?")):
            clipped += "."
        cleaned = clipped
    return cleaned


def _trim_word_boundary(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut or clean[:max_chars]


_CAMERAS: tuple[CameraMotionKind, ...] = ("zoom_in", "pan_right", "zoom_out", "pan_left", "drift", "pan_up")


def _default_delivery_for_beat(idx_b: int, total: int) -> DeliveryMode:
    """Return a natural human emotional arc across beats (fast hook -> clarity -> soft truth -> reflection -> warm close)."""
    if idx_b <= 1:
        return "gancho_agil"
    if idx_b >= total:
        return "cierre_cercano"
    middle_arc: tuple[DeliveryMode, ...] = ("enfasis_claro", "suave_confidencial", "calido_reflexivo")
    return middle_arc[(idx_b - 2) % len(middle_arc)]


async def plan_series_episode(
    *,
    client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: SeriesDirectorIntent,
    context_length: int | None = None,
    translation_bridge: LocalTranslationBridge | None = None,
    saved_character: SeriesEntity | None = None,
    saved_set: SeriesEntity | None = None,
    prior_episodes: list[SeriesEpisode] | None = None,
) -> SeriesPlan:
    """Use the local LLM to plan a cohesive Audio-First multi-topic episode blueprint."""
    n = max(3, min(12, int(intent.beat_count)))
    words_per_beat = max(9, min(16, round((intent.target_duration_s / max(n, 1)) * 2.1)))
    narrator_gender = (
        saved_character.gender
        if (saved_character is not None and saved_character.gender != "neutral")
        else _detect_narrator_gender(user_prompt)
    )
    wants_presenter = bool(intent.wants_presenter or saved_character is not None)
    effective_presenter_name = (
        (saved_character.name if saved_character is not None else "")
        or intent.presenter_name
        or ("Presentador" if wants_presenter else "")
    )
    effective_set_name = (saved_set.name if saved_set is not None else "") or intent.set_name

    # Build season continuity context when continuing a multi-episode series
    prior_list = list(prior_episodes or [])
    episode_number = 1
    inherited_series_slug = ""
    inherited_style_en = ""
    continuity_guidance = ""
    if prior_list:
        max_prev = max(ep.episode_number for ep in prior_list)
        episode_number = (
            intent.requested_episode_number
            if (intent.requested_episode_number is not None and intent.requested_episode_number > max_prev)
            else (max_prev + 1)
        )
        inherited_series_slug = prior_list[0].series_slug
        inherited_style_en = prior_list[-1].visual_style_en
        prev_lines = []
        for ep in prior_list[-4:]:
            pts_txt = "; ".join(ep.covered_points[:6]) or ep.topic_summary_es
            prev_lines.append(f"  - Ep {ep.episode_number} ({ep.episode_title or ep.series_title}): {pts_txt}")
        continuity_guidance = (
            f"SEASON CONTINUITY ACTIVE — THIS IS EPISODE {episode_number} OF SERIES '{prior_list[0].series_title}':\n"
            f"Previously covered episodes (DO NOT REPEAT these points):\n"
            + "\n".join(prev_lines)
            + f"\nAdvance the series logically with fresh concepts, deeper steps, or the next chapter. "
            f"Open Beat 1 with a brief natural Spanish continuation hook referencing Episode {episode_number} "
            "without rehashing old explanations. Keep the SAME visual style and tone as prior episodes.\n"
        )

    card_guidance = (
        "Use `kind: \"graphic_card\"` for 1-2 structured beats (such as a clean title/overview card "
        "or step-by-step summary with 2-4 short Spanish bullets in `bullets_es`), and use "
        "`kind: \"illustrated_motion\"` for all rich visual scenarios, environments, demonstrations, "
        "and B-roll scenes."
        if intent.format_kind in ("tutorial", "educational")
        else (
            "Use `kind: \"illustrated_motion\"` for almost all story/topic scenes, and at most 1 "
            "`kind: \"graphic_card\"` if a chapter title or takeaway summary fits naturally."
        )
    )
    presenter_guidance = (
        f"PRESENTER MODE ACTIVE (Host: '{effective_presenter_name}'): "
        "Set Beat 1 `kind` to `\"presenter_full\"` (engaging host hook directly to camera) and "
        f"Beat {n} `kind` to `\"presenter_full\"` (host closing wrap-up). For middle beats (2..{n - 1}), "
        "set `show_pip_presenter: true` so the talking host stays visible in a Picture-in-Picture bubble "
        "while B-roll (`illustrated_motion`) or step cards (`graphic_card`) fill the main frame. "
        "Also populate `presenter_prompt_en` describing a crisp front-facing chest-up studio portrait "
        "of the host looking straight into the lens with a relaxed closed mouth and warm lighting, "
        "and `set_prompt_en` describing the clean studio background."
        if wants_presenter
        else ""
    )
    # Build Creator Persona Roleplay & Niche Channel guidance when character has personality/niche
    persona_guidance = ""
    if saved_character is not None:
        arch = get_persona_archetype(saved_character.persona_archetype)
        scen = get_scenario_preset(saved_character.scenario_preset)
        p_lines: list[str] = []
        if arch is not None:
            p_lines.append(
                f"ARQUETIPO DE PERSONAJE ({arch.label_es}): {arch.speaking_rules_es} "
                f"Ejemplos de su tono: {' / '.join(arch.catchphrases_es[:2])}"
            )
        if saved_character.personality_es.strip():
            p_lines.append(f"IDENTIDAD Y PERSONALIDAD DEL PRESENTADOR: {saved_character.personality_es.strip()}")
        if saved_character.speech_style_es.strip():
            p_lines.append(f"FORMA DE EXPRESARSE / MULETILLAS: {saved_character.speech_style_es.strip()}")
        if saved_character.niche_es.strip():
            p_lines.append(
                f"NICHO ASIGNADO DEL CANAL ({saved_character.platform_target or 'TikTok'}): {saved_character.niche_es.strip()}. "
                "Si el usuario no especificó un subtema concreto, elige un tema nuevo, útil y de alto gancho dentro de este nicho "
                "sin repetir jamás episodios anteriores."
            )
        if scen is not None:
            p_lines.append(f"ESCENARIO HABITUAL DEL PRESENTADOR: {scen.label_es} ({scen.short_desc_es})")
        if p_lines:
            persona_guidance = (
                "CREATOR PERSONA ROLEPLAY (OBLIGATORIO — ADOPTA 100% ESTE PAPEL EN CADA FRASE DE `narration_es`):\n"
                + "\n".join(f"- {ln}" for ln in p_lines)
                + "\nREGLAS DE HABLA HUMANA REAL Y EMOCIÓN DINÁMICA (CRÍTICO PARA CERO TONO IA):\n"
                "- Habla de tú a tú frente a cámara como una persona real en TikTok/Reels, jamás como conferencia ni folleto corporativo.\n"
                "- PROHIBIDO usar frases robóticas o de manual como: 'Hola a todos', 'hoy hablaremos de', 'El primer paso es', 'El segundo paso es', 'Es fundamental', 'En conclusión', 'En este video aprenderás' o 'Espero que te haya servido'.\n"
                "- Arranca directo con un gancho humano ágil en primera/segunda persona (ej. '¡Escúchame un segundo!', '¿Alguna vez notaste esto?', 'Nadie te dice esta parte...').\n"
                "- CUIDA LAS PAUSAS Y LA EMOCIÓN: alterna frases ágiles con signos expresivos (`¡...!`, `¿...?`) y frases suaves con pausas naturales usando comas (`, `) para bajar el ritmo cuando confieses algo íntimo o importante.\n"
                "- VARÍA `delivery` ENTRE BLOQUES (NUNCA plano ni igual en todos): usa `gancho_agil` (rápido y enganchador), `suave_confidencial` (voz más baja, íntima y suave), `enfasis_claro` (firme y directo), `calido_reflexivo` (pausado y cercano) y `cierre_cercano` (despedida cálida).\n"
                "- Español latino cotidiano limpio, bien articulado (sin siglas en inglés como OMG/OK/WTF, sin comillas simples ni dobles dentro de `narration_es`, sin puntos suspensivos excesivos).\n"
            )

    if saved_character is not None and saved_character.visual_prompt_en:
        presenter_guidance += f" SAVED HOST APPEARANCE TO KEEP: {saved_character.visual_prompt_en}."
    if saved_set is not None and saved_set.visual_prompt_en:
        presenter_guidance += f" SAVED STUDIO/SET TO KEEP: {saved_set.visual_prompt_en}."

    hero_guidance = (
        "Set Beat 1 `kind` to `\"hero_video\"` for an eye-catching animated opening hook."
        if intent.include_hero_hook
        else (
            "Do NOT use `hero_video` — use `presenter_full`, `illustrated_motion`, and `graphic_card`."
            if wants_presenter
            else "Do NOT use `hero_video` — use ONLY `illustrated_motion` and `graphic_card` for ultra-fast low-VRAM rendering."
        )
    )

    system_prompt = (
        "You are the Executive Showrunner & Educational Video Director inside KRONOS STUDIO.\n"
        f"Plan a cohesive {n}-beat {intent.format_kind} video episode (~{int(intent.target_duration_s)}s, "
        f"aspect {intent.aspect_ratio}) matching EVERY topic, step, or scenario the user asked for.\n"
        f"{continuity_guidance}"
        f"{persona_guidance}"
        f"{card_guidance}\n"
        f"{presenter_guidance}\n"
        f"{hero_guidance}\n\n"
        "STRICT RULES:\n"
        f"1. Create EXACTLY {n} ordered beats (index 1..{n}) flowing naturally from Hook -> Main Topics/Scenes -> Closing.\n"
        f"2. `narration_es` MUST be natural, punchy spoken SPANISH ({words_per_beat} words max, "
        "1-2 short clear sentences with natural breath commas `,`, periods `.`, and expressive `¿...?` / `¡...!` "
        "where emotion calls for it — NO em-dashes, NO quotation marks, NO brackets, NO markdown). "
        "Assign each beat an expressive `delivery` (`gancho_agil`, `suave_confidencial`, `enfasis_claro`, "
        "`calido_reflexivo`, `cierre_cercano`) varying energy, speed, and softness across beats so the voice "
        "sounds genuinely human and never monotone. "
        "NEVER mention technical, audio, or formatting directives in `narration_es`, `title_es`, or `bullets_es` "
        "(NEVER say 'sin música', 'sin banda sonora', 'solo voz', 'sin subtítulos', 'sin Wan', '9:16', '16:9', or 'PiP').\n"
        "3. `title_es` MUST be a punchy short SPANISH header (2-5 words, max 38 chars) for that beat.\n"
        "4. CRITICAL RULE FOR GRAPHICS/CODE/STATS/COMPARISONS: NEVER put code editors, Python scripts, "
        "bar charts, graphs, labeled diagrams, or A-vs-B split-screens inside `illustrated_motion` "
        "(diffusion image models garble text and code). Whenever a beat compares two concepts, shows a "
        "statistic/percentage, shows a numbered workflow, or shows code/commands, you MUST set "
        "`kind: \"graphic_card\"` and pick the best `card_template`:\n"
        "   - `comparison`: two-column A vs B / Myth vs Fact / Before vs After; set `card_data`: "
        '{"left_title":"...","left_items":["..."],"right_title":"...","right_items":["..."]}\n'
        "   - `steps`: connected 1->2->3->4 process timeline using `bullets_es` (2-4 crisp Spanish steps)\n"
        "   - `stat`: giant animated number/KPI; set `card_data`: "
        '{"stat_value":"80%","stat_label":"<short Spanish context>","stat_percent":80}\n'
        "   - `code`: dark IDE/terminal snippet for coding/tech tutorials; set `card_data`: "
        '{"code_filename":"ejemplo.py","code_lines":["line1","line2","line3"]}\n'
        "   - `bullets`: classic numbered takeaways using `bullets_es` (2-4 crisp Spanish points, max 44 chars each).\n"
        "   For `illustrated_motion` / `presenter_full` beats, `bullets_es` can be empty `[]`.\n"
        "5. `visual_prompt_en` MUST be 30-60 words of vivid, concrete 100% ENGLISH visual photography/cinematography "
        "describing ONLY the pure subject, environment, lighting, and camera framing for that beat — "
        "NEVER include on-screen text, captions, watermarks, Spanish words, or ANY picture-in-picture, "
        "corner bubble, inset host, webcam overlay, or cartoon professor (the real presenter PiP is composited separately).\n"
        "6. Keep a unified `visual_style_en` palette/look across all beats while changing scenarios cleanly as topics progress.\n"
        "7. `music_prompt_en` MUST be a concise English instrumental underscore prompt (no vocals).\n"
        "8. Output ONLY ONE valid JSON object with NO markdown fences and NO extra commentary.\n\n"
        "REQUIRED JSON SCHEMA:\n"
        '{"series_title_es":"<short Spanish title>","visual_style_en":"<unified English look & lighting>",'
        '"presenter_prompt_en":"<front-facing chest-up studio portrait in English if presenter mode, else empty>",'
        '"set_prompt_en":"<studio/set backdrop in English if presenter mode, else empty>",'
        '"music_prompt_en":"<English instrumental background music description>",'
        '"assistant_reply_es":"<1 concise Spanish sentence summarizing the planned episode>",'
        '"reasoning_es":"<1 short Spanish sentence explaining structure & pacing>",'
        '"beats":[{"index":1,"kind":"presenter_full|illustrated_motion|graphic_card|hero_video",'
        '"card_template":"bullets|comparison|steps|stat|code","card_data":{},'
        '"show_pip_presenter":false,"delivery":"gancho_agil|suave_confidencial|enfasis_claro|calido_reflexivo|cierre_cercano",'
        '"title_es":"<short Spanish header>","narration_es":"<natural Spanish voiceover>",'
        '"bullets_es":["<optional bullet>"],"visual_prompt_en":"<concrete English visual scene>",'
        '"camera_motion":"zoom_in|zoom_out|pan_left|pan_right|pan_up|drift"}]}'
    )

    clean_brief = strip_production_directives_for_script(user_prompt) or user_prompt.strip()
    user_msg = clean_brief
    if (
        translation_bridge is not None
        and translation_bridge.detect_capabilities().get("available")
        and not looks_like_english_only(user_msg)
    ):
        en_hint, _ = await translation_bridge.es_to_en(user_msg)
        if en_hint and en_hint != user_msg:
            user_msg = f"Original Spanish request: {user_msg}\nEnglish reference brief: {en_hint}"

    messages = [
        ChatMessageInput(role="system", content=system_prompt),
        ChatMessageInput(role="user", content=user_msg),
    ]
    use_json_mode = client.provider == "ollama"
    token_budget = min(3072, max(1200, n * 240))

    raw_obj: dict[str, Any] | None = None
    try:
        resp = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.35,
            max_tokens=token_budget,
            context_length=context_length,
            json_mode=use_json_mode,
        )
        raw_obj = extract_json_object(resp.content)
    except (LLMError, ValueError):
        raw_obj = None

    beats_out: list[SeriesBeat] = []
    style_en = (
        inherited_style_en
        or "clean cinematic 35mm documentary photography, crisp lighting, rich natural colors, shallow depth of field"
    )
    series_title = prior_list[0].series_title if prior_list else "Episodio KRONOS"
    presenter_prompt_en = saved_character.visual_prompt_en if saved_character is not None else ""
    set_prompt_en = saved_set.visual_prompt_en if saved_set is not None else ""
    music_en = (
        "modern warm ambient documentary underscore, soft analog synth pads and subtle rhythmic pulse, "
        "instrumental only, no vocals"
    )
    reply_es = ""
    reasoning_es = ""

    if isinstance(raw_obj, dict):
        series_title = str(raw_obj.get("series_title_es") or "").strip()[:70] or series_title
        style_cand = str(raw_obj.get("visual_style_en") or "").strip()
        if style_cand and validate_english_visual_prompt(style_cand) is None:
            style_en = style_cand[:260]
        if not presenter_prompt_en:
            pres_cand = str(raw_obj.get("presenter_prompt_en") or "").strip()
            if pres_cand and validate_english_visual_prompt(pres_cand) is None:
                presenter_prompt_en = pres_cand[:320]
        if not set_prompt_en:
            set_cand = str(raw_obj.get("set_prompt_en") or "").strip()
            if set_cand and validate_english_visual_prompt(set_cand) is None:
                set_prompt_en = set_cand[:240]
        mus_cand = str(raw_obj.get("music_prompt_en") or "").strip()
        if mus_cand and validate_english_visual_prompt(mus_cand) is None:
            music_en = mus_cand[:240]
        reply_es = str(raw_obj.get("assistant_reply_es") or "").strip()
        reasoning_es = str(raw_obj.get("reasoning_es") or "").strip()

        raw_beats = raw_obj.get("beats")
        if isinstance(raw_beats, list):
            for idx_b, item in enumerate(raw_beats[:n], start=1):
                if not isinstance(item, dict):
                    continue
                narration = _sanitize_narration_es(str(item.get("narration_es") or ""))
                if len(narration) < 4:
                    continue
                kind_raw = str(item.get("kind") or "illustrated_motion").strip().lower()
                if kind_raw not in ("illustrated_motion", "graphic_card", "hero_video", "presenter_full"):
                    kind_raw = "illustrated_motion"
                if kind_raw == "presenter_full" and not wants_presenter:
                    kind_raw = "illustrated_motion"
                if kind_raw == "hero_video" and (not intent.include_hero_hook or idx_b > 1):
                    kind_raw = "illustrated_motion"
                cam_raw = str(item.get("camera_motion") or "").strip().lower()
                if cam_raw not in _CAMERAS:
                    cam_raw = _CAMERAS[(idx_b - 1) % len(_CAMERAS)]

                title = _trim_word_boundary(str(item.get("title_es") or f"Parte {idx_b}"), 44)
                raw_bullets = item.get("bullets_es")
                bullets: list[str] = []
                if isinstance(raw_bullets, list):
                    bullets = [_trim_word_boundary(str(b), 52) for b in raw_bullets if str(b).strip()][:4]

                tpl_raw = str(item.get("card_template") or "bullets").strip().lower()
                if tpl_raw not in ("bullets", "comparison", "steps", "stat", "code"):
                    tpl_raw = "bullets"
                raw_cd = item.get("card_data")
                card_data: dict[str, Any] = dict(raw_cd) if isinstance(raw_cd, dict) else {}
                vis_en = str(item.get("visual_prompt_en") or "").strip()

                # Deterministic promotion: never send code editors, labeled diagrams, bar charts,
                # or A-vs-B split-screens to diffusion image generation (prevents garbled AI text).
                beat_signal = f" {title.lower()} {narration.lower()} {vis_en.lower()} {' '.join(b.lower() for b in bullets)} "
                if kind_raw == "illustrated_motion":
                    if any(
                        k in beat_signal
                        for k in (
                            "code editor",
                            "python script",
                            "ejemplo en python",
                            "ejemplo de código",
                            "ejemplo de codigo",
                            "código python",
                            "codigo python",
                            "terminal window",
                            "command line",
                            "code snippet",
                        )
                    ):
                        kind_raw = "graphic_card"
                        tpl_raw = "code"
                    elif any(
                        k in beat_signal
                        for k in (
                            "split screen",
                            "split-screen",
                            " vs ",
                            " versus ",
                            "comparación",
                            "comparacion",
                            "diferencia entre",
                            "mito y realidad",
                            "antes y después",
                            "antes y despues",
                        )
                    ):
                        kind_raw = "graphic_card"
                        tpl_raw = "comparison"
                    elif any(
                        k in beat_signal
                        for k in ("bar chart", "gráfico de barras", "grafico de barras", "estadística", "estadistica")
                    ) or re.search(r"\b\d+\s*%", beat_signal):
                        kind_raw = "graphic_card"
                        tpl_raw = "stat"

                if kind_raw == "graphic_card":
                    # Smart template inference when LLM left default "bullets" on comparison/step/code/stat content
                    combined_low = f" {title.lower()} {narration.lower()} {' '.join(b.lower() for b in bullets)} "
                    if tpl_raw == "bullets":
                        if any(k in combined_low for k in (" vs ", " versus ", "comparaci", "mito y realidad", "antes y despu", "diferencia entre")):
                            tpl_raw = "comparison"
                        elif any(k in combined_low for k in ("código", "codigo", "python", "javascript", "terminal", "comando", "git ", "docker ")):
                            tpl_raw = "code"
                        elif re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|x|×|km/s|mil|millones)\b", combined_low):
                            tpl_raw = "stat"
                        elif intent.format_kind == "tutorial" and len(bullets) >= 2:
                            tpl_raw = "steps"

                    # Ensure promoted comparison / code / stat cards always have clean structured card_data
                    if tpl_raw == "comparison" and not (
                        card_data.get("left_title") and card_data.get("right_title")
                    ):
                        vs_pat = re.compile(
                            r"\b([A-Za-zÁÉÍÓÚÜÑ0-9]+(?:\s+[A-Za-zÁÉÍÓÚÜÑ0-9]+){0,2}?)\s+"
                            r"(?:vs\.?|versus)\s+([A-Za-zÁÉÍÓÚÜÑ0-9]+(?:\s+[A-Za-zÁÉÍÓÚÜÑ0-9]+){0,2})\b",
                            re.IGNORECASE,
                        )
                        vs_m = vs_pat.search(title) or vs_pat.search(series_title) or vs_pat.search(narration)
                        if vs_m:
                            card_data.setdefault("left_title", vs_m.group(1).strip(" .,;:!?¡¿")[:24])
                            card_data.setdefault("right_title", vs_m.group(2).strip(" .,;:!?¡¿")[:24])
                        if not card_data.get("left_items") or not card_data.get("right_items"):
                            clauses = [
                                _trim_word_boundary(c, 42)
                                for c in re.split(r"\s+(?:mientras(?:\s+que)?|pero|y\s+la|y\s+el)\s+|[,;.]", narration, flags=re.IGNORECASE)
                                if len(c.strip()) >= 8
                            ]
                            if len(clauses) >= 2:
                                card_data.setdefault("left_items", [clauses[0]])
                                card_data.setdefault("right_items", [clauses[1]])
                    elif tpl_raw == "code" and not card_data.get("code_lines"):
                        if "python" in beat_signal and "ram" in beat_signal:
                            card_data.setdefault("code_filename", "memoria_ram.py")
                            card_data["code_lines"] = [
                                "# Carga datos activos en RAM",
                                "datos = [i * 2 for i in range(10000)]",
                                "total = sum(datos)",
                                'print("Acceso rapido:", total)',
                            ]
                        elif "python" in beat_signal:
                            card_data.setdefault("code_filename", "ejemplo.py")
                            card_data["code_lines"] = [
                                "# Ejemplo practico en Python",
                                "def procesar(datos):",
                                "    return [x * 2 for x in datos]",
                                'print(procesar([1, 2, 3]))',
                            ]
                        else:
                            card_data.setdefault("code_filename", "ejemplo.txt")
                            card_data["code_lines"] = bullets[:4] or ["# Ejemplo practico", title]
                    if not bullets and tpl_raw in ("bullets", "steps"):
                        parts = [p.strip() for p in re.split(r"[.;:]+", narration) if len(p.strip()) >= 6]
                        bullets = [_trim_word_boundary(p, 52) for p in parts[:3]] or [title]

                if kind_raw == "illustrated_motion" and vis_en:
                    # Strip any leaked PiP/corner-host/inset descriptions so B-roll stays 100% clean full-bleed photography
                    vis_en = re.sub(
                        r",?\s*\b(?:with\s+(?:a\s+)?)?(?:picture[- ]in[- ]picture|pip\b|inset\s+(?:box|portrait|host|presenter|video)|"
                        r"webcam\s+overlay|corner\s+(?:bubble|portrait|inset|host)|"
                        r"(?:presenter|host|professor|avatar)\s+in\s+(?:the\s+)?(?:bottom|top|right|left|corner)[^.,;]*|"
                        r"cartoon\s+(?:professor|host|presenter)[^.,;]*)",
                        "",
                        vis_en,
                        flags=re.IGNORECASE,
                    ).strip(" ,.")
                if not vis_en or validate_english_visual_prompt(vis_en) is not None:
                    if translation_bridge is not None and translation_bridge.detect_capabilities().get("available"):
                        tr_vis, _ = await translation_bridge.es_to_en(f"{title}. {narration}")
                        vis_en = f"Cinematic editorial scene illustrating {tr_vis}, {style_en}, clean frame with no text."
                    else:
                        vis_en = f"Cinematic editorial visual scene for chapter {idx_b}, {style_en}, clean frame with no text."
                elif style_en.split(",")[0].lower() not in vis_en.lower():
                    vis_en = f"{vis_en.rstrip('.')}. {style_en}, clean frame with no text or captions."

                deliv_raw = str(item.get("delivery") or "").strip().lower()
                deliv_val: DeliveryMode = (
                    deliv_raw  # type: ignore[assignment]
                    if deliv_raw in _VALID_DELIVERIES
                    else _default_delivery_for_beat(idx_b, n)
                )
                beats_out.append(
                    SeriesBeat(
                        index=idx_b,
                        kind=kind_raw,  # type: ignore[arg-type]
                        card_template=tpl_raw,  # type: ignore[arg-type]
                        card_data=card_data,
                        title_es=title,
                        narration_es=narration,
                        bullets_es=bullets,
                        visual_prompt_en=vis_en,
                        camera_motion=cam_raw,  # type: ignore[arg-type]
                        show_pip_presenter=bool(item.get("show_pip_presenter")) and wants_presenter,
                        delivery=deliv_val,
                    )
                )

    # Deterministic safe fallback if local LLM failed to produce >= 2 valid beats
    if len(beats_out) < 2:
        topic_short = re.sub(r"\s+", " ", clean_brief)[:80]
        beats_out = [
            SeriesBeat(
                index=1,
                kind="graphic_card",
                title_es="Introducción",
                narration_es=f"Hoy exploramos paso a paso: {topic_short}.",
                bullets_es=["Concepto principal", "Escenarios clave", "Resumen práctico"],
                visual_prompt_en=f"Modern sleek studio presentation backdrop, {style_en}, no text.",
                camera_motion="zoom_in",
            ),
            SeriesBeat(
                index=2,
                kind="illustrated_motion",
                title_es="Desarrollo",
                narration_es="Veamos cómo se construye cada elemento en la práctica con claridad y detalle.",
                bullets_es=[],
                visual_prompt_en=f"Detailed cinematic demonstration scene, {style_en}, clean frame with no text.",
                camera_motion="pan_right",
            ),
            SeriesBeat(
                index=3,
                kind="illustrated_motion",
                title_es="Conclusión",
                narration_es="Aplicando estos principios lograrás resultados claros y profesionales.",
                bullets_es=[],
                visual_prompt_en=f"Inspiring closing wide cinematic view, golden lighting, {style_en}, no text.",
                camera_motion="zoom_out",
            ),
        ]

    # Ensure every narration line is in Spanish (translate if an English-only model replied in English)
    if translation_bridge is not None and translation_bridge.detect_capabilities().get("available"):
        for beat in beats_out:
            if looks_like_english_only(beat.narration_es) or looks_predominantly_english(beat.narration_es):
                es_nar, _ = await translation_bridge.en_to_es(beat.narration_es)
                if es_nar:
                    beat.narration_es = _sanitize_narration_es(es_nar)
            if beat.title_es and (looks_like_english_only(beat.title_es) or looks_predominantly_english(beat.title_es)):
                es_t, _ = await translation_bridge.en_to_es(beat.title_es)
                if es_t:
                    beat.title_es = es_t[:48]
        if reply_es and (looks_like_english_only(reply_es) or looks_predominantly_english(reply_es)):
            reply_es, _ = await translation_bridge.en_to_es(reply_es)
        if reasoning_es and (looks_like_english_only(reasoning_es) or looks_predominantly_english(reasoning_es)):
            reasoning_es, _ = await translation_bridge.en_to_es(reasoning_es)

    if not reply_es or looks_predominantly_english(reply_es):
        reply_es = (
            f"Episodio '{series_title}' listo en {len(beats_out)} bloques sincronizados con voz, "
            f"escenarios visuales y gráficos ({intent.aspect_ratio})."
        )
    if not reasoning_es or looks_predominantly_english(reasoning_es):
        reasoning_es = (
            f"Flujo híbrido Audio-First ({len(beats_out)} bloques): narración primero, visuales "
            "ajustados al milisegundo con consumo mínimo de VRAM."
        )

    # Guarantee beat indices are strictly 1..K, ensure dynamic delivery variety, and enforce Presenter Full + PiP
    for idx_i, b in enumerate(beats_out, start=1):
        b.index = idx_i
    if len(beats_out) >= 3 and len({b.delivery for b in beats_out}) <= 1:
        for idx_i, b in enumerate(beats_out, start=1):
            b.delivery = _default_delivery_for_beat(idx_i, len(beats_out))

    if wants_presenter and beats_out:
        if beats_out[0].kind != "hero_video" or not intent.include_hero_hook:
            beats_out[0].kind = "presenter_full"
            beats_out[0].show_pip_presenter = False
        if len(beats_out) >= 3:
            beats_out[-1].kind = "presenter_full"
            beats_out[-1].show_pip_presenter = False
        for mid in beats_out[1:-1]:
            if mid.kind != "presenter_full":
                mid.show_pip_presenter = True
            else:
                mid.show_pip_presenter = False

        # Anchor a Ditto-TalkingHead-safe, natural front-facing portrait prompt (smartphone realism for TikTok/Creator Personas!)
        if saved_character is not None and (saved_character.scenario_preset or saved_character.persona_archetype) and not saved_character.visual_prompt_en:
            presenter_prompt_en = build_creator_portrait_prompt(
                name=saved_character.name,
                gender=narrator_gender,
                persona_archetype=saved_character.persona_archetype,
                scenario_preset=saved_character.scenario_preset,
                appearance_hint_en="",
            )
        elif not presenter_prompt_en and intent.aspect_ratio == "9:16":
            presenter_prompt_en = build_creator_portrait_prompt(
                name=effective_presenter_name,
                gender=narrator_gender,
                persona_archetype=(saved_character.persona_archetype if saved_character is not None else ""),
                scenario_preset=(saved_character.scenario_preset if saved_character is not None else "cuarto_creador"),
                appearance_hint_en="",
            )
        else:
            set_bg = set_prompt_en or "modern warm architectural studio backdrop with soft bookshelf and subtle depth of field"
            host_gender_phrase = (
                "charismatic young adult woman host wearing smart modern studio attire"
                if narrator_gender == "female"
                else (
                    "charismatic adult man host wearing smart modern studio attire"
                    if narrator_gender == "male"
                    else "charismatic modern educational host wearing clean smart studio attire"
                )
            )
            base_host = presenter_prompt_en or f"{host_gender_phrase} in {set_bg}"
            # Strip open-tooth smiling cues so Ditto/MuseTalk always starts from calm closed lips
            base_host = re.sub(
                r"\b(?:warm[- ]smiling|broadly\s+smiling|smiling\s+widely|wide\s+smile|big\s+smile|grinning|smiling|showing\s+teeth)\b",
                "calm friendly expression",
                base_host,
                flags=re.IGNORECASE,
            )
            if "closed mouth" not in base_host.lower() and "closed lips" not in base_host.lower():
                lead = (
                    base_host.rstrip(".")
                    if re.match(r"^(?:front[- ]facing|chest[- ]up|head[- ]and[- ]shoulders|studio\s+portrait|portrait\s+of|candid\s+authentic)\b", base_host.strip(), re.IGNORECASE)
                    else f"Front-facing chest-up studio portrait of {base_host.rstrip('.')}"
                )
                base_host = (
                    f"{lead}, "
                    "looking directly into the camera lens, centered face, calm friendly expression "
                    "with relaxed closed mouth, clear unobstructed chin and lips, soft even frontal "
                    f"studio key light, {set_bg}, photorealistic 50mm broadcast portrait, clean frame with no text."
                )
            presenter_prompt_en = base_host

    default_series_slug = (
        f"canal_{saved_character.slug}"
        if (saved_character is not None and (saved_character.niche_es or saved_character.persona_archetype))
        else slugify_entity_name(series_title)
    )

    return SeriesPlan(
        series_title_es=series_title,
        series_slug=inherited_series_slug or default_series_slug,
        episode_number=episode_number,
        visual_style_en=style_en,
        narrator_gender=narrator_gender,
        wants_presenter=wants_presenter,
        presenter_name=effective_presenter_name,
        presenter_prompt_en=presenter_prompt_en,
        set_name=effective_set_name,
        set_prompt_en=set_prompt_en,
        music_prompt_en=music_en,
        wants_music=intent.wants_music,
        wants_sfx=intent.wants_sfx,
        wants_subtitles=intent.wants_subtitles,
        wants_thumbnail=intent.wants_thumbnail,
        wants_cover_intro=intent.wants_cover_intro,
        aspect_ratio=intent.aspect_ratio,
        assistant_reply_es=reply_es,
        reasoning_es=reasoning_es,
        beats=beats_out,
    )
