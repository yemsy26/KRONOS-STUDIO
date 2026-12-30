"""Prompt translator converting user instructions (+ optional image) into validated FLUX.1 Kontext plans."""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any, Literal

from PIL import Image
from pydantic import ValidationError

from backend.core.profiles import (
    FLUX_TURBO_FAST_STEPS,
    VIDEO_I2V_CFG,
    VIDEO_I2V_MIN_STEPS_CHARACTER,
    VIDEO_I2V_MIN_STEPS_FAST,
    VIDEO_I2V_SHIFT,
    AspectKind,
    GenerationProfile,
    QualityPresetId,
    VideoAspectKind,
    get_profile,
    get_quality_preset,
    get_sdxl_recipe,
    get_video_recipe,
    get_z_image_recipe,
    resolve_preset_resolution,
    snap_video_dimension,
    snap_video_frames,
)
from backend.image_engine.edit_guard import classify_edit_target
from backend.image_engine.mask_utils import validate_auto_mask_boxes
from backend.llm.agent_guard import (
    AUTO_PROFILE_ID,
    SINGLE_SUBJECT_NEGATIVE_GUARDS,
    PromptIntentSpec,
    SceneEffectSpec,
    analyze_prompt_intent,
    audit_prompt_hallucinations,
    audit_video_scene_coherence,
    detect_llm_refusal,
    detect_scene_effects,
    enforce_costume_swap_blueprint,
    is_global_image_edit,
    looks_like_english_only,
    looks_predominantly_english,
    normalize_user_prompt,
    resolve_auto_anatomy_plan,
    resolve_auto_profile,
    resolve_recognizable_concept_hints,
    sanitize_spanish_proofread,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    DetailerMode,
    GenerationParams,
    ImageEngineId,
    ModalityId,
    PromptPlan,
    PromptTranslationError,
    VideoEngineId,
    strip_thinking_tags,
)
from backend.llm.translation_bridge import LocalTranslationBridge

VIDEO_NEGATIVE_BASELINE = (
    "static image, frozen frame, still photo, blurry, low quality, overexposed, jpeg artifacts, "
    "morphing limbs, deformed hands, extra fingers, extra toes, flickering, jitter, distorted face, "
    "unnatural motion, choppy movement, watermark, text, subtitles, captions, overlaid text"
)
_EXPLICIT_VISIBLE_TEXT_RE = re.compile(
    r"\b(?:"
    r"subt[íi]tulos?|cartel(?:es)?|letreros?|p[óo]ster(?:s)?|logos?|banners?|"
    r"texto\s+en\s+pantalla|con\s+texto|t[íi]tulo\s+en\s+pantalla|"
    r"escrito\s+en|texto\s+escrito|"
    r"on-screen\s+text|subtitles|captions"
    r")\b",
    re.IGNORECASE,
)
_QUOTED_DIALOGUE_RE = re.compile(
    r'(?:"[^"\n]{2,}"|«[^»\n]{2,}»|“[^”\n]{2,}”|(?<=[:\s])\'[^\'\n]{4,}\')'
)
_NARRATOR_CLAUSE_RE = re.compile(
    r"\b(?:(?:un|una|el|la)\s+)?(?:narrador(?:a)?|locutor(?:a)?|voz\s+en\s+off|voiceover)"
    r"(?:\s+(?:con\s+(?:voz\s+)?\w+|en\s+off|grave|suave|épica|epica|profunda|masculina|femenina|documental)){0,4}"
    r"(?:\s+(?:dice|narra|explica|cuenta|habla|diciendo)(?:\s+en\s+off)?)?\s*[:,]?",
    re.IGNORECASE,
)
_SPEAKING_VERB_TAIL_RE = re.compile(
    r"\b(?:diciendo|dice|dicen|diga|digan|susurra(?:ndo)?|grita(?:ndo)?|exclama(?:ndo)?|responde|speaking|saying)\b(?:\s+(?:con\s+\w+|en\s+\w+|suavemente|firmemente|calmadamente|softly|firmly|calmly|but|and))*[:\s]*$",
    re.IGNORECASE,
)
_ENGLISH_SPOKEN_QUOTE_RE = re.compile(
    r"(?:while\s+)?(?:speaking|saying|whispering|shouting|narrating)[^.,;:\n]*:\s*['\"“«][^'\"”»]{2,}['\"”»]",
    re.IGNORECASE,
)
_WAN_LIP_FLAPPING_RE = re.compile(
    r"\b(?:(?:while\s+|as\s+(?:she|he|they)\s+)?(?:speaking|talking|saying\s+words?|mouthing\s+words?|"
    r"moving\s+(?:her|his|their)\s+lips|opening\s+(?:her|his|their)\s+mouth\s+to\s+speak|"
    r"delivering\s+(?:a\s+)?(?:line|dialogue|speech)|speaks|talks))"
    r"(?:\s+(?:softly|firmly|calmly|quietly|intensely|directly|naturally|slowly|steadily|"
    r"with\s+(?:calm\s+|firm\s+|quiet\s+|determined\s+|serious\s+)?(?:intensity|conviction|resolve|composure|authority|voice|emotion)|"
    r"(?:to|into|toward)\s+(?:the\s+)?camera)){0,4}",
    re.IGNORECASE,
)
_FROZEN_DROPLETS_RE = re.compile(
    r"\b(?:(?:tiny|glistening|shiny|heavy|sparkling|beaded)\s+)?"
    r"(?:raindrops?|water\s+droplets?|beads?\s+of\s+water|water\s+beads?)\s+"
    r"(?:cling(?:ing|s)?\s+to|beading\s+on|covering|dotted\s+across|on|across)\s+"
    r"(?:her|his|their|the)?\s*(?:skin|face|forehead|cheeks?|body|arms?|shoulders?|hair|coat|jacket|trench\s+coat|clothes|clothing)\b",
    re.IGNORECASE,
)
_ASPECT_OVERRIDE_MAP: dict[str, Literal["square", "portrait", "landscape"]] = {
    "16:9": "landscape",
    "landscape": "landscape",
    "horizontal": "landscape",
    "4:3": "landscape",
    "9:16": "portrait",
    "portrait": "portrait",
    "vertical": "portrait",
    "3:4": "portrait",
    "1:1": "square",
    "square": "square",
    "cuadrado": "square",
}


_NEGATED_VISIBLE_TEXT_RE = re.compile(
    r"\b(?:sin|no|ning[uú]n|without|never|avoid)\s+(?:ning[uú]n\s+|any\s+)?"
    r"(?:texto\s+en\s+pantalla|texto|t[íi]tulo(?:s)?(?:\s+en\s+pantalla)?|"
    r"subt[íi]tulos?|letreros?|carteles?|"
    r"on-screen\s+text|text\s+overlay|subtitles?|captions?|bokeh\s+blur\s+or\s+text\s+overlay)\b",
    re.IGNORECASE,
)


def has_explicit_visible_text_request(user_prompt: str) -> bool:
    """Return True only when the user explicitly requests visible signs/logos/subtitles on screen."""
    cleaned = _NEGATED_VISIBLE_TEXT_RE.sub(" ", user_prompt or "")
    return bool(_EXPLICIT_VISIBLE_TEXT_RE.search(cleaned))


def visual_directions(user_prompt: str) -> str:
    """Exclude quoted speech even when the remaining prompt is very short."""
    text = _QUOTED_DIALOGUE_RE.sub(" ", user_prompt or "")
    return _NARRATOR_CLAUSE_RE.sub("", text).strip()


def rain_contact_prompt(user_prompt: str, *, inherited: bool = False, pair: bool = False) -> str:
    visual = visual_directions(user_prompt)
    visual = re.sub(r"\b(?:sonido|ruido|audio|efecto de sonido) de (?:la )?lluvia\b|"
                    r"\brain sounds?\b", "", visual, flags=re.IGNORECASE)
    if re.search(r"\b(?:sin lluvia|no rain|no llueve|deja de llover|bajo techo|desde el interior|"
                 r"ya no llueve|par[aó] de llover|escampa|after the rain|despu[eé]s de la lluvia|"
                 r"rain stops|indoors?|inside|under (?:an? |the )?umbrella|"
                 r"por la ventana|detr[aá]s del cristal|dentro del?|interior del|entran? al|"
                 r"lluvia de (?:estrellas|meteoritos|confeti|p[eé]talos|ideas|fuego)|"
                 r"a cubierto|bajo (?:un |el )?paraguas|tras (?:la |el )?(?:ventana|cristal)|"
                 r"ropa seca|se seca|entra en|entran en|interior de|otra escena|d[ií]a soleado)\b",
                 visual, re.IGNORECASE):
        return ""
    if inherited or re.search(r"\b(?:lluvia|lluvios[oa]|llueve|lloviendo|aguacero|llovizna|rain|rainy|raining|drizzle)\b", visual, re.IGNORECASE):
        strength = "Fine drizzle" if re.search(r"llovizna|lluvia (?:ligera|suave)|drizzle", visual, re.IGNORECASE) else "Falling rain"
        contact = (
            "Left actor: soaked shoulders, wet hair strands against temples. "
            "Right actor: saturated collar and sleeves, wet hair, runoff along the jaw. "
            if pair else "Each exposed subject has damp clumped hair and rain-slick skin. "
        )
        return (f"{strength} in moving backlit streaks throughout every shot. Drops splash off shoulders. " + contact
                + "Dark wet fabric gleams as moving rivulets trace the folds. Maintain saturation. ")
    return ""


def strip_spoken_dialogue_for_visuals(user_prompt: str) -> str:
    """Remove spoken dialogue quotes and narrator cues before visual keyframe/video generation.

    Prevents image/video diffusion models (like Z-Image-Turbo) from burning spoken Spanish lines
    as literal white subtitles onto the frame while preserving the full visual scene description.
    """
    raw = (user_prompt or "").strip()
    if not raw:
        return raw
    if has_explicit_visible_text_request(raw):
        return raw
    cleaned = _NEGATED_VISIBLE_TEXT_RE.sub("", raw)
    cleaned = _QUOTED_DIALOGUE_RE.sub("", cleaned)
    cleaned = _NARRATOR_CLAUSE_RE.sub("", cleaned)
    # Remove dangling speaking intro phrases ("diciendo con calma: ") cleanly without telling Wan 2.2
    # to flap lips silently — dedicated MuseTalk 1.5 Lip-Sync animates exact speech afterward.
    cleaned = re.sub(
        r"\b(?:y\s+)?(?:diciendo|dice|dicen|diga|digan|hablando|habla)\s*(?:en\s+off|con\s+(?:una\s+)?(?:voz\s+\w+|sonrisa|calma|firmeza)|suavemente|firmemente|con\s+naturalidad)?\s*[:,]?\s*(?=[,.;]|$)",
        "con expresión serena y labios cerrados en reposo ",
        cleaned,
        flags=re.IGNORECASE,
    )
    cleaned = re.sub(r"\s*[:;]\s*(?=[,.;]|$)", "", cleaned)
    cleaned = re.sub(r"\s*,\s*,+", ", ", cleaned)
    cleaned = re.sub(r"\s{2,}", " ", cleaned).strip(" ,.;:")
    cleaned = _SPEAKING_VERB_TAIL_RE.sub("", cleaned).strip(" ,.;:")
    return cleaned if len(cleaned) >= 12 else raw


def sanitize_visual_video_prompt(
    prompt: str,
    *,
    allow_text: bool = False,
    include_no_text_clause: bool = True,
    suppress_lip_flapping: bool = False,
) -> str:
    """Remove embedded spoken quotes, frozen-droplet phrases, and (for lip-sync shots) fake Wan lip flapping."""
    out = (prompt or "").strip()
    if not out:
        return out
    if not allow_text:
        out = _ENGLISH_SPOKEN_QUOTE_RE.sub("maintaining the existing gaze", out)
        out = _QUOTED_DIALOGUE_RE.sub("", out)
        # Also remove single-quoted speech clauses like `: 'Ya estoy aquí...'`
        out = re.sub(r":\s*'[^'\n]{3,}'", "", out)
        if not include_no_text_clause:
            # Z-Image-Turbo runs at CFG=1.0: even negated "no text overlay / no subtitles" primes text tokens!
            out = _NEGATED_VISIBLE_TEXT_RE.sub("", out)
    if suppress_lip_flapping:
        out = _WAN_LIP_FLAPPING_RE.sub(
            "maintaining the existing gaze with a calm composed expression and relaxed closed mouth",
            out,
        )
    out = _FROZEN_DROPLETS_RE.sub(
        "light falling rain streaks in the air, naturally damp hair and wet reflective pavement",
        out,
    )
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s{2,}", " ", out).strip(" ,")
    if suppress_lip_flapping and "closed mouth" not in out.lower() and "lips closed" not in out.lower():
        out = f"{out.rstrip('.')}. Calm relaxed closed mouth, natural breathing and subtle eye blinks."
    if (
        not allow_text
        and include_no_text_clause
        and "no subtitles" not in out.lower()
        and "no on-screen text" not in out.lower()
    ):
        out = f"{out.rstrip('.')}. Clean cinematic frame with no subtitles, captions, or on-screen text."
    return out
VIDEO_WIDE_NEGATIVE_GUARDS = (
    "cropped body",
    "close-up crop",
    "cut-off head",
    "cut-off legs",
)
VIDEO_I2V_NEGATIVE_GUARDS = (
    "melted face",
    "distorted eyes",
    "asymmetric eyes",
    "warping geometry",
    "rubbery limbs",
    "morphing character",
    "hallucinated objects",
)
VIDEO_CONTINUATION_NEGATIVE_GUARDS = (
    "scene cut",
    "abrupt transition",
    "jump cut",
    "lighting shift",
    "sudden background change",
)
VIDEO_STATIC_CAMERA_NEGATIVE_GUARDS = (
    "camera shake",
    "handheld jitter",
    "camera movement",
    "panning",
    "zooming",
)
VIDEO_STATIC_BACKGROUND_NEGATIVE_GUARDS = (
    "moving background",
    "shifting background",
    "wobbling environment",
    "background drift",
    "full-frame motion",
)
VIDEO_I2V_CHARACTER_CUES = (
    "personaje",
    "bob esponja",
    "spongebob",
    "mujer",
    "hombre",
    "chica",
    "chico",
    "persona",
    "joven",
    "modelo",
    "niño",
    "niña",
    "anime",
    "bail",
    "danc",
    "sonri",
    "rostro",
    "cara",
    "ojos",
    "cabello",
    "pelo",
    "manos",
    "brazo",
    "cuerpo",
    "character",
    "woman",
    "man",
    "girl",
    "boy",
    "person",
    "portrait",
    "face",
    "smiling",
    "robot",
    "android",
    "cartoon",
    "mascot",
    "creature",
    "hulk",
    "superhéroe",
    "superheroe",
    "superhero",
    "muñeco",
    "muneco",
    "muñeca",
    "muneca",
    "figurine",
    "doll",
)
VIDEO_I2V_DANCE_OR_ACTIVE_CUES = (
    "baile",
    "bailando",
    "bailar",
    "danza",
    "dance",
    "dancing",
    "salta",
    "saltando",
    "jump",
    "jumping",
    "ritmo",
    "gesto",
    "gestos",
    "saluda",
    "saludando",
    "waving",
    "celebrando",
)

EXPLICIT_SQUARE_PATTERNS = (
    "cuadrado",
    "cuadrada",
    "1:1",
    "square",
)
VIDEO_VERTICAL_EXTRA_PATTERNS = (
    "short",
    "shorts",
    "reel",
    "reels",
    "tiktok",
    "stories",
    "historia vertical",
)
VIDEO_WIDE_FRAMING_PATTERNS = (
    "plano general",
    "plano abierto",
    "plano entero",
    "wide shot",
    "full shot",
    "long shot",
    "wide full-body",
)
VIDEO_STANDING_PATTERNS = (
    "de pie",
    "parada",
    "parado",
    "caminando",
    "standing",
    "walking",
)
VIDEO_NO_ZOOM_PATTERNS = (
    "sin acercamiento",
    "sin acercar",
    "sin zoom",
    "no zoom",
    "no acercamiento",
    "no se acerque",
    "cámara fija",
    "camara fija",
    "sin movimiento de cámara",
    "sin movimiento de camara",
    "sin mover la cámara",
    "sin mover la camara",
    "trípode fijo",
    "tripode fijo",
    "static camera",
    "fixed camera",
    "locked camera",
    "locked-off",
    "no camera movement",
    "do not zoom",
    "no close-up",
    "sin primer plano",
)
VIDEO_STATIC_BACKGROUND_EXPLICIT_PATTERNS = (
    "fondo estático",
    "fondo estatico",
    "fondo fijo",
    "fondo inmóvil",
    "fondo inmovil",
    "sin mover el fondo",
    "fondo quieto",
    "static background",
    "stationary background",
    "locked background",
    "still background",
)
VIDEO_CAMERA_NON_MOTION_PHRASES = (
    "mirando a la cámara",
    "mirando a la camara",
    "mira a la cámara",
    "mira a la camara",
    "hacia la cámara",
    "hacia la camara",
    "a la cámara",
    "a la camara",
    "frente a la cámara",
    "frente a la camara",
    "looking at the camera",
    "at the camera",
    "to the camera",
    "toward the camera",
    "towards the camera",
)
VIDEO_CAMERA_MOTION_PATTERNS = (
    "cámara en movimiento",
    "camara en movimiento",
    "movimiento de cámara",
    "movimiento de camara",
    "mueve la cámara",
    "mover la cámara",
    "mueve la camara",
    "mover la camara",
    "recorrido de cámara",
    "recorrido de camara",
    "paneo",
    "paneando",
    "travelling",
    "traveling",
    "seguimiento",
    "siguiendo al",
    "siguiendo a la",
    "sigue al",
    "sigue a la",
    "acercamiento",
    "acercándose",
    "acercandose",
    "acerca la cámara",
    "acerca la camara",
    "alejándose",
    "alejandose",
    "aleja la cámara",
    "aleja la camara",
    "zoom",
    "dolly",
    "dron",
    "drone",
    "toma aérea",
    "toma aerea",
    "vuelo de cámara",
    "vuelo de camara",
    "órbita",
    "orbita",
    "orbitando",
    "cámara gira",
    "camara gira",
    "gira alrededor",
    "girando alrededor",
    "cámara en mano",
    "camara en mano",
    "tracking shot",
    "tracking camera",
    "camera tracking",
    "camera pan",
    "panning",
    "camera tilt",
    "tilting",
    "camera move",
    "camera movement",
    "moving camera",
    "camera drift",
    "camera push",
    "push in",
    "pull back",
    "pull out",
    "crane shot",
    "steadicam",
    "handheld",
    "orbit shot",
    "orbiting",
)
VIDEO_CAMERA_MOTION_RE = re.compile(
    r"\b(?:movimiento\s+(?:\w+\s+)?de\s+c[aá]mara|c[aá]mara\s+(?:lenta\s+)?(?:en\s+movimiento|"
    r"siguiendo|girando|acerc[aá]ndose|alej[aá]ndose|subiendo|bajando|desplaz[aá]ndose|din[aá]mica))\b",
    re.IGNORECASE,
)
VIDEO_DYNAMIC_BACKGROUND_PATTERNS = (
    "olas",
    "oleaje",
    "mar agitad",
    "océano",
    "oceano",
    "río corriendo",
    "rio corriendo",
    "cascada",
    "tormenta",
    "lluvia",
    "lloviendo",
    "nieve cayendo",
    "nevando",
    "ventisca",
    "tráfico",
    "trafico",
    "autos pasando",
    "coches pasando",
    "multitud",
    "navegando",
    "velero",
    "volando sobre",
    "caminando por",
    "corriendo por",
    "fondo en movimiento",
    "entorno en movimiento",
    "escenario en movimiento",
    "paisaje pasando",
    "nubes moviéndose",
    "nubes moviendose",
    "nubes pasando",
    "ocean waves",
    "waves",
    "waterfall",
    "flowing river",
    "rain falling",
    "snow falling",
    "storm",
    "moving background",
    "moving scenery",
    "moving environment",
    "passing traffic",
    "crowd walking",
    "sailing",
    "flying over",
    "driving through",
    "walking along",
    "running through",
)
VIDEO_EXPLICIT_SLOWMO_PATTERNS = (
    "cámara lenta",
    "camara lenta",
    "movimiento lento",
    "muy lento",
    "muy lenta",
    "lentamente",
    "en ralentí",
    "ralentí",
    "ralenti",
    "slow motion",
    "slow-motion",
    "slowmo",
    "slow mo",
)
VIDEO_UNSOLICITED_SLOWMO_RE = re.compile(
    r"\b(?:(?:moving|moves|gliding|glides|rising|rises|flowing|flows|unfolding)\s+)?"
    r"(?:in\s+)?slow[\s-]+motion(?:\s+(?:elegance|grace|style|pace|effect|sweep|drift))?\b",
    re.IGNORECASE,
)
VIDEO_DYNAMIC_LOCOMOTION_PATTERNS = (
    "volando",
    "volar",
    "sale volando",
    "salga volando",
    "salir volando",
    "echa a volar",
    "emprende el vuelo",
    "levanta vuelo",
    "levantando vuelo",
    "alza el vuelo",
    "alzando el vuelo",
    "despega",
    "despegando",
    "despegar",
    "hacia el cielo",
    "al cielo",
    "elevándose",
    "elevandose",
    "se eleva",
    "elevarse",
    "sale corriendo",
    "salga corriendo",
    "corriendo rápido",
    "corriendo rapido",
    "echa a correr",
    "se aleja volando",
    "se aleja corriendo",
    "flying",
    "flies away",
    "flies up",
    "fly away",
    "fly up",
    "takes off",
    "take off",
    "taking off",
    "soaring",
    "lifts off",
    "lifting off",
    "ascends into the sky",
    "running away",
    "sprints away",
)
VIDEO_EXPLICIT_ZOOM_PATTERNS = (
    "acercamiento",
    "acercándose",
    "acercandose",
    "acerca la cámara",
    "acerca la camara",
    "zoom in",
    "zooming in",
    "dolly in",
    "dolly-in",
    "push in",
    "primer plano",
    "close-up",
    "close up",
)
VIDEO_UNSOLICITED_ZOOM_RE = re.compile(
    r"\b(?:slow(?:ly)?\s+|gentle\s+|gradual(?:ly)?\s+|smooth(?:ly)?\s+|subtle\s+)?"
    r"(?:camera\s+)?"
    r"(?:zoom(?:s|ing)?\s+in|dolly[\s-]+in|dollying\s+in|push(?:es|ing)?\s+in|"
    r"moves?\s+closer|approaching\s+close(?:-up)?|close[\s-]+up(?:\s+shot)?)\b",
    re.IGNORECASE,
)
VIDEO_UNSOLICITED_CAMERA_MOTION_RE = re.compile(
    r"(?<!no )(?<!zero )\b(?:(?:slow(?:ly)?|gentle|gently|smooth(?:ly)?|subtle|dynamic|continuous|cinematic)\s+){0,2}"
    r"(?:(?:handheld|tracking|dolly|drone|orbit(?:ing)?|circling|crane|panning|tilting|rotating)\s+)?"
    r"(?:(?:the\s+)?camera\s+(?:(?:slowly|gently|smoothly|gradually|steadily)\s+)?"
    r"(?:drift(?:s|ing)?|pan(?:s|ning)?|tilt(?:s|ing)?|push(?:es|ing)?(?:\s+in)?|"
    r"pull(?:s|ing)?(?:\s+back|\s+out)?|orbit(?:s|ing)?(?:\s+around(?:\s+[\w'-]+){0,3})?|"
    r"circle(?:s|d)?(?:\s+around(?:\s+[\w'-]+){0,3})?|circling(?:\s+around(?:\s+[\w'-]+){0,3})?|"
    r"revolve(?:s|ing)?(?:\s+around(?:\s+[\w'-]+){0,3})?|rotate(?:s|ing)?|"
    r"move(?:s|ment|ing)?|motion|track(?:s|ing)?|follow(?:s|ing)?|glide(?:s|ing)?|sweep(?:s|ing)?)|"
    r"(?:tracking|dolly[\s-]*(?:in|out|back)?|panning|orbit(?:ing)?|circling|drone|crane|handheld)\s+"
    r"(?:shot|motion|movement|camera)|"
    r"handheld\s+motion)\b",
    re.IGNORECASE,
)

HAND_EDIT_CUES = (
    "mano",
    "manos",
    "dedo",
    "dedos",
    "hand",
    "hands",
    "finger",
    "fingers",
)
FOOT_ANATOMY_CUES = (
    "el pie",
    "un pie",
    "su pie",
    "pies",
    "dedo del pie",
    "dedos del pie",
    "dedos de los pies",
    "debo de los pies",
    "tobillo",
    "tobillos",
    "descalza",
    "descalzo",
    "foot",
    "feet",
    "toe",
    "toes",
    "barefoot",
    "ankle",
)
ANATOMY_DEFORMITY_CUES = (
    "mal formado",
    "malformad",
    "deformad",
    "dedos extra",
    "dedo extra",
    "polidactil",
    "anatom",
    "extra fingers",
    "extra toes",
    "malformed",
    "deformed",
    "polydactyly",
    "fused toes",
    "fused fingers",
)

SDXL_UNIVERSAL_NEGATIVE_GUARDS = (
    "lowres",
    "bad anatomy",
    "deformed hands",
    "extra fingers",
    "watermark",
    "signature",
    "jpeg artifacts",
)
SDXL_FULL_BODY_NEGATIVE_GUARDS = (
    "cropped head",
    "headless",
    "out of frame",
    "close-up",
    "cut-off legs",
    "cut-off feet",
    "cropped legs",
    "missing legs",
    "waist-up",
    "thigh-up",
    "knee-up",
    "half body",
    "upper body",
    "severed limbs",
    "disconnected limbs",
    "floating limbs",
    "extra toes",
    "polydactyly",
    "deformed foot",
)
SDXL_FOOT_NEGATIVE_GUARDS = (
    "extra toes",
    "polydactyly",
    "deformed foot",
    "malformed feet",
    "fused toes",
    "missing toes",
)
SDXL_HAND_ANATOMY_NEGATIVE_GUARDS = (
    "extra fingers",
    "polydactyly",
    "fused fingers",
    "mutated hands",
    "malformed hands",
    "deformed fingers",
)
HEAD_FACE_CUES = (
    "full head",
    "head and face",
    "face visible",
    "headroom",
    "head to feet",
    "head to toe",
    "head-to-toe",
)

CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")

FULL_BODY_PATTERNS = (
    "cuerpo completo",
    "cuerpo entero",
    "composición completa del cuerpo",
    "composicion completa del cuerpo",
    "cuerpo en su totalidad",
    "todo el cuerpo",
    "toda la figura",
    "figura completa",
    "plano entero",
    "plano general",
    "de pies a cabeza",
    "pies a cabeza",
    "de la cabeza a los pies",
    "cabeza a los pies",
    "cabeza a pies",
    "full body",
    "full-body",
    "full length",
    "full-length",
    "head to toe",
    "head-to-toe",
    "head to feet",
    "standing full",
    "entire body",
)
FULL_BODY_PORTRAIT_LENS_RE = re.compile(
    r"\b(?:85|105|135|200)\s*mm(?:\s+(?:portrait\s+)?lens)?\b",
    flags=re.IGNORECASE,
)
FULL_BODY_SHALLOW_DOF_RE = re.compile(
    r"\b(?:very\s+)?shallow\s+depth\s+of\s+field\b|\b(?:heavy|creamy)\s+bokeh\b",
    flags=re.IGNORECASE,
)

SPANISH_META_OPENERS = (
    "generaré",
    "generare",
    "voy a generar",
    "aquí tienes",
    "aqui tienes",
    "crea una",
    "creare una",
    "crearé una",
    "imagen de una",
    "imagen de un",
    "una imagen de",
    "un dibujo de",
    "i will generate",
    "here is an image",
    "this image shows",
)
SPANISH_STOPWORDS = {
    "una",
    "unos",
    "unas",
    "los",
    "las",
    "del",
    "con",
    "por",
    "como",
    "pero",
    "para",
    "sobre",
    "hacia",
    "desde",
    "hasta",
    "entre",
    "mientras",
    "playa",
    "chica",
    "mujer",
    "hombre",
    "cuerpo",
    "completo",
    "muñeco",
    "muneco",
    "iluminación",
    "iluminacion",
    "fotografía",
    "fotografia",
    "piel",
    "ropa",
    "realista",
    "conservando",
    "manteniendo",
    "cambia",
    "transforma",
    "realiza",
    "movimiento",
    "movimientos",
    "suavidad",
    "suave",
    "ritmo",
    "preparar",
    "preparando",
    "bailando",
    "cabello",
    "rostro",
    "ojos",
    "manos",
    "esponja",
    "hamburguesa",
}
PHOTO_REALISM_CUES = (
    "photograph",
    "photo",
    "dslr",
    "35mm",
    "50mm",
    "85mm",
    "camera",
    "film",
    "candid",
    "documentary",
    "photorealistic",
)
PostureKind = Literal["standing", "lying", "seated"]

LYING_PATTERNS = (
    "acostada",
    "acostado",
    "tumbada",
    "tumbado",
    "recostada",
    "recostado",
    "echada",
    "echado",
    "en la cama",
    "sobre la cama",
    "en una cama",
    "en el colchón",
    "en el colchon",
    "lying",
    "laying",
    "reclining",
    "on a bed",
    "on the bed",
    "in bed",
)
SEATED_PATTERNS = (
    "sentada",
    "sentado",
    "arrodillada",
    "arrodillado",
    "agachada",
    "agachado",
    "en una silla",
    "en un sofá",
    "en un sofa",
    "en el sillón",
    "en el sillon",
    "en un banco",
    "sitting",
    "seated",
    "kneeling",
    "crouching",
    "on a chair",
    "on a couch",
    "on a sofa",
    "on a bench",
)
EXPLICIT_VERTICAL_PATTERNS = (
    "vertical",
    "retrato vertical",
    "9:16",
    "2:3",
    "3:4",
    "portrait orientation",
)
EXPLICIT_LANDSCAPE_PATTERNS = (
    "panorámica",
    "panoramica",
    "horizontal",
    "paisaje amplio",
    "widescreen",
    "landscape",
    "16:9",
    "3:2",
    "21:9",
)
FULL_BODY_FRONT_CUES = (
    "wide-angle",
    "wide angle",
    "wide full-length",
    "wide full-body",
    "distant full-length",
    "full-length",
    "full length",
    "full-body",
    "full body",
    "head-to-toe",
    "head to toe",
)
FLOOR_FEET_CUES = (
    "feet",
    "foot",
    "toes",
    "barefoot",
    "shoes",
    "sneakers",
    "boots",
    "heels",
    "sandals",
    "floor",
    "ground",
    "pavement",
    "sand",
)


def detect_posture(text: str) -> PostureKind:
    """Detect whether the prompt specifies a lying/reclining, seated, or standing pose."""
    lowered = text.lower()
    if any(p in lowered for p in LYING_PATTERNS):
        return "lying"
    if any(p in lowered for p in SEATED_PATTERNS):
        return "seated"
    return "standing"


def detect_framing_intent(user_prompt: str) -> tuple[AspectKind, bool]:
    """Infer optimal aspect ratio (`square`/`portrait`/`full_body`/`landscape`) coherent with posture."""
    lowered = user_prompt.lower()
    is_full_body = any(p in lowered for p in FULL_BODY_PATTERNS)
    explicit_vertical = any(p in lowered for p in EXPLICIT_VERTICAL_PATTERNS)
    explicit_landscape = any(p in lowered for p in EXPLICIT_LANDSCAPE_PATTERNS)

    if explicit_landscape:
        return "landscape", is_full_body
    if explicit_vertical:
        return ("full_body" if is_full_body else "portrait"), is_full_body

    if is_full_body:
        posture = detect_posture(user_prompt)
        if posture == "lying":
            return "landscape", True
        if posture == "seated":
            return "portrait", True
        return "full_body", True

    return "square", False


def detect_video_dynamic_locomotion(user_prompt: str) -> bool:
    """Return True when the user requests large spatial displacement (flight, takeoff, running away)."""
    lowered = user_prompt.lower()
    return any(p in lowered for p in VIDEO_DYNAMIC_LOCOMOTION_PATTERNS)


def detect_video_slow_motion(user_prompt: str) -> bool:
    """Return True only when the user explicitly requests slow-motion pacing."""
    lowered = user_prompt.lower()
    return any(p in lowered for p in VIDEO_EXPLICIT_SLOWMO_PATTERNS)


def detect_video_motion_isolation(user_prompt: str) -> tuple[bool, bool, bool]:
    """Return `(wants_camera_motion, lock_static_camera, lock_static_background)` for video prompts.

    Defaults to locked-off static camera + completely static background (motion isolated to the
    subject and requested effect) unless the user explicitly asks for camera motion, a naturally
    dynamic moving background, or large spatial locomotion (e.g. taking off / flying into the sky).
    """
    lowered = user_prompt.lower()
    explicit_static_cam = any(p in lowered for p in VIDEO_NO_ZOOM_PATTERNS)
    explicit_static_bg = any(p in lowered for p in VIDEO_STATIC_BACKGROUND_EXPLICIT_PATTERNS)

    cleaned = lowered
    for phrase in (*VIDEO_NO_ZOOM_PATTERNS, *VIDEO_CAMERA_NON_MOTION_PHRASES):
        cleaned = cleaned.replace(phrase, " ")

    wants_camera_motion = (not explicit_static_cam) and (
        any(p in cleaned for p in VIDEO_CAMERA_MOTION_PATTERNS)
        or bool(VIDEO_CAMERA_MOTION_RE.search(cleaned))
    )
    has_dynamic_background = (not explicit_static_bg) and any(
        p in cleaned for p in VIDEO_DYNAMIC_BACKGROUND_PATTERNS
    )
    wants_dynamic_locomotion = detect_video_dynamic_locomotion(cleaned)
    lock_static_camera = explicit_static_cam or (
        (not wants_camera_motion) and (not wants_dynamic_locomotion)
    )
    lock_static_background = explicit_static_bg or (
        (not wants_camera_motion)
        and (not has_dynamic_background)
        and (not wants_dynamic_locomotion)
    )
    return wants_camera_motion, lock_static_camera, lock_static_background


def detect_video_framing_guards(user_prompt: str) -> tuple[bool, bool, bool]:
    """Return `(wants_wide_full_body, forbids_zoom, block_unsolicited_zoom)` for video prompts."""
    lowered = user_prompt.lower()
    wants_wide_full_body = any(p in lowered for p in FULL_BODY_PATTERNS) or any(
        p in lowered for p in VIDEO_WIDE_FRAMING_PATTERNS
    )
    forbids_zoom = any(p in lowered for p in VIDEO_NO_ZOOM_PATTERNS)
    # Strip negated zoom phrases before checking explicit zoom requests
    cleaned_for_zoom = lowered
    for neg_phrase in VIDEO_NO_ZOOM_PATTERNS:
        cleaned_for_zoom = cleaned_for_zoom.replace(neg_phrase, " ")
    wants_zoom_explicitly = (not forbids_zoom) and any(
        p in cleaned_for_zoom for p in VIDEO_EXPLICIT_ZOOM_PATTERNS
    )
    block_unsolicited_zoom = forbids_zoom or (wants_wide_full_body and not wants_zoom_explicitly)
    return wants_wide_full_body, forbids_zoom, block_unsolicited_zoom


def detect_video_aspect(
    user_prompt: str,
    *,
    input_image_path: Path | None = None,
    override_aspect: str | None = None,
) -> VideoAspectKind:
    """Choose video aspect ratio (`landscape`/`portrait`/`square`):
    - Manual `override_aspect` always wins.
    - In I2V (`input_image_path` set), ALWAYS preserve the starting image's aspect ratio.
    - In T2V Auto, select vertical `9:16` (`portrait`) for full-body, standing, wide-figure,
      or vertical/short/reel prompts (unless explicitly horizontal/landscape or lying posture).
    """
    if override_aspect in ("landscape", "portrait", "square"):
        return override_aspect  # type: ignore[return-value]

    # In I2V mode, strictly preserve the start image's natural orientation
    if input_image_path is not None and input_image_path.exists():
        try:
            with Image.open(input_image_path) as img:
                w, h = img.size
            if h > w * 1.12:
                return "portrait"
            if w > h * 1.12:
                return "landscape"
            return "square"
        except OSError:
            pass

    lowered = user_prompt.lower()
    if any(p in lowered for p in EXPLICIT_LANDSCAPE_PATTERNS):
        return "landscape"
    if any(p in lowered for p in EXPLICIT_SQUARE_PATTERNS):
        return "square"
    if any(p in lowered for p in EXPLICIT_VERTICAL_PATTERNS) or any(
        re.search(rf"\b{re.escape(p)}\b", lowered) for p in VIDEO_VERTICAL_EXTRA_PATTERNS
    ):
        return "portrait"

    wants_wide_full_body, _, _ = detect_video_framing_guards(user_prompt)
    mentions_standing = any(p in lowered for p in VIDEO_STANDING_PATTERNS)
    if (wants_wide_full_body or mentions_standing) and detect_posture(user_prompt) != "lying":
        return "portrait"

    return "landscape"


def validate_english_visual_prompt(prompt: str) -> str | None:
    """Return an error reason if `prompt` is non-English, a refusal, or conversational meta-prose."""
    lowered = prompt.strip().lower()
    if detect_llm_refusal(lowered):
        return "LLM returned a policy refusal instead of a visual description."
    for opener in SPANISH_META_OPENERS:
        if lowered.startswith(opener):
            return f"Conversational or Spanish meta-opener detected ('{opener}')."

    tokens = re.findall(r"[a-záéíóúñü]+", lowered)
    if not tokens:
        return "Empty prompt."

    spanish_hits = sum(1 for tok in tokens if tok in SPANISH_STOPWORDS)
    accent_chars = sum(1 for ch in lowered if ch in "áéíóúñü¿¡")
    if spanish_hits >= 2 or accent_chars >= 2 or (len(tokens) >= 6 and spanish_hits / len(tokens) > 0.14):
        return (
            "Prompt appears to be written in Spanish instead of visual English "
            f"(spanish_hits={spanish_hits}, accents={accent_chars})."
        )
    return None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract and parse the primary JSON object from an LLM response."""
    cleaned, _ = strip_thinking_tags(raw_text)
    candidates: list[str] = []

    for match in CODE_FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    candidates.append(cleaned)

    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(cleaned[start : idx + 1])
                    break

    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate:
            continue
        for attempt in (candidate, TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                parsed = json.loads(attempt)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                last_error = exc

    raise PromptTranslationError(
        f"LLM did not return a valid JSON object. Last JSON error: {last_error}. "
        f"Raw snippet: {cleaned[:300]!r}"
    )


def _generate_seed() -> int:
    """Return a positive 52-bit random seed compatible with both JS and ComfyUI."""
    return secrets.randbelow(9_007_199_254_740_990) + 1


class PromptTranslator:
    """Translates Spanish/English user chat instructions into validated FLUX.1 Kontext PromptPlans."""

    def __init__(self, *, translation_bridge: LocalTranslationBridge | None = None) -> None:
        self.translation_bridge = translation_bridge

    def _has_translation_bridge(self) -> bool:
        return bool(
            self.translation_bridge is not None
            and self.translation_bridge.detect_capabilities().get("available")
        )

    async def _localize_plan_to_spanish(
        self,
        plan: PromptPlan,
        *,
        fallback_reply: str,
        user_is_english: bool = False,
    ) -> PromptPlan:
        """Translate English LLM chat reply & reasoning into natural Spanish on CPU (0 MB VRAM)."""
        if user_is_english or not self._has_translation_bridge() or self.translation_bridge is None:
            return plan
        reply = plan.assistant_reply
        if reply:
            es_reply, _ = await self.translation_bridge.en_to_es(reply)
            if es_reply and not looks_predominantly_english(es_reply):
                reply = es_reply
            elif looks_like_english_only(reply) or looks_predominantly_english(reply):
                reply = fallback_reply
        reasoning = plan.reasoning
        if reasoning:
            es_reason, _ = await self.translation_bridge.en_to_es(reasoning)
            if es_reason and not looks_predominantly_english(es_reason):
                reasoning = es_reason
        if reply != plan.assistant_reply or reasoning != plan.reasoning:
            return plan.model_copy(update={"assistant_reply": reply, "reasoning": reasoning})
        return plan

    def build_system_prompt(
        self,
        *,
        profile: GenerationProfile,
        mode: Literal["t2i", "edit"],
        image_engine: ImageEngineId,
        has_vision: bool,
        is_full_body: bool,
        posture: PostureKind,
        target_width: int,
        target_height: int,
        intent: PromptIntentSpec | None = None,
        source_scene_prompt: str | None = None,
        has_mask: bool = False,
        llm_english_only: bool = False,
    ) -> str:
        engine_label = (
            "SDXL photorealistic checkpoint (real CFG + active negative_prompt)"
            if image_engine == "sdxl_checkpoint"
            else (
                "Z-Image-Turbo 6B (Qwen3-4B encoder · 8-step photorealistic S3-DiT)"
                if image_engine == "z_image_turbo"
                else "FLUX.1 Kontext Dev"
            )
        )
        edit_target = (
            classify_edit_target(intent.normalized_prompt if intent else "")
            if mode == "edit"
            else "other"
        )
        # FLUX.1 Kontext Dev preserves faces, hair occlusion, and scenery natively for clothing edits
        # (SDXL T2I cropped inpainting hallucinates extra heads/props inside large garment boxes).
        # Reserve VLM auto-masking for tiny surgical anatomy/accessory fixes or SDXL-only edits.
        skip_automask_for_kontext_garment = (
            image_engine == "flux_kontext"
            and edit_target in ("top", "bottom")
            and not (intent is not None and intent.wants_nude_or_undress)
        )
        allow_auto_mask = (
            mode == "edit"
            and not has_mask
            and has_vision
            and not is_global_image_edit(intent.normalized_prompt if intent else "")
            and not skip_automask_for_kontext_garment
        )
        if mode == "edit" and has_mask:
            mode_instructions = (
                f"MODE: MASKED LOCAL INPAINTING ({engine_label}).\n"
                "- MODE CAPABILITY ALIGNMENT: Local cropped inpainting patch ONLY. Match the surrounding "
                "lighting, color temperature, grain, and art style seamlessly without altering anything outside.\n"
                "- The user painted a mask isolating ONLY the patch to modify; all unmasked pixels "
                "(face, pose, background) remain 100% pixel-locked.\n"
                "- CRITICAL MASKED CROP RULE: The diffusion sampler ONLY sees this cropped patch. "
                "NEVER describe a whole person, head, face, hair, or full-body pose in `positive_prompt` "
                "(unless the user explicitly asked to edit the face/head), otherwise SDXL will draw a "
                "miniature extra head inside the masked patch!\n"
                "- Write `positive_prompt` as a tight 15-40 word ENGLISH description of ONLY the exact "
                "garment, texture, or anatomy that belongs inside the painted patch (e.g., 'fitted red "
                "leather jacket torso with realistic folds and zipper, matching warm sunset lighting' or "
                "'natural bare human feet with five toes, realistic skin texture, warm daylight').\n"
                "- Populate `edit_instruction` with a 1-sentence ENGLISH summary of the masked edit.\n"
            )
        elif mode == "edit":
            kontext_preservation = (
                "- FLUX.1 KONTEXT PRESERVATION SYNTAX: Begin `positive_prompt` with explicit preservation "
                "('Keep the exact same subject, face, identity, hair, pose, lighting, background, and all "
                "unedited elements completely unchanged; ONLY ...') followed strictly by the requested "
                "garment/object addition or modification (natural folds, shadows, and hair draping naturally "
                "over any new clothing).\n"
                if image_engine == "flux_kontext"
                else ""
            )
            auto_mask_block = (
                "- AUTO-LOCALIZATION SURGICAL MASK PROTOCOL (HIGHEST PRIORITY FOR LOCALIZED EDITS):\n"
                "  If the user asks to repair, modify, add, or remove something ONLY inside specific localized "
                "region(s) of the attached image (e.g. feet/toes, hands/fingers, eyes/face, jewelry/glasses/watch, "
                "a single garment, or a specific object), you MUST also populate:\n"
                "  * `edit_region_boxes`: array of tight bounding boxes `[[x1, y1, x2, y2], ...]` on normalized "
                "0..1000 integer scale ((0,0)=top-left, (1000,1000)=bottom-right) covering ONLY the target "
                "region(s) so 100% of the rest of the image stays untouched. IMPORTANT: include EVERY visible "
                "instance of plural targets (e.g., BOTH left and right feet for 'pies/feet', BOTH hands for "
                "'manos/hands', BOTH ears for 'aretes/earrings').\n"
                "  * `edit_region_label`: short 1-3 word English target name (e.g. 'feet and toes', 'left hand', 'sunglasses').\n"
                "  * `edit_region_prompt`: tight 15-35 word ENGLISH description of ONLY what belongs inside that "
                "cropped patch, matching the image's real lighting, skin tone, and surface texture — NEVER describe "
                "the whole person, face, head, or room inside `edit_region_prompt` unless editing the face/head itself!\n"
                "  If the request genuinely requires changing the entire image globally, set `edit_region_boxes` to `[]`, "
                "`edit_region_label` to `\"\"`, and `edit_region_prompt` to `\"\"`.\n"
                if allow_auto_mask
                else ""
            )
            mode_instructions = (
                f"MODE: IMAGE EDIT / TRANSFORMATION ({engine_label}).\n"
                "- MODE CAPABILITY ALIGNMENT: Targeted static image edit anchored strictly to the existing "
                "frame's composition — NEVER redraw, reimagine, or replace the entire image when the user "
                "only asked to fix, add, or modify a specific detail.\n"
                "- EXISTING SCENE COHERENCE PROTOCOL:\n"
                "  1. First summarize the existing image in `scene_context` (subject, materials/clothing, "
                "visible objects, framing, background, current lighting).\n"
                "  2. In `positive_prompt`, specify EXACTLY which elements of the current scene receive the "
                "requested change or effect AND how any new light/effect (such as flames, reflections, wet "
                "sheen, or energy glow) physically illuminates and reflects on existing surfaces.\n"
                "  3. Explicitly lock what stays strictly unchanged (subject identity, proportions, base "
                "pose, camera framing, and background layout) — STRICTLY FORBIDDEN to invent new windows, "
                "trees, furniture, props, or locations not present in the original image.\n"
                f"{kontext_preservation}"
                f"{auto_mask_block}"
                "- Populate `edit_instruction` with a concise 1-sentence ENGLISH summary of the exact edit.\n"
                + (
                    "- An input image is attached. Inspect it carefully and anchor `scene_context` and "
                    "`positive_prompt` to its real visible subject, materials/clothing, objects, framing, "
                    "background, and lighting.\n"
                    if has_vision
                    else "- CRITICAL (NO-VISION EDIT MODE): You CANNOT see the attached input image. "
                    "NEVER invent, guess, or hallucinate new outfits, hair colors, floors, rooms, or backgrounds "
                    "that the user did not mention! Ground `scene_context` and `positive_prompt` strictly on the "
                    "verified source scene or conversation history when present, preserving the exact subject, "
                    "material, pose, lighting, and setting while applying ONLY the user's requested edit "
                    "(for feet/toes use 'five toes, natural foot anatomy'; for hands use 'five fingers, natural "
                    "hand anatomy').\n"
                )
            )
        else:
            mode_instructions = (
                f"MODE: TEXT-TO-IMAGE FROM SCRATCH ({engine_label} T2I).\n"
                "- MODE CAPABILITY ALIGNMENT: Single decisive static frame — depict ONE coherent peak visual "
                "moment with crisp physical consistency (never multi-beat timelines or contradictory poses).\n"
                "- NEW CREATION VISUAL ARCHITECTURE (6-POINT BLUEPRINT):\n"
                "  Before writing `positive_prompt`, decompose the user's concept into 6 coherent dimensions "
                "with zero contradictions (summarize briefly in `scene_context`):\n"
                "  1. Subject & Essential Visual Traits (unmistakable identity, anatomy, colors, materials, "
                "textures, and signature attire — never leave a recognizable character or concept as a bare name).\n"
                "  2. Scale & Proportions (explicit physical scale: colossal giant vs human vs tabletop figurine).\n"
                "  3. Pose & Peak Action (one clear, physically grounded stance/expression).\n"
                "  4. Framing & Camera Angle (shot type and perspective matched to the locked canvas aspect).\n"
                "  5. Lighting & Atmosphere (coherent light sources, direction, shadows, atmospheric particles).\n"
                "  6. Setting & Environment (grounded, concrete location matching the subject and mood).\n"
                "- Write `positive_prompt` as a concrete, vivid, direct ENGLISH visual description of the scene.\n"
                + (
                    "- SDXL CLIP OPTIMIZATION: Keep `positive_prompt` ultra-concise (45-65 words MAX) "
                    "front-loading the critical tokens (shot distance, subject, posture, feet/floor, "
                    "setting, 28mm-35mm lens, lighting) inside CLIP's 75-token window, and craft a rich "
                    "profile-aligned `negative_prompt` (SDXL actively uses it via CFG).\n"
                    if image_engine == "sdxl_checkpoint"
                    else (
                        "- Z-IMAGE-TURBO Qwen3-4B OPTIMIZATION: Describe concrete natural textures, "
                        "exact room/environment geometry, framing distance, natural lighting, and clear "
                        "anatomical posture in fluent natural English prose (60-110 words).\n"
                        if image_engine == "z_image_turbo"
                        else ""
                    )
                )
                + "- NEVER start with 'I will generate...', 'Generaré una imagen...', or any Spanish words.\n"
                "- Leave `edit_instruction` as an empty string `\"\"`.\n"
            )

        scene_memory_block = ""
        if mode == "edit" and source_scene_prompt:
            if has_mask:
                scene_memory_block = (
                    "\nSURROUNDING LIGHTING & STYLE CONTEXT (match lighting/style ONLY — do NOT copy "
                    "the whole person/face into the masked patch prompt):\n"
                    f"{source_scene_prompt[:350]}\n"
                )
            else:
                scene_memory_block = (
                    "\nVERIFIED ORIGINAL IMAGE SCENE (from studio database — anchor your edit to this exact "
                    "subject, material/clothing, framing, lighting, and setting; preserve all unedited details):\n"
                    f"{source_scene_prompt[:650]}\n"
                )

        concept_reference_block = ""
        if mode == "t2i" and intent and intent.concept_hints:
            hint_lines = "\n".join(
                f"- {label}: {traits} (strictly adapt scale, material/medium, and art style to the user's request)."
                for label, traits in intent.concept_hints
            )
            concept_reference_block = (
                f"\nVISUAL CONCEPT REFERENCE (essential hallmarks to integrate cleanly):\n{hint_lines}\n"
            )
        if mode == "t2i" and intent and intent.is_costume_swap:
            wearer_name = intent.costume_wearer_label or "the character"
            concept_reference_block += (
                "\nCOSTUME-SWAP RULE:\n"
                f"- Keep {wearer_name}'s exact unmasked physical head/face/shape 100% visible (tangible 3D "
                "figure in real lighting — NEVER a human actor, NEVER a closed face mask).\n"
                "- Cover their entire torso, chest, arms/sleeves, gloves, legs, and boots with the requested "
                "costume's exact colors, patterns, and emblem (never their old default clothes).\n"
                "- Output `positive_prompt` strictly in ENGLISH; write 'SpongeBob' (never 'SquarePants').\n"
            )

        effect_guidance_block = ""
        if intent and intent.requested_effects:
            eff_lines = "\n".join(f"- {eff.prompt_guidance}" for eff in intent.requested_effects)
            effect_guidance_block = f"\nPHYSICAL EFFECT & LIGHTING INTERACTION:\n{eff_lines}\n"

        count_rule = ""
        if intent and intent.subject_count == "single" and not has_mask:
            count_rule = (
                "\nMANDATORY SINGLE-SUBJECT RULE:\n"
                "- The user requested strictly ONE solo subject. Describe ONLY ONE person/character "
                "('solo, single person') — NEVER generate two people, twins, or extra background figures.\n"
            )

        if is_full_body and posture == "lying":
            full_body_rule = (
                "\nMANDATORY FULL-BODY RECLINING FRAMING REQUIREMENT:\n"
                "- The user requested FULL BODY in a lying/reclining pose (e.g. on a bed).\n"
                "- START `positive_prompt` immediately with a wide full-length composition showing the "
                "ENTIRE reclining body from head to toes completely visible on the bed/surface.\n"
                "- NEVER describe the subject as standing or placing feet on the floor.\n"
            )
        elif is_full_body and posture == "seated":
            full_body_rule = (
                "\nMANDATORY FULL-BODY SEATED FRAMING REQUIREMENT:\n"
                "- The user requested FULL BODY in a seated/kneeling pose.\n"
                "- START `positive_prompt` immediately with a wide full-length shot showing the ENTIRE "
                "seated body from head to feet/footwear completely visible inside the frame.\n"
                "- NEVER convert the seated pose into a standing pose.\n"
            )
        elif is_full_body:
            if image_engine == "z_image_turbo":
                full_body_rule = (
                    "\nMANDATORY FULL-BODY STANDING FRAMING REQUIREMENT:\n"
                    "- The user explicitly requested FULL BODY ('cuerpo completo / cuerpo entero') standing.\n"
                    "- START `positive_prompt` immediately with a balanced full-body composition on a 35mm lens "
                    "framing the entire standing figure cleanly from head and face down to feet/footwear "
                    "filling ~75% of the vertical frame height, with comfortable headroom and visible floor "
                    "underneath (never distant/tiny in the frame, and never cropped at knees/ankles).\n"
                    "- NEVER write `85mm`, `105mm`, `shallow depth of field`, `close-up`, `waist-up`, or "
                    "`neutral white background` when a room/location was requested.\n"
                )
            else:
                full_body_rule = (
                    "\nMANDATORY FULL-BODY STANDING FRAMING REQUIREMENT:\n"
                    "- The user explicitly requested FULL BODY ('cuerpo completo / cuerpo entero') standing.\n"
                    "- START `positive_prompt` immediately with a distant wide full-body framing showing the "
                    "subject's FULL HEAD, FACE, LEGS, and FEET completely visible inside the frame with ample "
                    "headroom and floor space below the feet (e.g. 'Distant wide full-body shot on a 28mm "
                    "wide-angle lens showing the entire standing figure from head and face down to feet/footwear "
                    "on the floor, ample headroom...').\n"
                    "- NEVER write `85mm`, `105mm`, `shallow depth of field`, `close-up`, `waist-up`, or "
                    "`neutral white background` when a room/location was requested — ALWAYS use a wide-angle "
                    "24mm-35mm lens with natural deep focus so both head and feet stay 100% inside the frame.\n"
                )
        else:
            full_body_rule = ""

        format_contract = (
            "\nPOSITIVE PHRASING & SCENE FIDELITY RULES:\n"
            "- Describe ONLY what IS visibly present in the scene. Avoid negated phrases like "
            "'wearing no...', 'without...', or 'no hat' in `positive_prompt` (CLIP attends to negated nouns).\n"
            "- Match environment, lighting, and camera lens strictly to the user's request — never invent "
            "outdoor sunlight indoors or repeat unrelated stock phrasing.\n"
            "- Keep `positive_prompt` concrete and visual (50–100 words, 100% English).\n"
        )

        reply_lang = "English" if llm_english_only else "Spanish"
        json_format_block = (
            '{"scene_context":"<concise English scene/blueprint anchor>",'
            '"positive_prompt":"<direct English visual description>","negative_prompt":"<English avoid list>",'
            '"edit_instruction":"<English edit summary or empty string>",'
            '"edit_region_boxes":[[x1,y1,x2,y2]],"edit_region_label":"<short English label or empty>",'
            '"edit_region_prompt":"<15-35 word patch-only English prompt or empty>",'
            f'"assistant_reply":"<1 {reply_lang} sentence>","reasoning":"<1 short {reply_lang} sentence>"}}'
            if allow_auto_mask
            else '{"scene_context":"<concise English scene/blueprint anchor>",'
            '"positive_prompt":"<direct English visual description>","negative_prompt":"<English avoid list>",'
            f'"edit_instruction":"<English edit summary or empty string>","assistant_reply":"<1 {reply_lang} sentence>",'
            f'"reasoning":"<1 short {reply_lang} sentence>"}}'
        )

        return (
            "You are the Lead Visual Prompt Engineer inside KRONOS STUDIO.\n"
            f"Translate the user's request into ONE strict JSON object for ComfyUI running {engine_label}.\n"
            "Be concise and fast: do NOT write lengthy internal thoughts; output ONLY the JSON object immediately.\n\n"
            f"ACTIVE PROFILE: {profile.name} (`{profile.id}`)\n"
            f"PROFILE GUIDANCE:\n{profile.system_guidance}\n"
            f"STYLE DIRECTIVES: {profile.style_directives}\n"
            f"AVOID / NEGATIVE BASELINE: {profile.negative_directives}\n"
            f"TARGET CANVAS: {target_width}x{target_height} (already locked by the engine — do NOT change).\n\n"
            f"{mode_instructions}"
            f"{scene_memory_block}"
            f"{concept_reference_block}"
            f"{effect_guidance_block}"
            f"{count_rule}"
            f"{full_body_rule}"
            f"{format_contract}\n"
            "CRITICAL OUTPUT RULES:\n"
            "1. `scene_context` MUST be 1 concise English sentence anchoring the current image elements (in edit) or the 6-point subject/setting blueprint (in T2I).\n"
            "2. `positive_prompt` MUST be 100% ENGLISH visual description — never Spanish, never 'I will generate'.\n"
            "3. `negative_prompt` MUST be comma-separated ENGLISH artifacts to avoid.\n"
            f"4. `assistant_reply` MUST be concise {reply_lang} (1 sentence) describing what will be generated.\n"
            f"5. `reasoning` MUST be 1 short {reply_lang} sentence explaining visual choices.\n"
            "6. Output ONLY a single valid JSON object with NO markdown fences and NO extra text.\n\n"
            "REQUIRED JSON FORMAT:\n"
            f"{json_format_block}"
        )

    def build_video_system_prompt(
        self,
        *,
        video_mode: Literal["t2v", "i2v"],
        has_vision: bool,
        target_width: int,
        target_height: int,
        frames: int,
        fps: int,
        source_scene_prompt: str | None = None,
        wants_wide_full_body: bool = False,
        block_unsolicited_zoom: bool = False,
        lock_static_camera: bool = False,
        lock_static_background: bool = False,
        wants_slow_motion: bool = False,
        wants_dynamic_locomotion: bool = False,
        is_continuation: bool = False,
        concept_hints: list[tuple[str, str]] | None = None,
        requested_effects: list[SceneEffectSpec] | None = None,
        llm_english_only: bool = False,
    ) -> str:
        duration_s = round(frames / max(fps, 1), 1)
        has_requested_effects = bool(requested_effects)
        if video_mode == "i2v" and is_continuation:
            mode_block = (
                "MODE: SEAMLESS SCENE CONTINUATION (Wan 2.2 TI2V 5B — Frame 0 is the EXACT FINAL FRAME "
                "extracted from the previous video clip).\n"
                "- PRIORITY #1 — EXECUTE THE USER'S NEW NEXT ACTION IMMEDIATELY FROM FRAME 0:\n"
                "  Make the user's newly requested action the unmistakable, dominant physical motion starting "
                "immediately from Frame 0. NEVER repeat, linger on, or recycle finished actions, gestures, "
                "or old elemental effects (such as flames/fire) from the previous clip unless explicitly requested.\n"
                f"- MODE CAPABILITY ALIGNMENT (SHORT VIDEO CONTINUATION, ~{duration_s}s): Plan ONE smooth, "
                "physically coherent progression directly from Frame 0 achievable inside ~"
                f"{duration_s}s — NEVER describe jump cuts, camera angle teleports, scene resets, or "
                "complex multi-stage sequences.\n"
                "- EXISTING SCENE COHERENCE PROTOCOL:\n"
                "  1. Anchor `scene_context` with the existing ending frame's subject, material/clothing, "
                "visible props, framing, lighting, and background.\n"
                "  2. Specify WHICH real elements of that scene continue moving or receive any newly "
                "requested effect (and how new firelight/glow/particles illuminate existing surfaces).\n"
                "  3. Explicitly keep unchanged elements intact (subject identity, base material/outfit, "
                "proportions, camera framing, and environment layout).\n"
                "- Write `positive_prompt` as a seamless 100% ENGLISH continuation prompt (40-80 words) "
                "prioritizing uninterrupted temporal continuity from the final frame of the prior shot.\n"
                "- STRICT CONTINUATION & ANTI-DEFORMATION RULES:\n"
                "  * NEVER reset the scene, jump to a new location, or invent unrelated props/characters "
                "absent from the ending frame"
                + (
                    " (while faithfully rendering the user's explicitly requested physical/elemental effect "
                    "progressively on the existing scene and letting its light reflect naturally on surfaces)."
                    if has_requested_effects
                    else ", or alter lighting/weather abruptly."
                )
                + "\n"
                "  * Continue smoothly from the current posture and momentum with controlled, physically "
                "coherent movement preserving facial geometry, character design, and proportions.\n"
                "- NEVER output Spanish in `positive_prompt` and NEVER describe a jump cut or new scene.\n"
                + (
                    "- The extracted final frame is attached. Inspect its real subject, materials/clothing, "
                    "framing, background, and lighting carefully before planning the continuation.\n"
                    if has_vision
                    else "- CRITICAL (NO-VISION CONTINUATION MODE): You CANNOT see the extracted final frame. "
                    "Use the previous shot context strictly to anchor `scene_context` and keep subject, "
                    "material, framing, and setting identical — DO NOT reset the scene and translate the "
                    "user's exact next action/effect seamlessly.\n"
                )
            )
        elif video_mode == "i2v":
            mode_block = (
                "MODE: IMAGE-TO-VIDEO ANIMATION (Wan 2.2 TI2V 5B — Frame 0 is locked to the input image).\n"
                f"- MODE CAPABILITY ALIGNMENT (SHORT VIDEO I2V, ~{duration_s}s): Frame 0 is pixel-locked "
                f"to the attached image. Design ONE continuous, physically plausible evolution inside ~{duration_s}s "
                "starting directly from the existing pose and framing — NEVER request sudden teleportation, "
                "scene cuts, outfit/location swaps, or multi-beat choreography impossible in a short clip.\n"
                "- EXISTING SCENE COHERENCE PROTOCOL:\n"
                "  1. Anchor `scene_context` with the current image's subject, material/clothing, visible "
                "objects, framing, background, and lighting.\n"
                "  2. Specify EXACTLY which real elements of the existing scene move or receive the requested "
                "effect (e.g. flames igniting along limbs/torso, tense stance shift, breeze in hair/fabric) "
                "AND how any new emitted light/particles physically illuminate the existing textures and "
                "surroundings.\n"
                "  3. Explicitly lock what stays unchanged (subject identity, base material/outfit, "
                "proportions, framing, and background environment).\n"
                "- Write `positive_prompt` as a focused 100% ENGLISH motion/effect prompt (40-80 words) "
                "matched to the requested tone (calm ambient motion, rhythmic sway for dance, OR progressive "
                "tense posture/fierce expression and dynamic elemental effects when requested) — ALWAYS "
                "anchored to the starting image's existing anatomy and geometry.\n"
                "- STRICT I2V ANTI-DEFORMATION & PRESERVATION RULE:\n"
                "  * NEVER invent unrelated objects, props, food, tools, outfits, extra characters, or "
                "disconnected compositions not present in the starting image.\n"
                "  * Keep motion anatomically controlled and physically coherent ('stable facial features, "
                "consistent character design and proportions') so eyes, mouth, limbs, and base textures "
                "never melt or warp.\n"
                "  * Keep the starting image's exact identity, base material/clothing, framing, and "
                "background environment intact.\n"
                "- NEVER output Spanish in `positive_prompt` and NEVER merely copy a static description.\n"
                + (
                    "- The starting image is attached. Inspect its real subject, materials/clothing, visible "
                    "objects, framing, background, and lighting carefully, and animate/transform ONLY real "
                    "visible elements coherently.\n"
                    if has_vision
                    else "- CRITICAL (NO-VISION I2V MODE): You CANNOT see the attached starting image. "
                    "Anchor `scene_context` strictly to the verified starting subject context below — DO NOT "
                    "copy it verbatim as a static photo and DO NOT invent unrelated objects or settings; apply "
                    "ONLY the user's requested motion/effect directly onto that existing subject and setting.\n"
                )
            )
        else:
            mode_block = (
                "MODE: TEXT-TO-VIDEO FROM SCRATCH (Wan 2.2 TI2V 5B).\n"
                f"- MODE CAPABILITY ALIGNMENT (SHORT VIDEO T2V, ~{duration_s}s): Plan ONE cohesive, "
                f"self-contained continuous single-shot action that unfolds cleanly in ~{duration_s}s — "
                "NEVER multi-scene montages, jump cuts, or contradictory visual transitions.\n"
                "- NEW CREATION VISUAL ARCHITECTURE (6-POINT VIDEO BLUEPRINT):\n"
                "  Structure the shot clearly before writing `positive_prompt` (summarize in `scene_context`):\n"
                "  1. Subject & Essential Visual Traits (distinctive identity, anatomy, colors, materials, attire).\n"
                "  2. Scale & Proportions (explicit physical scale matched to surroundings).\n"
                "  3. Continuous Physical Action (clear, fluid motion from start to end of the clip).\n"
                "  4. Framing & Camera Behavior (shot type, perspective, and locked-off fixed framing unless camera motion is explicitly requested).\n"
                "  5. Lighting & Atmosphere (coherent light sources, dynamic reflections, weather/particles).\n"
                "  6. Setting & Environment (specific grounded environment with zero contradictions).\n"
                "- Write `positive_prompt` as a vivid, cinematic ENGLISH video shot description (50-95 words).\n"
                "- NEVER describe a static frozen photograph or still image.\n"
            )

        framing_guard_block = ""
        if wants_wide_full_body or block_unsolicited_zoom:
            framing_guard_block = "\nMANDATORY WIDE FRAMING & NO-ZOOM RULE:\n"
            if wants_wide_full_body:
                framing_guard_block += (
                    "- Start `positive_prompt` with a wide full-body composition showing the entire figure "
                    "clearly from head to toe inside the frame with stable framing and ample headroom.\n"
                )
            if block_unsolicited_zoom:
                framing_guard_block += (
                    "- STRICTLY FORBIDDEN: Do NOT add 'zoom in', 'zooming in', 'dolly-in', 'push in', or "
                    "'close-up' on your own. Keep camera distance stable/locked throughout the clip.\n"
                )

        static_lock_block = ""
        if lock_static_camera:
            static_lock_block = "\nMANDATORY STATIC CAMERA & SUBJECT-ISOLATED MOTION RULE:\n"
            static_lock_block += (
                "- The user did NOT ask for camera movement. Keep the camera 100% locked on a tripod: "
                "include 'locked-off static camera, fixed camera position, no camera movement'.\n"
                "- STRICTLY FORBIDDEN: Do NOT invent tracking shots, panning, tilting, dolly moves, "
                "drone flights, orbiting, zoom, or handheld camera motion.\n"
            )
            if lock_static_background:
                static_lock_block += (
                    "- Keep the entire background/scenery 100% immobile: include 'completely static "
                    "background, stationary scenery, locked environment, no background drift, motion "
                    "isolated strictly to the subject and requested effect'.\n"
                    "- Animate ONLY the subject (and any explicitly requested effect like flames/embers) "
                    "while walls, furniture, floor, horizon, and background stay completely frozen.\n"
                )

        speed_and_locomotion_block = (
            "\nNATURAL REAL-WORLD PHYSICS & CINEMA MOTION RULE:\n"
            "- Make every movement look filmed by a real cinema camera, NOT artificial AI gliding: include "
            "natural body weight shift, authentic momentum/inertia in hair, fabric, and limbs, subtle "
            "organic breathing/blinking/micro-expressions, and realistic lighting continuity across moving surfaces.\n"
        )
        if not wants_slow_motion:
            speed_and_locomotion_block += (
                "\nMANDATORY REAL-TIME SPEED RULE:\n"
                "- Describe crisp, natural, real-time physical motion ('at natural real-time speed').\n"
                "- STRICTLY FORBIDDEN: Do NOT add 'slow-motion', 'slow motion', 'in slow-motion elegance', "
                "or sluggish dreamy pacing unless the user explicitly asked for slow motion.\n"
            )
        if wants_dynamic_locomotion:
            speed_and_locomotion_block += (
                "\nMANDATORY DYNAMIC LOCOMOTION / FLIGHT ACTION RULE:\n"
                "- The user requested bold physical displacement (taking off, flying into the sky, soaring, "
                "or running away). Make this action unmistakable and physically decisive from Frame 0.\n"
                "- Describe concrete propulsion and spatial travel (e.g. vigorous wingbeats, feet lifting "
                "completely off the ground, body rising rapidly into the air/sky) — NEVER downgrade flight "
                "or takeoff into idle walking, standing, talking, or subtle swaying in place.\n"
                "- Allow smooth upward/following camera tracking if needed so the subject remains framed "
                "while lifting off or moving across the scene.\n"
            )

        scene_memory_block = ""
        if video_mode == "i2v" and source_scene_prompt:
            continuation_clause = (
                " Use this ONLY to preserve visual identity, outfit, and setting — DO NOT repeat finished "
                "actions or old effects from the prior clip; execute ONLY the user's NEW requested action."
                if is_continuation
                else ""
            )
            scene_memory_block = (
                "\nSTARTING SUBJECT CONTEXT (verified studio scene lineage — anchor `scene_context` and "
                "your motion/effect directly to this exact subject, material/clothing, framing, and setting; "
                f"DO NOT copy it as a static photo and DO NOT replace its setting.{continuation_clause}):\n"
                f"{source_scene_prompt[:650]}\n"
            )

        concept_reference_block = ""
        if video_mode == "t2v" and concept_hints:
            hint_lines = "\n".join(
                f"- {label}: {traits} (strictly adapt scale, material/medium, and style to the user's request)."
                for label, traits in concept_hints
            )
            concept_reference_block = (
                f"\nVISUAL CONCEPT REFERENCE (essential hallmarks to integrate cleanly):\n{hint_lines}\n"
            )

        effect_guidance_block = ""
        if requested_effects:
            eff_lines = "\n".join(f"- {eff.prompt_guidance}" for eff in requested_effects)
            effect_guidance_block = f"\nPHYSICAL EFFECT & LIGHTING INTERACTION:\n{eff_lines}\n"

        reply_lang = "English" if llm_english_only else "Spanish"
        return (
            "You are the Lead Video Cinematographer & Motion Prompt Engineer inside KRONOS STUDIO.\n"
            "Translate the user's request into ONE strict JSON object for ComfyUI running Wan 2.2 TI2V 5B.\n"
            "Be concise and fast: output ONLY the JSON object immediately.\n\n"
            f"TARGET VIDEO CLIP: {target_width}x{target_height} · {frames} frames @ {fps} fps (~{duration_s}s).\n\n"
            f"{mode_block}"
            f"{framing_guard_block}"
            f"{static_lock_block}"
            f"{speed_and_locomotion_block}"
            f"{scene_memory_block}"
            f"{concept_reference_block}"
            f"{effect_guidance_block}\n"
            "CRITICAL OUTPUT RULES:\n"
            "1. `scene_context` MUST be 1 concise English sentence anchoring the current frame (in I2V/continuation) or the 6-point shot blueprint (in T2V).\n"
            "2. `positive_prompt` MUST be 100% ENGLISH motion/cinematography description — never Spanish, never 'I will generate'.\n"
            "3. `negative_prompt` MUST be comma-separated ENGLISH video artifacts to avoid (static frame, morphing, flicker, deformed hands).\n"
            "4. `edit_instruction` MUST be empty string `\"\"` for T2V or a 1-sentence ENGLISH motion/effect summary for I2V.\n"
            f"5. `assistant_reply` MUST be concise {reply_lang} (1 sentence) describing the video clip being generated.\n"
            f"6. `reasoning` MUST be 1 short {reply_lang} sentence explaining scene coherence, camera, and motion choices.\n"
            "7. Output ONLY a single valid JSON object with NO markdown fences and NO extra text.\n\n"
            "REQUIRED JSON FORMAT:\n"
            '{"scene_context":"<concise English scene/blueprint anchor>",'
            '"positive_prompt":"<direct English video motion & camera description>","negative_prompt":"<English video avoid list>",'
            f'"edit_instruction":"<English I2V motion summary or empty string>","assistant_reply":"<1 {reply_lang} sentence>",'
            f'"reasoning":"<1 short {reply_lang} sentence>"}}'
        )

    async def translate(
        self,
        *,
        client: BaseLLMClient,
        model_id: str,
        user_prompt: str,
        profile_id: str,
        modality: ModalityId = "image",
        image_engine: ImageEngineId = "flux_kontext",
        video_engine: VideoEngineId = "wan22_ti2v_5b",
        checkpoint_name: str | None = None,
        input_image_path: Path | None = None,
        has_mask: bool = False,
        is_continuation: bool = False,
        source_scene_prompt: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
        param_overrides: dict[str, Any] | None = None,
        quality_preset: QualityPresetId | str | None = None,
        context_length: int | None = None,
    ) -> PromptPlan:
        """Translate user prompt (+ optional attached image/mask) into a validated image or video PromptPlan."""
        raw_clean = user_prompt.strip()
        if not raw_clean:
            raise ValueError("User prompt cannot be empty.")

        if modality == "video":
            return await self._translate_video(
                client=client,
                model_id=model_id,
                raw_clean=raw_clean,
                video_engine=video_engine,
                checkpoint_name=checkpoint_name,
                input_image_path=input_image_path,
                is_continuation=is_continuation,
                source_scene_prompt=source_scene_prompt,
                chat_history=chat_history,
                param_overrides=param_overrides,
                quality_preset=quality_preset,
                context_length=context_length,
            )

        mode: Literal["t2i", "edit"] = "edit" if input_image_path is not None else "t2i"

        # Stage 1 (deterministic, < 1 ms): fix known Spanish typos & keyboard transpositions
        stage1_clean, _ = normalize_user_prompt(raw_clean)

        overrides = param_overrides or {}
        is_video_keyframe = bool(overrides.get("for_video_keyframe"))
        if is_video_keyframe:
            stage1_clean = strip_spoken_dialogue_for_visuals(stage1_clean)

        # Stage 2 (warm contextual LLM proofreader, ~0.6 s, 0 extra VRAM): resolve remaining
        # Spanish typos using full sentence context BEFORE profile routing, framing & English translation
        proofread_ms = 0
        clean_spanish = stage1_clean
        is_english_input = looks_like_english_only(stage1_clean)
        if not is_english_input and len(stage1_clean.split()) >= 2:
            candidate_es, proofread_ms = await client.proofread_spanish(
                model_id=model_id,
                text=stage1_clean,
                context_length=context_length,
            )
            validated_es = sanitize_spanish_proofread(stage1_clean, candidate_es)
            if validated_es:
                clean_spanish = validated_es

        if is_video_keyframe:
            clean_spanish = strip_spoken_dialogue_for_visuals(clean_spanish)

        resolved_profile_id = (
            resolve_auto_profile(
                clean_spanish,
                has_input_image=(input_image_path is not None),
                has_mask=has_mask,
            )
            if profile_id == AUTO_PROFILE_ID
            else profile_id
        )
        profile = get_profile(resolved_profile_id)
        preset = get_quality_preset(quality_preset)

        posture = detect_posture(clean_spanish)
        aspect_kind, is_full_body = detect_framing_intent(clean_spanish)
        aspect_override = _ASPECT_OVERRIDE_MAP.get(
            str(overrides.get("aspect_ratio") or "").strip().lower()
        )
        if aspect_override is not None:
            aspect_kind = aspect_override
        intent = analyze_prompt_intent(
            clean_spanish,
            mode=mode,
            has_mask=has_mask,
            posture=posture,
            is_full_body=is_full_body,
        )
        clean_prompt = intent.normalized_prompt
        # Single standing person in SDXL fits vertical 832x1216 far better than square 1024x1024,
        # preventing side-by-side duplicate people in empty horizontal space.
        if (
            aspect_override is None
            and image_engine == "sdxl_checkpoint"
            and aspect_kind == "square"
            and intent.is_single_standing_person
        ):
            aspect_kind = "portrait"

        default_w, default_h = resolve_preset_resolution(
            preset, aspect_kind, image_engine=image_engine
        )

        target_w = int(overrides.get("width") or default_w)
        target_h = int(overrides.get("height") or default_h)

        models = await client.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        has_vision = bool(
            input_image_path is not None and model_meta is not None and model_meta.supports_vision
        )

        use_bridge = self._has_translation_bridge()
        llm_prompt_text = clean_prompt
        if use_bridge and self.translation_bridge is not None and not is_english_input:
            llm_prompt_text, bridge_in_ms = await self.translation_bridge.es_to_en(clean_prompt)
            proofread_ms += bridge_in_ms

        system_prompt = self.build_system_prompt(
            profile=profile,
            mode=mode,
            image_engine=image_engine,
            has_vision=has_vision,
            is_full_body=is_full_body,
            posture=posture,
            target_width=target_w,
            target_height=target_h,
            intent=intent,
            source_scene_prompt=source_scene_prompt,
            has_mask=has_mask,
            llm_english_only=use_bridge,
        )

        messages: list[ChatMessageInput] = [
            ChatMessageInput(role="system", content=system_prompt)
        ]

        # Include compact recent thread context (up to last 4 turns) for iterative refinements
        for turn in (chat_history or [])[-4:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append(ChatMessageInput(role=role, content=content[:800]))

        user_instruction = llm_prompt_text
        if mode == "edit" and has_vision:
            user_instruction += (
                "\n[Visual anchor: inspect the attached image directly for the subject's real gender, face, "
                "pose, clothing, and setting — ignore any ambiguous pronoun from translation; apply ONLY "
                "the exact requested edit while keeping face, identity, hair, framing, and background untouched.]"
            )
        if is_video_keyframe:
            user_instruction += (
                "\n[System note: this is a clean opening keyframe for video animation. "
                "Respect the specified location and time of day. For a single explicitly requested "
                "setting include two extra JSON strings: location_source (exact place phrase copied "
                "from the request) and location_en (English translation, at most 10 words). "
                "Leave empty for multiple locations, transitions or unspecified settings. "
                "NEVER draw subtitles, captions, or on-screen text. If it is raining, show falling rain "
                "streaks, damp clumped hair, wet darkened clothing with reflective folds and wet streets "
                "— NEVER paint static water beads or "
                "droplets clinging all over skin, face, or clothes, because they look frozen in video.]"
            )
            if overrides.get("for_talking_character") and not is_full_body:
                if re.search(r"\b(?:conversa(?:ndo)? con|dialoga con|charla con|ambos conversan)\b", clean_spanish, re.IGNORECASE) and not re.search(
                    r"\b(?:tel[eé]fono|llamada|radio|fuera de (?:campo|c[aá]mara)|en off)\b", clean_spanish, re.IGNORECASE
                ):
                    user_instruction += (
                        "\n[Establish both conversation partners together. Keep the reference character "
                        "on the left and the other person on the right, faces distinct in three-quarter "
                        "view, eyes turned toward each other, both mouths clearly visible.]"
                    )
                user_instruction += (
                    "\n[CRITICAL FRAMING FOR ON-CAMERA DIALOGUE: frame the subject in a "
                    "cinematic MEDIUM CLOSE-UP from the chest/shoulders up (35mm-50mm cinema lens, "
                    "subject's face large, prominent, and sharply focused filling ~30% of the frame "
                    "height, with natural balanced depth of field so the surrounding environment "
                    "remains crisp and clearly legible — NEVER excessive heavy bokeh blur), "
                    "with a calm composed expression and relaxed closed mouth (NEVER open mouth "
                    "mid-speech in the opening keyframe). NEVER frame as a distant wide shot or "
                    "head-to-toe full-body shot.]"
                )
        if mode == "t2i" and profile.recommended_mode == "edit":
            user_instruction += (
                "\n[System note: no reference image attached; generate from scratch applying the profile style.]"
            )

        messages.append(
            ChatMessageInput(
                role="user",
                content=user_instruction,
                image_path=input_image_path if has_vision else None,
            )
        )

        # Native JSON grammar works cleanly on Ollama; LM Studio thinking models need generous token budget
        use_json_mode = client.provider == "ollama"
        token_budget = 2048 if client.provider == "lmstudio" else 900

        response = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.35,
            max_tokens=token_budget,
            context_length=context_length,
            json_mode=use_json_mode,
        )

        total_duration_ms = proofread_ms + response.duration_ms
        engine_display_es = (
            "SDXL"
            if image_engine == "sdxl_checkpoint"
            else ("Z-Image-Turbo" if image_engine == "z_image_turbo" else "FLUX.1 Kontext Dev")
        )
        fallback_reply_es = (
            f"Editando imagen con perfil {profile.name} en {engine_display_es}."
            if mode == "edit"
            else f"Generando imagen con perfil {profile.name} en {engine_display_es}."
        )
        try:
            raw_obj = extract_json_object(response.content)
            plan = self._validate_plan(
                raw_obj=raw_obj,
                profile=profile,
                preset_id=preset.id,
                preset_steps=preset.steps,
                default_width=default_w,
                default_height=default_h,
                mode=mode,
                image_engine=image_engine,
                checkpoint_name=checkpoint_name,
                is_full_body=is_full_body,
                posture=posture,
                has_vision=has_vision,
                client_provider=client.provider,
                model_id=model_id,
                llm_duration_ms=total_duration_ms,
                context_length=response.context_length,
                llm_reasoning_extra=response.reasoning,
                param_overrides=overrides,
                user_prompt=clean_prompt,
                intent=intent,
                source_scene_prompt=source_scene_prompt,
                has_mask=has_mask,
                allow_english_reply=use_bridge,
            )
            return await self._localize_plan_to_spanish(
                plan,
                fallback_reply=fallback_reply_es,
                user_is_english=is_english_input,
            )
        except (PromptTranslationError, ValidationError) as first_err:
            scene_ctx = (
                f"\nVerified original image scene to preserve: {source_scene_prompt[:550]}"
                if mode == "edit" and source_scene_prompt
                else ""
            )
            repair_messages = [
                ChatMessageInput(
                    role="system",
                    content=(
                        "Generate ONE fresh, concise, strictly valid JSON object with keys: "
                        "scene_context, positive_prompt, negative_prompt, edit_instruction, assistant_reply, reasoning. "
                        "CRITICAL: `positive_prompt` MUST be 50-95 words, vivid, concrete, non-repetitive, "
                        "100% ENGLISH visual description (no Spanish words, no 'I will generate' / 'Generaré'). "
                        "Strictly follow the user's subject, count, costume body-part mapping, requested effects, and edit — NEVER invent alien locations. "
                        f"Active profile: {profile.name} ({profile.style_directives}). "
                        "Return ONLY the raw JSON object."
                    ),
                ),
                ChatMessageInput(
                    role="user",
                    content=(
                        f"Original user request: {llm_prompt_text}{scene_ctx}\n"
                        f"Previous attempt error to fix: {first_err}\n"
                        f"Snippet of previous attempt (do NOT repeat errors or loops): {response.content[:350]}"
                    ),
                    image_path=input_image_path if has_vision else None,
                ),
            ]
            repair_resp = await client.chat(
                model_id=model_id,
                messages=repair_messages,
                temperature=0.3,
                max_tokens=token_budget,
                context_length=context_length,
                json_mode=use_json_mode,
            )
            total_duration_ms += repair_resp.duration_ms
            try:
                repaired_obj = extract_json_object(repair_resp.content)
                plan = self._validate_plan(
                    raw_obj=repaired_obj,
                    profile=profile,
                    preset_id=preset.id,
                    preset_steps=preset.steps,
                    default_width=default_w,
                    default_height=default_h,
                    mode=mode,
                    image_engine=image_engine,
                    checkpoint_name=checkpoint_name,
                    is_full_body=is_full_body,
                    posture=posture,
                    has_vision=has_vision,
                    client_provider=client.provider,
                    model_id=model_id,
                    llm_duration_ms=total_duration_ms,
                    context_length=repair_resp.context_length or response.context_length,
                    llm_reasoning_extra=response.reasoning,
                    param_overrides=overrides,
                    user_prompt=clean_prompt,
                    intent=intent,
                    source_scene_prompt=source_scene_prompt,
                    has_mask=has_mask,
                    allow_english_reply=use_bridge,
                )
                return await self._localize_plan_to_spanish(
                    plan,
                    fallback_reply=fallback_reply_es,
                    user_is_english=is_english_input,
                )
            except (PromptTranslationError, ValidationError) as second_err:
                raise PromptTranslationError(
                    f"Failed to validate PromptPlan after repair attempt: {second_err}"
                ) from second_err

    async def _translate_video(
        self,
        *,
        client: BaseLLMClient,
        model_id: str,
        raw_clean: str,
        video_engine: VideoEngineId,
        checkpoint_name: str | None,
        input_image_path: Path | None,
        is_continuation: bool = False,
        source_scene_prompt: str | None,
        chat_history: list[dict[str, str]] | None,
        param_overrides: dict[str, Any] | None,
        quality_preset: QualityPresetId | str | None,
        context_length: int | None,
    ) -> PromptPlan:
        """Translate a Spanish/English video prompt (T2V or I2V) into a validated Wan 2.2 PromptPlan."""
        stage1_clean, _ = normalize_user_prompt(raw_clean)
        stage1_clean = strip_spoken_dialogue_for_visuals(stage1_clean)
        proofread_ms = 0
        clean_spanish = stage1_clean
        if not looks_like_english_only(stage1_clean) and len(stage1_clean.split()) >= 2:
            candidate_es, proofread_ms = await client.proofread_spanish(
                model_id=model_id,
                text=stage1_clean,
                context_length=context_length,
            )
            validated_es = sanitize_spanish_proofread(stage1_clean, candidate_es)
            if validated_es:
                clean_spanish = validated_es

        video_mode: Literal["t2v", "i2v"] = "i2v" if input_image_path is not None else "t2v"
        recipe = get_video_recipe(
            str(quality_preset) if quality_preset else "fast",
            video_engine=video_engine,
        )
        overrides = param_overrides or {}
        wants_wide_full_body, forbids_zoom, block_unsolicited_zoom = detect_video_framing_guards(
            clean_spanish
        )
        _, lock_static_camera, lock_static_background = detect_video_motion_isolation(clean_spanish)
        wants_slow_motion = detect_video_slow_motion(clean_spanish)
        wants_dynamic_locomotion = detect_video_dynamic_locomotion(clean_spanish)
        aspect = detect_video_aspect(
            clean_spanish,
            input_image_path=input_image_path,
            override_aspect=str(overrides.get("aspect_ratio") or "") or None,
        )
        default_w, default_h = recipe.resolutions[aspect]
        target_w = snap_video_dimension(int(overrides.get("width") or default_w))
        target_h = snap_video_dimension(int(overrides.get("height") or default_h))
        target_frames = snap_video_frames(int(overrides.get("frames") or recipe.frames))
        target_fps = max(8, min(60, int(overrides.get("fps") or recipe.fps)))

        models = await client.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        has_vision = bool(
            input_image_path is not None and model_meta is not None and model_meta.supports_vision
        )
        concept_hints = resolve_recognizable_concept_hints(clean_spanish)
        requested_effects = detect_scene_effects(clean_spanish)

        use_bridge = self._has_translation_bridge()
        user_is_english = looks_like_english_only(clean_spanish)
        system_prompt = self.build_video_system_prompt(
            video_mode=video_mode,
            has_vision=has_vision,
            target_width=target_w,
            target_height=target_h,
            frames=target_frames,
            fps=target_fps,
            source_scene_prompt=source_scene_prompt,
            wants_wide_full_body=wants_wide_full_body,
            block_unsolicited_zoom=block_unsolicited_zoom,
            lock_static_camera=lock_static_camera,
            lock_static_background=lock_static_background,
            wants_slow_motion=wants_slow_motion,
            wants_dynamic_locomotion=wants_dynamic_locomotion,
            is_continuation=is_continuation,
            concept_hints=concept_hints,
            requested_effects=requested_effects,
            llm_english_only=use_bridge,
        )
        messages: list[ChatMessageInput] = [ChatMessageInput(role="system", content=system_prompt)]
        for turn in (chat_history or [])[-4:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append(ChatMessageInput(role=role, content=content[:600]))
        from backend.audio_engine.audio_director import detect_audio_intent

        wants_on_camera_lipsync = detect_audio_intent(clean_spanish).wants_lipsync
        visual_spanish = strip_spoken_dialogue_for_visuals(clean_spanish)
        visual_for_llm = visual_spanish
        if use_bridge and self.translation_bridge is not None and not user_is_english:
            visual_for_llm, bridge_vid_ms = await self.translation_bridge.es_to_en(visual_spanish)
            proofread_ms += bridge_vid_ms
        if wants_on_camera_lipsync:
            visual_for_llm += (
                "\n[LIP-SYNC CANVAS RULE: Keep the character's mouth calmly closed and relaxed "
                "(focus on natural eye contact, subtle breathing, blinking, hair/rain/atmosphere) — "
                "NEVER describe speaking, talking, or moving lips in the video prompt, because "
                "MuseTalk 1.5 Lip-Sync drives exact spoken syllables afterward.]"
            )
        messages.append(
            ChatMessageInput(
                role="user",
                content=visual_for_llm,
                image_path=input_image_path if has_vision else None,
            )
        )

        use_json_mode = client.provider == "ollama"
        token_budget = 2048 if client.provider == "lmstudio" else 900
        response = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.35,
            max_tokens=token_budget,
            context_length=context_length,
            json_mode=use_json_mode,
        )
        total_duration_ms = proofread_ms + response.duration_ms

        def _build_validated(raw_obj: dict[str, Any], ctx_len: int | None) -> PromptPlan:
            positive = str(raw_obj.get("positive_prompt") or "").strip()
            if len(positive) < 12:
                raise PromptTranslationError("Missing or too-short `positive_prompt` in video LLM JSON.")
            allow_txt = has_explicit_visible_text_request(clean_spanish)
            positive = sanitize_visual_video_prompt(
                positive,
                allow_text=allow_txt,
                suppress_lip_flapping=wants_on_camera_lipsync,
            )
            lang_issue = validate_english_visual_prompt(positive)
            if lang_issue is not None:
                raise PromptTranslationError(lang_issue)
            coherence_issues = audit_video_scene_coherence(
                positive_prompt=positive,
                user_prompt=clean_spanish,
                video_mode=video_mode,
                requested_effects=requested_effects,
            )
            if coherence_issues:
                raise PromptTranslationError(
                    "Scene coherence guard rejected video prompt: " + " | ".join(coherence_issues)
                )

            # Strip unsolicited slow-motion wording so clips play at natural real-time speed
            if not wants_slow_motion:
                positive = VIDEO_UNSOLICITED_SLOWMO_RE.sub("at natural real-time speed", positive)
                positive = re.sub(r"\s{2,}", " ", positive).strip(" ,")

            # Enforce no-zoom guard deterministically if LLM sneaked in zooming in / close-up
            if block_unsolicited_zoom:
                positive = VIDEO_UNSOLICITED_ZOOM_RE.sub("stable wide framing", positive)
                positive = re.sub(r"\s{2,}", " ", positive).strip(" ,")

            # Strip unrequested camera motion when static tripod camera is locked
            if lock_static_camera:
                positive = VIDEO_UNSOLICITED_CAMERA_MOTION_RE.sub("locked-off static camera", positive)
                positive = re.sub(r"\s{2,}", " ", positive).strip(" ,")

            # Front-load wide full-body / stable framing anchor when requested
            pos_low = positive.lower()
            first_chunk = " ".join(pos_low.split()[:18])
            if wants_wide_full_body:
                has_wide_anchor = any(
                    cue in first_chunk
                    for cue in ("wide full-body shot", "entire figure visible", "head to toe")
                )
                if not has_wide_anchor:
                    positive = (
                        "Wide full-body shot, entire figure visible from head to toe, stable framing, "
                        f"{positive}"
                    )
            elif forbids_zoom and "stable framing" not in first_chunk and "steady framing" not in first_chunk:
                positive = f"Stable wide framing, fixed camera distance, {positive}"

            # In I2V mode, anchor character/dance requests to controlled, stable anatomy & geometry
            combined_i2v_low = f"{clean_spanish} {positive} {source_scene_prompt or ''}".lower()
            is_character_i2v = video_mode == "i2v" and any(
                cue in combined_i2v_low for cue in VIDEO_I2V_CHARACTER_CUES
            )
            wants_active_motion_i2v = video_mode == "i2v" and any(
                cue in f"{clean_spanish} {positive}".lower()
                for cue in VIDEO_I2V_DANCE_OR_ACTIVE_CUES
            )
            has_emissive_effect = any(eff.emits_light for eff in requested_effects)
            if video_mode == "i2v":
                pos_low_now = positive.lower()
                if is_continuation and "consistent lighting" not in pos_low_now and not has_emissive_effect:
                    positive = (
                        f"{positive.rstrip('.')}, seamless continuation from the previous shot, "
                        "consistent lighting, framing, and environment."
                    )
                    pos_low_now = positive.lower()
                elif is_continuation and "seamless continuation" not in pos_low_now:
                    positive = (
                        f"{positive.rstrip('.')}, seamless continuation from the previous shot, "
                        "consistent framing and environment."
                    )
                    pos_low_now = positive.lower()
                if (
                    wants_active_motion_i2v
                    and not wants_dynamic_locomotion
                    and "stable facial features" not in pos_low_now
                ):
                    positive = (
                        f"{positive.rstrip('.')}, subtle rhythmic body sway, gentle arm motion, "
                        "stable facial features, consistent character design and proportions."
                    )
                elif (is_character_i2v or wants_dynamic_locomotion) and "stable facial features" not in pos_low_now:
                    positive = (
                        f"{positive.rstrip('.')}, stable facial features, "
                        "consistent character design and proportions."
                    )

            # Anchor static camera, static background, and subject-isolated motion when unrequested
            pos_low_lock = positive.lower()
            if lock_static_camera and "fixed camera position" not in pos_low_lock:
                positive = (
                    f"{positive.rstrip('.')}, locked-off static camera, fixed camera position, "
                    "no camera movement."
                )
                pos_low_lock = positive.lower()
            if lock_static_background and "completely static background" not in pos_low_lock:
                positive = (
                    f"{positive.rstrip('.')}, completely static background, stationary scenery, "
                    "locked environment, no background drift, motion isolated strictly to the "
                    "subject and requested effect."
                )

            negative = str(raw_obj.get("negative_prompt") or "").strip() or VIDEO_NEGATIVE_BASELINE
            neg_low = negative.lower()
            required_video_negs: list[str] = [
                "static image",
                "frozen frame",
                "morphing limbs",
                "flickering",
                "watermark",
            ]
            if video_mode == "i2v":
                required_video_negs.extend(VIDEO_I2V_NEGATIVE_GUARDS)
            if is_continuation:
                for tok in VIDEO_CONTINUATION_NEGATIVE_GUARDS:
                    if has_emissive_effect and tok == "lighting shift":
                        continue
                    required_video_negs.append(tok)
            if lock_static_camera:
                required_video_negs.extend(VIDEO_STATIC_CAMERA_NEGATIVE_GUARDS)
            if lock_static_background:
                required_video_negs.extend(VIDEO_STATIC_BACKGROUND_NEGATIVE_GUARDS)
            if wants_wide_full_body or forbids_zoom:
                required_video_negs.extend(VIDEO_WIDE_NEGATIVE_GUARDS)
            if block_unsolicited_zoom:
                required_video_negs.append("zooming in")
            if not wants_slow_motion:
                required_video_negs.extend(("slow motion", "sluggish movement"))
            extra_video_negs = [tok for tok in required_video_negs if tok not in neg_low]
            if extra_video_negs:
                negative = f"{negative.rstrip(', ')}, {', '.join(extra_video_negs)}"

            edit_instr = (
                (str(raw_obj.get("edit_instruction") or "").strip() or positive[:240])
                if video_mode == "i2v"
                else ""
            )
            engine_label_es = (
                "Wan 2.2 Cine 14B (LightX2V)"
                if video_engine == "wan22_a14b_cine"
                else "Wan 2.2 TI2V 5B"
            )
            assistant_reply = str(raw_obj.get("assistant_reply") or "").strip() or (
                f"Continuando escena desde el último cuadro con {engine_label_es}."
                if is_continuation
                else (
                    f"Animando imagen con {engine_label_es}."
                    if video_mode == "i2v"
                    else f"Generando video con {engine_label_es}."
                )
            )
            reasoning = str(raw_obj.get("reasoning") or "").strip() or response.reasoning[:500]

            raw_seed = overrides.get("seed")
            if raw_seed in (None, "", 0, -1):
                seed = _generate_seed()
            else:
                try:
                    parsed_seed = int(raw_seed)
                    seed = parsed_seed if parsed_seed > 0 else _generate_seed()
                except (TypeError, ValueError):
                    seed = _generate_seed()

            if video_engine == "wan22_a14b_cine":
                # LightX2V distilled 14B MoE requires cfg=1.0, shift=5.0, and 4/6/8 split steps
                default_steps = recipe.steps
                default_cfg = recipe.cfg
                default_shift = recipe.shift
            elif video_mode == "i2v":
                default_steps = max(
                    recipe.steps,
                    VIDEO_I2V_MIN_STEPS_CHARACTER if is_character_i2v else VIDEO_I2V_MIN_STEPS_FAST,
                )
                default_cfg = VIDEO_I2V_CFG
                default_shift = VIDEO_I2V_SHIFT
            else:
                default_steps = recipe.steps
                default_cfg = recipe.cfg
                default_shift = recipe.shift

            params = GenerationParams(
                width=target_w,
                height=target_h,
                steps=int(overrides.get("steps") or default_steps),
                guidance=float(overrides.get("guidance") or default_cfg),
                seed=seed,
                sampler_name=str(overrides.get("sampler_name") or recipe.sampler_name),
                scheduler=str(overrides.get("scheduler") or recipe.scheduler),
                denoise=1.0,
                pag_scale=0.0,
                hires_polish=False,
                detailer_mode="off",
                frames=target_frames,
                fps=target_fps,
                shift=float(overrides.get("shift") or default_shift),
            )
            interpreted_es = "" if looks_like_english_only(clean_spanish) else clean_spanish
            scene_context = str(raw_obj.get("scene_context") or "").strip()[:320]
            return PromptPlan(
                modality="video",
                mode="video",
                video_mode=video_mode,
                profile_id="video_wan22",
                image_engine="flux_kontext",
                video_engine=video_engine,
                checkpoint_name=checkpoint_name or "Wan2.2-TI2V-5B-Q5_K_M.gguf",
                interpreted_spanish=interpreted_es,
                scene_context=scene_context,
                positive_prompt=positive,
                negative_prompt=negative,
                edit_instruction=edit_instr,
                assistant_reply=assistant_reply,
                reasoning=reasoning
                or f"Wan 2.2 {video_mode.upper()} ({params.width}x{params.height}, {target_frames}f @ {target_fps}fps).",
                params=params,
                detailer_auto=False,
                anatomy_guards=[],
                auto_detailer_reason="",
                used_vision=has_vision,
                brain_provider=client.provider,
                brain_model=model_id,
                llm_duration_ms=total_duration_ms,
                context_length=ctx_len,
            )

        engine_label_vid_es = (
            "Wan 2.2 Cine 14B (LightX2V)"
            if video_engine == "wan22_a14b_cine"
            else "Wan 2.2 TI2V 5B"
        )
        fallback_vid_reply_es = (
            f"Continuando escena desde el último cuadro con {engine_label_vid_es}."
            if is_continuation
            else (
                f"Animando imagen con {engine_label_vid_es}."
                if video_mode == "i2v"
                else f"Generando video con {engine_label_vid_es}."
            )
        )
        try:
            vid_plan = _build_validated(extract_json_object(response.content), response.context_length)
            return await self._localize_plan_to_spanish(
                vid_plan,
                fallback_reply=fallback_vid_reply_es,
                user_is_english=user_is_english,
            )
        except (PromptTranslationError, ValidationError) as first_err:
            scene_ctx = (
                f"\nVerified starting frame scene: {source_scene_prompt[:550]}"
                if video_mode == "i2v" and source_scene_prompt
                else ""
            )
            repair_messages = [
                ChatMessageInput(
                    role="system",
                    content=(
                        "Generate ONE strictly valid JSON object with keys: "
                        "scene_context, positive_prompt, negative_prompt, edit_instruction, assistant_reply, reasoning. "
                        "CRITICAL: `positive_prompt` MUST be 45-95 words of vivid 100% ENGLISH video motion "
                        "and camera description anchored to the existing scene and the user's EXACT requested "
                        "action/effects at natural real-time speed (no Spanish words, no static-photo phrasing, "
                        "no unrequested flames/fire, and no unrequested slow-motion). "
                        "Return ONLY the raw JSON object."
                    ),
                ),
                ChatMessageInput(
                    role="user",
                    content=(
                        f"User video request: {visual_for_llm}{scene_ctx}\n"
                        f"Previous attempt error to fix: {first_err}\n"
                        f"Snippet: {response.content[:300]}"
                    ),
                    image_path=input_image_path if has_vision else None,
                ),
            ]
            repair_resp = await client.chat(
                model_id=model_id,
                messages=repair_messages,
                temperature=0.3,
                max_tokens=token_budget,
                context_length=context_length,
                json_mode=use_json_mode,
            )
            total_duration_ms += repair_resp.duration_ms
            try:
                vid_plan = _build_validated(
                    extract_json_object(repair_resp.content),
                    repair_resp.context_length or response.context_length,
                )
                return await self._localize_plan_to_spanish(
                    vid_plan,
                    fallback_reply=fallback_vid_reply_es,
                    user_is_english=user_is_english,
                )
            except (PromptTranslationError, ValidationError) as second_err:
                raise PromptTranslationError(
                    f"Failed to validate video PromptPlan after repair attempt: {second_err}"
                ) from second_err

    def _validate_plan(
        self,
        *,
        raw_obj: dict[str, Any],
        profile: GenerationProfile,
        preset_id: QualityPresetId,
        preset_steps: int,
        default_width: int,
        default_height: int,
        mode: Literal["t2i", "edit"],
        image_engine: ImageEngineId,
        checkpoint_name: str | None,
        is_full_body: bool,
        posture: PostureKind,
        has_vision: bool,
        client_provider: Literal["lmstudio", "ollama"],
        model_id: str,
        llm_duration_ms: int,
        context_length: int | None,
        llm_reasoning_extra: str,
        param_overrides: dict[str, Any],
        user_prompt: str = "",
        intent: PromptIntentSpec | None = None,
        source_scene_prompt: str | None = None,
        has_mask: bool = False,
        allow_english_reply: bool = False,
    ) -> PromptPlan:
        positive = str(raw_obj.get("positive_prompt") or "").strip()
        if len(positive) < 12:
            raise PromptTranslationError("Missing or too-short `positive_prompt` in LLM JSON.")

        if mode == "t2i" and intent is not None and intent.is_costume_swap:
            # Deterministically enforce both unmasked wearer identity and full body-part costume mapping
            positive = enforce_costume_swap_blueprint(positive, intent)

        lang_issue = validate_english_visual_prompt(positive)
        if lang_issue is not None:
            raise PromptTranslationError(lang_issue)

        if intent is not None:
            audit_issues = audit_prompt_hallucinations(
                positive_prompt=positive,
                intent=intent,
                mode=mode,
                source_scene_prompt=source_scene_prompt,
            )
            if audit_issues:
                raise PromptTranslationError(
                    "Hallucination guard rejected prompt: " + " | ".join(audit_issues)
                )

        # Check for VLM automatic localized surgical mask (when user did NOT paint a manual mask)
        auto_mask_boxes: list[list[int]] = []
        auto_mask_label = ""
        is_auto_masked = False
        parsed_edit_target = classify_edit_target(user_prompt) if mode == "edit" else "other"
        skip_kontext_garment_automask = (
            image_engine == "flux_kontext"
            and parsed_edit_target in ("top", "bottom")
            and not intent.wants_nude_or_undress
        )
        if (
            mode == "edit"
            and not has_mask
            and has_vision
            and not is_global_image_edit(user_prompt)
            and not skip_kontext_garment_automask
        ):
            raw_boxes = raw_obj.get("edit_region_boxes") or raw_obj.get("boxes")
            raw_region_prompt = str(
                raw_obj.get("edit_region_prompt") or raw_obj.get("patch_prompt") or ""
            ).strip()
            candidate_boxes = validate_auto_mask_boxes(raw_boxes)
            if (
                candidate_boxes
                and len(raw_region_prompt) >= 12
                and validate_english_visual_prompt(raw_region_prompt) is None
            ):
                auto_mask_boxes = candidate_boxes
                auto_mask_label = str(
                    raw_obj.get("edit_region_label") or raw_obj.get("target_label") or ""
                ).strip()[:60]
                positive = raw_region_prompt
                is_auto_masked = True

        effective_has_mask = has_mask or is_auto_masked
        is_video_keyframe = bool(param_overrides.get("for_video_keyframe"))
        is_talking_keyframe = bool(is_video_keyframe and param_overrides.get("for_talking_character"))
        allow_keyframe_text = has_explicit_visible_text_request(user_prompt)
        if is_video_keyframe:
            # Z-Image-Turbo runs at CFG=1.0 (negative ignored), so avoid priming "subtitles/text" tokens in positive prompt
            positive = sanitize_visual_video_prompt(
                positive,
                allow_text=allow_keyframe_text,
                include_no_text_clause=(image_engine != "z_image_turbo"),
            )
            if is_talking_keyframe and not is_full_body and not effective_has_mask:
                positive = re.sub(
                    r"\b(?:wide(?:-angle)?\s+)?(?:full[- ]body|full[- ]length|head[- ]to[- ]toe|distant\s+wide|long\s+shot|wide\s+shot)\b",
                    "medium close-up framed from the chest up",
                    positive,
                    flags=re.IGNORECASE,
                )
                first_18 = " ".join(positive.lower().split()[:20])
                if not any(
                    cue in first_18
                    for cue in ("chest-up", "chest up", "shoulders up", "head and shoulders")
                ):
                    positive = (
                        "Cinematic medium close-up film still framed from the chest up, 50mm cinema lens, "
                        "subject's face large and sharply focused with natural balanced depth of field keeping the surrounding environment clearly legible, "
                        f"{positive}"
                    )

        # Posture-coherent reinforcement for full-body framing (front-loaded for CLIP-L)
        if is_full_body and not effective_has_mask:
            # Telephoto portrait lenses (85mm+) and shallow DoF fight full-body framing in SDXL/DiT
            positive = FULL_BODY_PORTRAIT_LENS_RE.sub("28mm wide-angle lens", positive)
            positive = FULL_BODY_SHALLOW_DOF_RE.sub("natural deep focus", positive)
        lowered_pos = positive.lower()
        effective_posture = posture if posture != "standing" else detect_posture(positive)
        first_chunk = " ".join(lowered_pos.split()[:22])
        if is_full_body and not effective_has_mask:
            has_front_wide = any(cue in first_chunk for cue in FULL_BODY_FRONT_CUES)
            has_floor_feet = any(cue in lowered_pos for cue in FLOOR_FEET_CUES)
            if effective_posture == "lying":
                if not has_front_wide:
                    positive = (
                        "Wide full-length photograph capturing the entire reclining body from head to "
                        f"toes completely visible inside the frame, {positive}"
                    )
            elif effective_posture == "seated":
                if not has_front_wide:
                    positive = (
                        "Wide full-length photograph showing the entire seated figure from head to "
                        f"feet completely visible inside the frame, {positive}"
                    )
            else:
                has_head_face = any(cue in lowered_pos for cue in HEAD_FACE_CUES)
                if image_engine == "z_image_turbo":
                    if not has_front_wide:
                        positive = (
                            "Full-body photograph on a 35mm lens showing the entire standing figure from "
                            f"head and face down to feet completely visible inside the frame, {positive}"
                        )
                    elif not has_floor_feet:
                        positive = (
                            f"{positive.rstrip('.')}. Full head, face, and feet grounded on the floor "
                            "completely visible inside the frame."
                        )
                elif not has_front_wide:
                    positive = (
                        "Distant wide full-body shot, full head, face and feet completely visible "
                        f"inside the frame, ample headroom, {positive}"
                    )
                elif not has_head_face or not has_floor_feet:
                    positive = (
                        f"{positive.rstrip('.')}. Full head, face and feet completely visible "
                        "inside the frame with ample headroom."
                    )
            lowered_pos = positive.lower()

        lowered_user = user_prompt.lower()
        mentions_feet = any(cue in lowered_user for cue in FOOT_ANATOMY_CUES)
        # Strip Spanish toe phrases before hand-cue detection so 'dedos de los pies' never triggers hands
        user_without_toe_phrases = re.sub(
            r"\b(?:dedos?|debo)\s+(?:de\s+los\s+pies|del\s+pie)\b",
            "",
            lowered_user,
        )
        mentions_hands = any(cue in user_without_toe_phrases for cue in HAND_EDIT_CUES)
        mentions_deformity = any(cue in lowered_user for cue in ANATOMY_DEFORMITY_CUES)
        raw_detailer = str(param_overrides.get("detailer_mode") or "").strip().lower()
        is_auto_detailer = raw_detailer == "auto"

        anatomy_plan = resolve_auto_anatomy_plan(
            user_prompt=user_prompt,
            positive_prompt=positive,
            mode=mode,
            profile_id=profile.id,
            image_engine=image_engine,
            quality_preset=preset_id,
            is_full_body=is_full_body,
            posture=effective_posture,
            has_mask=effective_has_mask,
            subject_count=intent.subject_count if intent is not None else "unspecified",
            mentions_hands=mentions_hands,
            mentions_feet=mentions_feet,
            mentions_deformity=mentions_deformity,
            auto_detailer=is_auto_detailer,
        )

        if (
            anatomy_plan.apply_foot_positive
            and "five toes" not in lowered_pos
            and "foot anatomy" not in lowered_pos
        ):
            positive = f"{positive.rstrip('.')}, five toes, natural foot anatomy."
            lowered_pos = positive.lower()
        if (
            anatomy_plan.apply_hand_positive
            and "five fingers" not in lowered_pos
            and "hand anatomy" not in lowered_pos
        ):
            positive = f"{positive.rstrip('.')}, five fingers, natural hand anatomy."
            lowered_pos = positive.lower()

        if (
            intent is not None
            and intent.subject_count == "single"
            and not effective_has_mask
            and not any(tok in lowered_pos for tok in ("solo", "single person", "single subject", "1girl", "1boy"))
        ):
            positive = f"{positive.rstrip('.')}, solo single person."
            lowered_pos = positive.lower()

        if (
            profile.id == "realism"
            and mode == "t2i"
            and profile.realism_anchor
            and not any(cue in lowered_pos for cue in PHOTO_REALISM_CUES)
        ):
            positive = f"{positive.rstrip('.')}. {profile.realism_anchor}"

        negative = str(raw_obj.get("negative_prompt") or "").strip() or profile.negative_directives
        extra_neg_guards: list[str] = []
        if is_video_keyframe and not allow_keyframe_text:
            extra_neg_guards.extend(
                ("subtitles", "captions", "overlaid text", "water droplets on skin", "water beads on face")
            )
        if image_engine == "sdxl_checkpoint" or is_auto_masked:
            extra_neg_guards.extend(SDXL_UNIVERSAL_NEGATIVE_GUARDS)
            if is_full_body and not effective_has_mask:
                extra_neg_guards.extend(SDXL_FULL_BODY_NEGATIVE_GUARDS)
            if intent is not None and intent.subject_count == "single" and not effective_has_mask:
                extra_neg_guards.extend(SINGLE_SUBJECT_NEGATIVE_GUARDS)
            if effective_has_mask and not any(k in lowered_user for k in ("cara", "rostro", "cabeza", "pelo", "cabello", "ojos", "face", "head", "hair")):
                extra_neg_guards.extend(
                    ("extra head", "second face", "miniature person", "double head", "duplicate face", "floating head", "pillow")
                )
        if anatomy_plan.apply_foot_negative:
            extra_neg_guards.extend(SDXL_FOOT_NEGATIVE_GUARDS)
        if anatomy_plan.apply_hand_negative:
            extra_neg_guards.extend(SDXL_HAND_ANATOMY_NEGATIVE_GUARDS)
        if extra_neg_guards:
            neg_lower = negative.lower()
            dedup_extras: list[str] = []
            for g in extra_neg_guards:
                if g not in neg_lower and g not in dedup_extras:
                    dedup_extras.append(g)
            if dedup_extras:
                negative = f"{negative.rstrip(', ')}, {', '.join(dedup_extras)}"
        edit_instruction = str(raw_obj.get("edit_instruction") or "").strip()
        if mode == "edit" and not edit_instruction:
            edit_instruction = positive[:240]
        elif mode == "t2i":
            edit_instruction = ""

        is_sdxl = image_engine == "sdxl_checkpoint"
        is_z_image = image_engine == "z_image_turbo"
        resolved_ckpt = checkpoint_name or (
            "unrealvisionXLPhotoreal_cinematicEdition.safetensors"
            if is_sdxl
            else (
                "z-image-turbo-Q5_K_M.gguf"
                if is_z_image
                else "flux1-kontext-dev-Q4_K_M.gguf"
            )
        )
        engine_display = (
            "SDXL"
            if is_sdxl
            else ("Z-Image-Turbo" if is_z_image else "FLUX.1 Kontext Dev")
        )

        assistant_reply = str(raw_obj.get("assistant_reply") or "").strip()
        if not assistant_reply or (
            not allow_english_reply
            and user_prompt
            and not looks_like_english_only(user_prompt)
            and (looks_like_english_only(assistant_reply) or looks_predominantly_english(assistant_reply))
        ):
            assistant_reply = (
                f"Editando imagen con perfil {profile.name} en {engine_display}."
                if mode == "edit"
                else f"Generando imagen con perfil {profile.name} en {engine_display}."
            )

        reasoning = str(raw_obj.get("reasoning") or "").strip()
        if not reasoning and llm_reasoning_extra:
            reasoning = llm_reasoning_extra[:500]

        # Deterministic parameters: NEVER let small LLMs hallucinate 512x512 or 40 steps!
        raw_seed = param_overrides.get("seed")
        if raw_seed in (None, "", 0, -1):
            seed = _generate_seed()
        else:
            try:
                parsed_seed = int(raw_seed)
                seed = parsed_seed if parsed_seed > 0 else _generate_seed()
            except (TypeError, ValueError):
                seed = _generate_seed()

        use_fast_lora = (
            bool(param_overrides.get("use_fast_lora"))
            and preset_id == "fast"
            and not effective_has_mask
            and not is_z_image
        )
        default_shift: float | None = None
        if is_z_image:
            z_recipe = get_z_image_recipe(preset_id)
            default_guidance = z_recipe.cfg
            default_steps = z_recipe.steps
            default_sampler = z_recipe.sampler_name
            default_scheduler = z_recipe.scheduler
            default_denoise = 1.0
            default_pag_scale = 0.0
            default_hires_polish = False
            default_shift = z_recipe.shift
        elif is_sdxl:
            sdxl_recipe = get_sdxl_recipe(preset_id, use_fast_lora=use_fast_lora)
            default_guidance = sdxl_recipe.cfg
            default_steps = sdxl_recipe.steps
            default_sampler = sdxl_recipe.sampler_name
            default_scheduler = sdxl_recipe.scheduler
            default_denoise = profile.defaults.sdxl_img2img_denoise if mode == "edit" else 1.0
            # Masked local inpainting with DifferentialDiffusion works cleanly at 0.78-0.82
            # inside the crop (color/garment/toe swaps) while unmasked pixels stay 100% locked.
            if mode == "edit" and effective_has_mask:
                default_denoise = (
                    0.82
                    if (mentions_feet or mentions_deformity or (intent and intent.wants_nude_or_undress))
                    else 0.78
                )
            # Malformed toes/feet or explicit anatomical deformities need stronger denoise (>= 0.62)
            # in global SDXL img2img so extra/fused digits can actually be redrawn instead of preserved.
            elif anatomy_plan.boost_anatomy_denoise:
                default_denoise = max(default_denoise, 0.62)
            default_pag_scale = sdxl_recipe.pag_scale
            default_hires_polish = sdxl_recipe.hires_polish if mode == "t2i" else False
        else:
            default_guidance = (
                profile.defaults.guidance_edit
                if mode == "edit"
                else (3.5 if use_fast_lora else profile.defaults.guidance_t2i)
            )
            default_steps = (
                FLUX_TURBO_FAST_STEPS
                if use_fast_lora
                else (max(preset_steps, profile.defaults.steps) if mode == "edit" else preset_steps)
            )
            default_sampler = profile.defaults.sampler_name
            default_scheduler = profile.defaults.scheduler
            default_denoise = (
                (
                    0.82
                    if (mentions_feet or mentions_deformity or (intent and intent.wants_nude_or_undress))
                    else 0.78
                )
                if is_auto_masked
                else profile.defaults.denoise
            )
            default_pag_scale = 0.0
            default_hires_polish = False

        # Resolve Face/Hand Detailer mode:
        # - Manual explicit 'off' / 'face' / 'face_hands' from UI/API is strictly honored.
        # - Intelligent 'auto' mode delegates to `anatomy_plan.detailer_mode` (context-aware).
        # - Omitted (legacy/direct API): 'off' by default except surgical SDXL enhance_fix edits.
        resolved_detailer: DetailerMode = "off"
        if is_z_image or is_auto_masked:
            # Z-Image-Turbo and 1024px auto-masked local crop inpainting do not need extra YOLO passes
            resolved_detailer = "off"
        elif raw_detailer in ("face", "face_hands"):
            resolved_detailer = raw_detailer  # type: ignore[assignment]
        elif raw_detailer == "off":
            resolved_detailer = "off"
        elif is_auto_detailer:
            resolved_detailer = anatomy_plan.detailer_mode
        elif is_sdxl and mode == "edit" and profile.id == "enhance_fix" and not mentions_feet:
            resolved_detailer = "face_hands" if mentions_hands else "face"

        final_anatomy_guards = list(anatomy_plan.anatomy_guards)
        if resolved_detailer in ("face", "face_hands") and "face" not in final_anatomy_guards:
            final_anatomy_guards.insert(0, "face")
        if resolved_detailer == "face_hands" and "hands" not in final_anatomy_guards:
            final_anatomy_guards.append("hands")

        # Respect explicit user overrides; otherwise use deterministic preset + inferred aspect
        width = param_overrides.get("width") or default_width
        height = param_overrides.get("height") or default_height
        steps = param_overrides.get("steps") or default_steps
        guidance = param_overrides.get("guidance") or default_guidance

        params = GenerationParams(
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=seed,
            sampler_name=str(param_overrides.get("sampler_name") or default_sampler),
            scheduler=str(param_overrides.get("scheduler") or default_scheduler),
            denoise=float(param_overrides.get("denoise") or default_denoise),
            pag_scale=float(param_overrides.get("pag_scale", default_pag_scale)),
            hires_polish=bool(param_overrides.get("hires_polish", default_hires_polish)),
            use_fast_lora=use_fast_lora and ("steps" not in param_overrides or param_overrides.get("steps") is None),
            detailer_mode=resolved_detailer,
            shift=default_shift,
        )

        interpreted_spanish = "" if looks_like_english_only(user_prompt) else user_prompt
        scene_context = str(raw_obj.get("scene_context") or "").strip()[:320]

        auto_reason = (
            f"Auto: máscara quirúrgica VLM ({auto_mask_label or 'región'}) · 1024 px (resto 100% intacto)"
            if is_auto_masked
            else (anatomy_plan.reason if is_auto_detailer else "")
        )

        location = ""
        if is_video_keyframe:
            source = str(raw_obj.get("location_source") or "").strip()
            hint = str(raw_obj.get("location_en") or "").strip()
            if (3 <= len(source) <= 100 and source.casefold() in visual_directions(user_prompt).casefold()
                    and 1 <= len(hint.split()) <= 10 and re.fullmatch(r"[\w' -]{3,90}", hint)):
                location = hint
        return PromptPlan(
            location_hint=location,
            mode=mode,
            profile_id=profile.id,
            image_engine=image_engine,
            checkpoint_name=resolved_ckpt,
            interpreted_spanish=interpreted_spanish,
            scene_context=scene_context,
            positive_prompt=positive,
            negative_prompt=negative,
            edit_instruction=edit_instruction,
            assistant_reply=assistant_reply,
            reasoning=reasoning or f"Preset '{preset_id}' ({params.width}x{params.height}, {params.steps} pasos).",
            params=params,
            detailer_auto=is_auto_detailer,
            anatomy_guards=final_anatomy_guards,
            auto_detailer_reason=auto_reason,
            auto_mask_boxes=auto_mask_boxes,
            auto_mask_label=auto_mask_label,
            used_vision=has_vision,
            brain_provider=client_provider,
            brain_model=model_id,
            llm_duration_ms=llm_duration_ms,
            context_length=context_length,
        )
