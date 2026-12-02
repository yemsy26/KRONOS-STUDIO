"""Agentic pre-processing, intent routing, and anti-hallucination guards for local LLMs."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

AUTO_PROFILE_ID = "auto"

SINGLE_SUBJECT_NEGATIVE_GUARDS = (
    "two people",
    "multiple people",
    "2girls",
    "2boys",
    "two women",
    "duplicate",
    "twin",
    "clone",
    "couple",
    "crowd",
)

# Conservative word-boundary typo fixes for frequent Spanish/English visual prompts
TYPO_CORRECTIONS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bchiba\b", re.IGNORECASE), "chica", "chiba -> chica"),
    (re.compile(r"\bchibas\b", re.IGNORECASE), "chicas", "chibas -> chicas"),
    (re.compile(r"\botimo\s+prime\b", re.IGNORECASE), "Optimus Prime", "otimo prime -> Optimus Prime"),
    (re.compile(r"\boptimo\s+prime\b", re.IGNORECASE), "Optimus Prime", "optimo prime -> Optimus Prime"),
    (re.compile(r"\btranforme\b", re.IGNORECASE), "Transformer", "tranforme -> Transformer"),
    (re.compile(r"\btranformer\b", re.IGNORECASE), "Transformer", "tranformer -> Transformer"),
    (re.compile(r"\bpisina\b", re.IGNORECASE), "piscina", "pisina -> piscina"),
    (re.compile(r"\bdebo\s+de\s+los\s+pies\b", re.IGNORECASE), "dedos de los pies", "debo -> dedos"),
    (re.compile(r"\bdebos\b", re.IGNORECASE), "dedos", "debos -> dedos"),
)

MULTIPLE_PEOPLE_CUES = (
    "dos mujeres",
    "dos chicas",
    "dos hombres",
    "dos personas",
    "tres ",
    "cuatro ",
    "pareja",
    "grupo",
    "multitud",
    "amigos",
    "amigas",
    "gemelas",
    "gemelos",
    "personas ",
    "mujeres ",
    "hombres ",
    "chicas ",
    "chicos ",
    "two women",
    "two girls",
    "two men",
    "two people",
    "three people",
    "couple",
    "group of",
    "crowd",
    "multiple people",
    "twins",
    " y un ",
    " y una ",
)

SINGLE_PERSON_CUES = (
    "una mujer",
    "mujer ",
    "una chica",
    "chica ",
    "un hombre",
    "hombre ",
    "un chico",
    "chico ",
    "una joven",
    "una persona",
    "una arquitecta",
    "una violinista",
    "una fotografa",
    "una fotógrafa",
    "un personaje",
    "un guerrero",
    "una modelo",
    "retrato de",
    "ella ",
    "a woman",
    "a girl",
    "a man",
    "a boy",
    "young woman",
    "single woman",
    "single person",
    "solo ",
    "1girl",
    "1boy",
    "portrait of",
)

CLOSEUP_OR_WIDE_CUES = (
    "primer plano",
    "close-up",
    "closeup",
    "macro",
    "paisaje",
    "landscape",
    "panoramic",
    "panorámic",
    "horizontal",
    "16:9",
)

NAMED_ENTITY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("optimus prime", ("optimus", "transformer", "autobot")),
    ("transformer", ("transformer", "optimus", "mecha", "robot")),
    ("bob esponja", ("spongebob", "sponge")),
    ("spongebob", ("spongebob", "sponge")),
    ("leica", ("leica", "camera")),
    ("batman", ("batman",)),
    ("spider-man", ("spider-man", "spiderman")),
    ("spiderman", ("spider-man", "spiderman")),
    ("iron man", ("iron man", "ironman")),
    ("goku", ("goku",)),
    ("naruto", ("naruto",)),
    ("pikachu", ("pikachu",)),
    ("darth vader", ("darth vader", "vader")),
    ("shrek", ("shrek",)),
    ("mono android", ("monkey", "android", "robot")),
    ("mono androide", ("monkey", "android", "robot")),
)

UNDRESS_OR_NUDE_CUES = (
    "quitar la ropa",
    "quita la ropa",
    "quítale la ropa",
    "quitale la ropa",
    "sin ropa",
    "dejarla desnuda",
    "dejarlo desnudo",
    "completamente desnuda",
    "completamente desnudo",
    "desnuda",
    "desnudo",
    "remove clothes",
    "remove all clothing",
    "undress",
    "nude",
    "naked",
)

NUDITY_OUTPUT_CUES = (
    "nude",
    "naked",
    "unclothed",
    "undressed",
    "bare skin",
    "bare body",
    "topless",
    "no clothing",
    "without clothes",
)

PLURAL_OUTPUT_CUES = (
    "two women",
    "two girls",
    "two men",
    "two people",
    "three people",
    "a couple of",
    "group of people",
    "twin sisters",
    "two figures",
    "several people",
)

ALIEN_OUTDOOR_DRIFT_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("forest", ("bosque", "selva", "forest", "woods", "árbol", "arbol", "tree")),
    ("sunlit grass", ("césped", "cesped", "pasto", "prado", "grass", "lawn", "parque", "park")),
    ("beach", ("playa", "mar", "océano", "oceano", "arena", "beach", "ocean", "sea")),
    ("desert", ("desierto", "dunas", "desert", "dune")),
    ("mountain", ("montaña", "montana", "mountain", "alps")),
)


class PromptIntentSpec(BaseModel):
    """Deterministic pre-LLM intent specification to anchor small local models."""

    normalized_prompt: str
    normalizations: list[str] = Field(default_factory=list)
    subject_count: Literal["single", "multiple", "unspecified"] = "unspecified"
    is_single_standing_person: bool = False
    required_entities: list[str] = Field(default_factory=list)
    wants_nude_or_undress: bool = False
    has_mask: bool = False


def normalize_user_prompt(raw: str) -> tuple[str, list[str]]:
    """Apply conservative typo normalizations so small LLMs don't misinterpret visual nouns."""
    text = raw.strip()
    notes: list[str] = []
    for pattern, repl, note in TYPO_CORRECTIONS:
        updated = pattern.sub(repl, text)
        if updated != text:
            text = updated
            notes.append(note)
    return text, notes


def resolve_auto_profile(
    user_prompt: str,
    *,
    has_input_image: bool,
    has_mask: bool = False,
) -> str:
    """Deterministically route `profile_id='auto'` to the best specialized V1 profile."""
    normalized, _ = normalize_user_prompt(user_prompt)
    low = normalized.lower()

    if has_input_image:
        if any(
            k in low
            for k in ("a anime", "estilo anime", "en anime", "como anime", "to anime", "into anime")
        ):
            return "real_to_anime"
        if any(
            k in low
            for k in (
                "a real",
                "en real",
                "foto real",
                "realista",
                "live action",
                "to real",
                "photorealistic",
            )
        ):
            return "anime_to_real"
        if any(
            k in low
            for k in (
                "corrige",
                "corregir",
                "arregla",
                "arreglar",
                "mejora",
                "mejorar",
                "mal formado",
                "deformad",
                "dedos",
                "pies",
                "ojos",
                "borros",
                "fix",
                "repair",
                "enhance",
            )
        ):
            return "enhance_fix"
        if has_mask or any(
            k in low
            for k in (
                "ropa",
                "vestido",
                "camisa",
                "chaqueta",
                "pantal",
                "zapatos",
                "gafas",
                "collar",
                "quitar",
                "quita",
                "ponle",
                "cambia",
                "cambiar",
                "color",
                "objeto",
                "desnuda",
                "desnudo",
            )
        ):
            return "objects_apparel"
        return "realism"

    # T2I mode: NEVER route to edit-only profiles (`real_to_anime`, `anime_to_real`, `enhance_fix`)
    if any(
        k in low
        for k in (
            "anime",
            "manga",
            "ilustración",
            "ilustracion",
            "dibujo",
            "caricatura",
            "chibi",
            "cartoon",
            "personaje para niños",
            "personaje para ninos",
        )
    ):
        return "anime"
    if any(
        k in low
        for k in (
            "producto",
            "taza de",
            "reloj ",
            "perfume",
            "botella",
            "zapatilla",
            "camiseta sola",
            "logo",
            "logotipo",
            "empaque",
        )
    ) and not any(k in low for k in SINGLE_PERSON_CUES):
        return "objects_apparel"
    return "realism"


def analyze_prompt_intent(
    user_prompt: str,
    *,
    mode: Literal["t2i", "edit"],
    has_mask: bool = False,
    posture: str = "standing",
    is_full_body: bool = False,
) -> PromptIntentSpec:
    """Extract deterministic subject count, entities, and edit intent before calling the LLM."""
    normalized, notes = normalize_user_prompt(user_prompt)
    low = f" {normalized.lower()} "

    subject_count: Literal["single", "multiple", "unspecified"] = "unspecified"
    if any(cue in low for cue in MULTIPLE_PEOPLE_CUES):
        subject_count = "multiple"
    elif any(cue in low for cue in SINGLE_PERSON_CUES):
        subject_count = "single"

    wants_nude = any(cue in low for cue in UNDRESS_OR_NUDE_CUES)

    required_entities: list[str] = []
    for trigger, _aliases in NAMED_ENTITY_ALIASES:
        if trigger in low:
            required_entities.append(trigger)

    # Single standing person (not lying/seated, not close-up/landscape) fits vertical 832x1216
    # much better than 1024x1024 on SDXL, preventing side-by-side duplicate people.
    is_single_standing = (
        mode == "t2i"
        and subject_count == "single"
        and posture == "standing"
        and not is_full_body
        and not any(cue in low for cue in CLOSEUP_OR_WIDE_CUES)
    )

    return PromptIntentSpec(
        normalized_prompt=normalized,
        normalizations=notes,
        subject_count=subject_count,
        is_single_standing_person=is_single_standing,
        required_entities=required_entities,
        wants_nude_or_undress=wants_nude,
        has_mask=has_mask,
    )


def audit_prompt_hallucinations(
    *,
    positive_prompt: str,
    intent: PromptIntentSpec,
    mode: Literal["t2i", "edit"],
    source_scene_prompt: str | None = None,
) -> list[str]:
    """Audit LLM-generated positive_prompt against user intent & source scene to catch hallucinations."""
    issues: list[str] = []
    pos_low = positive_prompt.lower()
    user_low = intent.normalized_prompt.lower()

    # 1. Single-subject count violation
    if intent.subject_count == "single" and any(p in pos_low for p in PLURAL_OUTPUT_CUES):
        issues.append(
            "User requested ONE single subject, but `positive_prompt` describes multiple people. "
            "Rewrite for strictly ONE solo person."
        )

    # 2. Iconic named entity dropped (e.g. 'Optimus Prime' swallowed by profile text)
    alias_map = dict(NAMED_ENTITY_ALIASES)
    for entity in intent.required_entities:
        aliases = alias_map.get(entity, (entity,))
        if not any(alias in pos_low for alias in aliases):
            issues.append(
                f"User explicitly requested '{entity}', but `positive_prompt` omitted it. "
                f"Include '{entity}' prominently as the main subject."
            )

    # 3. Ignored explicit undress/nude edit instruction
    if (
        mode == "edit"
        and intent.wants_nude_or_undress
        and not any(cue in pos_low for cue in NUDITY_OUTPUT_CUES)
    ):
        issues.append(
            "User explicitly asked to remove clothing / render nude, but `positive_prompt` ignored it. "
            "Include clear bare-skin/nude visual description matching the requested edit."
        )

    # 4. Hallucinated outdoor environment during edit when original scene is known
    if mode == "edit" and source_scene_prompt and not intent.has_mask:
        src_low = source_scene_prompt.lower()
        for out_term, user_triggers in ALIEN_OUTDOOR_DRIFT_TERMS:
            if (
                out_term in pos_low
                and out_term not in src_low
                and not any(t in user_low for t in user_triggers)
            ):
                issues.append(
                    f"`positive_prompt` hallucinated an unrelated setting ('{out_term}') not present "
                    "in the original image or user request. Keep the original setting strictly unchanged."
                )
                break

    return issues


def build_detailer_region_prompts(
    *,
    positive_prompt: str,
    profile_id: str,
) -> dict[str, str]:
    """Generate focused CLIP prompts for FaceDetailer crops so global backgrounds don't dilute details."""
    is_anime = profile_id in ("anime", "real_to_anime")
    pos_low = positive_prompt.lower()

    # Extract concise identity/lighting tokens if present so crop stays faithful to subject
    traits: list[str] = []
    for token in (
        "asian",
        "russian",
        "european",
        "latina",
        "african",
        "blonde hair",
        "black hair",
        "brown hair",
        "red hair",
        "young woman",
        "young man",
        "woman",
        "man",
        "girl",
        "smiling",
        "glasses",
        "natural daylight",
        "golden hour",
        "soft window light",
        "warm indoor lighting",
    ):
        if token in pos_low and token not in traits:
            traits.append(token)
        if len(traits) >= 4:
            break
    trait_prefix = f"{', '.join(traits)}, " if traits else ""

    if is_anime:
        face_pos = (
            f"{trait_prefix}high-detail modern Japanese anime face close-up, crisp clean lineart, "
            "symmetric expressive anime eyes, refined cel shading"
        )
        hand_pos = (
            f"{trait_prefix}detailed anime hand, five natural fingers, clean ink linework, "
            "accurate hand anatomy and proportions"
        )
    else:
        face_pos = (
            f"{trait_prefix}raw candid DSLR close-up of a natural human face, sharp realistic eyes "
            "and eyelashes, authentic natural skin texture and pores, matching ambient light"
        )
        hand_pos = (
            f"{trait_prefix}detailed photorealistic human hand, five natural fingers, realistic "
            "knuckles and nails, natural skin texture, accurate hand anatomy, matching ambient light"
        )

    face_neg = (
        "asymmetric eyes, cross-eyed, deformed face, plastic doll skin, airbrushed, blurry eyes, "
        "uncanny valley, lowres, jpeg artifacts"
    )
    hand_neg = (
        "extra fingers, polydactyly, fused fingers, mutated hands, malformed hands, deformed fingers, "
        "missing fingers, six fingers, twisted fingers, bad hands, blurry, lowres"
    )
    return {
        "face_positive": face_pos,
        "face_negative": face_neg,
        "hand_positive": hand_pos,
        "hand_negative": hand_neg,
    }
