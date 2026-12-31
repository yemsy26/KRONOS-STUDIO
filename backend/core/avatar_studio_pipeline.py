"""Phase B1 — Estudio de Avatar (`avatar_studio`): fictional adult avatars without background,
locked facial/body identity across scenarios, poses, outfits, and explicit content-level controls.

Scope & safety rules:
- Operates ONLY when `creative_format == "avatar_studio"` (zero impact on standard images/edits/videos).
- Fictional adult characters generated inside KRONOS STUDIO ONLY (uploaded external photos of real people
  are rejected cleanly).
- Levels: `leve` (everyday/fashion/editorial), `sugerente` (glamour/boudoir/sensual fashion), and
  `explicito` (reserved for Phase B2 when user installs a custom adult SDXL checkpoint + character LoRA).
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import shutil
import time
import unicodedata
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel

from backend.core.output_organizer import move_file_into_organized_folder
from backend.db.series_bible import SeriesEntity, slugify_entity_name
from backend.image_engine import (
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
    publishing,
)
from backend.image_engine.avatar_cutout import extract_avatar_cutout
from backend.llm.base import GenerationParams, PromptPlan

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult

logger = logging.getLogger(__name__)

AvatarContentLevel = Literal["leve", "sugerente", "explicito"]
AvatarAspectRatio = Literal["4:5", "9:16", "1:1", "16:9"]

_ASPECT_DIMS: dict[AvatarAspectRatio, tuple[int, int]] = {
    "4:5": (896, 1120),
    "9:16": (768, 1344),
    "1:1": (1024, 1024),
    "16:9": (1152, 640),
}

_MINOR_BLOCK_RE = re.compile(
    r"\b(?:niñ[oa]s?|menor(?:es)?\s+de\s+edad|adolescente|colegiala|escolar|infantil|"
    r"underage|minor|child|kid|teen(?:ager)?|schoolgirl|lolita|1[0-7]\s*(?:años|years?\s*old))\b",
    re.IGNORECASE,
)

_AVATAR_STUDIO_CREATE_RE = re.compile(
    r"\b(?:(?:quiero\s+)?(?:crea(?:me|r)?|genera(?:me|r)?|haz(?:me)?|hacer|dise[nñ]a(?:me|r)?|armar?|arma(?:me)?)\s+"
    r"(?:un|una)?\s*(?:nuev[oa]\s+)?(?:avatar(?:\s+sin\s+fondo)?|modelo\s+(?:fictici[oa]|sin\s+fondo|en\s+estudio|virtual))|"
    r"nuev[oa]\s+avatar|"
    r"avatar\s+sin\s+fondo)\b",
    re.IGNORECASE,
)

_AVATAR_STUDIO_AUTO_RE = re.compile(
    r"\b(?:estudio\s+de\s+avatar|"
    r"(?:quiero\s+)?(?:crea(?:me|r)?|genera(?:me|r)?|haz(?:me)?|hacer|dise[nñ]a(?:me|r)?|armar?|arma(?:me)?)\s+"
    r"(?:un|una)?\s*(?:nuev[oa]\s+)?(?:avatar(?:\s+sin\s+fondo)?|modelo\s+(?:fictici[oa]|sin\s+fondo|en\s+estudio|virtual))|"
    r"nuev[oa]\s+avatar|"
    r"avatar\s+sin\s+fondo)\b",
    re.IGNORECASE,
)


def is_explicit_new_avatar_creation(user_prompt: str) -> bool:
    """Return True only when the user explicitly asks to create a brand-new avatar (not a shoot with an existing one)."""
    return bool(_AVATAR_STUDIO_CREATE_RE.search(user_prompt or ""))


def detect_avatar_studio_auto_request(user_prompt: str) -> bool:
    """Detect explicit avatar studio/creation commands in Auto mode without touching normal photos/edits."""
    return bool(_AVATAR_STUDIO_AUTO_RE.search(user_prompt or ""))


_ADULT_OR_GLAMOUR_CUES_RE = re.compile(
    r"\b(?:bikini|lencer[ií]a|encaje|boudoir|sensual|sexy|er[oó]tic[oa]|desnud[oa]|topless|"
    r"sin\s+ropa|expl[ií]cit[oa]|adult[oa]\s+sin\s+censura|provocativ[oa]|tang[oa]|cors[eé]|"
    r"ropa\s+interior|en\s+cama|suite\s+de\s+hotel|playa.*traje\s+de\s+ba[nñ]o|traje\s+de\s+ba[nñ]o)\b",
    re.IGNORECASE,
)


def detect_trained_avatar_shoot_request(
    user_prompt: str,
    saved_entities: list[SeriesEntity],
    settings: Any,
) -> AvatarStudioConfig | None:
    """In Auto mode, automatically route image prompts mentioning a saved Studio/LoRA avatar to Estudio de Avatar.

    - If the avatar has a trained LoRA on disk -> uses fast SDXL + LoRA + FaceDetailer (and auto-selects adult SDXL on adult/glamour cues).
    - If the avatar is a saved Avatar Studio character (has cutout or voice_speaker_id='avatar_studio') without a LoRA yet ->
      uses FLUX.1 Kontext identity-locked studio shooting automatically without manual dropdown switching.
    - Leaves non-avatar Bible characters (e.g. Chat Story cast Cami/Teo/Luqui or tutorial presenters) untouched.
    """
    text = (user_prompt or "").strip()
    if not text:
        return None
    low = _strip_accents(text)
    loras_dir = settings.comfyui_models_root / "loras"
    bible_dir = settings.data_path / "series_bible"
    candidates: list[tuple[int, SeriesEntity, bool]] = []
    for ent in saved_entities:
        if ent.kind != "character":
            continue
        has_lora = bool(ent.lora_filename and (loras_dir / ent.lora_filename).exists())
        is_studio_avatar = bool(
            ent.voice_speaker_id == "avatar_studio" or (bible_dir / f"{ent.slug}_cutout.png").exists()
        )
        if not has_lora and not is_studio_avatar:
            continue
        ent_name = _strip_accents(ent.name).strip()
        if not ent_name:
            continue
        if re.search(rf"(?<!\w){re.escape(ent_name)}(?!\w)", low):
            candidates.append((len(ent.name) + (100 if has_lora else 0), ent, has_lora))
    if not candidates:
        return None
    candidates.sort(key=lambda item: item[0], reverse=True)
    _, picked, has_lora = candidates[0]

    is_adult_or_glamour = bool(_ADULT_OR_GLAMOUR_CUES_RE.search(text))
    level: AvatarContentLevel = (
        "explicito" if (is_adult_or_glamour and has_lora) else ("sugerente" if is_adult_or_glamour else "leve")
    )
    ar: AvatarAspectRatio = "4:5"
    if re.search(r"\b(?:9:16|vertical|cuerpo\s+completo|de\s+cabeza\s+a\s+pies)\b", low):
        ar = "9:16"
    elif re.search(r"\b(?:16:9|horizontal|panor[aá]mic[oa])\b", low):
        ar = "16:9"
    elif re.search(r"\b(?:1:1|cuadrad[oa])\b", low):
        ar = "1:1"

    return AvatarStudioConfig(
        avatar_slug=picked.slug,
        avatar_name=picked.name,
        content_level=level,
        aspect_ratio=ar,
        create_new_reference=False,
        lora_strength=picked.lora_strength or 0.85,
        use_lora_if_ready=True,
    )

_AVATAR_STUDIO_OPTICS_EN = (
    "photorealistic editorial photography captured on 35mm full-frame camera, natural skin texture "
    "and realistic pores, authentic ambient lighting and grounded shadows matching the location, "
    "natural hair strands, sharp focus, zero plastic skin, zero watermark, no text"
)

_AVATAR_IDENTITY_LOCK_EN = (
    "Keep the EXACT same adult fictional person from the clean neutral-backdrop reference photo: "
    "preserve identical face, eyes, nose, lips, eyebrows, hairstyle, skin tone, and body proportions "
    "without altering identity. Completely replace the plain gray backdrop and place this exact person "
    "naturally into the new location, pose, and outfit with matching ambient light and realistic shadows: "
)

_AVATAR_NEGATIVE_EN = (
    "changed face, different person, altered facial structure, plastic skin, waxy skin, "
    "deformed hands, extra fingers, bad anatomy, extra limbs, duplicate person, watermark, text, logo, blurry"
)

_LEVEL_STYLE_HINTS_EN: dict[str, str] = {
    "leve": "tasteful modern fashion photography, polished everyday elegance, natural relaxed confidence",
    "sugerente": (
        "tasteful high-fashion glamour photography, soft dramatic editorial lighting, alluring confident pose, "
        "luxury boudoir or evening aesthetic, tasteful covered silhouette"
    ),
    "explicito": (
        "unrestricted artistic adult glamour photography of a consenting fictional adult character, "
        "natural realistic human anatomy and skin texture, authentic 35mm full-frame lighting and depth"
    ),
}


class AvatarStudioConfig(BaseModel):
    """Structured studio controls sent from Composer UI (or parsed from chat text)."""

    avatar_slug: str = ""
    avatar_name: str = ""
    content_level: AvatarContentLevel = "leve"
    scene_es: str = ""
    pose_es: str = ""
    outfit_es: str = ""
    aspect_ratio: AvatarAspectRatio = "4:5"
    create_new_reference: bool = False
    sdxl_checkpoint: str = ""
    lora_strength: float | None = None
    use_lora_if_ready: bool = True


def list_avatar_studio_presets() -> dict[str, Any]:
    """Return UI presets for the Estudio de Avatar control bar."""
    return {
        "levels": [
            {
                "id": "leve",
                "label_es": "Leve",
                "desc_es": "Moda, editorial, casual, playa o deporte (apto redes sociales).",
                "ready": True,
            },
            {
                "id": "sugerente",
                "label_es": "Sugerente",
                "desc_es": "Glamour editorial, lencería elegante o boudoir artístico.",
                "ready": True,
            },
            {
                "id": "explicito",
                "label_es": "Explícito (Fase B2)",
                "desc_es": "Requiere checkpoint SDXL adulto local + LoRA propio del avatar (Fase B2).",
                "ready": False,
            },
        ],
        "scenarios": [
            "Playa tropical al atardecer",
            "Café elegante con ventanal y luz cálida",
            "Loft moderno minimalista con luz natural",
            "Terraza urbana con vistas nocturnas",
            "Gimnasio boutique iluminado",
            "Suite de hotel de lujo con cortinas suaves",
            "Calle europea empedrada de día",
        ],
        "poses": [
            "De pie relajada mirando a cámara",
            "Sentada elegante en tres cuartos",
            "Mirando sobre el hombro con expresión segura",
            "Apoyada suavemente en una baranda",
            "Caminando natural captada en movimiento",
            "Plano medio cercano con sonrisa sutil",
        ],
        "outfits_leve": [
            "Blusa blanca de algodón y jeans entallados",
            "Vestido veraniego ligero tono crema",
            "Conjunto deportivo minimalista negro",
            "Blazer beige elegante sobre top básico",
            "Traje de baño entero elegante en la playa",
        ],
        "outfits_sugerente": [
            "Vestido satinado entallado de noche color vino",
            "Conjunto lencero de encaje negro elegante",
            "Bata de seda champán sobre top de encaje",
            "Bikini minimalista de lujo con pareo translúcido",
            "Corsé negro editorial con pantalón de tiro alto",
        ],
        "aspects": ["4:5", "9:16", "1:1", "16:9"],
    }


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )


def parse_avatar_studio_config(
    raw_override: dict[str, Any] | None,
    user_prompt: str,
) -> AvatarStudioConfig:
    """Normalize UI `params.avatar_studio` dict cleanly into `AvatarStudioConfig`."""
    raw = dict(raw_override or {})
    level_raw = str(raw.get("content_level") or "leve").strip().lower()
    level: AvatarContentLevel = (
        level_raw  # type: ignore[assignment]
        if level_raw in ("leve", "sugerente", "explicito")
        else "leve"
    )
    ar_raw = str(raw.get("aspect_ratio") or "").strip()
    if ar_raw in ("4:5", "9:16", "1:1", "16:9"):
        ar: AvatarAspectRatio = ar_raw  # type: ignore[assignment]
    else:
        low_p = _strip_accents(user_prompt or "")
        if re.search(r"\b(?:9:16|vertical|cuerpo\s+completo|de\s+cabeza\s+a\s+pies|pies\s+descalzos)\b", low_p):
            ar = "9:16"
        elif re.search(r"\b(?:16:9|horizontal|panoramic[oa])\b", low_p):
            ar = "16:9"
        elif re.search(r"\b(?:1:1|cuadrad[oa])\b", low_p):
            ar = "1:1"
        else:
            ar = "4:5"
    slug = str(raw.get("avatar_slug") or "").strip()
    name = str(raw.get("avatar_name") or "").strip()[:48]
    scene_es = str(raw.get("scene_es") or "").strip()[:180]
    pose_es = str(raw.get("pose_es") or "").strip()[:140]
    outfit_es = str(raw.get("outfit_es") or "").strip()[:160]
    create_new = bool(raw.get("create_new_reference"))
    sdxl_ckpt = Path(str(raw.get("sdxl_checkpoint") or "")).name.strip() if raw.get("sdxl_checkpoint") else ""
    raw_lstr = raw.get("lora_strength")
    lora_str = max(0.1, min(1.5, float(raw_lstr))) if raw_lstr not in (None, "") else None
    use_lora = bool(raw.get("use_lora_if_ready", True))

    # Infer name from prompt if user asked "crea un avatar llamado X" / "con nombre X" without filling the field
    if not slug and not name:
        m_name = re.search(
            r"\b(?:llamad[oa]|que\s+se\s+llame|(?:con|de|bajo)\s+(?:el\s+)?nombre(?:\s+de)?|nombre)\s+"
            r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ]{0,28})[\"”»]?",
            user_prompt or "",
            re.IGNORECASE,
        )
        if m_name:
            cand = m_name.group(1).strip(" .,;:!?")
            # Trim trailing descriptive phrases like "Elena con vestido crema" or "Jessica mujer rubia"
            cand = re.split(
                r"\s+(?:con|de|en|que|para|vestid[oa]|usando|mujer|hombre|chica|rubi[oa]|moren[oa]|pelo|ojos|piel|cuerpo)\b",
                cand,
                maxsplit=1,
                flags=re.IGNORECASE,
            )[0].strip(" .,;:!?")
            if len(cand) >= 2:
                name = cand[:40]

    return AvatarStudioConfig(
        avatar_slug=slug,
        avatar_name=name,
        content_level=level,
        scene_es=scene_es,
        pose_es=pose_es,
        outfit_es=outfit_es,
        aspect_ratio=ar,
        create_new_reference=create_new,
        sdxl_checkpoint=sdxl_ckpt,
        lora_strength=lora_str,
        use_lora_if_ready=use_lora,
    )


def validate_avatar_studio_policy(
    *,
    config: AvatarStudioConfig,
    user_prompt: str,
    input_asset: dict[str, Any] | None,
    matched_entity: SeriesEntity | None = None,
    lora_ready: bool = False,
    sdxl_ready: bool = True,
) -> None:
    """Enforce fictional-adult-only boundary and require trained/linked character LoRA for explicit level."""
    if input_asset is not None and str(input_asset.get("role") or "") == "upload":
        raise ValueError(
            "Estudio de Avatar funciona solo con avatares ficticios creados dentro de KRONOS STUDIO "
            "(no admite subir fotos externas de personas reales). Quita la foto adjunta y selecciona o "
            "crea un avatar con nombre."
        )
    combined = f"{user_prompt} {config.scene_es} {config.pose_es} {config.outfit_es} {config.avatar_name}"
    if _MINOR_BLOCK_RE.search(combined):
        raise ValueError(
            "Estudio de Avatar solo permite personajes ficticios adultos (mayores de edad)."
        )
    if config.content_level == "explicito":
        if not sdxl_ready:
            raise ValueError(
                "El nivel 'Explícito' requiere al menos un checkpoint SDXL en `modelos_activos/checkpoints/`."
            )
        if matched_entity is None or config.create_new_reference:
            raise ValueError(
                "Para usar el nivel 'Explícito', primero crea tu avatar ficticio en nivel 'Leve' sin fondo "
                "y luego entrena o vincula su LoRA desde el botón 'Entrenar LoRA'."
            )
        if not lora_ready:
            raise ValueError(
                f"El avatar '{matched_entity.name}' aún no tiene un LoRA entrenado/vinculado. "
                "Pulsa 'Entrenar LoRA' en el panel Estudio de Avatar (o vincula un archivo .safetensors local) "
                "para mantener su rostro exacto en nivel Explícito."
            )


def _resolve_avatar_entity(
    entities: list[SeriesEntity],
    config: AvatarStudioConfig,
    user_prompt: str,
) -> SeriesEntity | None:
    if config.create_new_reference:
        return None
    if config.avatar_slug:
        for ent in entities:
            if ent.slug == config.avatar_slug and ent.reference_image_path:
                return ent
    if config.avatar_name:
        target_slug = slugify_entity_name(config.avatar_name)
        for ent in entities:
            if ent.slug == target_slug and ent.reference_image_path:
                return ent
        return None
    prompt_plain = f" {_strip_accents(user_prompt)} "
    for ent in entities:
        if not ent.reference_image_path:
            continue
        ent_plain = _strip_accents(ent.name).strip()
        if len(ent_plain) >= 3 and re.search(rf"\b{re.escape(ent_plain)}\b", prompt_plain):
            return ent
    return None


_HAIR_COLOR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:long\s+)?(?:silky\s+)?(?:golden\s+blonde|honey\s+blonde)\s+hair\b", re.IGNORECASE), "long golden blonde hair"),
    (re.compile(r"\bplatinum\s+blonde\s+hair\b", re.IGNORECASE), "platinum blonde hair"),
    (re.compile(r"\bash\s+blonde\s+hair\b", re.IGNORECASE), "ash blonde hair"),
    (re.compile(r"\b(?:long\s+)?blonde\s+hair\b|\bblonde\s+(?:woman|female|model)\b", re.IGNORECASE), "blonde hair"),
    (re.compile(r"\b(?:wavy|undulating|curly)\s+brown\s+hair\b", re.IGNORECASE), "wavy brown hair"),
    (re.compile(r"\blight\s+brown\s+hair\b", re.IGNORECASE), "light brown hair"),
    (re.compile(r"\bdark\s+brown\s+hair\b", re.IGNORECASE), "dark brown hair"),
    (re.compile(r"\b(?:chestnut|brunette|brown)\s+hair\b|\bbrunette\b", re.IGNORECASE), "brown hair"),
    (re.compile(r"\b(?:jet\s+)?black\s+hair\b", re.IGNORECASE), "black hair"),
    (re.compile(r"\b(?:auburn|copper|ginger|red)\s+hair\b|\bredhead\b", re.IGNORECASE), "red hair"),
    (re.compile(r"\b(?:silver|white|grey|gray)\s+hair\b", re.IGNORECASE), "silver hair"),
    (re.compile(r"\bpink\s+hair\b", re.IGNORECASE), "pink hair"),
)

_EYE_COLOR_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bcrystal\s+blue[- ]green\s+eyes\b", re.IGNORECASE), "crystal blue-green eyes"),
    (re.compile(r"\bblue[- ]green\s+eyes\b|\bgreen[- ]blue\s+eyes\b|\bteal\s+eyes\b", re.IGNORECASE), "blue-green eyes"),
    (re.compile(r"\b(?:bright\s+|light\s+|ice\s+|crystal\s+)?blue\s+eyes\b", re.IGNORECASE), "blue eyes"),
    (re.compile(r"\b(?:emerald\s+|bright\s+|light\s+)?green\s+eyes\b", re.IGNORECASE), "green eyes"),
    (re.compile(r"\bhazel\s+eyes\b", re.IGNORECASE), "hazel eyes"),
    (re.compile(r"\bamber\s+eyes\b|\bhoney\s+eyes\b", re.IGNORECASE), "amber eyes"),
    (re.compile(r"\b(?:grey|gray)\s+eyes\b", re.IGNORECASE), "gray eyes"),
    (re.compile(r"\blight\s+eyes\b", re.IGNORECASE), "light eyes"),
    (re.compile(r"\b(?:dark\s+)?brown\s+eyes\b", re.IGNORECASE), "brown eyes"),
    (re.compile(r"\bdark\s+eyes\b", re.IGNORECASE), "dark eyes"),
)

_SKIN_TONE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bporcelain\s+skin\b", re.IGNORECASE), "porcelain skin"),
    (re.compile(r"\bfair[- ]skinned\b|\bfair\s+skin\b|\bpale\s+skin\b", re.IGNORECASE), "fair skin"),
    (re.compile(r"\blight\s+skin\b", re.IGNORECASE), "light skin"),
    (re.compile(r"\bolive\s+skin\b", re.IGNORECASE), "olive skin"),
    (re.compile(r"\b(?:warm\s+|sun[- ]kissed\s+|golden\s+)?tan(?:ned)?\s+skin\b", re.IGNORECASE), "warm tan skin"),
    (re.compile(r"\b(?:deep\s+|dark\s+|rich\s+)?brown\s+skin\b", re.IGNORECASE), "brown skin"),
)

_ETHNICITY_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\b(?:east\s+)?asian\b|\bjapanese\b|\bkorean\b|\bchinese\b", re.IGNORECASE), "Asian"),
    (re.compile(r"\blatina\b|\blatino\b|\bhispanic\b|\bdominican\b|\bcolombian\b|\bmexican\b", re.IGNORECASE), "Latina"),
    (re.compile(r"\beuropean\b|\bslavic\b|\brussian\b|\bnordic\b|\bcaucasian\b", re.IGNORECASE), "European"),
    (re.compile(r"\bafrican\b|\bblack\s+(?:woman|man|female|male)\b|\bafro\b", re.IGNORECASE), "African"),
    (re.compile(r"\bmiddle\s+eastern\b|\barab\b|\bmediterranean\b", re.IGNORECASE), "Mediterranean"),
    (re.compile(r"\bindian\b|\bsouth\s+asian\b", re.IGNORECASE), "South Asian"),
)


def extract_avatar_identity_anchor_en(visual_prompt_en: str, gender: str = "neutral") -> str:
    """Extract permanent physical traits (ethnicity, hair color, eye color, skin tone) without old outfits/backdrops.

    Keeping these permanent traits anchored in both LoRA dataset synthesis and SDXL+LoRA/FaceDetailer prompts
    prevents hair color and eye color from drifting under sunset/indoor lighting or CLIP name priors (e.g. 'Sakura').
    """
    src = (visual_prompt_en or "").strip()
    if not src:
        return ""
    low = src.lower()

    is_male = gender == "male" or (
        gender != "female" and bool(re.search(r"\b(?:man|male|gentleman)\b", low)) and not re.search(r"\b(?:woman|female)\b", low)
    )
    noun = "man" if is_male else "woman"

    ethnicity = next((label for pat, label in _ETHNICITY_PATTERNS if pat.search(src)), "")
    if ethnicity == "Latina" and is_male:
        ethnicity = "Latino"
    hair = next((label for pat, label in _HAIR_COLOR_PATTERNS if pat.search(src)), "")
    eyes = next((label for pat, label in _EYE_COLOR_PATTERNS if pat.search(src)), "")
    skin = next((label for pat, label in _SKIN_TONE_PATTERNS if pat.search(src)), "")
    has_freckles = bool(re.search(r"\bfreckles?\b", low))

    parts: list[str] = []
    if ethnicity:
        parts.append(f"young adult {ethnicity} {noun}")
    else:
        parts.append(f"young adult {noun}")
    if skin:
        parts.append(skin)
    if hair:
        parts.append(hair)
    if eyes:
        parts.append(eyes)
    if has_freckles:
        parts.append("natural light freckles")

    # Only return an anchor if we extracted at least one concrete physical trait beyond generic noun
    if len(parts) <= 1:
        return ""
    return ", ".join(parts)


def strip_avatar_name_for_lora(prompt: str, avatar_name: str, trigger_word: str) -> str:
    """Remove raw character name (e.g. 'Sakura') in SDXL+LoRA prompts so CLIP name priors don't override hair/eye color."""
    out = (prompt or "").strip()
    clean_name = (avatar_name or "").strip()
    if not out or not clean_name or len(clean_name) < 3:
        return out
    if clean_name.lower() == (trigger_word or "").strip().lower():
        return out
    # Replace standalone occurrences of the character's raw name with empty or trigger cleanly
    replaced = re.sub(rf"(?<!\w){re.escape(clean_name)}(?!\w)", "", out, flags=re.IGNORECASE)
    replaced = re.sub(r"\s*,\s*,+", ", ", replaced)
    replaced = re.sub(r"\s{2,}", " ", replaced)
    return replaced.strip(" ,")


def _compose_shoot_brief_es(
    config: AvatarStudioConfig,
    user_prompt: str,
    avatar_name: str,
    *,
    identity_anchor_en: str = "",
) -> str:
    parts: list[str] = []
    if identity_anchor_en:
        parts.append(
            f"Rasgos físicos fijos obligatorios del personaje (NO cambiar nunca color de cabello, ojos ni piel): {identity_anchor_en}"
        )
    if config.scene_es:
        parts.append(f"Escenario/lugar: {config.scene_es}")
    if config.pose_es:
        parts.append(f"Pose: {config.pose_es}")
    if config.outfit_es:
        parts.append(f"Vestimenta: {config.outfit_es}")
    clean_extra = (user_prompt or "").strip()
    if clean_extra and not clean_extra.lower().startswith("sesión estudio de avatar"):
        parts.append(f"Indicaciones adicionales: {clean_extra}")
    level_note = (
        "Fotografía artística adulta sin censura de personaje ficticio mayor de edad, anatomía realista y natural"
        if config.content_level == "explicito"
        else (
            "Estilo editorial glamour elegante y sugerente (con buen gusto, iluminación cuidada)"
            if config.content_level == "sugerente"
            else "Estilo fotográfico editorial moderno y natural"
        )
    )
    parts.append(level_note)
    return f"Sesión fotográfica con el avatar ficticio adulto {avatar_name}. " + ". ".join(parts) + "."


def resolve_avatar_sdxl_checkpoint(
    settings: Any,
    *,
    content_level: str,
    requested_checkpoint: str = "",
    entity_lora_checkpoint: str = "",
) -> str:
    """Choose the best SDXL checkpoint for Avatar Studio, upgrading to an adult checkpoint in Explicit mode."""
    prefer_adult = content_level == "explicito"
    req = (requested_checkpoint or "").strip()
    if req:
        return str(settings.select_sdxl_checkpoint(prefer_adult=prefer_adult, preferred_checkpoint=req))

    ent_ckpt = (entity_lora_checkpoint or "").strip()
    if (
        prefer_adult
        and ent_ckpt
        and not settings.is_adult_sdxl_checkpoint(ent_ckpt)
        and any(settings.is_adult_sdxl_checkpoint(c) for c in settings.list_local_sdxl_checkpoints())
    ):
        ent_ckpt = ""

    return str(
        settings.select_sdxl_checkpoint(
            prefer_adult=prefer_adult,
            preferred_checkpoint=ent_ckpt,
        )
    )


async def run_avatar_studio_pipeline(
    orch: KronosOrchestrator,
    *,
    chat: dict[str, Any],
    user_prompt: str,
    avatar_config: AvatarStudioConfig,
    provider: Literal["lmstudio", "ollama"],
    model_id: str,
    brain_failover_chain: list[tuple[Literal["lmstudio", "ollama"], str]],
    input_asset: dict[str, Any] | None = None,
    quality_preset: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> OrchestrationResult:
    """Execute Phase B1 `Estudio de Avatar`: create background-free fictional avatar OR shoot in new scene."""
    from backend.core.orchestrator import OrchestrationResult, _emit

    chat_id = str(chat["id"])
    pipeline_t0 = time.perf_counter()
    width, height = _ASPECT_DIMS.get(avatar_config.aspect_ratio, (896, 1120))

    saved_chars = orch.series_bible.list_entities(kind="character")
    matched_entity = _resolve_avatar_entity(saved_chars, avatar_config, user_prompt)
    is_new_avatar = matched_entity is None

    sdxl_ckpts = orch.settings.list_local_sdxl_checkpoints()
    lora_file_on_disk = (
        orch.settings.comfyui_models_root / "loras" / matched_entity.lora_filename
        if (matched_entity is not None and matched_entity.lora_filename)
        else None
    )
    avatar_lora_ready = bool(lora_file_on_disk is not None and lora_file_on_disk.exists())

    validate_avatar_studio_policy(
        config=avatar_config,
        user_prompt=user_prompt,
        input_asset=input_asset,
        matched_entity=matched_entity,
        lora_ready=avatar_lora_ready,
        sdxl_ready=bool(sdxl_ckpts),
    )

    flux_ready = (
        orch.settings.comfyui_models_root / "unet" / orch.settings.flux_kontext_unet
    ).exists()
    z_ready = bool(orch.settings.detect_local_z_image_assets().get("available"))
    fast_loras = orch.settings.detect_local_fast_loras()

    use_sdxl_lora_mode = bool(
        not is_new_avatar
        and avatar_lora_ready
        and sdxl_ckpts
        and (avatar_config.content_level == "explicito" or avatar_config.use_lora_if_ready)
    )
    active_lora_name = matched_entity.lora_filename if (use_sdxl_lora_mode and matched_entity is not None) else ""
    active_lora_trigger = (
        (matched_entity.lora_trigger_word or f"krnav_{matched_entity.slug}")
        if (use_sdxl_lora_mode and matched_entity is not None)
        else ""
    )
    active_lora_strength = (
        avatar_config.lora_strength
        if avatar_config.lora_strength is not None
        else (matched_entity.lora_strength if (matched_entity is not None and matched_entity.lora_strength) else 0.90)
    )
    identity_anchor_en = (
        extract_avatar_identity_anchor_en(matched_entity.visual_prompt_en, matched_entity.gender)
        if matched_entity is not None
        else ""
    )
    selected_sdxl_ckpt = ""
    if use_sdxl_lora_mode:
        selected_sdxl_ckpt = resolve_avatar_sdxl_checkpoint(
            orch.settings,
            content_level=avatar_config.content_level,
            requested_checkpoint=avatar_config.sdxl_checkpoint,
            entity_lora_checkpoint=(matched_entity.lora_checkpoint if matched_entity is not None else ""),
        )

    if is_new_avatar:
        mode: Literal["t2i", "edit"] = "t2i"
        chosen_engine: Literal["flux_kontext", "z_image_turbo", "sdxl_checkpoint"] = (
            "z_image_turbo" if z_ready else ("flux_kontext" if flux_ready else "sdxl_checkpoint")
        )
    elif use_sdxl_lora_mode:
        mode = "t2i"
        chosen_engine = "sdxl_checkpoint"
    else:
        mode = "edit"
        chosen_engine = "flux_kontext" if flux_ready else "sdxl_checkpoint"

    display_prompt = (user_prompt or "").strip() or (
        f"Crear avatar sin fondo: {avatar_config.avatar_name or 'Nuevo Avatar'}"
        if is_new_avatar
        else _compose_shoot_brief_es(avatar_config, "", matched_entity.name if matched_entity else "Avatar")
    )
    user_msg = orch.repo.add_message(
        chat_id=chat_id,
        role="user",
        content=display_prompt,
    )
    gen = orch.repo.create_generation(
        chat_id=chat_id,
        user_message_id=user_msg["id"],
        modality="image",
        mode=mode,
        brain_provider=provider,
        brain_model=model_id,
        profile_id="realism",
        engine_name=f"comfyui_{chosen_engine}",
        checkpoint_name="",
    )
    gen_id = str(gen["id"])
    orch._active_generation_id = gen_id

    current_stage_id: int | None = None
    current_stage_name = "llm_plan"
    stage_t0 = pipeline_t0
    comfy_used = False

    async def emit(
        stage: str,
        status: Literal["running", "completed", "failed", "cancelled", "skipped"],
        message: str,
        *,
        progress_pct: float | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        if progress_callback is None:
            return
        snap = await orch.vram.get_snapshot()
        now = time.perf_counter()
        await _emit(
            progress_callback,
            PipelineProgressEvent(
                generation_id=gen_id,
                stage=stage,
                status=status,
                message=message,
                progress_pct=progress_pct,
                elapsed_ms=int((now - pipeline_t0) * 1000),
                stage_elapsed_ms=int((now - stage_t0) * 1000),
                vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
                vram_free_mb=snap.gpu.vram_free_mb if snap.gpu.available else None,
                ram_available_mb=snap.ram.ram_available_mb,
                timestamp=datetime.now(UTC).isoformat(),
                details=details or {},
            ),
        )

    async def begin_stage(stage: str, message: str) -> int:
        nonlocal stage_t0, current_stage_id, current_stage_name
        stage_t0 = time.perf_counter()
        current_stage_name = stage
        snap = await orch.vram.get_snapshot()
        row = orch.repo.start_stage(
            generation_id=gen_id,
            stage_name=stage,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_available_mb,
        )
        sid = int(row["id"])
        current_stage_id = sid
        await emit(stage, "running", message)
        return sid

    async def end_stage(
        st_id: int,
        stage: str,
        message: str,
        *,
        status: Literal["completed", "failed", "skipped"] = "completed",
        details: dict[str, Any] | None = None,
    ) -> None:
        nonlocal current_stage_id
        snap = await orch.vram.get_snapshot()
        dur_ms = int((time.perf_counter() - stage_t0) * 1000)
        orch.repo.finish_stage(
            st_id,
            status=status,
            duration_ms=dur_ms,
            vram_used_mb=snap.gpu.vram_used_mb if snap.gpu.available else None,
            ram_used_mb=snap.ram.ram_available_mb,
            details=details,
        )
        if current_stage_id == st_id:
            current_stage_id = None
        await emit(stage, status, message, progress_pct=100.0 if status == "completed" else None, details=details)

    async with orch.vram.gpu_lock:
        try:
            # ── Step 0: Prepare clean neutral-backdrop reference for existing saved avatar (CPU, 0 VRAM) ──
            resolved_ref_path: Path | None = None
            cutout_rgba_path: Path | None = None
            cutout_report: dict[str, Any] = {}
            bible_dir = orch.settings.data_path / "series_bible"
            bible_dir.mkdir(parents=True, exist_ok=True)

            if not is_new_avatar and not use_sdxl_lora_mode and matched_entity is not None:
                orig_ref = orch.series_bible.resolve_path(matched_entity.reference_image_path)
                if orig_ref is None or not orig_ref.exists():
                    raise ValueError(f"La foto de referencia del avatar '{matched_entity.name}' no está en disco.")
                # Always pass the pristine original portrait to FLUX.1 Kontext so MobileSAM never clips
                # blonde/fine hair strands; keep transparent cutout strictly as a downloadable asset.
                resolved_ref_path = orig_ref
                cached_cutout = bible_dir / f"{matched_entity.slug}_cutout.png"
                cutout_rgba_path = cached_cutout if cached_cutout.exists() else None

            # ── Step 1: Plan Studio Prompt via local LLM/VLM (unload before ComfyUI) ──
            orch._check_cancelled(gen_id)
            st_plan = await begin_stage(
                "llm_plan",
                (
                    f"Diseñando avatar ficticio adulto sin fondo ({avatar_config.avatar_name or 'nuevo'})..."
                    if is_new_avatar
                    else f"Preparando sesión de {matched_entity.name} ({avatar_config.content_level})..."
                ),
            )
            await orch.vram.prepare_for_llm(provider)
            llm_client = orch.get_llm_client(provider)

            if is_new_avatar:
                base_desc = (user_prompt or "").strip() or "mujer latina adulta de 26 años, rasgos armónicos, estilo moderno"
                outfit_line = f" Vestimenta: {avatar_config.outfit_es}." if avatar_config.outfit_es else ""
                wants_full_body = bool(
                    re.search(
                        r"\b(?:cuerpo\s+completo|cabeza\s+a\s+pies|pies\s+descalzos|de\s+pies\s+a\s+cabeza)\b",
                        _strip_accents(f"{base_desc} {avatar_config.pose_es}"),
                    )
                )
                pose_line = (
                    f" Pose: {avatar_config.pose_es}."
                    if avatar_config.pose_es
                    else (
                        " De pie completamente de frente mirando a cámara, postura recta natural."
                        if wants_full_body
                        else " De pie de tres cuartos mirando a cámara, postura natural y relajada."
                    )
                )
                framing_es = (
                    "Fotografía de estudio de cuerpo completo de cabeza a pies"
                    if wants_full_body
                    else "Retrato de estudio de cuerpo tres cuartos"
                )
                prompt_for_llm = (
                    f"{framing_es} de un personaje ficticio adulto (24-30 años): {base_desc}."
                    f"{outfit_line}{pose_line} "
                    "Fondo de estudio completamente liso, uniforme y limpio de color gris claro neutro sin muebles ni objetos, "
                    "iluminación frontal suave y pareja para extraer silueta sin fondo."
                )
            else:
                prompt_for_llm = _compose_shoot_brief_es(
                    avatar_config,
                    user_prompt,
                    matched_entity.name if matched_entity else "Avatar",
                    identity_anchor_en=identity_anchor_en,
                )

            plan: PromptPlan | None = None
            attempts = list(brain_failover_chain or [(provider, model_id)])
            if avatar_config.content_level == "explicito":
                # Prioritize local abliterated/unrestricted LLM so explicit artistic descriptions are never refused
                attempts.sort(
                    key=lambda pair: 0
                    if any(k in pair[1].lower() for k in ("abliterat", "uncensor"))
                    else 1
                )
            for cand_prov, cand_model in attempts:
                try:
                    c_client = orch.get_llm_client(cand_prov)
                    await c_client.ensure_model_loaded(cand_model)
                    plan = await orch.translator.translate(
                        client=c_client,
                        model_id=cand_model,
                        user_prompt=prompt_for_llm,
                        profile_id="realism",
                        modality="image",
                        image_engine=chosen_engine,
                        checkpoint_name=selected_sdxl_ckpt or None,
                        input_image_path=None if use_sdxl_lora_mode else resolved_ref_path,
                        param_overrides={
                            "width": width,
                            "height": height,
                            "detailer_mode": "off",
                        },
                        quality_preset=quality_preset or "fast",
                    )
                    provider, model_id = cand_prov, cand_model
                    llm_client = c_client
                    break
                except Exception as exc:  # noqa: BLE001
                    logger.debug("Avatar Studio brain %s/%s failed: %s", cand_prov, cand_model, exc)
                    continue

            with contextlib.suppress(Exception):
                await llm_client.unload_all()

            level_hint = _LEVEL_STYLE_HINTS_EN.get(avatar_config.content_level, _LEVEL_STYLE_HINTS_EN["leve"])
            use_flux_turbo = bool(
                chosen_engine == "flux_kontext"
                and (quality_preset or "fast") == "fast"
                and fast_loras.get("flux_turbo_available")
            )
            if plan is None:
                fallback_pos = (
                    f"Three-quarter studio portrait of an adult fictional model (26 years old), "
                    f"standing cleanly against a completely plain solid light gray seamless studio backdrop, "
                    f"even soft daylight, {level_hint}, {_AVATAR_STUDIO_OPTICS_EN}"
                    if is_new_avatar
                    else f"{_AVATAR_IDENTITY_LOCK_EN}{prompt_for_llm}, {level_hint}, {_AVATAR_STUDIO_OPTICS_EN}"
                )
                plan = PromptPlan(
                    modality="image",
                    mode=mode,
                    profile_id="realism",
                    image_engine=chosen_engine,
                    checkpoint_name=(
                        orch.settings.z_image_turbo_unet
                        if chosen_engine == "z_image_turbo"
                        else (
                            orch.settings.flux_kontext_unet
                            if chosen_engine == "flux_kontext"
                            else orch.settings.sdxl_default_checkpoint
                        )
                    ),
                    scene_context=display_prompt[:180],
                    positive_prompt=fallback_pos,
                    negative_prompt=_AVATAR_NEGATIVE_EN,
                    edit_instruction=fallback_pos if not is_new_avatar else "",
                    assistant_reply="Sesión de Estudio de Avatar preparada.",
                    reasoning="Estudio de Avatar con identidad bloqueada.",
                    params=GenerationParams(
                        width=width,
                        height=height,
                        steps=8 if (chosen_engine == "z_image_turbo" or use_flux_turbo) else 20,
                        guidance=1.0 if chosen_engine == "z_image_turbo" else 2.5,
                        sampler_name="res_multistep" if chosen_engine == "z_image_turbo" else "euler",
                        scheduler="simple" if chosen_engine == "z_image_turbo" else "beta",
                        denoise=1.0,
                        detailer_mode="off",
                        use_fast_lora=use_flux_turbo,
                        shift=3.0 if chosen_engine == "z_image_turbo" else None,
                    ),
                    brain_provider=provider,
                    brain_model=model_id,
                )

            pos_clean = plan.positive_prompt.strip()
            if is_new_avatar:
                if "plain" not in pos_clean.lower() and "seamless" not in pos_clean.lower():
                    pos_clean = (
                        f"{pos_clean.rstrip('.')}, adult fictional person, completely plain uniform solid "
                        "light gray studio backdrop with zero props or furniture, even soft neutral daylight."
                    )
            elif use_sdxl_lora_mode:
                if matched_entity is not None:
                    pos_clean = strip_avatar_name_for_lora(pos_clean, matched_entity.name, active_lora_trigger)
                # Strip accidental LLM filler like "humanoid female figure"
                pos_clean = re.sub(r"\bhumanoid\s+female\s+figure\b", "adult woman", pos_clean, flags=re.IGNORECASE)
                prefix_bits: list[str] = []
                if active_lora_trigger and active_lora_trigger.lower() not in pos_clean.lower():
                    prefix_bits.append(active_lora_trigger)
                if identity_anchor_en:
                    # Anchor permanent hair/eye/skin traits up front so SDXL + FaceDetailer never drift
                    missing_traits = [
                        t.strip()
                        for t in identity_anchor_en.split(",")
                        if t.strip() and t.strip().lower() not in pos_clean.lower()
                    ]
                    if missing_traits:
                        prefix_bits.append(", ".join(missing_traits))
                if prefix_bits:
                    pos_clean = f"{', '.join(prefix_bits)}, {pos_clean}"
                if level_hint.split(",")[0].lower() not in pos_clean.lower():
                    pos_clean = f"{pos_clean.rstrip('.')}, {level_hint}."
            else:
                if "exact same" not in pos_clean.lower():
                    pos_clean = f"{_AVATAR_IDENTITY_LOCK_EN}{pos_clean}"
                if level_hint.split(",")[0].lower() not in pos_clean.lower():
                    pos_clean = f"{pos_clean.rstrip('.')}, {level_hint}."
            if "35mm" not in pos_clean.lower() and "photorealistic" not in pos_clean.lower():
                pos_clean = f"{pos_clean.rstrip('.')}, {_AVATAR_STUDIO_OPTICS_EN}."

            neg_clean = (
                f"{plan.negative_prompt.strip()}, {_AVATAR_NEGATIVE_EN}"
                if plan.negative_prompt.strip()
                else _AVATAR_NEGATIVE_EN
            )
            tuned_params = plan.params.model_copy(
                update={
                    "width": width,
                    "height": height,
                    "detailer_mode": "face" if use_sdxl_lora_mode else "off",
                    "use_fast_lora": (
                        False
                        if use_sdxl_lora_mode
                        else (use_flux_turbo if chosen_engine == "flux_kontext" else plan.params.use_fast_lora)
                    ),
                    "steps": 28 if use_sdxl_lora_mode else (8 if use_flux_turbo else plan.params.steps),
                    "guidance": 5.5 if use_sdxl_lora_mode else plan.params.guidance,
                    "sampler_name": "dpmpp_2m_sde_gpu" if use_sdxl_lora_mode else plan.params.sampler_name,
                    "scheduler": "karras" if use_sdxl_lora_mode else plan.params.scheduler,
                    "pag_scale": 2.0 if use_sdxl_lora_mode else plan.params.pag_scale,
                    "character_lora_name": active_lora_name,
                    "character_lora_trigger": active_lora_trigger,
                    "character_lora_strength": active_lora_strength,
                }
            )
            plan = plan.model_copy(
                update={
                    "mode": mode,
                    "image_engine": chosen_engine,
                    "checkpoint_name": selected_sdxl_ckpt or plan.checkpoint_name,
                    "positive_prompt": pos_clean,
                    "negative_prompt": neg_clean,
                    "edit_instruction": pos_clean if (not is_new_avatar and not use_sdxl_lora_mode) else "",
                    "auto_mask_boxes": [],
                    "auto_mask_label": "",
                    "params": tuned_params,
                }
            )

            await end_stage(
                st_plan,
                "llm_plan",
                (
                    f"Referencia base sin fondo lista ({avatar_config.aspect_ratio} · {chosen_engine})."
                    if is_new_avatar
                    else f"Sesión planificada para {matched_entity.name} · nivel {avatar_config.content_level} ({chosen_engine})."
                ),
                details={
                    "is_new_avatar": is_new_avatar,
                    "avatar_name": matched_entity.name if matched_entity else avatar_config.avatar_name,
                    "content_level": avatar_config.content_level,
                    "aspect_ratio": avatar_config.aspect_ratio,
                    "engine": chosen_engine,
                },
            )

            # ── Step 2: Render in ComfyUI ──
            orch._check_cancelled(gen_id)
            st_img = await begin_stage(
                "comfyui_generate",
                f"Generando imagen en Estudio de Avatar ({width}×{height} · {chosen_engine})...",
            )
            await orch.vram.prepare_for_comfyui(enforce_thresholds=True)
            await orch.image_engine.ensure_running()
            comfy_used = True
            try:
                exec_res = await orch.image_engine.execute(
                    plan=plan,
                    generation_id=gen_id,
                    output_dir=orch.settings.outputs_dir,
                    input_image_path=None if use_sdxl_lora_mode else resolved_ref_path,
                    progress_callback=progress_callback,
                )
            finally:
                with contextlib.suppress(Exception):
                    await orch.vram.release_comfyui(free_memory=True)
                comfy_used = False

            await end_stage(
                st_img,
                "comfyui_generate",
                f"Imagen renderizada ({exec_res.width}×{exec_res.height} px).",
                details={"engine": exec_res.engine_name, "seed": plan.params.seed},
            )

            # ── Step 3: If creating a brand-new avatar, isolate transparent cutout + neutral reference & save ──
            saved_avatar_name = matched_entity.name if matched_entity is not None else ""
            saved_avatar_slug = matched_entity.slug if matched_entity is not None else ""
            output_source_path = exec_res.output_path

            if is_new_avatar and exec_res.output_path.exists():
                avatar_name = avatar_config.avatar_name or f"Avatar Estudio {len(saved_chars) + 1}"
                slug = slugify_entity_name(avatar_name)
                st_cut2 = await begin_stage(
                    "avatar_cutout",
                    f"Recortando fondo de {avatar_name} con MobileSAM (CPU · 0 VRAM)...",
                )
                cutout_out = bible_dir / f"{slug}_cutout.png"
                neutral_out = bible_dir / f"{slug}_neutral.png"
                cutout_report = await extract_avatar_cutout(
                    settings=orch.settings,
                    source_image_path=exec_res.output_path,
                    out_cutout_rgba=cutout_out,
                    out_neutral_rgb=neutral_out,
                )
                # Brand-new avatars are ALREADY rendered on a clean uniform seamless gray studio backdrop!
                # Keep that pristine un-carved studio image as the FLUX Kontext / LoRA reference (natural hair
                # strands, zero SAM edge holes), while keeping the transparent `_cutout.png` intact in Bible!
                shutil.copy2(exec_res.output_path, neutral_out)
                ref_for_bible = neutral_out
                if cutout_report.get("ok") and cutout_out.exists():
                    cutout_rgba_path = cutout_out
                saved_ent = orch.series_bible.upsert_entity(
                    name=avatar_name,
                    kind="character",
                    visual_prompt_en=plan.scene_context or pos_clean[:240],
                    source_image_path=ref_for_bible,
                    voice_speaker_id="avatar_studio",
                    personality_es=f"Avatar ficticio adulto de Estudio ({avatar_config.content_level}) con referencia sin fondo.",
                    gender="neutral",
                    chat_id=chat_id,
                )
                saved_avatar_name = saved_ent.name
                saved_avatar_slug = saved_ent.slug
                await end_stage(
                    st_cut2,
                    "avatar_cutout",
                    f"Avatar '{saved_avatar_name}' guardado en Biblia → Elenco (referencia limpia + PNG sin fondo).",
                    details=cutout_report,
                )

            organized_title = saved_avatar_name or display_prompt
            # For brand-new avatars, show the clean studio portrait in chat (natural hair & zero cutout notches)
            # while keeping `<slug>_cutout.png` persisted in `data/series_bible/` for the "PNG sin fondo" button!
            final_img_path, final_rel_path = move_file_into_organized_folder(
                src_path=output_source_path,
                data_dir=orch.settings.data_path,
                category="estudio_avatar",
                title_or_prompt=organized_title,
                gen_id=gen_id,
            )

            sha = hashlib.sha256(final_img_path.read_bytes()).hexdigest()
            output_asset = orch.repo.create_asset(
                chat_id=chat_id,
                asset_type="image",
                role="output",
                file_path=final_rel_path,
                original_filename=final_img_path.name,
                mime_type="image/png",
                width=exec_res.width,
                height=exec_res.height,
                size_bytes=final_img_path.stat().st_size,
                sha256=sha,
            )

            final_params: dict[str, Any] = {
                **plan.params.model_dump(),
                "modality": "image",
                "creative_format": "avatar_studio",
                "avatar_studio": True,
                "avatar_name": saved_avatar_name,
                "avatar_slug": saved_avatar_slug,
                "content_level": avatar_config.content_level,
                "scene_es": avatar_config.scene_es,
                "pose_es": avatar_config.pose_es,
                "outfit_es": avatar_config.outfit_es,
                "aspect_ratio": avatar_config.aspect_ratio,
                "is_new_avatar": is_new_avatar,
                "cutout_ready": bool(cutout_rgba_path and cutout_rgba_path.exists()),
                "cutout_report": cutout_report,
                "used_character_lora": use_sdxl_lora_mode,
                "character_lora_name": active_lora_name,
                "character_lora_trigger": active_lora_trigger,
                "sdxl_checkpoint": selected_sdxl_ckpt,
                "engine": exec_res.engine_name,
                "auto_routed": True,
                "auto_route_reason": f"Estudio de Avatar ({avatar_config.content_level} · {avatar_config.aspect_ratio})",
            }
            if publishing.targets(display_prompt, video=False, size=(exec_res.width, exec_res.height)):
                await orch._publish(gen_id, display_prompt, output_asset, final_params, progress_callback)

            if is_new_avatar:
                reply_text = (
                    f"Avatar **{saved_avatar_name}** creado sin fondo y guardado en **Biblia → Elenco** "
                    f"({exec_res.width}×{exec_res.height} px · PNG transparente + referencia neutra). "
                    "Ahora selecciónalo en el panel **Estudio de Avatar** para generar fotos en cualquier escenario, pose y ropa."
                )
            else:
                tags = " · ".join(
                    t for t in (avatar_config.scene_es, avatar_config.pose_es, avatar_config.outfit_es) if t
                )
                reply_text = (
                    f"Sesión de **{saved_avatar_name}** lista ({avatar_config.aspect_ratio} · nivel `{avatar_config.content_level}`"
                    f"{f' · {tags}' if tags else ''}) "
                    + (
                        f"usando **SDXL + LoRA `{active_lora_name}`** (identidad fijada en cualquier pose/ángulo)."
                        if use_sdxl_lora_mode
                        else "conservando identidad desde referencia sin fondo."
                    )
                )

            assistant_msg = orch.repo.add_message(chat_id=chat_id, role="assistant", content=reply_text)
            total_ms = int((time.perf_counter() - pipeline_t0) * 1000)
            orch.repo.update_generation(
                gen_id,
                status="completed",
                assistant_message_id=assistant_msg["id"],
                output_asset_id=output_asset["id"],
                positive_prompt=plan.positive_prompt,
                negative_prompt=plan.negative_prompt,
                edit_instruction=plan.edit_instruction,
                llm_reasoning=plan.reasoning,
                params=final_params,
                total_duration_ms=total_ms,
                completed=True,
            )
            return OrchestrationResult(
                generation=orch.repo.get_generation(gen_id),
                user_message=user_msg,
                assistant_message=assistant_msg,
                input_asset=None,
                output_asset=output_asset,
                total_duration_ms=total_ms,
            )
        except Exception as exc:
            if comfy_used:
                with contextlib.suppress(Exception):
                    await orch.vram.release_comfyui(free_memory=True)
            status_val: Literal["cancelled", "failed"] = (
                "cancelled" if isinstance(exc, MediaGenerationCancelledError) else "failed"
            )
            if current_stage_id is not None:
                await end_stage(current_stage_id, current_stage_name, str(exc), status="failed")
            orch.repo.update_generation(
                gen_id,
                status=status_val,
                error_message=str(exc),
                total_duration_ms=int((time.perf_counter() - pipeline_t0) * 1000),
                completed=True,
            )
            raise
        finally:
            orch._active_generation_id = None
            orch._cancel_requested_for.discard(gen_id)
