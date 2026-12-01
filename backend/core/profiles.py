"""Specialized creative profiles and RTX 4060 speed/quality presets tuned for FLUX.1 Kontext Dev."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

QualityPresetId = Literal["fast", "balanced", "quality"]
AspectKind = Literal["square", "portrait", "full_body", "landscape"]


class QualityPreset(BaseModel):
    id: QualityPresetId
    label: str
    description: str
    steps: int
    resolutions: dict[AspectKind, tuple[int, int]]


QUALITY_PRESETS: dict[QualityPresetId, QualityPreset] = {
    "fast": QualityPreset(
        id="fast",
        label="Ágil",
        description="16 pasos · ~0.82 MP (óptimo en RTX 4060 8 GB, ~40% más rápido)",
        steps=16,
        resolutions={
            "square": (896, 896),
            "portrait": (768, 1152),
            "full_body": (704, 1280),
            "landscape": (1152, 768),
        },
    ),
    "balanced": QualityPreset(
        id="balanced",
        label="Estándar",
        description="20 pasos · 1 MP nativo FLUX.1",
        steps=20,
        resolutions={
            "square": (1024, 1024),
            "portrait": (832, 1216),
            "full_body": (704, 1280),
            "landscape": (1216, 832),
        },
    ),
    "quality": QualityPreset(
        id="quality",
        label="Máxima",
        description="24 pasos · máximo detalle fino",
        steps=24,
        resolutions={
            "square": (1024, 1024),
            "portrait": (896, 1280),
            "full_body": (768, 1344),
            "landscape": (1280, 896),
        },
    ),
}


SDXL_FULL_BODY_RESOLUTIONS: dict[QualityPresetId, tuple[int, int]] = {
    "fast": (832, 1216),
    "balanced": (832, 1216),
    "quality": (896, 1280),
}


def resolve_preset_resolution(
    preset: QualityPreset,
    aspect_kind: AspectKind,
    *,
    image_engine: str = "flux_kontext",
) -> tuple[int, int]:
    """Return optimal native resolution for `(preset, aspect_kind, image_engine)`."""
    if image_engine == "sdxl_checkpoint" and aspect_kind == "full_body":
        return SDXL_FULL_BODY_RESOLUTIONS.get(preset.id, (832, 1216))
    return preset.resolutions[aspect_kind]


def list_quality_presets() -> list[QualityPreset]:
    return list(QUALITY_PRESETS.values())


def get_quality_preset(preset_id: str | None) -> QualityPreset:
    if not preset_id:
        return QUALITY_PRESETS["fast"]
    if preset_id not in QUALITY_PRESETS:
        valid = ", ".join(QUALITY_PRESETS.keys())
        raise ValueError(f"Unknown quality_preset '{preset_id}'. Valid: {valid}")
    return QUALITY_PRESETS[preset_id]  # type: ignore[index]


class ProfileDefaults(BaseModel):
    width: int = 896
    height: int = 896
    steps: int = 16
    guidance_t2i: float = 3.2
    guidance_edit: float = 2.5
    guidance: float = 3.2
    sampler_name: str = "euler"
    scheduler: str = "simple"
    denoise: float = 1.0


class GenerationProfile(BaseModel):
    id: str
    name: str
    short_label: str
    description: str
    recommended_mode: Literal["auto", "t2i", "edit"]
    supports_t2i: bool = True
    supports_edit: bool = True
    system_guidance: str
    style_directives: str
    realism_anchor: str = ""
    negative_directives: str
    defaults: ProfileDefaults


PROFILES: dict[str, GenerationProfile] = {
    "realism": GenerationProfile(
        id="realism",
        name="Realismo Fotográfico",
        short_label="Realismo",
        description=(
            "Fotografía real cruda con óptica auténtica, texturas orgánicas reales "
            "y respeto estricto al encuadre e intención literal del usuario."
        ),
        recommended_mode="auto",
        system_guidance=(
            "Write a direct, concrete ENGLISH photographic description for FLUX.1 Kontext Dev.\n"
            "STRICT REALISM RULES:\n"
            "1. LITERAL SUBJECT, POSTURE & SILHOUETTE FIRST: Preserve every literal detail requested by the user "
            "(exact posture such as standing, seated, or lying/reclining on a bed/couch, full-body head-to-toe "
            "framing, unmistakable object shape/limbs/clothing, or iconic geometry). Never override a lying or "
            "seated pose into a standing pose, and never over-abstract a character/doll into a featureless blob.\n"
            "2. REAL PEOPLE: Describe an unretouched real-world candid/editorial DSLR photograph (35mm or 85mm "
            "lens, natural skin pores, subtle freckles/imperfections, stray hairs, authentic sunlight, true "
            "shadows). NEVER produce anime, digital painting, CGI gloss, or porcelain doll faces.\n"
            "3. REALISTIC ADAPTATION OF FICTIONAL/CARTOON CHARACTERS (e.g. realistic SpongeBob): Do NOT make a "
            "cute smooth 3D Pixar vinyl toy! Reimagine it as a gritty, raw live-action/BBC-documentary real-world "
            "creature or physical subject with genuine biological/organic textures (e.g. actual rectangular porous "
            "marine sea sponge with irregular cavities and wet fibers, weathered real fabric, harsh natural "
            "underwater light, candid DSLR film grain) while preserving its iconic unmistakable shape.\n"
            "4. MODERN TOYS/FIGURINES (e.g. modern banana doll): Describe a clear, instantly recognizable upright "
            "character silhouette (clearly curved bright yellow banana shape with peeled crown, expressive face, "
            "articulated arms and legs, modern streetwear like sneakers/hoodie/sunglasses) photographed as a real "
            "tactile studio photograph."
        ),
        style_directives=(
            "Raw unretouched live-action photograph captured on full-frame DSLR camera, natural daylight or "
            "authentic documentary lighting, realistic micro-textures, organic surface imperfections, subtle "
            "natural film grain, physically accurate depth of field and shadows."
        ),
        realism_anchor=(
            "Raw unretouched candid DSLR photograph, real-world natural lighting, authentic organic textures "
            "and micro-imperfections, true photographic optics, not an illustration or CGI render."
        ),
        negative_directives=(
            "anime, illustration, digital painting, 3d cgi render, pixar toy, plastic doll skin, "
            "airbrushed face, cropped body, cut-off legs, deformed hands, extra fingers, watermark, text"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=16,
            guidance_t2i=3.3,
            guidance_edit=2.5,
            guidance=3.3,
        ),
    ),
    "anime": GenerationProfile(
        id="anime",
        name="Anime / Ilustración",
        short_label="Anime",
        description=(
            "Ilustración estilo anime japonés moderno con lineart limpio, sombreado cel o pictórico "
            "y composición fiel al encuadre solicitado."
        ),
        recommended_mode="auto",
        system_guidance=(
            "Craft vivid ENGLISH prompts for modern high-production Japanese anime illustration. "
            "Honor exact framing (full-body head-to-toe if requested), character silhouette, hair, eyes, "
            "outfit, pose, camera angle, atmospheric lighting, clean ink linework, and refined cel shading."
        ),
        style_directives=(
            "High-budget modern Japanese anime illustration, crisp clean lineart, expressive anime eyes, "
            "refined cel shading with soft atmospheric rim lighting, rich harmonious colors."
        ),
        negative_directives=(
            "3D CGI look, muddy lineart, bad anatomy, extra limbs, distorted fingers, flat amateur sketch, "
            "low resolution blur, watermark, signature"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=16,
            guidance_t2i=3.0,
            guidance_edit=2.5,
            guidance=3.0,
        ),
    ),
    "real_to_anime": GenerationProfile(
        id="real_to_anime",
        name="Real → Anime",
        short_label="Real → Anime",
        description=(
            "Convierte una fotografía real en ilustración anime preservando identidad facial, "
            "expresión, pose, ropa y composición."
        ),
        recommended_mode="edit",
        system_guidance=(
            "Write a FLUX.1 Kontext Dev ENGLISH style-transfer edit instruction converting the attached real "
            "photograph into high-quality modern Japanese anime illustration while STRICTLY preserving the "
            "subject's facial identity, expression, hairstyle, pose, clothing, and background composition."
        ),
        style_directives=(
            "Transform the photograph into a high-detail modern Japanese anime illustration with clean "
            "lineart, stylized expressive eyes, crisp cel-shaded lighting, and faithful likeness preservation."
        ),
        negative_directives=(
            "photorealistic skin pores, altered identity, changed pose, different clothing, "
            "deformed face, messy linework, watermark"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=16,
            guidance_t2i=3.0,
            guidance_edit=2.5,
            guidance=2.5,
        ),
    ),
    "anime_to_real": GenerationProfile(
        id="anime_to_real",
        name="Anime → Real",
        short_label="Anime → Real",
        description=(
            "Transforma un personaje o escena anime en fotografía fotorrealista manteniendo rasgos, "
            "atuendo, pose y encuadre original."
        ),
        recommended_mode="edit",
        system_guidance=(
            "Write a FLUX.1 Kontext Dev ENGLISH translation instruction converting the anime/illustration "
            "into a candid raw live-action photograph shot on a 50mm lens with realistic human skin pores, "
            "real hair strands, natural woven fabrics, and physically plausible natural lighting, while "
            "strictly preserving character identity, hairstyle, outfit, pose, and framing."
        ),
        style_directives=(
            "Transform the anime illustration into a raw unretouched live-action photograph, "
            "natural human skin and eyes, realistic hair and textile weave, authentic natural lighting, "
            "preserving exact pose, framing, and costume design."
        ),
        negative_directives=(
            "cartoon outlines, cel shading, plastic cosplay wig look, uncanny valley, CGI gloss, "
            "deformed hands, changed pose, altered costume"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=18,
            guidance_t2i=3.2,
            guidance_edit=2.5,
            guidance=2.5,
        ),
    ),
    "objects_apparel": GenerationProfile(
        id="objects_apparel",
        name="Objetos y Ropa",
        short_label="Objetos / Ropa",
        description=(
            "Diseño de productos, edición precisa de prendas, colores, texturas o sustitución "
            "de objetos manteniendo sujeto, pose y entorno intactos."
        ),
        recommended_mode="auto",
        system_guidance=(
            "Focus on unmistakable literal object/garment silhouette and tactile material fidelity in ENGLISH. "
            "In edit mode, instruct FLUX.1 Kontext EXACTLY which garment, color, texture, or object to "
            "replace or add while keeping face, body, hands, lighting, and background identical. "
            "In T2I mode, describe clear physical geometry, proportions, and clean studio product photography."
        ),
        style_directives=(
            "Sharp commercial product photography, unmistakable physical silhouette, realistic fabric folds "
            "and material texture, consistent studio lighting, crisp focus."
        ),
        negative_directives=(
            "ambiguous deformed shape, melting accessories, inconsistent lighting, altered face or pose, "
            "floating artifacts, blurry logos, deformed fingers"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=16,
            guidance_t2i=3.2,
            guidance_edit=2.5,
            guidance=3.2,
        ),
    ),
    "enhance_fix": GenerationProfile(
        id="enhance_fix",
        name="Corrección y Mejora",
        short_label="Corregir / Mejorar",
        description=(
            "Restaura y corrige defectos (manos, rostro, artefactos, iluminación, nitidez) "
            "manteniendo fielmente la identidad y composición original."
        ),
        recommended_mode="edit",
        system_guidance=(
            "Write a surgical, conservative FLUX.1 Kontext Dev ENGLISH image-repair prompt. Identify the exact "
            "defects requested by the user (or visible in the attached image) such as anatomical errors, "
            "hands, eye symmetry, lighting imbalance, noise, or blur. Explicitly instruct Kontext to fix "
            "only those defects and enhance optical clarity while keeping identity, pose, clothing, framing, "
            "and unaltered areas strictly unchanged."
        ),
        style_directives=(
            "Faithful restoration and optical clarity enhancement, corrected anatomy and balanced "
            "exposure, crisp natural detail, zero unintended stylistic drift."
        ),
        negative_directives=(
            "over-smoothed AI skin, identity drift, altered composition, color cast shift, "
            "hallucinated objects, residual artifacts, double limbs"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=18,
            guidance_t2i=3.0,
            guidance_edit=2.5,
            guidance=2.5,
        ),
    ),
}


def list_profiles() -> list[GenerationProfile]:
    """Return all registered specialized V1 image profiles in display order."""
    return list(PROFILES.values())


def get_profile(profile_id: str) -> GenerationProfile:
    """Resolve a profile by ID or raise ValueError for unknown IDs."""
    if profile_id not in PROFILES:
        valid = ", ".join(PROFILES.keys())
        raise ValueError(f"Unknown profile_id '{profile_id}'. Valid profiles: {valid}")
    return PROFILES[profile_id]
