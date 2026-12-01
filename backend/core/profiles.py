"""Specialized creative and editing profiles tuned for FLUX.1 Kontext Dev (Q4_K_M)."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel


class ProfileDefaults(BaseModel):
    width: int = 1024
    height: int = 1024
    steps: int = 20
    guidance: float = 2.5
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
    negative_directives: str
    defaults: ProfileDefaults


PROFILES: dict[str, GenerationProfile] = {
    "realism": GenerationProfile(
        id="realism",
        name="Realismo Fotográfico",
        short_label="Realismo",
        description=(
            "Fotografía realista de alta fidelidad con iluminación natural o cinematográfica, "
            "texturas auténticas de piel/materiales y óptica real."
        ),
        recommended_mode="auto",
        system_guidance=(
            "Write natural, concrete photographic prompts in English tailored to FLUX.1 Kontext Dev. "
            "Specify subject, expression, wardrobe, environment, camera lens (e.g. 35mm, 50mm, 85mm), "
            "depth of field, lighting direction, color grading, and authentic material textures. "
            "Avoid buzzword soup like '8k masterpiece ultra hd'."
        ),
        style_directives=(
            "Photorealistic candid or editorial photography, natural skin pores and fabric weave, "
            "physically accurate shadows and specular highlights, balanced exposure, true-to-life colors."
        ),
        negative_directives=(
            "plastic skin, waxy texture, CGI render, cartoon, oversaturated HDR, deformed hands, "
            "extra fingers, asymmetrical eyes, blurry artifacts, watermark, text overlay"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=20, guidance=2.5),
    ),
    "anime": GenerationProfile(
        id="anime",
        name="Anime / Ilustración",
        short_label="Anime",
        description=(
            "Ilustración estilo anime japonés moderno con lineart limpio, sombreado cel o pictórico "
            "y composición dinámica."
        ),
        recommended_mode="auto",
        system_guidance=(
            "Craft vivid English prompts for modern high-production Japanese anime illustration. "
            "Describe character design, hair, eyes, outfit, pose, camera angle, atmospheric lighting, "
            "clean ink linework, cel shading or Makoto Shinkai / studio-grade painterly background detail."
        ),
        style_directives=(
            "High-budget modern anime illustration, crisp clean lineart, expressive anime eyes, "
            "refined cel shading with soft atmospheric rim lighting, rich harmonious colors."
        ),
        negative_directives=(
            "3D CGI look, muddy lineart, bad anatomy, extra limbs, distorted fingers, flat amateur sketch, "
            "low resolution blur, watermark, signature"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=20, guidance=2.5),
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
            "You are preparing a FLUX.1 Kontext Dev style-transfer edit instruction from a real photo "
            "into anime. Explicitly command Kontext to convert the entire image into high-quality modern "
            "Japanese anime illustration while STRICTLY preserving the person's facial features, hair "
            "silhouette, expression, pose, clothing design, and background composition."
        ),
        style_directives=(
            "Transform the photograph into a high-detail modern Japanese anime illustration with clean "
            "lineart, stylized expressive eyes, crisp cel-shaded lighting, and faithful likeness preservation."
        ),
        negative_directives=(
            "photorealistic skin pores, altered identity, changed pose, different clothing, "
            "deformed face, messy linework, watermark"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=20, guidance=2.5),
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
            "You are preparing a FLUX.1 Kontext Dev translation instruction from anime/illustration into "
            "photorealism. Explicitly command Kontext to re-render the character and scene as a real-life "
            "photograph shot on a 50mm lens with realistic skin texture, real hair strands, natural fabrics, "
            "and physically plausible lighting, while strictly keeping the original character's identity, "
            "hairstyle, outfit, pose, and framing."
        ),
        style_directives=(
            "Transform the anime illustration into a cinematic photorealistic live-action photograph, "
            "natural human skin and eyes, realistic hair and textile detail, soft natural lighting, "
            "preserving exact pose, framing, and costume design."
        ),
        negative_directives=(
            "cartoon outlines, cel shading, plastic cosplay wig look, uncanny valley, CGI gloss, "
            "deformed hands, changed pose, altered costume"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=22, guidance=2.5),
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
            "Focus on surgical material, garment, and product accuracy. In edit mode, tell FLUX.1 Kontext "
            "EXACTLY which garment, color, texture, logo, or object to replace or add, and explicitly "
            "state that the person's face, body proportions, hands, lighting, and unchanged background "
            "must remain completely identical. In T2I mode, describe studio commercial product photography."
        ),
        style_directives=(
            "Sharp commercial textile and material fidelity, realistic fabric folds and stitching, "
            "consistent studio or ambient lighting matching the scene, clean unblemished surfaces."
        ),
        negative_directives=(
            "warped patterns, melting accessories, inconsistent lighting, altered face or pose, "
            "floating artifacts, blurry logos, deformed fingers"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=20, guidance=2.5),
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
            "Write a surgical, conservative FLUX.1 Kontext Dev image-repair prompt. Identify the exact "
            "defects requested by the user (or visible in the attached image) such as anatomical errors, "
            "hands, eye symmetry, lighting imbalance, noise, or blur. Explicitly instruct Kontext to fix "
            "only those defects and enhance micro-detail while keeping identity, pose, clothing, framing, "
            "and everything else strictly unchanged."
        ),
        style_directives=(
            "Faithful restoration and optical clarity enhancement, corrected anatomy and balanced "
            "exposure, crisp fine detail, zero unintended stylistic drift."
        ),
        negative_directives=(
            "over-smoothed AI skin, identity drift, altered composition, color cast shift, "
            "hallucinated objects, residual artifacts, double limbs"
        ),
        defaults=ProfileDefaults(width=1024, height=1024, steps=22, guidance=2.5),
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
