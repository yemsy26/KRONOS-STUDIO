"""Specialized creative profiles and RTX 4060 speed/quality presets tuned for FLUX.1 Kontext Dev."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

QualityPresetId = Literal["fast", "balanced", "quality"]
AspectKind = Literal["square", "portrait", "full_body", "landscape"]
VideoAspectKind = Literal["landscape", "portrait", "square"]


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
        description="FLUX 14p (euler/beta) · SDXL 20p 1 MP (dpmpp_2m/karras)",
        steps=14,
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
        description="FLUX 20p (euler/beta) · SDXL 26p (dpmpp_2m_sde_gpu + PAG)",
        steps=20,
        resolutions={
            "square": (1024, 1024),
            "portrait": (832, 1216),
            "full_body": (768, 1344),
            "landscape": (1216, 832),
        },
    ),
    "quality": QualityPreset(
        id="quality",
        label="Máxima",
        description="FLUX 26p (euler/beta) · SDXL 30p + PAG + Hi-Res Polish 1.25×",
        steps=26,
        resolutions={
            "square": (1024, 1024),
            "portrait": (896, 1280),
            "full_body": (768, 1344),
            "landscape": (1280, 896),
        },
    ),
}

SDXL_PRESET_RESOLUTIONS: dict[QualityPresetId, dict[AspectKind, tuple[int, int]]] = {
    "fast": {
        "square": (1024, 1024),
        "portrait": (832, 1216),
        "full_body": (768, 1344),
        "landscape": (1216, 832),
    },
    "balanced": {
        "square": (1024, 1024),
        "portrait": (832, 1216),
        "full_body": (768, 1344),
        "landscape": (1216, 832),
    },
    "quality": {
        "square": (1024, 1024),
        "portrait": (896, 1280),
        "full_body": (768, 1344),
        "landscape": (1280, 896),
    },
}

Z_IMAGE_PRESET_RESOLUTIONS: dict[QualityPresetId, dict[AspectKind, tuple[int, int]]] = {
    "fast": {
        "square": (1024, 1024),
        "portrait": (832, 1216),
        "full_body": (768, 1344),
        "landscape": (1216, 832),
    },
    "balanced": {
        "square": (1024, 1024),
        "portrait": (832, 1216),
        "full_body": (768, 1344),
        "landscape": (1216, 832),
    },
    "quality": {
        "square": (1024, 1024),
        "portrait": (896, 1280),
        "full_body": (768, 1344),
        "landscape": (1280, 896),
    },
}


class ZImageRecipe(BaseModel):
    steps: int
    cfg: float = 1.0
    shift: float = 3.0
    sampler_name: str = "res_multistep"
    scheduler: str = "simple"


Z_IMAGE_PRESET_RECIPES: dict[QualityPresetId, ZImageRecipe] = {
    "fast": ZImageRecipe(steps=8, cfg=1.0, shift=3.0),
    "balanced": ZImageRecipe(steps=9, cfg=1.0, shift=3.0),
    "quality": ZImageRecipe(steps=10, cfg=1.0, shift=3.0),
}


def get_z_image_recipe(preset_id: QualityPresetId) -> ZImageRecipe:
    return Z_IMAGE_PRESET_RECIPES.get(preset_id, Z_IMAGE_PRESET_RECIPES["fast"])


class SDXLRecipe(BaseModel):
    steps: int
    cfg: float
    sampler_name: str
    scheduler: str
    pag_scale: float
    hires_polish: bool


SDXL_PRESET_RECIPES: dict[QualityPresetId, SDXLRecipe] = {
    "fast": SDXLRecipe(
        steps=20,
        cfg=5.5,
        sampler_name="dpmpp_2m",
        scheduler="karras",
        pag_scale=0.0,
        hires_polish=False,
    ),
    "balanced": SDXLRecipe(
        steps=26,
        cfg=5.5,
        sampler_name="dpmpp_2m_sde_gpu",
        scheduler="karras",
        pag_scale=2.0,
        hires_polish=False,
    ),
    "quality": SDXLRecipe(
        steps=30,
        cfg=5.5,
        sampler_name="dpmpp_2m_sde_gpu",
        scheduler="karras",
        pag_scale=2.5,
        hires_polish=True,
    ),
}


SDXL_DMD2_FAST_RECIPE = SDXLRecipe(
    steps=6,
    cfg=1.2,
    sampler_name="lcm",
    scheduler="exponential",
    pag_scale=0.0,
    hires_polish=False,
)
FLUX_TURBO_FAST_STEPS: int = 8


def get_sdxl_recipe(preset_id: QualityPresetId, *, use_fast_lora: bool = False) -> SDXLRecipe:
    if preset_id == "fast" and use_fast_lora:
        return SDXL_DMD2_FAST_RECIPE
    return SDXL_PRESET_RECIPES.get(preset_id, SDXL_PRESET_RECIPES["fast"])


class VideoRecipe(BaseModel):
    """RTX 4060 8 GB VRAM preset recipe for Wan 2.2 TI2V 5B (32px stride, 4n+1 frames, 24 fps)."""

    id: QualityPresetId
    label: str
    description: str
    steps: int
    cfg: float = 5.0
    shift: float = 8.0
    sampler_name: str = "uni_pc"
    scheduler: str = "simple"
    fps: int = 24
    frames: int
    duration_s: float
    resolutions: dict[VideoAspectKind, tuple[int, int]]


# I2V-specific stability hyperparameters (lower CFG + shift prevent character/texture melting)
VIDEO_I2V_CFG: float = 3.8
VIDEO_I2V_SHIFT: float = 5.5
VIDEO_I2V_MIN_STEPS_FAST: int = 18
VIDEO_I2V_MIN_STEPS_CHARACTER: int = 20


VIDEO_PRESET_RECIPES: dict[QualityPresetId, VideoRecipe] = {
    "fast": VideoRecipe(
        id="fast",
        label="Ágil",
        description="Wan 2.2 · 768×448 · 49f (2.0 s @ 24 fps) · 16 pasos",
        steps=16,
        frames=49,
        duration_s=2.0,
        resolutions={
            "landscape": (768, 448),
            "portrait": (448, 768),
            "square": (576, 576),
        },
    ),
    "balanced": VideoRecipe(
        id="balanced",
        label="Estándar",
        description="Wan 2.2 · 960×544 · 73f (3.0 s @ 24 fps) · 20 pasos",
        steps=20,
        frames=73,
        duration_s=3.0,
        resolutions={
            "landscape": (960, 544),
            "portrait": (544, 960),
            "square": (704, 704),
        },
    ),
    "quality": VideoRecipe(
        id="quality",
        label="Máxima",
        description="Wan 2.2 · 1280×704 nativo · 97f (4.0 s @ 24 fps) · 24 pasos",
        steps=24,
        frames=97,
        duration_s=4.0,
        resolutions={
            "landscape": (1280, 704),
            "portrait": (704, 1280),
            "square": (832, 832),
        },
    ),
}


WAN_A14B_CINE_PRESET_RECIPES: dict[QualityPresetId, VideoRecipe] = {
    "fast": VideoRecipe(
        id="fast",
        label="Ágil",
        description="Wan 2.2 Cine 14B · 768×448 · 49f (3.1 s @ 16 fps) · 4 pasos LightX2V",
        steps=4,
        cfg=1.0,
        shift=5.0,
        sampler_name="euler",
        scheduler="simple",
        fps=16,
        frames=49,
        duration_s=3.1,
        resolutions={
            "landscape": (768, 448),
            "portrait": (448, 768),
            "square": (640, 640),
        },
    ),
    "balanced": VideoRecipe(
        id="balanced",
        label="Estándar",
        description="Wan 2.2 Cine 14B · 832×480 · 65f (4.1 s @ 16 fps) · 6 pasos LightX2V",
        steps=6,
        cfg=1.0,
        shift=5.0,
        sampler_name="euler",
        scheduler="simple",
        fps=16,
        frames=65,
        duration_s=4.1,
        resolutions={
            "landscape": (832, 480),
            "portrait": (480, 832),
            "square": (704, 704),
        },
    ),
    "quality": VideoRecipe(
        id="quality",
        label="Máxima",
        description="Wan 2.2 Cine 14B · 960×544 · 81f (5.1 s @ 16 fps) · 6 pasos LightX2V",
        steps=6,
        cfg=1.0,
        shift=5.0,
        sampler_name="euler",
        scheduler="simple",
        fps=16,
        frames=81,
        duration_s=5.1,
        resolutions={
            "landscape": (960, 544),
            "portrait": (544, 960),
            "square": (768, 768),
        },
    ),
}


def get_video_recipe(
    preset_id: str | None,
    *,
    video_engine: str = "wan22_ti2v_5b",
) -> VideoRecipe:
    table = WAN_A14B_CINE_PRESET_RECIPES if video_engine == "wan22_a14b_cine" else VIDEO_PRESET_RECIPES
    if not preset_id or preset_id not in table:
        return table["fast"]
    return table[preset_id]  # type: ignore[index]


def list_video_presets(video_engine: str = "wan22_ti2v_5b") -> list[VideoRecipe]:
    table = WAN_A14B_CINE_PRESET_RECIPES if video_engine == "wan22_a14b_cine" else VIDEO_PRESET_RECIPES
    return list(table.values())


def snap_video_dimension(value: int, *, min_dim: int = 256, max_dim: int = 1280) -> int:
    """Snap a video pixel dimension to a multiple of 32 (required by Wan22ImageToVideoLatent)."""
    clamped = max(min_dim, min(max_dim, int(value)))
    return max(min_dim, (clamped // 32) * 32)


def snap_video_frames(value: int, *, min_frames: int = 17, max_frames: int = 121) -> int:
    """Snap video length to Wan 2.2's strict `4n + 1` formula (17..121 frames)."""
    clamped = max(min_frames, min(max_frames, int(value)))
    return ((clamped - 1) // 4) * 4 + 1


def resolve_preset_resolution(
    preset: QualityPreset,
    aspect_kind: AspectKind,
    *,
    image_engine: str = "flux_kontext",
) -> tuple[int, int]:
    """Return optimal native resolution for `(preset, aspect_kind, image_engine)`."""
    if image_engine == "sdxl_checkpoint":
        return SDXL_PRESET_RESOLUTIONS[preset.id][aspect_kind]
    if image_engine == "z_image_turbo":
        return Z_IMAGE_PRESET_RESOLUTIONS[preset.id][aspect_kind]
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
    steps: int = 14
    guidance_t2i: float = 3.2
    guidance_edit: float = 2.5
    guidance: float = 3.2
    sampler_name: str = "euler"
    scheduler: str = "beta"
    denoise: float = 1.0
    sdxl_img2img_denoise: float = 0.58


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
            "Write a direct, concrete ENGLISH photographic description strictly faithful to the user's subject.\n"
            "STRICT REALISM RULES:\n"
            "1. SUBJECT & POSTURE FIDELITY FIRST: Describe ONLY the exact subject(s), objects, people, "
            "materials, posture (standing, seated, or lying/reclining), and setting requested by the user. "
            "Never invent unrelated people, props, accessories, or locations, and never override a lying or "
            "seated pose into standing.\n"
            "2. REAL PEOPLE (only when the user asks for a person): Describe an unretouched candid/editorial "
            "DSLR photograph (28mm or 35mm wide-angle lens for full-body/rooms, or 50mm-85mm ONLY for "
            "close-up headshots, natural skin texture, stray hairs, authentic lighting, true shadows). "
            "NEVER produce anime, digital painting, CGI gloss, or porcelain doll faces.\n"
            "3. OBJECTS, PRODUCTS & SCENES (when the user asks for objects/places): Focus strictly on the "
            "requested object's physical geometry, authentic materials (metal, glass, leather, wood, ceramic, "
            "fabric), directional lighting, shadows, and natural camera depth of field.\n"
            "4. FICTIONAL CHARACTERS OR TOYS (only when requested): Preserve their unmistakable silhouette "
            "while rendering them with genuine real-world tactile or organic physical materials and live-action "
            "DSLR optics rather than generic smooth CGI."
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
            steps=14,
            guidance_t2i=3.3,
            guidance_edit=2.5,
            guidance=3.3,
            sdxl_img2img_denoise=0.58,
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
            steps=14,
            guidance_t2i=3.0,
            guidance_edit=2.5,
            guidance=3.0,
            sdxl_img2img_denoise=0.65,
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
            "Write an ENGLISH style-transfer edit instruction converting the attached real photograph "
            "into high-quality modern Japanese anime illustration while STRICTLY preserving the "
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
            sdxl_img2img_denoise=0.72,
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
            "Write an ENGLISH translation instruction converting the anime/illustration into a candid "
            "raw live-action photograph shot on a 50mm lens with realistic human skin pores, real hair "
            "strands, natural woven fabrics, and physically plausible natural lighting, while strictly "
            "preserving character identity, hairstyle, outfit, pose, and framing."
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
            steps=16,
            guidance_t2i=3.2,
            guidance_edit=2.5,
            guidance=2.5,
            sdxl_img2img_denoise=0.72,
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
            "In edit mode, specify EXACTLY which garment, color, texture, or object to replace or add while "
            "keeping face, body, hands, lighting, and background identical. "
            "In T2I mode, describe clear physical geometry, proportions, surface materials, and honor the "
            "exact surface/environment requested by the user (only use a neutral studio backdrop when no "
            "environment is specified)."
        ),
        style_directives=(
            "Sharp editorial/commercial product photography, unmistakable physical silhouette, realistic "
            "material textures and surface reflections, natural directional lighting matching the scene, crisp focus."
        ),
        negative_directives=(
            "ambiguous deformed shape, melting accessories, inconsistent lighting, altered face or pose, "
            "floating artifacts, blurry logos, deformed fingers"
        ),
        defaults=ProfileDefaults(
            width=896,
            height=896,
            steps=14,
            guidance_t2i=3.2,
            guidance_edit=2.5,
            guidance=3.2,
            sdxl_img2img_denoise=0.55,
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
            "Write a surgical, conservative ENGLISH image-repair prompt. Identify the exact defects "
            "requested by the user (or visible in the attached image) such as anatomical errors, hands, "
            "eye symmetry, lighting imbalance, noise, or blur. Explicitly instruct fixing only those "
            "defects and enhancing optical clarity while keeping identity, pose, clothing, framing, "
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
            steps=16,
            guidance_t2i=3.0,
            guidance_edit=2.5,
            guidance=2.5,
            sdxl_img2img_denoise=0.38,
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
