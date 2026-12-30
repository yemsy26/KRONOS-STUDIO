"""Shared contracts, schemas, and multimodal helpers for local LLM brains."""

from __future__ import annotations

import base64
import io
import re
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Literal

from PIL import Image
from pydantic import BaseModel, Field, field_validator, model_validator

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", flags=re.DOTALL | re.IGNORECASE)

SPANISH_PROOFREAD_SYSTEM_PROMPT = (
    "Eres un corrector ortográfico estricto de español para un estudio de generación de imágenes y video. "
    "Corrige ÚNICAMENTE errores reales de escritura y confusiones fonéticas evidentes (b/v, s/c/z, ll/y, h, "
    "letras faltantes o intercambiadas; ej.: 'bolando'->'volando', 'sintura'->'cintura', 'abaja'->'agacha', 'cuermpo'->'cuerpo'), "
    "así como nombres de personajes famosos, superhéroes o películas escritos fonéticamente o mal escritos "
    "(ej.: 'bob esponga'->'Bob Esponja', 'esparden man'/'espaiderman'->'Spider-Man', 'airon man'->'Iron Man', 'super herore'->'superhéroe'). "
    "NUNCA cambies una palabra válida en español por otra de distinto significado (ej.: 'abriendo' debe quedar 'abriendo', nunca 'ardiendo'). "
    "NO inventes objetos, NO agregues descripciones nuevas ni traduzcas el resto de la frase al inglés. "
    "Devuelve SOLO la frase corregida en español en una sola línea, sin comillas ni explicaciones."
)


class LLMError(RuntimeError):
    """Base error for local LLM provider communication or loading failures."""


class PromptTranslationError(LLMError):
    """Raised when an LLM output cannot be parsed or validated into a PromptPlan."""


class LLMModelInfo(BaseModel):
    id: str
    provider: Literal["lmstudio", "ollama"]
    display_name: str
    size_bytes: int = 0
    architecture: str = ""
    params: str = ""
    quantization: str = ""
    supports_vision: bool = False
    supports_tools: bool = False
    is_loaded: bool = False
    loaded_context_length: int | None = None
    max_context_length: int | None = None


class LLMHealthStatus(BaseModel):
    provider: Literal["lmstudio", "ollama"]
    online: bool
    base_url: str
    loaded_models: list[str] = Field(default_factory=list)
    available_models_count: int = 0
    error: str | None = None


class ChatMessageInput(BaseModel):
    role: Literal["system", "user", "assistant"]
    content: str
    image_path: Path | None = None


class LLMResponse(BaseModel):
    provider: Literal["lmstudio", "ollama"]
    model: str
    content: str
    reasoning: str = ""
    duration_ms: int = 0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    context_length: int | None = None


ModalityId = Literal["image", "video"]
ImageEngineId = Literal["flux_kontext", "sdxl_checkpoint", "z_image_turbo"]
VideoEngineId = Literal["wan22_ti2v_5b", "wan22_a14b_cine"]
DetailerMode = Literal["off", "face", "face_hands"]
DetailerPreference = Literal["auto", "off", "face", "face_hands"]


class GenerationParams(BaseModel):
    width: int = Field(default=1024, ge=256, le=1536)
    height: int = Field(default=1024, ge=256, le=1536)
    steps: int = Field(default=20, ge=4, le=40)
    guidance: float = Field(default=2.5, ge=1.0, le=12.0)
    seed: int = Field(default=0, ge=0, le=9_007_199_254_740_991)
    sampler_name: str = "euler"
    scheduler: str = "beta"
    denoise: float = Field(default=1.0, ge=0.1, le=1.0)
    pag_scale: float = Field(default=0.0, ge=0.0, le=10.0)
    hires_polish: bool = False
    use_fast_lora: bool = False
    character_lora_name: str = ""
    character_lora_trigger: str = ""
    character_lora_strength: float = Field(default=0.85, ge=0.0, le=1.5)
    detailer_mode: DetailerMode = "off"
    frames: int | None = Field(default=None, ge=17, le=121)
    fps: int | None = Field(default=None, ge=8, le=60)
    shift: float | None = Field(default=None, ge=1.0, le=20.0)

    @model_validator(mode="before")
    @classmethod
    def _normalize_dimensions_for_modality(cls, data: object) -> object:
        if not isinstance(data, dict):
            return data
        is_video = data.get("frames") is not None
        min_dim = 256 if is_video else 512
        stride = 32 if is_video else 16
        updated = dict(data)
        for key in ("width", "height"):
            raw = updated.get(key)
            if raw is None:
                continue
            num = max(min_dim, min(1536, int(float(raw))))
            updated[key] = max(min_dim, (num // stride) * stride)
        return updated

    @field_validator("frames", mode="before")
    @classmethod
    def _snap_video_frames(cls, value: object) -> int | None:
        if value is None or value == "":
            return None
        num = max(17, min(121, int(float(value))))
        return ((num - 1) // 4) * 4 + 1

    @field_validator("steps", mode="before")
    @classmethod
    def _clamp_steps(cls, value: object) -> int:
        if value is None:
            return 20
        return max(4, min(40, int(float(value))))

    @field_validator("guidance", mode="before")
    @classmethod
    def _clamp_guidance(cls, value: object) -> float:
        if value is None:
            return 2.5
        return round(max(1.0, min(12.0, float(value))), 2)


class PromptPlan(BaseModel):
    """Validated generation/edit/video plan translated by the local LLM for ComfyUI."""

    modality: ModalityId = "image"
    mode: Literal["t2i", "edit", "video"]
    video_mode: Literal["t2v", "i2v"] | None = None
    profile_id: str
    image_engine: ImageEngineId = "flux_kontext"
    video_engine: VideoEngineId | None = None
    checkpoint_name: str = "flux1-kontext-dev-Q4_K_M.gguf"
    interpreted_spanish: str = ""
    scene_context: str = ""
    location_hint: str = Field(default="", exclude=True)
    positive_prompt: str = Field(min_length=5)
    negative_prompt: str = ""
    edit_instruction: str = ""
    assistant_reply: str = ""
    reasoning: str = ""
    params: GenerationParams
    detailer_auto: bool = False
    anatomy_guards: list[str] = Field(default_factory=list)
    auto_detailer_reason: str = ""
    auto_mask_boxes: list[list[int]] = Field(default_factory=list)
    auto_mask_label: str = ""
    used_vision: bool = False
    brain_provider: Literal["lmstudio", "ollama"]
    brain_model: str
    llm_duration_ms: int = 0
    context_length: int | None = None


def strip_thinking_tags(text: str) -> tuple[str, str]:
    """Separate `<think>...</think>` blocks (including unclosed ones) from visible output."""
    thoughts = [
        m.group(0).replace("<think>", "").replace("</think>", "").strip()
        for m in THINK_BLOCK_RE.finditer(text)
    ]
    cleaned = THINK_BLOCK_RE.sub("", text).strip()
    # Handle truncated/unclosed `<think>` tags safely when reasoning models hit token caps
    lower = cleaned.lower()
    if "<think>" in lower and "</think>" not in lower:
        idx = lower.find("<think>")
        before = cleaned[:idx].strip()
        thought_tail = cleaned[idx + len("<think>") :].strip()
        if thought_tail:
            thoughts.append(thought_tail)
        cleaned = before
    return cleaned, "\n".join(t for t in thoughts if t)


def encode_image_for_vlm(image_path: Path, *, max_edge: int = 1024) -> tuple[str, str]:
    """Resize an image safely for VLM inspection and return `(base64_str, mime_type)`."""
    path = Path(image_path)
    if not path.exists():
        raise FileNotFoundError(f"Input image not found: {path}")

    with Image.open(path) as img:
        if img.mode != "RGB":
            img = img.convert("RGB")
        img.thumbnail((max_edge, max_edge), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        img.save(buf, format="JPEG", quality=88, optimize=True)
        encoded = base64.b64encode(buf.getvalue()).decode("ascii")
        return encoded, "image/jpeg"


class BaseLLMClient(ABC):
    """Abstract interface implemented by LM Studio and Ollama connectors."""

    provider: Literal["lmstudio", "ollama"]

    @abstractmethod
    async def health(self) -> LLMHealthStatus:
        """Check engine reachability and loaded models."""

    @abstractmethod
    async def list_models(self) -> list[LLMModelInfo]:
        """Return usable local chat/vision models."""

    @abstractmethod
    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, object]:
        """Ensure target model is loaded under controlled context limits."""

    @abstractmethod
    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.35,
        max_tokens: int = 2048,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        """Execute a chat/vision completion request."""

    async def proofread_spanish(
        self,
        *,
        model_id: str,
        text: str,
        context_length: int | None = None,
    ) -> tuple[str, int]:
        """Fast optional Spanish typo-cleaner keeping model warm for the immediate `chat()` call."""
        return text, 0

    @abstractmethod
    async def unload_all(self) -> bool:
        """Unload all loaded models from VRAM/RAM."""
