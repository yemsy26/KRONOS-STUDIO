"""LLM package exports."""

from backend.llm.agent_guard import (
    AUTO_PROFILE_ID,
    SINGLE_SUBJECT_NEGATIVE_GUARDS,
    PromptIntentSpec,
    analyze_prompt_intent,
    audit_prompt_hallucinations,
    build_detailer_region_prompts,
    normalize_user_prompt,
    resolve_auto_profile,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    DetailerMode,
    GenerationParams,
    ImageEngineId,
    LLMError,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
    PromptTranslationError,
    encode_image_for_vlm,
    strip_thinking_tags,
)
from backend.llm.lmstudio_client import LMStudioClient
from backend.llm.ollama_client import OllamaClient
from backend.llm.prompt_translator import (
    PromptTranslator,
    detect_framing_intent,
    detect_posture,
    extract_json_object,
    validate_english_visual_prompt,
)

__all__ = [
    "AUTO_PROFILE_ID",
    "SINGLE_SUBJECT_NEGATIVE_GUARDS",
    "BaseLLMClient",
    "ChatMessageInput",
    "DetailerMode",
    "GenerationParams",
    "ImageEngineId",
    "LLMError",
    "LLMHealthStatus",
    "LLMModelInfo",
    "LLMResponse",
    "LMStudioClient",
    "OllamaClient",
    "PromptIntentSpec",
    "PromptPlan",
    "PromptTranslationError",
    "PromptTranslator",
    "analyze_prompt_intent",
    "audit_prompt_hallucinations",
    "build_detailer_region_prompts",
    "detect_framing_intent",
    "detect_posture",
    "encode_image_for_vlm",
    "extract_json_object",
    "normalize_user_prompt",
    "resolve_auto_profile",
    "strip_thinking_tags",
    "validate_english_visual_prompt",
]
