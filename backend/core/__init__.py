"""Core orchestration exports."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from backend.core.profiles import (
    PROFILES,
    QUALITY_PRESETS,
    SDXL_PRESET_RECIPES,
    GenerationProfile,
    ProfileDefaults,
    QualityPreset,
    SDXLRecipe,
    get_profile,
    get_quality_preset,
    get_sdxl_recipe,
    list_profiles,
    list_quality_presets,
    resolve_preset_resolution,
)
from backend.core.vram_manager import (
    GpuTelemetry,
    InsufficientMemoryError,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)

if TYPE_CHECKING:
    from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult


def __getattr__(name: str) -> Any:
    if name in ("KronosOrchestrator", "OrchestrationResult"):
        from backend.core import orchestrator

        return getattr(orchestrator, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")

__all__ = [
    "PROFILES",
    "QUALITY_PRESETS",
    "SDXL_PRESET_RECIPES",
    "GenerationProfile",
    "GpuTelemetry",
    "InsufficientMemoryError",
    "KronosOrchestrator",
    "MemoryReleaseResult",
    "MemorySnapshot",
    "OrchestrationResult",
    "ProfileDefaults",
    "QualityPreset",
    "RamTelemetry",
    "SDXLRecipe",
    "VRAMManager",
    "get_profile",
    "get_quality_preset",
    "get_sdxl_recipe",
    "list_profiles",
    "list_quality_presets",
    "resolve_preset_resolution",
]
