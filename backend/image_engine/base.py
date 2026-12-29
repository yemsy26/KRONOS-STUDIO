"""Abstract media engine contracts (image-focused in V1, architected for future video engines)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import BaseModel, Field

from backend.db.database import utc_now_iso

if TYPE_CHECKING:
    from backend.llm.base import PromptPlan


class MediaEngineError(RuntimeError):
    """Base error for ComfyUI / media engine execution failures."""


class MediaGenerationCancelledError(MediaEngineError):
    """Raised when an active generation is cancelled/interrupted by user request."""


class EngineHealthStatus(BaseModel):
    engine_name: str
    modality: Literal["image", "video"] = "image"
    online: bool
    base_url: str
    version: str = ""
    gpu_name: str = ""
    queue_running: int = 0
    queue_pending: int = 0
    managed_pid: int | None = None
    error: str | None = None


class PipelineProgressEvent(BaseModel):
    """Real-time progress payload emitted during orchestration and ComfyUI execution."""

    generation_id: str
    stage: str
    status: Literal["running", "completed", "failed", "cancelled", "skipped"]
    message: str
    step: int | None = None
    total_steps: int | None = None
    progress_pct: float | None = None
    elapsed_ms: int = 0
    stage_elapsed_ms: int = 0
    vram_used_mb: int | None = None
    vram_free_mb: int | None = None
    ram_available_mb: int | None = None
    timestamp: str = Field(default_factory=utc_now_iso)
    details: dict[str, Any] = Field(default_factory=dict)


ProgressCallback = Callable[[PipelineProgressEvent], Awaitable[None] | None]


class MediaExecutionResult(BaseModel):
    """Completed media artifact metadata returned by an image/video engine."""

    modality: Literal["image", "video"] = "image"
    mode: Literal["t2i", "edit", "upscale", "video"]
    engine_name: str
    checkpoint_name: str
    output_path: Path
    relative_path: str
    mime_type: str = "image/png"
    width: int
    height: int
    size_bytes: int
    sha256: str
    prompt_id: str
    duration_ms: int
    duration_ms_media: int | None = None
    fps: int | None = None
    frame_count: int | None = None
    workflow: dict[str, Any] = Field(default_factory=dict)


class BaseMediaEngine(ABC):
    """Extensible engine contract: implemented by ComfyUI FLUX.1 Kontext in V1."""

    modality: Literal["image", "video"] = "image"
    engine_name: str = "comfyui_flux_kontext"

    @abstractmethod
    async def health(self) -> EngineHealthStatus:
        """Return live engine availability and queue metrics."""

    @abstractmethod
    async def ensure_running(self) -> dict[str, Any]:
        """Verify engine is online or auto-start it cleanly."""

    @abstractmethod
    async def execute(
        self,
        *,
        plan: PromptPlan,
        generation_id: str,
        output_dir: Path,
        input_image_path: Path | None = None,
        mask_image_path: Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> MediaExecutionResult:
        """Run generation/edit pipeline and persist output media to `output_dir`."""

    @abstractmethod
    async def interrupt(self) -> bool:
        """Interrupt the currently running generation."""

    @abstractmethod
    async def free_memory(self) -> bool:
        """Unload models and free cached VRAM/RAM."""
