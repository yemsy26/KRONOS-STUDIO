"""Application dependency container and in-memory SSE job stream manager."""

from __future__ import annotations

import asyncio
import contextlib
import uuid
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal

from fastapi import Depends, Request

from backend.config import Settings, get_settings
from backend.core.avatar_lora_pipeline import AvatarLoraTrainerManager
from backend.core.orchestrator import KronosOrchestrator, OrchestrationResult
from backend.core.vram_manager import VRAMManager
from backend.db import ChatShowrunnerStore, Database, KronosRepository, SeriesBibleStore
from backend.image_engine import (
    BaseMediaEngine,
    ComfyUIClient,
    MediaGenerationCancelledError,
    PipelineProgressEvent,
)
from backend.image_engine.video_utils import cleanup_stale_temp_entries
from backend.llm import (
    BaseLLMClient,
    CreativeFormatId,
    ImageEngineId,
    LMStudioClient,
    ModalityId,
    OllamaClient,
    PromptTranslator,
    VideoEngineId,
)
from backend.llm.translation_bridge import LocalTranslationBridge


@dataclass
class JobState:
    job_id: str
    chat_id: str
    status: Literal["running", "completed", "cancelled", "failed"] = "running"
    events: list[dict[str, Any]] = field(default_factory=list)
    result: dict[str, Any] | None = None
    error: str | None = None
    subscribers: list[asyncio.Queue[tuple[str, dict[str, Any]]]] = field(default_factory=list)
    task: asyncio.Task[None] | None = None

    def publish(self, event_name: str, payload: dict[str, Any]) -> None:
        if event_name == "progress":
            self.events.append(payload)
        for queue in list(self.subscribers):
            queue.put_nowait((event_name, payload))


class JobStreamManager:
    """Tracks the single active GPU job and broadcasts live SSE progress to subscribers."""

    def __init__(self, orchestrator: KronosOrchestrator) -> None:
        self.orchestrator = orchestrator
        self._jobs: dict[str, JobState] = {}
        self._active_job_id: str | None = None

    @property
    def active_job(self) -> JobState | None:
        if not self._active_job_id:
            return None
        job = self._jobs.get(self._active_job_id)
        return job if job and job.status == "running" else None

    def get_job(self, job_id: str) -> JobState | None:
        return self._jobs.get(job_id)

    def start_job(
        self,
        *,
        chat_id: str,
        user_prompt: str,
        brain_provider: Literal["lmstudio", "ollama"] | None = None,
        brain_model: str | None = None,
        profile_id: str | None = None,
        modality: ModalityId = "image",
        image_engine: ImageEngineId = "flux_kontext",
        video_engine: VideoEngineId = "wan22_ti2v_5b",
        checkpoint_name: str | None = None,
        input_asset_id: str | None = None,
        mask_asset_id: str | None = None,
        param_overrides: dict[str, Any] | None = None,
        quality_preset: str | None = None,
        auto_route: bool = False,
        lock_modality: bool = False,
        creative_format: CreativeFormatId = "auto",
    ) -> JobState:
        if self.active_job is not None:
            raise RuntimeError(
                f"Ya existe una generación activa ({self._active_job_id}). "
                "Espera a que finalice o cancélala antes de iniciar otra."
            )

        job_id = uuid.uuid4().hex
        job = JobState(job_id=job_id, chat_id=chat_id)
        self._jobs[job_id] = job
        self._active_job_id = job_id

        async def _runner() -> None:
            async def on_progress(ev: PipelineProgressEvent) -> None:
                job.publish("progress", ev.model_dump())

            try:
                res: OrchestrationResult = await self.orchestrator.run_generation(
                    chat_id=chat_id,
                    user_prompt=user_prompt,
                    brain_provider=brain_provider,
                    brain_model=brain_model,
                    profile_id=profile_id,
                    modality=modality,
                    image_engine=image_engine,
                    video_engine=video_engine,
                    checkpoint_name=checkpoint_name,
                    input_asset_id=input_asset_id,
                    mask_asset_id=mask_asset_id,
                    param_overrides=param_overrides,
                    quality_preset=quality_preset,
                    auto_route=auto_route,
                    lock_modality=lock_modality,
                    creative_format=creative_format,
                    progress_callback=on_progress,
                )
                job.status = "completed"
                job.result = res.model_dump()
                job.publish("completed", job.result)
            except MediaGenerationCancelledError as exc:
                job.status = "cancelled"
                job.error = str(exc)
                job.publish("cancelled", {"job_id": job_id, "message": str(exc)})
            except Exception as exc:  # noqa: BLE001 - terminal boundary publishes any failure cleanly to SSE
                job.status = "failed"
                job.error = str(exc)
                job.publish("error", {"job_id": job_id, "message": str(exc)})
            finally:
                if self._active_job_id == job_id:
                    self._active_job_id = None
                # Keep bounded history in memory (last 20 jobs)
                if len(self._jobs) > 20:
                    oldest = next(iter(self._jobs))
                    if oldest != job_id:
                        self._jobs.pop(oldest, None)

        job.task = asyncio.create_task(_runner(), name=f"kronos-job-{job_id[:8]}")
        return job

    async def cancel_job(self, job_id: str) -> bool:
        job = self._jobs.get(job_id)
        if not job or job.status != "running":
            return False
        await self.orchestrator.cancel_generation()
        return True

    async def shutdown(self) -> None:
        active = self.active_job
        if active and active.task and not active.task.done():
            await self.orchestrator.cancel_generation()
            active.task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await active.task


class AppContainer:
    """Service registry attached to `app.state.container`."""

    def __init__(
        self,
        *,
        settings: Settings | None = None,
        db: Database | None = None,
        repo: KronosRepository | None = None,
        vram: VRAMManager | None = None,
        lmstudio: BaseLLMClient | None = None,
        ollama: BaseLLMClient | None = None,
        image_engine: BaseMediaEngine | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.settings.ensure_data_dirs()
        cleanup_stale_temp_entries(self.settings.temp_dir, max_age_hours=2.0)
        self.db = db or Database(self.settings.db_path)
        self.db.initialize()
        self.repo = repo or KronosRepository(self.db)
        self.series_bible = SeriesBibleStore(self.db, self.settings.data_path)
        self.chat_showrunner = ChatShowrunnerStore(self.db)
        self.vram = vram or VRAMManager(self.settings)
        self.export_chat_id: str | None = None
        self.lmstudio: BaseLLMClient = lmstudio or LMStudioClient(self.settings)
        self.ollama: BaseLLMClient = ollama or OllamaClient(self.settings)
        self.image_engine: BaseMediaEngine = image_engine or ComfyUIClient(self.settings)
        if isinstance(self.image_engine, ComfyUIClient) and isinstance(self.vram, VRAMManager):
            self.vram.comfy_url = lambda: self.image_engine.base_url
        self.translation_bridge = LocalTranslationBridge(self.settings)
        self.translator = PromptTranslator(translation_bridge=self.translation_bridge)
        self.lora_trainer = AvatarLoraTrainerManager()
        self.orchestrator = KronosOrchestrator(
            repository=self.repo,
            settings=self.settings,
            vram_manager=self.vram,
            lmstudio_client=self.lmstudio,
            ollama_client=self.ollama,
            prompt_translator=self.translator,
            image_engine=self.image_engine,
            series_bible=self.series_bible,
            chat_showrunner=self.chat_showrunner,
            lora_trainer_starter=lambda slug: self.lora_trainer.start_training(
                container=self,
                avatar_slug=slug,
                allow_from_chat=True,
            ),
        )
        self.jobs = JobStreamManager(self.orchestrator)

    async def shutdown(self) -> None:
        self.lora_trainer.request_cancel()
        await self.jobs.shutdown()
        await self.translation_bridge.close()
        if isinstance(self.image_engine, ComfyUIClient):
            self.image_engine.stop_managed_process()
        cleanup_stale_temp_entries(self.settings.temp_dir, max_age_hours=2.0)


def get_container(request: Request) -> AppContainer:
    return request.app.state.container


ContainerDep = Annotated[AppContainer, Depends(get_container)]
