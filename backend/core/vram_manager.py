"""Real-time GPU/RAM telemetry and strict mutual-exclusion memory barrier (LLM <-> ComfyUI)."""

from __future__ import annotations

import asyncio
import json
import shutil
import time
from typing import Any, Literal

import httpx
import psutil
from pydantic import BaseModel, Field

from backend.config import Settings, get_settings
from backend.db.database import utc_now_iso


class InsufficientMemoryError(RuntimeError):
    """Raised when VRAM or RAM cannot be freed below safety thresholds for ComfyUI."""


class GpuTelemetry(BaseModel):
    available: bool = False
    name: str = "Unavailable"
    vram_total_mb: int = 0
    vram_used_mb: int = 0
    vram_free_mb: int = 0
    gpu_util_pct: int = 0


class RamTelemetry(BaseModel):
    ram_total_mb: int
    ram_used_mb: int
    ram_available_mb: int
    ram_percent: float


class MemorySnapshot(BaseModel):
    gpu: GpuTelemetry
    ram: RamTelemetry
    captured_at: str = Field(default_factory=utc_now_iso)


class MemoryReleaseResult(BaseModel):
    target: Literal["lmstudio", "ollama", "comfyui", "all"]
    released: bool
    skipped: bool = False
    duration_ms: int
    before: MemorySnapshot
    after: MemorySnapshot
    details: dict[str, Any] = Field(default_factory=dict)
    warnings: list[str] = Field(default_factory=list)


class VRAMManager:
    """Coordinates hardware telemetry and exclusive GPU/RAM ownership across local engines."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.comfy_url = lambda: self.settings.comfyui_base_url.rstrip("/")
        self._gpu_lock = asyncio.Lock()
        self._owner: Literal["idle", "llm", "comfyui"] = "idle"

    @property
    def owner(self) -> Literal["idle", "llm", "comfyui"]:
        return self._owner

    @property
    def gpu_lock(self) -> asyncio.Lock:
        return self._gpu_lock

    def set_owner(self, owner: Literal["idle", "llm", "comfyui"]) -> None:
        self._owner = owner

    # ------------------------------------------------------------------
    # Real Telemetry (nvidia-smi + psutil)
    # ------------------------------------------------------------------

    async def get_gpu_telemetry(self) -> GpuTelemetry:
        """Read live NVIDIA GPU VRAM and utilization via nvidia-smi."""
        if self.settings.kronos_kaggle:
            try:
                async with httpx.AsyncClient(timeout=3.0) as client:
                    response = await client.get(f"{self.comfy_url()}/system_stats")
                    response.raise_for_status()
                device = response.json()["devices"][0]
                total = int(device["vram_total"]) // 2**20
                free = int(device["vram_free"]) // 2**20
                return GpuTelemetry(available=True, name=device["name"], vram_total_mb=total,
                                    vram_used_mb=total-free, vram_free_mb=free)
            except (httpx.HTTPError, KeyError, IndexError, TypeError, ValueError):
                return GpuTelemetry(available=False, name="Kaggle sin conexión")
        nvidia_smi = shutil.which("nvidia-smi")
        if not nvidia_smi:
            return GpuTelemetry(available=False)

        try:
            proc = await asyncio.create_subprocess_exec(
                nvidia_smi,
                "--query-gpu=name,memory.total,memory.used,memory.free,utilization.gpu",
                "--format=csv,noheader,nounits",
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            stdout, _ = await asyncio.wait_for(proc.communicate(), timeout=5.0)
            if proc.returncode != 0:
                return GpuTelemetry(available=False)
            first_line = stdout.decode("utf-8", errors="replace").strip().splitlines()
            if not first_line:
                return GpuTelemetry(available=False)
            parts = [p.strip() for p in first_line[0].split(",")]
            if len(parts) < 5:
                return GpuTelemetry(available=False)
            return GpuTelemetry(
                available=True,
                name=parts[0],
                vram_total_mb=int(float(parts[1])),
                vram_used_mb=int(float(parts[2])),
                vram_free_mb=int(float(parts[3])),
                gpu_util_pct=int(float(parts[4])),
            )
        except (OSError, TimeoutError, ValueError):
            return GpuTelemetry(available=False)

    def get_ram_telemetry(self) -> RamTelemetry:
        """Read live system RAM statistics via psutil."""
        vm = psutil.virtual_memory()
        mb = 1024 * 1024
        return RamTelemetry(
            ram_total_mb=int(vm.total // mb),
            ram_used_mb=int(vm.used // mb),
            ram_available_mb=int(vm.available // mb),
            ram_percent=round(float(vm.percent), 1),
        )

    async def get_snapshot(self) -> MemorySnapshot:
        """Capture combined GPU VRAM and system RAM telemetry."""
        gpu = await self.get_gpu_telemetry()
        ram = self.get_ram_telemetry()
        return MemorySnapshot(gpu=gpu, ram=ram)

    # ------------------------------------------------------------------
    # Engine-specific Memory Unload Operations
    # ------------------------------------------------------------------

    async def _run_lms(self, *args: str, timeout: float = 30.0) -> tuple[int, str, str]:
        lms_bin = shutil.which("lms")
        if not lms_bin:
            return 127, "", "lms CLI not found in PATH"
        proc = await asyncio.create_subprocess_exec(
            lms_bin,
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        return (
            proc.returncode or 0,
            stdout.decode("utf-8", errors="replace").strip(),
            stderr.decode("utf-8", errors="replace").strip(),
        )

    async def list_lmstudio_loaded_models(self) -> list[dict[str, Any]]:
        """Query currently loaded LM Studio models via `lms ps --json`."""
        rc, out, _ = await self._run_lms("ps", "--json", timeout=15.0)
        if rc != 0 or not out:
            return []
        try:
            parsed = json.loads(out)
            return parsed if isinstance(parsed, list) else []
        except json.JSONDecodeError:
            return []

    async def release_lmstudio(self) -> MemoryReleaseResult:
        """Unload all loaded models in LM Studio via `lms unload --all` and verify cleanup."""
        if self.settings.kronos_kaggle:
            snap = await self.get_snapshot()
            return MemoryReleaseResult(target="lmstudio", released=False, skipped=True,
                                       duration_ms=0, before=snap, after=snap)
        t0 = time.perf_counter()
        before = await self.get_snapshot()
        warnings: list[str] = []

        loaded_before = await self.list_lmstudio_loaded_models()
        if not loaded_before:
            after = await self.get_snapshot()
            return MemoryReleaseResult(
                target="lmstudio",
                released=True,
                skipped=True,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                before=before,
                after=after,
                details={"loaded_before": 0, "loaded_after": 0},
            )

        rc, out, err = await self._run_lms("unload", "--all", timeout=45.0)
        if rc != 0:
            warnings.append(f"lms unload --all exited with {rc}: {err or out}")

        # Poll until lms ps reports zero loaded models
        deadline = time.monotonic() + self.settings.vram_release_poll_timeout_sec
        loaded_after = loaded_before
        while time.monotonic() < deadline:
            loaded_after = await self.list_lmstudio_loaded_models()
            if not loaded_after:
                # Brief grace period for CUDA driver / Windows memory reclamation
                await asyncio.sleep(0.6)
                break
            await asyncio.sleep(0.4)

        after = await self.get_snapshot()
        released = len(loaded_after) == 0
        if not released:
            warnings.append(
                f"LM Studio still reports {len(loaded_after)} loaded model(s) after timeout."
            )

        return MemoryReleaseResult(
            target="lmstudio",
            released=released,
            skipped=False,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            before=before,
            after=after,
            details={
                "loaded_before": [m.get("identifier") or m.get("modelKey") for m in loaded_before],
                "loaded_after": [m.get("identifier") or m.get("modelKey") for m in loaded_after],
                "vram_freed_mb": max(0, before.gpu.vram_used_mb - after.gpu.vram_used_mb),
                "ram_freed_mb": max(0, after.ram.ram_available_mb - before.ram.ram_available_mb),
            },
            warnings=warnings,
        )

    async def list_ollama_running_models(self) -> list[dict[str, Any]]:
        """Query currently loaded Ollama models via `GET /api/ps`."""
        url = f"{self.settings.ollama_base_url.rstrip('/')}/api/ps"
        try:
            async with httpx.AsyncClient(timeout=5.0) as client:
                resp = await client.get(url)
                resp.raise_for_status()
                payload = resp.json()
                models = payload.get("models", [])
                return models if isinstance(models, list) else []
        except (httpx.HTTPError, ValueError):
            return []

    async def release_ollama(self) -> MemoryReleaseResult:
        """Unload all loaded Ollama models using `keep_alive: 0` and verify via `/api/ps`."""
        t0 = time.perf_counter()
        before = await self.get_snapshot()
        warnings: list[str] = []
        base = self.settings.ollama_base_url.rstrip("/")

        running_before = await self.list_ollama_running_models()
        if not running_before:
            after = await self.get_snapshot()
            return MemoryReleaseResult(
                target="ollama",
                released=True,
                skipped=True,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                before=before,
                after=after,
                details={"loaded_before": 0, "loaded_after": 0},
            )

        unloaded_names: list[str] = []
        async with httpx.AsyncClient(timeout=20.0) as client:
            for item in running_before:
                name = item.get("name") or item.get("model")
                if not name:
                    continue
                try:
                    resp = await client.post(
                        f"{base}/api/generate",
                        json={"model": name, "prompt": "", "keep_alive": 0},
                    )
                    resp.raise_for_status()
                    unloaded_names.append(name)
                except (httpx.HTTPError, ValueError) as exc:
                    warnings.append(f"Failed to unload Ollama model '{name}': {exc}")

        deadline = time.monotonic() + self.settings.vram_release_poll_timeout_sec
        running_after = running_before
        while time.monotonic() < deadline:
            running_after = await self.list_ollama_running_models()
            if not running_after:
                await asyncio.sleep(0.4)
                break
            await asyncio.sleep(0.4)

        after = await self.get_snapshot()
        released = len(running_after) == 0
        if not released:
            warnings.append(f"Ollama /api/ps still reports {len(running_after)} model(s).")

        return MemoryReleaseResult(
            target="ollama",
            released=released,
            skipped=False,
            duration_ms=int((time.perf_counter() - t0) * 1000),
            before=before,
            after=after,
            details={
                "loaded_before": [m.get("name") or m.get("model") for m in running_before],
                "unloaded": unloaded_names,
                "loaded_after": [m.get("name") or m.get("model") for m in running_after],
                "vram_freed_mb": max(0, before.gpu.vram_used_mb - after.gpu.vram_used_mb),
            },
            warnings=warnings,
        )

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        """Ask ComfyUI to unload GPU VRAM models and optionally purge CPU RAM cache via `POST /free`."""
        t0 = time.perf_counter()
        before = await self.get_snapshot()
        warnings: list[str] = []
        url = f"{self.comfy_url()}/free"

        try:
            async with httpx.AsyncClient(timeout=10.0) as client:
                resp = await client.post(
                    url,
                    json={"unload_models": True, "free_memory": free_memory},
                )
                resp.raise_for_status()
            # Poll briefly so async CUDA allocator release reflects accurately in telemetry
            after = await self.get_snapshot()
            for _ in range(5):
                if after.gpu.vram_used_mb < before.gpu.vram_used_mb or after.gpu.vram_used_mb <= 512:
                    break
                await asyncio.sleep(0.45)
                after = await self.get_snapshot()
            return MemoryReleaseResult(
                target="comfyui",
                released=True,
                skipped=False,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                before=before,
                after=after,
                details={
                    "free_memory": free_memory,
                    "vram_freed_mb": max(0, before.gpu.vram_used_mb - after.gpu.vram_used_mb),
                },
            )
        except httpx.ConnectError:
            after = await self.get_snapshot()
            return MemoryReleaseResult(
                target="comfyui",
                released=True,
                skipped=True,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                before=before,
                after=after,
                details={"reason": "ComfyUI not running"},
            )
        except (httpx.HTTPError, ValueError) as exc:
            warnings.append(f"ComfyUI /free error: {exc}")
            after = await self.get_snapshot()
            return MemoryReleaseResult(
                target="comfyui",
                released=False,
                skipped=False,
                duration_ms=int((time.perf_counter() - t0) * 1000),
                before=before,
                after=after,
                warnings=warnings,
            )

    # ------------------------------------------------------------------
    # High-level Mutual-Exclusion Barriers
    # ------------------------------------------------------------------

    async def prepare_for_llm(
        self, provider: Literal["lmstudio", "ollama"]
    ) -> dict[str, Any]:
        """Ensure ComfyUI VRAM and opposing LLM are unloaded before inference.

        Uses full CPU RAM purge (`free_memory=True`) before 18 GB LM Studio models,
        while preserving warm OS/ComfyUI node cache (`free_memory=False`) for light Ollama models.
        """
        purge_ram = provider == "lmstudio"
        comfy_res = await self.release_comfyui(free_memory=purge_ram)
        other_res = (
            await self.release_ollama()
            if provider == "lmstudio"
            else await self.release_lmstudio()
        )
        self._owner = "llm"
        snapshot = await self.get_snapshot()
        return {
            "owner": self._owner,
            "comfyui": comfy_res.model_dump(),
            "other_llm": other_res.model_dump(),
            "snapshot": snapshot.model_dump(),
        }

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> dict[str, Any]:
        """Unload all local LLMs (LM Studio + Ollama) and verify free VRAM/RAM for ComfyUI."""
        lms_res = await self.release_lmstudio()
        ollama_res = await self.release_ollama()

        # Wait briefly for Windows WDDM / OS page reclamation to settle
        deadline = time.monotonic() + min(8.0, float(self.settings.vram_release_poll_timeout_sec))
        snapshot = await self.get_snapshot()
        while enforce_thresholds and time.monotonic() < deadline:
            vram_ok = (not snapshot.gpu.available) or (
                snapshot.gpu.vram_free_mb >= self.settings.vram_min_free_mb_for_comfy
            )
            ram_ok = snapshot.ram.ram_available_mb >= self.settings.ram_min_free_mb_for_comfy
            if vram_ok and ram_ok:
                break
            await asyncio.sleep(0.5)
            snapshot = await self.get_snapshot()

        vram_ok = (not snapshot.gpu.available) or (
            snapshot.gpu.vram_free_mb >= self.settings.vram_min_free_mb_for_comfy
        )
        ram_ok = snapshot.ram.ram_available_mb >= self.settings.ram_min_free_mb_for_comfy

        # Auto-recover from cached SDXL/FLUX models sitting in ComfyUI CPU RAM after light Ollama runs
        # (also when VRAM is short: a previous SDXL/FLUX run often leaves weights resident in ComfyUI)
        if enforce_thresholds and (not ram_ok or not vram_ok):
            await self.release_comfyui(free_memory=True)
            await asyncio.sleep(0.5)
            snapshot = await self.get_snapshot()
            vram_ok = (not snapshot.gpu.available) or (
                snapshot.gpu.vram_free_mb >= self.settings.vram_min_free_mb_for_comfy
            )
            ram_ok = snapshot.ram.ram_available_mb >= self.settings.ram_min_free_mb_for_comfy

        if enforce_thresholds and (not vram_ok or not ram_ok):
            raise InsufficientMemoryError(
                f"Memoria insuficiente para ComfyUI tras descargar LLMs: "
                f"VRAM libre={snapshot.gpu.vram_free_mb} MiB "
                f"(mín {self.settings.vram_min_free_mb_for_comfy} MiB), "
                f"RAM disponible={snapshot.ram.ram_available_mb} MiB "
                f"(mín {self.settings.ram_min_free_mb_for_comfy} MiB)."
            )

        self._owner = "comfyui"
        return {
            "owner": self._owner,
            "lmstudio": lms_res.model_dump(),
            "ollama": ollama_res.model_dump(),
            "snapshot": snapshot.model_dump(),
            "thresholds_met": vram_ok and ram_ok,
        }

    async def release_all(self) -> dict[str, Any]:
        """Release memory from ComfyUI, LM Studio, and Ollama."""
        comfy_res = await self.release_comfyui()
        lms_res = await self.release_lmstudio()
        ollama_res = await self.release_ollama()
        self._owner = "idle"
        snapshot = await self.get_snapshot()
        return {
            "owner": self._owner,
            "comfyui": comfy_res.model_dump(),
            "lmstudio": lms_res.model_dump(),
            "ollama": ollama_res.model_dump(),
            "snapshot": snapshot.model_dump(),
        }
