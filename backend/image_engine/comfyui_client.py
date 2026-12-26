"""ComfyUI HTTP + WebSocket client and controlled process lifecycle manager for FLUX.1 Kontext Dev."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import mimetypes
import os
import re
import shutil
import socket
import subprocess
import time
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import httpx
import websockets
from PIL import Image

from backend.config import Settings, get_settings
from backend.core.profiles import snap_video_dimension, snap_video_frames
from backend.image_engine.base import (
    BaseMediaEngine,
    EngineHealthStatus,
    MediaEngineError,
    MediaExecutionResult,
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
)
from backend.image_engine.workflow_builder import FluxKontextWorkflowBuilder
from backend.kaggle import prepare_stage
from backend.llm.base import PromptPlan

logger = logging.getLogger(__name__)

NODE_STAGE_LABELS: dict[str, str] = {
    "UnetLoaderGGUF": "Cargando modelo de difusión GGUF",
    "LoraLoaderModelOnly": "Aplicando LoRA aceleradora",
    "LoraLoader": "Aplicando LoRA aceleradora",
    "ModelSamplingFlux": "Ajustando desplazamiento FLUX a resolución",
    "ModelSamplingAuraFlow": "Ajustando muestreo AuraFlow (Z-Image-Turbo)",
    "ModelSamplingSD3": "Configurando desplazamiento temporal Wan 2.2",
    "DualCLIPLoaderGGUF": "Cargando codificadores CLIP-L + T5-XXL",
    "CLIPLoaderGGUF": "Cargando codificador de texto GGUF",
    "ConditioningZeroOut": "Preparando condicionamiento Turbo (CFG 1.0)",
    "CheckpointLoaderSimple": "Cargando checkpoint SDXL",
    "PerturbedAttentionGuidance": "Activando Perturbed Attention Guidance (PAG)",
    "VAELoader": "Cargando VAE",
    "LoadImage": "Cargando imagen de referencia",
    "LoadImageMask": "Cargando máscara de edición local",
    "GrowMaskWithBlur": "Suavizando bordes de máscara",
    "ImageCropByMaskAndResize": "Recortando zona enmascarada a 1024px",
    "DifferentialDiffusion": "Activando Differential Diffusion (zona bloqueada)",
    "InpaintModelConditioning": "Condicionando inpainting local",
    "ImageUncropByMask": "Integrando parche sobre imagen original",
    "FluxKontextImageScale": "Escalando referencia a resolución óptima Kontext",
    "ImageScaleToTotalPixels": "Escalando referencia a 1 MP (SDXL)",
    "ImageScaleBy": "Escalando para refinado Hi-Res (1.25×)",
    "VAEEncode": "Codificando latente",
    "CLIPTextEncode": "Codificando prompt de texto",
    "ReferenceLatent": "Vinculando referencia visual Kontext",
    "FluxGuidance": "Aplicando guía FLUX",
    "EmptySD3LatentImage": "Preparando latente inicial",
    "EmptyLatentImage": "Preparando latente inicial SDXL",
    "EmptyHunyuanLatentVideo": "Preparando latente temporal Wan 2.2 A14B (16 ch)",
    "WanImageToVideo": "Condicionando cuadro inicial Wan 2.2 A14B (I2V)",
    "Wan22ImageToVideoLatent": "Preparando latente temporal Wan 2.2 (48 ch)",
    "KSampler": "Generando latente (KSampler)",
    "KSamplerAdvanced": "Muestreando experto MoE Wan 2.2 A14B (LightX2V)",
    "UltralyticsDetectorProvider": "Cargando detector YOLO (rostro/manos)",
    "FaceDetailer": "Refinando detalle local (FaceDetailer)",
    "VAEDecode": "Decodificando imagen (VAE)",
    "VAEDecodeTiled": "Decodificando frames de video (VAEDecodeTiled)",
    "SaveImage": "Guardando imagen generada",
    "VHS_VideoCombine": "Codificando video MP4 (H.264)",
    "CreateVideo": "Ensamblando secuencia de video",
    "SaveVideo": "Guardando video MP4",
}


async def _emit_progress(
    callback: ProgressCallback | None, event: PipelineProgressEvent
) -> None:
    if callback is None:
        return
    res = callback(event)
    if inspect.isawaitable(res):
        await res


class ComfyUIClient(BaseMediaEngine):
    """Manages local external ComfyUI server and FLUX.1 Kontext / SDXL image workflows."""

    modality = "image"
    engine_name = "comfyui_flux_kontext"

    def __init__(
        self,
        settings: Settings | None = None,
        workflow_builder: FluxKontextWorkflowBuilder | None = None,
    ) -> None:
        self.settings = settings or get_settings()
        self.workflow_builder = workflow_builder or FluxKontextWorkflowBuilder(self.settings)
        self._managed_proc: subprocess.Popen[bytes] | None = None
        self._isolated_url = ""
        self._isolated_temp_dir: Path | None = None
        self._boot_lock = asyncio.Lock()
        self._log_file_handle: Any = None
        self._kaggle_stage = ""

    async def _prepare_stage(self, stage: str) -> None:
        if self.settings.kronos_kaggle and stage != self._kaggle_stage:
            status = await self.health()
            if not status.online or status.queue_running or status.queue_pending:
                raise MediaEngineError("Kaggle está ocupado o sin conexión. Se conservaron los pesos.")
            self._kaggle_stage = ""
            await self.free_memory()
            await prepare_stage(stage)
            self._kaggle_stage = stage

    @property
    def base_url(self) -> str:
        return self._isolated_url or self.settings.comfyui_base_url.rstrip("/")

    @property
    def ws_base_url(self) -> str:
        parsed = urlparse(self.base_url)
        ws_scheme = "wss" if parsed.scheme == "https" else "ws"
        return f"{ws_scheme}://{parsed.netloc}"

    def _is_managed_proc_alive(self) -> bool:
        return self._managed_proc is not None and self._managed_proc.poll() is None

    async def health(self) -> EngineHealthStatus:
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                stats_resp = await client.get(f"{self.base_url}/system_stats")
                stats_resp.raise_for_status()
                stats = stats_resp.json()
                queue_resp = await client.get(f"{self.base_url}/queue")
                queue_data = queue_resp.json() if queue_resp.status_code == 200 else {}
            sys_info = stats.get("system") or {}
            devices = stats.get("devices") or []
            gpu_name = str(devices[0].get("name") or "") if devices else ""
            return EngineHealthStatus(
                engine_name=self.engine_name,
                modality="image",
                online=True,
                base_url=self.base_url,
                version=str(sys_info.get("comfyui_version") or ""),
                gpu_name=gpu_name,
                queue_running=len(queue_data.get("queue_running") or []),
                queue_pending=len(queue_data.get("queue_pending") or []),
                managed_pid=self._managed_proc.pid if self._is_managed_proc_alive() else None,
            )
        except (httpx.HTTPError, ValueError) as exc:
            return EngineHealthStatus(
                engine_name=self.engine_name,
                modality="image",
                online=False,
                base_url=self.base_url,
                managed_pid=self._managed_proc.pid if self._is_managed_proc_alive() else None,
                error=str(exc),
            )

    async def _stale_external_cache(self, status: EngineHealthStatus) -> bool:
        if (os.name != "nt" or self._is_managed_proc_alive() or not self.settings.comfyui_auto_start
                or urlparse(self.base_url).hostname not in ("localhost", "127.0.0.1")
                or status.queue_running or status.queue_pending):
            return False
        config = self.settings.comfyui_root / "extra_model_paths.yaml"
        try:
            roots = re.findall(r"""(?im)^\s*base_path:\s*['"]?([a-z]:[\\/])""",
                               config.read_text(encoding="utf-8-sig"))
            if not any(not Path(root).exists() for root in set(roots)):
                return False
            async with httpx.AsyncClient(timeout=4.0) as client:
                for node in ("VAELoader", "UnetLoaderGGUF"):
                    response = await client.get(f"{self.base_url}/object_info/{node}")
                    if response.status_code != 500:
                        return False
                queue = (await client.get(f"{self.base_url}/queue")).json()
                return queue.get("queue_running") == [] and queue.get("queue_pending") == []
        except (OSError, ValueError, httpx.HTTPError):
            return False

    async def ensure_running(self, *, startup_timeout_sec: float = 90.0) -> dict[str, Any]:
        async with self._boot_lock:
            if not self._is_managed_proc_alive():
                self._isolated_url = ""
            try:
                return await self._ensure_running(startup_timeout_sec)
            except (Exception, asyncio.CancelledError):
                if self._isolated_url:
                    self.stop_managed_process()
                    self._isolated_url = ""
                raise

    async def _ensure_running(self, startup_timeout_sec: float) -> dict[str, Any]:
        status = await self.health()
        if self.settings.kronos_kaggle and (not status.online or "T4" not in (status.gpu_name or "")):
            raise MediaEngineError("ComfyUI en Kaggle no responde con una T4. GPU local desactivada.")
        if status.online and await self._stale_external_cache(status):
            # An older server may belong to another app. Never kill or reconfigure it.
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                self._isolated_url = f"http://127.0.0.1:{sock.getsockname()[1]}"
            logger.warning("Caché externa inaccesible. ComfyUI local aislado en %s", self.base_url)
        elif status.online:
            return {
                "started": False,
                "already_running": True,
                "base_url": self.base_url,
                "version": status.version,
                "pid": status.managed_pid,
            }

        if not self.settings.comfyui_auto_start:
            raise MediaEngineError(
                f"ComfyUI is offline at {self.base_url} and COMFYUI_AUTO_START is disabled."
            )

        main_py = self.settings.comfyui_root / "main.py"
        if not self.settings.comfyui_python.exists() or not main_py.exists():
            raise MediaEngineError(
                f"ComfyUI runtime paths missing: python={self.settings.comfyui_python}, main={main_py}"
            )

        parsed = urlparse(self.base_url)
        host = parsed.hostname or "127.0.0.1"
        port = parsed.port or 8188
        runtime_root = self.settings.comfyui_root.parent
        temp_dir = runtime_root / "temp"
        if self._isolated_url:
            temp_dir = self.settings.temp_dir / f"comfy_{port}"
            self._isolated_temp_dir = temp_dir
        else:
            self._isolated_temp_dir = None
        comfy_output_dir = temp_dir / "comfy_output"
        temp_dir.mkdir(parents=True, exist_ok=True)
        comfy_output_dir.mkdir(parents=True, exist_ok=True)
        self.settings.ensure_data_dirs()

        env = os.environ.copy()
        env.update(
            {
                "HF_HOME": str(runtime_root / "cache" / "huggingface"),
                "HUGGINGFACE_HUB_CACHE": str(runtime_root / "cache" / "huggingface" / "hub"),
                "TORCH_HOME": str(runtime_root / "cache" / "torch"),
                "UV_CACHE_DIR": str(runtime_root / "cache" / "uv"),
                "TEMP": str(temp_dir),
                "TMP": str(temp_dir),
                "PYTHONUTF8": "1",
            }
        )
        # Prefer Triton's bundled TinyCC over external MinGW gcc on Windows so SageAttention compiles cleanly
        tcc_path = self._find_triton_tcc()
        if tcc_path is not None:
            env["CC"] = str(tcc_path)

        use_sage = (
            self.settings.comfyui_use_sage_attention and self.settings.detect_sage_attention()
        )
        cmd = [
            str(self.settings.comfyui_python),
            str(Path(__file__).with_name("comfy_boot.py").resolve()),
            str(main_py),
            "--listen",
            host,
            "--port",
            str(port),
            "--output-directory",
            str(comfy_output_dir),
            "--temp-directory",
            str(temp_dir),
            "--preview-method",
            "none",
            "--reserve-vram",
            str(self.settings.comfyui_reserve_vram_gb),
        ]
        if self._isolated_url:
            for name in ("input", "user"):
                path = temp_dir / name
                path.mkdir(exist_ok=True)
                cmd.extend([f"--{name}-directory", str(path.resolve())])
            cmd.append("--disable-auto-launch")
        if self.settings.comfyui_lowvram:
            cmd.append("--lowvram")
        if use_sage:
            cmd.append("--use-sage-attention")

        log_path = self.settings.data_path / "comfyui.log"
        t0 = time.perf_counter()
        self._managed_proc = await asyncio.to_thread(
            self._spawn_comfyui_process,
            cmd,
            env,
            log_path,
        )

        deadline = time.monotonic() + startup_timeout_sec
        while time.monotonic() < deadline:
            if self._managed_proc.poll() is not None:
                tail = self._read_log_tail(log_path)
                raise MediaEngineError(
                    f"ComfyUI process exited early with code {self._managed_proc.returncode}. "
                    f"Log tail:\n{tail}"
                )
            st = await self.health()
            if st.online:
                return {
                    "started": True,
                    "already_running": False,
                    "base_url": self.base_url,
                    "version": st.version,
                    "pid": self._managed_proc.pid,
                    "boot_ms": int((time.perf_counter() - t0) * 1000),
                    "lowvram": self.settings.comfyui_lowvram,
                    "reserve_vram_gb": self.settings.comfyui_reserve_vram_gb,
                }
            await asyncio.sleep(0.75)

        tail = self._read_log_tail(log_path)
        raise MediaEngineError(
            f"ComfyUI failed to start within {startup_timeout_sec:.0f}s at {self.base_url}. "
            f"Log tail:\n{tail}"
        )

    def _spawn_comfyui_process(
        self,
        cmd: list[str],
        env: dict[str, str],
        log_path: Path,
    ) -> subprocess.Popen[bytes]:
        if self._log_file_handle is not None:
            try:
                self._log_file_handle.close()
            except OSError:
                pass
        self._log_file_handle = log_path.open("ab")
        creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        return subprocess.Popen(
            cmd,
            cwd=str(self.settings.comfyui_root),
            env=env,
            stdout=self._log_file_handle,
            stderr=subprocess.STDOUT,
            creationflags=creationflags,
        )

    @staticmethod
    def _read_log_tail(log_path: Path, max_chars: int = 1200) -> str:
        if not log_path.exists():
            return "(no log output)"
        try:
            raw = log_path.read_bytes()
            return raw[-max_chars:].decode("utf-8", errors="replace").strip()
        except OSError:
            return "(unable to read log)"

    def _find_triton_tcc(self) -> Path | None:
        """Locate Triton's bundled `tcc.exe` inside the ComfyUI venv or base Python prefix."""
        venv_root = self.settings.comfyui_python.parent.parent
        candidates: list[Path] = [
            venv_root / "Lib" / "site-packages" / "triton" / "runtime" / "tcc" / "tcc.exe",
        ]
        pyvenv_cfg = venv_root / "pyvenv.cfg"
        if pyvenv_cfg.exists():
            try:
                for line in pyvenv_cfg.read_text(encoding="utf-8", errors="ignore").splitlines():
                    if line.lower().startswith("home"):
                        _, _, raw_home = line.partition("=")
                        base_home = Path(raw_home.strip())
                        candidates.append(
                            base_home / "Lib" / "site-packages" / "triton" / "runtime" / "tcc" / "tcc.exe"
                        )
            except OSError:
                pass
        for path in candidates:
            if path.exists():
                return path
        return None

    async def recycle_if_ram_high(self, *, ram_used_mb: int) -> bool:
        """Stop managed ComfyUI process if PyTorch/Windows retained excessive CPU RAM after `/free`."""
        if not self._is_managed_proc_alive():
            return False
        if ram_used_mb < self.settings.comfyui_ram_recycle_threshold_mb:
            return False
        logger.info(
            "Recycling managed ComfyUI process to reclaim retained RAM (%d MiB >= %d MiB).",
            ram_used_mb,
            self.settings.comfyui_ram_recycle_threshold_mb,
        )
        stopped = await asyncio.to_thread(self.stop_managed_process)
        if stopped:
            await asyncio.sleep(0.8)
        return stopped

    def stop_managed_process(self) -> bool:
        """Terminate ComfyUI only if it was spawned by this KRONOS process."""
        if not self._is_managed_proc_alive() or self._managed_proc is None:
            return False
        self._managed_proc.terminate()
        self._isolated_url = ""
        try:
            self._managed_proc.wait(timeout=10)
        except subprocess.TimeoutExpired:
            self._managed_proc.kill()
        if self._log_file_handle is not None:
            try:
                self._log_file_handle.close()
            except OSError:
                pass
            self._log_file_handle = None
        if self._isolated_temp_dir is not None:
            shutil.rmtree(self._isolated_temp_dir, ignore_errors=True)
            self._isolated_temp_dir = None
        return True

    async def upload_image(self, image_path: Path) -> str:
        """Upload a local reference image to ComfyUI's input directory via `/upload/image`."""
        path = Path(image_path)
        if not path.exists():
            raise MediaEngineError(f"Reference image does not exist: {path}")

        raw_bytes = path.read_bytes()
        digest = hashlib.sha256(raw_bytes).hexdigest()[:12]
        suffix = path.suffix.lower() if path.suffix else ".png"
        safe_name = f"kronos_ref_{digest}{suffix}"
        mime_type = mimetypes.guess_type(safe_name)[0] or "image/png"

        try:
            async with httpx.AsyncClient(timeout=30.0) as client:
                resp = await client.post(
                    f"{self.base_url}/upload/image",
                    files={"image": (safe_name, raw_bytes, mime_type)},
                    data={"type": "input", "overwrite": "true"},
                )
                resp.raise_for_status()
                payload = resp.json()
        except (httpx.HTTPError, ValueError) as exc:
            raise MediaEngineError(f"Failed to upload image to ComfyUI: {exc}") from exc

        name = str(payload.get("name") or "")
        subfolder = str(payload.get("subfolder") or "").strip("/")
        if not name:
            raise MediaEngineError(f"ComfyUI /upload/image returned no filename: {payload}")
        return f"{subfolder}/{name}" if subfolder else name

    async def interrupt(self) -> bool:
        """Request immediate interruption of active ComfyUI execution via `POST /interrupt`."""
        try:
            async with httpx.AsyncClient(timeout=8.0) as client:
                resp = await client.post(f"{self.base_url}/interrupt")
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def free_memory(self) -> bool:
        """Unload ComfyUI models and free cached VRAM via `POST /free`."""
        try:
            async with httpx.AsyncClient(timeout=15.0) as client:
                resp = await client.post(
                    f"{self.base_url}/free",
                    json={"unload_models": True, "free_memory": True},
                )
                return resp.status_code == 200
        except httpx.HTTPError:
            return False

    async def get_detailer_capabilities(self) -> dict[str, Any]:
        """Query live ComfyUI `/object_info` for FaceDetailer + YOLO bbox availability."""
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                fd_resp = await client.get(f"{self.base_url}/object_info/FaceDetailer")
                ultra_resp = await client.get(
                    f"{self.base_url}/object_info/UltralyticsDetectorProvider"
                )
            if fd_resp.status_code != 200 or ultra_resp.status_code != 200:
                return {"available": False, "face_ready": False, "hand_ready": False, "bbox_models": []}
            fd_data = fd_resp.json()
            ultra_data = ultra_resp.json()
            has_fd = "FaceDetailer" in fd_data
            raw_models = (
                ultra_data.get("UltralyticsDetectorProvider", {})
                .get("input", {})
                .get("required", {})
                .get("model_name", [[]])
            )
            models = list(raw_models[0]) if raw_models and isinstance(raw_models[0], list) else []
            face_ready = has_fd and self.settings.detailer_face_model in models
            hand_ready = has_fd and self.settings.detailer_hand_model in models
            return {
                "available": face_ready,
                "face_ready": face_ready,
                "hand_ready": hand_ready,
                "bbox_models": models,
            }
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return {"available": False, "face_ready": False, "hand_ready": False, "bbox_models": []}

    async def get_video_capabilities(self) -> dict[str, Any]:
        """Query live ComfyUI `/object_info` for Wan 2.2 + VHS_VideoCombine + RIFE VFI availability."""
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                wan_resp = await client.get(f"{self.base_url}/object_info/Wan22ImageToVideoLatent")
                vhs_resp = await client.get(f"{self.base_url}/object_info/VHS_VideoCombine")
                unet_resp = await client.get(f"{self.base_url}/object_info/UnetLoaderGGUF")
                rife_resp = await client.get(f"{self.base_url}/object_info/RIFE%20VFI")
            has_wan_node = wan_resp.status_code == 200 and "Wan22ImageToVideoLatent" in wan_resp.json()
            has_vhs = vhs_resp.status_code == 200 and "VHS_VideoCombine" in vhs_resp.json()
            unet_models: list[str] = []
            if unet_resp.status_code == 200:
                raw_unets = (
                    unet_resp.json()
                    .get("UnetLoaderGGUF", {})
                    .get("input", {})
                    .get("required", {})
                    .get("unet_name", [[]])
                )
                if raw_unets and isinstance(raw_unets[0], list):
                    unet_models = list(raw_unets[0])
            has_rife = False
            rife_ckpt = "rife49.pth"
            if rife_resp.status_code == 200:
                rife_payload = rife_resp.json()
                if "RIFE VFI" in rife_payload:
                    has_rife = True
                    raw_rife_ckpts = (
                        rife_payload.get("RIFE VFI", {})
                        .get("input", {})
                        .get("required", {})
                        .get("ckpt_name", [[]])
                    )
                    if raw_rife_ckpts and isinstance(raw_rife_ckpts[0], list):
                        available_rife = list(raw_rife_ckpts[0])
                        for pref in ("rife49.pth", "rife47.pth"):
                            if pref in available_rife:
                                rife_ckpt = pref
                                break
                        else:
                            if available_rife:
                                rife_ckpt = str(available_rife[0])
            has_wan_model = self.settings.wan_video_unet in unet_models
            return {
                "available": has_wan_node and has_wan_model,
                "has_wan_node": has_wan_node,
                "has_wan_model": has_wan_model,
                "use_vhs": has_vhs,
                "has_rife": has_rife,
                "rife_ckpt": rife_ckpt,
            }
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return {
                "available": False,
                "has_wan_node": False,
                "has_wan_model": False,
                "use_vhs": True,
                "has_rife": False,
                "rife_ckpt": "rife49.pth",
            }

    async def get_audio_capabilities(self) -> dict[str, Any]:
        """Query live ComfyUI `/object_info` for ComfyUI-MMAudio + fp16 weights availability."""
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                sampler_resp = await client.get(f"{self.base_url}/object_info/MMAudioSampler")
                loader_resp = await client.get(f"{self.base_url}/object_info/MMAudioModelLoader")
            if sampler_resp.status_code != 200 or loader_resp.status_code != 200:
                return {"available": False, "models": []}
            sampler_data = sampler_resp.json()
            loader_data = loader_resp.json()
            has_sampler = "MMAudioSampler" in sampler_data
            raw_models = (
                loader_data.get("MMAudioModelLoader", {})
                .get("input", {})
                .get("required", {})
                .get("mmaudio_model", [[]])
            )
            models = list(raw_models[0]) if raw_models and isinstance(raw_models[0], list) else []
            required_files = {
                "mmaudio_large_44k_v2_fp16.safetensors",
                "mmaudio_vae_44k_fp16.safetensors",
                "mmaudio_synchformer_fp16.safetensors",
                "apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors",
            }
            ready = has_sampler and required_files.issubset(set(models))
            return {"available": ready, "has_sampler": has_sampler, "models": models}
        except (httpx.HTTPError, ValueError, KeyError, IndexError):
            return {"available": False, "models": []}

    async def get_acceleration_capabilities(self) -> dict[str, bool]:
        """Probe live ComfyUI `/object_info` for verified GPU acceleration nodes (SageFP8++, EasyCache)."""
        try:
            async with httpx.AsyncClient(timeout=4.0) as client:
                sage_resp, ec_resp, torch_resp = await asyncio.gather(
                    client.get(f"{self.base_url}/object_info/PathchSageAttentionKJ"),
                    client.get(f"{self.base_url}/object_info/EasyCache"),
                    client.get(f"{self.base_url}/object_info/ModelPatchTorchSettings"),
                )
            has_sage_kj = (
                self.settings.comfyui_use_sage_attention
                and self.settings.detect_sage_attention()
                and sage_resp.status_code == 200
                and "PathchSageAttentionKJ" in sage_resp.json()
            )
            has_easy_cache = ec_resp.status_code == 200 and "EasyCache" in ec_resp.json()
            has_torch_settings = (
                torch_resp.status_code == 200 and "ModelPatchTorchSettings" in torch_resp.json()
            )
            return {
                "sage_fp8_kj": has_sage_kj,
                "easy_cache": has_easy_cache,
                "torch_settings_kj": has_torch_settings,
            }
        except (httpx.HTTPError, ValueError, KeyError):
            return {"sage_fp8_kj": False, "easy_cache": False, "torch_settings_kj": False}

    async def generate_video_foley(
        self,
        *,
        video_path: Path,
        duration_s: float,
        prompt: str,
        negative_prompt: str,
        output_path: Path,
        seed: int = 42,
        chunk_max_s: float = 9.0,
        disable_visual_sync: bool = False,
        speech_intervals: list[tuple[float, float]] | None = None,
    ) -> Path | None:
        """Synthesize 44.1 kHz Foley/SFX via ComfyUI-MMAudio (auto-chunking long videos)."""
        await self._prepare_stage("foley")
        caps = await self.get_audio_capabilities()
        if not caps.get("available"):
            return None

        total_dur = max(1.0, float(duration_s))
        output_path.parent.mkdir(parents=True, exist_ok=True)

        from backend.audio_engine.ambience import join_ambience, speech_safe, windows

        async def _run_chunk(start_s: float, dur_s: float, dest: Path, chunk_idx: int) -> Path:
            wf = self.workflow_builder.build_mmaudio_foley(
                video_path=video_path,
                duration_s=dur_s,
                prompt=prompt,
                negative_prompt=negative_prompt,
                seed=seed + chunk_idx,
                start_time_s=start_s,
                filename_prefix=f"kronos_foley_{uuid.uuid4().hex[:8]}",
                disable_visual_sync=disable_visual_sync and speech_safe(start_s, dur_s, speech_intervals),
            )
            client_id = uuid.uuid4().hex
            ws_url = f"{self.ws_base_url}/ws?clientId={client_id}"
            async with websockets.connect(ws_url, ping_interval=20, ping_timeout=60, max_size=None) as ws:
                prompt_id = await self._submit_prompt(wf, client_id)
                while True:
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=180.0)
                    if isinstance(raw_msg, bytes):
                        continue
                    msg = json.loads(raw_msg)
                    mtype = msg.get("type")
                    mdata = msg.get("data") or {}
                    if mtype == "execution_error" and mdata.get("prompt_id") == prompt_id:
                        raise MediaEngineError(
                            f"MMAudio ComfyUI error: {mdata.get('exception_message') or mdata}"
                        )
                    if mtype == "executing" and mdata.get("prompt_id") == prompt_id and mdata.get("node") is None:
                        break
            audio_bytes, _mime, _fname = await self._download_generated_media(
                prompt_id, modality="audio"
            )
            dest.write_bytes(audio_bytes)
            return dest

        if total_dur <= min(10.0, chunk_max_s + 0.5):
            return await _run_chunk(0.0, total_dur, output_path, 0)

        segments = windows(total_dur, chunk_max_s)
        chunk_paths: list[Path] = []
        try:
            for idx, (start, length) in enumerate(segments):
                path = output_path.with_name(f"{output_path.stem}_c{idx:02d}.flac")
                chunk_paths.append(path)
                await _run_chunk(start, length, path, idx)
            await asyncio.to_thread(
                join_ambience, chunk_paths, [length for _, length in segments], total_dur, output_path
            )
            return output_path
        finally:
            for cp in chunk_paths:
                if cp != output_path:
                    cp.unlink(missing_ok=True)

    @staticmethod
    def _step_label_prefix(
        node_id: str,
        *,
        is_sdxl: bool,
        is_masked: bool = False,
        is_video: bool = False,
        is_a14b: bool = False,
        is_z_image: bool = False,
    ) -> str:
        if is_video:
            if is_a14b:
                if node_id == "13":
                    return "Wan 2.2 Cine High-Noise"
                if node_id == "14":
                    return "Wan 2.2 Cine Low-Noise"
                if node_id == "15":
                    return "Decodificando VAE"
                if node_id == "17":
                    return "Interpolando movimiento RIFE 32 fps"
                if node_id == "16":
                    return "Codificando MP4 frame"
                return "Generando video Wan 2.2 Cine"
            if node_id == "10":
                return "Codificando MP4 frame"
            if node_id == "9":
                return "Decodificando VAE"
            return "Generando video Wan 2.2"
        if is_z_image:
            return "Z-Image-Turbo"
        if node_id == "21":
            return "Refinando rostro"
        if node_id == "23":
            return "Refinando manos"
        if node_id == "10" and is_sdxl and is_masked:
            return "Inpainting local"
        if node_id == "11" and is_sdxl:
            return "Refinado Hi-Res"
        return "Muestreando"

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
        """Execute FLUX.1 Kontext, SDXL, or Wan 2.2 TI2V 5B video workflow in ComfyUI."""
        t0 = time.perf_counter()
        output_dir.mkdir(parents=True, exist_ok=True)
        short_id = generation_id[:10]

        is_video = plan.modality == "video"
        await self._prepare_stage("wan" if is_video else "image")
        enable_detailer = False
        if not is_video and plan.params.detailer_mode != "off":
            caps = await self.get_detailer_capabilities()
            if caps["face_ready"]:
                enable_detailer = True
                if plan.params.detailer_mode == "face_hands" and not caps["hand_ready"]:
                    logger.warning(
                        "Hand detector '%s' not loaded in ComfyUI; falling back to face-only detailer.",
                        self.settings.detailer_hand_model,
                    )
                    plan.params.detailer_mode = "face"
            else:
                logger.warning(
                    "FaceDetailer or '%s' unavailable in ComfyUI; skipping detailer gracefully.",
                    self.settings.detailer_face_model,
                )
                plan.params.detailer_mode = "off"

        is_masked = (not is_video) and mask_image_path is not None and plan.mode == "edit"
        is_z_image = (not is_video) and plan.image_engine == "z_image_turbo" and plan.mode == "t2i"
        is_sdxl = (not is_video) and (not is_z_image) and (
            plan.image_engine == "sdxl_checkpoint"
            or (is_masked and bool(self.settings.list_local_sdxl_checkpoints()))
        )
        is_a14b = is_video and plan.video_engine == "wan22_a14b_cine"
        accel_caps = await self.get_acceleration_capabilities()
        rife_multiplier_used = 1
        if is_video:
            video_caps = await self.get_video_capabilities()
            use_vhs = bool(video_caps.get("use_vhs", True))
            use_rife = bool(video_caps.get("has_rife")) and is_a14b and int(plan.params.fps or 16) <= 20
            rife_ckpt = str(video_caps.get("rife_ckpt") or "rife49.pth")
            uploaded_start: str | None = None
            if input_image_path is not None:
                uploaded_start = await self.upload_image(input_image_path)
            mode_tag = "i2v" if uploaded_start else "t2v"
            if is_a14b:
                active_engine_name = "comfyui_wan22_a14b"
                active_checkpoint = (
                    self.settings.wan_a14b_i2v_high
                    if uploaded_start
                    else self.settings.wan_a14b_t2v_high
                )
                rife_multiplier_used = 2 if use_rife else 1
                workflow = self.workflow_builder.build_wan22_a14b_video(
                    plan=plan,
                    comfy_input_image=uploaded_start,
                    filename_prefix=f"kronos_wan22_cine_{mode_tag}_{short_id}",
                    use_vhs=use_vhs,
                    use_rife=use_rife,
                    rife_multiplier=rife_multiplier_used,
                    rife_ckpt=rife_ckpt,
                    use_sage_fp8=bool(accel_caps.get("sage_fp8_kj")),
                    use_easy_cache=bool(accel_caps.get("easy_cache")),
                )
                sampler_node_ids = {"13", "14"}
                if use_rife:
                    sampler_node_ids.add("17")
            else:
                active_engine_name = "comfyui_wan22"
                active_checkpoint = self.settings.wan_video_unet
                workflow = self.workflow_builder.build_wan22_video(
                    plan=plan,
                    comfy_input_image=uploaded_start,
                    filename_prefix=f"kronos_wan22_{mode_tag}_{short_id}",
                    use_vhs=use_vhs,
                )
                sampler_node_ids = {"8"}
        elif is_z_image:
            active_engine_name = "comfyui_z_image_turbo"
            active_checkpoint = self.settings.z_image_turbo_unet
            workflow = self.workflow_builder.build_z_image_t2i(
                plan=plan,
                filename_prefix=f"kronos_zimage_{short_id}",
                use_sage_fp8=bool(accel_caps.get("sage_fp8_kj")),
            )
            sampler_node_ids = {"8"}
        elif is_sdxl:
            active_engine_name = "comfyui_sdxl"
            sdxl_list = self.settings.list_local_sdxl_checkpoints()
            active_checkpoint = (
                plan.checkpoint_name
                if plan.image_engine == "sdxl_checkpoint" and plan.checkpoint_name
                else (sdxl_list[0] if sdxl_list else self.settings.sdxl_default_checkpoint)
            )
            if plan.mode == "edit":
                if input_image_path is None:
                    raise MediaEngineError("Edit mode requires `input_image_path`.")
                uploaded_name = await self.upload_image(input_image_path)
                if mask_image_path is not None:
                    uploaded_mask = await self.upload_image(mask_image_path)
                    workflow = self.workflow_builder.build_sdxl_inpaint_masked(
                        plan=plan,
                        comfy_input_image=uploaded_name,
                        comfy_mask_image=uploaded_mask,
                        checkpoint_name=active_checkpoint,
                        filename_prefix=f"kronos_sdxl_inpaint_{short_id}",
                        enable_detailer=enable_detailer,
                    )
                    sampler_node_ids = {"10"}
                else:
                    workflow = self.workflow_builder.build_sdxl_img2img(
                        plan=plan,
                        comfy_input_image=uploaded_name,
                        checkpoint_name=active_checkpoint,
                        filename_prefix=f"kronos_sdxl_edit_{short_id}",
                        enable_detailer=enable_detailer,
                    )
                    sampler_node_ids = {"7"} if "7" in workflow else set()
            else:
                workflow = self.workflow_builder.build_sdxl_t2i(
                    plan=plan,
                    checkpoint_name=active_checkpoint,
                    filename_prefix=f"kronos_sdxl_t2i_{short_id}",
                    enable_detailer=enable_detailer,
                    use_sage_fp8=bool(accel_caps.get("sage_fp8_kj")),
                    use_fp16_accumulation=bool(accel_caps.get("torch_settings_kj")),
                )
                sampler_node_ids = {"5", "11"} if plan.params.hires_polish else {"5"}
        else:
            active_engine_name = self.engine_name
            active_checkpoint = self.settings.flux_kontext_unet
            if plan.mode == "edit":
                if input_image_path is None:
                    raise MediaEngineError("Edit mode requires `input_image_path`.")
                uploaded_name = await self.upload_image(input_image_path)
                workflow = self.workflow_builder.build_edit(
                    plan=plan,
                    comfy_input_image=uploaded_name,
                    filename_prefix=f"kronos_edit_{short_id}",
                    enable_detailer=enable_detailer,
                )
                sampler_node_ids = {"11"}
            else:
                workflow = self.workflow_builder.build_t2i(
                    plan=plan,
                    filename_prefix=f"kronos_t2i_{short_id}",
                    enable_detailer=enable_detailer,
                )
                sampler_node_ids = {"8"}

        for detailer_nid in ("21", "23"):
            if detailer_nid in workflow:
                sampler_node_ids.add(detailer_nid)

        client_id = uuid.uuid4().hex
        ws_url = f"{self.ws_base_url}/ws?clientId={client_id}"
        prompt_id = ""
        last_reported_step: str = ""
        detailer_steps_seen: dict[str, int] = {"21": 0, "23": 0}

        try:
            async with websockets.connect(
                ws_url,
                open_timeout=15,
                ping_interval=20,
                ping_timeout=30,
                max_size=16 * 1024 * 1024,
            ) as ws:
                prompt_id = await self._submit_prompt(workflow, client_id)

                while True:
                    ws_timeout = 900.0 if is_video else 600.0
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=ws_timeout)
                    if isinstance(raw_msg, bytes):
                        continue
                    try:
                        msg = json.loads(raw_msg)
                    except json.JSONDecodeError:
                        continue

                    msg_type = msg.get("type")
                    data = msg.get("data") or {}
                    msg_prompt_id = data.get("prompt_id")

                    if msg_type == "execution_error" and msg_prompt_id == prompt_id:
                        err_text = (
                            f"ComfyUI node '{data.get('node_type')}' (#{data.get('node_id')}) "
                            f"failed: {data.get('exception_message')}"
                        )
                        raise MediaEngineError(err_text)

                    if msg_type == "execution_interrupted" and msg_prompt_id == prompt_id:
                        raise MediaGenerationCancelledError(
                            f"Generation {generation_id} interrupted in ComfyUI."
                        )

                    if msg_type == "executing" and msg_prompt_id == prompt_id:
                        node_id = data.get("node")
                        if node_id is None:
                            break
                        node_class = str((workflow.get(str(node_id)) or {}).get("class_type") or "")
                        label = NODE_STAGE_LABELS.get(node_class, f"Ejecutando nodo {node_class or node_id}")
                        await _emit_progress(
                            progress_callback,
                            PipelineProgressEvent(
                                generation_id=generation_id,
                                stage="comfy_execute",
                                status="running",
                                message=label,
                                stage_elapsed_ms=int((time.perf_counter() - t0) * 1000),
                                details={"node_id": str(node_id), "node_class": node_class},
                            ),
                        )

                    elif msg_type == "progress" and msg_prompt_id in (None, prompt_id):
                        step_val = int(data.get("value") or 0)
                        step_max = int(data.get("max") or 0)
                        step_node = str(data.get("node") or "k")
                        step_key = f"{step_node}:{step_val}/{step_max}"
                        if step_max > 0 and step_key != last_reported_step:
                            last_reported_step = step_key
                            if step_node in detailer_steps_seen:
                                detailer_steps_seen[step_node] += 1
                            pct = round(min(100.0, (step_val / step_max) * 100.0), 1)
                            label_prefix = self._step_label_prefix(
                                step_node,
                                is_sdxl=is_sdxl,
                                is_masked=is_masked,
                                is_video=is_video,
                                is_a14b=is_a14b,
                                is_z_image=is_z_image,
                            )
                            await _emit_progress(
                                progress_callback,
                                PipelineProgressEvent(
                                    generation_id=generation_id,
                                    stage="comfy_execute",
                                    status="running",
                                    message=f"{label_prefix} paso {step_val}/{step_max} ({pct:.0f}%)",
                                    step=step_val,
                                    total_steps=step_max,
                                    progress_pct=pct,
                                    stage_elapsed_ms=int((time.perf_counter() - t0) * 1000),
                                ),
                            )

                    elif msg_type == "progress_state" and msg_prompt_id == prompt_id:
                        nodes_state = data.get("nodes") or {}
                        active_sampler = next(
                            (
                                (nid, st)
                                for nid, st in nodes_state.items()
                                if nid in sampler_node_ids and st.get("state") == "running"
                            ),
                            None,
                        )
                        if active_sampler is not None:
                            nid, sampler_state = active_sampler
                            step_val = int(sampler_state.get("value") or 0)
                            step_max = int(sampler_state.get("max") or 0)
                            step_key = f"{nid}:{step_val}/{step_max}"
                            if step_max > 0 and step_key != last_reported_step:
                                last_reported_step = step_key
                                if nid in detailer_steps_seen:
                                    detailer_steps_seen[nid] += 1
                                pct = round(min(100.0, (step_val / step_max) * 100.0), 1)
                                label_prefix = self._step_label_prefix(
                                    nid,
                                    is_sdxl=is_sdxl,
                                    is_masked=is_masked,
                                    is_video=is_video,
                                    is_a14b=is_a14b,
                                    is_z_image=is_z_image,
                                )
                                await _emit_progress(
                                    progress_callback,
                                    PipelineProgressEvent(
                                        generation_id=generation_id,
                                        stage="comfy_execute",
                                        status="running",
                                        message=f"{label_prefix} paso {step_val}/{step_max} ({pct:.0f}%)",
                                        step=step_val,
                                        total_steps=step_max,
                                        progress_pct=pct,
                                        stage_elapsed_ms=int((time.perf_counter() - t0) * 1000),
                                    ),
                                )
        except MediaGenerationCancelledError:
            raise
        except MediaEngineError:
            raise
        except (OSError, TimeoutError, websockets.WebSocketException, httpx.HTTPError) as exc:
            raise MediaEngineError(f"ComfyUI WebSocket/HTTP execution failed: {exc}") from exc

        if "23" in workflow and detailer_steps_seen["23"] == 0:
            logger.info(
                "Hand detector (%s) had 0 detections on prompt %s (passthrough; detects hands only, not feet).",
                self.settings.detailer_hand_model,
                prompt_id,
            )
            await _emit_progress(
                progress_callback,
                PipelineProgressEvent(
                    generation_id=generation_id,
                    stage="comfy_execute",
                    status="running",
                    message=(
                        "Detector de manos (hand_yolov8s.pt): 0 detecciones "
                        "(passthrough; solo detecta manos, no pies)"
                    ),
                    stage_elapsed_ms=int((time.perf_counter() - t0) * 1000),
                ),
            )

        media_bytes, mime_type, remote_filename = await self._download_generated_media(
            prompt_id, modality="video" if is_video else "image"
        )
        remote_ext = Path(remote_filename).suffix.lower() if remote_filename else ""
        if is_video:
            if remote_ext in (".mp4", ".webm", ".webp", ".mov", ".mkv"):
                ext = remote_ext
            elif "webm" in mime_type:
                ext = ".webm"
            elif "webp" in mime_type:
                ext = ".webp"
            else:
                ext = ".mp4"
                if not mime_type.startswith("video/"):
                    mime_type = "video/mp4"
        else:
            ext = ".png" if "png" in mime_type else ".jpg"

        dest_path = output_dir / f"{generation_id}{ext}"
        dest_path.write_bytes(media_bytes)

        duration_ms_media: int | None = None
        out_fps: int | None = None
        out_frames: int | None = None
        if is_video:
            width = snap_video_dimension(int(plan.params.width))
            height = snap_video_dimension(int(plan.params.height))
            base_frames = snap_video_frames(int(plan.params.frames or 49))
            base_fps = max(8, min(60, int(plan.params.fps or 24)))
            out_frames = (
                (base_frames - 1) * rife_multiplier_used + 1
                if rife_multiplier_used > 1
                else base_frames
            )
            out_fps = min(60, base_fps * rife_multiplier_used)
            duration_ms_media = round((base_frames / base_fps) * 1000)
        else:
            # Strip ComfyUI internal debug `prompt`/`workflow` tEXt chunks cleanly before saving final output
            # (full prompt/workflow stays privately indexed inside SQLite `generations`, never leaked in PNGs).
            with Image.open(dest_path) as img:
                width, height = img.size
                if ext == ".png" and any(k in img.info for k in ("prompt", "workflow", "parameters")):
                    clean_img = img.convert("RGBA" if "A" in img.getbands() else "RGB")
                    clean_img.save(dest_path, format="PNG")
                    media_bytes = dest_path.read_bytes()

        sha256 = hashlib.sha256(media_bytes).hexdigest()
        try:
            relative_path = dest_path.resolve().relative_to(self.settings.data_path.resolve()).as_posix()
        except ValueError:
            relative_path = f"outputs/{dest_path.name}"
        duration_ms = int((time.perf_counter() - t0) * 1000)

        return MediaExecutionResult(
            modality="video" if is_video else "image",
            mode="video" if is_video else plan.mode,
            engine_name=active_engine_name,
            checkpoint_name=active_checkpoint,
            output_path=dest_path,
            relative_path=relative_path,
            mime_type=mime_type,
            width=width,
            height=height,
            size_bytes=len(media_bytes),
            sha256=sha256,
            prompt_id=prompt_id,
            duration_ms=duration_ms,
            duration_ms_media=duration_ms_media,
            fps=out_fps,
            frame_count=out_frames,
            workflow=workflow,
        )

    async def _submit_prompt(self, workflow: dict[str, Any], client_id: str) -> str:
        async with httpx.AsyncClient(timeout=30.0) as client:
            resp = await client.post(
                f"{self.base_url}/prompt",
                json={"prompt": workflow, "client_id": client_id},
            )
            if resp.status_code != 200:
                raise MediaEngineError(
                    f"ComfyUI rejected workflow (HTTP {resp.status_code}): {resp.text[:800]}"
                )
            payload = resp.json()
        node_errors = payload.get("node_errors")
        if node_errors:
            raise MediaEngineError(f"ComfyUI workflow node validation errors: {node_errors}")
        prompt_id = str(payload.get("prompt_id") or "")
        if not prompt_id:
            raise MediaEngineError(f"ComfyUI /prompt did not return prompt_id: {payload}")
        return prompt_id

    async def _download_generated_media(
        self, prompt_id: str, *, modality: str = "image"
    ) -> tuple[bytes, str, str]:
        """Extract generated image or video artifact from `/history/{prompt_id}` and download it.

        `VHS_VideoCombine` publishes MP4/WebP outputs under the `"gifs"` key; native `SaveVideo`
        uses `"images"` or `"videos"`. Inspects all three keys safely.
        """
        history_entry: dict[str, Any] | None = None
        async with httpx.AsyncClient(timeout=120.0) as client:
            for _ in range(20):
                hist_resp = await client.get(f"{self.base_url}/history/{prompt_id}")
                hist_resp.raise_for_status()
                hist = hist_resp.json()
                if prompt_id in hist:
                    history_entry = hist[prompt_id]
                    break
                await asyncio.sleep(0.25)

            if not history_entry:
                raise MediaEngineError(f"ComfyUI history entry missing for prompt_id={prompt_id}.")

            outputs = history_entry.get("outputs") or {}
            candidates: list[dict[str, Any]] = []
            search_keys = (
                ("audio", "audios", "files")
                if modality == "audio"
                else (("gifs", "videos", "images") if modality == "video" else ("images", "gifs", "videos"))
            )
            for node_out in outputs.values():
                if not isinstance(node_out, dict):
                    continue
                for key in search_keys:
                    items = node_out.get(key) or []
                    if isinstance(items, list):
                        for item in items:
                            if isinstance(item, dict) and item.get("filename"):
                                candidates.append(item)

            target_media: dict[str, Any] | None = None
            if modality == "video":
                # Prefer encoded MP4/WebM/WebP over incidental PNG previews
                for ext_pref in (".mp4", ".webm", ".webp", ".mov"):
                    target_media = next(
                        (
                            c
                            for c in candidates
                            if str(c.get("filename", "")).lower().endswith(ext_pref)
                        ),
                        None,
                    )
                    if target_media is not None:
                        break
            elif modality == "audio":
                for ext_pref in (".flac", ".wav", ".mp3", ".ogg"):
                    target_media = next(
                        (
                            c
                            for c in candidates
                            if str(c.get("filename", "")).lower().endswith(ext_pref)
                        ),
                        None,
                    )
                    if target_media is not None:
                        break
            if target_media is None and candidates:
                target_media = candidates[0]

            if not target_media:
                raise MediaEngineError(
                    f"ComfyUI execution finished without {modality} outputs for prompt_id={prompt_id}."
                )

            filename = str(target_media["filename"])
            params = {
                "filename": filename,
                "subfolder": target_media.get("subfolder", ""),
                "type": target_media.get("type", "output"),
            }
            view_resp = await client.get(f"{self.base_url}/view", params=params)
            view_resp.raise_for_status()
            default_mime = (
                "audio/flac"
                if modality == "audio"
                else ("video/mp4" if modality == "video" else "image/png")
            )
            mime_type = (
                view_resp.headers.get("content-type", default_mime).split(";")[0].strip()
                or default_mime
            )
            if mime_type == "application/octet-stream":
                guessed, _ = mimetypes.guess_type(filename)
                mime_type = guessed or default_mime
            return view_resp.content, mime_type, filename

    async def _download_generated_image(self, prompt_id: str) -> tuple[bytes, str]:
        content, mime_type, _ = await self._download_generated_media(prompt_id, modality="image")
        return content, mime_type
