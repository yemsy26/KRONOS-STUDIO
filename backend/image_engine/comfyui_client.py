"""ComfyUI HTTP + WebSocket client and controlled process lifecycle manager for FLUX.1 Kontext Dev."""

from __future__ import annotations

import asyncio
import hashlib
import inspect
import json
import logging
import mimetypes
import os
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
from backend.llm.base import PromptPlan

logger = logging.getLogger(__name__)

NODE_STAGE_LABELS: dict[str, str] = {
    "UnetLoaderGGUF": "Cargando FLUX.1 Kontext Dev (Q4_K_M GGUF)",
    "ModelSamplingFlux": "Ajustando desplazamiento FLUX a resolución",
    "DualCLIPLoaderGGUF": "Cargando codificadores CLIP-L + T5-XXL",
    "CheckpointLoaderSimple": "Cargando checkpoint SDXL",
    "PerturbedAttentionGuidance": "Activando Perturbed Attention Guidance (PAG)",
    "VAELoader": "Cargando VAE de FLUX",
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
    "KSampler": "Generando imagen (KSampler)",
    "UltralyticsDetectorProvider": "Cargando detector YOLO (rostro/manos)",
    "FaceDetailer": "Refinando detalle local (FaceDetailer)",
    "VAEDecode": "Decodificando imagen (VAE)",
    "SaveImage": "Guardando imagen generada",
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
        self._log_file_handle: Any = None

    @property
    def base_url(self) -> str:
        return self.settings.comfyui_base_url.rstrip("/")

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

    async def ensure_running(self, *, startup_timeout_sec: float = 90.0) -> dict[str, Any]:
        """Return immediately if ComfyUI is reachable; otherwise launch it cleanly with `--lowvram`."""
        status = await self.health()
        if status.online:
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

        cmd = [
            str(self.settings.comfyui_python),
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
        if self.settings.comfyui_lowvram:
            cmd.append("--lowvram")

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

    def stop_managed_process(self) -> bool:
        """Terminate ComfyUI only if it was spawned by this KRONOS process."""
        if not self._is_managed_proc_alive() or self._managed_proc is None:
            return False
        self._managed_proc.terminate()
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

    @staticmethod
    def _step_label_prefix(node_id: str, *, is_sdxl: bool, is_masked: bool = False) -> str:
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
        """Execute FLUX.1 Kontext or SDXL workflow (T2I, Edit, Masked Inpaint, FaceDetailer)."""
        t0 = time.perf_counter()
        output_dir.mkdir(parents=True, exist_ok=True)
        short_id = generation_id[:10]

        enable_detailer = False
        if plan.params.detailer_mode != "off":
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

        is_masked = mask_image_path is not None and plan.mode == "edit"
        is_sdxl = plan.image_engine == "sdxl_checkpoint" or (
            is_masked and bool(self.settings.list_local_sdxl_checkpoints())
        )
        if is_sdxl:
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
                    raw_msg = await asyncio.wait_for(ws.recv(), timeout=600.0)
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
                                step_node, is_sdxl=is_sdxl, is_masked=is_masked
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
                                    nid, is_sdxl=is_sdxl, is_masked=is_masked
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

        image_bytes, mime_type = await self._download_generated_image(prompt_id)
        ext = ".png" if "png" in mime_type else ".jpg"
        dest_path = output_dir / f"{generation_id}{ext}"
        dest_path.write_bytes(image_bytes)

        with Image.open(dest_path) as img:
            width, height = img.size

        sha256 = hashlib.sha256(image_bytes).hexdigest()
        relative_path = f"outputs/{dest_path.name}"
        duration_ms = int((time.perf_counter() - t0) * 1000)

        return MediaExecutionResult(
            modality="image",
            mode=plan.mode,
            engine_name=active_engine_name,
            checkpoint_name=active_checkpoint,
            output_path=dest_path,
            relative_path=relative_path,
            mime_type=mime_type,
            width=width,
            height=height,
            size_bytes=len(image_bytes),
            sha256=sha256,
            prompt_id=prompt_id,
            duration_ms=duration_ms,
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

    async def _download_generated_image(self, prompt_id: str) -> tuple[bytes, str]:
        history_entry: dict[str, Any] | None = None
        async with httpx.AsyncClient(timeout=60.0) as client:
            for _ in range(15):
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
            target_image: dict[str, Any] | None = None
            for node_out in outputs.values():
                images = node_out.get("images") or []
                if images:
                    target_image = images[0]
                    break

            if not target_image:
                raise MediaEngineError(
                    f"ComfyUI execution finished without image outputs for prompt_id={prompt_id}."
                )

            params = {
                "filename": target_image["filename"],
                "subfolder": target_image.get("subfolder", ""),
                "type": target_image.get("type", "output"),
            }
            view_resp = await client.get(f"{self.base_url}/view", params=params)
            view_resp.raise_for_status()
            mime_type = view_resp.headers.get("content-type", "image/png").split(";")[0].strip()
            return view_resp.content, mime_type
