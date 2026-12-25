"""Community first-run environment doctor for KRONOS STUDIO (hardware, runtimes & local AI models)."""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Literal

import httpx
import psutil

from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.tts_client import LocalTTSClient
from backend.config import Settings

CheckStatus = Literal["ok", "warn", "missing"]


def _probe_gpu_sync() -> tuple[bool, str, int]:
    exe = shutil.which("nvidia-smi")
    if not exe:
        return False, "", 0
    try:
        proc = subprocess.run(
            [exe, "--query-gpu=name,memory.total", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=4,
            check=False,
        )
        if proc.returncode != 0 or not proc.stdout.strip():
            return False, "", 0
        parts = [p.strip() for p in proc.stdout.strip().splitlines()[0].split(",")]
        return True, parts[0], int(float(parts[1])) if len(parts) > 1 else 0
    except Exception:  # noqa: BLE001 - safe hardware probe
        return False, "", 0


def _probe_http_online(url: str, timeout_s: float = 1.8) -> bool:
    try:
        with httpx.Client(timeout=timeout_s) as client:
            r = client.get(url)
            return r.status_code < 500
    except Exception:  # noqa: BLE001 - network probe
        return False


def run_environment_doctor(
    settings: Settings,
    *,
    check_services: bool = True,
) -> dict[str, Any]:
    """Inspect local hardware, binaries, runtimes, and AI weights for zero-friction setup."""
    checks: list[dict[str, Any]] = []

    def _add(
        key: str,
        label: str,
        status: CheckStatus,
        detail: str,
        fix_hint: str = "",
    ) -> None:
        checks.append(
            {
                "key": key,
                "label": label,
                "status": status,
                "detail": detail,
                "fix_hint": fix_hint,
            }
        )

    # 1. Python & FFmpeg
    py_ver = f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
    _add(
        "python",
        "Python 3.12+",
        "ok" if sys.version_info >= (3, 12) else "warn",
        f"Python {py_ver}",
        "" if sys.version_info >= (3, 12) else "Instala Python 3.12 o superior.",
    )
    ffmpeg_bin = shutil.which("ffmpeg")
    _add(
        "ffmpeg",
        "FFmpeg (Video y Audio)",
        "ok" if ffmpeg_bin else "missing",
        ffmpeg_bin or "No encontrado en PATH",
        "" if ffmpeg_bin else "Instala FFmpeg y agrégalo al PATH del sistema (ej. `winget install Gyan.FFmpeg`).",
    )

    # 2. Hardware (NVIDIA GPU + RAM)
    gpu_ok, gpu_name, gpu_total_mb = _probe_gpu_sync()
    vm = psutil.virtual_memory()
    ram_total_mb = int(vm.total // (1024 * 1024))
    ram_avail_mb = int(vm.available // (1024 * 1024))
    if gpu_ok:
        vram_gb = gpu_total_mb / 1024.0
        _add(
            "gpu",
            "GPU NVIDIA CUDA",
            "ok" if vram_gb >= 7.5 else "warn",
            f"{gpu_name} ({vram_gb:.1f} GB VRAM)",
            "" if vram_gb >= 7.5 else "Se recomienda GPU NVIDIA de al menos 8 GB VRAM.",
        )
    else:
        _add(
            "gpu",
            "GPU NVIDIA CUDA",
            "missing",
            "No se detectó nvidia-smi / GPU CUDA",
            "Instala drivers NVIDIA CUDA actualizados para habilitar aceleración por GPU.",
        )

    ram_gb = ram_total_mb / 1024.0
    _add(
        "ram",
        "Memoria RAM",
        "ok" if ram_gb >= 15.0 else "warn",
        f"{ram_gb:.1f} GB totales ({ram_avail_mb / 1024.0:.1f} GB libres)",
        "" if ram_gb >= 15.0 else "Se recomiendan al menos 16 GB RAM (32 GB ideal para modelos grandes).",
    )

    # 3. Services (Ollama / LM Studio / ComfyUI)
    if check_services:
        ollama_ok = _probe_http_online(f"{settings.ollama_base_url.rstrip('/')}/api/tags")
        lms_ok = _probe_http_online(f"{settings.lmstudio_base_url.rstrip('/')}/v1/models")
        comfy_ok = _probe_http_online(f"{settings.comfyui_base_url.rstrip('/')}/system_stats")
        _add(
            "llm_brain",
            "Cerebro LLM local (Ollama / LM Studio)",
            "ok" if (ollama_ok or lms_ok) else "warn",
            f"Ollama={'online' if ollama_ok else 'offline'} · LM Studio={'online' if lms_ok else 'offline'}",
            "" if (ollama_ok or lms_ok) else "Inicia Ollama (`ollama serve`) o LM Studio con al menos un modelo cargado.",
        )
        _add(
            "comfyui",
            "Motor visual ComfyUI",
            "ok" if comfy_ok else ("warn" if settings.comfyui_python.exists() else "missing"),
            f"ComfyUI={'online' if comfy_ok else 'detenido'} ({settings.comfyui_base_url})",
            "" if comfy_ok else "ComfyUI se inicia automáticamente al generar si `COMFYUI_LAUNCH_SCRIPT` está configurado.",
        )

    # 4. Local Model Packs
    z_img = settings.detect_local_z_image_assets()
    flux_ok = (settings.comfyui_models_root / "unet" / settings.flux_kontext_unet).exists()
    sdxl_ckpts = settings.list_local_sdxl_checkpoints()
    _add(
        "image_models",
        "Motores de Imagen (Z-Image / FLUX / SDXL)",
        "ok" if (z_img.get("available") or flux_ok or sdxl_ckpts) else "missing",
        f"Z-Image={'OK' if z_img.get('available') else 'no'} · FLUX={'OK' if flux_ok else 'no'} · SDXL={len(sdxl_ckpts)}",
        "" if (z_img.get("available") or flux_ok or sdxl_ckpts) else "Consulta docs/MODELS_SETUP.md para descargar Z-Image-Turbo o FLUX.1 Kontext.",
    )

    vid = settings.detect_local_video_assets()
    _add(
        "video_models",
        "Motor Video Cine IA (Wan 2.2)",
        "ok" if (vid.get("a14b_available") or vid.get("available")) else "warn",
        f"Cine 14B={'OK' if vid.get('a14b_available') else 'no'} · TI2V 5B={'OK' if vid.get('available') else 'no'}",
        "" if (vid.get("a14b_available") or vid.get("available")) else "Opcional: descarga Wan 2.2 para cine IA (Tutoriales e Historias Chat funcionan sin Wan 2.2).",
    )

    tts_caps = LocalTTSClient(settings).detect_capabilities()
    _add(
        "tts_voices",
        "Voces Multi-Voz (F5-TTS Español / Qwen3-TTS)",
        "ok" if tts_caps.get("available") else "warn",
        f"F5-TTS={'OK' if tts_caps.get('f5_spanish_ready') else 'no'} · Qwen3-TTS={'OK' if tts_caps.get('qwen3_voicedesign_ready') else 'no'}",
        "" if tts_caps.get("available") else "Descarga F5-TTS Español y Qwen3-TTS en `modelos_activos/tts/` para narración y clonación de voz.",
    )

    ditto_caps = LocalDittoAvatarClient(settings).detect_capabilities()
    _add(
        "ditto_avatar",
        "Avatar Presentador 3D (Ditto TalkingHead)",
        "ok" if ditto_caps.get("available") else "warn",
        "Listo (~1.5 GB VRAM)" if ditto_caps.get("available") else "No instalado (usará respaldo MuseTalk / bucle estudio)",
        "" if ditto_caps.get("available") else "Opcional: instala Ditto TalkingHead en `modelos_activos/lipsync/ditto_talkinghead/`.",
    )

    frontend_built = (Path(__file__).resolve().parents[2] / "frontend" / "dist" / "index.html").exists()
    _add(
        "frontend_dist",
        "Interfaz Web compilada (`frontend/dist`)",
        "ok" if frontend_built else "warn",
        "Compilada y lista" if frontend_built else "Falta compilar (`cd frontend && npm run build`)",
        "" if frontend_built else "Ejecuta `cd frontend && npm install && npm run build`.",
    )

    missing_count = sum(1 for c in checks if c["status"] == "missing")
    warn_count = sum(1 for c in checks if c["status"] == "warn")
    return {
        "ready": missing_count == 0,
        "summary": (
            "Entorno listo para producción local."
            if missing_count == 0 and warn_count == 0
            else (
                f"Entorno funcional con {warn_count} módulo(s) opcional(es) pendiente(s)."
                if missing_count == 0
                else f"Faltan {missing_count} componente(s) requerido(s)."
            )
        ),
        "missing_count": missing_count,
        "warn_count": warn_count,
        "checks": checks,
    }
