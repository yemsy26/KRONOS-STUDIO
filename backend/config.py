"""Typed runtime configuration and environment verification for KRONOS STUDIO."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parent.parent


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    # Server & storage
    kronos_host: str = "127.0.0.1"
    kronos_port: int = 8090
    kronos_data_dir: Path = Path("data")

    # LM Studio
    lmstudio_base_url: str = "http://127.0.0.1:1234"
    lmstudio_context_length: int = Field(default=8192, ge=1024, le=16384)
    lmstudio_request_timeout_sec: int = 180
    lmstudio_default_model: str = "gemma-4-26b-a4b-it"

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_request_timeout_sec: int = 180

    # ComfyUI runtime (external installation, never copied into repository)
    comfyui_base_url: str = "http://127.0.0.1:8188"
    comfyui_root: Path = Path("ComfyUI")
    comfyui_python: Path = Path("python")
    comfyui_launch_script: Path | None = None
    comfyui_models_root: Path = Path("ComfyUI/models")
    comfyui_lowvram: bool = True
    comfyui_reserve_vram_gb: float = 0.75
    comfyui_auto_start: bool = True
    comfyui_free_after_generation: bool = True

    # V1 primary image engine: FLUX.1 Kontext Dev (Q4_K_M GGUF)
    flux_kontext_unet: str = "flux1-kontext-dev-Q4_K_M.gguf"
    flux_clip_l: str = "clip_l.safetensors"
    flux_t5_encoder: str = "t5-v1_1-xxl-encoder-Q5_K_M.gguf"
    flux_vae: str = "ae.safetensors"

    # Secondary local SDXL checkpoint engine (referenced externally, never copied)
    sdxl_default_checkpoint: str = "sdxl_checkpoint.safetensors"
    sdxl_extra_checkpoints_dir: Path | None = None

    # Optional Impact Pack Face/Hand Detailer models (external ComfyUI runtime)
    detailer_face_model: str = "bbox/face_yolov8m.pt"
    detailer_hand_model: str = "bbox/hand_yolov8s.pt"

    # V2 hybrid video engine: Wan 2.2 TI2V 5B (Q5_K_M GGUF, no CLIP Vision required)
    wan_video_unet: str = "Wan2.2-TI2V-5B-Q5_K_M.gguf"
    wan_text_encoder: str = "umt5-xxl-encoder-Q5_K_M.gguf"
    wan_vae: str = "wan2.2_vae.safetensors"

    # Memory guardrails (tuned for 8 GB VRAM GPU + 16-32 GB RAM)
    vram_min_free_mb_for_comfy: int = 5500
    ram_min_free_mb_for_comfy: int = 6000
    vram_release_poll_timeout_sec: int = 30

    # Defaults for new chat threads
    default_brain_provider: Literal["lmstudio", "ollama"] = "lmstudio"
    default_profile_id: str = "realism"

    @field_validator("comfyui_launch_script", "sdxl_extra_checkpoints_dir", mode="before")
    @classmethod
    def _empty_str_to_none(cls, value: object) -> object:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @property
    def data_path(self) -> Path:
        if self.kronos_data_dir.is_absolute():
            return self.kronos_data_dir
        return PROJECT_ROOT / self.kronos_data_dir

    @property
    def db_path(self) -> Path:
        return self.data_path / "kronos.db"

    @property
    def uploads_dir(self) -> Path:
        return self.data_path / "uploads"

    @property
    def outputs_dir(self) -> Path:
        return self.data_path / "outputs"

    @property
    def temp_dir(self) -> Path:
        return self.data_path / "temp"

    @property
    def workflows_dir(self) -> Path:
        return PROJECT_ROOT / "workflows"

    def ensure_data_dirs(self) -> None:
        """Create local runtime directories if they do not exist."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def verify_comfyui_assets(self) -> dict[str, dict[str, str | bool]]:
        """Check that required external ComfyUI runtime and FLUX.1 Kontext files exist."""
        targets: dict[str, Path] = {
            "comfyui_root": self.comfyui_root,
            "comfyui_python": self.comfyui_python,
            "flux_kontext_unet": self.comfyui_models_root / "unet" / self.flux_kontext_unet,
            "flux_clip_l": self.comfyui_models_root / "text_encoders" / self.flux_clip_l,
            "flux_t5_encoder": self.comfyui_models_root / "text_encoders" / self.flux_t5_encoder,
            "flux_vae": self.comfyui_models_root / "vae" / self.flux_vae,
        }
        if self.comfyui_launch_script is not None:
            targets["comfyui_launch_script"] = self.comfyui_launch_script
        return {
            key: {"path": str(path), "exists": path.exists()}
            for key, path in targets.items()
        }

    def list_local_sdxl_checkpoints(self) -> list[str]:
        """Discover installed SDXL checkpoints across ComfyUI and external linked directories."""
        candidates: list[Path] = [
            self.comfyui_models_root / "checkpoints",
            self.comfyui_root / "models" / "checkpoints",
        ]
        if self.sdxl_extra_checkpoints_dir is not None:
            candidates.append(self.sdxl_extra_checkpoints_dir)
        found: set[str] = set()
        for folder in candidates:
            if not folder.exists():
                continue
            for item in folder.iterdir():
                if item.is_file() and item.suffix.lower() in (".safetensors", ".ckpt"):
                    found.add(item.name)

        ordered = sorted(found)
        if self.sdxl_default_checkpoint in ordered:
            ordered.remove(self.sdxl_default_checkpoint)
            ordered.insert(0, self.sdxl_default_checkpoint)
        return ordered

    def detect_local_detailer_models(self) -> dict[str, object]:
        """Inspect local ComfyUI custom_nodes and YOLO bbox folders for Face/Hand Detailer readiness."""
        custom_nodes_dir = self.comfyui_root / "custom_nodes"
        nodes_ready = (custom_nodes_dir / "ComfyUI-Impact-Pack").exists() and (
            custom_nodes_dir / "ComfyUI-Impact-Subpack"
        ).exists()

        bbox_dirs = [
            self.comfyui_models_root / "ultralytics" / "bbox",
            self.comfyui_root / "models" / "ultralytics" / "bbox",
        ]
        found_bbox: set[str] = set()
        for folder in bbox_dirs:
            if not folder.exists():
                continue
            for item in folder.iterdir():
                if item.is_file() and item.suffix.lower() in (".pt", ".pth", ".onnx"):
                    found_bbox.add(f"bbox/{item.name}")

        face_ready = nodes_ready and self.detailer_face_model in found_bbox
        hand_ready = nodes_ready and self.detailer_hand_model in found_bbox
        return {
            "available": face_ready,
            "nodes_installed": nodes_ready,
            "face_ready": face_ready,
            "hand_ready": hand_ready,
            "face_model": self.detailer_face_model,
            "hand_model": self.detailer_hand_model,
            "bbox_models": sorted(found_bbox),
        }

    def detect_local_video_assets(self) -> dict[str, object]:
        """Inspect local ComfyUI model directories for Wan 2.2 TI2V 5B video readiness."""
        unet_candidates = [
            self.comfyui_models_root / "diffusion_models" / self.wan_video_unet,
            self.comfyui_models_root / "unet" / self.wan_video_unet,
            self.comfyui_root / "models" / "diffusion_models" / self.wan_video_unet,
            self.comfyui_root / "models" / "unet" / self.wan_video_unet,
        ]
        encoder_candidates = [
            self.comfyui_models_root / "text_encoders" / self.wan_text_encoder,
            self.comfyui_models_root / "clip" / self.wan_text_encoder,
            self.comfyui_root / "models" / "text_encoders" / self.wan_text_encoder,
        ]
        vae_candidates = [
            self.comfyui_models_root / "vae" / self.wan_vae,
            self.comfyui_root / "models" / "vae" / self.wan_vae,
        ]

        unet_ok = any(p.exists() for p in unet_candidates)
        encoder_ok = any(p.exists() for p in encoder_candidates)
        vae_ok = any(p.exists() for p in vae_candidates)
        vhs_installed = (
            self.comfyui_root / "custom_nodes" / "ComfyUI-VideoHelperSuite"
        ).exists()
        gguf_installed = (self.comfyui_root / "custom_nodes" / "ComfyUI-GGUF").exists()

        missing: list[str] = []
        if not unet_ok:
            missing.append(self.wan_video_unet)
        if not encoder_ok:
            missing.append(self.wan_text_encoder)
        if not vae_ok:
            missing.append(self.wan_vae)

        return {
            "available": unet_ok and encoder_ok and vae_ok,
            "engine_id": "wan22_ti2v_5b",
            "unet_name": self.wan_video_unet,
            "text_encoder": self.wan_text_encoder,
            "vae_name": self.wan_vae,
            "vhs_installed": vhs_installed,
            "gguf_installed": gguf_installed,
            "missing_files": missing,
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
