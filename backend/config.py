"""Typed runtime configuration and environment verification for KRONOS STUDIO."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field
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
    lmstudio_base_url: str = "http://127.0.0.1:1235"
    lmstudio_context_length: int = Field(default=8192, ge=1024, le=16384)
    lmstudio_request_timeout_sec: int = 180
    lmstudio_default_model: str = "huihui-gemma-4-26b-a4b-it-qat-unquantized-abliterated"

    # Ollama
    ollama_base_url: str = "http://127.0.0.1:11434"
    ollama_request_timeout_sec: int = 180

    # ComfyUI runtime (external, never copied into project)
    comfyui_base_url: str = "http://127.0.0.1:8188"
    comfyui_root: Path = Path(r"C:\EstudioCineIA_Runtime\ComfyUI")
    comfyui_python: Path = Path(r"C:\EstudioCineIA_Runtime\venv\Scripts\python.exe")
    comfyui_launch_script: Path = Path(r"C:\EstudioCineIA_Runtime\launch_comfyui.ps1")
    comfyui_models_root: Path = Path(r"C:\EstudioCineIA_Runtime\modelos_activos")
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
    sdxl_default_checkpoint: str = "unrealvisionXLPhotoreal_cinematicEdition.safetensors"
    sdxl_extra_checkpoints_dir: Path = Path(r"F:\stable-diffusion-webui\models\Stable-diffusion")

    # Memory guardrails (RTX 4060 8 GB VRAM + 32 GB RAM)
    vram_min_free_mb_for_comfy: int = 5500
    ram_min_free_mb_for_comfy: int = 6000
    vram_release_poll_timeout_sec: int = 30

    # Defaults for new chat threads
    default_brain_provider: Literal["lmstudio", "ollama"] = "lmstudio"
    default_profile_id: str = "realism"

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
    def workflows_dir(self) -> Path:
        return PROJECT_ROOT / "workflows"

    def ensure_data_dirs(self) -> None:
        """Create local runtime directories if they do not exist."""
        self.data_path.mkdir(parents=True, exist_ok=True)
        self.uploads_dir.mkdir(parents=True, exist_ok=True)
        self.outputs_dir.mkdir(parents=True, exist_ok=True)

    def verify_comfyui_assets(self) -> dict[str, dict[str, str | bool]]:
        """Check that required external ComfyUI runtime and FLUX.1 Kontext files exist."""
        targets = {
            "comfyui_root": self.comfyui_root,
            "comfyui_python": self.comfyui_python,
            "comfyui_launch_script": self.comfyui_launch_script,
            "flux_kontext_unet": self.comfyui_models_root / "unet" / self.flux_kontext_unet,
            "flux_clip_l": self.comfyui_models_root / "text_encoders" / self.flux_clip_l,
            "flux_t5_encoder": self.comfyui_models_root / "text_encoders" / self.flux_t5_encoder,
            "flux_vae": self.comfyui_models_root / "vae" / self.flux_vae,
        }
        return {
            key: {"path": str(path), "exists": path.exists()}
            for key, path in targets.items()
        }

    def list_local_sdxl_checkpoints(self) -> list[str]:
        """Discover installed SDXL checkpoints across ComfyUI and external linked directories."""
        candidates = [
            self.comfyui_models_root / "checkpoints",
            self.comfyui_root / "models" / "checkpoints",
            self.sdxl_extra_checkpoints_dir,
        ]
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


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
