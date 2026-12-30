"""Typed runtime configuration and environment verification for KRONOS STUDIO."""

from __future__ import annotations

import os
from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, field_validator, model_validator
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
    ollama_default_model: str = "qwen3-vl:8b-instruct"
    ollama_context_length: int | None = Field(default=None, ge=1024, le=16384)

    # ComfyUI runtime (external installation, never copied into repository)
    comfyui_base_url: str = "http://127.0.0.1:8188"
    comfyui_root: Path = Path("ComfyUI")
    comfyui_python: Path = Path("python")
    comfyui_launch_script: Path | None = None
    comfyui_models_root: Path = Path("ComfyUI/models")
    comfyui_lowvram: bool = True
    comfyui_use_sage_attention: bool = True
    comfyui_reserve_vram_gb: float = 0.75
    comfyui_auto_start: bool = True
    comfyui_free_after_generation: bool = True
    comfyui_ram_recycle_threshold_mb: int = 23500

    # V1 primary image engine: FLUX.1 Kontext Dev (Q4_K_M GGUF) + optional fast LoRA
    flux_kontext_unet: str = "flux1-kontext-dev-Q4_K_M.gguf"
    flux_clip_l: str = "clip_l.safetensors"
    flux_t5_encoder: str = "t5-v1_1-xxl-encoder-Q5_K_M.gguf"
    flux_vae: str = "ae.safetensors"
    flux_turbo_lora: str = "flux1_turbo_alpha_lora.safetensors"

    # Secondary local SDXL checkpoint engine (referenced externally, never copied) + optional DMD2 LoRA
    sdxl_default_checkpoint: str = "sdxl_checkpoint.safetensors"
    sdxl_extra_checkpoints_dir: Path | None = None
    sdxl_fast_lora: str = "dmd2_sdxl_4step_lora_fp16.safetensors"

    # Next-gen fast photorealistic T2I engine: Z-Image-Turbo (6B S3-DiT GGUF + Qwen3-4B + ae.safetensors)
    z_image_turbo_unet: str = "z-image-turbo-Q5_K_M.gguf"
    z_image_text_encoder: str = "Qwen_3_4b-Q6_K.gguf"
    z_image_vae: str = "ae.safetensors"

    # Optional Impact Pack Face/Hand Detailer models (external ComfyUI runtime)
    detailer_face_model: str = "bbox/face_yolov8m.pt"
    detailer_hand_model: str = "bbox/hand_yolov8s.pt"

    # V2 video engines: Wan 2.2 TI2V 5B (compact) + Wan 2.2 A14B MoE Cine (4-step LightX2V)
    wan_video_unet: str = "Wan2.2-TI2V-5B-Q5_K_M.gguf"
    wan_text_encoder: str = "umt5-xxl-encoder-Q5_K_M.gguf"
    wan_vae: str = "wan2.2_vae.safetensors"
    wan_21_vae: str = "wan_2.1_vae.safetensors"
    wan_a14b_i2v_high: str = "wan2.2_i2v_high_noise_14B_Q4_K_S.gguf"
    wan_a14b_i2v_low: str = "wan2.2_i2v_low_noise_14B_Q4_K_S.gguf"
    wan_a14b_i2v_lora_high: str = "wan2.2_i2v_lightx2v_4steps_lora_v1_high_noise.safetensors"
    wan_a14b_i2v_lora_low: str = "wan2.2_i2v_lightx2v_4steps_lora_v1_low_noise.safetensors"
    wan_a14b_t2v_high: str = "wan2.2_t2v_high_noise_14B_Q4_K_S.gguf"
    wan_a14b_t2v_low: str = "wan2.2_t2v_low_noise_14B_Q4_K_S.gguf"
    wan_a14b_t2v_lora_high: str = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_high_noise.safetensors"
    wan_a14b_t2v_lora_low: str = "wan2.2_t2v_lightx2v_4steps_lora_v1.1_low_noise.safetensors"
    video_upscale_model: str = "2xNomosUni_span_multijpg_ldl.safetensors"
    lipsync_face_restorer: str = "GFPGANv1.4.pth"
    translation_models_subdir: str = "translation"
    translation_bridge_enabled: bool = True
    video_auto_upscale: bool = True
    music_model_dir: str = "musicgen_stereo_medium"
    kronos_kaggle: bool = False

    # Memory guardrails (tuned for 8 GB VRAM GPU + 16-32 GB RAM)
    vram_min_free_mb_for_comfy: int = 5500
    ram_min_free_mb_for_comfy: int = 6000
    vram_release_poll_timeout_sec: int = 30

    # Defaults for new chat threads
    default_brain_provider: Literal["lmstudio", "ollama"] = "lmstudio"
    default_profile_id: str = "realism"

    @model_validator(mode="after")
    def require_kaggle_launcher(self):
        if self.kronos_kaggle:
            if os.getenv("CUDA_VISIBLE_DEVICES") != "-1" or self.comfyui_base_url != "http://127.0.0.1:18188":
                raise ValueError("Usa scripts/kaggle/launch.py para aislar la GPU local y abrir el túnel.")
            self.comfyui_auto_start = False
            self.comfyui_use_sage_attention = False
            self.default_brain_provider = "ollama"
        return self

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

    @staticmethod
    def is_adult_sdxl_checkpoint(filename: str) -> bool:
        """Return True when a local SDXL checkpoint filename indicates an adult-specialized model."""
        low = (filename or "").lower()
        return any(
            tok in low
            for tok in (
                "lustify",
                "biglust",
                "nsfw",
                "adult",
                "erotic",
                "uncensored",
                "explicit",
                "sinfully",
                "xxx",
                "porn",
                "nude",
                "intimate",
            )
        )

    def select_sdxl_checkpoint(
        self,
        *,
        prefer_adult: bool = False,
        preferred_checkpoint: str = "",
    ) -> str:
        """Autonomously pick the best installed SDXL checkpoint for general vs adult requests.

        - Honors an explicit `preferred_checkpoint` when it exists on disk.
        - When `prefer_adult=True`, prioritizes any installed adult-specialized SDXL checkpoint,
          falling back cleanly to the default/available checkpoint if none is installed yet.
        - When `prefer_adult=False`, prefers general photoreal checkpoints (avoiding adult-only
          models for everyday photos/tutorials) and falls back to whatever is available if deleted.
        """
        available = self.list_local_sdxl_checkpoints()
        if not available:
            return preferred_checkpoint.strip() or self.sdxl_default_checkpoint
        pref = preferred_checkpoint.strip()
        if pref and pref in available:
            return pref

        adult_ckpts = [c for c in available if self.is_adult_sdxl_checkpoint(c)]
        general_ckpts = [c for c in available if not self.is_adult_sdxl_checkpoint(c)]

        if prefer_adult:
            if adult_ckpts:
                return adult_ckpts[0]
            return available[0]

        if self.sdxl_default_checkpoint in general_ckpts:
            return self.sdxl_default_checkpoint
        if general_ckpts:
            return general_ckpts[0]
        return available[0]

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

    def _has_model_file(self, subdirs: tuple[str, ...], filename: str) -> bool:
        for sub in subdirs:
            if (self.comfyui_models_root / sub / filename).exists():
                return True
            if (self.comfyui_root / "models" / sub / filename).exists():
                return True
        return False

    def detect_sage_attention(self) -> bool:
        """Check cleanly (<1ms) whether `sageattention` is installed in ComfyUI's Python venv."""
        py_path = self.comfyui_python
        if not py_path.exists():
            return False
        venv_root = py_path.parent.parent
        candidates = (
            venv_root / "Lib" / "site-packages" / "sageattention",
            venv_root / "lib" / "python3.12" / "site-packages" / "sageattention",
        )
        return any(p.exists() for p in candidates)

    def detect_local_fast_loras(self) -> dict[str, bool]:
        """Detect optional distilled fast LoRAs for FLUX.1 Kontext (8p) and SDXL DMD2 (6p)."""
        return {
            "flux_turbo_available": self._has_model_file(("loras",), self.flux_turbo_lora),
            "sdxl_dmd2_available": self._has_model_file(("loras",), self.sdxl_fast_lora),
        }

    def detect_local_z_image_assets(self) -> dict[str, object]:
        """Detect local Z-Image-Turbo 6B GGUF + Qwen3-4B text encoder + shared ae.safetensors VAE."""
        unet_ok = self._has_model_file(("diffusion_models", "unet"), self.z_image_turbo_unet)
        enc_ok = self._has_model_file(("text_encoders", "clip"), self.z_image_text_encoder)
        vae_ok = self._has_model_file(("vae",), self.z_image_vae)
        missing: list[str] = []
        if not unet_ok:
            missing.append(self.z_image_turbo_unet)
        if not enc_ok:
            missing.append(self.z_image_text_encoder)
        if not vae_ok:
            missing.append(self.z_image_vae)
        return {
            "available": unet_ok and enc_ok and vae_ok,
            "unet_name": self.z_image_turbo_unet,
            "text_encoder": self.z_image_text_encoder,
            "vae_name": self.z_image_vae,
            "missing_files": missing,
        }

    def detect_local_video_assets(self) -> dict[str, object]:
        """Inspect local ComfyUI model directories for Wan 2.2 5B and Wan 2.2 A14B Cine readiness."""
        unet_ok = self._has_model_file(("diffusion_models", "unet"), self.wan_video_unet)
        encoder_ok = self._has_model_file(("text_encoders", "clip"), self.wan_text_encoder)
        vae_ok = self._has_model_file(("vae",), self.wan_vae)
        wan21_vae_ok = self._has_model_file(("vae",), self.wan_21_vae)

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

        # Wan 2.2 A14B Cine (MoE High+Low + LightX2V 4-step LoRAs + Wan 2.1 VAE)
        a14b_i2v_missing: list[str] = []
        for subdirs, fname in (
            (("diffusion_models", "unet"), self.wan_a14b_i2v_high),
            (("diffusion_models", "unet"), self.wan_a14b_i2v_low),
            (("loras",), self.wan_a14b_i2v_lora_high),
            (("loras",), self.wan_a14b_i2v_lora_low),
            (("text_encoders", "clip"), self.wan_text_encoder),
            (("vae",), self.wan_21_vae),
        ):
            if not self._has_model_file(subdirs, fname):
                a14b_i2v_missing.append(fname)

        a14b_t2v_missing: list[str] = []
        for subdirs, fname in (
            (("diffusion_models", "unet"), self.wan_a14b_t2v_high),
            (("diffusion_models", "unet"), self.wan_a14b_t2v_low),
            (("loras",), self.wan_a14b_t2v_lora_high),
            (("loras",), self.wan_a14b_t2v_lora_low),
            (("text_encoders", "clip"), self.wan_text_encoder),
            (("vae",), self.wan_21_vae),
        ):
            if not self._has_model_file(subdirs, fname):
                a14b_t2v_missing.append(fname)

        a14b_i2v_ok = len(a14b_i2v_missing) == 0
        a14b_t2v_ok = len(a14b_t2v_missing) == 0

        return {
            "available": unet_ok and encoder_ok and vae_ok,
            "engine_id": "wan22_ti2v_5b",
            "unet_name": self.wan_video_unet,
            "text_encoder": self.wan_text_encoder,
            "vae_name": self.wan_vae,
            "wan_21_vae_available": wan21_vae_ok,
            "vhs_installed": vhs_installed,
            "gguf_installed": gguf_installed,
            "missing_files": missing,
            "a14b_available": a14b_i2v_ok or a14b_t2v_ok,
            "a14b_i2v_available": a14b_i2v_ok,
            "a14b_t2v_available": a14b_t2v_ok,
            "a14b_missing_i2v": a14b_i2v_missing,
            "a14b_missing_t2v": a14b_t2v_missing,
            "sage_attention_available": self.detect_sage_attention(),
        }


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return cached runtime settings instance."""
    return Settings()
