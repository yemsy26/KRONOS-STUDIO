"""Deterministic ComfyUI API workflow builder for FLUX.1 Kontext Dev and SDXL (Standard & Hi-Res)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.core.profiles import (
    VIDEO_I2V_CFG,
    VIDEO_I2V_SHIFT,
    snap_video_dimension,
    snap_video_frames,
)
from backend.llm.agent_guard import build_detailer_region_prompts
from backend.llm.base import DetailerMode, PromptPlan


class WorkflowValidationError(ValueError):
    """Raised when a ComfyUI workflow template or parameterized graph is invalid."""


class FluxKontextWorkflowBuilder:
    """Loads explicit JSON templates from `workflows/image/` and injects validated parameters."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._t2i_path = self.settings.workflows_dir / "image" / "flux_kontext_t2i.json"
        self._edit_path = self.settings.workflows_dir / "image" / "flux_kontext_edit.json"
        self._sdxl_t2i_path = self.settings.workflows_dir / "image" / "sdxl_t2i.json"
        self._sdxl_hires_path = self.settings.workflows_dir / "image" / "sdxl_t2i_hires.json"
        self._sdxl_edit_path = self.settings.workflows_dir / "image" / "sdxl_img2img.json"
        self._sdxl_inpaint_path = self.settings.workflows_dir / "image" / "sdxl_inpaint_masked.json"
        self._z_image_t2i_path = self.settings.workflows_dir / "image" / "z_image_turbo_t2i.json"
        self._wan22_t2v_path = self.settings.workflows_dir / "video" / "wan22_ti2v_5b_t2v.json"
        self._wan22_i2v_path = self.settings.workflows_dir / "video" / "wan22_ti2v_5b_i2v.json"

    def _load_template(self, path: Path) -> dict[str, Any]:
        if not path.exists():
            raise WorkflowValidationError(f"Workflow template not found: {path}")
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise WorkflowValidationError(f"Invalid JSON in workflow template {path}: {exc}") from exc
        if not isinstance(raw, dict) or not raw:
            raise WorkflowValidationError(f"Workflow template {path} must be a non-empty JSON object.")
        return copy.deepcopy(raw)

    def build_t2i(
        self,
        *,
        plan: PromptPlan,
        filename_prefix: str = "kronos_t2i",
        enable_detailer: bool = True,
    ) -> dict[str, Any]:
        """Build a deterministic FLUX.1 Kontext Dev Text-to-Image graph with ModelSamplingFlux."""
        wf = self._load_template(self._t2i_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
        if plan.params.use_fast_lora:
            wf["30"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": self.settings.flux_turbo_lora,
                    "strength_model": 1.0,
                },
                "_meta": {"title": "FLUX.1 Turbo Alpha LoRA (8 pasos)"},
            }
            wf["11"]["inputs"]["model"] = ["30", 0]
        wf["11"]["inputs"]["width"] = int(plan.params.width)
        wf["11"]["inputs"]["height"] = int(plan.params.height)

        wf["2"]["inputs"]["clip_name1"] = self.settings.flux_clip_l
        wf["2"]["inputs"]["clip_name2"] = self.settings.flux_t5_encoder
        wf["2"]["inputs"]["type"] = "flux"
        wf["3"]["inputs"]["vae_name"] = self.settings.flux_vae

        wf["4"]["inputs"]["text"] = plan.positive_prompt
        wf["6"]["inputs"]["guidance"] = float(plan.params.guidance)

        wf["7"]["inputs"]["width"] = int(plan.params.width)
        wf["7"]["inputs"]["height"] = int(plan.params.height)
        wf["7"]["inputs"]["batch_size"] = 1

        wf["8"]["inputs"]["seed"] = int(plan.params.seed)
        wf["8"]["inputs"]["steps"] = int(plan.params.steps)
        wf["8"]["inputs"]["cfg"] = 1.0
        wf["8"]["inputs"]["sampler_name"] = plan.params.sampler_name
        wf["8"]["inputs"]["scheduler"] = plan.params.scheduler
        wf["8"]["inputs"]["denoise"] = 1.0

        wf["10"]["inputs"]["filename_prefix"] = filename_prefix

        required = {
            "UnetLoaderGGUF",
            "ModelSamplingFlux",
            "DualCLIPLoaderGGUF",
            "FluxGuidance",
            "KSampler",
            "SaveImage",
        }
        if plan.params.use_fast_lora:
            required.add("LoraLoaderModelOnly")
        if enable_detailer and plan.params.detailer_mode != "off":
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="flux",
                image_ref=["9", 0],
                model_ref=["11", 0],
                clip_ref=["2", 0],
                vae_ref=["3", 0],
                positive_ref=["6", 0],
                negative_ref=["5", 0],
                save_node_id="10",
                detailer_mode=plan.params.detailer_mode,
            )
            required.update({"UltralyticsDetectorProvider", "FaceDetailer"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def build_edit(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        filename_prefix: str = "kronos_edit",
        enable_detailer: bool = True,
    ) -> dict[str, Any]:
        """Build a deterministic FLUX.1 Kontext Dev Edit graph with ReferenceLatent & ModelSamplingFlux."""
        if not comfy_input_image.strip():
            raise WorkflowValidationError("`comfy_input_image` is required for edit workflow.")

        wf = self._load_template(self._edit_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
        if plan.params.use_fast_lora:
            wf["30"] = {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": self.settings.flux_turbo_lora,
                    "strength_model": 1.0,
                },
                "_meta": {"title": "FLUX.1 Turbo Alpha LoRA (8 pasos)"},
            }
            wf["14"]["inputs"]["model"] = ["30", 0]
        wf["14"]["inputs"]["width"] = int(plan.params.width)
        wf["14"]["inputs"]["height"] = int(plan.params.height)

        wf["2"]["inputs"]["clip_name1"] = self.settings.flux_clip_l
        wf["2"]["inputs"]["clip_name2"] = self.settings.flux_t5_encoder
        wf["2"]["inputs"]["type"] = "flux"
        wf["3"]["inputs"]["vae_name"] = self.settings.flux_vae

        wf["4"]["inputs"]["image"] = comfy_input_image
        wf["7"]["inputs"]["text"] = plan.positive_prompt
        wf["10"]["inputs"]["guidance"] = float(plan.params.guidance)

        wf["11"]["inputs"]["seed"] = int(plan.params.seed)
        wf["11"]["inputs"]["steps"] = int(plan.params.steps)
        wf["11"]["inputs"]["cfg"] = 1.0
        wf["11"]["inputs"]["sampler_name"] = plan.params.sampler_name
        wf["11"]["inputs"]["scheduler"] = plan.params.scheduler
        wf["11"]["inputs"]["denoise"] = 1.0

        wf["13"]["inputs"]["filename_prefix"] = filename_prefix

        required = {
            "UnetLoaderGGUF",
            "ModelSamplingFlux",
            "DualCLIPLoaderGGUF",
            "LoadImage",
            "FluxKontextImageScale",
            "ReferenceLatent",
            "FluxGuidance",
            "KSampler",
            "SaveImage",
        }
        if plan.params.use_fast_lora:
            required.add("LoraLoaderModelOnly")
        if enable_detailer and plan.params.detailer_mode != "off":
            # Use clean non-ReferenceLatent FluxGuidance for local crop detailing
            wf["19"] = {
                "class_type": "FluxGuidance",
                "inputs": {
                    "conditioning": ["7", 0],
                    "guidance": 3.0,
                },
                "_meta": {"title": "FLUX Guidance (Detailer Crop)"},
            }
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="flux",
                image_ref=["12", 0],
                model_ref=["14", 0],
                clip_ref=["2", 0],
                vae_ref=["3", 0],
                positive_ref=["19", 0],
                negative_ref=["8", 0],
                save_node_id="13",
                detailer_mode=plan.params.detailer_mode,
            )
            required.update({"UltralyticsDetectorProvider", "FaceDetailer"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def build_sdxl_t2i(
        self,
        *,
        plan: PromptPlan,
        checkpoint_name: str | None = None,
        filename_prefix: str = "kronos_sdxl_t2i",
        enable_detailer: bool = True,
        use_sage_fp8: bool = False,
        use_fp16_accumulation: bool = False,
    ) -> dict[str, Any]:
        """Build a deterministic SDXL T2I graph (optional PAG, Hi-Res Polish, and Face/Hand Detailer)."""
        ckpt = (checkpoint_name or plan.checkpoint_name or self.settings.sdxl_default_checkpoint).strip()
        if not ckpt:
            raise WorkflowValidationError("`checkpoint_name` is required for SDXL T2I workflow.")

        char_lora = (plan.params.character_lora_name or "").strip()
        char_lora_strength = max(0.0, min(1.5, float(plan.params.character_lora_strength or 0.85)))

        if plan.params.hires_polish:
            wf = self._load_template(self._sdxl_hires_path)
            wf["1"]["inputs"]["ckpt_name"] = ckpt
            h_model_ref: list[Any] = ["1", 0]
            h_clip_ref: list[Any] = ["1", 1]
            if char_lora:
                wf["35"] = {
                    "class_type": "LoraLoader",
                    "inputs": {
                        "model": h_model_ref,
                        "clip": h_clip_ref,
                        "lora_name": char_lora,
                        "strength_model": char_lora_strength,
                        "strength_clip": char_lora_strength,
                    },
                    "_meta": {"title": "Character Identity LoRA"},
                }
                h_model_ref = ["35", 0]
                h_clip_ref = ["35", 1]
                wf["2"]["inputs"]["clip"] = h_clip_ref
                wf["3"]["inputs"]["clip"] = h_clip_ref
                wf["8"]["inputs"]["model"] = h_model_ref
            pag_scale = max(1.0, float(plan.params.pag_scale or 2.5))
            wf["8"]["inputs"]["scale"] = pag_scale
            wf["2"]["inputs"]["text"] = plan.positive_prompt
            wf["3"]["inputs"]["text"] = plan.negative_prompt

            wf["4"]["inputs"]["width"] = int(plan.params.width)
            wf["4"]["inputs"]["height"] = int(plan.params.height)
            wf["4"]["inputs"]["batch_size"] = 1

            wf["5"]["inputs"]["seed"] = int(plan.params.seed)
            wf["5"]["inputs"]["steps"] = int(plan.params.steps)
            wf["5"]["inputs"]["cfg"] = float(plan.params.guidance)
            wf["5"]["inputs"]["sampler_name"] = plan.params.sampler_name
            wf["5"]["inputs"]["scheduler"] = plan.params.scheduler
            wf["5"]["inputs"]["denoise"] = 1.0

            wf["9"]["inputs"]["scale_by"] = 1.25
            wf["11"]["inputs"]["seed"] = int(plan.params.seed) + 1
            wf["11"]["inputs"]["steps"] = 10
            wf["11"]["inputs"]["cfg"] = round(max(4.0, float(plan.params.guidance) - 0.5), 2)
            wf["11"]["inputs"]["sampler_name"] = plan.params.sampler_name
            wf["11"]["inputs"]["scheduler"] = plan.params.scheduler
            wf["11"]["inputs"]["denoise"] = 0.35

            wf["7"]["inputs"]["filename_prefix"] = filename_prefix
            required = {
                "CheckpointLoaderSimple",
                "PerturbedAttentionGuidance",
                "CLIPTextEncode",
                "EmptyLatentImage",
                "ImageScaleBy",
                "VAEEncode",
                "KSampler",
                "VAEDecode",
                "SaveImage",
            }
            if char_lora:
                required.add("LoraLoader")
            if enable_detailer and plan.params.detailer_mode != "off":
                self._splice_detailer(
                    wf=wf,
                    plan=plan,
                    engine="sdxl",
                    image_ref=["12", 0],
                    model_ref=h_model_ref,
                    clip_ref=h_clip_ref,
                    vae_ref=["1", 2],
                    positive_ref=["2", 0],
                    negative_ref=["3", 0],
                    save_node_id="7",
                    detailer_mode=plan.params.detailer_mode,
                )
                required.update({"UltralyticsDetectorProvider", "FaceDetailer"})
            self.validate_graph(wf, required_classes=required)
            return wf

        wf = self._load_template(self._sdxl_t2i_path)
        wf["1"]["inputs"]["ckpt_name"] = ckpt
        model_ref: list[Any] = ["1", 0]
        clip_ref: list[Any] = ["1", 1]
        if char_lora:
            wf["35"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": model_ref,
                    "clip": clip_ref,
                    "lora_name": char_lora,
                    "strength_model": char_lora_strength,
                    "strength_clip": char_lora_strength,
                },
                "_meta": {"title": "Character Identity LoRA"},
            }
            model_ref = ["35", 0]
            clip_ref = ["35", 1]
            wf["2"]["inputs"]["clip"] = clip_ref
            wf["3"]["inputs"]["clip"] = clip_ref
            wf["5"]["inputs"]["model"] = model_ref
        if plan.params.use_fast_lora:
            wf["30"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": model_ref,
                    "clip": clip_ref,
                    "lora_name": self.settings.sdxl_fast_lora,
                    "strength_model": 1.0,
                    "strength_clip": 1.0,
                },
                "_meta": {"title": "SDXL DMD2 Fast LoRA (6 pasos)"},
            }
            model_ref = ["30", 0]
            clip_ref = ["30", 1]
            wf["2"]["inputs"]["clip"] = clip_ref
            wf["3"]["inputs"]["clip"] = clip_ref
            wf["5"]["inputs"]["model"] = model_ref

        wf["2"]["inputs"]["text"] = plan.positive_prompt
        wf["3"]["inputs"]["text"] = plan.negative_prompt

        wf["4"]["inputs"]["width"] = int(plan.params.width)
        wf["4"]["inputs"]["height"] = int(plan.params.height)
        wf["4"]["inputs"]["batch_size"] = 1

        # Safe non-GGUF SDXL GPU accelerations (Ada Lovelace FP8 SageAttention + FP16 matmul accum)
        accel_required: set[str] = set()
        if use_fp16_accumulation:
            wf["31"] = {
                "class_type": "ModelPatchTorchSettings",
                "inputs": {"model": model_ref, "enable_fp16_accumulation": True},
                "_meta": {"title": "SDXL FP16 Tensor-Core Accumulation"},
            }
            model_ref = ["31", 0]
            wf["5"]["inputs"]["model"] = model_ref
            accel_required.add("ModelPatchTorchSettings")
        if use_sage_fp8:
            wf["32"] = {
                "class_type": "PathchSageAttentionKJ",
                "inputs": {
                    "model": model_ref,
                    "sage_attention": "sageattn_qk_int8_pv_fp8_cuda++",
                    "allow_compile": False,
                },
                "_meta": {"title": "SDXL SageAttention FP8++ (Ada sm_89)"},
            }
            model_ref = ["32", 0]
            wf["5"]["inputs"]["model"] = model_ref
            accel_required.add("PathchSageAttentionKJ")

        # Splice native PAG node only when pag_scale > 0 so 'fast' has zero extra UNet passes
        if float(plan.params.pag_scale) > 0:
            wf["8"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {
                    "model": model_ref,
                    "scale": float(plan.params.pag_scale),
                },
                "_meta": {"title": "Perturbed Attention Guidance (PAG)"},
            }
            wf["5"]["inputs"]["model"] = ["8", 0]

        wf["5"]["inputs"]["seed"] = int(plan.params.seed)
        wf["5"]["inputs"]["steps"] = int(plan.params.steps)
        wf["5"]["inputs"]["cfg"] = float(plan.params.guidance)
        wf["5"]["inputs"]["sampler_name"] = plan.params.sampler_name
        wf["5"]["inputs"]["scheduler"] = plan.params.scheduler
        wf["5"]["inputs"]["denoise"] = 1.0

        wf["7"]["inputs"]["filename_prefix"] = filename_prefix

        required = {
            "CheckpointLoaderSimple",
            "CLIPTextEncode",
            "EmptyLatentImage",
            "KSampler",
            "VAEDecode",
            "SaveImage",
            *accel_required,
        }
        if plan.params.use_fast_lora or char_lora:
            required.add("LoraLoader")
        if float(plan.params.pag_scale) > 0:
            required.add("PerturbedAttentionGuidance")
        if enable_detailer and plan.params.detailer_mode != "off":
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="sdxl",
                image_ref=["6", 0],
                model_ref=model_ref,
                clip_ref=clip_ref,
                vae_ref=["1", 2],
                positive_ref=["2", 0],
                negative_ref=["3", 0],
                save_node_id="7",
                detailer_mode=plan.params.detailer_mode,
            )
            required.update({"UltralyticsDetectorProvider", "FaceDetailer"})
        self.validate_graph(wf, required_classes=required)
        return wf

    def build_sdxl_img2img(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        checkpoint_name: str | None = None,
        filename_prefix: str = "kronos_sdxl_edit",
        enable_detailer: bool = True,
    ) -> dict[str, Any]:
        """Build a deterministic SDXL Img2Img or surgical enhance_fix Detailer graph."""
        if not comfy_input_image.strip():
            raise WorkflowValidationError("`comfy_input_image` is required for SDXL Img2Img workflow.")
        ckpt = (checkpoint_name or plan.checkpoint_name or self.settings.sdxl_default_checkpoint).strip()
        if not ckpt:
            raise WorkflowValidationError("`checkpoint_name` is required for SDXL Img2Img workflow.")

        wf = self._load_template(self._sdxl_edit_path)
        wf["1"]["inputs"]["ckpt_name"] = ckpt
        wf["2"]["inputs"]["image"] = comfy_input_image
        wf["5"]["inputs"]["text"] = plan.positive_prompt
        wf["6"]["inputs"]["text"] = plan.negative_prompt
        wf["9"]["inputs"]["filename_prefix"] = filename_prefix

        # Surgical enhance_fix mode: refine ONLY detected faces/hands directly over LoadImage
        # so 100% of background, clothing, lighting, and pose remain untouched.
        # IMPORTANT: Do NOT bypass global KSampler when repairing feet/toes or higher-denoise
        # body anatomy (>= 0.50), because YOLO face/hand detectors do NOT detect feet.
        prompt_blob = f"{plan.positive_prompt} {plan.negative_prompt} {plan.edit_instruction}".lower()
        targets_non_face_hand_anatomy = (
            float(plan.params.denoise) >= 0.50
            or any(
                cue in prompt_blob
                for cue in ("five toes", "foot anatomy", "deformed foot", "extra toes", "malformed feet")
            )
        )
        if (
            enable_detailer
            and plan.profile_id == "enhance_fix"
            and plan.params.detailer_mode in ("face", "face_hands")
            and not targets_non_face_hand_anatomy
        ):
            for unused_id in ("3", "4", "7", "8"):
                wf.pop(unused_id, None)
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="sdxl",
                image_ref=["2", 0],
                model_ref=["1", 0],
                clip_ref=["1", 1],
                vae_ref=["1", 2],
                positive_ref=["5", 0],
                negative_ref=["6", 0],
                save_node_id="9",
                detailer_mode=plan.params.detailer_mode,
            )
            self.validate_graph(
                wf,
                required_classes={
                    "CheckpointLoaderSimple",
                    "LoadImage",
                    "CLIPTextEncode",
                    "UltralyticsDetectorProvider",
                    "FaceDetailer",
                    "SaveImage",
                },
            )
            return wf

        model_ref_edit: list[Any] = ["1", 0]
        clip_ref_edit: list[Any] = ["1", 1]
        if plan.params.use_fast_lora:
            wf["30"] = {
                "class_type": "LoraLoader",
                "inputs": {
                    "model": ["1", 0],
                    "clip": ["1", 1],
                    "lora_name": self.settings.sdxl_fast_lora,
                    "strength_model": 1.0,
                    "strength_clip": 1.0,
                },
                "_meta": {"title": "SDXL DMD2 Fast LoRA (6 pasos)"},
            }
            model_ref_edit = ["30", 0]
            clip_ref_edit = ["30", 1]
            wf["5"]["inputs"]["clip"] = clip_ref_edit
            wf["6"]["inputs"]["clip"] = clip_ref_edit
            wf["7"]["inputs"]["model"] = model_ref_edit

        if float(plan.params.pag_scale) > 0:
            wf["10"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {
                    "model": model_ref_edit,
                    "scale": float(plan.params.pag_scale),
                },
                "_meta": {"title": "Perturbed Attention Guidance (PAG)"},
            }
            wf["7"]["inputs"]["model"] = ["10", 0]

        wf["7"]["inputs"]["seed"] = int(plan.params.seed)
        wf["7"]["inputs"]["steps"] = int(plan.params.steps)
        wf["7"]["inputs"]["cfg"] = float(plan.params.guidance)
        wf["7"]["inputs"]["sampler_name"] = plan.params.sampler_name
        wf["7"]["inputs"]["scheduler"] = plan.params.scheduler
        wf["7"]["inputs"]["denoise"] = float(plan.params.denoise)

        required = {
            "CheckpointLoaderSimple",
            "LoadImage",
            "ImageScaleToTotalPixels",
            "VAEEncode",
            "CLIPTextEncode",
            "KSampler",
            "VAEDecode",
            "SaveImage",
        }
        if plan.params.use_fast_lora:
            required.add("LoraLoader")
        if enable_detailer and plan.params.detailer_mode != "off":
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="sdxl",
                image_ref=["8", 0],
                model_ref=model_ref_edit,
                clip_ref=clip_ref_edit,
                vae_ref=["1", 2],
                positive_ref=["5", 0],
                negative_ref=["6", 0],
                save_node_id="9",
                detailer_mode=plan.params.detailer_mode,
            )
            required.update({"UltralyticsDetectorProvider", "FaceDetailer"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def build_sdxl_inpaint_masked(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        comfy_mask_image: str,
        checkpoint_name: str | None = None,
        filename_prefix: str = "kronos_sdxl_inpaint",
        enable_detailer: bool = True,
    ) -> dict[str, Any]:
        """Build a surgical masked SDXL inpainting graph (DifferentialDiffusion + Crop/Uncrop).

        Only pixels inside `comfy_mask_image` (white) are re-sampled at 1024px crop resolution;
        100% of unmasked pixels (face, body, background) remain pixel-identical to the original.
        """
        if not comfy_input_image.strip():
            raise WorkflowValidationError("`comfy_input_image` is required for masked inpaint workflow.")
        if not comfy_mask_image.strip():
            raise WorkflowValidationError("`comfy_mask_image` is required for masked inpaint workflow.")
        ckpt = (checkpoint_name or plan.checkpoint_name or self.settings.sdxl_default_checkpoint).strip()
        if not ckpt:
            raise WorkflowValidationError("`checkpoint_name` is required for masked inpaint workflow.")

        wf = self._load_template(self._sdxl_inpaint_path)
        wf["1"]["inputs"]["ckpt_name"] = ckpt
        wf["2"]["inputs"]["image"] = comfy_input_image
        wf["3"]["inputs"]["image"] = comfy_mask_image
        wf["7"]["inputs"]["text"] = plan.positive_prompt
        wf["8"]["inputs"]["text"] = plan.negative_prompt

        if float(plan.params.pag_scale) > 0:
            wf["15"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {
                    "model": ["1", 0],
                    "scale": float(plan.params.pag_scale),
                },
                "_meta": {"title": "Perturbed Attention Guidance (PAG)"},
            }
            wf["6"]["inputs"]["model"] = ["15", 0]

        wf["10"]["inputs"]["seed"] = int(plan.params.seed)
        wf["10"]["inputs"]["steps"] = int(plan.params.steps)
        wf["10"]["inputs"]["cfg"] = float(plan.params.guidance)
        wf["10"]["inputs"]["sampler_name"] = plan.params.sampler_name
        wf["10"]["inputs"]["scheduler"] = plan.params.scheduler
        wf["10"]["inputs"]["denoise"] = float(plan.params.denoise)
        wf["13"]["inputs"]["filename_prefix"] = filename_prefix

        required = {
            "CheckpointLoaderSimple",
            "LoadImage",
            "LoadImageMask",
            "GrowMaskWithBlur",
            "ImageCropByMaskAndResize",
            "DifferentialDiffusion",
            "CLIPTextEncode",
            "InpaintModelConditioning",
            "KSampler",
            "VAEDecode",
            "ImageUncropByMask",
            "SaveImage",
        }
        if enable_detailer and plan.params.detailer_mode != "off":
            self._splice_detailer(
                wf=wf,
                plan=plan,
                engine="sdxl",
                image_ref=["12", 0],
                model_ref=["1", 0],
                clip_ref=["1", 1],
                vae_ref=["1", 2],
                positive_ref=["7", 0],
                negative_ref=["8", 0],
                save_node_id="13",
                detailer_mode=plan.params.detailer_mode,
            )
            required.update({"UltralyticsDetectorProvider", "FaceDetailer"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def build_z_image_t2i(
        self,
        *,
        plan: PromptPlan,
        filename_prefix: str = "kronos_zimage",
        use_sage_fp8: bool = False,
    ) -> dict[str, Any]:
        """Build a deterministic Z-Image-Turbo 6B GGUF + Qwen3-4B (lumina2) + ae.safetensors graph."""
        wf = self._load_template(self._z_image_t2i_path)
        wf["1"]["inputs"]["unet_name"] = self.settings.z_image_turbo_unet
        wf["2"]["inputs"]["shift"] = float(plan.params.shift if plan.params.shift is not None else 3.0)
        wf["3"]["inputs"]["clip_name"] = self.settings.z_image_text_encoder
        wf["3"]["inputs"]["type"] = "lumina2"
        wf["4"]["inputs"]["vae_name"] = self.settings.z_image_vae
        wf["5"]["inputs"]["text"] = plan.positive_prompt
        wf["7"]["inputs"]["width"] = int(plan.params.width)
        wf["7"]["inputs"]["height"] = int(plan.params.height)
        wf["7"]["inputs"]["batch_size"] = 1
        wf["8"]["inputs"]["seed"] = int(plan.params.seed)
        wf["8"]["inputs"]["steps"] = int(plan.params.steps)
        wf["8"]["inputs"]["cfg"] = float(plan.params.guidance)
        wf["8"]["inputs"]["sampler_name"] = plan.params.sampler_name or "res_multistep"
        wf["8"]["inputs"]["scheduler"] = plan.params.scheduler or "simple"
        wf["8"]["inputs"]["denoise"] = 1.0
        wf["10"]["inputs"]["filename_prefix"] = filename_prefix

        required = {
            "UnetLoaderGGUF",
            "ModelSamplingAuraFlow",
            "CLIPLoaderGGUF",
            "VAELoader",
            "CLIPTextEncode",
            "ConditioningZeroOut",
            "EmptySD3LatentImage",
            "KSampler",
            "VAEDecode",
            "SaveImage",
        }
        if use_sage_fp8:
            wf["30"] = {
                "class_type": "PathchSageAttentionKJ",
                "inputs": {
                    "model": ["2", 0],
                    "sage_attention": "sageattn_qk_int8_pv_fp8_cuda++",
                    "allow_compile": False,
                },
                "_meta": {"title": "Z-Image SageAttention FP8++ (Ada sm_89)"},
            }
            wf["8"]["inputs"]["model"] = ["30", 0]
            required.add("PathchSageAttentionKJ")
        self.validate_graph(wf, required_classes=required)
        return wf

    def build_wan22_video(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str | None = None,
        filename_prefix: str = "kronos_wan22",
        use_vhs: bool = True,
    ) -> dict[str, Any]:
        """Build a deterministic Wan 2.2 TI2V 5B (T2V or I2V) graph for 8 GB VRAM.

        Enforces `Wan22ImageToVideoLatent` requirements: width/height multiples of 32,
        `length` in `4n + 1` form, `ModelSamplingSD3(shift=8.0)`, `VAEDecodeTiled`, and
        `VHS_VideoCombine` H.264 MP4 output (with native `CreateVideo`+`SaveVideo` fallback).
        """
        is_i2v = bool(comfy_input_image and comfy_input_image.strip())
        template_path = self._wan22_i2v_path if is_i2v else self._wan22_t2v_path
        wf = self._load_template(template_path)

        width = snap_video_dimension(int(plan.params.width))
        height = snap_video_dimension(int(plan.params.height))
        frames = snap_video_frames(int(plan.params.frames or 49))
        fps = max(8, min(60, int(plan.params.fps or 24)))
        default_shift = VIDEO_I2V_SHIFT if is_i2v else 8.0
        shift = round(float(plan.params.shift if plan.params.shift is not None else default_shift), 2)
        cfg_val = float(plan.params.guidance) if plan.params.guidance else (VIDEO_I2V_CFG if is_i2v else 5.0)

        wf["1"]["inputs"]["unet_name"] = self.settings.wan_video_unet
        wf["2"]["inputs"]["shift"] = shift
        wf["3"]["inputs"]["clip_name"] = self.settings.wan_text_encoder
        wf["3"]["inputs"]["type"] = "wan"
        wf["4"]["inputs"]["vae_name"] = self.settings.wan_vae

        wf["5"]["inputs"]["text"] = plan.positive_prompt
        wf["6"]["inputs"]["text"] = plan.negative_prompt

        wf["7"]["inputs"]["width"] = width
        wf["7"]["inputs"]["height"] = height
        wf["7"]["inputs"]["length"] = frames
        wf["7"]["inputs"]["batch_size"] = 1

        if is_i2v:
            assert comfy_input_image is not None
            wf["11"]["inputs"]["image"] = comfy_input_image
            wf["7"]["inputs"]["start_image"] = ["11", 0]
        else:
            wf.pop("11", None)
            wf["7"]["inputs"].pop("start_image", None)

        wf["8"]["inputs"]["seed"] = int(plan.params.seed)
        wf["8"]["inputs"]["steps"] = int(plan.params.steps)
        wf["8"]["inputs"]["cfg"] = cfg_val
        wf["8"]["inputs"]["sampler_name"] = plan.params.sampler_name or "uni_pc"
        wf["8"]["inputs"]["scheduler"] = plan.params.scheduler or "simple"
        wf["8"]["inputs"]["denoise"] = 1.0

        required = {
            "UnetLoaderGGUF",
            "ModelSamplingSD3",
            "CLIPLoaderGGUF",
            "VAELoader",
            "CLIPTextEncode",
            "Wan22ImageToVideoLatent",
            "KSampler",
            "VAEDecodeTiled",
        }
        if is_i2v:
            required.add("LoadImage")

        if use_vhs:
            wf["10"]["inputs"]["frame_rate"] = float(fps)
            wf["10"]["inputs"]["filename_prefix"] = filename_prefix
            required.add("VHS_VideoCombine")
        else:
            # Native ComfyUI fallback if ComfyUI-VideoHelperSuite is not installed
            wf["10"] = {
                "class_type": "CreateVideo",
                "inputs": {
                    "images": ["9", 0],
                    "fps": float(fps),
                },
                "_meta": {"title": "Create Video (Native ComfyUI)"},
            }
            wf["12"] = {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["10", 0],
                    "filename_prefix": filename_prefix,
                    "format": "mp4",
                    "codec": "h264",
                },
                "_meta": {"title": "Save MP4 Video (Native ComfyUI)"},
            }
            required.update({"CreateVideo", "SaveVideo"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def build_wan22_a14b_video(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str | None = None,
        filename_prefix: str = "kronos_wan22_a14b",
        use_vhs: bool = True,
        use_rife: bool = False,
        rife_multiplier: int = 2,
        rife_ckpt: str = "rife49.pth",
        use_sage_fp8: bool = False,
        use_easy_cache: bool = False,
    ) -> dict[str, Any]:
        """Build official dual-expert Wan 2.2 A14B MoE + LightX2V graph for 8 GB VRAM + 32 GB RAM.

        Wires High-Noise + Low-Noise GGUF experts with matched LightX2V LoRAs (asymmetric 0.85 High /
        1.0 Low strength at >=6 steps for more organic body physics), `ModelSamplingSD3(5.0)`,
        16-ch `wan_2.1_vae.safetensors`, `WanImageToVideo` (I2V) or `EmptyHunyuanLatentVideo` (T2V),
        split `KSamplerAdvanced` passes (`cfg=1.0`, `euler/simple`), `VAEDecodeTiled`, optional
        `RIFE VFI` 2x frame interpolation (`16 -> 32 fps`), and `VHS_VideoCombine`.
        """
        is_i2v = bool(comfy_input_image and comfy_input_image.strip())
        width = snap_video_dimension(int(plan.params.width))
        height = snap_video_dimension(int(plan.params.height))
        frames = snap_video_frames(int(plan.params.frames or 49))
        fps = max(8, min(60, int(plan.params.fps or 16)))
        total_steps = max(4, int(plan.params.steps or 4))
        split_step = max(2, total_steps // 2)
        shift = round(float(plan.params.shift if plan.params.shift is not None else 5.0), 2)
        cfg_val = round(float(plan.params.guidance if plan.params.guidance is not None else 1.0), 2)
        sampler_name = plan.params.sampler_name or "euler"
        scheduler = plan.params.scheduler or "simple"
        seed = int(plan.params.seed)
        # LightX2V is CFG-distilled at strength=1.0 for cfg=1.0; softening it at cfg=1.0 leaves
        # under-guided noise/blotches on frame 0 and softens micro-detail across the whole clip.
        high_lora_strength = 0.85 if (total_steps >= 6 and cfg_val > 1.2) else 1.0

        high_unet = self.settings.wan_a14b_i2v_high if is_i2v else self.settings.wan_a14b_t2v_high
        low_unet = self.settings.wan_a14b_i2v_low if is_i2v else self.settings.wan_a14b_t2v_low
        high_lora = (
            self.settings.wan_a14b_i2v_lora_high if is_i2v else self.settings.wan_a14b_t2v_lora_high
        )
        low_lora = (
            self.settings.wan_a14b_i2v_lora_low if is_i2v else self.settings.wan_a14b_t2v_lora_low
        )

        wf: dict[str, Any] = {
            "1": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": high_unet},
                "_meta": {"title": "Wan 2.2 A14B High-Noise Expert (GGUF)"},
            },
            "2": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {
                    "model": ["1", 0],
                    "lora_name": high_lora,
                    "strength_model": high_lora_strength,
                },
                "_meta": {"title": "LightX2V 4-Step LoRA (High-Noise)"},
            },
            "3": {
                "class_type": "ModelSamplingSD3",
                "inputs": {"model": ["2", 0], "shift": shift},
                "_meta": {"title": "Wan 2.2 A14B Shift (High-Noise)"},
            },
            "4": {
                "class_type": "UnetLoaderGGUF",
                "inputs": {"unet_name": low_unet},
                "_meta": {"title": "Wan 2.2 A14B Low-Noise Expert (GGUF)"},
            },
            "5": {
                "class_type": "LoraLoaderModelOnly",
                "inputs": {"model": ["4", 0], "lora_name": low_lora, "strength_model": 1.0},
                "_meta": {"title": "LightX2V 4-Step LoRA (Low-Noise)"},
            },
            "6": {
                "class_type": "ModelSamplingSD3",
                "inputs": {"model": ["5", 0], "shift": shift},
                "_meta": {"title": "Wan 2.2 A14B Shift (Low-Noise)"},
            },
            "7": {
                "class_type": "CLIPLoaderGGUF",
                "inputs": {"clip_name": self.settings.wan_text_encoder, "type": "wan"},
                "_meta": {"title": "UMT5-XXL Text Encoder (GGUF)"},
            },
            "8": {
                "class_type": "VAELoader",
                "inputs": {"vae_name": self.settings.wan_21_vae},
                "_meta": {"title": "Wan 2.1 VAE (16-ch for A14B)"},
            },
            "9": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": plan.positive_prompt, "clip": ["7", 0]},
                "_meta": {"title": "Positive Video Prompt"},
            },
            "10": {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": plan.negative_prompt, "clip": ["7", 0]},
                "_meta": {"title": "Negative Video Prompt"},
            },
        }

        required = {
            "UnetLoaderGGUF",
            "LoraLoaderModelOnly",
            "ModelSamplingSD3",
            "CLIPLoaderGGUF",
            "VAELoader",
            "CLIPTextEncode",
            "KSamplerAdvanced",
            "VAEDecodeTiled",
        }

        if is_i2v:
            assert comfy_input_image is not None
            wf["11"] = {
                "class_type": "LoadImage",
                "inputs": {"image": comfy_input_image},
                "_meta": {"title": "Starting Image (I2V Frame 0)"},
            }
            wf["12"] = {
                "class_type": "WanImageToVideo",
                "inputs": {
                    "positive": ["9", 0],
                    "negative": ["10", 0],
                    "vae": ["8", 0],
                    "width": width,
                    "height": height,
                    "length": frames,
                    "batch_size": 1,
                    "start_image": ["11", 0],
                },
                "_meta": {"title": "WanImageToVideo (16-ch I2V Conditioning)"},
            }
            pos_ref: list[Any] = ["12", 0]
            neg_ref: list[Any] = ["12", 1]
            latent_ref: list[Any] = ["12", 2]
            required.update({"LoadImage", "WanImageToVideo"})
        else:
            wf["12"] = {
                "class_type": "EmptyHunyuanLatentVideo",
                "inputs": {
                    "width": width,
                    "height": height,
                    "length": frames,
                    "batch_size": 1,
                },
                "_meta": {"title": "Empty 16-ch Video Latent (T2V A14B)"},
            }
            pos_ref = ["9", 0]
            neg_ref = ["10", 0]
            latent_ref = ["12", 0]
            required.add("EmptyHunyuanLatentVideo")

        hi_model_ref: list[Any] = ["3", 0]
        lo_model_ref: list[Any] = ["6", 0]
        if use_sage_fp8:
            wf["30"] = {
                "class_type": "PathchSageAttentionKJ",
                "inputs": {
                    "model": hi_model_ref,
                    "sage_attention": "sageattn_qk_int8_pv_fp8_cuda++",
                    "allow_compile": False,
                },
                "_meta": {"title": "Wan 2.2 High SageAttention FP8++ (Ada sm_89)"},
            }
            wf["31"] = {
                "class_type": "PathchSageAttentionKJ",
                "inputs": {
                    "model": lo_model_ref,
                    "sage_attention": "sageattn_qk_int8_pv_fp8_cuda++",
                    "allow_compile": False,
                },
                "_meta": {"title": "Wan 2.2 Low SageAttention FP8++ (Ada sm_89)"},
            }
            hi_model_ref = ["30", 0]
            lo_model_ref = ["31", 0]
            required.add("PathchSageAttentionKJ")

        # Native ComfyUI EasyCache is ONLY safe on high-step un-distilled trajectories (>=16 steps).
        # On 4-8 step LightX2V distilled runs each step spans a huge sigma interval; skipping steps
        # causes severe frame-0 blotches and ~50% full-frame sharpness loss.
        if use_easy_cache and total_steps >= 16:
            if split_step >= 3:
                wf["32"] = {
                    "class_type": "EasyCache",
                    "inputs": {
                        "model": hi_model_ref,
                        "reuse_threshold": 0.24,
                        "start_percent": 0.15,
                        "end_percent": 0.95,
                        "verbose": False,
                    },
                    "_meta": {"title": "Wan 2.2 High EasyCache"},
                }
                hi_model_ref = ["32", 0]
                required.add("EasyCache")
            if (total_steps - split_step) >= 3:
                wf["33"] = {
                    "class_type": "EasyCache",
                    "inputs": {
                        "model": lo_model_ref,
                        "reuse_threshold": 0.24,
                        "start_percent": 0.15,
                        "end_percent": 0.95,
                        "verbose": False,
                    },
                    "_meta": {"title": "Wan 2.2 Low EasyCache"},
                }
                lo_model_ref = ["33", 0]
                required.add("EasyCache")

        wf["13"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": hi_model_ref,
                "add_noise": "enable",
                "noise_seed": seed,
                "steps": total_steps,
                "cfg": cfg_val,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": latent_ref,
                "start_at_step": 0,
                "end_at_step": split_step,
                "return_with_leftover_noise": "enable",
            },
            "_meta": {"title": "KSampler High-Noise Expert (Stage 1)"},
        }
        wf["14"] = {
            "class_type": "KSamplerAdvanced",
            "inputs": {
                "model": lo_model_ref,
                "add_noise": "disable",
                "noise_seed": seed,
                "steps": total_steps,
                "cfg": cfg_val,
                "sampler_name": sampler_name,
                "scheduler": scheduler,
                "positive": pos_ref,
                "negative": neg_ref,
                "latent_image": ["13", 0],
                "start_at_step": split_step,
                "end_at_step": total_steps,
                "return_with_leftover_noise": "disable",
            },
            "_meta": {"title": "KSampler Low-Noise Expert (Stage 2)"},
        }
        wf["15"] = {
            "class_type": "VAEDecodeTiled",
            "inputs": {
                "samples": ["14", 0],
                "vae": ["8", 0],
                "tile_size": 512,
                "overlap": 64,
                "temporal_size": 64,
                "temporal_overlap": 8,
            },
            "_meta": {"title": "VAE Decode Tiled (8 GB VRAM Safe)"},
        }

        images_out_ref: list[Any] = ["15", 0]
        output_fps = float(fps)
        effective_mult = max(2, min(4, int(rife_multiplier))) if use_rife else 1
        if use_rife:
            output_fps = float(min(60, fps * effective_mult))
            wf["17"] = {
                "class_type": "RIFE VFI",
                "inputs": {
                    "ckpt_name": rife_ckpt,
                    "frames": ["15", 0],
                    "clear_cache_after_n_frames": 10,
                    "multiplier": effective_mult,
                    "fast_mode": False,
                    "ensemble": True,
                    "scale_factor": 1.0,
                    "dtype": "float32",
                    "torch_compile": False,
                    "batch_size": 1,
                },
                "_meta": {
                    "title": f"RIFE VFI {effective_mult}x Smooth Motion ({int(output_fps)} fps)"
                },
            }
            images_out_ref = ["17", 0]
            required.add("RIFE VFI")

        if use_vhs:
            wf["16"] = {
                "class_type": "VHS_VideoCombine",
                "inputs": {
                    "images": images_out_ref,
                    "frame_rate": output_fps,
                    "loop_count": 0,
                    "filename_prefix": filename_prefix,
                    "format": "video/h264-mp4",
                    "pix_fmt": "yuv420p",
                    "crf": 15,
                    "save_metadata": True,
                    "trim_to_audio": False,
                    "pingpong": False,
                    "save_output": True,
                },
                "_meta": {"title": "Video Combine H.264 MP4"},
            }
            required.add("VHS_VideoCombine")
        else:
            wf["16"] = {
                "class_type": "CreateVideo",
                "inputs": {"images": images_out_ref, "fps": output_fps},
                "_meta": {"title": "Create Video (Native ComfyUI)"},
            }
            wf["17"] = {
                "class_type": "SaveVideo",
                "inputs": {
                    "video": ["16", 0],
                    "filename_prefix": filename_prefix,
                    "format": "mp4",
                    "codec": "h264",
                },
                "_meta": {"title": "Save MP4 Video (Native ComfyUI)"},
            }
            required.update({"CreateVideo", "SaveVideo"})

        self.validate_graph(wf, required_classes=required)
        return wf

    def _splice_detailer(
        self,
        *,
        wf: dict[str, Any],
        plan: PromptPlan,
        engine: str,
        image_ref: list[Any],
        model_ref: list[Any],
        clip_ref: list[Any],
        vae_ref: list[Any],
        positive_ref: list[Any],
        negative_ref: list[Any],
        save_node_id: str,
        detailer_mode: DetailerMode,
    ) -> None:
        """Chain Impact Pack BBOX FaceDetailer (face and optional hands) before SaveImage."""
        is_flux = engine == "flux"
        base_seed = int(plan.params.seed)
        sampler_name = "euler" if is_flux else "dpmpp_2m"
        scheduler = "beta" if is_flux else "karras"
        cfg_val = 1.0 if is_flux else round(max(4.5, float(plan.params.guidance) - 0.5), 2)

        def _make_detailer_node(
            *,
            src_image: list[Any],
            detector_id: str,
            guide_size: int,
            steps: int,
            denoise: float,
            seed_offset: int,
            bbox_threshold: float,
            bbox_dilation: int,
            bbox_crop_factor: float,
            title: str,
        ) -> dict[str, Any]:
            return {
                "class_type": "FaceDetailer",
                "inputs": {
                    "image": src_image,
                    "model": model_ref,
                    "clip": clip_ref,
                    "vae": vae_ref,
                    "guide_size": float(guide_size),
                    "guide_size_for": True,
                    "max_size": 1024.0,
                    "seed": base_seed + seed_offset,
                    "steps": steps,
                    "cfg": cfg_val,
                    "sampler_name": sampler_name,
                    "scheduler": scheduler,
                    "positive": positive_ref,
                    "negative": negative_ref,
                    "denoise": denoise,
                    "feather": 20,
                    "noise_mask": True,
                    "force_inpaint": True,
                    "bbox_threshold": bbox_threshold,
                    "bbox_dilation": bbox_dilation,
                    "bbox_crop_factor": bbox_crop_factor,
                    "sam_detection_hint": "center-1",
                    "sam_dilation": 0,
                    "sam_threshold": 0.93,
                    "sam_bbox_expansion": 0,
                    "sam_mask_hint_threshold": 0.7,
                    "sam_mask_hint_use_negative": "False",
                    "drop_size": 10,
                    "bbox_detector": [detector_id, 0],
                    "wildcard": "",
                    "cycle": 1,
                    "noise_mask_feather": 20,
                },
                "_meta": {"title": title},
            }

        prompt_blob = f"{plan.positive_prompt} {plan.negative_prompt} {plan.edit_instruction}".lower()
        is_anatomy_repair = plan.mode == "edit" and (
            plan.profile_id == "enhance_fix"
            or any(
                cue in prompt_blob
                for cue in (
                    "polydactyly",
                    "extra fingers",
                    "extra toes",
                    "malformed",
                    "deformed foot",
                    "five fingers",
                    "five toes",
                    "hand anatomy",
                    "foot anatomy",
                )
            )
        )

        # Dedicated regional CLIP prompts on SDXL prevent global scenery from diluting face/hand crops
        face_pos_ref = positive_ref
        face_neg_ref = negative_ref
        hand_pos_ref = positive_ref
        hand_neg_ref = negative_ref
        if not is_flux:
            region_prompts = build_detailer_region_prompts(
                positive_prompt=plan.positive_prompt,
                profile_id=plan.profile_id,
            )
            face_pos_text = region_prompts["face_positive"]
            lora_trig = (plan.params.character_lora_trigger or "").strip()
            if (
                plan.params.character_lora_name
                and lora_trig
                and lora_trig.lower() not in face_pos_text.lower()
            ):
                face_pos_text = f"{lora_trig}, {face_pos_text}"
            wf["24"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": face_pos_text, "clip": clip_ref},
                "_meta": {"title": "Positive Prompt (FaceDetailer Face)"},
            }
            wf["25"] = {
                "class_type": "CLIPTextEncode",
                "inputs": {"text": region_prompts["face_negative"], "clip": clip_ref},
                "_meta": {"title": "Negative Prompt (FaceDetailer Face)"},
            }
            face_pos_ref = ["24", 0]
            face_neg_ref = ["25", 0]

        wf["20"] = {
            "class_type": "UltralyticsDetectorProvider",
            "inputs": {"model_name": self.settings.detailer_face_model},
            "_meta": {"title": "YOLO Face Detector"},
        }
        has_char_lora = bool((plan.params.character_lora_name or "").strip())
        wf["21"] = _make_detailer_node(
            src_image=image_ref,
            detector_id="20",
            guide_size=640 if is_flux else 768,
            steps=10 if is_flux else (14 if is_anatomy_repair else 12),
            denoise=0.38 if is_flux else (0.45 if is_anatomy_repair else (0.28 if has_char_lora else 0.40)),
            seed_offset=101,
            bbox_threshold=0.5,
            bbox_dilation=16,
            bbox_crop_factor=2.5,
            title="FaceDetailer (Rostro)",
        )
        wf["21"]["inputs"]["positive"] = face_pos_ref
        wf["21"]["inputs"]["negative"] = face_neg_ref
        final_image_ref: list[Any] = ["21", 0]

        if detailer_mode == "face_hands":
            if not is_flux:
                wf["26"] = {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": region_prompts["hand_positive"], "clip": clip_ref},
                    "_meta": {"title": "Positive Prompt (FaceDetailer Hands)"},
                }
                wf["27"] = {
                    "class_type": "CLIPTextEncode",
                    "inputs": {"text": region_prompts["hand_negative"], "clip": clip_ref},
                    "_meta": {"title": "Negative Prompt (FaceDetailer Hands)"},
                }
                hand_pos_ref = ["26", 0]
                hand_neg_ref = ["27", 0]
            wf["22"] = {
                "class_type": "UltralyticsDetectorProvider",
                "inputs": {"model_name": self.settings.detailer_hand_model},
                "_meta": {"title": "YOLO Hand Detector"},
            }
            wf["23"] = _make_detailer_node(
                src_image=["21", 0],
                detector_id="22",
                guide_size=512 if is_flux else 576,
                steps=12 if is_flux else (16 if is_anatomy_repair else 14),
                denoise=0.45 if is_flux else (0.52 if is_anatomy_repair else 0.42),
                seed_offset=202,
                bbox_threshold=0.35 if is_anatomy_repair else 0.40,
                bbox_dilation=20,
                bbox_crop_factor=2.2,
                title="FaceDetailer (Manos)",
            )
            wf["23"]["inputs"]["positive"] = hand_pos_ref
            wf["23"]["inputs"]["negative"] = hand_neg_ref
            final_image_ref = ["23", 0]

        wf[save_node_id]["inputs"]["images"] = final_image_ref

    def build_mmaudio_foley(
        self,
        *,
        video_path: Path,
        duration_s: float,
        prompt: str,
        negative_prompt: str = "music, background music, BGM, singing, distorted noise",
        seed: int = 42,
        start_time_s: float = 0.0,
        steps: int = 25,
        cfg: float = 4.5,
        filename_prefix: str = "kronos_foley",
        disable_visual_sync: bool = False,
    ) -> dict[str, Any]:
        """Build a 44.1 kHz fp16 ComfyUI-MMAudio Foley/SFX graph for 8 GB VRAM.

        When `disable_visual_sync=True` (used on videos with synthesized dialogue/talking faces),
        omits video frames and sets `mask_away_clip=True` so MMAudio renders pure environmental Foley
        from text without hallucinating English background voices over visible mouths.
        """
        dur = max(1.0, min(10.0, round(float(duration_s), 2)))
        frame_cap = max(25, round(dur * 25.0) + 4)
        sampler_inputs: dict[str, Any] = {
            "mmaudio_model": ["2", 0],
            "feature_utils": ["3", 0],
            "duration": dur,
            "steps": max(12, min(40, int(steps))),
            "cfg": round(float(cfg), 2),
            "seed": max(1, int(seed)),
            "prompt": prompt.strip() or "realistic natural ambient sound and foley",
            "negative_prompt": negative_prompt.strip(),
            "mask_away_clip": bool(disable_visual_sync),
            "force_offload": True,
        }
        wf: dict[str, Any] = {
            "2": {
                "class_type": "MMAudioModelLoader",
                "inputs": {
                    "mmaudio_model": "mmaudio_large_44k_v2_fp16.safetensors",
                    "base_precision": "fp16",
                },
                "_meta": {"title": "MMAudio Large 44k v2 (fp16)"},
            },
            "3": {
                "class_type": "MMAudioFeatureUtilsLoader",
                "inputs": {
                    "vae_model": "mmaudio_vae_44k_fp16.safetensors",
                    "synchformer_model": "mmaudio_synchformer_fp16.safetensors",
                    "clip_model": "apple_DFN5B-CLIP-ViT-H-14-384_fp16.safetensors",
                    "mode": "44k",
                    "precision": "fp16",
                },
                "_meta": {"title": "MMAudio Feature Utils (fp16 44k)"},
            },
            "4": {
                "class_type": "MMAudioSampler",
                "inputs": sampler_inputs,
                "_meta": {
                    "title": (
                        "MMAudio Pure Ambient Foley Sampler (Speech-Safe)"
                        if disable_visual_sync
                        else "MMAudio Synchronized Foley Sampler"
                    )
                },
            },
            "5": {
                "class_type": "SaveAudio",
                "inputs": {
                    "audio": ["4", 0],
                    "filename_prefix": filename_prefix,
                },
                "_meta": {"title": "Save Foley Audio (FLAC 44.1kHz)"},
            },
        }
        required_classes = {
            "MMAudioModelLoader",
            "MMAudioFeatureUtilsLoader",
            "MMAudioSampler",
            "SaveAudio",
        }
        if not disable_visual_sync:
            wf["1"] = {
                "class_type": "VHS_LoadVideoFFmpegPath",
                "inputs": {
                    "video": str(Path(video_path).resolve()),
                    "force_rate": 25,
                    "custom_width": 384,
                    "custom_height": 384,
                    "frame_load_cap": frame_cap,
                    "start_time": round(max(0.0, float(start_time_s)), 3),
                },
                "_meta": {"title": "Load Video Frames @ 25fps 384px (MMAudio Sync)"},
            }
            sampler_inputs["images"] = ["1", 0]
            required_classes.add("VHS_LoadVideoFFmpegPath")

        self.validate_graph(
            wf,
            required_classes=required_classes,
        )
        return wf

    @staticmethod
    def validate_graph(workflow: dict[str, Any], *, required_classes: set[str]) -> None:
        """Verify node links and required ComfyUI classes exist in the graph."""
        present_classes: set[str] = set()
        node_ids = set(workflow.keys())

        for node_id, node in workflow.items():
            if not isinstance(node, dict) or "class_type" not in node or "inputs" not in node:
                raise WorkflowValidationError(f"Malformed node '{node_id}' in workflow.")
            present_classes.add(str(node["class_type"]))
            for inp_name, inp_val in node["inputs"].items():
                if (
                    isinstance(inp_val, list)
                    and len(inp_val) == 2
                    and isinstance(inp_val[0], str)
                    and isinstance(inp_val[1], int)
                    and inp_val[0] not in node_ids
                ):
                    raise WorkflowValidationError(
                        f"Node '{node_id}.{inp_name}' references missing node '{inp_val[0]}'."
                    )

        missing = required_classes - present_classes
        if missing:
            raise WorkflowValidationError(f"Workflow missing required nodes: {sorted(missing)}")
