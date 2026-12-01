"""Deterministic ComfyUI API workflow builder for FLUX.1 Kontext Dev and SDXL (Standard & Hi-Res)."""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

from backend.config import Settings, get_settings
from backend.llm.base import PromptPlan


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
    ) -> dict[str, Any]:
        """Build a deterministic FLUX.1 Kontext Dev Text-to-Image graph with ModelSamplingFlux."""
        wf = self._load_template(self._t2i_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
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

        self.validate_graph(
            wf,
            required_classes={
                "UnetLoaderGGUF",
                "ModelSamplingFlux",
                "DualCLIPLoaderGGUF",
                "FluxGuidance",
                "KSampler",
                "SaveImage",
            },
        )
        return wf

    def build_edit(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        filename_prefix: str = "kronos_edit",
    ) -> dict[str, Any]:
        """Build a deterministic FLUX.1 Kontext Dev Edit graph with ReferenceLatent & ModelSamplingFlux."""
        if not comfy_input_image.strip():
            raise WorkflowValidationError("`comfy_input_image` is required for edit workflow.")

        wf = self._load_template(self._edit_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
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

        self.validate_graph(
            wf,
            required_classes={
                "UnetLoaderGGUF",
                "ModelSamplingFlux",
                "DualCLIPLoaderGGUF",
                "LoadImage",
                "FluxKontextImageScale",
                "ReferenceLatent",
                "FluxGuidance",
                "KSampler",
                "SaveImage",
            },
        )
        return wf

    def build_sdxl_t2i(
        self,
        *,
        plan: PromptPlan,
        checkpoint_name: str | None = None,
        filename_prefix: str = "kronos_sdxl_t2i",
    ) -> dict[str, Any]:
        """Build a deterministic SDXL T2I graph (optional PAG in balanced, 2-pass Hi-Res in quality)."""
        ckpt = (checkpoint_name or plan.checkpoint_name or self.settings.sdxl_default_checkpoint).strip()
        if not ckpt:
            raise WorkflowValidationError("`checkpoint_name` is required for SDXL T2I workflow.")

        if plan.params.hires_polish:
            wf = self._load_template(self._sdxl_hires_path)
            wf["1"]["inputs"]["ckpt_name"] = ckpt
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
            self.validate_graph(
                wf,
                required_classes={
                    "CheckpointLoaderSimple",
                    "PerturbedAttentionGuidance",
                    "CLIPTextEncode",
                    "EmptyLatentImage",
                    "ImageScaleBy",
                    "VAEEncode",
                    "KSampler",
                    "VAEDecode",
                    "SaveImage",
                },
            )
            return wf

        wf = self._load_template(self._sdxl_t2i_path)
        wf["1"]["inputs"]["ckpt_name"] = ckpt
        wf["2"]["inputs"]["text"] = plan.positive_prompt
        wf["3"]["inputs"]["text"] = plan.negative_prompt

        wf["4"]["inputs"]["width"] = int(plan.params.width)
        wf["4"]["inputs"]["height"] = int(plan.params.height)
        wf["4"]["inputs"]["batch_size"] = 1

        # Splice native PAG node only when pag_scale > 0 so 'fast' has zero extra UNet passes
        if float(plan.params.pag_scale) > 0:
            wf["8"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {
                    "model": ["1", 0],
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
        }
        if float(plan.params.pag_scale) > 0:
            required.add("PerturbedAttentionGuidance")
        self.validate_graph(wf, required_classes=required)
        return wf

    def build_sdxl_img2img(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        checkpoint_name: str | None = None,
        filename_prefix: str = "kronos_sdxl_edit",
    ) -> dict[str, Any]:
        """Build a deterministic SDXL Img2Img graph with real CFG, negative prompt, and optional PAG."""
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

        if float(plan.params.pag_scale) > 0:
            wf["10"] = {
                "class_type": "PerturbedAttentionGuidance",
                "inputs": {
                    "model": ["1", 0],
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

        wf["9"]["inputs"]["filename_prefix"] = filename_prefix

        self.validate_graph(
            wf,
            required_classes={
                "CheckpointLoaderSimple",
                "LoadImage",
                "ImageScaleToTotalPixels",
                "VAEEncode",
                "CLIPTextEncode",
                "KSampler",
                "VAEDecode",
                "SaveImage",
            },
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
