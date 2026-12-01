"""Deterministic ComfyUI API workflow builder for FLUX.1 Kontext Dev (T2I and Edit)."""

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
        """Build a deterministic FLUX.1 Kontext Dev Text-to-Image ComfyUI API graph."""
        wf = self._load_template(self._t2i_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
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

        self.validate_graph(wf, required_classes={"UnetLoaderGGUF", "DualCLIPLoaderGGUF", "FluxGuidance", "KSampler", "SaveImage"})
        return wf

    def build_edit(
        self,
        *,
        plan: PromptPlan,
        comfy_input_image: str,
        filename_prefix: str = "kronos_edit",
    ) -> dict[str, Any]:
        """Build a deterministic FLUX.1 Kontext Dev Edit/Transform graph with ReferenceLatent."""
        if not comfy_input_image.strip():
            raise WorkflowValidationError("`comfy_input_image` is required for edit workflow.")

        wf = self._load_template(self._edit_path)

        wf["1"]["inputs"]["unet_name"] = self.settings.flux_kontext_unet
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
