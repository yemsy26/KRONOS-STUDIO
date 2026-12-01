"""Prompt translator converting user instructions (+ optional image) into validated FLUX.1 Kontext plans."""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from backend.core.profiles import GenerationProfile, get_profile
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    GenerationParams,
    PromptPlan,
    PromptTranslationError,
    strip_thinking_tags,
)

CODE_FENCE_RE = re.compile(r"```(?:json)?\s*(.*?)\s*```", flags=re.DOTALL | re.IGNORECASE)
TRAILING_COMMA_RE = re.compile(r",\s*([}\]])")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract and parse the primary JSON object from an LLM response."""
    cleaned, _ = strip_thinking_tags(raw_text)
    candidates: list[str] = []

    for match in CODE_FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    candidates.append(cleaned)

    # Extract balanced {...} substring as final fallback
    start = cleaned.find("{")
    if start != -1:
        depth = 0
        in_str = False
        escape = False
        for idx in range(start, len(cleaned)):
            ch = cleaned[idx]
            if in_str:
                if escape:
                    escape = False
                elif ch == "\\":
                    escape = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(cleaned[start : idx + 1])
                    break

    last_error: Exception | None = None
    for candidate in candidates:
        if not candidate:
            continue
        for attempt in (candidate, TRAILING_COMMA_RE.sub(r"\1", candidate)):
            try:
                parsed = json.loads(attempt)
                if isinstance(parsed, dict):
                    return parsed
            except json.JSONDecodeError as exc:
                last_error = exc

    raise PromptTranslationError(
        f"LLM did not return a valid JSON object. Last JSON error: {last_error}. "
        f"Raw snippet: {cleaned[:300]!r}"
    )


def _generate_seed() -> int:
    """Return a positive 52-bit random seed compatible with both JS and ComfyUI."""
    return secrets.randbelow(9_007_199_254_740_990) + 1


class PromptTranslator:
    """Translates Spanish/English user chat instructions into validated FLUX.1 Kontext PromptPlans."""

    def build_system_prompt(
        self,
        *,
        profile: GenerationProfile,
        mode: Literal["t2i", "edit"],
        has_vision: bool,
    ) -> str:
        mode_instructions = (
            "MODE: IMAGE EDIT / TRANSFORMATION (FLUX.1 Kontext Dev with ReferenceLatent).\n"
            "- Write `positive_prompt` as a direct, clear English editing instruction for FLUX.1 Kontext.\n"
            "- Explicitly specify BOTH what must change AND what must stay strictly unchanged "
            "(subject identity, pose, lighting, background, proportions).\n"
            "- Also populate `edit_instruction` with a concise 1-sentence English summary of the exact edit.\n"
            + (
                "- An input image is attached. Inspect it carefully and reference real visible details "
                "(hair, face, clothing, colors, background, visible defects) instead of guessing.\n"
                if has_vision
                else "- An input image will be supplied to ComfyUI, though you cannot see pixels directly; "
                "rely strictly on the user's description without hallucinating unmentioned elements.\n"
            )
            if mode == "edit"
            else "MODE: TEXT-TO-IMAGE FROM SCRATCH (FLUX.1 Kontext Dev T2I).\n"
            "- Write `positive_prompt` as a rich, concrete English visual description tailored to FLUX.1.\n"
            "- Leave `edit_instruction` as an empty string `\"\"`.\n"
        )

        return (
            "You are the Lead Visual Prompt Engineer inside KRONOS STUDIO.\n"
            "Your ONLY job is to translate the user's request into a strict JSON generation plan "
            "for ComfyUI running FLUX.1 Kontext Dev (Q4_K_M).\n\n"
            f"ACTIVE PROFILE: {profile.name} (`{profile.id}`)\n"
            f"PROFILE GUIDANCE: {profile.system_guidance}\n"
            f"STYLE DIRECTIVES: {profile.style_directives}\n"
            f"AVOID / NEGATIVE BASELINE: {profile.negative_directives}\n\n"
            f"{mode_instructions}\n"
            "CRITICAL RULES FOR FLUX.1 KONTEXT:\n"
            "1. `positive_prompt` MUST be in crisp, natural English (no keyword spam, no '8k masterpiece').\n"
            "2. Because FLUX uses distilled guidance rather than strong negative CFG, weave key quality "
            "safeguards positively into `positive_prompt` (e.g., natural anatomy, crisp focus) AND "
            "still provide a clean comma-separated English `negative_prompt` for metadata/logging.\n"
            "3. `assistant_reply` MUST be concise Spanish (1-2 sentences) telling the user what will be "
            "generated or edited.\n"
            "4. `reasoning` is a short note explaining visual/technical choices.\n"
            f"5. Default parameters for this profile: width={profile.defaults.width}, "
            f"height={profile.defaults.height}, steps={profile.defaults.steps}, "
            f"guidance={profile.defaults.guidance}. Only adjust width/height if the user requests "
            "a portrait (e.g. 832x1216) or landscape/cinematic (e.g. 1216x832) framing.\n"
            "6. Output ONLY a single valid JSON object with NO markdown fences and NO extra text.\n\n"
            "REQUIRED JSON SCHEMA:\n"
            "{\n"
            '  "positive_prompt": "string (English, detailed, ready for FLUX.1 Kontext)",\n'
            '  "negative_prompt": "string (English comma-separated elements to avoid)",\n'
            '  "edit_instruction": "string (English imperative edit summary, empty if t2i)",\n'
            '  "assistant_reply": "string (concise Spanish reply for the user)",\n'
            '  "reasoning": "string (brief technical/visual reasoning)",\n'
            '  "width": 1024,\n'
            '  "height": 1024,\n'
            '  "steps": 20,\n'
            '  "guidance": 2.5,\n'
            '  "seed": null\n'
            "}"
        )

    async def translate(
        self,
        *,
        client: BaseLLMClient,
        model_id: str,
        user_prompt: str,
        profile_id: str,
        input_image_path: Path | None = None,
        chat_history: list[dict[str, str]] | None = None,
        param_overrides: dict[str, Any] | None = None,
        context_length: int | None = None,
    ) -> PromptPlan:
        """Translate user prompt (+ optional attached image) into a validated PromptPlan."""
        clean_prompt = user_prompt.strip()
        if not clean_prompt:
            raise ValueError("User prompt cannot be empty.")

        profile = get_profile(profile_id)
        mode: Literal["t2i", "edit"] = "edit" if input_image_path is not None else "t2i"

        models = await client.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        has_vision = bool(
            input_image_path is not None and model_meta is not None and model_meta.supports_vision
        )

        system_prompt = self.build_system_prompt(
            profile=profile,
            mode=mode,
            has_vision=has_vision,
        )

        messages: list[ChatMessageInput] = [
            ChatMessageInput(role="system", content=system_prompt)
        ]

        # Include compact recent thread context (up to last 6 turns) for iterative edits
        for turn in (chat_history or [])[-6:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append(ChatMessageInput(role=role, content=content[:1200]))

        user_instruction = clean_prompt
        if mode == "t2i" and profile.recommended_mode == "edit":
            user_instruction += (
                "\n[Nota del sistema: no se adjuntó imagen de entrada; genera la imagen desde cero "
                "aplicando la estética del perfil seleccionado.]"
            )

        messages.append(
            ChatMessageInput(
                role="user",
                content=user_instruction,
                image_path=input_image_path if has_vision else None,
            )
        )

        response = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.3,
            max_tokens=2048,
            context_length=context_length,
            json_mode=False,
        )

        total_duration_ms = response.duration_ms
        try:
            raw_obj = extract_json_object(response.content)
            return self._validate_plan(
                raw_obj=raw_obj,
                profile=profile,
                mode=mode,
                has_vision=has_vision,
                client_provider=client.provider,
                model_id=model_id,
                llm_duration_ms=total_duration_ms,
                context_length=response.context_length,
                llm_reasoning_extra=response.reasoning,
                param_overrides=param_overrides,
            )
        except (PromptTranslationError, ValidationError) as first_err:
            # Single bounded JSON repair pass before failing cleanly
            repair_messages = [
                ChatMessageInput(
                    role="system",
                    content=(
                        "Fix the malformed output into ONE strictly valid JSON object matching "
                        "the required keys: positive_prompt, negative_prompt, edit_instruction, "
                        "assistant_reply, reasoning, width, height, steps, guidance, seed. "
                        "Return ONLY valid JSON."
                    ),
                ),
                ChatMessageInput(
                    role="user",
                    content=(
                        f"Validation error: {first_err}\n\n"
                        f"Malformed output:\n{response.content[:2500]}"
                    ),
                ),
            ]
            repair_resp = await client.chat(
                model_id=model_id,
                messages=repair_messages,
                temperature=0.1,
                max_tokens=1536,
                context_length=context_length,
                json_mode=False,
            )
            total_duration_ms += repair_resp.duration_ms
            try:
                repaired_obj = extract_json_object(repair_resp.content)
                return self._validate_plan(
                    raw_obj=repaired_obj,
                    profile=profile,
                    mode=mode,
                    has_vision=has_vision,
                    client_provider=client.provider,
                    model_id=model_id,
                    llm_duration_ms=total_duration_ms,
                    context_length=repair_resp.context_length or response.context_length,
                    llm_reasoning_extra=response.reasoning,
                    param_overrides=param_overrides,
                )
            except (PromptTranslationError, ValidationError) as second_err:
                raise PromptTranslationError(
                    f"Failed to validate PromptPlan after repair attempt: {second_err}"
                ) from second_err

    def _validate_plan(
        self,
        *,
        raw_obj: dict[str, Any],
        profile: GenerationProfile,
        mode: Literal["t2i", "edit"],
        has_vision: bool,
        client_provider: Literal["lmstudio", "ollama"],
        model_id: str,
        llm_duration_ms: int,
        context_length: int | None,
        llm_reasoning_extra: str,
        param_overrides: dict[str, Any] | None,
    ) -> PromptPlan:
        overrides = param_overrides or {}

        positive = str(raw_obj.get("positive_prompt") or "").strip()
        if len(positive) < 5:
            raise PromptTranslationError("Missing or too-short `positive_prompt` in LLM JSON.")

        negative = str(raw_obj.get("negative_prompt") or "").strip() or profile.negative_directives
        edit_instruction = str(raw_obj.get("edit_instruction") or "").strip()
        if mode == "edit" and not edit_instruction:
            edit_instruction = positive[:240]
        elif mode == "t2i":
            edit_instruction = ""

        assistant_reply = str(raw_obj.get("assistant_reply") or "").strip()
        if not assistant_reply:
            assistant_reply = (
                f"Editando imagen con perfil {profile.name} en FLUX.1 Kontext Dev."
                if mode == "edit"
                else f"Generando imagen con perfil {profile.name} en FLUX.1 Kontext Dev."
            )

        reasoning = str(raw_obj.get("reasoning") or "").strip()
        if not reasoning and llm_reasoning_extra:
            reasoning = llm_reasoning_extra[:600]

        raw_seed = overrides.get("seed", raw_obj.get("seed"))
        if raw_seed in (None, "", 0, -1):
            seed = _generate_seed()
        else:
            try:
                parsed_seed = int(raw_seed)
                seed = parsed_seed if parsed_seed > 0 else _generate_seed()
            except (TypeError, ValueError):
                seed = _generate_seed()

        params = GenerationParams(
            width=overrides.get("width", raw_obj.get("width") or profile.defaults.width),
            height=overrides.get("height", raw_obj.get("height") or profile.defaults.height),
            steps=overrides.get("steps", raw_obj.get("steps") or profile.defaults.steps),
            guidance=overrides.get("guidance", raw_obj.get("guidance") or profile.defaults.guidance),
            seed=seed,
            sampler_name=str(overrides.get("sampler_name") or profile.defaults.sampler_name),
            scheduler=str(overrides.get("scheduler") or profile.defaults.scheduler),
            denoise=float(overrides.get("denoise") or profile.defaults.denoise),
        )

        return PromptPlan(
            mode=mode,
            profile_id=profile.id,
            positive_prompt=positive,
            negative_prompt=negative,
            edit_instruction=edit_instruction,
            assistant_reply=assistant_reply,
            reasoning=reasoning,
            params=params,
            used_vision=has_vision,
            brain_provider=client_provider,
            brain_model=model_id,
            llm_duration_ms=llm_duration_ms,
            context_length=context_length,
        )
