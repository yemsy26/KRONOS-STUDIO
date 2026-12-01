"""Prompt translator converting user instructions (+ optional image) into validated FLUX.1 Kontext plans."""

from __future__ import annotations

import json
import re
import secrets
from pathlib import Path
from typing import Any, Literal

from pydantic import ValidationError

from backend.core.profiles import (
    AspectKind,
    GenerationProfile,
    QualityPresetId,
    get_profile,
    get_quality_preset,
)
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

FULL_BODY_PATTERNS = (
    "cuerpo completo",
    "cuerpo entero",
    "de pies a cabeza",
    "pies a cabeza",
    "full body",
    "full-body",
    "full length",
    "full-length",
    "head to toe",
    "head-to-toe",
    "standing full",
)
PORTRAIT_PATTERNS = (
    *FULL_BODY_PATTERNS,
    "vertical",
    "retrato vertical",
    "9:16",
    "2:3",
    "3:4",
    "portrait orientation",
)
LANDSCAPE_PATTERNS = (
    "panorámica",
    "panoramica",
    "horizontal",
    "paisaje amplio",
    "widescreen",
    "landscape",
    "16:9",
    "3:2",
    "21:9",
)

SPANISH_META_OPENERS = (
    "generaré",
    "generare",
    "voy a generar",
    "aquí tienes",
    "aqui tienes",
    "crea una",
    "creare una",
    "crearé una",
    "imagen de una",
    "imagen de un",
    "una imagen de",
    "un dibujo de",
    "i will generate",
    "here is an image",
    "this image shows",
)
SPANISH_STOPWORDS = {
    "una",
    "unos",
    "unas",
    "para",
    "sobre",
    "playa",
    "chica",
    "cuerpo",
    "completo",
    "muñeco",
    "muneco",
    "iluminación",
    "iluminacion",
    "fotografía",
    "fotografia",
    "piel",
    "ropa",
    "realista",
    "conservando",
    "manteniendo",
    "cambia",
    "transforma",
}
PHOTO_REALISM_CUES = (
    "photograph",
    "photo",
    "dslr",
    "35mm",
    "50mm",
    "85mm",
    "camera",
    "film",
    "candid",
    "documentary",
    "photorealistic",
)
FULL_BODY_ENGLISH_CUES = (
    "full-body",
    "full body",
    "full-length",
    "full length",
    "head to toe",
    "head-to-toe",
    "entire body",
    "feet visible",
    "bare feet",
    "shoes visible",
)


def detect_framing_intent(user_prompt: str) -> tuple[AspectKind, bool]:
    """Infer optimal aspect ratio (`square`/`portrait`/`landscape`) and full-body requirement."""
    lowered = user_prompt.lower()
    is_full_body = any(p in lowered for p in FULL_BODY_PATTERNS)
    if is_full_body or any(p in lowered for p in PORTRAIT_PATTERNS):
        return "portrait", is_full_body
    if any(p in lowered for p in LANDSCAPE_PATTERNS):
        return "landscape", False
    return "square", False


def validate_english_visual_prompt(prompt: str) -> str | None:
    """Return an error reason if `prompt` is non-English or conversational meta-prose."""
    lowered = prompt.strip().lower()
    for opener in SPANISH_META_OPENERS:
        if lowered.startswith(opener):
            return f"Conversational or Spanish meta-opener detected ('{opener}')."

    tokens = re.findall(r"[a-záéíóúñü]+", lowered)
    if not tokens:
        return "Empty prompt."

    spanish_hits = sum(1 for tok in tokens if tok in SPANISH_STOPWORDS)
    accent_chars = sum(1 for ch in lowered if ch in "áéíóúñü¿¡")
    if spanish_hits >= 2 or accent_chars >= 2 or (len(tokens) >= 6 and spanish_hits / len(tokens) > 0.14):
        return (
            "Prompt appears to be written in Spanish instead of visual English "
            f"(spanish_hits={spanish_hits}, accents={accent_chars})."
        )
    return None


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Robustly extract and parse the primary JSON object from an LLM response."""
    cleaned, _ = strip_thinking_tags(raw_text)
    candidates: list[str] = []

    for match in CODE_FENCE_RE.finditer(cleaned):
        candidates.append(match.group(1).strip())
    candidates.append(cleaned)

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
        is_full_body: bool,
        target_width: int,
        target_height: int,
    ) -> str:
        mode_instructions = (
            "MODE: IMAGE EDIT / TRANSFORMATION (FLUX.1 Kontext Dev with ReferenceLatent).\n"
            "- Write `positive_prompt` as a direct, clear ENGLISH editing instruction for FLUX.1 Kontext.\n"
            "- Explicitly specify BOTH what must change AND what must stay strictly unchanged "
            "(subject identity, pose, lighting, background, proportions).\n"
            "- Populate `edit_instruction` with a concise 1-sentence ENGLISH summary of the exact edit.\n"
            + (
                "- An input image is attached. Inspect it carefully and reference real visible details "
                "(hair, face, clothing, colors, background, visible defects).\n"
                if has_vision
                else "- An input image will be supplied to ComfyUI; rely strictly on the user's description.\n"
            )
            if mode == "edit"
            else "MODE: TEXT-TO-IMAGE FROM SCRATCH (FLUX.1 Kontext Dev T2I).\n"
            "- Write `positive_prompt` as a concrete, vivid, direct ENGLISH visual description of the scene.\n"
            "- NEVER start with 'I will generate...', 'Generaré una imagen...', or any Spanish words.\n"
            "- Leave `edit_instruction` as an empty string `\"\"`.\n"
        )

        full_body_rule = (
            "\nMANDATORY FULL-BODY FRAMING REQUIREMENT:\n"
            "- The user explicitly requested FULL BODY ('cuerpo completo').\n"
            "- You MUST frame the camera far enough back as a vertical full-length head-to-toe shot showing "
            "the ENTIRE person from the top of the head down to their feet/shoes standing on the ground/sand "
            "with breathing room above the head and below the feet. Never crop at the waist, hips, or knees.\n"
            if is_full_body
            else ""
        )

        few_shot = (
            "\nFEW-SHOT EXAMPLES (follow this exact JSON quality and English directness for ANY topic):\n"
            'Example 1 (User: "un ciclista cuerpo completo en una avenida al atardecer", Profile: realism):\n'
            '{"positive_prompt":"Candid full-length head-to-toe outdoor photograph of a young cyclist standing '
            "beside a road bike on a sunlit city avenue at golden hour, entire body from helmet to sneakers "
            "fully visible inside the vertical frame with breathing room above the head and pavement beneath "
            "the shoes. Wearing breathable cycling jersey and shorts, authentic sweat-kissed skin texture with "
            "natural pores, warm directional sunset light casting long real shadows across asphalt. Shot from "
            '4 meters away on a 35mm full-frame DSLR lens, f/4, unretouched documentary photography, subtle grain.",'
            '"negative_prompt":"anime, illustration, cgi, plastic doll skin, cropped legs, cut-off feet, close-up, '
            'deformed hands, extra fingers, watermark",'
            '"edit_instruction":"",'
            '"assistant_reply":"Generando fotografía real de cuerpo completo con encuadre vertical.",'
            '"reasoning":"Encuadre vertical completo con óptica 35mm real y luz natural."}\n'
            'Example 2 (User: "crea un muñeco de un astronauta moderno", Profile: realism):\n'
            '{"positive_prompt":"Real studio product photograph of an upright collectible modern astronaut '
            "character figurine standing on a matte concrete surface. Unmistakable proportions with a sleek "
            "visor helmet, expressive sculpted details, articulated arms and legs, wearing a contemporary "
            "streetwear utility jacket and chunky sneakers over the suit. Tactile matte vinyl and fabric "
            "micro-textures with genuine surface imperfections, shot on 85mm macro DSLR lens, soft directional "
            'studio key light, natural contact shadow on the tabletop.",'
            '"negative_prompt":"ambiguous blob, deformed silhouette, blurry, cgi gloss, floating artifacts",'
            '"edit_instruction":"",'
            '"assistant_reply":"Generando fotografía de estudio de un muñeco coleccionable con silueta clara.",'
            '"reasoning":"Silueta coleccionable clara con textura física real y luz de estudio."}\n'
        )

        return (
            "You are the Lead Visual Prompt Engineer inside KRONOS STUDIO.\n"
            "Translate the user's request into ONE strict JSON object for ComfyUI running FLUX.1 Kontext Dev.\n"
            "Be concise and fast: do NOT write lengthy internal thoughts; output ONLY the JSON object immediately.\n\n"
            f"ACTIVE PROFILE: {profile.name} (`{profile.id}`)\n"
            f"PROFILE GUIDANCE:\n{profile.system_guidance}\n"
            f"STYLE DIRECTIVES: {profile.style_directives}\n"
            f"AVOID / NEGATIVE BASELINE: {profile.negative_directives}\n"
            f"TARGET CANVAS: {target_width}x{target_height} (already locked by the engine — do NOT change).\n\n"
            f"{mode_instructions}"
            f"{full_body_rule}"
            f"{few_shot}\n"
            "CRITICAL OUTPUT RULES:\n"
            "1. `positive_prompt` MUST be 100% ENGLISH visual description (50–110 words), concrete and specific.\n"
            "2. Never write Spanish in `positive_prompt` or `negative_prompt`.\n"
            "3. `assistant_reply` MUST be concise Spanish (1 sentence) describing what will be generated.\n"
            "4. `reasoning` MUST be 1 short Spanish sentence explaining visual choices.\n"
            "5. Output ONLY a single valid JSON object with NO markdown fences and NO extra text.\n\n"
            "REQUIRED JSON KEYS:\n"
            '{"positive_prompt":"...","negative_prompt":"...","edit_instruction":"...",'
            '"assistant_reply":"...","reasoning":"..."}'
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
        quality_preset: QualityPresetId | str | None = None,
        context_length: int | None = None,
    ) -> PromptPlan:
        """Translate user prompt (+ optional attached image) into a validated PromptPlan."""
        clean_prompt = user_prompt.strip()
        if not clean_prompt:
            raise ValueError("User prompt cannot be empty.")

        profile = get_profile(profile_id)
        preset = get_quality_preset(quality_preset)
        mode: Literal["t2i", "edit"] = "edit" if input_image_path is not None else "t2i"
        aspect_kind, is_full_body = detect_framing_intent(clean_prompt)
        default_w, default_h = preset.resolutions[aspect_kind]

        overrides = param_overrides or {}
        target_w = int(overrides.get("width") or default_w)
        target_h = int(overrides.get("height") or default_h)

        models = await client.list_models()
        model_meta = next((m for m in models if m.id == model_id), None)
        has_vision = bool(
            input_image_path is not None and model_meta is not None and model_meta.supports_vision
        )

        system_prompt = self.build_system_prompt(
            profile=profile,
            mode=mode,
            has_vision=has_vision,
            is_full_body=is_full_body,
            target_width=target_w,
            target_height=target_h,
        )

        messages: list[ChatMessageInput] = [
            ChatMessageInput(role="system", content=system_prompt)
        ]

        # Include compact recent thread context (up to last 4 turns) for iterative refinements
        for turn in (chat_history or [])[-4:]:
            role = turn.get("role")
            content = (turn.get("content") or "").strip()
            if role in ("user", "assistant") and content:
                messages.append(ChatMessageInput(role=role, content=content[:800]))

        user_instruction = clean_prompt
        if mode == "t2i" and profile.recommended_mode == "edit":
            user_instruction += (
                "\n[System note: no reference image attached; generate from scratch applying the profile style.]"
            )

        messages.append(
            ChatMessageInput(
                role="user",
                content=user_instruction,
                image_path=input_image_path if has_vision else None,
            )
        )

        # Native JSON grammar works cleanly on Ollama; LM Studio uses prompt-guided JSON to preserve thinking models
        use_json_mode = client.provider == "ollama"

        response = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.25,
            max_tokens=900,
            context_length=context_length,
            json_mode=use_json_mode,
        )

        total_duration_ms = response.duration_ms
        try:
            raw_obj = extract_json_object(response.content)
            return self._validate_plan(
                raw_obj=raw_obj,
                profile=profile,
                preset_id=preset.id,
                preset_steps=preset.steps,
                default_width=default_w,
                default_height=default_h,
                mode=mode,
                is_full_body=is_full_body,
                has_vision=has_vision,
                client_provider=client.provider,
                model_id=model_id,
                llm_duration_ms=total_duration_ms,
                context_length=response.context_length,
                llm_reasoning_extra=response.reasoning,
                param_overrides=overrides,
            )
        except (PromptTranslationError, ValidationError) as first_err:
            repair_messages = [
                ChatMessageInput(
                    role="system",
                    content=(
                        "Fix the previous output into ONE strictly valid JSON object with keys: "
                        "positive_prompt, negative_prompt, edit_instruction, assistant_reply, reasoning. "
                        "CRITICAL: `positive_prompt` MUST be a vivid, concrete visual description written "
                        "100% in ENGLISH (no Spanish words, no 'I will generate' / 'Generaré' meta-text). "
                        f"Active profile: {profile.name} ({profile.style_directives}). "
                        "Return ONLY the raw JSON object."
                    ),
                ),
                ChatMessageInput(
                    role="user",
                    content=(
                        f"Original user request: {clean_prompt}\n"
                        f"Error to fix: {first_err}\n"
                        f"Previous output:\n{response.content[:1800]}"
                    ),
                ),
            ]
            repair_resp = await client.chat(
                model_id=model_id,
                messages=repair_messages,
                temperature=0.15,
                max_tokens=900,
                context_length=context_length,
                json_mode=use_json_mode,
            )
            total_duration_ms += repair_resp.duration_ms
            try:
                repaired_obj = extract_json_object(repair_resp.content)
                return self._validate_plan(
                    raw_obj=repaired_obj,
                    profile=profile,
                    preset_id=preset.id,
                    preset_steps=preset.steps,
                    default_width=default_w,
                    default_height=default_h,
                    mode=mode,
                    is_full_body=is_full_body,
                    has_vision=has_vision,
                    client_provider=client.provider,
                    model_id=model_id,
                    llm_duration_ms=total_duration_ms,
                    context_length=repair_resp.context_length or response.context_length,
                    llm_reasoning_extra=response.reasoning,
                    param_overrides=overrides,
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
        preset_id: QualityPresetId,
        preset_steps: int,
        default_width: int,
        default_height: int,
        mode: Literal["t2i", "edit"],
        is_full_body: bool,
        has_vision: bool,
        client_provider: Literal["lmstudio", "ollama"],
        model_id: str,
        llm_duration_ms: int,
        context_length: int | None,
        llm_reasoning_extra: str,
        param_overrides: dict[str, Any],
    ) -> PromptPlan:
        positive = str(raw_obj.get("positive_prompt") or "").strip()
        if len(positive) < 12:
            raise PromptTranslationError("Missing or too-short `positive_prompt` in LLM JSON.")

        lang_issue = validate_english_visual_prompt(positive)
        if lang_issue is not None:
            raise PromptTranslationError(lang_issue)

        # Deterministic reinforcement for full-body framing and photographic realism
        lowered_pos = positive.lower()
        if is_full_body and not any(cue in lowered_pos for cue in FULL_BODY_ENGLISH_CUES):
            positive = (
                f"Wide vertical full-length head-to-toe shot with the entire body and feet fully visible "
                f"inside the frame, {positive}"
            )
            lowered_pos = positive.lower()

        if (
            profile.id == "realism"
            and mode == "t2i"
            and profile.realism_anchor
            and not any(cue in lowered_pos for cue in PHOTO_REALISM_CUES)
        ):
            positive = f"{positive.rstrip('.')}. {profile.realism_anchor}"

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
            reasoning = llm_reasoning_extra[:500]

        # Deterministic parameters: NEVER let small LLMs hallucinate 512x512 or 40 steps!
        raw_seed = param_overrides.get("seed")
        if raw_seed in (None, "", 0, -1):
            seed = _generate_seed()
        else:
            try:
                parsed_seed = int(raw_seed)
                seed = parsed_seed if parsed_seed > 0 else _generate_seed()
            except (TypeError, ValueError):
                seed = _generate_seed()

        default_guidance = (
            profile.defaults.guidance_edit if mode == "edit" else profile.defaults.guidance_t2i
        )

        # Respect explicit user overrides; otherwise use deterministic preset + inferred aspect
        width = param_overrides.get("width") or default_width
        height = param_overrides.get("height") or default_height
        steps = param_overrides.get("steps") or (
            max(preset_steps, profile.defaults.steps) if mode == "edit" else preset_steps
        )
        guidance = param_overrides.get("guidance") or default_guidance

        params = GenerationParams(
            width=width,
            height=height,
            steps=steps,
            guidance=guidance,
            seed=seed,
            sampler_name=str(param_overrides.get("sampler_name") or profile.defaults.sampler_name),
            scheduler=str(param_overrides.get("scheduler") or profile.defaults.scheduler),
            denoise=float(param_overrides.get("denoise") or profile.defaults.denoise),
        )

        return PromptPlan(
            mode=mode,
            profile_id=profile.id,
            positive_prompt=positive,
            negative_prompt=negative,
            edit_instruction=edit_instruction,
            assistant_reply=assistant_reply,
            reasoning=reasoning or f"Preset '{preset_id}' ({params.width}x{params.height}, {params.steps} pasos).",
            params=params,
            used_vision=has_vision,
            brain_provider=client_provider,
            brain_model=model_id,
            llm_duration_ms=llm_duration_ms,
            context_length=context_length,
        )
