"""Autonomous Audio-First director for social-media mini-series, educational videos, and tutorials.

Plans multi-topic, multi-scene episodes (hooks, narrated visual B-roll beats, and 0-VRAM graphic
cards with steps/bullets) so 30s-180s videos render 5x-10x faster than full diffusion video while
keeping 1080p visual crispness and exact voice-to-scene synchronization.
"""

from __future__ import annotations

import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.llm.agent_guard import (
    STATIC_IMAGE_INTENT_CUES,
    looks_like_english_only,
    looks_predominantly_english,
)
from backend.llm.base import BaseLLMClient, ChatMessageInput, LLMError
from backend.llm.prompt_translator import (
    extract_json_object,
    validate_english_visual_prompt,
)
from backend.llm.translation_bridge import LocalTranslationBridge

BeatKind = Literal["illustrated_motion", "graphic_card", "hero_video"]
CameraMotionKind = Literal["zoom_in", "zoom_out", "pan_left", "pan_right", "pan_up", "drift"]

_SERIES_STRONG_CUES: tuple[str, ...] = (
    "tutorial",
    "video educativo",
    "vídeo educativo",
    "contenido educativo",
    "educativo",
    "educativa",
    "video explicativo",
    "vídeo explicativo",
    "explicativo",
    "explicativa",
    "paso a paso",
    "guía completa",
    "guia completa",
    "mini serie",
    "miniserie",
    "episodio",
    "documental",
    "datos curiosos",
    "curiosidades sobre",
    "curiosidades de",
    "cómo funciona",
    "como funciona",
    "lección sobre",
    "leccion sobre",
    "clase sobre",
    "curso sobre",
    "hablando de varios",
    "hablando de muchas",
    "varios temas",
    "múltiples temas",
    "multiples temas",
    "explica ",
    "explicando ",
    "enséñame",
    "enseñame",
    "ensename",
    "resumen de",
    "historia de ",
    "top 3",
    "top 4",
    "top 5",
    "top 6",
    "top 7",
    "top 10",
    "3 pasos",
    "4 pasos",
    "5 pasos",
    "3 claves",
    "5 claves",
    "3 cosas",
    "5 cosas",
    "3 secretos",
    "5 secretos",
    "3 consejos",
    "5 consejos",
    "explainer video",
    "educational video",
    "tutorial video",
    "step by step",
    "mini series",
)

_PURE_CINEMA_OPT_OUT_CUES: tuple[str, ...] = (
    "solo wan",
    "animación completa",
    "animacion completa",
    "sin tarjetas",
    "solo cine",
    "toma continua",
    "plano secuencia",
)

_HERO_HOOK_CUES: tuple[str, ...] = (
    "mini serie",
    "miniserie",
    "episodio",
    "con gancho animado",
    "con escena animada",
    "apertura cinematográfica",
    "apertura cinematografica",
    "intro animada",
    "hero hook",
)

_VERTICAL_CUES: tuple[str, ...] = (
    "reels",
    "reel",
    "tiktok",
    "tik tok",
    "shorts",
    "short",
    "vertical",
    "9:16",
    "historias",
    "stories",
)

_HORIZONTAL_CUES: tuple[str, ...] = (
    "youtube",
    "horizontal",
    "16:9",
    "clase",
    "curso",
    "documental",
    "presentación",
    "presentacion",
)

_MINUTES_RE = re.compile(r"\b(?:(\d+(?:[.,]\d+)?)|un|uno|una|medio)\s*(?:minutos?|mins?\.?)\b", re.IGNORECASE)
_SECONDS_RE = re.compile(r"\b(\d+(?:[.,]\d+)?)\s*(?:segundos?|segs?\.?|seconds?|secs?\.?|s)\b", re.IGNORECASE)
_COUNT_ITEMS_RE = re.compile(
    r"\b(?:top\s+|en\s+)?(\d{1,2})\s*(?:pasos?|puntos?|claves?|cosas?|temas?|datos?|secretos?|consejos?|escenas?|cap[ií]tulos?|secciones?|razones?)\b",
    re.IGNORECASE,
)


class SeriesDirectorIntent(BaseModel):
    """Detected hybrid educational/tutorial/mini-series request."""

    enabled: bool = False
    format_kind: Literal["tutorial", "educational", "mini_series", "social_explainer"] = "educational"
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    target_duration_s: float = 35.0
    beat_count: int = 5
    include_hero_hook: bool = False
    wants_subtitles: bool = True
    wants_music: bool = True
    reason: str = ""


class SeriesBeat(BaseModel):
    """Single audio-driven beat inside a hybrid social series or educational episode."""

    index: int = Field(ge=1)
    kind: BeatKind = "illustrated_motion"
    title_es: str = ""
    narration_es: str = Field(min_length=3)
    bullets_es: list[str] = Field(default_factory=list)
    visual_prompt_en: str = ""
    camera_motion: CameraMotionKind = "zoom_in"


class SeriesPlan(BaseModel):
    """Complete episode blueprint: Spanish narration/cards + coherent English visual prompts."""

    series_title_es: str = Field(min_length=2)
    visual_style_en: str = "clean cinematic 35mm documentary photography, crisp lighting, rich colors"
    narrator_gender: Literal["female", "male", "neutral"] = "neutral"
    music_prompt_en: str = (
        "subtle modern ambient documentary underscore, soft warm synth pads and light pulse, "
        "no vocals, clean background bed"
    )
    wants_music: bool = True
    wants_subtitles: bool = True
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    assistant_reply_es: str = ""
    reasoning_es: str = ""
    beats: list[SeriesBeat] = Field(min_length=2)


def detect_series_or_educational_request(
    user_prompt: str,
    *,
    has_input_media: bool = False,
    has_mask: bool = False,
) -> SeriesDirectorIntent:
    """Detect when a chat prompt should run on the fast Audio-First hybrid series/tutorial engine."""
    raw = (user_prompt or "").strip()
    if not raw or has_input_media or has_mask:
        return SeriesDirectorIntent()

    # Strip quoted lines so spoken dialogue inside a cinema scene does not falsely trigger tutorial mode
    low = f" {re.sub(r'\"[^\"]*\"|“[^”]*”|«[^»]*»', ' ', raw.lower())} "
    if any(cue in low for cue in STATIC_IMAGE_INTENT_CUES):
        return SeriesDirectorIntent()
    if any(cue in low for cue in _PURE_CINEMA_OPT_OUT_CUES):
        return SeriesDirectorIntent()

    # Require explicit educational/tutorial/series/multi-topic cue (never hijack pure cinema scenes!)
    matched_cue = next((cue for cue in _SERIES_STRONG_CUES if cue in low), None)
    if not matched_cue:
        return SeriesDirectorIntent()

    # Format classification
    if any(k in low for k in ("tutorial", "paso a paso", "guía", "guia", "curso", "cómo funciona", "como funciona")):
        fmt: Literal["tutorial", "educational", "mini_series", "social_explainer"] = "tutorial"
    elif any(k in low for k in ("mini serie", "miniserie", "episodio", "capítulo", "capitulo")):
        fmt = "mini_series"
    elif any(k in low for k in ("reels", "tiktok", "tik tok", "shorts", "top ", "datos curiosos", "curiosidades")):
        fmt = "social_explainer"
    else:
        fmt = "educational"

    # Aspect ratio (social vertical vs YouTube/tutorial horizontal)
    wants_vertical = any(k in low for k in _VERTICAL_CUES) and "youtube" not in low.replace("youtube shorts", "")
    wants_horizontal = any(k in low for k in _HORIZONTAL_CUES)
    if wants_vertical and not (wants_horizontal and "shorts" not in low):
        aspect: Literal["16:9", "9:16"] = "9:16"
    else:
        aspect = "16:9"

    # Duration & beat count estimation
    total_s = 0.0
    m_min = _MINUTES_RE.search(low)
    if m_min:
        num = m_min.group(1)
        if num:
            total_s += float(num.replace(",", ".")) * 60.0
        elif "medio" in m_min.group(0).lower():
            total_s += 30.0
        else:
            total_s += 60.0
    m_sec = _SECONDS_RE.search(low)
    if m_sec:
        total_s += float(m_sec.group(1).replace(",", "."))

    m_items = _COUNT_ITEMS_RE.search(low)
    explicit_items = int(m_items.group(1)) if m_items else 0

    if explicit_items >= 2:
        # Intro/hook + N items + concise outro, capped cleanly at 10 beats
        beat_count = max(3, min(10, explicit_items + 2))
        target_s = total_s if total_s >= 12.0 else float(beat_count * 6.0)
    elif total_s >= 15.0:
        beat_count = max(3, min(12, round(total_s / 6.5)))
        target_s = min(180.0, total_s)
    else:
        beat_count = 5
        target_s = 32.0

    wants_no_subs = any(k in low for k in ("sin subtítulos", "sin subtitulos", "no subtítulos", "no subtitulos"))
    wants_no_music = any(k in low for k in ("sin música", "sin musica", "solo voz", "sin banda sonora"))
    include_hero = any(k in low for k in _HERO_HOOK_CUES) and "sin wan" not in low and "ligero" not in low

    return SeriesDirectorIntent(
        enabled=True,
        format_kind=fmt,
        aspect_ratio=aspect,
        target_duration_s=round(target_s, 1),
        beat_count=beat_count,
        include_hero_hook=include_hero,
        wants_subtitles=not wants_no_subs,
        wants_music=not wants_no_music,
        reason=(
            f"Auto Híbrido ({fmt} · {beat_count} bloques · {aspect} · Audio-First bajo consumo)"
        ),
    )


def _detect_narrator_gender(user_prompt: str) -> Literal["female", "male", "neutral"]:
    low = f" {(user_prompt or '').lower()} "
    if any(k in low for k in ("narradora", "voz femenina", "voz de mujer", "presentadora", "profesora")):
        return "female"
    if any(k in low for k in ("narrador", "voz masculina", "voz de hombre", "presentador", "profesor")):
        return "male"
    return "neutral"


def _sanitize_narration_es(text: str) -> str:
    cleaned = re.sub(
        r"\[[^\]]+\]|\([^)]*(?:música|musica|pausa|efecto|voz|plano)[^)]*\)",
        " ",
        text,
        flags=re.IGNORECASE,
    )
    # Replace em-dashes/semicolons that can trigger early pauses or skips in Spanish TTS
    cleaned = re.sub(r"\s*[—–]\s*", ", ", cleaned)
    cleaned = cleaned.replace(";", ",")
    cleaned = re.sub(r"\s+", " ", cleaned).strip().strip('"\'«»')
    # Keep each narration beat concise (<= 20 words) so Spanish TTS stays crisp and unclipped
    tokens = cleaned.split(" ")
    if len(tokens) > 20:
        clipped = " ".join(tokens[:20]).rstrip(",:")
        if not clipped.endswith((".", "!", "?")):
            clipped += "."
        cleaned = clipped
    return cleaned


def _trim_word_boundary(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut or clean[:max_chars]


_CAMERAS: tuple[CameraMotionKind, ...] = ("zoom_in", "pan_right", "zoom_out", "pan_left", "drift", "pan_up")


async def plan_series_episode(
    *,
    client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: SeriesDirectorIntent,
    context_length: int | None = None,
    translation_bridge: LocalTranslationBridge | None = None,
) -> SeriesPlan:
    """Use the local LLM to plan a cohesive Audio-First multi-topic episode blueprint."""
    n = max(3, min(12, int(intent.beat_count)))
    words_per_beat = max(9, min(16, round((intent.target_duration_s / max(n, 1)) * 2.1)))
    narrator_gender = _detect_narrator_gender(user_prompt)

    card_guidance = (
        "Use `kind: \"graphic_card\"` for 1-2 structured beats (such as a clean title/overview card "
        "or step-by-step summary with 2-4 short Spanish bullets in `bullets_es`), and use "
        "`kind: \"illustrated_motion\"` for all rich visual scenarios, environments, demonstrations, "
        "and B-roll scenes."
        if intent.format_kind in ("tutorial", "educational")
        else (
            "Use `kind: \"illustrated_motion\"` for almost all story/topic scenes, and at most 1 "
            "`kind: \"graphic_card\"` if a chapter title or takeaway summary fits naturally."
        )
    )
    hero_guidance = (
        "Set Beat 1 `kind` to `\"hero_video\"` for an eye-catching animated opening hook."
        if intent.include_hero_hook
        else "Do NOT use `hero_video` — use ONLY `illustrated_motion` and `graphic_card` for ultra-fast low-VRAM rendering."
    )

    system_prompt = (
        "You are the Executive Showrunner & Educational Video Director inside KRONOS STUDIO.\n"
        f"Plan a cohesive {n}-beat {intent.format_kind} video episode (~{int(intent.target_duration_s)}s, "
        f"aspect {intent.aspect_ratio}) matching EVERY topic, step, or scenario the user asked for.\n"
        f"{card_guidance}\n"
        f"{hero_guidance}\n\n"
        "STRICT RULES:\n"
        f"1. Create EXACTLY {n} ordered beats (index 1..{n}) flowing naturally from Hook -> Main Topics/Scenes -> Closing.\n"
        f"2. `narration_es` MUST be natural, punchy spoken SPANISH ({words_per_beat} words max, "
        "1-2 short clear sentences using ONLY commas and periods — NO em-dashes, NO brackets, NO markdown).\n"
        "3. `title_es` MUST be a punchy short SPANISH header (2-5 words, max 38 chars) for that beat.\n"
        "4. For `graphic_card` beats, `bullets_es` MUST contain 2-4 crisp SPANISH points (max 44 chars each); "
        "for `illustrated_motion` beats, `bullets_es` can be empty `[]`.\n"
        "5. `visual_prompt_en` MUST be 30-60 words of vivid, concrete 100% ENGLISH visual photography/cinematography "
        "describing the exact scene, environment, subject, lighting, and camera framing for that beat — "
        "NEVER include on-screen text, captions, watermarks, or Spanish words in `visual_prompt_en`.\n"
        "6. Keep a unified `visual_style_en` palette/look across all beats while changing scenarios cleanly as topics progress.\n"
        "7. `music_prompt_en` MUST be a concise English instrumental underscore prompt (no vocals).\n"
        "8. Output ONLY ONE valid JSON object with NO markdown fences and NO extra commentary.\n\n"
        "REQUIRED JSON SCHEMA:\n"
        '{"series_title_es":"<short Spanish title>","visual_style_en":"<unified English look & lighting>",'
        '"music_prompt_en":"<English instrumental background music description>",'
        '"assistant_reply_es":"<1 concise Spanish sentence summarizing the planned episode>",'
        '"reasoning_es":"<1 short Spanish sentence explaining structure & pacing>",'
        '"beats":[{"index":1,"kind":"illustrated_motion|graphic_card|hero_video",'
        '"title_es":"<short Spanish header>","narration_es":"<natural Spanish voiceover>",'
        '"bullets_es":["<optional bullet>"],"visual_prompt_en":"<concrete English visual scene>",'
        '"camera_motion":"zoom_in|zoom_out|pan_left|pan_right|pan_up|drift"}]}'
    )

    user_msg = user_prompt.strip()
    if (
        translation_bridge is not None
        and translation_bridge.detect_capabilities().get("available")
        and not looks_like_english_only(user_msg)
    ):
        en_hint, _ = await translation_bridge.es_to_en(user_msg)
        if en_hint and en_hint != user_msg:
            user_msg = f"Original Spanish request: {user_msg}\nEnglish reference brief: {en_hint}"

    messages = [
        ChatMessageInput(role="system", content=system_prompt),
        ChatMessageInput(role="user", content=user_msg),
    ]
    use_json_mode = client.provider == "ollama"
    token_budget = min(3072, max(1200, n * 240))

    raw_obj: dict[str, Any] | None = None
    try:
        resp = await client.chat(
            model_id=model_id,
            messages=messages,
            temperature=0.35,
            max_tokens=token_budget,
            context_length=context_length,
            json_mode=use_json_mode,
        )
        raw_obj = extract_json_object(resp.content)
    except (LLMError, ValueError):
        raw_obj = None

    beats_out: list[SeriesBeat] = []
    style_en = "clean cinematic 35mm documentary photography, crisp lighting, rich natural colors, shallow depth of field"
    series_title = "Episodio KRONOS"
    music_en = (
        "modern warm ambient documentary underscore, soft analog synth pads and subtle rhythmic pulse, "
        "instrumental only, no vocals"
    )
    reply_es = ""
    reasoning_es = ""

    if isinstance(raw_obj, dict):
        series_title = str(raw_obj.get("series_title_es") or "").strip()[:70] or series_title
        style_cand = str(raw_obj.get("visual_style_en") or "").strip()
        if style_cand and validate_english_visual_prompt(style_cand) is None:
            style_en = style_cand[:260]
        mus_cand = str(raw_obj.get("music_prompt_en") or "").strip()
        if mus_cand and validate_english_visual_prompt(mus_cand) is None:
            music_en = mus_cand[:240]
        reply_es = str(raw_obj.get("assistant_reply_es") or "").strip()
        reasoning_es = str(raw_obj.get("reasoning_es") or "").strip()

        raw_beats = raw_obj.get("beats")
        if isinstance(raw_beats, list):
            for idx_b, item in enumerate(raw_beats[:n], start=1):
                if not isinstance(item, dict):
                    continue
                narration = _sanitize_narration_es(str(item.get("narration_es") or ""))
                if len(narration) < 4:
                    continue
                kind_raw = str(item.get("kind") or "illustrated_motion").strip().lower()
                if kind_raw not in ("illustrated_motion", "graphic_card", "hero_video"):
                    kind_raw = "illustrated_motion"
                if kind_raw == "hero_video" and (not intent.include_hero_hook or idx_b > 1):
                    kind_raw = "illustrated_motion"
                cam_raw = str(item.get("camera_motion") or "").strip().lower()
                if cam_raw not in _CAMERAS:
                    cam_raw = _CAMERAS[(idx_b - 1) % len(_CAMERAS)]

                title = _trim_word_boundary(str(item.get("title_es") or f"Parte {idx_b}"), 44)
                raw_bullets = item.get("bullets_es")
                bullets: list[str] = []
                if isinstance(raw_bullets, list):
                    bullets = [_trim_word_boundary(str(b), 52) for b in raw_bullets if str(b).strip()][:4]
                if kind_raw == "graphic_card" and not bullets:
                    # Derive concise visual bullets from narration sentences when card forgot bullets
                    parts = [p.strip() for p in re.split(r"[.;:]+", narration) if len(p.strip()) >= 6]
                    bullets = [_trim_word_boundary(p, 52) for p in parts[:3]] or [title]

                vis_en = str(item.get("visual_prompt_en") or "").strip()
                if not vis_en or validate_english_visual_prompt(vis_en) is not None:
                    if translation_bridge is not None and translation_bridge.detect_capabilities().get("available"):
                        tr_vis, _ = await translation_bridge.es_to_en(f"{title}. {narration}")
                        vis_en = f"Cinematic editorial scene illustrating {tr_vis}, {style_en}, clean frame with no text."
                    else:
                        vis_en = f"Cinematic editorial visual scene for chapter {idx_b}, {style_en}, clean frame with no text."
                elif style_en.split(",")[0].lower() not in vis_en.lower():
                    vis_en = f"{vis_en.rstrip('.')}. {style_en}, clean frame with no text or captions."

                beats_out.append(
                    SeriesBeat(
                        index=idx_b,
                        kind=kind_raw,  # type: ignore[arg-type]
                        title_es=title,
                        narration_es=narration,
                        bullets_es=bullets,
                        visual_prompt_en=vis_en,
                        camera_motion=cam_raw,  # type: ignore[arg-type]
                    )
                )

    # Deterministic safe fallback if local LLM failed to produce >= 2 valid beats
    if len(beats_out) < 2:
        topic_short = re.sub(r"\s+", " ", user_prompt.strip())[:80]
        beats_out = [
            SeriesBeat(
                index=1,
                kind="graphic_card",
                title_es="Introducción",
                narration_es=f"Hoy exploramos paso a paso: {topic_short}.",
                bullets_es=["Concepto principal", "Escenarios clave", "Resumen práctico"],
                visual_prompt_en=f"Modern sleek studio presentation backdrop, {style_en}, no text.",
                camera_motion="zoom_in",
            ),
            SeriesBeat(
                index=2,
                kind="illustrated_motion",
                title_es="Desarrollo",
                narration_es="Veamos cómo se construye cada elemento en la práctica con claridad y detalle.",
                bullets_es=[],
                visual_prompt_en=f"Detailed cinematic demonstration scene, {style_en}, clean frame with no text.",
                camera_motion="pan_right",
            ),
            SeriesBeat(
                index=3,
                kind="illustrated_motion",
                title_es="Conclusión",
                narration_es="Aplicando estos principios lograrás resultados claros y profesionales.",
                bullets_es=[],
                visual_prompt_en=f"Inspiring closing wide cinematic view, golden lighting, {style_en}, no text.",
                camera_motion="zoom_out",
            ),
        ]

    # Ensure every narration line is in Spanish (translate if an English-only model replied in English)
    if translation_bridge is not None and translation_bridge.detect_capabilities().get("available"):
        for beat in beats_out:
            if looks_like_english_only(beat.narration_es) or looks_predominantly_english(beat.narration_es):
                es_nar, _ = await translation_bridge.en_to_es(beat.narration_es)
                if es_nar:
                    beat.narration_es = _sanitize_narration_es(es_nar)
            if beat.title_es and (looks_like_english_only(beat.title_es) or looks_predominantly_english(beat.title_es)):
                es_t, _ = await translation_bridge.en_to_es(beat.title_es)
                if es_t:
                    beat.title_es = es_t[:48]
        if reply_es and (looks_like_english_only(reply_es) or looks_predominantly_english(reply_es)):
            reply_es, _ = await translation_bridge.en_to_es(reply_es)
        if reasoning_es and (looks_like_english_only(reasoning_es) or looks_predominantly_english(reasoning_es)):
            reasoning_es, _ = await translation_bridge.en_to_es(reasoning_es)

    if not reply_es or looks_predominantly_english(reply_es):
        reply_es = (
            f"Episodio '{series_title}' listo en {len(beats_out)} bloques sincronizados con voz, "
            f"escenarios visuales y gráficos ({intent.aspect_ratio})."
        )
    if not reasoning_es or looks_predominantly_english(reasoning_es):
        reasoning_es = (
            f"Flujo híbrido Audio-First ({len(beats_out)} bloques): narración primero, visuales "
            "ajustados al milisegundo con consumo mínimo de VRAM."
        )

    # Guarantee beat indices are strictly 1..K
    for idx_i, b in enumerate(beats_out, start=1):
        b.index = idx_i

    return SeriesPlan(
        series_title_es=series_title,
        visual_style_en=style_en,
        narrator_gender=narrator_gender,
        music_prompt_en=music_en,
        wants_music=intent.wants_music,
        wants_subtitles=intent.wants_subtitles,
        aspect_ratio=intent.aspect_ratio,
        assistant_reply_es=reply_es,
        reasoning_es=reasoning_es,
        beats=beats_out,
    )
