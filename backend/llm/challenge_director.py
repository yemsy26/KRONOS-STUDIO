"""Cinematic Viral Challenge Director (`Reto Viral Pro` for Facebook Reels, TikTok & YouTube).

Upgrades the proven retention psychology of `Paradoja Infinita` (hook at 0.0s, escalating difficulty,
5..1 countdown, clear reveal, anti-repetition history, Meta-safe organic copy without engagement bait)
into 1080p photorealistic TV game-show / mystery challenges rendered with Z-Image-Turbo + F5-TTS.
"""

from __future__ import annotations

import json
import re
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.series_bible import SeriesEpisode, slugify_entity_name
from backend.llm.base import BaseLLMClient, ChatMessageInput
from backend.llm.chat_story_director import CreativeFormatId
from backend.llm.series_director import strip_production_directives_for_script

ChallengeCategory = Literal[
    "detective_mystery",
    "survival_doors",
    "visual_spot",
    "cinema_quiz",
    "visual_riddle",
    "mixed",
]

_CHALLENGE_STRONG_RE = re.compile(
    r"\b("
    r"reto\s+viral|retos\s+virales|reto\s+(?:de\s+)?(?:misterio|l[oó]gica|mente|trivia|memoria|supervivencia|facebook|detective|inteligencia)|"
    r"desaf[ií]o\s+(?:viral|mental|de\s+l[oó]gica|detective)|"
    r"acertijo(?:s)?\s+(?:viral|trampa|de\s+misterio|visual|para\s+facebook|para\s+reels|dif[ií]cil|en\s+video)|"
    r"trivia\s+(?:viral|r[aá]pida|cinematogr[aá]fica|en\s+video|para\s+facebook)|"
    r"mito\s+o\s+verdad|verdadero\s+o\s+falso|"
    r"3\s+puertas|tres\s+puertas|dilema\s+de\s+supervivencia|cu[aá]l\s+puerta|"
    r"qu[eé]\s+est[aá]\s+mal\s+en\s+(?:la|esta)\s+(?:imagen|escena|foto)|"
    r"encuentra\s+(?:el\s+error|al\s+intruso|la\s+pista)|"
    r"marat[oó]n\s+de\s+(?:retos|acertijos|trivia)|"
    r"paradoja\s+(?:infinita|visual)"
    r")\b",
    re.IGNORECASE,
)

_DETECTIVE_RE = re.compile(r"\b(detective|crimen|misterio|asesin|sospechos|pista|coartada|culpable|robo)\b", re.IGNORECASE)
_DOORS_RE = re.compile(r"\b(puertas?|escapa(?:r)?|supervivencia|trampa|sobrevivir|dilema)\b", re.IGNORECASE)
_SPOT_RE = re.compile(r"\b(est[aá]\s+mal|error|imposible|anomal[ií]a|intruso|diferencia)\b", re.IGNORECASE)
_QUIZ_RE = re.compile(r"\b(trivia|cultura\s+general|mito\s+o\s+verdad|verdadero\s+o\s+falso|quiz|preguntas?)\b", re.IGNORECASE)
_RIDDLE_RE = re.compile(r"\b(acertijo|paradoja|pensamiento\s+lateral|adivinanza|l[oó]gica)\b", re.IGNORECASE)

_LANDSCAPE_RE = re.compile(r"\b(youtube|horizontal|16\s*:\s*9|panor[aá]mic|in-?stream)\b", re.IGNORECASE)
_LONG_RE = re.compile(r"\b(largo|monetiz|marat[oó]n|60\s*s|65\s*s|un\s+minuto|1\s+min)\b", re.IGNORECASE)
_MINUTES_RE = re.compile(r"\b(\d{1,2})\s*(?:minutos?|mins?)\b", re.IGNORECASE)
_ROUNDS_RE = re.compile(r"\b(\d{1,2})\s*(?:retos?|niveles?|rondas?|preguntas?|acertijos?|casos?)\b", re.IGNORECASE)
_NO_MUSIC_RE = re.compile(r"\b(sin\s+m[uú]sica|sin\s+fondo\s+musical|solo\s+voz|no\s+music)\b", re.IGNORECASE)
_WANT_MUSIC_RE = re.compile(r"\b(con\s+m[uú]sica|m[uú]sica\s+de\s+(?:tensi[oó]n|concurso|suspenso|fondo)|banda\s+sonora)\b", re.IGNORECASE)

# Meta anti-engagement-bait scrubber (keeps Facebook organic reach unpenalized)
_META_BAIT_RE = re.compile(
    r"\b(comenta\s+ya|deja\s+tu\s+comentario|dale\s+like|comparte\s+esto|etiqueta\s+a\s+tu|s[ií]gueme\s+ya)\b",
    re.IGNORECASE,
)


class ChallengeIntent(BaseModel):
    """Detected intent for a `Reto Viral Pro` video."""

    enabled: bool = False
    category: ChallengeCategory = "mixed"
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    target_rounds: int = 3
    countdown_s: int = 5
    wants_music: bool = False
    reason: str = ""


class ChallengeRound(BaseModel):
    """One self-contained cinematic round (Question + Visual Scene + 5..1 Countdown + Answer Reveal)."""

    index: int = 1
    difficulty_es: Literal["FÁCIL", "MEDIO", "DIFÍCIL", "EXPERTO"] = "FÁCIL"
    badge_es: str = "RETO"
    question_screen_es: str
    question_narration_es: str
    options: list[str] = Field(default_factory=list)  # Optional 2–3 crisp choices (e.g. ["A) ...", "B) ...", "C) ..."])
    correct_option_index: int | None = None  # 0-based index into `options` when multiple choice
    answer_short_es: str
    reveal_narration_es: str
    visual_prompt_en: str
    countdown_s: int = 5


class ChallengePlan(BaseModel):
    """Full structured `Reto Viral Pro` production plan + Meta-safe Facebook copy."""

    title_es: str
    series_slug: str = ""
    episode_number: int = 1
    category: ChallengeCategory = "mixed"
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    hook_es: str
    outro_es: str
    rounds: list[ChallengeRound] = Field(default_factory=list)
    facebook_title_es: str = ""
    facebook_description_es: str = ""
    facebook_hashtags: list[str] = Field(default_factory=list)
    music_prompt_en: str = ""
    assistant_reply_es: str = ""
    reasoning_es: str = ""


def detect_viral_challenge_request(
    user_prompt: str,
    *,
    force_format: CreativeFormatId = "auto",
    has_input_media: bool = False,
    has_mask: bool = False,
) -> ChallengeIntent:
    """Detect whether the user asked for a `Reto Viral Pro` video (Facebook Reels/TikTok/YouTube)."""
    raw = (user_prompt or "").strip()
    if force_format in ("image", "social_photo", "avatar_studio", "cine_video", "series_tutorial", "chat_story"):
        return ChallengeIntent(enabled=False)

    explicit = force_format == "viral_challenge"
    matched = bool(_CHALLENGE_STRONG_RE.search(raw))
    if not explicit and (not matched or has_input_media or has_mask):
        return ChallengeIntent(enabled=False)

    if _DETECTIVE_RE.search(raw):
        cat: ChallengeCategory = "detective_mystery"
    elif _DOORS_RE.search(raw):
        cat = "survival_doors"
    elif _SPOT_RE.search(raw):
        cat = "visual_spot"
    elif _QUIZ_RE.search(raw):
        cat = "cinema_quiz"
    elif _RIDDLE_RE.search(raw):
        cat = "visual_riddle"
    else:
        cat = "mixed"

    aspect: Literal["9:16", "16:9"] = "16:9" if _LANDSCAPE_RE.search(raw) else "9:16"

    rounds = 3
    m_rounds = _ROUNDS_RE.search(raw)
    m_mins = _MINUTES_RE.search(raw)
    if m_rounds:
        rounds = max(1, min(15, int(m_rounds.group(1))))
    elif m_mins:
        mins = max(1, min(10, int(m_mins.group(1))))
        # ~16s per cinematic round -> 1 min = 4 rounds, 3 min = 10 rounds, 5+ min = up to 15 rounds
        rounds = max(3, min(15, round((mins * 60) / 16.5)))
    elif _LONG_RE.search(raw):
        rounds = 5
    elif cat in ("detective_mystery", "survival_doors") and not re.search(r"\b(3|tres|varios|niveles)\b", raw, re.IGNORECASE):
        rounds = 2

    wants_music = bool(_WANT_MUSIC_RE.search(raw)) and not bool(_NO_MUSIC_RE.search(raw))
    reason = (
        f"Reto Viral Pro ({cat}, {rounds} rondas, {aspect})"
        if explicit
        else f"Reto Viral detectado automáticamente ({cat}, {rounds} rondas, {aspect})"
    )
    return ChallengeIntent(
        enabled=True,
        category=cat,
        aspect_ratio=aspect,
        target_rounds=rounds,
        countdown_s=5,
        wants_music=wants_music,
        reason=reason,
    )


def _extract_json_object(raw_text: str) -> dict[str, Any] | None:
    text = (raw_text or "").strip()
    if not text:
        return None
    fenced = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, re.DOTALL | re.IGNORECASE)
    if fenced:
        text = fenced.group(1)
    else:
        start = text.find("{")
        end = text.rfind("}")
        if start != -1 and end > start:
            text = text[start : end + 1]
    try:
        parsed = json.loads(text)
    except ValueError:
        return None
    return parsed if isinstance(parsed, dict) else None


def _sanitize_meta_copy(text: str) -> str:
    clean = _META_BAIT_RE.sub("", text or "")
    return re.sub(r"\s+", " ", clean).strip()


def _difficulty_for_index(idx: int, total: int) -> Literal["FÁCIL", "MEDIO", "DIFÍCIL", "EXPERTO"]:
    if total <= 1:
        return "EXPERTO"
    ratio = idx / float(max(1, total - 1))
    if ratio < 0.34:
        return "FÁCIL"
    if ratio < 0.67:
        return "MEDIO"
    if ratio < 0.90:
        return "DIFÍCIL"
    return "EXPERTO"


def _normalize_rounds(raw_rounds: list[dict[str, Any]], *, default_cd: int = 5) -> list[ChallengeRound]:
    out: list[ChallengeRound] = []
    valid_raw = [r for r in raw_rounds if isinstance(r, dict)]
    total = len(valid_raw)
    for i, r in enumerate(valid_raw[:15]):
        q_screen = re.sub(r"\s+", " ", str(r.get("question_screen_es") or r.get("question") or "").strip())[:140]
        q_narr = re.sub(r"\s+", " ", str(r.get("question_narration_es") or q_screen).strip())[:240]
        ans_short = re.sub(r"\s+", " ", str(r.get("answer_short_es") or r.get("answer") or "").strip())[:95]
        rev_narr = re.sub(r"\s+", " ", str(r.get("reveal_narration_es") or ans_short).strip())[:240]
        if not q_screen or not ans_short:
            continue

        raw_opts = r.get("options")
        opts: list[str] = []
        if isinstance(raw_opts, list):
            for o in raw_opts[:3]:
                s = re.sub(r"\s+", " ", str(o or "").strip())[:52]
                if s:
                    opts.append(s)

        corr_idx: int | None = None
        if opts:
            raw_ci = r.get("correct_option_index")
            if isinstance(raw_ci, int) and 0 <= raw_ci < len(opts):
                corr_idx = raw_ci
            else:
                low_ans = ans_short.lower()
                for oi, opt in enumerate(opts):
                    if low_ans in opt.lower() or opt.lower() in low_ans:
                        corr_idx = oi
                        break
                if corr_idx is None:
                    corr_idx = 0

        raw_diff = str(r.get("difficulty_es") or "").strip().upper()
        diff: Literal["FÁCIL", "MEDIO", "DIFÍCIL", "EXPERTO"] = (
            raw_diff  # type: ignore[assignment]
            if raw_diff in ("FÁCIL", "MEDIO", "DIFÍCIL", "EXPERTO")
            else _difficulty_for_index(i, total)
        )
        badge = re.sub(r"\s+", " ", str(r.get("badge_es") or "RETO").strip().upper())[:22]
        v_prompt = str(r.get("visual_prompt_en") or "").strip()[:320]
        if len(v_prompt) < 25:
            v_prompt = (
                "dramatic cinematic 8k photography of a mysterious atmospheric vintage study room with warm "
                "amber rim light and deep shadows, shallow depth of field, ultra realistic, no text, no letters"
            )
        cd = default_cd
        try:
            if r.get("countdown_s") is not None:
                cd = max(3, min(7, int(r["countdown_s"])))
        except (TypeError, ValueError):
            cd = default_cd

        out.append(
            ChallengeRound(
                index=len(out) + 1,
                difficulty_es=diff,
                badge_es=badge,
                question_screen_es=q_screen,
                question_narration_es=q_narr,
                options=opts,
                correct_option_index=corr_idx,
                answer_short_es=ans_short,
                reveal_narration_es=rev_narr,
                visual_prompt_en=v_prompt,
                countdown_s=cd,
            )
        )
    return out


def _fallback_challenge_plan(intent: ChallengeIntent, episode_number: int = 1) -> ChallengePlan:
    bank: list[dict[str, Any]] = [
        {
            "difficulty_es": "FÁCIL",
            "badge_es": "3 PUERTAS",
            "question_screen_es": "¿Qué puerta te salva? A) Lava · B) León sin comer 3 meses · C) Rayos",
            "question_narration_es": "Nivel uno. Estás atrapado frente a tres puertas: fuego líquido, un león que lleva tres meses sin comer o trampas de alto voltaje. ¿Cuál eliges?",
            "options": ["A) Puerta de lava", "B) León sin comer 3 meses", "C) Trampa eléctrica"],
            "correct_option_index": 1,
            "answer_short_es": "B) El león lleva 3 meses sin comer",
            "reveal_narration_es": "La respuesta es la B. Un león que lleva tres meses sin comer ya no está vivo, así que puedes pasar tranquilo.",
            "visual_prompt_en": "dramatic cinematic wide shot of three ancient stone doors in a dark torch-lit subterranean chamber, glowing amber lava crack on left door, shadow silhouette center door, blue electric sparks right door, photorealistic 8k film still, no text",
        },
        {
            "difficulty_es": "MEDIO",
            "badge_es": "DETECTIVE",
            "question_screen_es": "Roban un reloj el domingo. El mayordomo dice: 'Estaba recogiendo el correo'. ¿Miente?",
            "question_narration_es": "Nivel dos, modo detective. Un reloj desaparece un domingo por la mañana. El mayordomo asegura que solo salió a recoger el correo postal. ¿Por qué lo descubrieron al instante?",
            "options": ["A) No hay correo en domingo", "B) El reloj era falso", "C) Estaba lloviendo"],
            "correct_option_index": 0,
            "answer_short_es": "A) Los domingos no reparten correo",
            "reveal_narration_es": "Exacto, es la A. Los domingos no hay reparto de correo postal, así que su coartada cayó en un segundo.",
            "visual_prompt_en": "cinematic moody film still of an opulent vintage wooden mansion foyer with a grandfather clock, dramatic golden shaft of sunlight through tall window, noir detective mystery atmosphere, 8k photorealistic, no text",
        },
        {
            "difficulty_es": "EXPERTO",
            "badge_es": "MITO O VERDAD",
            "question_screen_es": "Un día en Venus dura más que un año completo en Venus. ¿Mito o Verdad?",
            "question_narration_es": "Nivel experto. Un solo día en el planeta Venus dura más tiempo que un año completo dando la vuelta al Sol. ¿Mito o verdad?",
            "options": ["VERDADERO", "FALSO"],
            "correct_option_index": 0,
            "answer_short_es": "VERDADERO (243 días vs 225)",
            "reveal_narration_es": "Es totalmente verdadero. Venus gira tan lento sobre su eje que tarda doscientos cuarenta y tres días terrestres en dar una vuelta, más que su año de doscientos veinticinco días.",
            "visual_prompt_en": "breathtaking cinematic space photography of planet Venus glowing in golden swirling clouds against deep starry cosmos, warm dramatic rim light from the sun, NASA IMAX 8k realism, no text",
        },
    ]
    picked = bank[: max(1, min(len(bank), intent.target_rounds))]
    rounds = _normalize_rounds(picked, default_cd=intent.countdown_s)
    title = "3 Retos Que Engañan a Casi Todos"
    return ChallengePlan(
        title_es=title,
        series_slug=slugify_entity_name(title),
        episode_number=episode_number,
        category=intent.category,
        aspect_ratio=intent.aspect_ratio,
        hook_es="Solo uno de cada diez supera el nivel experto antes de que termine el reloj.",
        outro_es="¿Lograste acertar los tres antes del cero? La próxima ronda sube la dificultad.",
        rounds=rounds,
        facebook_title_es=title,
        facebook_description_es="¿En qué nivel te detuviste o superaste los tres antes del cero?",
        facebook_hashtags=["#RetoMental", "#Acertijos", "#Curiosidades", "#Logica", "#Reels"],
        music_prompt_en=(
            "modern tv quiz show subtle suspense pulse, clean dark minimal bass, no vocals"
            if intent.wants_music
            else ""
        ),
        assistant_reply_es="Reto Viral Pro listo con escenas cinematográficas, cuenta regresiva sincronizada y copy para Facebook.",
        reasoning_es="Retos escalonados en dificultad con revelación lógica y copy orgánico seguro para Meta.",
    )


async def plan_viral_challenge(
    *,
    llm_client: BaseLLMClient,
    model_id: str,
    user_prompt: str,
    intent: ChallengeIntent,
    prior_episodes: list[SeriesEpisode] | None = None,
) -> ChallengePlan:
    """Plan an original, high-retention cinematic viral challenge episode avoiding previous puzzles."""
    clean_prompt = strip_production_directives_for_script(user_prompt) or user_prompt.strip()
    prior_list = prior_episodes or []
    ep_num = (max(e.episode_number for e in prior_list) + 1) if prior_list else 1

    avoid_lines = ""
    if prior_list:
        seen = []
        for ep in prior_list[-12:]:
            seen.append(ep.episode_title)
            seen.extend(ep.covered_points[:3])
        avoid_txt = "; ".join(s for s in seen if s)[:700]
        avoid_lines = f"\nNEVER REPEAT ANY OF THESE PREVIOUS CHALLENGES/QUESTIONS:\n{avoid_txt}\n"

    cat_guide = {
        "detective_mystery": "Gripping visual detective mysteries with a clever logical clue visible or implied in a rich photorealistic scene.",
        "survival_doors": "High-stakes 3-doors / 3-choices survival dilemmas where ONE choice has a brilliant logical loophole.",
        "visual_spot": "Mind-bending 'what is wrong / impossible in this scenario' visual-logic tests escalating from FÁCIL to EXPERTO.",
        "cinema_quiz": "Surprising high-curiosity Trivia (A/B/C) or Myth vs Truth (VERDADERO/FALSO) with unforgettable jaw-dropping facts.",
        "visual_riddle": "Clever adult lateral-thinking riddles and paradoxes illustrated with atmospheric cinematic scenes.",
        "mixed": "High-retention mix escalating across levels: Level 1 quick warm-up (3 doors or trivia), Level 2 clever detective mystery, Level 3 expert mind-bender!",
    }[intent.category]

    # Batch generation when marathon (>6 rounds) so local LLM never truncates JSON!
    total_rounds = intent.target_rounds
    batch_size = 5
    num_batches = max(1, (total_rounds + batch_size - 1) // batch_size)
    first_batch_n = min(batch_size, total_rounds)

    sys_prompt = (
        "You are an elite viral Spanish Facebook Reels / TikTok / YouTube TV-show challenge creator.\n"
        "Create genuinely clever, original, adult-smart challenges that spark organic debate and replays.\n"
        f"CATEGORY: {intent.category} — {cat_guide}\n"
        f"TARGET ROUNDS IN THIS BATCH: {first_batch_n} (escalate difficulty cleanly from FÁCIL to EXPERTO).\n"
        f"{avoid_lines}\n"
        "STRICT RULES:\n"
        "1. Every round MUST have a verified, 100% logically watertight answer — NEVER invent broken riddles or math errors!\n"
        "2. `question_screen_es`: punchy, ultra-readable on mobile (max 110 chars).\n"
        "3. `question_narration_es`: natural spoken Spanish hook + question (12–28 words, no emojis, no production directives).\n"
        "4. `options`: include 2 or 3 crisp short options (e.g. `['A) ...', 'B) ...', 'C) ...']` or `['VERDADERO', 'FALSO']`) whenever it strengthens visual TV quiz energy, with exact 0-based `correct_option_index`.\n"
        "5. `visual_prompt_en`: stunning photorealistic 8k cinematic scene matching the round's subject, rich dramatic lighting, ALWAYS ending with `, no text, no letters, no watermark`.\n"
        "6. `facebook_description_es`: ONE natural curiosity question for Facebook organic reach — NEVER use Meta-penalized engagement bait ('comenta ya', 'dale like', 'comparte', 'etiqueta').\n"
        "7. NEVER mention music, format, voice, or camera specs in any spoken narration.\n\n"
        "Return ONLY valid JSON matching this schema:\n"
        "{\n"
        '  "title_es": "Catchy 4-7 word Spanish title",\n'
        '  "hook_es": "1 punchy opening hook spoken in 2.5 seconds (max 14 words)",\n'
        '  "outro_es": "1 crisp closing line (max 15 words, no engagement bait)",\n'
        '  "facebook_title_es": "Clean title for Facebook Reels",\n'
        '  "facebook_description_es": "1 organic debate question without engagement bait",\n'
        '  "facebook_hashtags": ["#RetoMental", "#Acertijos", "#Curiosidades", "#Logica"],\n'
        '  "music_prompt_en": "",\n'
        '  "assistant_reply_es": "1 concise Spanish sentence summarizing the video",\n'
        '  "reasoning_es": "1 concise Spanish sentence explaining why these challenges hook viewers",\n'
        '  "rounds": [\n'
        "    {\n"
        '      "difficulty_es": "FÁCIL",\n'
        '      "badge_es": "DETECTIVE",\n'
        '      "question_screen_es": "Short crisp on-screen question?",\n'
        '      "question_narration_es": "Natural spoken question in Spanish.",\n'
        '      "options": ["A) Opción uno", "B) Opción dos", "C) Opción tres"],\n'
        '      "correct_option_index": 1,\n'
        '      "answer_short_es": "B) Short exact answer",\n'
        '      "reveal_narration_es": "Clear satisfying 1-sentence Spanish explanation of why.",\n'
        '      "visual_prompt_en": "cinematic photorealistic 8k scene depicting the exact setting, moody lighting, no text, no letters, no watermark",\n'
        '      "countdown_s": 5\n'
        "    }\n"
        "  ]\n"
        "}"
    )

    try:
        res1 = await llm_client.chat(
            model_id=model_id,
            messages=[
                ChatMessageInput(role="system", content=sys_prompt),
                ChatMessageInput(role="user", content=clean_prompt),
            ],
            temperature=0.68,
            max_tokens=2600,
            json_mode=True,
        )
        data1 = _extract_json_object(res1.content)
    except Exception:  # noqa: BLE001 - safe fallback
        data1 = None

    if not data1 or not isinstance(data1.get("rounds"), list) or not data1["rounds"]:
        return _fallback_challenge_plan(intent, episode_number=ep_num)

    all_rounds = _normalize_rounds(data1["rounds"], default_cd=intent.countdown_s)

    # Marathon continuation batches for longer 3–10 minute challenge videos
    for b_idx in range(2, num_batches + 1):
        rem = total_rounds - len(all_rounds)
        if rem <= 0:
            break
        n_this = min(batch_size, rem)
        prev_qs = "\n".join(f"- {r.question_screen_es}" for r in all_rounds)
        sys_more = (
            f"Generate {n_this} MORE completely NEW, harder Spanish viral challenges for the SAME marathon video.\n"
            f"Category: {intent.category}. Do NOT repeat any of these questions:\n{prev_qs}\n"
            'Return ONLY valid JSON: {"rounds": [{...same round schema...}]}'
        )
        try:
            res_m = await llm_client.chat(
                model_id=model_id,
                messages=[
                    ChatMessageInput(role="system", content=sys_more),
                    ChatMessageInput(role="user", content=clean_prompt),
                ],
                temperature=0.70,
                max_tokens=2200,
                json_mode=True,
            )
            dm = _extract_json_object(res_m.content)
            if dm and isinstance(dm.get("rounds"), list):
                extra = _normalize_rounds(dm["rounds"], default_cd=intent.countdown_s)
                for er in extra:
                    all_rounds.append(er.model_copy(update={"index": len(all_rounds) + 1}))
        except Exception:  # noqa: BLE001 - keep generated batches
            break

    if not all_rounds:
        return _fallback_challenge_plan(intent, episode_number=ep_num)

    # Re-index cleanly
    all_rounds = [r.model_copy(update={"index": idx + 1}) for idx, r in enumerate(all_rounds[:15])]
    title = str(data1.get("title_es") or "Reto Viral de Lógica").strip()[:70]
    fb_title = _sanitize_meta_copy(str(data1.get("facebook_title_es") or title))[:90] or title
    fb_desc = _sanitize_meta_copy(
        str(data1.get("facebook_description_es") or "¿Cuántos lograste resolver antes de que llegara a cero?")
    )[:200]
    raw_tags = data1.get("facebook_hashtags")
    tags = (
        [str(t).strip() for t in raw_tags if str(t).strip().startswith("#")][:5]
        if isinstance(raw_tags, list)
        else []
    ) or ["#RetoMental", "#Acertijos", "#Curiosidades", "#Logica"]

    music_prompt = ""
    if intent.wants_music:
        music_prompt = str(data1.get("music_prompt_en") or "").strip()[:180] or (
            "modern tv game show subtle suspense pulse, warm minimal synth bass, no vocals"
        )

    return ChallengePlan(
        title_es=title,
        series_slug=slugify_entity_name(title),
        episode_number=ep_num,
        category=intent.category,
        aspect_ratio=intent.aspect_ratio,
        hook_es=re.sub(r"\s+", " ", str(data1.get("hook_es") or "").strip())[:140]
        or "Solo unos pocos logran resolver el último nivel antes de cero.",
        outro_es=_sanitize_meta_copy(str(data1.get("outro_es") or ""))[:140]
        or "¿Cuántos lograste acertar antes del cero?",
        rounds=all_rounds,
        facebook_title_es=fb_title,
        facebook_description_es=fb_desc,
        facebook_hashtags=tags,
        music_prompt_en=music_prompt,
        assistant_reply_es=(
            str(data1.get("assistant_reply_es") or "").strip()[:220]
            or "Reto Viral Pro listo con escenas cinematográficas 1080p, cuenta regresiva sincronizada y copy para Facebook."
        ),
        reasoning_es=str(data1.get("reasoning_es") or "").strip()[:240],
    )
