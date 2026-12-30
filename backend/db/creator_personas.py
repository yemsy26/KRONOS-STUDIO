"""TikTok & Social Creator Persona Archetypes + Anti-Fail Smartphone Studio Scenarios.

Designed specifically so recurring tutorial/explainer presenters:
1. Adopt a vivid, consistent on-camera personality (timid, extroverted, sarcastic, calm mentor,
   curious investigator, relatable friend) with tailored speech rhythm, catchphrases, and vocal tone.
2. Render in authentic everyday smartphone-camera scenarios engineered for 100% Ditto TalkingHead 3D
   stability (eye-level frontal framing, natural skin texture, zero hands/mics near mouth, zero CGI gloss).
3. Operate as a Niche Showrunner: given a creator's assigned niche & prior episodes, automatically
   produce fresh anti-repetition daily TikToks/tutorials in character.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

PersonaArchetypeId = Literal[
    "timido",
    "extrovertido",
    "sarcastico",
    "mentor_calmado",
    "curioso_intenso",
    "amigo_cotidiano",
]

ScenarioPresetId = Literal[
    "cuarto_creador",
    "escritorio_natural",
    "auto_estacionado",
    "cocina_luminosa",
    "cafeteria_bokeh",
    "terraza_atardecer",
]

PlatformTargetId = Literal["TikTok", "Reels", "YouTube"]


@dataclass(frozen=True)
class PersonaArchetypeSpec:
    id: PersonaArchetypeId
    label_es: str
    short_desc_es: str
    speaking_rules_es: str
    catchphrases_es: tuple[str, ...]
    expression_en: str
    voice_trait_en: str


@dataclass(frozen=True)
class SafeScenarioSpec:
    id: ScenarioPresetId
    label_es: str
    short_desc_es: str
    environment_en: str
    lighting_en: str
    wardrobe_en: str


PERSONA_ARCHETYPES: dict[PersonaArchetypeId, PersonaArchetypeSpec] = {
    "timido": PersonaArchetypeSpec(
        id="timido",
        label_es="Tímido y auténtico",
        short_desc_es="Habla bajito, cercano y un poco nervioso; conecta por sinceridad y cero poses.",
        speaking_rules_es=(
            "Habla con cercanía genuina y ligera timidez simpática: frases claras, pausadas y honestas, "
            "como alguien que comparte un consejo valioso aunque le dé un poco de pena grabarse. "
            "Usa aperturas suaves y humanas sin gritar ni sonar vendedor."
        ),
        catchphrases_es=(
            "Oye, perdón que te interrumpa, pero esto de verdad te sirve.",
            "No sé si solo me pasaba a mí, pero cuando descubrí esto cambié todo.",
            "Te lo cuento rápido antes de que me dé pena seguir grabando.",
        ),
        expression_en=(
            "gentle approachable shy warm eyes, subtle soft closed-mouth micro-smile, "
            "authentic understated relatable expression"
        ),
        voice_trait_en=(
            "warm steady grounded conversational everyday speaking voice like a real podcast host "
            "explaining something to a close friend, plain honest cadence, zero acting, zero breathy whisper, zero childlike pitch"
        ),
    ),
    "extrovertido": PersonaArchetypeSpec(
        id="extrovertido",
        label_es="Extrovertido y magnético",
        short_desc_es="Energía alta, ritmo ágil y ganchos directos que frenan el scroll en 2 segundos.",
        speaking_rules_es=(
            "Habla con chispa, dinamismo y seguridad contagiosa: oraciones cortas con ritmo ágil, "
            "preguntas directas a la audiencia y entusiasmo genuino sin exagerar signos ni gritar."
        ),
        catchphrases_es=(
            "Escucha esto porque te va a ahorrar meses de prueba y error.",
            "Te prometo que nadie te lo explicó tan claro como hoy.",
            "Guarda este video porque lo vas a necesitar esta semana.",
        ),
        expression_en=(
            "bright confident charismatic gaze, lively energetic warm closed-mouth smile, "
            "engaging creator presence"
        ),
        voice_trait_en=(
            "natural confident everyday speaking voice, crisp steady conversational pace like a real "
            "podcast host talking to a friend, zero radio announcer hype, zero exaggerated acting"
        ),
    ),
    "sarcastico": PersonaArchetypeSpec(
        id="sarcastico",
        label_es="Sarcástico y directo",
        short_desc_es="Humor seco, desmonta mitos con ironía inteligente y va directo al grano.",
        speaking_rules_es=(
            "Habla con ironía fina y humor seco inteligente: desmonta errores comunes del nicho "
            "con comentarios ingeniosos pero útiles, frases cortas y remates memorables sin insultos."
        ),
        catchphrases_es=(
            "Claro, porque seguro hacer lo mismo de siempre te va a dar otro resultado.",
            "Nadie te dice esta parte porque no suena bonita, pero aquí va la verdad.",
            "Ahorrémonos el drama y vayamos directo a lo que sí funciona.",
        ),
        expression_en=(
            "sharp observant witty eyes, subtle knowing closed-mouth smirk, slightly raised eyebrow, "
            "relaxed dry-humor charisma"
        ),
        voice_trait_en=(
            "grounded mid-low everyday speaking voice, relaxed matter-of-fact conversational cadence, "
            "natural plain delivery without sarcasm caricature or theatrical acting"
        ),
    ),
    "mentor_calmado": PersonaArchetypeSpec(
        id="mentor_calmado",
        label_es="Mentor tranquilo y claro",
        short_desc_es="Voz serena y confiable; explica temas complejos en pasos sencillos sin prisa.",
        speaking_rules_es=(
            "Habla con calma, claridad y autoridad cercana, como un amigo mayor que domina el tema: "
            "estructura todo en ideas limpias y fáciles de aplicar desde hoy."
        ),
        catchphrases_es=(
            "Respira un segundo, te lo explico en tres pasos muy simples.",
            "La mayoría se complica aquí, pero el truco real es mucho más sencillo.",
            "Aplica primero el paso uno y vas a notar la diferencia hoy mismo.",
        ),
        expression_en=(
            "calm reassuring steady gaze, composed trustworthy relaxed closed-mouth warmth, "
            "grounded natural presence"
        ),
        voice_trait_en=(
            "warm steady grounded everyday speaking voice, calm clear unhurried podcast cadence, "
            "completely natural human tone with zero announcer stiffness or acting"
        ),
    ),
    "curioso_intenso": PersonaArchetypeSpec(
        id="curioso_intenso",
        label_es="Curioso e intrigante",
        short_desc_es="Estilo investigador que abre preguntas fascinantes y revela datos inesperados.",
        speaking_rules_es=(
            "Habla con asombro genuino y ritmo de descubrimiento: abre con un dato o pregunta intrigante "
            "del nicho y va conectando pistas concretas hasta el remate final."
        ),
        catchphrases_es=(
            "¿Nunca te has preguntado por qué pasa exactamente esto?",
            "Cuando revisé este detalle por primera vez pensé que era un error.",
            "Espera al último punto porque es el que cambia toda la historia.",
        ),
        expression_en=(
            "curious focused attentive eyes, intrigued natural closed-mouth expression, "
            "authentic storyteller look"
        ),
        voice_trait_en=(
            "natural clear everyday speaking voice, attentive grounded conversational rhythm like a real "
            "documentary podcaster talking normally, zero theatrical drama or exaggerated inflection"
        ),
    ),
    "amigo_cotidiano": PersonaArchetypeSpec(
        id="amigo_cotidiano",
        label_es="Amigo cercano real",
        short_desc_es="Conversación espontánea como nota de voz entre amigos, cero tono robótico.",
        speaking_rules_es=(
            "Habla completamente natural como si le contaras un consejo real a tu mejor amigo por cámara frontal: "
            "lenguaje sencillo, ejemplos diarios y cero frases de manual corporativo."
        ),
        catchphrases_es=(
            "Te cuento algo que acabo de aprender y ojalá hubiera sabido antes.",
            "En serio, prueba esto hoy y luego me cuentas qué tal te fue.",
            "Es tan simple que parece mentira, pero funciona.",
        ),
        expression_en=(
            "friendly relaxed everyday expression, genuine approachable closed-mouth smile, "
            "natural unposed smartphone vibe"
        ),
        voice_trait_en=(
            "completely ordinary natural everyday speaking voice, relaxed plain conversational flow like "
            "a real voice message between friends, zero acting, zero polished announcer tone"
        ),
    ),
}


SAFE_SCENARIO_PRESETS: dict[ScenarioPresetId, SafeScenarioSpec] = {
    "cuarto_creador": SafeScenarioSpec(
        id="cuarto_creador",
        label_es="Cuarto cotidiano (luz cálida)",
        short_desc_es="Habitación real con lámpara suave y desenfoque natural; cero look de estudio falso.",
        environment_en=(
            "authentic lived-in young adult bedroom background with soft out-of-focus bookshelf, "
            "warm bedside lamp glow, subtle neutral wall and realistic everyday room details"
        ),
        lighting_en=(
            "natural soft diffused window daylight mixed with warm practical room lamp glow, "
            "gentle flattering shadows on face, zero harsh studio ring-light reflection"
        ),
        wardrobe_en="casual everyday cotton hoodie or relaxed crewneck t-shirt in muted tones",
    ),
    "escritorio_natural": SafeScenarioSpec(
        id="escritorio_natural",
        label_es="Escritorio casero (luz de día)",
        short_desc_es="Espacio de trabajo real junto a ventana con luz natural; ideal para tutoriales y tech.",
        environment_en=(
            "real home desk workspace softly blurred behind with window blinds, green houseplant, "
            "wooden shelf and subtle notebook clutter far in the background"
        ),
        lighting_en=(
            "soft natural side-front daylight from an off-camera window, authentic skin texture, "
            "realistic dynamic range with mild natural smartphone grain"
        ),
        wardrobe_en="clean casual overshirt or minimal knit sweater, authentic everyday style",
    ),
    "auto_estacionado": SafeScenarioSpec(
        id="auto_estacionado",
        label_es="Auto estacionado (formato viral TikTok)",
        short_desc_es="Grabado desde el asiento del auto con luz natural de día; el encuadre más orgánico en TikTok.",
        environment_en=(
            "inside a parked modern car interior looking straight at a dashboard-mounted smartphone camera, "
            "softly blurred car headrest and sunlit neighborhood street softly out of focus through side windows"
        ),
        lighting_en=(
            "even soft natural overcast daylight entering through windshield, crisp authentic skin pores, "
            "genuine smartphone front-camera realism"
        ),
        wardrobe_en="everyday casual jacket or denim shirt with subtle seatbelt strap on shoulder",
    ),
    "cocina_luminosa": SafeScenarioSpec(
        id="cocina_luminosa",
        label_es="Cocina / comedor luminoso",
        short_desc_es="Ambiente doméstico real y cercano, perfecto para hábitos, salud, finanzas o consejos diarios.",
        environment_en=(
            "bright cozy real home kitchen and dining nook softly out of focus behind, "
            "ceramic mugs on counter and warm natural morning daylight through curtains"
        ),
        lighting_en=(
            "soft bright natural morning daylight, authentic candid color science, "
            "zero artificial studio sheen"
        ),
        wardrobe_en="relaxed casual t-shirt or light cardigan in warm earthy tones",
    ),
    "cafeteria_bokeh": SafeScenarioSpec(
        id="cafeteria_bokeh",
        label_es="Cafetería tranquila (fondo desenfocado)",
        short_desc_es="Mesa cerca de ventana en café local con fondo cálido suave y profundidad real.",
        environment_en=(
            "cozy neighborhood coffee shop seated near a sunlit window, warm wooden interior and "
            "distant ambient cafe lights melted into clean creamy bokeh with zero distracting faces behind"
        ),
        lighting_en=(
            "soft natural window key light with warm golden cafe ambient fill, "
            "realistic smartphone lens depth and subtle natural film grain"
        ),
        wardrobe_en="casual modern jacket over plain t-shirt, effortless authentic look",
    ),
    "terraza_atardecer": SafeScenarioSpec(
        id="terraza_atardecer",
        label_es="Balcón / terraza al atardecer",
        short_desc_es="Luz cálida de tarde en exterior tranquilo con fondo urbano suave; muy llamativo en feed.",
        environment_en=(
            "quiet apartment balcony at golden hour with softly blurred potted plants and "
            "distant warm sunset city rooftops far out of focus"
        ),
        lighting_en=(
            "soft warm golden-hour natural sunlight wrapping cleanly across face, "
            "true-to-life skin texture and crisp eye catchlights"
        ),
        wardrobe_en="light casual shirt or thin sweatshirt in neutral tones",
    ),
}


def get_persona_archetype(archetype_id: str | None) -> PersonaArchetypeSpec | None:
    key = (archetype_id or "").strip().lower()
    return PERSONA_ARCHETYPES.get(key)  # type: ignore[arg-type]


def get_scenario_preset(preset_id: str | None) -> SafeScenarioSpec | None:
    key = (preset_id or "").strip().lower()
    return SAFE_SCENARIO_PRESETS.get(key)  # type: ignore[arg-type]


def list_creator_presets_payload() -> dict[str, Any]:
    """Return frontend-ready JSON catalog of persona archetypes, safe scenarios, and platforms."""
    return {
        "archetypes": [
            {
                "id": a.id,
                "label_es": a.label_es,
                "short_desc_es": a.short_desc_es,
                "catchphrases_es": list(a.catchphrases_es),
            }
            for a in PERSONA_ARCHETYPES.values()
        ],
        "scenarios": [
            {
                "id": s.id,
                "label_es": s.label_es,
                "short_desc_es": s.short_desc_es,
            }
            for s in SAFE_SCENARIO_PRESETS.values()
        ],
        "platforms": ["TikTok", "Reels", "YouTube"],
    }


def build_creator_portrait_prompt(
    *,
    name: str = "",
    gender: Literal["female", "male", "neutral"] = "neutral",
    persona_archetype: str = "",
    scenario_preset: str = "",
    appearance_hint_en: str = "",
) -> str:
    """Build a Ditto-TalkingHead-safe, authentic smartphone-camera portrait prompt (zero CGI look, zero lip-sync traps)."""
    arch = get_persona_archetype(persona_archetype) or PERSONA_ARCHETYPES["amigo_cotidiano"]
    scen = get_scenario_preset(scenario_preset) or SAFE_SCENARIO_PRESETS["cuarto_creador"]

    if appearance_hint_en.strip():
        subject = appearance_hint_en.strip().rstrip(".")
    elif gender == "female":
        subject = "relatable 24-year-old Latin American woman with natural dark hair and real skin texture"
    elif gender == "male":
        subject = "relatable 25-year-old Latin American young man with natural short hair and real skin texture"
    else:
        subject = "relatable 24-year-old Latin American young adult creator with natural everyday look and real skin texture"

    return (
        f"Candid front-facing smartphone video frame of a {subject}, wearing {scen.wardrobe_en}, "
        f"{arch.expression_en}, centered chest-up medium close-up at eye level with headroom, "
        f"looking straight into lens with relaxed closed lips, hands completely out of frame below chest, "
        f"no microphone or objects near face, set in {scen.environment_en}, {scen.lighting_en}, "
        "26mm smartphone lens, slight natural grain, zero CGI gloss, strictly no text or watermark"
    )


def build_creator_voice_description(
    *,
    gender: Literal["female", "male", "neutral"] = "neutral",
    persona_archetype: str = "",
) -> str:
    """Build a grounded, natural real-human Latin American Spanish voice description (zero cartoon/acted tone)."""
    arch = get_persona_archetype(persona_archetype)
    trait = (
        arch.voice_trait_en
        if arch is not None
        else "grounded mid-register everyday conversational tone like a real voice note, zero acting"
    )
    if gender == "female":
        base = "Real 26-year-old Latin American woman speaking naturally in Spanish"
    elif gender == "male":
        base = "Real 27-year-old Latin American man speaking naturally in Spanish"
    else:
        base = "Real 26-year-old Latin American adult speaking naturally in Spanish"
    return f"{base}, {trait}, clean dry close microphone recording."


def build_creator_daily_prompt(
    *,
    name: str,
    niche_es: str = "",
    platform_target: str = "TikTok",
    persona_archetype: str = "",
) -> str:
    """Build a ready-to-send 1-click daily tutorial/TikTok prompt for a creator persona."""
    plat = (platform_target or "TikTok").strip()
    arch = get_persona_archetype(persona_archetype)
    role_hint = f" en su papel {arch.label_es.lower()}" if arch is not None else ""
    if niche_es.strip():
        return (
            f"Genera el tutorial de hoy para {plat} con {name}{role_hint} "
            f"sobre un tema nuevo de su nicho ({niche_es.strip()}), respetando su personalidad y sin repetir episodios anteriores."
        )
    return (
        f"Genera un tutorial vertical para {plat} con {name}{role_hint} "
        "explicando 3 claves prácticas de su tema, manteniendo su identidad, voz y escenario."
    )
