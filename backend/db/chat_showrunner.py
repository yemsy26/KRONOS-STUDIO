"""Persistent Daily Showrunner & Anti-Repetition Series Engine for WhatsApp Chat Stories.

Implements the exact daily production contract:
- [A] Persistent Showrunner State (series title, platform, tone, 5-10 min format, fixed cast,
      rotating optional guest archetypes, anti-repetition rules, phenomena & house-location pools).
- [B] Episode History Registry persisted in SQLite (`chat_daily_episodes`) and exportable as JSON:
      `[{ "dia", "protagonista", "fenomeno", "ubicacion", "invitado", "hash" }]`.
- Deterministic Anti-Repetition Rotation Planner (`compute_rotation_constraints`):
      Never repeats protagonist, phenomenon, or house location on consecutive episodes, never reuses
      thematic hashes/hooks, and fairly balances rotating guests.
- Exact 4-Section Output Contract builder (`[1] METADATA`, `[2] GUION DE CHAT`,
      `[3] REGISTRO ACTUALIZADO`, `[4] RESUMEN EJECUTIVO PARA EL CHAT`).
"""

from __future__ import annotations

import hashlib
import json
import re
import unicodedata
import uuid
from datetime import UTC, datetime
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.database import Database
from backend.db.series_bible import SeriesBibleStore, slugify_entity_name

TEEN_HORROR_DEFAULT_SLUG = "chat_terror_adolescente"

FIVE_BLOCK_TIMESTAMPS: tuple[tuple[str, str], ...] = (
    ("0:00-0:45", "Gancho"),
    ("0:45-2:30", "Negación/Comedia"),
    ("2:30-5:00", "Escalada/Prueba"),
    ("5:00-8:00", "Caos/Clímax"),
    ("8:00-10:00", "Cierre en alto"),
)

# 4 rotating ending archetypes so the series feels like a living open-world teen show (never repetitive!)
ENDING_ARCHETYPES: tuple[tuple[str, str], ...] = (
    (
        "comedia_cotidiana",
        "Comedia cotidiana: la tensión sube de verdad pero termina en una explicación 100% realista y graciosísima (un malentendido, mascota, familiar o broma).",
    ),
    (
        "misterio_abierto",
        "Misterio abierto sin confirmar: todos quedan sanos y salvos, pero al final aparece un dato inquietante o desaparece el rastro y nunca logran confirmar si fue real o coincidencia.",
    ),
    (
        "inocente_sin_darse_cuenta",
        "Ironía dramática (inocente sin darse cuenta): el protagonista convive tranquilo con alguien o algo rarísimo sin notar el peligro, mientras los otros dos en el chat atan cabos escalofriantes y logran sacarlo de ahí sin que él llegue a entender del todo qué pasó.",
    ),
    (
        "susto_con_salida",
        "Susto paranormal ligero con salida ingeniosa: ocurre un fenómeno genuinamente inexplicable (sin violencia ni daño), el grupo resuelve cómo salir del aprieto con ingenio, humor y apoyo mutuo.",
    ),
)


def _norm_token(text: str) -> str:
    plain = "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )
    return re.sub(r"[^a-z0-9]+", "_", plain).strip("_")


class ShowrunnerCastMember(BaseModel):
    """Fixed recurring character inside a Daily Chat Series."""

    slug: str
    name: str
    full_name: str = ""
    side: Literal["left", "right"] = "left"
    gender: Literal["female", "male", "neutral"] = "neutral"
    personality_es: str
    writing_style_es: str = ""
    avatar_prompt_en: str = ""
    voice_description: str = ""


class ShowrunnerGuestArchetype(BaseModel):
    """Rotating optional guest/intruder archetype."""

    type_id: str
    label_es: str
    description_es: str


class ChatSeriesShowrunner(BaseModel):
    """Persistent daily series bible & anti-repetition configuration."""

    id: str = ""
    slug: str = TEEN_HORROR_DEFAULT_SLUG
    title: str = "Chat Terror Adolescente"
    platform: str = "Facebook"
    tone: str = "Horror-comedy (tensión paranormal + humor adolescente natural/imprevisto)"
    min_duration_s: int = 300
    max_duration_s: int = 600
    aspect_ratio: Literal["9:16", "16:9"] = "9:16"
    cast: list[ShowrunnerCastMember] = Field(default_factory=list)
    guest_pool: list[ShowrunnerGuestArchetype] = Field(default_factory=list)
    phenomena_pool: list[str] = Field(default_factory=list)
    locations_pool: list[str] = Field(default_factory=list)
    rules: dict[str, Any] = Field(default_factory=dict)
    active: bool = True
    created_at: str = ""
    updated_at: str = ""


class DailyEpisodeRecord(BaseModel):
    """One persisted daily episode in the anti-repetition log."""

    id: str = ""
    showrunner_slug: str = TEEN_HORROR_DEFAULT_SLUG
    dia: str
    episodio_num: int = 1
    protagonista_problema: str
    fenomeno: str
    ubicacion_casa: str
    hubo_invitado: bool = False
    invitado_tipo: str = ""
    invitado_quien: str = ""
    gancho_resumen: str = ""
    firma_tematica_hash: str = ""
    rol_padres_es: str = ""
    estado_grupo_es: str = ""
    resumen_ejecutivo_es: str = ""
    proxima_rotacion: dict[str, Any] = Field(default_factory=dict)
    script_blocks: list[dict[str, Any]] = Field(default_factory=list)
    generation_id: str = ""
    chat_id: str | None = None
    created_at: str = ""

    def to_compact_history_entry(self) -> dict[str, Any]:
        """Return exact [B] / [3] compact JSON history object."""
        invitado_val = (
            f"{self.invitado_tipo}: {self.invitado_quien}".strip(": ")
            if self.hubo_invitado and (self.invitado_tipo or self.invitado_quien)
            else ("ninguno" if not self.hubo_invitado else self.invitado_tipo)
        )
        return {
            "dia": self.dia,
            "episodio_num": self.episodio_num,
            "protagonista": self.protagonista_problema,
            "fenomeno": self.fenomeno,
            "ubicacion": self.ubicacion_casa,
            "invitado": invitado_val,
            "gancho": self.gancho_resumen,
            "hash": self.firma_tematica_hash,
        }


class DailyRotationPlan(BaseModel):
    """Deterministic anti-repetition rotation decision for today's episode."""

    showrunner_slug: str
    dia: str
    episodio_num: int
    protagonista_slug: str
    protagonista_name: str
    fenomeno: str
    ubicacion_casa: str
    ending_archetype: str = "comedia_cotidiana"
    ending_archetype_desc_es: str = ""
    include_guest: bool
    guest_type: str = ""
    guest_description_es: str = ""
    blocked_protagonist: str = ""
    blocked_phenomenon: str = ""
    blocked_location: str = ""
    blocked_guest_type: str = ""
    used_hashes: list[str] = Field(default_factory=list)
    used_hooks: list[str] = Field(default_factory=list)
    next_suggested_rotation: dict[str, str] = Field(default_factory=dict)


def build_default_supporting_cast() -> tuple[ShowrunnerCastMember, ...]:
    """Return 8 original, plagiarism-free recurring family/neighborhood speaking characters.

    Each secondary character keeps a distinct voice register & avatar saved in `Biblia -> Personajes / Voces`
    so multi-character episodes (up to 10 min) rotate realistic family & neighbor personalities seamlessly.
    """
    return (
        ShowrunnerCastMember(
            slug="papa_de_teo",
            name="Papá de Teo",
            full_name="Señor Roberto (Papá de Teo)",
            side="left",
            gender="male",
            personality_es=(
                "Papá de Teo: Hombre adulto tranquilo y chistoso; obsesionado con revisar tres veces "
                "el seguro de la puerta, apagar las luces y preguntar por qué siguen despiertos."
            ),
            writing_style_es="Frases cortas directas de papá práctico, humor seco involuntario.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a friendly slightly tired Latin American dad in his 40s "
                "wearing glasses and a cozy plaid pajama shirt holding a coffee mug, warm soft blue backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Warm crisp mature 46-year-old Latin American Spanish dad baritone voice, calm funny deadpan "
                "father energy, unmistakably adult male register, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="mama_de_cami",
            name="Mamá de Cami",
            full_name="Señora Elena (Mamá de Cami)",
            side="left",
            gender="female",
            personality_es=(
                "Mamá de Cami: Mamá directa, graciosa y protectora; siempre descubre cuándo los chicos "
                "están despiertos a medianoche y suelta reglas estrictas mezcladas con cariño."
            ),
            writing_style_es="Mensajes claros y firmes de mamá latina, regaños graciosos pero cariñosos.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a warm sharp-eyed Latin American mom in her 40s "
                "with curly dark hair in a bun wearing a cozy cream cardigan, soft coral studio backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Expressive warm 44-year-old Latin American Spanish mom female voice, sharp witty caring "
                "mother cadence, unmistakable mature woman register, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="abuela_rosa",
            name="Abuela Rosa",
            full_name="Abuela Rosa",
            side="left",
            gender="female",
            personality_es=(
                "Abuela Rosa: Abuela valiente, picarona y cero miedosa; desarma cualquier susto "
                "con comentarios secos, anécdotas chistosas y remedios caseros sin perder la calma."
            ),
            writing_style_es="Humor picarón de abuela valiente, respuestas cortas que bajan el drama.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a cheerful fearless Latin American grandmother "
                "with silver wavy hair, tiny gold spectacles, knitted lavender shawl and playful smirk, "
                "warm pastel gold studio backdrop, clean circular avatar composition, no text"
            ),
            voice_description=(
                "Charming lively 68-year-old Latin American Spanish grandmother female voice, warm cheeky "
                "fearless comedic storytelling tone, unmistakable older woman register, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="hermana_valen",
            name="Hermana Valen",
            full_name="Valentina (Hermana mayor)",
            side="left",
            gender="female",
            personality_es=(
                "Hermana Valen: Hermana mayor universitaria y sarcástica; primero se burla de los sustos "
                "pero al final siempre baja a revisar y ayudar a los chicos."
            ),
            writing_style_es="Sarcasmo relajado de hermana mayor, respuestas cortas e ingeniosas.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a cool sarcastic 21-year-old Latin American college girl "
                "wearing an oversized denim jacket and wireless earbuds, soft rose studio backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Cool dry 21-year-old Latin American Spanish older sister female voice, laid-back sarcastic "
                "witty conversational delivery, distinct mid-low female register, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="tio_beto",
            name="Tío Beto",
            full_name="Tío Beto",
            side="left",
            gender="male",
            personality_es=(
                "Tío Beto: Tío bromista y exagerado que vive a dos cuadras; siempre ofrece venir con "
                "su linterna gigante y cuenta alguna historia absurda."
            ),
            writing_style_es="Entusiasta, bromista y protector, ráfagas cortas con chistes inesperados.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a funny charismatic Latin American uncle in his late 30s "
                "with a short beard, baseball cap and big grin holding a camping lantern, warm mint backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Boisterous cheerful 39-year-old Latin American Spanish uncle male voice, playful animated "
                "storyteller energy, warm resonant adult male register, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="don_julio",
            name="Don Julio",
            full_name="Vecino Don Julio",
            side="left",
            gender="male",
            personality_es=(
                "Don Julio: Vecino nocturno amable pero misterioso porque riega sus plantas o saca "
                "al perro a horas rarísimas; siempre aporta la pista inesperada."
            ),
            writing_style_es="Pausado, educado y con humor seco de vecino observador.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a kindly observant older Latin American neighbor man "
                "with gray mustache, knit beanie and flashlight, soft slate blue studio backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Friendly slightly raspy 58-year-old Latin American Spanish older neighbor male voice, "
                "unhurried dry humorous grandpa-like cadence, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="profe_morales",
            name="Profe Morales",
            full_name="Profesor Morales",
            side="left",
            gender="male",
            personality_es=(
                "Profe Morales: Profesor despistado del colegio que responde tarde por una tarea "
                "y se mete sin querer en la conversación creyendo que hablan de un proyecto."
            ),
            writing_style_es="Educado, despistado y gracioso al malinterpretar la situación.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a quirky absent-minded Latin American school teacher "
                "in his 30s with messy hair, rectangular glasses and cardigan vest, soft mustard backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Articulate slightly nervous 36-year-old Latin American Spanish school teacher male voice, "
                "polite brisk comedic academic cadence, crisp studio microphone."
            ),
        ),
        ShowrunnerCastMember(
            slug="primo_dani",
            name="Primo Dani",
            full_name="Primo Dani",
            side="left",
            gender="male",
            personality_es=(
                "Primo Dani: Primo mayor relajado y bromista que conoce todos los trucos de la casa "
                "o cae de visita inesperada a medianoche."
            ),
            writing_style_es="Relajado, ocurrente y directo, respuestas cortas que suman comedia.",
            avatar_prompt_en=(
                "expressive stylized 3D portrait of a relaxed funny 22-year-old Latin American guy "
                "with curly hair and bright orange hoodie smirking playfully, soft sky blue backdrop, "
                "clean circular avatar composition, no text"
            ),
            voice_description=(
                "Easygoing playful 22-year-old Latin American Spanish young adult male voice, dry witty "
                "relaxed buddy cadence, crisp studio microphone."
            ),
        ),
    )


RECURRING_SUPPORTING_CAST: tuple[ShowrunnerCastMember, ...] = build_default_supporting_cast()


def pick_supporting_cast_for_episode(
    *,
    episodio_num: int,
    guest_type: str = "",
    include_guest: bool = False,
    target_duration_s: int = 65,
    blocked_names: tuple[str, ...] = (),
) -> list[ShowrunnerCastMember]:
    """Deterministically select 0–2 recurring family/neighbor speaking characters for today's episode.

    - Short episodes without guest: 0 or 1 supporting character only when guest rotation is active.
    - Longer episodes (>= 150s, e.g. 5–10 min daily shows): always bring 1–2 distinct recurring family/neighbor
      characters so the multi-scene plot has rich, unmistakable vocal & comedic variety without repeating yesterday's!
    """
    want_count = 0
    if target_duration_s >= 360 and include_guest:
        want_count = 2
    elif target_duration_s >= 150 or include_guest:
        want_count = 1
    if want_count <= 0:
        return []

    pool = list(RECURRING_SUPPORTING_CAST)
    blocked_norm = {_norm_token(b) for b in blocked_names if b}
    # Match archetype bias when a specific guest_type was selected by daily rotation
    if guest_type == "conocido_del_colegio":
        preferred_slugs = ("profe_morales", "hermana_valen", "primo_dani")
    elif guest_type == "familiar_o_vecino":
        preferred_slugs = ("papa_de_teo", "mama_de_cami", "abuela_rosa", "don_julio", "tio_beto", "hermana_valen")
    else:
        preferred_slugs = tuple(m.slug for m in pool)

    ordered = [m for s in preferred_slugs for m in pool if m.slug == s]
    for m in pool:
        if m not in ordered:
            ordered.append(m)
    eligible = [m for m in ordered if _norm_token(m.name) not in blocked_norm and _norm_token(m.slug) not in blocked_norm]
    if not eligible:
        eligible = ordered

    start_idx = max(0, episodio_num - 1) % len(eligible)
    picked: list[ShowrunnerCastMember] = []
    for k in range(want_count):
        cand = eligible[(start_idx + k) % len(eligible)]
        if cand not in picked:
            picked.append(cand)
    return picked


def build_default_teen_horror_showrunner() -> ChatSeriesShowrunner:
    """Return the exact default 'Chat Terror Adolescente' daily series configuration."""
    return ChatSeriesShowrunner(
        slug=TEEN_HORROR_DEFAULT_SLUG,
        title="Chat Terror Adolescente",
        platform="Facebook",
        tone=(
            "Vida adolescente de mundo abierto con terror suave, misterio cotidiano y comedia natural entre amigos "
            "(algunos días es falsa alarma graciosísima, otros un misterio sin confirmar y otros uno del grupo ni nota el susto mientras los demás atan cabos; nunca pasa nada grave ni violento y siempre terminan sanos y salvos)"
        ),
        min_duration_s=270,
        max_duration_s=390,
        aspect_ratio="9:16",
        cast=[
            ShowrunnerCastMember(
                slug="cami",
                name="Cami",
                full_name="Camila",
                side="right",
                gender="female",
                personality_es=(
                    "Camila (Cami): Escéptica y lógica, vive con sus padres; escribe más cuidada, "
                    "usa sarcasmo fino y siempre recuerda las reglas estrictas de sus papás."
                ),
                writing_style_es="Ortografía más cuidada, sarcasmo inteligente, baja a tierra a Teo y Luqui.",
                avatar_prompt_en=(
                    "expressive teen-vibe stylized 3D portrait of a smart sarcastic Latin American girl "
                    "wearing round glasses and a dark emerald hoodie, raised eyebrow, soft teal studio backdrop, "
                    "clean circular avatar composition, no text"
                ),
                voice_description=(
                    "Natural charismatic 19-year-old Latin American Spanish teen female student voice, "
                    "warm relaxed witty conversational tone, clear organic human voice without shrillness, "
                    "crisp quiet studio mic."
                ),
            ),
            ShowrunnerCastMember(
                slug="teo",
                name="Teo",
                full_name="Mateo",
                side="left",
                gender="male",
                personality_es=(
                    "Mateo (Teo): Impulsivo e imán de problemas, vive con sus padres; escribe en ráfagas cortas "
                    "con apuros/typos reales de chat y manda audios susurrando cuando entra en pánico."
                ),
                writing_style_es="Ráfagas cortas de 2-3 mensajes seguidos, typos naturales de celular, audios susurrando.",
                avatar_prompt_en=(
                    "expressive stylized 3D portrait of an impulsive wide-eyed Latin American teen boy "
                    "with messy dark hair and a red-black varsity jacket holding a flashlight, warm amber backdrop, "
                    "clean circular avatar composition, no text"
                ),
                voice_description=(
                    "Unmistakably male 17-year-old Latin American Spanish teen guy voice, clear medium-bright masculine boy tenor "
                    "(never female, never childlike, clearly lighter than a deep baritone), fast witty goofy animated friend energy, crisp studio microphone."
                ),
            ),
            ShowrunnerCastMember(
                slug="luqui",
                name="Luqui",
                full_name="Lucas",
                side="left",
                gender="male",
                personality_es=(
                    "Lucas (Luqui): Supersticioso, chistoso y teórico absurdo, vive con sus padres; "
                    "inventa teorías graciosas y remedios caseros ridículos pero siempre ofrece ir a ayudar a sus amigos."
                ),
                writing_style_es="Humor exagerado, teorías divertidas, memes y remedios caseros en minúsculas normales de chat.",
                avatar_prompt_en=(
                    "expressive stylized 3D portrait of a funny superstitious Latin American teen boy "
                    "wearing oversized headphones and a purple graphic hoodie looking dramatically shocked, "
                    "vivid violet backdrop, clean circular avatar composition, no text"
                ),
                voice_description=(
                    "Unmistakably masculine 18-year-old Latin American Spanish teen guy voice, warm fuller comedic baritone "
                    "(clearly deeper than Teo, never feminine or squeaky), funny theatrical expressive buddy tone, crisp studio mic."
                ),
            ),
        ],
        guest_pool=[
            ShowrunnerGuestArchetype(
                type_id="conocido_del_colegio",
                label_es="Conocido del colegio",
                description_es="Compañero/a del colegio que entra al grupo por una tarea o chisme y aporta un dato inquietante.",
            ),
            ShowrunnerGuestArchetype(
                type_id="familiar_o_vecino",
                label_es="Familiar o vecino",
                description_es="Primo, hermana mayor o vecino que escribe algo que contradice lo que el protagonista jura estar viendo.",
            ),
            ShowrunnerGuestArchetype(
                type_id="numero_desconocido_intruso",
                label_es="Número desconocido intruso",
                description_es="Número sin guardar que aparece añadido misteriosamente al grupo y manda un mensaje o foto desde la misma casa.",
            ),
        ],
        phenomena_pool=[
            "Un espejo del baño que aparece empañado con un mensaje misterioso de noche y al final tiene explicación chistosa",
            "Un ruido raro de rasguños detrás del armario a medianoche que al final tiene explicación graciosa",
            "Unas zapatillas misteriosas frente a la puerta del cuarto cuando todos supuestamente duermen",
            "En su primer turno cerrando una panadería de barrio, un cliente callado paga con una moneda antigua y desaparece sin abrir la puerta",
            "Acompañando a un niño callado que dice haberse perdido camino a su casa, hasta que en la cuadra nadie conoce a esa familia",
            "Trabajando de tarde en la taquilla de un cine casi vacío, alguien sigue comprando el mismo asiento de la fila vacía cada noche",
            "Esperando el último autobús después del entrenamiento, un pasajero con uniforme escolar viejo conversa con uno del grupo y no aparece en la foto",
            "Cuidando la casa y el perro de un vecino de fin de semana, el perro le ladra fijo a un pasillo vacío donde la luz se prende sola",
            "En un turno de medio tiempo en la tiendita de la esquina, suena el teléfono fijo desconectado preguntando por un pedido de hace años",
            "Dándole tutoría de matemáticas a un chico nuevo en la biblioteca antes del cierre, hasta que el bibliotecario dice que estudiaba solo",
            "Haciendo un recado en bicicleta al anochecer, un desconocido le indica un atajo por una calle que no existe en el mapa",
            "Quedándose tarde en el salón vacío por un trabajo escolar, escuchan tiza escribiendo en el pizarrón del aula cerrada de al lado",
            "En la fila de una farmacia nocturna, alguien detrás le advierte sobre un objeto olvidado que solo su abuela conocía",
            "Ayudando a ordenar cajas viejas en la ferretería del tío, encuentran una radio sin pilas que empieza a llamar a uno por su apodo",
            "Caminando por el parque del barrio con neblina, uno conversa alegre con un señor en una banca mientras los amigos notan algo imposible en la foto",
            "Una nota de voz rara enviada por error desde la cocina oscura en medio de la noche",
            "El televisor encendiéndose solo en la sala con un volumen rarísimo cuando bajas por agua",
            "Pasos misteriosos en el techo del segundo piso que hacen pensar en un fantasma bromista",
            "Una caja sin remitente dejada frente a la puerta durante un apagón en la cuadra",
            "Un dispositivo con nombre espeluznante conectado al internet de la casa",
            "La luz con sensor del patio encendiéndose y apagándose sola cada minuto",
            "Unos golpecitos rítmicos en la ventana del cuarto mientras llueve afuera",
            "En el vestuario vacío después de educación física, un casillero que estaba con candado aparece abierto con una nota vieja",
            "Cuidando al primo chiquito por la tarde, el niño insiste en que alguien detrás de la cortina le está enseñando a contar",
            "Una sombra rara proyectada en la cortina del balcón que parece moverse sola",
            "Un cuaderno escolar que desapareció y apareció en un lugar absurdo con una página subrayada",
            "Un sonido misterioso saliendo del garaje cuando supuestamente no hay nadie abajo",
            "Un mensaje de un número sin guardar que describe exactamente la chaqueta que lleva puesta en la parada del bus",
        ],
        locations_pool=[
            "Cuarto con el armario entreabierto de noche",
            "Baño con el espejo empañado de madrugada",
            "Pasillo del segundo piso frente al cuarto de los papás",
            "Panadería de barrio durante el turno de cierre al anochecer",
            "Calle residencial silenciosa acompañando a un niño perdido al caer la tarde",
            "Taquilla y pasillo de un cine antiguo casi vacío en turno de tarde",
            "Parada del último autobús volviendo del entrenamiento al anochecer",
            "Casa de un vecino cuidando a su perro durante el fin de semana",
            "Tiendita de la esquina cubriendo un turno nocturno de medio tiempo",
            "Biblioteca del colegio justo antes de que apaguen las luces",
            "Callejón iluminado haciendo un recado en bicicleta al anochecer",
            "Salón de clases vacío quedándose tarde por una tarea",
            "Farmacia nocturna del barrio esperando un encargo",
            "Bodega de la ferretería del tío ordenando cajas viejas",
            "Parque del barrio con faroles y neblina ligera al caer la noche",
            "Cocina oscura bajando por agua a las dos de la mañana",
            "Sala oscura frente al televisor y la ventana a la calle",
            "Patio trasero donde la luz con sensor se prende sola",
            "Escaleras de madera que crujen si despiertas a tus padres",
            "Vestuario y pasillo del colegio después de educación física",
            "Laboratorio de ciencias del colegio antes de que cierren las puertas",
            "Balcón mirando hacia la calle durante un apagón del barrio",
            "Casa antigua de la tía en las afueras durante una visita de fin de semana",
            "Garaje medio oscuro bajando a guardar la bicicleta",
        ],
        rules={
            "cadence": "1 video/día",
            "no_consecutive_protagonist": True,
            "no_consecutive_phenomenon": True,
            "no_consecutive_location": True,
            "no_reuse_hooks_or_hashes": True,
            "parents_rule": (
                "Todos viven con sus padres: el miedo a despertar o ser regañados por sus papás genera comedia. "
                "Terror suave: nunca pasa nada grave y la historia siempre se soluciona de forma graciosa o tranquilizadora."
            ),
            "five_blocks": [f"{ts} {lbl}" for ts, lbl in FIVE_BLOCK_TIMESTAMPS],
        },
        active=True,
    )


def compute_thematic_hash(
    *,
    protagonist: str,
    phenomenon: str,
    location: str,
    hook_summary: str = "",
) -> str:
    """Compute a stable 12-char thematic signature hash for anti-repetition enforcement."""
    payload = "|".join(
        [
            _norm_token(protagonist),
            _norm_token(phenomenon),
            _norm_token(location),
            _norm_token(hook_summary)[:48],
        ]
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:12]


def _pick_least_recent(
    candidates: list[str],
    *,
    history_values: list[str],
    blocked_value: str,
) -> str:
    """Deterministically pick the least-recently-used candidate never equal to `blocked_value`."""
    if not candidates:
        return ""
    blocked_norm = _norm_token(blocked_value)
    allowed = [c for c in candidates if _norm_token(c) != blocked_norm]
    if not allowed:
        allowed = list(candidates)

    # Rank each candidate by (times_used, last_seen_index) so brand-new items always go first!
    norm_hist = [_norm_token(v) for v in history_values]
    scored: list[tuple[int, int, int, str]] = []
    for idx, cand in enumerate(allowed):
        nc = _norm_token(cand)
        uses = sum(1 for h in norm_hist if h == nc)
        last_pos = -1
        for pos, h in enumerate(norm_hist):
            if h == nc:
                last_pos = pos
        scored.append((uses, last_pos, idx, cand))
    scored.sort(key=lambda t: (t[0], t[1], t[2]))
    return scored[0][3]


def get_spooky_pov_photo_prompt(phenomenon: str, location: str = "") -> str:
    """Return a simple, atmospheric first-person POV empty scene photo prompt with ZERO people or phones in frame."""
    low = _norm_token(f"{phenomenon} {location}")
    suffix = (
        ", first-person POV realistic low-light evening photography, "
        "completely empty of people, no humans, no faces, no hands, no phone in frame, "
        "moody authentic lighting, strictly no text or letters"
    )
    if "panaderia" in low:
        return "quiet empty neighborhood bakery counter at closing time under dim warm fluorescent light with glass display case and an old brass coin resting on the counter" + suffix
    if "cine" in low or "taquilla" in low:
        return "empty dimly lit vintage cinema aisle at dusk showing rows of red velvet seats with a single faint spotlight near the back row" + suffix
    if "autobus" in low or "bus" in low or "parada" in low:
        return "empty dimly lit neighborhood bus stop bench at dusk under a flickering streetlamp with quiet wet asphalt road ahead" + suffix
    if "tiendita" in low or "tienda" in low:
        return "quiet empty corner convenience store aisle at night under cool fluorescent lights with an unplugged retro desk telephone on the counter" + suffix
    if "parque" in low:
        return "misty empty neighborhood park footpath at dusk with a wooden bench illuminated by a single warm glowing streetlamp" + suffix
    if "biblioteca" in low or "salon" in low or "vestuario" in low or "colegio" in low:
        return "empty quiet high school hallway and classroom doorway at dusk with long shadows across tiled floor and dim sunset light through windows" + suffix
    if "ferreteria" in low or "bodega" in low or "garaje" in low:
        return "dimly lit neighborhood hardware storage room with dusty cardboard boxes and an old vintage radio sitting on a wooden workbench" + suffix
    if "farmacia" in low or "calle" in low or "callejon" in low or "bicicleta" in low:
        return "quiet empty residential street corner at twilight under glowing streetlights with long tree shadows along the sidewalk" + suffix
    if "espejo" in low or "bano" in low:
        return "steamy fogged dark bathroom mirror at night with faint wet fingerprints on glass and dim cold hallway light behind" + suffix
    if "zapatilla" in low or "puerta" in low or "pasillo" in low:
        return "narrow dark wooden house hallway at night looking toward a slightly ajar bedroom door with a thin ominous shadow cast across the floorboards under the gap" + suffix
    if "closet" in low or "armario" in low:
        return "dark teen bedroom corner at night looking toward a slightly open wooden closet door with pitch black darkness inside and clothes barely visible" + suffix
    if "televisor" in low or "sala" in low:
        return "pitch dark empty living room at night illuminated only by eerie blue static glow from a turned-on television screen" + suffix
    if "cocina" in low or "silla" in low or "comedor" in low:
        return "empty dark home kitchen and dining area at 2 AM with a single wooden chair turned awkwardly facing the closed dark hallway door" + suffix
    if "ventana" in low or "balcon" in low:
        return "dark bedroom window at night with rain streaks and eerie cold moonlight showing dark tree branches outside" + suffix
    if "escalera" in low or "sotano" in low:
        return "dim wooden home staircase descending into a pitch black basement hallway with a weak flashlight beam illuminating the bottom steps" + suffix
    if "mojado" in low or "objeto" in low:
        return "dark bedroom wooden floor at night with wet dripping footprints leading straight from a closed door to the edge of a bed" + suffix
    return "empty dimly lit quiet hallway at night with a half-open wooden door and eerie long shadows cast by a dim flashlight beam" + suffix


def _filter_compatible_locations(phenomenon: str, locations_pool: list[str], blocked_value: str) -> list[str]:
    """Keep scenario location semantically consistent with the chosen open-world or home phenomenon."""
    low = _norm_token(phenomenon)
    blocked_norm = _norm_token(blocked_value)
    room_hints: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
        (("panaderia",), ("panaderia",)),
        (("cine", "taquilla"), ("cine", "taquilla")),
        (("autobus", "bus", "parada"), ("parada", "autobus")),
        (("tiendita",), ("tiendita",)),
        (("biblioteca", "tutoria"), ("biblioteca",)),
        (("bicicleta", "atajo"), ("callejon", "bicicleta")),
        (("salon", "pizarron"), ("salon", "colegio")),
        (("vestuario", "casillero"), ("vestuario", "colegio")),
        (("farmacia",), ("farmacia",)),
        (("ferreteria", "cajas"), ("ferreteria", "bodega")),
        (("parque", "banca"), ("parque",)),
        (("vecino", "perro"), ("vecino", "perro")),
        (("nino", "cuadra"), ("calle", "residencial", "parque")),
        (("garaje",), ("garaje",)),
        (("bano", "espejo"), ("bano", "espejo")),
        (("closet", "armario", "cama", "cuarto"), ("cuarto", "closet", "armario")),
        (("cocina",), ("cocina", "comedor")),
        (("televisor", "sala", "comedor"), ("sala", "comedor")),
        (("pasillo",), ("pasillo", "escaleras")),
        (("ventana", "balcon"), ("cuarto", "sala", "balcon")),
        (("techo", "patio"), ("patio", "cuarto", "pasillo", "balcon")),
    )
    for phen_keys, loc_keys in room_hints:
        if any(k in low for k in phen_keys):
            matches = [
                loc
                for loc in locations_pool
                if any(lk in _norm_token(loc) for lk in loc_keys) and _norm_token(loc) != blocked_norm
            ]
            if matches:
                return matches
    return locations_pool


def compute_rotation_constraints(
    showrunner: ChatSeriesShowrunner,
    history: list[DailyEpisodeRecord],
    *,
    today_iso: str | None = None,
    forced_protagonist: str | None = None,
    forced_phenomenon: str | None = None,
    forced_location: str | None = None,
) -> DailyRotationPlan:
    """Compute today's deterministic anti-repetition rotation and tomorrow's suggested rotation."""
    dia = today_iso or datetime.now().strftime("%Y-%m-%d")
    ordered = sorted(history, key=lambda ep: (ep.episodio_num, ep.dia, ep.created_at))
    last_ep = ordered[-1] if ordered else None
    ep_num = (last_ep.episodio_num + 1) if last_ep else 1

    blocked_prot = last_ep.protagonista_problema if last_ep else ""
    blocked_phen = last_ep.fenomeno if last_ep else ""
    blocked_loc = last_ep.ubicacion_casa if last_ep else ""
    blocked_guest = last_ep.invitado_tipo if (last_ep and last_ep.hubo_invitado) else ""

    cast_slugs = [c.slug for c in showrunner.cast] or ["teo", "cami", "luqui"]
    cast_by_slug = {c.slug: c for c in showrunner.cast}

    prot_hist = [ep.protagonista_problema for ep in ordered]
    phen_hist = [ep.fenomeno for ep in ordered]
    loc_hist = [ep.ubicacion_casa for ep in ordered]
    guest_hist = [ep.invitado_tipo for ep in ordered if ep.hubo_invitado and ep.invitado_tipo]

    # Pick protagonist (respecting anti-repetition unless user explicitly forced one)
    if forced_protagonist and _norm_token(forced_protagonist) in {_norm_token(s) for s in cast_slugs}:
        chosen_prot_slug = next(s for s in cast_slugs if _norm_token(s) == _norm_token(forced_protagonist))
    else:
        chosen_prot_slug = _pick_least_recent(
            cast_slugs,
            history_values=prot_hist,
            blocked_value=blocked_prot,
        )
    chosen_prot_name = (
        cast_by_slug[chosen_prot_slug].name if chosen_prot_slug in cast_by_slug else chosen_prot_slug.title()
    )

    chosen_phen = (
        forced_phenomenon.strip()
        if (forced_phenomenon and forced_phenomenon.strip())
        else _pick_least_recent(
            showrunner.phenomena_pool,
            history_values=phen_hist,
            blocked_value=blocked_phen,
        )
    )
    compat_locs = _filter_compatible_locations(chosen_phen, showrunner.locations_pool, blocked_loc)
    chosen_loc = (
        forced_location.strip()
        if (forced_location and forced_location.strip())
        else _pick_least_recent(
            compat_locs,
            history_values=loc_hist,
            blocked_value=blocked_loc,
        )
    )

    # Optional guest rotation: alternate cleanly (ep 1: optional/no, ep 2: yes, ep 3: no, ep 4: yes...)
    # or include whenever yesterday had no guest so episodes stay fresh without crowding every day!
    include_guest = bool(showrunner.guest_pool) and (
        (last_ep is not None and not last_ep.hubo_invitado) or (last_ep is None and ep_num % 2 == 0)
    )
    guest_type = ""
    guest_desc = ""
    if include_guest and showrunner.guest_pool:
        guest_types = [g.type_id for g in showrunner.guest_pool]
        guest_type = _pick_least_recent(
            guest_types,
            history_values=guest_hist,
            blocked_value=blocked_guest,
        )
        matched_g = next((g for g in showrunner.guest_pool if g.type_id == guest_type), None)
        guest_desc = matched_g.description_es if matched_g else ""

    # Compute tomorrow's preview suggestion for [3] REGISTRO ACTUALIZADO
    next_prot = _pick_least_recent(
        cast_slugs,
        history_values=[*prot_hist, chosen_prot_slug],
        blocked_value=chosen_prot_slug,
    )
    next_phen = _pick_least_recent(
        showrunner.phenomena_pool,
        history_values=[*phen_hist, chosen_phen],
        blocked_value=chosen_phen,
    )
    next_compat_locs = _filter_compatible_locations(next_phen, showrunner.locations_pool, chosen_loc)
    next_loc = _pick_least_recent(
        next_compat_locs,
        history_values=[*loc_hist, chosen_loc],
        blocked_value=chosen_loc,
    )
    next_include_guest = bool(showrunner.guest_pool) and (not include_guest)
    next_guest = (
        _pick_least_recent(
            [g.type_id for g in showrunner.guest_pool],
            history_values=[*guest_hist, *( [guest_type] if guest_type else [] )],
            blocked_value=guest_type,
        )
        if next_include_guest
        else "ninguno"
    )

    # Rotate through the 4 ending archetypes cleanly so every day brings a fresh flavor (never repetitive!)
    end_id, end_desc = ENDING_ARCHETYPES[(max(1, ep_num) - 1) % len(ENDING_ARCHETYPES)]
    next_end_id = ENDING_ARCHETYPES[max(1, ep_num) % len(ENDING_ARCHETYPES)][0]

    return DailyRotationPlan(
        showrunner_slug=showrunner.slug,
        dia=dia,
        episodio_num=ep_num,
        protagonista_slug=chosen_prot_slug,
        protagonista_name=chosen_prot_name,
        fenomeno=chosen_phen,
        ubicacion_casa=chosen_loc,
        ending_archetype=end_id,
        ending_archetype_desc_es=end_desc,
        include_guest=include_guest,
        guest_type=guest_type,
        guest_description_es=guest_desc,
        blocked_protagonist=blocked_prot,
        blocked_phenomenon=blocked_phen,
        blocked_location=blocked_loc,
        blocked_guest_type=blocked_guest,
        used_hashes=[ep.firma_tematica_hash for ep in ordered if ep.firma_tematica_hash],
        used_hooks=[ep.gancho_resumen for ep in ordered if ep.gancho_resumen],
        next_suggested_rotation={
            "protagonista": next_prot,
            "fenomeno": next_phen,
            "ubicacion": next_loc,
            "final_sugerido": next_end_id,
            "invitado_sugerido": next_guest,
        },
    )


class ChatShowrunnerStore:
    """SQLite-backed store for Daily Chat Series Showrunners and anti-repetition episode logs."""

    def __init__(self, db: Database) -> None:
        self.db = db

    @staticmethod
    def _row_to_showrunner(row: Any) -> ChatSeriesShowrunner:
        raw_ar = str(row["aspect_ratio"] or "9:16")
        ar: Literal["9:16", "16:9"] = "16:9" if raw_ar == "16:9" else "9:16"
        try:
            cast_raw = json.loads(row["cast_json"] or "[]")
        except ValueError:
            cast_raw = []
        try:
            guest_raw = json.loads(row["guest_pool_json"] or "[]")
        except ValueError:
            guest_raw = []
        try:
            phen_raw = json.loads(row["phenomena_pool_json"] or "[]")
        except ValueError:
            phen_raw = []
        try:
            loc_raw = json.loads(row["locations_pool_json"] or "[]")
        except ValueError:
            loc_raw = []
        try:
            rules_raw = json.loads(row["rules_json"] or "{}")
        except ValueError:
            rules_raw = {}

        return ChatSeriesShowrunner(
            id=str(row["id"]),
            slug=str(row["slug"]),
            title=str(row["title"]),
            platform=str(row["platform"] or "Facebook"),
            tone=str(row["tone"] or ""),
            min_duration_s=int(row["min_duration_s"] or 300),
            max_duration_s=int(row["max_duration_s"] or 600),
            aspect_ratio=ar,
            cast=[ShowrunnerCastMember.model_validate(c) for c in cast_raw if isinstance(c, dict)],
            guest_pool=[ShowrunnerGuestArchetype.model_validate(g) for g in guest_raw if isinstance(g, dict)],
            phenomena_pool=[str(x) for x in phen_raw if str(x).strip()],
            locations_pool=[str(x) for x in loc_raw if str(x).strip()],
            rules=rules_raw if isinstance(rules_raw, dict) else {},
            active=bool(row["active"]),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    @staticmethod
    def _row_to_episode(row: Any) -> DailyEpisodeRecord:
        try:
            prox = json.loads(row["proxima_rotacion_json"] or "{}")
        except ValueError:
            prox = {}
        try:
            blocks = json.loads(row["script_blocks_json"] or "[]")
        except ValueError:
            blocks = []
        return DailyEpisodeRecord(
            id=str(row["id"]),
            showrunner_slug=str(row["showrunner_slug"]),
            dia=str(row["dia"]),
            episodio_num=int(row["episodio_num"] or 1),
            protagonista_problema=str(row["protagonista_problema"]),
            fenomeno=str(row["fenomeno"]),
            ubicacion_casa=str(row["ubicacion_casa"]),
            hubo_invitado=bool(row["hubo_invitado"]),
            invitado_tipo=str(row["invitado_tipo"] or ""),
            invitado_quien=str(row["invitado_quien"] or ""),
            gancho_resumen=str(row["gancho_resumen"] or ""),
            firma_tematica_hash=str(row["firma_tematica_hash"] or ""),
            rol_padres_es=str(row["rol_padres_es"] or ""),
            estado_grupo_es=str(row["estado_grupo_es"] or ""),
            resumen_ejecutivo_es=str(row["resumen_ejecutivo_es"] or ""),
            proxima_rotacion=prox if isinstance(prox, dict) else {},
            script_blocks=blocks if isinstance(blocks, list) else [],
            generation_id=str(row["generation_id"] or ""),
            chat_id=row["chat_id"],
            created_at=str(row["created_at"] or ""),
        )

    def get_active_showrunner(self) -> ChatSeriesShowrunner | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_series_showrunners WHERE active = 1 ORDER BY updated_at DESC LIMIT 1"
            ).fetchone()
            if row is None:
                row = conn.execute(
                    "SELECT * FROM chat_series_showrunners ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
        return self._row_to_showrunner(row) if row is not None else None

    def get_by_slug(self, slug: str) -> ChatSeriesShowrunner | None:
        with self.db.connect() as conn:
            row = conn.execute(
                "SELECT * FROM chat_series_showrunners WHERE slug = ?",
                (slugify_entity_name(slug),),
            ).fetchone()
        return self._row_to_showrunner(row) if row is not None else None

    def upsert_showrunner(self, spec: ChatSeriesShowrunner) -> ChatSeriesShowrunner:
        now = datetime.now(UTC).isoformat()
        slug = slugify_entity_name(spec.slug or spec.title)
        existing = self.get_by_slug(slug)
        rec_id = existing.id if existing else str(uuid.uuid4())
        created_at = existing.created_at if existing else now

        with self.db.connect() as conn:
            if spec.active:
                conn.execute("UPDATE chat_series_showrunners SET active = 0 WHERE slug != ?", (slug,))
            if existing is None:
                conn.execute(
                    """
                    INSERT INTO chat_series_showrunners (
                        id, slug, title, platform, tone, min_duration_s, max_duration_s, aspect_ratio,
                        cast_json, guest_pool_json, phenomena_pool_json, locations_pool_json, rules_json,
                        active, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        rec_id,
                        slug,
                        spec.title.strip() or "Chat Terror Adolescente",
                        spec.platform.strip() or "Facebook",
                        spec.tone.strip(),
                        int(spec.min_duration_s),
                        int(spec.max_duration_s),
                        spec.aspect_ratio,
                        json.dumps([c.model_dump() for c in spec.cast], ensure_ascii=False),
                        json.dumps([g.model_dump() for g in spec.guest_pool], ensure_ascii=False),
                        json.dumps(spec.phenomena_pool, ensure_ascii=False),
                        json.dumps(spec.locations_pool, ensure_ascii=False),
                        json.dumps(spec.rules, ensure_ascii=False),
                        1 if spec.active else 0,
                        created_at,
                        now,
                    ),
                )
            else:
                conn.execute(
                    """
                    UPDATE chat_series_showrunners
                    SET title = ?, platform = ?, tone = ?, min_duration_s = ?, max_duration_s = ?,
                        aspect_ratio = ?, cast_json = ?, guest_pool_json = ?, phenomena_pool_json = ?,
                        locations_pool_json = ?, rules_json = ?, active = ?, updated_at = ?
                    WHERE slug = ?
                    """,
                    (
                        spec.title.strip() or existing.title,
                        spec.platform.strip() or existing.platform,
                        spec.tone.strip(),
                        int(spec.min_duration_s),
                        int(spec.max_duration_s),
                        spec.aspect_ratio,
                        json.dumps([c.model_dump() for c in spec.cast], ensure_ascii=False),
                        json.dumps([g.model_dump() for g in spec.guest_pool], ensure_ascii=False),
                        json.dumps(spec.phenomena_pool, ensure_ascii=False),
                        json.dumps(spec.locations_pool, ensure_ascii=False),
                        json.dumps(spec.rules, ensure_ascii=False),
                        1 if spec.active else 0,
                        now,
                        slug,
                    ),
                )
        res = self.get_by_slug(slug)
        assert res is not None
        return res

    def upgrade_default_open_world_if_needed(self, showrunner: ChatSeriesShowrunner) -> ChatSeriesShowrunner:
        """Non-destructively upgrade legacy house-only default series to open-world teen-life pools + 5-6 min window."""
        if showrunner.slug != TEEN_HORROR_DEFAULT_SLUG:
            return showrunner
        default_spec = build_default_teen_horror_showrunner()
        seen_p = {_norm_token(x) for x in showrunner.phenomena_pool}
        seen_l = {_norm_token(x) for x in showrunner.locations_pool}
        new_p = [x for x in default_spec.phenomena_pool if _norm_token(x) not in seen_p]
        new_l = [x for x in default_spec.locations_pool if _norm_token(x) not in seen_l]
        needs_dur = showrunner.min_duration_s == 300 and showrunner.max_duration_s == 600
        if not new_p and not new_l and not needs_dur:
            return showrunner
        merged = showrunner.model_copy(
            update={
                "tone": default_spec.tone,
                "min_duration_s": default_spec.min_duration_s if needs_dur else showrunner.min_duration_s,
                "max_duration_s": default_spec.max_duration_s if needs_dur else showrunner.max_duration_s,
                # Place brand-new open-world scenarios BEFORE untouched house leftovers so Episode #4 immediately leaves the house!
                "phenomena_pool": [*showrunner.phenomena_pool[:3], *new_p, *showrunner.phenomena_pool[3:]],
                "locations_pool": [*showrunner.locations_pool[:3], *new_l, *showrunner.locations_pool[3:]],
            }
        )
        return self.upsert_showrunner(merged)

    def seed_default_teen_horror_series(
        self,
        series_bible: SeriesBibleStore | None = None,
        *,
        overwrite_cast_entities: bool = False,
    ) -> ChatSeriesShowrunner:
        """Idempotently seed 'Chat Terror Adolescente' + ensure Cami, Teo, Luqui exist in Biblia -> Personajes."""
        default_spec = build_default_teen_horror_showrunner()
        existing = self.get_by_slug(default_spec.slug)
        saved = existing if (existing is not None and not overwrite_cast_entities) else self.upsert_showrunner(default_spec)
        if existing is not None and not existing.active:
            saved = self.upsert_showrunner(existing.model_copy(update={"active": True}))
        saved = self.upgrade_default_open_world_if_needed(saved)

        if series_bible is not None:
            for member in saved.cast:
                ent = series_bible.get_by_slug(member.slug)
                if ent is None or overwrite_cast_entities:
                    series_bible.upsert_entity(
                        name=member.name,
                        kind="character",
                        visual_prompt_en=member.avatar_prompt_en,
                        voice_speaker_id=f"chat_{member.slug}",
                        voice_description=member.voice_description,
                        personality_es=member.personality_es,
                        gender=member.gender,
                    )
                elif not ent.personality_es.strip():
                    series_bible.update_entity_profile(
                        member.slug,
                        personality_es=member.personality_es,
                        gender=member.gender,
                    )
        return saved

    def list_recent_dialogue_lines(
        self,
        showrunner_slug: str = TEEN_HORROR_DEFAULT_SLUG,
        *,
        max_episodes: int = 10,
    ) -> list[str]:
        """Extract recent dialogue strings across prior episodes for cross-episode anti-repetition checks."""
        eps = self.list_episodes(showrunner_slug, limit=120)[-max_episodes:]
        lines: list[str] = []
        for ep in eps:
            for blk in ep.script_blocks:
                for raw in blk.get("mensajes") or []:
                    s = str(raw).strip()
                    if ":" in s:
                        s = s.split(":", 1)[1].strip()
                    if len(s) >= 12:
                        lines.append(s)
        return lines

    def list_episodes(self, showrunner_slug: str = TEEN_HORROR_DEFAULT_SLUG, limit: int = 120) -> list[DailyEpisodeRecord]:
        with self.db.connect() as conn:
            rows = conn.execute(
                """
                SELECT * FROM chat_daily_episodes
                WHERE showrunner_slug = ?
                ORDER BY episodio_num ASC, created_at ASC
                LIMIT ?
                """,
                (slugify_entity_name(showrunner_slug), max(1, min(500, int(limit)))),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def record_episode(self, record: DailyEpisodeRecord) -> DailyEpisodeRecord:
        now = datetime.now(UTC).isoformat()
        rec_id = record.id or str(uuid.uuid4())
        slug = slugify_entity_name(record.showrunner_slug or TEEN_HORROR_DEFAULT_SLUG)
        thematic_hash = record.firma_tematica_hash or compute_thematic_hash(
            protagonist=record.protagonista_problema,
            phenomenon=record.fenomeno,
            location=record.ubicacion_casa,
            hook_summary=record.gancho_resumen,
        )
        with self.db.connect() as conn:
            conn.execute(
                """
                INSERT INTO chat_daily_episodes (
                    id, showrunner_slug, dia, episodio_num, protagonista_problema, fenomeno,
                    ubicacion_casa, hubo_invitado, invitado_tipo, invitado_quien, gancho_resumen,
                    firma_tematica_hash, rol_padres_es, estado_grupo_es, resumen_ejecutivo_es,
                    proxima_rotacion_json, script_blocks_json, generation_id, chat_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    rec_id,
                    slug,
                    record.dia,
                    int(record.episodio_num),
                    record.protagonista_problema,
                    record.fenomeno,
                    record.ubicacion_casa,
                    1 if record.hubo_invitado else 0,
                    record.invitado_tipo,
                    record.invitado_quien,
                    record.gancho_resumen,
                    thematic_hash,
                    record.rol_padres_es,
                    record.estado_grupo_es,
                    record.resumen_ejecutivo_es,
                    json.dumps(record.proxima_rotacion, ensure_ascii=False),
                    json.dumps(record.script_blocks, ensure_ascii=False),
                    record.generation_id,
                    record.chat_id,
                    now,
                ),
            )
        return record.model_copy(
            update={
                "id": rec_id,
                "showrunner_slug": slug,
                "firma_tematica_hash": thematic_hash,
                "created_at": now,
            }
        )

    def delete_episode(self, episode_id: str) -> bool:
        with self.db.connect() as conn:
            cur = conn.execute("DELETE FROM chat_daily_episodes WHERE id = ?", (episode_id,))
        return cur.rowcount > 0

    def get_rotation_preview(
        self,
        showrunner_slug: str | None = None,
        *,
        today_iso: str | None = None,
    ) -> tuple[ChatSeriesShowrunner, list[DailyEpisodeRecord], DailyRotationPlan]:
        sr = (
            self.get_by_slug(showrunner_slug)
            if showrunner_slug
            else self.get_active_showrunner()
        )
        if sr is None:
            sr = build_default_teen_horror_showrunner()
        history = self.list_episodes(sr.slug)
        rotation = compute_rotation_constraints(sr, history, today_iso=today_iso)
        return sr, history, rotation


def build_daily_output_contract(
    *,
    showrunner: ChatSeriesShowrunner,
    rotation: DailyRotationPlan,
    episode: DailyEpisodeRecord,
    blocks: list[dict[str, Any]],
) -> dict[str, Any]:
    """Assemble the exact 4-section daily output contract ([1] METADATA, [2] GUION, [3] REGISTRO, [4] RESUMEN)."""
    blocked_items: list[str] = []
    if rotation.blocked_protagonist:
        blocked_items.append(f"protagonista={rotation.blocked_protagonist}")
    if rotation.blocked_phenomenon:
        blocked_items.append(f"fenómeno={rotation.blocked_phenomenon}")
    if rotation.blocked_location:
        blocked_items.append(f"ubicación={rotation.blocked_location}")
    if rotation.blocked_guest_type:
        blocked_items.append(f"invitado={rotation.blocked_guest_type}")

    metadata = {
        "serie": showrunner.title,
        "dia_o_fecha": episode.dia,
        "episodio_num": episode.episodio_num,
        "protagonista_problema": episode.protagonista_problema,
        "fenomeno": episode.fenomeno,
        "ubicacion_casa": episode.ubicacion_casa,
        "hubo_invitado": {
            "activo": episode.hubo_invitado,
            "tipo": episode.invitado_tipo or "ninguno",
            "quien": episode.invitado_quien or "ninguno",
        },
        "gancho_resumen": episode.gancho_resumen,
        "firma_tematica_hash": episode.firma_tematica_hash,
    }
    registro_actualizado = {
        "nuevo_episodio": episode.to_compact_history_entry(),
        "proxima_rotacion_sugerida": episode.proxima_rotacion or rotation.next_suggested_rotation,
    }
    inv_line = (
        f"Invitado rotativo: {episode.invitado_tipo} ({episode.invitado_quien or 'activo'}). "
        if episode.hubo_invitado
        else "Sin invitado externo hoy (elenco base Cami/Teo/Luqui). "
    )
    blocked_line = (
        f"Bloqueado por anti-repetición de ayer: {', '.join(blocked_items)}."
        if blocked_items
        else "Bloqueo anti-repetición: Episodio #1 (sin restricciones previas; firma registrada para mañana)."
    )
    resumen_lines = [
        f"Episodio #{episode.episodio_num} ({episode.dia}) — {showrunner.title}: protagonista {episode.protagonista_problema}, fenómeno «{episode.fenomeno}» en «{episode.ubicacion_casa}».",
        blocked_line,
        f"Rol de padres: {episode.rol_padres_es or 'Reglas nocturnas y tensión por no despertarlos.'}",
        f"{inv_line}Grupo y cierre: {episode.estado_grupo_es or 'Cierre en alto listo para el siguiente día.'}",
    ]
    resumen_ejecutivo = "\n".join(resumen_lines[:4])

    return {
        "metadata": metadata,
        "guion_bloques": blocks,
        "registro_actualizado": registro_actualizado,
        "resumen_ejecutivo_es": resumen_ejecutivo,
    }
