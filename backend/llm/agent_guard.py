"""Agentic pre-processing, intent routing, and anti-hallucination guards for local LLMs."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import BaseModel, Field

AUTO_PROFILE_ID = "auto"

SINGLE_SUBJECT_NEGATIVE_GUARDS = (
    "two people",
    "multiple people",
    "2girls",
    "2boys",
    "two women",
    "duplicate",
    "twin",
    "clone",
    "couple",
    "crowd",
)

# Conservative word-boundary typo fixes for frequent Spanish/English visual prompts
TYPO_CORRECTIONS: tuple[tuple[re.Pattern[str], str, str], ...] = (
    (re.compile(r"\bchiba\b", re.IGNORECASE), "chica", "chiba -> chica"),
    (re.compile(r"\bchibas\b", re.IGNORECASE), "chicas", "chibas -> chicas"),
    (re.compile(r"\botimo\s+prime\b", re.IGNORECASE), "Optimus Prime", "otimo prime -> Optimus Prime"),
    (re.compile(r"\boptimo\s+prime\b", re.IGNORECASE), "Optimus Prime", "optimo prime -> Optimus Prime"),
    (re.compile(r"\btranforme\b", re.IGNORECASE), "Transformer", "tranforme -> Transformer"),
    (re.compile(r"\btranformer\b", re.IGNORECASE), "Transformer", "tranformer -> Transformer"),
    (re.compile(r"\b(?:cenos|zenos|senios|ceno)\b", re.IGNORECASE), "senos", "cenos -> senos"),
    (re.compile(r"\bmantenen\b", re.IGNORECASE), "mantén", "mantenen -> mantén"),
    (re.compile(r"\bagregale\b", re.IGNORECASE), "agrégale", "agregale -> agrégale"),
    (re.compile(r"\bdemas\b", re.IGNORECASE), "demás", "demas -> demás"),
    (re.compile(r"\bbot\s+esponja\b", re.IGNORECASE), "Bob Esponja", "bot esponja -> Bob Esponja"),
    (re.compile(r"\bbob\s+esponga\b", re.IGNORECASE), "Bob Esponja", "bob esponga -> Bob Esponja"),
    (re.compile(r"\bbobsponja\b", re.IGNORECASE), "Bob Esponja", "bobsponja -> Bob Esponja"),
    (
        re.compile(r"\besp(?:a|i|ai|ay)r?de(?:r|n)?\s*-?\s*man\b", re.IGNORECASE),
        "Spider-Man",
        "esparden/espider man -> Spider-Man",
    ),
    (re.compile(r"\bspider\s+man\b", re.IGNORECASE), "Spider-Man", "spider man -> Spider-Man"),
    (re.compile(r"\bhombre\s+arana\b", re.IGNORECASE), "Hombre Araña", "hombre arana -> Hombre Araña"),
    (re.compile(r"\bairon\s*-?\s*man\b", re.IGNORECASE), "Iron Man", "airon man -> Iron Man"),
    (re.compile(r"\bbat\s+man\b", re.IGNORECASE), "Batman", "bat man -> Batman"),
    (re.compile(r"\bsuper\s+man\b", re.IGNORECASE), "Superman", "super man -> Superman"),
    (re.compile(r"\b(?:deadpul|dedpul)\b", re.IGNORECASE), "Deadpool", "deadpul -> Deadpool"),
    (re.compile(r"\b(?:wolberin|wolverin)\b", re.IGNORECASE), "Wolverine", "wolverin -> Wolverine"),
    (re.compile(r"\bholk\b", re.IGNORECASE), "Hulk", "holk -> Hulk"),
    (re.compile(r"\b(?:julk|jolk)\b", re.IGNORECASE), "Hulk", "julk -> Hulk"),
    (re.compile(r"\b(?:picachu|pica\s+chu)\b", re.IGNORECASE), "Pikachu", "picachu -> Pikachu"),
    (re.compile(r"\btanos\b", re.IGNORECASE), "Thanos", "tanos -> Thanos"),
    (re.compile(r"\b(?:darth|dar)\s+bader\b", re.IGNORECASE), "Darth Vader", "darth bader -> Darth Vader"),
    (re.compile(r"\bmuneco\b", re.IGNORECASE), "muñeco", "muneco -> muñeco"),
    (re.compile(r"\bmuneca\b", re.IGNORECASE), "muñeca", "muneca -> muñeca"),
    (re.compile(r"\bde\s+silicon\b", re.IGNORECASE), "de silicona", "de silicon -> de silicona"),
    (re.compile(r"\bsuper\s+(?:eroe|herore|erore)\b", re.IGNORECASE), "superhéroe", "super herore -> superhéroe"),
    (re.compile(r"\bsuper(?:eroe|herore|erore)\b", re.IGNORECASE), "superhéroe", "superherore -> superhéroe"),
    (re.compile(r"\ben\s+el\s+aua\b", re.IGNORECASE), "en el agua", "en el aua -> en el agua"),
    (re.compile(r"\bpisina\b", re.IGNORECASE), "piscina", "pisina -> piscina"),
    (re.compile(r"\bdebo\s+de\s+los\s+pies\b", re.IGNORECASE), "dedos de los pies", "debo -> dedos"),
    (re.compile(r"\bdebos\b", re.IGNORECASE), "dedos", "debos -> dedos"),
    (re.compile(r"\bddos\b", re.IGNORECASE), "dedos", "ddos -> dedos"),
    (re.compile(r"\bde\s+pei\b", re.IGNORECASE), "de pie", "de pei -> de pie"),
    (re.compile(r"\bdel\s+pei\b", re.IGNORECASE), "del pie", "del pei -> del pie"),
    (re.compile(r"\brpoa\b", re.IGNORECASE), "ropa", "rpoa -> ropa"),
    (re.compile(r"\bcmaa\b", re.IGNORECASE), "cama", "cmaa -> cama"),
    (re.compile(r"\bgfas\b", re.IGNORECASE), "gafas", "gfas -> gafas"),
    (re.compile(r"\brogo\b", re.IGNORECASE), "rojo", "rogo -> rojo"),
    (re.compile(r"\basul\b", re.IGNORECASE), "azul", "asul -> azul"),
    (re.compile(r"\bmima\s+(cra|cara)\b", re.IGNORECASE), "misma cara", "mima cra -> misma cara"),
    (re.compile(r"\b(la|su)\s+cra\b", re.IGNORECASE), r"\1 cara", "cra -> cara"),
    (re.compile(r"\bcorije\b", re.IGNORECASE), "corrige", "corije -> corrige"),
    (re.compile(r"\bcorrije\b", re.IGNORECASE), "corrige", "corrije -> corrige"),
    (re.compile(r"\bslen\b", re.IGNORECASE), "salen", "slen -> salen"),
    (re.compile(r"\bjven\b", re.IGNORECASE), "joven", "jven -> joven"),
    (re.compile(r"\bcuermpo\b", re.IGNORECASE), "cuerpo", "cuermpo -> cuerpo"),
    (re.compile(r"\bcuerop\b", re.IGNORECASE), "cuerpo", "cuerop -> cuerpo"),
    (re.compile(r"\benetero\b", re.IGNORECASE), "entero", "enetero -> entero"),
    (re.compile(r"\bcompelto\b", re.IGNORECASE), "completo", "compelto -> completo"),
    (re.compile(r"\bconpleto\b", re.IGNORECASE), "completo", "conpleto -> completo"),
    (re.compile(r"\bpierta\b", re.IGNORECASE), "pierna", "pierta -> pierna"),
    (re.compile(r"\bpiertas\b", re.IGNORECASE), "piernas", "piertas -> piernas"),
    (re.compile(r"\biamgen\b", re.IGNORECASE), "imagen", "iamgen -> imagen"),
    (re.compile(r"\bpallaso\b", re.IGNORECASE), "payaso", "pallaso -> payaso"),
    (re.compile(r"\bbolando\b", re.IGNORECASE), "volando", "bolando -> volando"),
    (re.compile(r"\bvolnado\b", re.IGNORECASE), "volando", "volnado -> volando"),
    (re.compile(r"\bbolar\b", re.IGNORECASE), "volar", "bolar -> volar"),
    (re.compile(r"\b(sale|salga|salir|va|esta|está)\s+boliendo\b", re.IGNORECASE), r"\1 volando", "boliendo -> volando"),
    (re.compile(r"\bsintura\b", re.IGNORECASE), "cintura", "sintura -> cintura"),
    (re.compile(r"\bse\s+abaja\b", re.IGNORECASE), "se agacha", "se abaja -> se agacha"),
    (re.compile(r"\babajarse\b", re.IGNORECASE), "agacharse", "abajarse -> agacharse"),
    (re.compile(r"\byuvia\b", re.IGNORECASE), "lluvia", "yuvia -> lluvia"),
    (re.compile(r"\bvajo\b", re.IGNORECASE), "bajo", "vajo -> bajo"),
    (re.compile(r"\blas\s+ala\b", re.IGNORECASE), "las alas", "las ala -> las alas"),
    (re.compile(r"\bmoviendose\b", re.IGNORECASE), "moviéndose", "moviendose -> moviéndose"),
)

# High-frequency Spanish visual vocabulary for conservative fuzzy typo correction (1-edit / transposition)
SPANISH_VISUAL_VOCAB: frozenset[str] = frozenset(
    {
        # Subjects & demographics
        "mujer", "mujeres", "chica", "chicas", "hombre", "hombres", "chico", "chicos",
        "joven", "persona", "personas", "modelo", "arquitecta", "violinista", "fotógrafa",
        "asiática", "asiatica", "rusa", "latina", "europea", "africana", "rubia", "rubio",
        "morena", "moreno", "pelirroja", "pelirrojo", "personaje", "muñeco", "muñeca",
        "androide", "robot", "guerrero", "guerrera", "princesa", "samurái", "gato", "perro",
        # Framing, posture & body
        "cuerpo", "completo", "completa", "entero", "entera", "general", "abierto", "abierta",
        "retrato", "primer", "plano", "vertical", "horizontal", "video", "short", "reel",
        "acostada", "acostado", "recostada", "recostado", "sentada", "sentado", "arrodillada",
        "parada", "parado", "caminando", "corriendo", "sonriendo", "mirando", "espaldas",
        "abriendo", "cerrando", "volando", "volar", "despegando", "despegar", "levantando",
        "levante", "levantarse", "elevando", "saltando", "girando", "flotando", "saludando",
        "agachando", "agacha", "hablando", "moviendo", "alas", "cielo", "aire", "cintura",
        "desnuda", "desnudo", "completamente", "delgada", "delgado", "atlética", "atletica",
        "rostro", "cabeza", "ojos", "boca", "labios", "cabello", "pelo", "largo", "corto",
        "manos", "mano", "dedos", "dedo", "pies", "piernas", "brazos", "hombros", "espalda",
        "descalza", "descalzo", "piel", "natural", "anatomía", "anatomia",
        # Clothing & objects
        "ropa", "vestido", "chaqueta", "camisa", "camiseta", "blusa", "falda", "pantalón",
        "pantalon", "jeans", "shorts", "bikini", "bañador", "lencería", "lenceria",
        "zapatos", "zapatillas", "tacones", "botas", "gafas", "lentes", "sombrero", "collar",
        "reloj", "bolso", "mochila", "cuero", "encaje", "seda", "algodón", "algodon",
        "cámara", "camara", "violín", "violin", "café", "cafe", "taza", "escritorio", "mesa",
        "silla", "sillón", "sillon", "espejo", "computadora", "teléfono", "telefono",
        # Environments & lighting
        "playa", "piscina", "cama", "cuarto", "habitación", "habitacion", "dormitorio",
        "informática", "informatica", "oficina", "estudio", "cafetería", "cafeteria",
        "parque", "bosque", "ciudad", "calle", "ventana", "balcón", "balcon", "terraza",
        "baño", "cocina", "sala", "gimnasio", "atardecer", "amanecer", "noche", "soleado",
        "interior", "composición", "composicion", "payaso", "taller", "jardín", "jardin",
        "lluvia", "nieve", "madera", "metal", "cristal", "agua", "arena", "iluminación",
        "iluminacion", "luminoso", "luminosa", "sombra", "sombras", "fondo", "escena", "detalle", "detalles",
        "fuego", "llamas", "ardiendo", "furia", "chispas", "humo", "niebla", "rayos", "hielo",
        "silicona", "superhéroe", "superheroe", "increíble", "increible", "figura", "figurilla",
        # Colors & styles
        "blanco", "blanca", "negro", "negra", "rojo", "roja", "azul", "verde", "amarillo",
        "amarilla", "rosado", "rosada", "morado", "dorado", "plateado", "oscuro", "oscura",
        "claro", "clara", "realista", "realismo", "fotografía", "fotografia", "anime",
        "ilustración", "ilustracion", "dibujo", "cinematográfico", "editorial", "moderno",
        "moderna", "vintage", "elegante", "ajustada", "ajustado",
        # Actions & edit verbs
        "crea", "crear", "genera", "generar", "cambia", "cambiar", "quitar", "quita",
        "ponle", "poner", "agrega", "añade", "corrige", "corregir", "arregla", "arreglar",
        "mejora", "mejorar", "transforma", "transformar", "convierte", "convertir",
        "dejarla", "dejarlo", "manteniendo", "conservando", "formado", "formada", "formados", "formadas",
        "deformado", "deformada", "malformado", "malformada", "borroso", "borrosa",
        "máxima", "maxima", "estándar", "estandar", "ágil", "agil", "imagen", "foto",
    }
)

# Common valid Spanish/English words that must NEVER be fuzzy-rewritten into visual nouns
SAFE_KNOWN_WORDS: frozenset[str] = frozenset(
    {
        "para", "pero", "como", "esta", "este", "esto", "esas", "esos", "unas", "unos",
        "sobre", "entre", "desde", "hasta", "donde", "cuando", "porque", "aunque", "tambien",
        "también", "solo", "sola", "todo", "toda", "todos", "todas", "otro", "otra", "otros",
        "mismo", "misma", "bien", "muy", "mas", "más", "menos", "poco", "mucho", "gran",
        "grande", "pequeño", "pequeña", "nuevo", "nueva", "viejo", "vieja", "bueno", "buena",
        "malo", "mala", "salen", "sale", "tiene", "tienen", "hace", "hacer", "estar", "siendo",
        "junto", "cerca", "lejos", "dentro", "fuera", "arriba", "abajo", "delante", "detrás",
        "detras", "alrededor", "hacia", "contra", "durante", "antes", "después", "despues",
        "sin", "con", "por", "los", "las", "del", "una", "uno", "que", "sus", "ese", "esa",
        "ella", "ellos", "ellas", "aquí", "aqui", "allí", "alli", "ahora", "luego", "siempre",
        "nunca", "casi", "nada", "algo", "alguien", "quien", "cual", "color", "estilo",
        "forma", "parte", "partes", "zona", "lado", "suave", "fuerte", "brillante", "calida",
        "cálida", "fría", "fria", "limpio", "limpia", "sucio", "húmedo", "humedo", "mojado",
        "mojada", "seco", "seca", "abierto", "abierta", "cerrado", "cerrada", "alto", "alta",
        "bajo", "baja", "fino", "fina", "grueso", "suelto", "suelta", "recogido", "niños",
        "ninos", "niña", "nina", "niño", "nino", "bebé", "bebe", "adulto", "adulta",
        "prime", "optimus", "leica", "spongebob", "esponja", "banana", "mono", "android",
        "hulk", "thor", "superman", "wolverine", "deadpool", "joker", "thanos", "godzilla",
        "luffy", "vegeta", "batman", "spiderman", "ironman", "vader", "pikachu", "goku", "naruto",
        # Common English words so English prompts are untouched
        "woman", "girl", "body", "full", "nude", "naked", "beach", "pool", "standing",
        "lying", "seated", "wearing", "dress", "jacket", "shirt", "shoes", "hands", "fingers",
        "feet", "toes", "face", "eyes", "hair", "blonde", "black", "white", "red", "blue",
        "green", "light", "lighting", "sunset", "photo", "photograph", "realistic", "portrait",
        "close", "shot", "room", "office", "studio", "wood", "dark", "natural", "skin",
        "camera", "vintage", "metal", "desk", "coffee", "table", "chair", "window", "change",
        "remove", "clothes", "clothing", "keep", "same", "preserve", "fix", "detail", "detailed",
    }
)

WORD_TOKEN_RE = re.compile(r"[A-Za-zÁÉÍÓÚÜÑáéíóúüñ]+")
# Body/garment words that must never be "fuzzy-corrected" into unrelated vocabulary
SAFE_KNOWN_WORDS = frozenset(
    SAFE_KNOWN_WORDS
    | {"senos", "seno", "pecho", "pechos", "busto", "torso", "agrégale", "agregale", "mantén", "manten", "brasier", "sujetador", "sudadera", "leggins", "calzas"}
)
VOCAB_LIST = sorted(SPANISH_VISUAL_VOCAB)


def _damerau_levenshtein(a: str, b: str) -> int:
    """Compute exact Damerau-Levenshtein distance (insert, delete, substitute, adjacent swap)."""
    la, lb = len(a), len(b)
    if abs(la - lb) > 2:
        return 3
    dp = [[0] * (lb + 1) for _ in range(la + 1)]
    for i in range(la + 1):
        dp[i][0] = i
    for j in range(lb + 1):
        dp[0][j] = j
    for i in range(1, la + 1):
        for j in range(1, lb + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            best = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
            if i > 1 and j > 1 and a[i - 1] == b[j - 2] and a[i - 2] == b[j - 1]:
                best = min(best, dp[i - 2][j - 2] + 1)
            dp[i][j] = best
    return dp[la][lb]


def _is_single_adjacent_transposition(a: str, b: str) -> bool:
    """Return True iff `a` and `b` have equal length and differ by exactly one adjacent char swap."""
    if len(a) != len(b):
        return False
    diffs = [i for i, (ca, cb) in enumerate(zip(a, b, strict=True)) if ca != cb]
    return (
        len(diffs) == 2
        and diffs[1] == diffs[0] + 1
        and a[diffs[0]] == b[diffs[1]]
        and a[diffs[1]] == b[diffs[0]]
    )


def _is_spanish_inflection_of(token: str, base: str) -> bool:
    """Protect valid Spanish plurals, verbs, and -al adjectives (e.g. 'vestidos', 'desnudar', 'general')."""
    if token == f"{base}s" and not base.endswith("s"):
        return True
    if token == f"{base}es":
        return True
    if token == f"{base}n":
        return True
    return token[-1] in ("r", "l", "d") and token[:-1] == base and len(token) >= 2 and token[-1] != token[-2]


def _fuzzy_correct_spanish_tokens(text: str) -> tuple[str, list[str]]:
    """Conservatively correct clear Spanish keyboard typos without touching valid minimal pairs."""
    notes: list[str] = []

    def _replace(match: re.Match[str]) -> str:
        raw_word = match.group(0)
        low = raw_word.lower()
        # Never touch short words (<= 4 chars), mid-sentence proper nouns, or known valid words
        if len(low) < 5 or low in SPANISH_VISUAL_VOCAB or low in SAFE_KNOWN_WORDS:
            return raw_word
        if raw_word[0].isupper() and match.start() > 0:
            return raw_word

        best_dist = 3
        best_matches: list[str] = []
        for candidate in VOCAB_LIST:
            if abs(len(candidate) - len(low)) > 2:
                continue
            # Require matching first letter OR first-two transposition
            if candidate[0] != low[0] and not (
                len(candidate) >= 2
                and len(low) >= 2
                and candidate[0] == low[1]
                and candidate[1] == low[0]
            ):
                continue
            if _is_spanish_inflection_of(low, candidate):
                return raw_word

            dist = _damerau_levenshtein(low, candidate)
            # Restrict fuzzy matching strictly to 1-edit typos (omissions, insertions, adjacent swaps).
            # 2-edit rewrites corrupt valid Spanish verbs (e.g. 'abriendo' -> 'ardiendo').
            if dist > 1:
                continue
            # For <= 7-char words at dist == 1, reject same-length substitutions (prevents valid
            # Spanish minimal pairs like plaza/playa, plato/plano, falta/falda, manera/madera,
            # larga/largo, corta/corto, vestida/vestido) while allowing omissions, insertions,
            # and adjacent transpositions (e.g. mujerr, cuerppo, vestdo, acostda, desndua).
            if (
                dist == 1
                and len(low) <= 7
                and len(low) == len(candidate)
                and not _is_single_adjacent_transposition(low, candidate)
            ):
                continue

            if dist < best_dist:
                best_dist = dist
                best_matches = [candidate]
            elif dist == best_dist:
                best_matches.append(candidate)

        # Require a single unambiguous winner at the minimum edit distance
        if len(best_matches) != 1:
            return raw_word

        best = best_matches[0]
        corrected = best.capitalize() if raw_word[0].isupper() else best
        notes.append(f"{raw_word} -> {corrected}")
        return corrected

    cleaned = WORD_TOKEN_RE.sub(_replace, text)
    return cleaned, notes

MULTIPLE_PEOPLE_CUES = (
    "dos mujeres",
    "dos chicas",
    "dos hombres",
    "dos personas",
    "tres ",
    "cuatro ",
    "pareja",
    "grupo",
    "multitud",
    "amigos",
    "amigas",
    "gemelas",
    "gemelos",
    "personas ",
    "mujeres ",
    "hombres ",
    "chicas ",
    "chicos ",
    "two women",
    "two girls",
    "two men",
    "two people",
    "three people",
    "couple",
    "group of",
    "crowd",
    "multiple people",
    "twins",
    " y un ",
    " y una ",
)

SINGLE_PERSON_CUES = (
    "una mujer",
    "mujer ",
    "una chica",
    "chica ",
    "un hombre",
    "hombre ",
    "un chico",
    "chico ",
    "una joven",
    "una persona",
    "una arquitecta",
    "una violinista",
    "una fotografa",
    "una fotógrafa",
    "un personaje",
    "un guerrero",
    "una modelo",
    "retrato de",
    "ella ",
    "a woman",
    "a girl",
    "a man",
    "a boy",
    "young woman",
    "single woman",
    "single person",
    "solo ",
    "1girl",
    "1boy",
    "portrait of",
)

CLOSEUP_OR_WIDE_CUES = (
    "primer plano",
    "close-up",
    "closeup",
    "macro",
    "paisaje",
    "landscape",
    "panoramic",
    "panorámic",
    "horizontal",
    "16:9",
)

NAMED_ENTITY_ALIASES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("optimus prime", ("optimus", "transformer", "autobot")),
    ("transformer", ("transformer", "optimus", "mecha", "robot")),
    ("bob esponja", ("spongebob", "sponge")),
    ("spongebob", ("spongebob", "sponge")),
    ("hulk", ("hulk",)),
    ("hombre increíble", ("hulk",)),
    ("hombre increible", ("hulk",)),
    ("leica", ("leica", "camera")),
    ("batman", ("batman",)),
    ("spider-man", ("spider-man", "spiderman")),
    ("spiderman", ("spider-man", "spiderman")),
    ("hombre araña", ("spider-man", "spiderman")),
    ("hombre arana", ("spider-man", "spiderman")),
    ("iron man", ("iron man", "ironman")),
    ("thor", ("thor",)),
    ("superman", ("superman",)),
    ("wolverine", ("wolverine",)),
    ("deadpool", ("deadpool",)),
    ("joker", ("joker",)),
    ("thanos", ("thanos",)),
    ("godzilla", ("godzilla",)),
    ("goku", ("goku",)),
    ("vegeta", ("vegeta",)),
    ("luffy", ("luffy",)),
    ("naruto", ("naruto",)),
    ("pikachu", ("pikachu",)),
    ("darth vader", ("darth vader", "vader")),
    ("shrek", ("shrek",)),
    ("mono android", ("monkey", "android", "robot")),
    ("mono androide", ("monkey", "android", "robot")),
)

# Concise canonical visual-trait hints injected into the LLM system prompt (not verbatim into ComfyUI)
# so small local LLMs never output bare names like "shaped like Hulk" without defining visual hallmarks.
RECOGNIZABLE_CONCEPT_HINTS: tuple[tuple[tuple[str, ...], str, str], ...] = (
    (
        ("hulk", "hombre increíble", "hombre increible"),
        "Hulk",
        (
            "massive hyper-muscular green-skinned humanoid giant, broad hunched shoulders, heavy furrowed brow, "
            "fierce intense expression, wild dark hair, tattered purple shorts/pants"
        ),
    ),
    (
        ("optimus prime",),
        "Optimus Prime",
        (
            "towering red-and-blue metallic Autobot leader robot, silver faceplate, glowing blue optics, "
            "windshield chest plates, intricate mechanical joints and exhaust stacks"
        ),
    ),
    (
        ("bob esponja", "spongebob"),
        "SpongeBob",
        (
            "cheerful square yellow porous sea-sponge character, large expressive blue eyes, buck teeth, "
            "white collared shirt, red tie, brown square shorts"
        ),
    ),
    (
        ("spider-man", "spiderman", "hombre araña", "hombre arana"),
        "Spider-Man",
        (
            "agile superhero in form-fitting crimson red and royal blue spandex bodysuit covered with "
            "raised black spider-web lines, large black spider emblem centered on red chest, red webbed "
            "gloves, red webbed boots, and red webbed hood/mask with expressive white eye lenses"
        ),
    ),
    (
        ("batman",),
        "Batman",
        (
            "imposing dark vigilante in sculpted charcoal-and-black armored batsuit, pointed-ear cowl, "
            "bat chest emblem, utility belt, heavy dark cape"
        ),
    ),
    (
        ("iron man",),
        "Iron Man",
        (
            "sleek crimson-and-gold metallic powered exoskeleton armor, glowing cyan chest arc reactor, "
            "illuminated visor slits, articulated mechanical plates"
        ),
    ),
    (
        ("darth vader",),
        "Darth Vader",
        (
            "tall imposing figure in glossy black samurai-inspired helmet and respirator mask, "
            "illuminated chest control panel, dark armor, flowing black cape"
        ),
    ),
    (
        ("goku",),
        "Goku",
        (
            "spiky black-haired martial artist (or glowing golden-haired Super Saiyan if specified) "
            "in orange martial arts gi with blue undershirt, sash, and boots"
        ),
    ),
    (
        ("pikachu",),
        "Pikachu",
        (
            "small plump bright-yellow electric mouse creature with long black-tipped pointed ears, "
            "rosy red cheeks, and jagged lightning-bolt tail"
        ),
    ),
    (
        ("godzilla",),
        "Godzilla",
        (
            "colossal prehistoric reptilian kaiju with rugged dark charcoal scales, jagged glowing "
            "dorsal plates along its back, massive tail, and towering silhouette"
        ),
    ),
)


class SceneEffectSpec(BaseModel):
    """Physical/elemental visual effect detected in a user prompt for scene-coherent integration."""

    effect_id: Literal["fire", "water", "smoke", "energy", "ice"]
    emits_light: bool = False
    required_english_cues: tuple[str, ...]
    prompt_guidance: str


SCENE_EFFECT_RULES: tuple[tuple[tuple[str, ...], SceneEffectSpec], ...] = (
    (
        (
            "en llamas",
            "en fuego",
            "prenda en fuego",
            "prenda en llamas",
            "prender en fuego",
            "prender en llamas",
            "prenderse fuego",
            "ardiendo",
            "llamas",
            "fuego",
            "incendi",
            "on fire",
            "catch fire",
            "burst into flames",
            "flames",
            "burning",
            "ignite",
            "blazing",
            "inferno",
        ),
        SceneEffectSpec(
            effect_id="fire",
            emits_light=True,
            required_english_cues=(
                "fire",
                "flame",
                "flames",
                "burning",
                "blaze",
                "blazing",
                "ember",
                "embers",
                "ignite",
                "igniting",
                "fiery",
                "inferno",
            ),
            prompt_guidance=(
                "FIRE & FLAMES INTEGRATION: Anchor vivid flickering flames directly onto the existing subject's "
                "body, limbs, outfit, or specified surfaces; include rising glowing embers, heat shimmer, and "
                "wisps of smoke; explicitly describe warm orange-amber firelight and dynamic flickering highlights "
                "illuminating the existing subject's material/textures and nearby background while keeping subject "
                "identity, proportions, framing, and setting layout intact."
            ),
        ),
    ),
    (
        (
            "bajo la lluvia",
            "lluvia",
            "mojad",
            "salpic",
            "lloviendo",
            "rain",
            "raining",
            "soaked",
            "wet",
            "splashing",
            "water droplets",
        ),
        SceneEffectSpec(
            effect_id="water",
            emits_light=False,
            required_english_cues=(
                "rain",
                "raindrops",
                "water",
                "wet",
                "soaked",
                "droplets",
                "puddle",
                "puddles",
                "splash",
                "splashing",
                "damp",
            ),
            prompt_guidance=(
                "WATER & RAIN INTEGRATION: Render falling droplets or water splashes directly on the existing "
                "subject and environment; describe realistic wet sheen, glistening highlights, darkened damp "
                "materials, and subtle reflections on existing surfaces without altering subject identity or location."
            ),
        ),
    ),
    (
        (
            "humo",
            "niebla",
            "neblina",
            "vapor",
            "bruma",
            "smoke",
            "fog",
            "mist",
            "steam",
            "haze",
        ),
        SceneEffectSpec(
            effect_id="smoke",
            emits_light=False,
            required_english_cues=("smoke", "fog", "mist", "steam", "haze", "vapor", "billowing"),
            prompt_guidance=(
                "SMOKE & ATMOSPHERE INTEGRATION: Weave curling wisps of smoke, mist, or steam naturally around "
                "the existing subject and background depth, softening backlit contours while keeping the subject's "
                "face, identity, and layout clearly visible and unaltered."
            ),
        ),
    ),
    (
        (
            "rayos",
            "relámpago",
            "relampago",
            "electricidad",
            "energía",
            "energia",
            "aura",
            "brillando",
            "ojos brillantes",
            "chispas",
            "lightning",
            "electricity",
            "energy",
            "glowing",
            "sparks",
            "radiant",
        ),
        SceneEffectSpec(
            effect_id="energy",
            emits_light=True,
            required_english_cues=(
                "lightning",
                "electric",
                "electricity",
                "energy",
                "glow",
                "glowing",
                "sparks",
                "aura",
                "luminous",
                "radiant",
                "crackling",
            ),
            prompt_guidance=(
                "ENERGY & LIGHTNING INTEGRATION: Anchor crackling electric arcs, sparks, or luminous aura directly "
                "around the existing subject's body, hands, or eyes; explicitly describe colored emissive rim-light "
                "and reflections illuminating the existing subject's textures and surroundings while preserving "
                "subject identity, proportions, framing, and environment."
            ),
        ),
    ),
    (
        (
            "congelad",
            "hielo",
            "escarcha",
            "nieve",
            "nevando",
            "ice",
            "icy",
            "frost",
            "frozen",
            "snow",
            "snowing",
        ),
        SceneEffectSpec(
            effect_id="ice",
            emits_light=False,
            required_english_cues=("ice", "icy", "frost", "frozen", "snow", "snowflakes", "crystalline"),
            prompt_guidance=(
                "ICE & FROST INTEGRATION: Form crystalline frost, rime ice, or falling snowflakes directly over "
                "the existing subject and surfaces, adding crisp cold specular reflections and pale icy light "
                "bounce while preserving exact subject identity, pose, and background layout."
            ),
        ),
    ),
)


def resolve_recognizable_concept_hints(text: str) -> list[tuple[str, str]]:
    """Return deduplicated `(label, visual_traits)` hints for iconic concepts mentioned in `text`."""
    low = f" {text.lower()} "
    hits: list[tuple[str, str]] = []
    seen_labels: set[str] = set()
    for triggers, label, traits in RECOGNIZABLE_CONCEPT_HINTS:
        if label in seen_labels:
            continue
        if any(re.search(rf"(?<!\w){re.escape(trig)}(?!\w)", low) for trig in triggers):
            hits.append((label, traits))
            seen_labels.add(label)
    return hits


def detect_scene_effects(text: str) -> list[SceneEffectSpec]:
    """Detect explicit elemental/physical visual effects requested by the user."""
    low = text.lower()
    found: list[SceneEffectSpec] = []
    seen_ids: set[str] = set()
    for triggers, spec in SCENE_EFFECT_RULES:
        if spec.effect_id in seen_ids:
            continue
        if any(
            (re.search(rf"(?<!\w){re.escape(trig)}", low) if len(trig) <= 5 else trig in low)
            for trig in triggers
        ):
            found.append(spec)
            seen_ids.add(spec.effect_id)
    return found

UNDRESS_OR_NUDE_CUES = (
    "quitar la ropa",
    "quita la ropa",
    "quítale la ropa",
    "quitale la ropa",
    "sin ropa",
    "dejarla desnuda",
    "dejarlo desnudo",
    "completamente desnuda",
    "completamente desnudo",
    "desnuda",
    "desnudo",
    "remove clothes",
    "remove all clothing",
    "undress",
    "nude",
    "naked",
)

NUDITY_OUTPUT_CUES = (
    "nude",
    "naked",
    "unclothed",
    "undressed",
    "bare skin",
    "bare body",
    "topless",
    "no clothing",
    "without clothes",
)

PLURAL_OUTPUT_CUES = (
    "two women",
    "two girls",
    "two men",
    "two people",
    "three people",
    "a couple of",
    "group of people",
    "twin sisters",
    "two figures",
    "several people",
)

ALIEN_OUTDOOR_DRIFT_TERMS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("forest", ("bosque", "selva", "forest", "woods", "árbol", "arbol", "tree")),
    ("sunlit grass", ("césped", "cesped", "pasto", "prado", "grass", "lawn", "parque", "park")),
    ("beach", ("playa", "mar", "océano", "oceano", "arena", "beach", "ocean", "sea")),
    ("desert", ("desierto", "dunas", "desert", "dune")),
    ("mountain", ("montaña", "montana", "mountain", "alps")),
)


COSTUME_SWAP_CUES: tuple[str, ...] = (
    "con traje de",
    "con el traje de",
    "con un traje de",
    "con disfraz de",
    "disfrazado de",
    "disfrazada de",
    "vestido de",
    "vestida de",
    "vestido como",
    "vestida como",
    "con armadura de",
    "con ropa de",
    "con uniforme de",
    "dressed as",
    "dressed in",
    "wearing a",
    "costume of",
    "suit of",
)

COSTUME_BODY_PART_CUES: tuple[str, ...] = (
    "torso",
    "chest",
    "arms",
    "sleeves",
    "legs",
    "gloves",
    "boots",
    "hood",
    "cape",
    "armor",
    "bodysuit",
    "spandex",
    "emblem",
    "logo",
    "helmet",
    "mask",
    "webbed",
    "web pattern",
    "web lines",
)

_WEARER_BODY_ONLY_TRAITS: dict[str, str] = {
    "SpongeBob": (
        "cheerful square yellow porous sea-sponge face and rectangular head with large expressive "
        "blue eyes, eyelashes, nose, and two buck teeth (KEEP his unmasked yellow sponge face/head "
        "100% visible as a tangible 3D physical character — NEVER turn him into a human and NEVER "
        "cover his face with a closed mask; replace ONLY his clothes with the requested costume)"
    ),
    "Hulk": (
        "massive hyper-muscular green-skinned humanoid giant with broad shoulders, heavy furrowed brow, "
        "and fierce unmasked face clearly visible (replace his default clothes with the requested costume)"
    ),
    "Goku": (
        "spiky black-haired martial artist unmasked face and athletic build clearly visible "
        "(replace his default gi with the requested costume)"
    ),
    "Pikachu": (
        "plump bright-yellow electric mouse creature with pointed black-tipped ears, rosy red cheeks, "
        "and jagged lightning tail clearly visible and unmasked"
    ),
}

# Physical identity cues that MUST appear in `positive_prompt` when that character is the wearer
# in a costume swap — prevents the LLM from turning SpongeBob into a generic human Spider-Man.
_WEARER_REQUIRED_VISUAL_CUES: dict[str, tuple[tuple[str, ...], str]] = {
    "SpongeBob": (
        ("yellow", "sponge", "square", "rectangular", "porous"),
        "SpongeBob's cheerful square porous yellow sea-sponge face with big blue eyes, eyelashes, nose, and two buck teeth",
    ),
    "Hulk": (
        ("green", "muscular", "giant"),
        "Hulk's massive muscular green-skinned face with heavy furrowed brow and fierce expression",
    ),
    "Pikachu": (
        ("yellow", "ears", "cheeks", "tail"),
        "Pikachu's plump bright-yellow face with pointed black-tipped ears, rosy red cheeks, and lightning tail",
    ),
    "Goku": (
        ("spiky", "hair"),
        "Goku's iconic spiky black hair and expressive face",
    ),
    "Godzilla": (
        ("reptilian", "scales", "dorsal", "kaiju", "tail"),
        "Godzilla's rugged dark scaled reptilian kaiju head, snout, dorsal plates, and massive tail",
    ),
}

_WEARER_FACE_VISIBLE_CUES: tuple[str, ...] = (
    "face",
    "eyes",
    "buck teeth",
    "teeth",
    "head",
    "unmasked",
    "smiling",
    "grinning",
    "ears",
    "snout",
)


_COSTUME_SOURCE_OPEN_FACE_TRAITS: dict[str, str] = {
    "Spider-Man": (
        "Spider-Man's crimson red and royal blue spandex bodysuit covered with raised black "
        "spider-web lines, a large black spider emblem across the center of the red chest, blue "
        "spandex sleeves and legs, red webbed gloves on the hands, red webbed superhero boots on "
        "the feet, and an open red webbed hood framing the character's unmasked face"
    ),
    "Batman": (
        "Batman's sculpted charcoal-and-black armored batsuit covering the torso, arms, and legs "
        "with a bold black bat chest emblem, yellow utility belt, armored gauntlets and gloves, "
        "black tactical boots, and flowing dark cape with open cowl framing the character's face"
    ),
    "Iron Man": (
        "Iron Man's sleek crimson-and-gold metallic powered exoskeleton armor covering the torso, "
        "arms, gloves, legs, and boots with a glowing cyan chest arc reactor and open collar "
        "leaving the character's face clearly visible"
    ),
    "Darth Vader": (
        "Darth Vader's glossy black armored bodysuit covering the torso, arms, gloves, legs, and "
        "boots with an illuminated chest control panel and flowing black cape leaving the "
        "character's face clearly visible"
    ),
}


_CONFLICTING_MASK_RE = re.compile(
    r",?\s*\b(?:(?:iconic\s+|black\s+|red\s+)?(?:eye-?)?mask\s+covering\s+(?:his\s+|her\s+|the\s+)?(?:eyes|face)|"
    r"(?:signature\s+|expressive\s+|glowing\s+)?(?:white\s+)?eye\s+lenses|"
    r"fingerless\s+gloves)\b",
    re.IGNORECASE,
)


def enforce_costume_swap_blueprint(positive_prompt: str, intent: PromptIntentSpec) -> str:
    """Guarantee costume-first body mapping + unmasked wearer face so Z-Image/FLUX nail mashups 100%."""
    if not intent.is_costume_swap:
        return positive_prompt

    text = re.sub(r"\bSpongeBob\s+SquarePants\b", "SpongeBob", positive_prompt, flags=re.IGNORECASE)
    text = _CONFLICTING_MASK_RE.sub("", text)
    text = re.sub(r"\s{2,}", " ", text).strip(" ,;")
    low = text.lower()

    wearer = intent.costume_wearer_label
    costume_label = ""
    costume_desc = ""
    for label, traits in intent.concept_hints:
        if label != wearer:
            costume_label = label
            costume_desc = _COSTUME_SOURCE_OPEN_FACE_TRAITS.get(label, traits)
            break

    # When both wearer and iconic costume are known, enforce the empirically proven diffusion order:
    # 1) Full costume covering torso, arms, gloves, legs, and boots FIRST (overrides default-outfit prior),
    # 2) Wearer's unmasked face emerging from the open hood/collar SECOND (prevents human replacement),
    # 3) LLM's requested scene/setting/lighting intact right after.
    if wearer and wearer in _WEARER_REQUIRED_VISUAL_CUES and costume_desc:
        wearer_face = _WEARER_REQUIRED_VISUAL_CUES[wearer][1]
        has_costume_first = (
            "entire torso, arms, and legs are fully covered" in low
            or "entire rectangular torso, arms, and legs are fully covered" in low
        )
        if not has_costume_first:
            # Keep setting/action/lighting sentences from the LLM while removing contradictory subject boilerplate
            sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", text) if s.strip()]
            scene_tail = " ".join(sentences[1:]) if len(sentences) > 1 else text
            shape_adj = "rectangular " if wearer == "SpongeBob" else ""
            anchor = (
                f"Full-body shot of {wearer} dressed completely in a tight {costume_label} superhero "
                f"costume. Entire {shape_adj}torso, arms, and legs are fully covered in {costume_desc}. "
                f"Only {wearer_face} is visible emerging from the open costume hood."
            )
            return f"{anchor} {scene_tail}".strip()
        return text

    if wearer and wearer in _WEARER_REQUIRED_VISUAL_CUES:
        phys_cues, visual_desc = _WEARER_REQUIRED_VISUAL_CUES[wearer]
        phys_hits = sum(1 for cue in phys_cues if cue in low)
        face_visible = any(cue in low for cue in _WEARER_FACE_VISIBLE_CUES)
        if phys_hits < 2 or not face_visible:
            text = f"Full-body view showing {visual_desc} clearly visible; {text}"
            low = text.lower()

    garment_hits = sum(1 for cue in COSTUME_BODY_PART_CUES if cue in low)
    if garment_hits < 3 and costume_desc:
        text = (
            f"{text.rstrip('.')}. Entire torso, arms, and legs are fully covered in "
            f"{costume_desc}."
        )
    return text


class PromptIntentSpec(BaseModel):
    """Deterministic pre-LLM intent specification to anchor small local models."""

    normalized_prompt: str
    normalizations: list[str] = Field(default_factory=list)
    subject_count: Literal["single", "multiple", "unspecified"] = "unspecified"
    is_single_standing_person: bool = False
    required_entities: list[str] = Field(default_factory=list)
    requested_effects: list[SceneEffectSpec] = Field(default_factory=list)
    concept_hints: list[tuple[str, str]] = Field(default_factory=list)
    wants_nude_or_undress: bool = False
    is_costume_swap: bool = False
    costume_wearer_label: str = ""
    has_mask: bool = False


def normalize_user_prompt(raw: str) -> tuple[str, list[str]]:
    """Apply phrase + conservative fuzzy typo normalization so small LLMs understand noisy Spanish."""
    text = raw.strip()
    notes: list[str] = []
    for pattern, repl, note in TYPO_CORRECTIONS:
        updated = pattern.sub(repl, text)
        if updated != text:
            text = updated
            notes.append(note)
    text, fuzzy_notes = _fuzzy_correct_spanish_tokens(text)
    notes.extend(fuzzy_notes)
    return text, notes


ENGLISH_ONLY_MARKERS: frozenset[str] = frozenset(
    {
        "the", "with", "wearing", "standing", "lying", "sitting", "woman", "girl", "man", "boy",
        "portrait", "photo", "photograph", "realistic", "lighting", "background", "change",
        "remove", "clothes", "dress", "jacket", "shoes", "hands", "fingers", "feet", "toes",
        "beach", "pool", "room", "sunset", "window", "smiling", "looking", "blonde", "hair",
        "eyes", "skin", "body", "full", "shot", "close", "wide", "cinematic", "anime",
    }
)
SPANISH_DETECTION_MARKERS: frozenset[str] = frozenset(
    {
        "una", "uno", "unos", "unas", "con", "sin", "por", "para", "del", "los", "las", "que",
        "mujer", "chica", "hombre", "chico", "joven", "cuerpo", "completo", "desnuda", "desnudo",
        "ropa", "vestido", "chaqueta", "cama", "cuarto", "playa", "piscina", "cambia", "cambiar",
        "quita", "quitar", "ponle", "corrige", "arregla", "mejora", "crea", "genera", "foto",
        "imagen", "pelo", "ojos", "cara", "rostro", "manos", "dedos", "pies", "estilo", "rojo",
        "azul", "negro", "blanco", "rubia", "morena", "acostada", "sentada", "parada", "junto",
    }
)
PROOFREAD_REFUSAL_CUES: tuple[str, ...] = (
    "lo siento",
    "no puedo",
    "como modelo",
    "as an ai",
    "i cannot",
    "i'm sorry",
    "sorry,",
)
PROOFREAD_PREFIX_RE = re.compile(
    r"^(?:frase\s+corregida|correcci[oó]n|resultado|espa[ñn]ol|texto\s+corregido)\s*:\s*",
    re.IGNORECASE,
)


def looks_like_english_only(text: str) -> bool:
    """Return True when the prompt is already written in English (no Spanish proofreading needed)."""
    low = text.lower()
    if any(ch in low for ch in "áéíóúñü¿¡"):
        return False
    tokens = WORD_TOKEN_RE.findall(low)
    if not tokens:
        return True
    es_hits = sum(1 for t in tokens if t in SPANISH_DETECTION_MARKERS)
    en_hits = sum(1 for t in tokens if t in ENGLISH_ONLY_MARKERS)
    return en_hits >= 2 and es_hits == 0


_ENGLISH_REPLY_MARKERS: frozenset[str] = frozenset(
    {
        "the", "your", "prompt", "revised", "added", "removed", "ensuring", "features", "now",
        "with", "within", "without", "while", "against", "this", "that", "from", "all", "and",
        "image", "fully", "rendered", "explicitly", "naming", "preserving", "setting", "shadows",
        "profile", "deviations", "hallucinations", "elements", "natural", "realistic", "scene",
        "generated", "generating", "created", "creating", "here", "ready", "wearing", "dressed",
    }
)
_SPANISH_REPLY_MARKERS: frozenset[str] = frozenset(
    {
        "el", "la", "los", "las", "un", "una", "unos", "unas", "con", "sin", "para", "por", "del",
        "de", "en", "que", "su", "sus", "al", "se", "como", "sobre", "bajo", "imagen", "video",
        "escena", "traje", "perfil", "genero", "generando", "generaré", "creo", "creando",
        "edito", "editando", "listo", "lista", "personaje", "estilo", "fondo", "urbano",
    }
)


def looks_predominantly_english(text: str) -> bool:
    """Detect English assistant replies even if they embed a Spanish profile name with accents."""
    low = (text or "").lower()
    if not low.strip():
        return False
    tokens = WORD_TOKEN_RE.findall(low)
    if len(tokens) < 3:
        return False
    en_hits = sum(1 for t in tokens if t in _ENGLISH_REPLY_MARKERS)
    es_hits = sum(1 for t in tokens if t in _SPANISH_REPLY_MARKERS)
    return en_hits >= 3 and en_hits > es_hits * 2


def sanitize_spanish_proofread(original: str, candidate: str) -> str | None:
    """Validate LLM-proofread Spanish so it never hallucinates, refuses, or translates to English."""
    cleaned = (candidate or "").strip()
    if not cleaned:
        return None
    # Keep first non-empty line only and strip wrapping quotes / helper labels
    first_line = next((ln.strip() for ln in cleaned.splitlines() if ln.strip()), "")
    first_line = PROOFREAD_PREFIX_RE.sub("", first_line).strip().strip('"\'«»`')
    if not first_line:
        return None

    low = first_line.lower()
    if any(cue in low for cue in PROOFREAD_REFUSAL_CUES):
        return None

    # Guard against wild expansion/truncation (proofreading must stay close to original length)
    orig_len = max(len(original.strip()), 1)
    ratio = len(first_line) / orig_len
    if ratio < 0.55 or ratio > 1.55:
        return None

    # Reject if the proofreader accidentally translated Spanish into English
    if not looks_like_english_only(original) and looks_like_english_only(first_line):
        return None

    # Preserve explicitly named iconic entities from Stage 1
    orig_low = original.lower()
    for trigger, aliases in NAMED_ENTITY_ALIASES:
        if trigger in orig_low and not any(a in low for a in (*aliases, trigger)):
            return None

    return first_line


def resolve_auto_profile(
    user_prompt: str,
    *,
    has_input_image: bool,
    has_mask: bool = False,
) -> str:
    """Deterministically route `profile_id='auto'` to the best specialized V1 profile."""
    normalized, _ = normalize_user_prompt(user_prompt)
    low = normalized.lower()

    if has_input_image:
        if any(
            k in low
            for k in ("a anime", "estilo anime", "en anime", "como anime", "to anime", "into anime")
        ):
            return "real_to_anime"
        if any(
            k in low
            for k in (
                "a real",
                "en real",
                "foto real",
                "realista",
                "live action",
                "to real",
                "photorealistic",
            )
        ):
            return "anime_to_real"
        if any(
            k in low
            for k in (
                "corrige",
                "corregir",
                "arregla",
                "arreglar",
                "mejora",
                "mejorar",
                "mal formado",
                "deformad",
                "dedos",
                "pies",
                "ojos",
                "borros",
                "fix",
                "repair",
                "enhance",
            )
        ):
            return "enhance_fix"
        if has_mask or any(
            k in low
            for k in (
                "ropa",
                "vestido",
                "camisa",
                "chaqueta",
                "pantal",
                "zapatos",
                "gafas",
                "collar",
                "quitar",
                "quita",
                "ponle",
                "cambia",
                "cambiar",
                "color",
                "objeto",
                "desnuda",
                "desnudo",
            )
        ):
            return "objects_apparel"
        return "realism"

    # T2I mode: NEVER route to edit-only profiles (`real_to_anime`, `anime_to_real`, `enhance_fix`)
    if any(
        k in low
        for k in (
            "anime",
            "manga",
            "ilustración",
            "ilustracion",
            "dibujo",
            "caricatura",
            "chibi",
            "cartoon",
            "personaje para niños",
            "personaje para ninos",
        )
    ):
        return "anime"
    if any(
        k in low
        for k in (
            "producto",
            "taza de",
            "reloj ",
            "perfume",
            "botella",
            "zapatilla",
            "camiseta sola",
            "logo",
            "logotipo",
            "empaque",
        )
    ) and not any(k in low for k in SINGLE_PERSON_CUES):
        return "objects_apparel"
    return "realism"


def analyze_prompt_intent(
    user_prompt: str,
    *,
    mode: Literal["t2i", "edit"],
    has_mask: bool = False,
    posture: str = "standing",
    is_full_body: bool = False,
) -> PromptIntentSpec:
    """Extract deterministic subject count, entities, and edit intent before calling the LLM."""
    normalized, notes = normalize_user_prompt(user_prompt)
    low = f" {normalized.lower()} "

    subject_count: Literal["single", "multiple", "unspecified"] = "unspecified"
    if any(cue in low for cue in MULTIPLE_PEOPLE_CUES):
        subject_count = "multiple"
    elif any(cue in low for cue in SINGLE_PERSON_CUES):
        subject_count = "single"

    wants_nude = any(cue in low for cue in UNDRESS_OR_NUDE_CUES)

    required_entities: list[str] = []
    for trigger, _aliases in NAMED_ENTITY_ALIASES:
        if trigger in low:
            required_entities.append(trigger)

    requested_effects = detect_scene_effects(normalized)
    raw_concept_hints = resolve_recognizable_concept_hints(normalized)
    swap_positions = [low.find(cue) for cue in COSTUME_SWAP_CUES if cue in low]
    first_swap_pos = min(swap_positions) if swap_positions else -1
    is_costume_swap = first_swap_pos >= 0 or (
        len(raw_concept_hints) >= 2
        and any(k in low for k in ("traje", "disfraz", "armadura", "superhéroe", "superheroe", "suit", "costume"))
    )
    concept_hints: list[tuple[str, str]] = []
    costume_wearer_label = ""
    if is_costume_swap and raw_concept_hints:
        # Strip default clothing from the wearer (character named before the costume cue) so
        # canonical default-outfit words never fight the requested costume swap in diffusion.
        trigger_by_label = {label: triggers for triggers, label, _ in RECOGNIZABLE_CONCEPT_HINTS}
        for idx_h, (label, traits) in enumerate(raw_concept_hints):
            triggers = trigger_by_label.get(label, ())
            hit_positions = [low.find(t) for t in triggers if t in low]
            earliest = min(hit_positions) if hit_positions else -1
            is_wearer = (
                (first_swap_pos >= 0 and earliest >= 0 and earliest < first_swap_pos)
                or (first_swap_pos < 0 and idx_h == 0)
            )
            if is_wearer:
                if not costume_wearer_label:
                    costume_wearer_label = label
                if label in _WEARER_BODY_ONLY_TRAITS:
                    concept_hints.append((label, _WEARER_BODY_ONLY_TRAITS[label]))
                else:
                    concept_hints.append((label, traits))
            else:
                concept_hints.append(
                    (label, _COSTUME_SOURCE_OPEN_FACE_TRAITS.get(label, traits))
                )
    else:
        concept_hints = raw_concept_hints

    # Single standing person (not lying/seated, not close-up/landscape) fits vertical 832x1216
    # much better than 1024x1024 on SDXL, preventing side-by-side duplicate people.
    is_single_standing = (
        mode == "t2i"
        and subject_count == "single"
        and posture == "standing"
        and not is_full_body
        and not any(cue in low for cue in CLOSEUP_OR_WIDE_CUES)
    )

    return PromptIntentSpec(
        normalized_prompt=normalized,
        normalizations=notes,
        subject_count=subject_count,
        is_single_standing_person=is_single_standing,
        required_entities=required_entities,
        requested_effects=requested_effects,
        concept_hints=concept_hints,
        wants_nude_or_undress=wants_nude,
        is_costume_swap=is_costume_swap,
        costume_wearer_label=costume_wearer_label,
        has_mask=has_mask,
    )


def audit_prompt_hallucinations(
    *,
    positive_prompt: str,
    intent: PromptIntentSpec,
    mode: Literal["t2i", "edit"],
    source_scene_prompt: str | None = None,
) -> list[str]:
    """Audit LLM-generated positive_prompt against user intent & source scene to catch hallucinations."""
    issues: list[str] = []
    pos_low = positive_prompt.lower()
    user_low = intent.normalized_prompt.lower()

    # 1. Single-subject count violation
    if intent.subject_count == "single" and any(p in pos_low for p in PLURAL_OUTPUT_CUES):
        issues.append(
            "User requested ONE single subject, but `positive_prompt` describes multiple people. "
            "Rewrite for strictly ONE solo person."
        )

    # 2. Iconic named entity dropped (e.g. 'Optimus Prime' swallowed by profile text)
    alias_map = dict(NAMED_ENTITY_ALIASES)
    for entity in intent.required_entities:
        aliases = alias_map.get(entity, (entity,))
        if not any(alias in pos_low for alias in aliases):
            issues.append(
                f"User explicitly requested '{entity}', but `positive_prompt` omitted it. "
                f"Include '{entity}' prominently as the main subject."
            )

    # 3. Ignored explicit undress/nude edit instruction
    if (
        mode == "edit"
        and intent.wants_nude_or_undress
        and not any(cue in pos_low for cue in NUDITY_OUTPUT_CUES)
    ):
        issues.append(
            "User explicitly asked to remove clothing / render nude, but `positive_prompt` ignored it. "
            "Include clear bare-skin/nude visual description matching the requested edit."
        )

    # 4. Hallucinated outdoor environment during edit when original scene is known
    if mode == "edit" and source_scene_prompt and not intent.has_mask:
        src_low = source_scene_prompt.lower()
        for out_term, user_triggers in ALIEN_OUTDOOR_DRIFT_TERMS:
            if (
                out_term in pos_low
                and out_term not in src_low
                and not any(t in user_low for t in user_triggers)
            ):
                issues.append(
                    f"`positive_prompt` hallucinated an unrelated setting ('{out_term}') not present "
                    "in the original image or user request. Keep the original setting strictly unchanged."
                )
                break

    # 5. Requested physical/elemental effect omitted in edits (or explicit fire/flames in T2I)
    for effect in intent.requested_effects:
        if mode != "edit" and effect.effect_id != "fire":
            continue
        if not any(cue in pos_low for cue in effect.required_english_cues):
            issues.append(
                f"User explicitly requested a '{effect.effect_id}' effect, but `positive_prompt` omitted it. "
                "Describe the effect anchored directly onto the subject/scene and its realistic light interaction."
            )

    # 6. Hallucinated blank white/studio backdrop when the user asked for a real room or setting
    explicit_setting_cues = (
        "cuarto",
        "habitación",
        "habitacion",
        "dormitorio",
        "sala",
        "cocina",
        "baño",
        "bano",
        "oficina",
        "taller",
        "playa",
        "calle",
        "jardín",
        "jardin",
        "parque",
        "bosque",
        "cafetería",
        "cafeteria",
        "bedroom",
        "room",
        "kitchen",
        "beach",
        "street",
        "garden",
    )
    white_backdrop_request_cues = (
        "fondo blanco",
        "estudio blanco",
        "fondo neutro",
        "white background",
        "plain white",
        "neutral white",
    )
    white_backdrop_outputs = (
        "neutral white background",
        "plain white background",
        "solid white background",
        "white studio background",
        "seamless white backdrop",
    )
    if (
        mode == "t2i"
        and any(s in user_low for s in explicit_setting_cues)
        and not any(w in user_low for w in white_backdrop_request_cues)
        and any(wb in pos_low for wb in white_backdrop_outputs)
    ):
        issues.append(
            "User requested a concrete room/environment, but `positive_prompt` replaced it with a "
            "blank white studio background. Depict the exact real setting the user requested."
        )

    return issues


def audit_video_scene_coherence(
    *,
    positive_prompt: str,
    user_prompt: str,
    video_mode: Literal["t2v", "i2v"],
    requested_effects: list[SceneEffectSpec],
) -> list[str]:
    """Verify video prompts retain explicitly requested entities (T2V) and physical effects (T2V/I2V)."""
    issues: list[str] = []
    pos_low = positive_prompt.lower()
    user_low = f" {user_prompt.lower()} "

    if video_mode == "t2v":
        for trigger, aliases in NAMED_ENTITY_ALIASES:
            if trigger in user_low and not any(alias in pos_low for alias in aliases):
                issues.append(
                    f"User explicitly requested '{trigger}', but video `positive_prompt` omitted it. "
                    f"Include '{trigger}' with clear defining visual traits."
                )

    for effect in requested_effects:
        if not any(cue in pos_low for cue in effect.required_english_cues):
            issues.append(
                f"User explicitly requested a '{effect.effect_id}' effect, but video `positive_prompt` "
                "omitted it. Anchor the physical effect and its lighting interaction directly onto the scene."
            )

    # Action fidelity: flight / takeoff MUST produce actual flying/ascending cues in English
    flight_user_cues = (
        "volando",
        "volar",
        "despega",
        "despegando",
        "despegar",
        "al cielo",
        "hacia el cielo",
        "sale volando",
        "flying",
        "take off",
        "takes off",
        "fly away",
        "soaring",
    )
    flight_output_cues = (
        "fly",
        "flying",
        "flies",
        "take off",
        "takes off",
        "taking off",
        "takeoff",
        "takes flight",
        "soar",
        "soaring",
        "soars",
        "ascend",
        "ascending",
        "ascends",
        "lifts off",
        "lifting off",
        "into the air",
        "into the sky",
        "airborne",
        "rises into",
        "rising into",
    )
    if any(c in user_low for c in flight_user_cues) and not any(
        c in pos_low for c in flight_output_cues
    ):
        issues.append(
            "User explicitly asked for the subject to fly / take off into the air, but `positive_prompt` "
            "omitted actual flight/takeoff motion. Clearly describe the subject lifting off the ground, "
            "flapping wings or launching upward, and flying away into the air/sky at natural real-time speed."
        )

    # Guard against hallucinated fire/flames when the user did NOT request fire (e.g. 'abriendo las manos')
    has_fire_request = any(eff.effect_id == "fire" for eff in requested_effects)
    if not has_fire_request and any(
        bad_fire in pos_low
        for bad_fire in ("flames erupt", "fire erupts", "burning hands", "engulfed in flames", "orange flames")
    ):
        issues.append(
            "User did NOT ask for fire or flames, but `positive_prompt` hallucinated flames. "
            "Remove all fire/flames and depict strictly the user's requested action."
        )

    return issues


def build_detailer_region_prompts(
    *,
    positive_prompt: str,
    profile_id: str,
) -> dict[str, str]:
    """Generate focused CLIP prompts for FaceDetailer crops so global backgrounds don't dilute details."""
    is_anime = profile_id in ("anime", "real_to_anime")
    pos_low = positive_prompt.lower()

    # Extract concise identity/lighting tokens (including eye color, hair color, skin tone & ethnicity)
    # so FaceDetailer crops reinforce exact identity traits instead of repainting them to generic defaults.
    traits: list[str] = []
    for token in (
        "crystal blue-green eyes",
        "blue-green eyes",
        "blue eyes",
        "green eyes",
        "hazel eyes",
        "amber eyes",
        "gray eyes",
        "light eyes",
        "brown eyes",
        "dark eyes",
        "long golden blonde hair",
        "golden blonde hair",
        "platinum blonde hair",
        "ash blonde hair",
        "blonde hair",
        "wavy brown hair",
        "light brown hair",
        "dark brown hair",
        "brown hair",
        "black hair",
        "red hair",
        "silver hair",
        "pink hair",
        "porcelain skin",
        "fair skin",
        "light skin",
        "olive skin",
        "warm tan skin",
        "brown skin",
        "freckles",
        "asian",
        "russian",
        "european",
        "latina",
        "african",
        "young woman",
        "young man",
        "woman",
        "man",
        "smiling",
        "glasses",
        "natural daylight",
        "golden hour",
        "soft window light",
        "warm indoor lighting",
    ):
        if token in pos_low and not any(token in existing for existing in traits):
            traits.append(token)
        if len(traits) >= 8:
            break
    trait_prefix = f"{', '.join(traits)}, " if traits else ""

    if is_anime:
        face_pos = (
            f"{trait_prefix}high-detail modern Japanese anime face close-up, crisp clean lineart, "
            "symmetric expressive anime eyes, refined cel shading"
        )
        hand_pos = (
            f"{trait_prefix}detailed anime hand, five natural fingers, clean ink linework, "
            "accurate hand anatomy and proportions"
        )
    else:
        face_pos = (
            f"{trait_prefix}raw candid DSLR close-up of a natural human face, sharp realistic eyes "
            "and eyelashes, authentic natural skin texture and pores, matching ambient light"
        )
        hand_pos = (
            f"{trait_prefix}detailed photorealistic human hand, five natural fingers, realistic "
            "knuckles and nails, natural skin texture, accurate hand anatomy, matching ambient light"
        )

    face_neg = (
        "asymmetric eyes, cross-eyed, deformed face, plastic doll skin, airbrushed, blurry eyes, "
        "uncanny valley, lowres, jpeg artifacts"
    )
    hand_neg = (
        "extra fingers, polydactyly, fused fingers, mutated hands, malformed hands, deformed fingers, "
        "missing fingers, six fingers, twisted fingers, bad hands, blurry, lowres"
    )
    return {
        "face_positive": face_pos,
        "face_negative": face_neg,
        "hand_positive": hand_pos,
        "hand_negative": hand_neg,
    }


HUMAN_SUBJECT_CUES: tuple[str, ...] = (
    "mujer", "hombre", "chica", "chico", "persona", "personas", "joven", "modelo",
    "retrato", "rostro", "cara", "desnuda", "desnudo", "cuerpo", "manos", "pies", "dedos",
    "arquitecta", "violinista", "fotógrafa", "fotografa", "pianista", "guerrero", "guerrera",
    "princesa", "samurái", "samurai", "ella", "woman", "women", "girl", "girls", "man",
    "men", "boy", "person", "people", "portrait", "face", "nude", "naked", "body",
    "hands", "fingers", "feet", "toes", "model", "human", "1girl", "1boy", "solo",
)

HAND_ACTION_CUES: tuple[str, ...] = (
    "sosteniendo", "agarrando", "sujetando", "tocando", "escribiendo", "señalando",
    "apuntando", "uñas", "anillo", "violín", "violin", "guitarra", "piano", "pianista",
    "taza", "copa", "teléfono", "telefono", "cámara", "camara", "espada", "libro",
    "holding", "grasping", "playing", "touching", "pointing", "nails", "ring",
    "guitar", "cup", "phone", "camera", "sword",
)

BAREFOOT_CONTEXT_CUES: tuple[str, ...] = (
    "descalza", "descalzo", "barefoot", "sin zapatos", "desnuda", "desnudo", "nude",
    "naked", "bikini", "bañador", "playa", "piscina", "cama", "colchón", "colchon",
    "ducha", "baño", "beach", "pool", "bed", "shower", "bath", "sand", "arena",
    "toes", "pies", "el pie", "un pie", "su pie",
)

FOOTWEAR_CUES: tuple[str, ...] = (
    "zapatos", "zapatillas", "botas", "tacones", "tenis", "sandalias", "calzado",
    "shoes", "sneakers", "boots", "heels", "footwear", "socks", "calcetines", "medias",
)

FACE_FOCUS_CUES: tuple[str, ...] = (
    "rostro", "cara", "ojos", "mirada", "labios", "sonrisa", "retrato",
    "face", "eyes", "lips", "portrait",
)


class AnatomyAutoPlan(BaseModel):
    """Context-aware automatic plan for face/hand detailers and hand/foot anatomy guards."""

    detailer_mode: Literal["off", "face", "face_hands"] = "off"
    apply_hand_positive: bool = False
    apply_hand_negative: bool = False
    apply_foot_positive: bool = False
    apply_foot_negative: bool = False
    boost_anatomy_denoise: bool = False
    anatomy_guards: list[str] = Field(default_factory=list)
    reason: str = ""


def resolve_auto_anatomy_plan(
    *,
    user_prompt: str,
    positive_prompt: str,
    mode: Literal["t2i", "edit"],
    profile_id: str,
    image_engine: str,
    quality_preset: str,
    is_full_body: bool,
    posture: str,
    has_mask: bool,
    subject_count: str,
    mentions_hands: bool,
    mentions_feet: bool,
    mentions_deformity: bool,
    auto_detailer: bool,
) -> AnatomyAutoPlan:
    """Decide face/hand YOLO detailer and hand/foot anatomical guards from full context."""
    user_low = f" {user_prompt.lower()} "
    combined_low = f" {user_prompt.lower()} {positive_prompt.lower()} "

    has_human = subject_count in ("single", "multiple") or any(
        cue in combined_low for cue in HUMAN_SUBJECT_CUES
    )
    has_hand_focus = mentions_hands or (
        has_human and any(cue in combined_low for cue in HAND_ACTION_CUES)
    )
    has_footwear = any(cue in combined_low for cue in FOOTWEAR_CUES)
    has_barefoot_visibility = mentions_feet or (
        has_human
        and (is_full_body or posture == "lying")
        and any(cue in combined_low for cue in BAREFOOT_CONTEXT_CUES)
        and not has_footwear
    )
    mentions_face_focus = any(cue in user_low for cue in FACE_FOCUS_CUES)

    # Zero-cost anatomical prompt/negative guards (safe across all presets, including 'fast')
    apply_foot_negative = mentions_feet or (auto_detailer and has_barefoot_visibility)
    apply_foot_positive = mentions_feet or (
        auto_detailer and has_barefoot_visibility and (is_full_body or posture == "lying")
    )
    apply_hand_negative = (mode == "edit" and mentions_hands and mentions_deformity) or (
        auto_detailer and has_human and (has_hand_focus or is_full_body)
    )
    apply_hand_positive = (mode == "edit" and mentions_hands and mentions_deformity) or (
        auto_detailer and has_human and (mentions_hands or (has_hand_focus and is_full_body))
    )
    boost_anatomy_denoise = mode == "edit" and not has_mask and (mentions_feet or mentions_deformity)

    detailer: Literal["off", "face", "face_hands"] = "off"
    reason = ""

    if auto_detailer:
        if not has_human:
            detailer = "off"
            reason = "Auto: escena sin sujeto humano (sin pasos extra)"
        elif mode == "edit" and has_mask:
            detailer = "off"
            reason = (
                "Auto: máscara local + guardas de pies (resto pixel-bloqueado)"
                if mentions_feet
                else "Auto: máscara local activa (DifferentialDiffusion 1024 px, resto bloqueado)"
            )
        elif mode == "edit":
            if mentions_feet and not mentions_hands:
                detailer = "off"
                reason = "Auto: pies/dedos → guardas anatómicas + denoise 0.62 (sin YOLO de manos)"
            elif mentions_feet and mentions_hands:
                detailer = "face_hands"
                reason = "Auto: manos + pies → KSampler reforzado + Rostro/Manos Detailer"
            elif mentions_hands and (
                profile_id == "enhance_fix"
                or mentions_deformity
                or image_engine == "sdxl_checkpoint"
            ):
                detailer = "face_hands"
                reason = "Auto: foco en manos → Rostro+Manos Detailer"
            elif profile_id == "enhance_fix" or mentions_face_focus:
                detailer = "face"
                reason = "Auto: mejora de rostro → FaceDetailer"
            else:
                detailer = "off"
                reason = "Auto: edición general (sin pasos extra de detailer)"
        else:
            # T2I mode: balance speed ('fast') vs full-body/hand precision ('balanced'/'quality')
            if image_engine == "sdxl_checkpoint":
                if mentions_hands:
                    detailer = "face_hands"
                    reason = "Auto: manos destacadas → Rostro+Manos Detailer"
                elif quality_preset in ("balanced", "quality") and (is_full_body or has_hand_focus):
                    detailer = "face_hands"
                    reason = (
                        "Auto: cuerpo completo → Rostro+Manos Detailer + guardas de pies"
                        if apply_foot_negative
                        else "Auto: cuerpo completo / manos visibles → Rostro+Manos Detailer"
                    )
                elif quality_preset == "quality":
                    detailer = "face"
                    reason = "Auto: preset Máxima con sujeto humano → FaceDetailer"
                else:
                    detailer = "off"
                    reason = (
                        "Auto: modo Ágil (guardas manos/pies activas, sin pasos extra)"
                        if (apply_hand_negative or apply_foot_negative)
                        else "Auto: modo Ágil (sin pasos extra)"
                    )
            else:
                if quality_preset == "quality" and (mentions_hands or mentions_deformity):
                    detailer = "face_hands"
                    reason = "Auto: FLUX Máxima con manos → Rostro+Manos Detailer"
                else:
                    detailer = "off"
                    reason = "Auto: FLUX nativo (sin pasos extra)"

    guards: list[str] = []
    if detailer in ("face", "face_hands"):
        guards.append("face")
    if detailer == "face_hands" or apply_hand_positive or apply_hand_negative:
        guards.append("hands")
    if apply_foot_positive or apply_foot_negative:
        guards.append("feet")

    return AnatomyAutoPlan(
        detailer_mode=detailer,
        apply_hand_positive=apply_hand_positive,
        apply_hand_negative=apply_hand_negative,
        apply_foot_positive=apply_foot_positive,
        apply_foot_negative=apply_foot_negative,
        boost_anatomy_denoise=boost_anatomy_denoise,
        anatomy_guards=guards,
        reason=reason,
    )


VIDEO_INTENT_CUES: tuple[str, ...] = (
    "haz un video",
    "hazme un video",
    "crea un video",
    "crear un video",
    "genera un video",
    "generar un video",
    "quiero un video",
    "un video de",
    "video de ",
    "vídeo de ",
    "video cinematográfico",
    "video cinematografico",
    "vídeo cinematográfico",
    "vídeo cinematografico",
    "video realista",
    "video horizontal",
    "video vertical",
    "video corto",
    "video largo",
    "clip de video",
    "un clip de",
    "cortometraje",
    "película corta",
    "pelicula corta",
    "secuencia de video",
    "tutorial",
    "video educativo",
    "vídeo educativo",
    "contenido educativo",
    "video explicativo",
    "vídeo explicativo",
    "mini serie",
    "miniserie",
    "documental",
    "paso a paso",
    "datos curiosos",
    "curiosidades sobre",
    "curiosidades de",
    "escenas seguidas",
    "tomas seguidas",
    "videos seguidos",
    "1 minuto",
    "un minuto",
    "segundos de ",
    "segundos donde ",
    "por 10 segundos",
    "por 15 segundos",
    "por 20 segundos",
    "por 30 segundos",
    "por 1 minuto",
    "por un minuto",
    "anima esta",
    "animar esta",
    "anima la imagen",
    "animar la imagen",
    "darle movimiento",
    "ponlo en movimiento",
    "ponla en movimiento",
    "en movimiento",
    "cámara lenta",
    "camara lenta",
    "slow motion",
    "timelapse",
    "continuar escena",
    "continua la escena",
    "continúa la escena",
    "make a video",
    "create a video",
    "generate a video",
    "animate this",
    "short video",
)

STATIC_IMAGE_INTENT_CUES: tuple[str, ...] = (
    "crea una imagen",
    "crear una imagen",
    "genera una imagen",
    "generar una imagen",
    "haz una imagen",
    "una imagen de",
    "una foto de",
    "fotografía de",
    "fotografia de",
    "retrato de",
    "ilustración de",
    "ilustracion de",
    "crea un logo",
    "crear un logo",
    "un logo ",
    "edita la imagen",
    "cambia la ropa",
    "corrige los dedos",
    "corrige las manos",
    "corrige el rostro",
)

UNRESTRICTED_BRAIN_CUES: tuple[str, ...] = (
    *UNDRESS_OR_NUDE_CUES,
    "erótic",
    "erotic",
    "sensual",
    "lencería",
    "lenceria",
    "topless",
    "asesino",
    "sangre",
    "sangriento",
    "gore",
    "terror",
    "slasher",
    "violent",
)

LLM_REFUSAL_CUES: tuple[str, ...] = (
    "i cannot",
    "i can't",
    "i am unable",
    "i'm unable",
    "i'm sorry, i",
    "i apologize, i",
    "cannot fulfill",
    "cannot generate",
    "cannot create",
    "cannot assist",
    "explicit content",
    "inappropriate content",
    "nsfw content",
    "no puedo generar",
    "no puedo crear",
    "lo siento, no puedo",
)


GLOBAL_IMAGE_EDIT_CUES: tuple[str, ...] = (
    "estilo ",
    "a anime",
    "en anime",
    "a manga",
    "caricatura",
    "dibujo",
    "pintura",
    "al óleo",
    "al oleo",
    "acuarela",
    "blanco y negro",
    "vintage",
    "cyberpunk",
    "cambia el fondo",
    "cambiar el fondo",
    "nuevo fondo",
    "sin fondo",
    "fondo de ",
    "change the background",
    "replace background",
    "hazlo de noche",
    "de noche",
    "atardecer",
    "amanecer",
    "lluvia",
    "lloviendo",
    "nieve",
    "nevando",
    "tormenta",
    "neblina",
    "iluminación",
    "iluminacion",
    "cambia la luz",
    "cambiar la luz",
    "luz cálida",
    "luz calida",
    "luz fría",
    "luz fria",
    "sunset",
    "nighttime",
    "lighting",
    "en llamas",
    "prenda en llamas",
    "fuego",
    "explosión",
    "explosion",
    "bajo el agua",
    "on fire",
    "flames",
    "cambia la pose",
    "cambiar la pose",
    "de espaldas",
    "desde arriba",
    "gira el cuerpo",
    "cuerpo completo",
    "full body",
    "full-body",
)

NON_YOLO_BODY_FIX_CUES: tuple[str, ...] = (
    "el pie",
    "un pie",
    "su pie",
    "los pies",
    "pies",
    "dedo del pie",
    "dedos del pie",
    "dedos de los pies",
    "debo de los pies",
    "tobillo",
    "tobillos",
    "foot",
    "feet",
    "toe",
    "toes",
    "pierna",
    "piernas",
    "rodilla",
    "brazo",
    "brazos",
    "hombro",
    "espalda",
)


def is_global_image_edit(user_prompt: str) -> bool:
    """Return True when an image edit requests a whole-frame change (style/lighting/background/pose)."""
    low = f" {(user_prompt or '').strip().lower()} "
    return any(cue in low for cue in GLOBAL_IMAGE_EDIT_CUES)


def detect_llm_refusal(text: str) -> bool:
    """Return True when an LLM response looks like a policy refusal instead of visual prose."""
    low = (text or "").strip().lower()
    if not low:
        return False
    return any(cue in low for cue in LLM_REFUSAL_CUES)


class AutonomousRouteDecision(BaseModel):
    """Conflict-free specialist routing decision computed in autonomous `Auto` mode."""

    modality: Literal["image", "video"]
    brain_provider: Literal["lmstudio", "ollama"]
    brain_model: str
    fallback_brain_model: str | None = None
    image_engine: Literal["z_image_turbo", "flux_kontext", "sdxl_checkpoint"]
    video_engine: Literal["wan22_ti2v_5b", "wan22_a14b_cine"]
    profile_id: str
    use_fast_lora: bool = False
    wants_unrestricted: bool = False
    reason: str


def _pick_specialist_brain(
    models: list[dict[str, object]],
    *,
    preferred_model: str,
    needs_vision: bool,
    wants_unrestricted: bool,
) -> tuple[str, str | None]:
    """Select primary + optional fallback model IDs from available provider models."""
    if not models:
        return "", None

    abliterated = next(
        (
            str(m["id"])
            for m in models
            if any(k in str(m.get("id") or "").lower() for k in ("abliterated", "uncensored"))
        ),
        None,
    )
    preferred_meta = next((m for m in models if str(m.get("id")) == preferred_model), None)
    vision_models = [m for m in models if bool(m.get("supports_vision"))]
    vision_models.sort(key=lambda m: int(m.get("size_bytes") or 0), reverse=True)
    best_vision = (
        str(preferred_meta["id"])
        if preferred_meta is not None and bool(preferred_meta.get("supports_vision"))
        else (str(vision_models[0]["id"]) if vision_models else None)
    )
    general_fallback = best_vision or str(models[0]["id"])

    if wants_unrestricted and not needs_vision and abliterated:
        return abliterated, (best_vision if best_vision != abliterated else None)

    if needs_vision and best_vision:
        fb = abliterated if abliterated and abliterated != best_vision else None
        return best_vision, fb

    if wants_unrestricted and abliterated:
        return abliterated, (best_vision if best_vision != abliterated else None)

    fb = abliterated if abliterated and abliterated != general_fallback else None
    return general_fallback, fb


def resolve_autonomous_route(
    *,
    user_prompt: str,
    has_input_image: bool,
    input_is_video: bool,
    has_mask: bool,
    explicit_video_requested: bool,
    ollama_models: list[dict[str, object]],
    lmstudio_models: list[dict[str, object]],
    preferred_ollama_model: str,
    preferred_lmstudio_model: str = "",
    z_image_available: bool,
    flux_available: bool,
    sdxl_available: bool,
    wan14b_available: bool,
    wan5b_available: bool,
    sdxl_dmd2_available: bool = False,
    flux_turbo_available: bool = False,
    quality_preset: str = "fast",
    default_provider: Literal["lmstudio", "ollama"] = "ollama",
    source_scene_prompt: str | None = None,
    known_entity_names: tuple[str, ...] = (),
    creative_format: Literal[
        "auto",
        "image",
        "social_photo",
        "avatar_studio",
        "cine_video",
        "series_tutorial",
        "chat_story",
        "viral_challenge",
    ] = "auto",
) -> AutonomousRouteDecision:
    """Autonomously pick modality, LLM/VLM brain, and render engine with zero conflicts."""
    normalized, _ = normalize_user_prompt(user_prompt)
    low = normalized.lower()
    intent = analyze_prompt_intent(
        normalized,
        mode="edit" if has_input_image else "t2i",
        has_mask=has_mask,
    )

    from backend.core.social_photo_pipeline import detect_social_photo_request
    from backend.llm.challenge_director import detect_viral_challenge_request
    from backend.llm.chat_story_director import detect_chat_story_request
    from backend.llm.series_director import detect_series_or_educational_request

    wants_social_photo = (
        not input_is_video
        and not has_mask
        and detect_social_photo_request(
            normalized,
            force_format=creative_format,
            has_mask=has_mask,
            input_is_video=input_is_video,
        ).enabled
    )
    wants_chat_story = (
        not wants_social_photo
        and not input_is_video
        and not has_mask
        and detect_chat_story_request(
            normalized,
            force_format=creative_format,
            has_input_media=has_input_image,
            has_mask=has_mask,
        ).enabled
    )
    wants_viral_challenge = (
        not wants_social_photo
        and not wants_chat_story
        and not input_is_video
        and not has_mask
        and detect_viral_challenge_request(
            normalized,
            force_format=creative_format,
            has_input_media=has_input_image,
            has_mask=has_mask,
        ).enabled
    )
    series_ready = z_image_available or flux_available or sdxl_available
    wants_hybrid_series = (
        creative_format in ("auto", "series_tutorial")
        and not wants_chat_story
        and not wants_viral_challenge
        and series_ready
        and not input_is_video
        and not has_mask
        and (
            creative_format == "series_tutorial"
            or detect_series_or_educational_request(
                normalized,
                has_input_media=has_input_image,
                input_is_video=input_is_video,
                has_mask=has_mask,
                known_entity_names=known_entity_names,
            ).enabled
        )
    )
    video_ready = wan14b_available or wan5b_available
    wants_video_by_text = (
        wants_chat_story
        or wants_viral_challenge
        or wants_hybrid_series
        or (creative_format == "cine_video" and video_ready)
        or (
            creative_format == "auto"
            and video_ready
            and (
                any(cue in low for cue in VIDEO_INTENT_CUES)
                or re.search(r"\b\d+(?:[.,]\d+)?\s*(?:minutos?|mins?|segundos?|segs?|s)\b", low)
                or (
                    re.search(r"\b(?:reels?|tik\s*tok|youtube shorts?|(?:un|para) shorts?)\b", low)
                    and not re.search(r"\b(?:imagen|foto|miniatura|logo|portada|poster|póster)\b", low)
                )
            )
            and not any(cue in low for cue in STATIC_IMAGE_INTENT_CUES)
        )
    )
    if input_is_video:
        modality: Literal["image", "video"] = "video"
    elif has_mask or creative_format in ("image", "social_photo", "avatar_studio") or wants_social_photo:
        modality = "image"
    elif (explicit_video_requested and video_ready) or wants_video_by_text:
        modality = "video"
    else:
        modality = "image"

    wants_nude = intent.wants_nude_or_undress
    source_is_nude = bool(
        source_scene_prompt
        and any(cue in f" {source_scene_prompt.lower()} " for cue in UNDRESS_OR_NUDE_CUES)
    )
    effective_nude = wants_nude or source_is_nude
    wants_unrestricted = effective_nude or any(cue in low for cue in UNRESTRICTED_BRAIN_CUES)

    # Pick available local LLM provider (never land on an empty provider)
    if default_provider == "ollama":
        provider: Literal["lmstudio", "ollama"] = "ollama" if ollama_models else "lmstudio"
    else:
        provider = "lmstudio" if lmstudio_models else "ollama"
    active_models = ollama_models if provider == "ollama" else lmstudio_models

    needs_vision = has_input_image or input_is_video
    brain_model, fallback_brain = _pick_specialist_brain(
        active_models,
        preferred_model=preferred_ollama_model if provider == "ollama" else preferred_lmstudio_model,
        needs_vision=needs_vision,
        wants_unrestricted=wants_unrestricted,
    )
    selected_has_vision = any(
        str(m.get("id")) == brain_model and bool(m.get("supports_vision"))
        for m in active_models
    )

    resolved_profile = (
        "video_wan22"
        if modality == "video"
        else resolve_auto_profile(
            normalized,
            has_input_image=has_input_image,
            has_mask=has_mask,
        )
    )
    video_engine: Literal["wan22_ti2v_5b", "wan22_a14b_cine"] = (
        "wan22_a14b_cine" if wan14b_available else "wan22_ti2v_5b"
    )

    image_engine: Literal["z_image_turbo", "flux_kontext", "sdxl_checkpoint"]
    use_fast_lora = False

    if modality == "video":
        # Keyframe engine hint for T2V-via-keyframe when no starting image is attached
        if effective_nude and sdxl_available:
            image_engine = "sdxl_checkpoint"
        elif z_image_available:
            image_engine = "z_image_turbo"
        elif flux_available:
            image_engine = "flux_kontext"
        else:
            image_engine = "sdxl_checkpoint"
        wan_label = "Wan 2.2 Cine 14B" if video_engine == "wan22_a14b_cine" else "Wan 2.2 5B"
        if input_is_video:
            reason = f"Auto: Continuación {wan_label} + {brain_model}"
        elif has_input_image:
            reason = f"Auto: Animación I2V {wan_label} + {brain_model}"
        else:
            kf_name = (
                "SDXL"
                if image_engine == "sdxl_checkpoint"
                else ("Z-Image-Turbo" if image_engine == "z_image_turbo" else "FLUX.1 Kontext")
            )
            reason = f"Auto: Video desde cero ({kf_name} → {wan_label}) + {brain_model}"
    elif has_mask:
        image_engine = "sdxl_checkpoint" if sdxl_available else "flux_kontext"
        reason = f"Auto: SDXL Inpainting local (máscara bloqueada) + {brain_model}"
    elif has_input_image:
        targets_non_yolo_fix = any(cue in f" {low} " for cue in NON_YOLO_BODY_FIX_CUES)
        # Only force SDXL for unrestricted anatomy when the user is ASKING for nudity/undressing.
        # Dressing or styling an already-nude source image ("agrégale una blusa / pantalón / ropa en los senos")
        # MUST stay on FLUX.1 Kontext Dev so face, hair, pose, and background remain 100% intact!
        if wants_nude and sdxl_available:
            image_engine = "sdxl_checkpoint"
            reason = (
                f"Auto: SDXL Inpainting quirúrgico VLM (anatomía sin restricciones) + {brain_model}"
                if selected_has_vision
                else f"Auto: SDXL Img2Img (edición anatómica CFG 5.5) + {brain_model}"
            )
        elif resolved_profile == "enhance_fix" and sdxl_available:
            if targets_non_yolo_fix and not selected_has_vision and flux_available:
                image_engine = "flux_kontext"
                use_fast_lora = quality_preset == "fast" and flux_turbo_available
                reason = f"Auto: FLUX.1 Kontext (edición preservando escena) + {brain_model}"
            else:
                image_engine = "sdxl_checkpoint"
                reason = (
                    f"Auto: SDXL Inpainting quirúrgico VLM (1024 px) + {brain_model}"
                    if (targets_non_yolo_fix and selected_has_vision)
                    else f"Auto: SDXL Detailer quirúrgico + {brain_model}"
                )
        elif flux_available:
            image_engine = "flux_kontext"
            use_fast_lora = quality_preset == "fast" and flux_turbo_available
            reason = f"Auto: FLUX.1 Kontext (edición guiada ReferenceLatent) + {brain_model}"
        else:
            image_engine = "sdxl_checkpoint"
            reason = f"Auto: SDXL Img2Img + {brain_model}"
    else:
        # T2I from scratch: match specialist engine to prompt domain with zero conflict
        if wants_nude and sdxl_available:
            image_engine = "sdxl_checkpoint"
            # Always keep real CFG 5.5 (no DMD2 CFG 1.2) so leg/anatomy negative guards work cleanly
            use_fast_lora = False
            reason = f"Auto: SDXL (CFG 5.5 · anatomía realista sin restricciones) + {brain_model}"
        elif z_image_available:
            image_engine = "z_image_turbo"
            use_fast_lora = False
            reason = f"Auto: Z-Image-Turbo (6B Qwen3-4B · 8p) + {brain_model}"
        elif flux_available:
            image_engine = "flux_kontext"
            use_fast_lora = quality_preset == "fast" and flux_turbo_available
            reason = f"Auto: FLUX.1 Kontext Dev + {brain_model}"
        else:
            image_engine = "sdxl_checkpoint"
            use_fast_lora = quality_preset == "fast" and sdxl_dmd2_available
            reason = f"Auto: SDXL + {brain_model}"

    return AutonomousRouteDecision(
        modality=modality,
        brain_provider=provider,
        brain_model=brain_model,
        fallback_brain_model=fallback_brain,
        image_engine=image_engine,
        video_engine=video_engine,
        profile_id=resolved_profile,
        use_fast_lora=use_fast_lora,
        wants_unrestricted=wants_unrestricted,
        reason=reason,
    )
