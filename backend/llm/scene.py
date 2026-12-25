"""Compact visual constraints for single and multi-shot videos."""

import re
from pathlib import Path

from PIL import Image, ImageDraw, ImageFilter

from backend.llm.prompt_translator import visual_directions

_HOURS = {
    "night": (r"noche|nocturn[ao]s?|medianoche|madrugada|night(?:time)?|midnight",
              ("Night, deep navy sky, unlit upper facade, cool dark street shadows. "
               "Warm lamps cast small pools of light, soft rim light on faces")),
    "day": (r"de d[ií]a|pleno d[ií]a|diurn[ao]s?|mediod[ií]a|por la ma[ñn]ana|daytime|daylight|noon", "Daytime, natural daylight"),
    "dawn": (r"amanecer|alba|dawn|sunrise", "Dawn, first morning light"),
    "dusk": (r"atardecer|anochecer|ocaso|dusk|sunset", "Dusk, fading sunset light"),
}
_PLACES = {
    "hotel": "hotel", "hospital": "hospital", "estación": "station", "aeropuerto": "airport",
    "playa": "beach", "bosque": "forest", "montaña": "mountain", "parque": "park",
    "restaurante": "restaurant", "cafetería": "cafe", "oficina": "office", "museo": "museum",
    "puerto": "harbor", "iglesia": "church", "plaza": "town square", "puente": "bridge",
    "callejón": "alley", "calle": "street", "carretera": "road", "desierto": "desert",
    "cocina": "kitchen", "biblioteca": "library", "laboratorio": "laboratory",
}

# Concrete cues stay visible in a two-shot even when signage is illegible.
_LANDMARKS = {
    "hotel": "a covered hotel drop-off, glass lobby doors, brass luggage trolley by reception",
    "hospital": "a covered ambulance bay and glass emergency doors",
    "airport": "a terminal canopy and a row of airport baggage trolleys",
    "restaurant": "a dining room with set tables visible through the windows",
    "cafe": "a coffee counter and cafe tables in the window",
    "museum": "a public portico and exhibition banners",
}


def rain_intensity(prompt: str, contact: str, previous: int = 0) -> int:
    if not contact:
        return 0
    if contact.startswith("Fine drizzle"):
        return 1
    text = visual_directions(prompt)
    if re.search(r"\b(?:aguacero|diluvio|lluvia (?:muy )?(?:intensa|fuerte|torrencial)|heavy rain)\b", text, re.IGNORECASE):
        return 3
    return previous if previous in (1, 2, 3) else 2


def scene_request(prompt: str, previous: dict | None = None, location_hint: str = "") -> dict:
    text = visual_directions(prompt).lower()
    prior = previous or {}
    scene = {}
    positive = re.sub(r"\b(?:no|sin|not|without) (?:es |sea |de |por la |at )*(?:noche|d[ií]a|night|daylight)\b", "", text)
    hours = [k for k, (pattern, _) in _HOURS.items() if re.search(rf"\b(?:{pattern})\b", positive)]
    if not hours:
        for hour in re.findall(r"\b(?:a las?|at)\s+([01]?\d|2[0-3]):[0-5]\d\b", positive):
            if int(hour) >= 21 or int(hour) < 5:
                hours.append("night")
            elif 9 <= int(hour) <= 16:
                hours.append("day")
    if not re.search(r"\b(?:time[ -]?lapse|amanece|anochece|cambia de hora|day to night|night to day|"
                     r"del? d[ií]a a (?:la )?noche|de (?:la )?noche al? (?:el )?d[ií]a)\b", text):
        if len(hours) == 1:
            scene["time"] = hours[0]
        elif not hours and positive == text and prior.get("time") in _HOURS:
            scene["time"] = prior["time"]
    if re.search(r"\b(?:entran? (?:en|al)|salen? (?:del?|al)|otra escena|cambia de (?:lugar|escenario)|"
                 r"corte a|cut to|moves? inside|enters?|leaves?)\b", text):
        return scene
    for name, label in _PLACES.items():
        match = re.search(rf"\b(?:{name}|{label})\b", text)
        if not match:
            continue
        before = text[max(0, match.start()-64):match.start()]
        if re.search(r"\b(?:viejo|vieja|antigu[oa]|old)\s+$", before):
            label = "old " + label
        if re.search(r"\b(?:frente (?:a|al)|afuera del?|a las puertas del?|exterior del?|outside|in front of|fachada del?|entrada del?|puertas? (?:iluminadas? )?del?)\b[^.,]{0,24}$", before):
            scene["place"] = ("street facing " if re.search(r"\b(?:calle|street)\b", before) else "outside ") + label + " entrance"
        elif re.search(r"\b(?:dentro del?|interior del?|inside)\b[^.,]{0,22}$", before):
            scene["place"] = "inside " + label
        elif re.search(r"\b(?:en|sobre|junto a|al|at|in|on|the|un|una|el|la)\b[^.,]{0,18}$", before) or not before.strip():
            scene["place"] = label
        else:
            continue
        break
    if location_hint:
        scene.setdefault("place", location_hint)
    if "place" not in scene and prior.get("place") and not re.search(r"\b(?:ahora en|traslado|nuevo lugar)\b", text):
        scene["place"] = prior["place"]
    return scene


def hotel_exit_turn(prompt: str, scene: dict) -> bool:
    """Only an explicit shared closing action outside the hotel, never spoken words."""
    text = visual_directions(prompt).lower()
    if "hotel" not in scene.get("place", "") or scene["place"].startswith("inside"):
        return False
    for clause in re.split(r"[.!?\n;]", text):
        if (re.search(r"\b(?:al terminar|al final(?:izar)?|[úu]ltima toma|finalmente|at the end|finally)\b", clause)
                and re.search(r"\b(?:amb[oa]s|los dos|las dos|los personajes|both|they|giran|voltean|miran)\b", clause)
                and re.search(r"\b(?:gir\w*|volte\w*|miran|vuelven|turn\w*|look\w*)\b.{0,48}"
                              r"\b(?:puertas?|entrada|doors?|entrance)\b", clause)
                and not re.search(r"\b(?:no|sin girar|never|don't|not|solo los ojos|only their eyes|"
                                  r"puerta del (?:coche|auto|carro|taxi)|car door)\b", clause)):
            return True
    return False


def direct_hotel_turn(plan, scene: dict, rain: str, *, repair: bool = False, rear: bool = False) -> None:
    """Replace conflicting frontal dialogue directions, keeping the final I2V frame as anchor."""
    action = ("Both actors pivot away from the camera toward the glass hotel doors behind them. "
              "Left turns right, right turns left. Heads lead, shoulders and torsos follow. "
              "End with both backs to camera facing the entrance. ")
    if repair:
        action = ("Immediately turn BOTH people fully around in place. Show the backs of both heads "
                  "and coats facing the hotel doors by mid-shot. Hold that rear view to the end. ")
    if rear:
        action = ("Continuous rear shot. Both people already face the glass hotel doors. "
                  "Keep both backs to camera throughout. "
                  + ("They take one slow step straight toward the entrance together. " if repair
                     else "They remain in place, shoulders rising subtly with each breath. "))
        plan.negative_prompt += ", turning around, head rotation, visible faces, reverse angle"
    plan.edit_instruction = action
    plan.positive_prompt = action + anchor(
        "Locked camera. Keep the doorway visible between them. Stay an arm apart on the same sides. "
        + ("Keep both wet coats and hairstyles unchanged. " if rear else
           "Relaxed closed lips, natural breathing. Preserve each person's features, hair and wardrobe. ") + rain,
        scene,
    )
    plan.negative_prompt += ", looking back at viewer, frontal ending, talking, camera orbit, identity swap"


def place_details(place: str) -> str:
    for key, cue in _LANDMARKS.items():
        if place.endswith(key + " entrance"):
            return cue
    return ""


def anchor(text: str, scene: dict) -> str:
    if not scene:
        return text
    time = scene.get("time")
    place = scene.get("place")
    cues = []
    if time:
        indoor = str(place).startswith("inside ")
        cues.append("Night, practical lights" if indoor and time == "night" else _HOURS[time][1])
    if place:
        cues.append("Setting visible: " + place)
        details = place_details(place)
        if details:
            cues.append("Visible behind the subjects: " + details)
    prefix = ". ".join(cues) + ". "
    text = text.replace(prefix, "")
    if time == "night":
        text = re.sub(r"\b(?:broad daylight|daylight|daytime|sunlight|sunny sky|midday|morning light|"
                      r"high[- ]key lighting|bright ambient light|even studio lighting|golden hour)\b",
                      "night lighting", text, flags=re.IGNORECASE)
    elif time == "day":
        text = re.sub(r"\b(?:nighttime|midnight|moonlight|at night)\b", "daylight", text, flags=re.IGNORECASE)
    return prefix + text


def guide_plan(plan, scene: dict) -> None:
    if not scene:
        return
    plan.positive_prompt = anchor(plan.positive_prompt, scene)
    if plan.edit_instruction:
        plan.edit_instruction = anchor(plan.edit_instruction, scene)
    avoid = {"night": "daylight, bright sky, sunlight", "day": "midnight, moonlight"}.get(scene.get("time"))
    if avoid and avoid not in plan.negative_prompt:
        plan.negative_prompt += ", " + avoid


def scene_issues(check: dict) -> list[str]:
    labels = {"time": "hora", "place": "escenario"}
    return [label for key, label in labels.items() if check.get(key) == "mismatch"]


def unconfirmed_scene(check: dict) -> list[str]:
    return [name for key, name in (("time", "hora"), ("place", "escenario"))
            if check.get(key) in ("unknown", "unavailable")]


def setting_warning(check: dict) -> str:
    if check.get("continuity") == "changed":
        return "posible cambio de escenario durante el video"
    if scene_issues(check):
        return "diferencia de " + " y ".join(scene_issues(check)) + " en el video"
    if unconfirmed_scene(check) or check.get("continuity") == "unknown":
        return "escenario o iluminación sin confirmar en el video"
    return ""


def night_exterior(scene: dict) -> bool:
    return (scene.get("time") == "night"
            and scene.get("place", "").startswith(("outside ", "street facing ")))


def night_candidate(source: Path, dest: Path, boxes: list, *, confirmed: bool = False) -> bool:
    """Cool exterior midtones once on the keyframe. Preserve lamps and local facial contrast."""
    with Image.open(source) as src:
        image = src.convert("RGB")
    light = image.convert("L")
    hist = light.histogram()
    if sum(hist[72:]) < .18 * sum(hist):
        return False
    # Already confirmed as night: only address broad pools of bright ambient light.
    if confirmed and sum(hist[110:]) < .25 * sum(hist):
        return False
    mask = light.point([round(255 * max(0., min(1., (245-i)/50))) for i in range(256)])
    if boxes:
        faces = Image.new("L", image.size)
        draw = ImageDraw.Draw(faces)
        for left, top, right, bottom in boxes:
            margin = (right-left)*.35
            draw.ellipse((left-margin, top-margin, right+margin, bottom+margin), fill=225)
        mask = Image.composite(Image.new("L", image.size), mask,
                               faces.filter(ImageFilter.GaussianBlur(min(image.size)*.045)))
    lut = [round(255 * gain * (i/255)**gamma) for gain, gamma in
           ((.58, 1.20), (.68, 1.10), (.91, .98)) for i in range(256)]
    Image.composite(image.point(lut), image, mask).save(dest)
    return True


def scene_retry(scene: dict, check: dict) -> str:
    cues = []
    if check.get("place") in ("unknown", "mismatch") and scene.get("place"):
        details = place_details(scene["place"]) or scene["place"]
        cues.append(f"Leave a clear sightline to {details}. Keep these location details in focus inside "
                    "the central frame, clear of the actors' heads.")
    if check.get("time") in ("unknown", "mismatch") and scene.get("time") in _HOURS:
        cues.append("Black sky, deep shadows, faces lit by local lamps only."
                    if scene["time"] == "night" else _HOURS[scene["time"]][1] + ".")
        if night_exterior(scene):
            cues.append("Show the dark upper floors above the canopy and a sliver of night sky. "
                        "Keep the lobby light behind the glass, the street outside stays dark.")
    return " ".join(cues)


def improves_scene(before: dict, after: dict) -> bool:
    return any(before.get(k) in ("mismatch", "unknown", "unavailable") and after.get(k) == "match"
               for k in ("time", "place"))


def loses_scene(before: dict, after: dict) -> bool:
    return any((before.get(k) == "match" and after.get(k) != "match") or
               (before.get(k) != "mismatch" and after.get(k) == "mismatch") for k in ("time", "place"))
