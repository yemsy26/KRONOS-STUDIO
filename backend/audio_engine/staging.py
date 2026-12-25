"""Block conversational shots from the fitted voice tracks, without sending dialogue to Wan."""

import re

from backend.audio_engine.timeline import PreparedAudio

SPACING = (
    "Keep a conversational distance throughout, including pauses. "
    "Upright posture, separate silhouettes, a clear strip of background between faces. "
)


def guard_distance(prompt: str) -> bool:
    """Allow deliberately intimate blocking, ignoring words inside spoken lines."""
    text = re.sub(r'["«“][^"»”]*["»”]', "", prompt.lower())
    text = re.sub(r"\b(?:sin|no)\s+(?:se\s+)?(?:bes\w*|abraz\w*|acerc\w*|contacto\w*)", "", text)
    return not re.search(
        r"\b(?:bes(?:o|os|ar\w*|a\w*|e\w*)|abraz\w*|abr[aá]cense|acarici\w*|rom[aá]ntic\w*|"
        r"se (?:le )?(?:acerca\w*|aproxima\w*|junta\w*|pega\w*)|muy cerca|frente con frente|"
        r"acercarse|acerc[aá]ndo\w*|ac[eé]rca(?:te|los|las|les)|juntan (?:sus |las )?(?:caras|frentes)|"
        r"susurr\w*|al o[ií]do|contacto f[ií]sico|nariz con nariz|mejilla con mejilla|"
        r"kiss\w*|hug\w*|embrac\w*|whisper\w*|lean(?:s|ing)? in|move closer)\b", text,
    )


def spaced_motion(motion: str) -> str:
    """Remove unrequested approaches, keeping other beats, including silent endings."""
    approach = re.compile(
        r"\b(?:kiss\w*|embrac\w*|hug\w*|lean\w* (?:in|toward\w*|forward|closer)|"
        r"(?:move|draw|step|come)\w* (?:closer|together)|faces? (?:touch|meet)\w*)\b",
        re.IGNORECASE,
    )
    return SPACING + approach.sub("hold position", motion)


def expects_pair(prompt: str) -> bool:
    text = prompt.lower()
    if re.search(r"\b(?:tel[eé]fono|llamada|radio|fuera de (?:campo|c[aá]mara)|en off|a solas)\b", text):
        return False
    return bool(re.search(
        r"\b(?:conversa(?:ndo)? con|dialoga con|charla con|habla(?:ndo)? con|conversan|intercambian palabras|"
        r"ambos rostros|ambas caras|dos (?:personas|personajes|interlocutores)|"
        r"a la izquierda.{1,80}a la derecha)\b", text
    ))


def face_anchors(opening: dict, sides: dict[str, str], prompt: str) -> dict[str, int]:
    """Map each known actor to a face independently, never bind a lone face by turn order."""
    if not opening or not sides:
        return {}
    count = opening["faces"]
    valid = opening["usable"]
    named = [name for name in sides if re.search(
        rf"\b(?:mism[ao]|protagonista)\s+{re.escape(name)}\b", prompt.lower()
    )]
    lead = opening["lead"]
    if lead in valid and len(named) == 1:
        anchors = {named[0]: lead}
        if count == len(sides) == 2 and 1 - lead in valid:
            anchors[next(iter(sides.keys() - anchors.keys()))] = 1 - lead
        return anchors
    if count == 2:
        return {name: int(side == "right") for name, side in sides.items() if int(side == "right") in valid}
    if count == 1 and len(sides) == 1 and valid:
        return {next(iter(sides)): 0}
    return {}


def stage_cast(audio: PreparedAudio, prompt: str, *, directed: bool) -> dict[str, str]:
    lines = [audio.script.dialogue_lines[s.index] for s in audio.lines if s.on_camera]
    names = {line.speaker_id for line in lines}
    sides = {}
    for line in lines:
        if line.face_position in ("left", "right"):
            sides.setdefault(line.speaker_id, line.face_position)
    if len(names) != 2:
        return sides
    if not sides and directed:
        # Generated two-shot: the named lead is staged left. Never assume the first voice is the lead.
        parts = re.split(r"\b(?:conversa(?:ndo)?|habla(?:ndo)?|dialoga|charla) con\b", prompt.lower(), maxsplit=1)
        if len(parts) == 2:
            lead = [name for name in names if re.search(rf"\b{re.escape(name)}\b", parts[0])]
            if len(lead) == 1:
                sides[lead[0]] = "left"
    if len(sides) == 1:
        other = next(iter(names - sides.keys()))
        sides[other] = "right" if "left" in sides.values() else "left"
    if set(sides.values()) != {"left", "right"}:
        for line in lines:
            line.face_position = ""
        return {}
    for line in lines:
        line.face_position = sides[line.speaker_id]
    return sides


def quiet_reaction(prompt: str) -> bool:
    """Leave deliberate nonverbal mouth actions to the director."""
    visual = re.sub(r'["«“][^"»”]*["»”]', "", prompt.lower())
    return not re.search(r"\b(?:sonr[ií]\w*|r[ií]e\w*|risa|boste\w*|besa\w*|jade\w*|suspir\w*|"
                         r"grit\w*|cant\w*|come\w*|bebe\w*|llor\w*|abre\w* la boca|boca abierta|"
                         r"laugh\w*|smil\w*|gasp\w*|kiss\w*|yawn\w*|open mouth)\b", visual)


def dialogue_blocking(lines, sides, start: float, end: float) -> str:
    """Bind visible actions to fitted voice windows, also on a retry."""
    if not lines or set(sides.values()) != {"left", "right"}:
        return ""
    cues = []
    for line in lines:
        side = sides.get(line.speaker_id)
        if not side:
            continue
        other = "right" if side == "left" else "left"
        a, b = max(0., line.start_s-start), min(end, line.start_s+line.duration_s)-start
        cues.append(f"{a:.1f}-{b:.1f}s: the {side} actor alone speaks naturally, "
                    "lips shaping the words with subtle jaw and cheek movement, both lip corners visible. "
                    f"The {other} actor listens silently, lips resting together, eyes responsive. ")
    return "".join(cues)


def dialogue_motion(lines, sides, start: float, end: float, motion: str, *, automatic: bool) -> str:
    if not lines:
        return motion
    beats = []
    for line in lines:
        side = sides.get(line.speaker_id)
        subject = f"the {side} actor" if side else "the visible subject"
        offset = max(0.0, line.start_s - start)
        until = min(end, line.start_s + line.duration_s) - start
        beats.append(f"{offset:.1f}-{until:.1f}s: {subject} speaks naturally with subtle jaw and "
                     "cheek movement, both lip corners visible")
    camera = (
        "Steady chest-up two-shot. Keep both faces sharp on their original sides. "
        "Maintain eyelines. Lips at rest between lines. "
        if len(sides) == 2 else "Hold a clear chest-up view, eyes steady and mouth unobstructed. "
    )
    if automatic and len(sides) == 2:
        # Retain the director's dramatic beat unless it hides a speaker or breaks eyelines.
        unsafe = re.compile(
            r"\b(?:exits?|leaves?|walks? away|turns? (?:away|around|to|toward|their|his|her)|"
            r"profile|cutaway|cuts? to|wide shot|pulls? back|at the camera|toward the camera|"
            r"into the (?:lens|camera)|out of frame|crosses)\b", re.IGNORECASE,
        )
        motion = " ".join(s for s in re.split(r"(?<=[.!?])\s+", motion) if not unsafe.search(s))
    blocking = dialogue_blocking(lines, sides, start, end)
    if blocking or len(sides) <= 1:
        # Strip inline closed-mouth rest clauses cleanly before filtering full wrong-speaker sentences
        # so action sentences (e.g. "...at natural real-time speed, calm relaxed closed mouth") keep their motion.
        motion = re.sub(
            r",?\s*(?:with\s+a\s+)?(?:calm\s+)?(?:composed\s+expression\s+and\s+)?"
            r"(?:calm\s+|relaxed\s+){0,2}(?:closed\s+mouth|lips\s+closed)"
            r"(?:,\s*natural\s+breathing\s+and\s+subtle\s+eye\s+blinks)?",
            "",
            motion,
            flags=re.IGNORECASE,
        )
        # The visual storyboard precedes voice scheduling and can name the wrong speaker.
        speech = re.compile(r"\b(?:speak\w*|talk\w*|say\w*|ask\w*|answer\w*|repl(?:y|ies|ied|ying)|"
                            r"respond\w*|whisper\w*|utter\w*|mouth\w*|lip\w*|dialogue|convers\w*|"
                            r"habl\w*|pregunt\w*|respon\w*|dice|labios|boca)\b", re.IGNORECASE)
        motion = " ".join(
            s.strip()
            for s in re.split(r"(?<=[.!?])\s+", motion)
            if s.strip() and not speech.search(s)
        )
        # Keep a shared exit in the shot, but do not expose the backs of heads mid-line.
        motion = re.sub(r"\bBoth (?:characters|actors) turn (?:their )?heads\b",
                        "After the dialogue ends both actors turn their heads", motion, flags=re.IGNORECASE)
        if blocking:
            return blocking + camera + motion
    return camera + ". ".join(beats) + ". " + motion
