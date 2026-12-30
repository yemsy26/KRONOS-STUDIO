"""Edit guard: deterministic face-safe masks, pixel-lock compositing, and implicit edit-target detection.

Guarantees that a localized edit ("agrégale una blusa") can never change the face or the scenery:
1. `classify_edit_target` decides WHAT is being edited from the user text (not from a small LLM).
2. `build_guarded_mask` (CPU worker) turns rough VLM boxes into a precise subject mask minus face/hair.
3. `lock_unmasked_pixels` pastes the untouched original back everywhere outside that mask.
"""

from __future__ import annotations

import asyncio
import json
import re
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageFilter

from backend.config import Settings

EditTarget = Literal["top", "bottom", "feet", "accessory", "head", "other"]

WORKER_PATH = Path(__file__).resolve().parent / "edit_guard_worker.py"


def _plain(text: str) -> str:
    nf = unicodedata.normalize("NFD", (text or "").lower())
    return "".join(ch for ch in nf if not unicodedata.combining(ch))


_HEAD_WORDS = ("rostro", "cara", "cabello", "pelo", "ojos", "boca", "labios", "maquillaje", "face", "head", "hair", "eyes", "lips", "makeup")
_ACCESSORY_WORDS = ("arete", "aretes", "gafas", "lentes", "sombrero", "gorra", "collar", "earring", "glasses", "hat", "necklace", "cap")
_FEET_WORDS = ("pies", "pie", "zapato", "zapatos", "tacones", "botas", "zapatillas", "dedos del pie", "feet", "foot", "toes", "shoes", "heels", "boots")
_BOTTOM_WORDS = ("pantalon", "pantalones", "falda", "shorts", "short", "jeans", "medias", "leggins", "calzas", "pants", "skirt", "trousers", "leggings")
_TOP_WORDS = (
    "blusa", "camisa", "camiseta", "playera", "top", "sueter", "chaqueta", "abrigo", "sudadera", "brasier", "sujetador",
    "bra", "senos", "seno", "pecho", "busto", "torso", "ropa", "vestido", "blouse", "shirt", "jacket", "sweater", "chest", "torso", "dress",
)


def classify_edit_target(user_prompt: str, label: str = "") -> EditTarget:
    """Classify the edited region from user text (+ optional VLM label)."""
    text = f" {_plain(user_prompt)} {_plain(label)} "

    def hit(words: tuple[str, ...]) -> bool:
        return any(re.search(rf"\b{re.escape(w)}\b", text) for w in words)

    if hit(_HEAD_WORDS):
        return "head"
    if hit(_ACCESSORY_WORDS):
        return "accessory"
    if hit(_FEET_WORDS):
        return "feet"
    if hit(_BOTTOM_WORDS) and not hit(("blusa", "camisa", "camiseta", "top", "blouse", "shirt")):
        return "bottom"
    if hit(_TOP_WORDS):
        return "top"
    if hit(_BOTTOM_WORDS):
        return "bottom"
    return "other"


_EDIT_VERBS = (
    "agrega", "agregale", "agregue", "agrégale", "añade", "añadele", "anade", "anadele", "ponle", "ponla", "ponlo",
    "quitale", "quítale", "quita", "sacale", "sácale", "cambiale", "cámbiale", "cambia", "elimina", "borra",
    "colorea", "pinta", "hazle", "vistela", "vístela", "viste", "cubrele", "cúbrele", "tapale", "tápale", "add", "remove", "put",
)
_PRESERVE_CUES = (
    "lo demas", "lo demás", "todo lo demas", "todo lo demás", "manten", "mantén", "mantenen", "mantener",
    "sin modificar", "sin cambiar", "igual", "misma", "mismo", "keep",
)
_NEW_IMAGE_CUES = ("nueva imagen", "otra imagen", "genera una", "crea una", "genera un", "crea un", "nuevo video", "video de")


def looks_like_image_edit_command(user_prompt: str) -> bool:
    """True when a short prompt is clearly an edit of the previous image ("agrégale una blusa...")."""
    raw = (user_prompt or "").strip().lower()
    if not raw or len(raw) > 240:
        return False
    if any(cue in raw for cue in _NEW_IMAGE_CUES):
        return False
    first = re.split(r"[\s,.:;]+", raw, maxsplit=1)[0]
    if first not in _EDIT_VERBS:
        return False
    plain = _plain(raw)
    if any(_plain(c) in plain for c in _PRESERVE_CUES):
        return True
    return classify_edit_target(raw) != "other" or len(raw) <= 90


def sam_model_path(settings: Settings) -> Path:
    return settings.comfyui_models_root / "sams" / "mobile_sam.pt"


def face_model_path(settings: Settings) -> Path:
    return settings.comfyui_models_root / "ultralytics" / "bbox" / "face_yolov8m.pt"


async def build_guarded_mask(
    settings: Settings,
    image_path: Path,
    boxes_norm: list[list[int]],
    *,
    kind: EditTarget,
    out_path: Path,
    timeout_sec: float = 90.0,
) -> dict[str, Any] | None:
    """Create the face-safe subject mask via the CPU worker. Returns the worker report or None on failure."""
    py = settings.comfyui_python
    if not py.exists() or not boxes_norm:
        return None
    with Image.open(image_path) as im:
        w, h = im.size
    boxes_px = [
        [round(x1 / 1000 * w), round(y1 / 1000 * h), round(x2 / 1000 * w), round(y2 / 1000 * h)]
        for x1, y1, x2, y2 in boxes_norm
    ]
    job = {
        "image": str(image_path),
        "boxes_px": boxes_px,
        "kind": kind,
        "face_model": str(face_model_path(settings)),
        "sam_model": str(sam_model_path(settings)),
        "out_mask": str(out_path),
    }
    tmp = settings.temp_dir
    tmp.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:10]
    job_file, res_file = tmp / f"edit_guard_{tag}.job.json", tmp / f"edit_guard_{tag}.res.json"
    job_file.write_text(json.dumps(job), encoding="utf-8")
    try:
        proc = await asyncio.create_subprocess_exec(
            str(py), str(WORKER_PATH), str(job_file), str(res_file),
            stdout=asyncio.subprocess.DEVNULL, stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_sec)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return None
        if not res_file.exists():
            return None
        report = json.loads(res_file.read_text(encoding="utf-8"))
        if not report.get("ok") or not out_path.exists():
            return None
        return report
    finally:
        job_file.unlink(missing_ok=True)
        res_file.unlink(missing_ok=True)


def lock_unmasked_pixels(original_path: Path, output_path: Path, mask_path: Path, *, feather_px: float = 3.0) -> dict[str, Any]:
    """Restore the original pixels everywhere outside the edit mask (rewrites `output_path` in place)."""
    with Image.open(original_path) as o, Image.open(output_path) as r, Image.open(mask_path) as m:
        orig = o.convert("RGB")
        out = r.convert("RGB")
        mask = m.convert("L")
        resized = False
        if out.size != orig.size:
            orig = orig.resize(out.size, Image.LANCZOS)
            resized = True
        if mask.size != out.size:
            mask = mask.resize(out.size, Image.BILINEAR)
        soft = mask.filter(ImageFilter.GaussianBlur(feather_px))
        merged = Image.composite(out, orig, soft)
        fmt = "PNG" if output_path.suffix.lower() == ".png" else None
        merged.save(output_path, format=fmt) if fmt else merged.save(output_path)
    return {"locked": True, "canvas_resized": resized}


def match_original_canvas(original_path: Path, output_path: Path, *, max_aspect_drift: float = 0.08) -> bool:
    """Resize a Kontext edit back to the original canvas size when only the scale snapped (never crops)."""
    with Image.open(original_path) as o:
        ow, oh = o.size
    with Image.open(output_path) as r:
        rw, rh = r.size
        if (rw, rh) == (ow, oh):
            return False
        if abs((rw / rh) - (ow / oh)) / (ow / oh) > max_aspect_drift:
            return False
        fixed = r.convert("RGB").resize((ow, oh), Image.LANCZOS)
    fixed.save(output_path)
    return True
