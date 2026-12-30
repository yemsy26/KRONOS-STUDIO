"""Background-free avatar cutout service (CPU MobileSAM + YOLO face anchor, 0 VRAM).

Produces both a true transparent PNG cutout (`*_cutout.png`) and a clean flat-neutral-backdrop
reference PNG (`*_neutral.png`) so FLUX.1 Kontext relocates saved avatars cleanly without
leaking scenery or lighting from earlier photos.
"""

from __future__ import annotations

import asyncio
import json
import uuid
from pathlib import Path
from typing import Any

from backend.config import Settings
from backend.image_engine.edit_guard import face_model_path, sam_model_path

CUTOUT_WORKER_PATH = Path(__file__).resolve().parent / "avatar_cutout_worker.py"
NEUTRAL_STUDIO_BG_RGB: tuple[int, int, int] = (226, 228, 232)


async def extract_avatar_cutout(
    *,
    settings: Settings,
    source_image_path: Path,
    out_cutout_rgba: Path,
    out_neutral_rgb: Path,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Isolate character silhouette on CPU (0 VRAM) into transparent RGBA + neutral studio gray PNG."""
    src = Path(source_image_path)
    if not src.exists():
        return {"ok": False, "error": f"Source image missing: {src}"}
    py = settings.comfyui_python
    if not py.exists():
        return {"ok": False, "error": "Runtime python missing"}

    tmp = settings.temp_dir
    tmp.mkdir(parents=True, exist_ok=True)
    tag = uuid.uuid4().hex[:10]
    job_file = tmp / f"avatar_cutout_{tag}.job.json"
    res_file = tmp / f"avatar_cutout_{tag}.res.json"
    job = {
        "image": str(src),
        "sam_model": str(sam_model_path(settings)),
        "face_model": str(face_model_path(settings)),
        "out_cutout_rgba": str(out_cutout_rgba),
        "out_neutral_rgb": str(out_neutral_rgb),
        "bg_rgb": list(NEUTRAL_STUDIO_BG_RGB),
    }
    job_file.write_text(json.dumps(job), encoding="utf-8")
    try:
        proc = await asyncio.create_subprocess_exec(
            str(py),
            str(CUTOUT_WORKER_PATH),
            str(job_file),
            str(res_file),
            stdout=asyncio.subprocess.DEVNULL,
            stderr=asyncio.subprocess.DEVNULL,
        )
        try:
            await asyncio.wait_for(proc.wait(), timeout=timeout_sec)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return {"ok": False, "error": "Timeout isolating avatar cutout"}
        if not res_file.exists():
            return {"ok": False, "error": "Worker returned no report"}
        report = json.loads(res_file.read_text(encoding="utf-8"))
        return dict(report) if isinstance(report, dict) else {"ok": False, "error": "Invalid report"}
    finally:
        job_file.unlink(missing_ok=True)
        res_file.unlink(missing_ok=True)
