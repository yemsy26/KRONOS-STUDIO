"""Isolated CPU worker (runtime venv): builds a precise, face-safe edit mask for localized image edits.

Pipeline: VLM rough boxes -> MobileSAM (box prompt) keeps ONLY the subject pixels inside each box (no
background repaint) -> YOLO face detector subtracts a protected face/hair zone -> optional torso clip for
top garments -> feathered white-on-black PNG mask. Runs on CPU (0 VRAM) so it never competes with ComfyUI.

Usage: edit_guard_worker.py <job.json> <result.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

HEAD_KINDS = frozenset({"head", "face"})


def _faces(image: Any, model_path: Path) -> list[list[float]]:
    if not model_path.exists():
        return []
    try:
        from ultralytics import YOLO

        res = YOLO(str(model_path)).predict(image, conf=0.25, device="cpu", verbose=False)
        out: list[list[float]] = []
        for r in res:
            for b in r.boxes.xyxy.tolist():
                out.append([float(v) for v in b])
        return out
    except Exception:  # noqa: BLE001
        return []


def _sam_masks(image: Any, model_path: Path, boxes: list[list[int]], *, use_points: bool = False) -> Any | None:
    """Return a boolean HxW numpy union of SAM masks for `boxes`, or None when SAM is unavailable."""
    import numpy as np

    if not model_path.exists() or not boxes:
        return None
    try:
        from ultralytics import SAM

        sam = SAM(str(model_path))
        if use_points:
            # Box centre + point on the lower third: lands on the subject's body, not on background
            pts = []
            for x1, y1, x2, y2 in boxes:
                pts.append([(x1 + x2) / 2, (y1 + y2) / 2])
                pts.append([(x1 + x2) / 2, y1 + 0.7 * (y2 - y1)])
            res = sam(image, points=pts, labels=[1] * len(pts), device="cpu", verbose=False)
        else:
            res = sam(image, bboxes=boxes, device="cpu", verbose=False)
        if not res or res[0].masks is None:
            return None
        data = res[0].masks.data.cpu().numpy() > 0.5
        union = np.zeros(data.shape[1:], dtype=bool)
        for m in data:
            union |= m
        return union
    except Exception:  # noqa: BLE001
        return None


def _drop_specks(mask: Any) -> Any:
    """Keep only connected regions that are at least 8% of the largest one (removes stray islands)."""
    import numpy as np

    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask)
        if n <= 1:
            return mask
        sizes = ndimage.sum(mask, lab, range(1, n + 1))
        keep = [i + 1 for i, s in enumerate(sizes) if s >= 0.08 * float(max(sizes))]
        return np.isin(lab, keep)
    except Exception:  # noqa: BLE001
        return mask


def main() -> int:
    import numpy as np
    from PIL import Image, ImageDraw, ImageFilter

    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    res_path = Path(sys.argv[2])
    report: dict[str, Any] = {"ok": False}
    try:
        img = Image.open(job["image"]).convert("RGB")
        w, h = img.size
        kind = str(job.get("kind") or "other")
        raw_boxes_px = [[int(v) for v in b] for b in job["boxes_px"]]
        # Pad rough VLM boxes horizontally/vertically before SAM so slightly tight boxes never slice
        # off the bust/shoulders; SAM still isolates only the subject silhouette and rejects empty wall/floor.
        boxes_px: list[list[int]] = []
        for x1, y1, x2, y2 in raw_boxes_px:
            bw = max(1, x2 - x1)
            bh = max(1, y2 - y1)
            pad_x = max(24, min(88, round(0.14 * bw)))
            pad_y = max(16, min(64, round(0.08 * bh)))
            boxes_px.append([
                max(0, x1 - pad_x),
                max(0, y1 - pad_y),
                min(w - 1, x2 + pad_x),
                min(h - 1, y2 + pad_y),
            ])

        rect = Image.new("L", (w, h), 0)
        d = ImageDraw.Draw(rect)
        for x1, y1, x2, y2 in boxes_px:
            d.rounded_rectangle([x1, y1, x2, y2], radius=max(8, min(x2 - x1, y2 - y1) // 8), fill=255)
        rect_np = np.asarray(rect) > 127

        faces = _faces(img, Path(job["face_model"]))
        sam = None
        used_sam = False
        mask = rect_np.copy()
        if kind not in HEAD_KINDS and kind != "accessory":
            for use_points in (False, True):
                sam = _sam_masks(img, Path(job["sam_model"]), boxes_px, use_points=use_points)
                if sam is None:
                    break
                sam_in_box = sam & rect_np
                if sam_in_box.sum() >= 0.20 * max(1, rect_np.sum()):
                    dilate_ratio = 0.018 if kind == "top" else 0.012
                    grown = Image.fromarray((sam_in_box * 255).astype("uint8")).filter(
                        ImageFilter.MaxFilter(2 * max(3, round(dilate_ratio * max(w, h))) + 1)
                    )
                    mask = (np.asarray(grown) > 127) & rect_np
                    used_sam = True
                    break

        protected = Image.new("L", (w, h), 0)
        pd = ImageDraw.Draw(protected)
        protect_applied = False
        if kind not in HEAD_KINDS and kind != "accessory":
            for fx1, fy1, fx2, fy2 in faces:
                fw, fh = fx2 - fx1, fy2 - fy1
                pd.rounded_rectangle(
                    [fx1 - 0.30 * fw, fy1 - 0.60 * fh, fx2 + 0.30 * fw, fy2 + 0.12 * fh],
                    radius=int(0.25 * fw),
                    fill=255,
                )
                protect_applied = True
        prot_np = np.asarray(protected) > 127

        if kind == "top" and faces:
            # Never let a top garment reach below the natural torso length (chin + ~3.8 face heights)
            fx1, fy1, fx2, fy2 = max(faces, key=lambda f: (f[2] - f[0]) * (f[3] - f[1]))
            limit = int(min(h, fy2 + 3.8 * (fy2 - fy1)))
            clip = np.zeros_like(mask)
            clip[:limit, :] = True
            mask &= clip

        final = _drop_specks(mask & ~prot_np)
        coverage = float(final.sum()) / float(w * h)
        if coverage < 0.004:
            # Degenerate (e.g. SAM collapsed): fall back to the plain box minus protected zone
            final = rect_np & ~prot_np
            coverage = float(final.sum()) / float(w * h)
            used_sam = False

        out_img = Image.fromarray((final * 255).astype("uint8")).filter(ImageFilter.GaussianBlur(2.2))
        out_img = out_img.point(lambda v: 255 if v > 110 else 0).filter(ImageFilter.GaussianBlur(1.2))
        Path(job["out_mask"]).parent.mkdir(parents=True, exist_ok=True)
        out_img.convert("RGB").save(job["out_mask"], format="PNG")
        report = {
            "ok": coverage >= 0.002,
            "faces": len(faces),
            "used_sam": used_sam,
            "protect_applied": protect_applied,
            "coverage": round(coverage, 4),
            "kind": kind,
        }
    except Exception as exc:  # noqa: BLE001
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    res_path.write_text(json.dumps(report), encoding="utf-8")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
