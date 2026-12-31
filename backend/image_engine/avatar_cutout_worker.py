"""Isolated CPU worker (runtime venv): isolates a fictional character silhouette without background.

Uses MobileSAM + YOLO face anchor on CPU (0 VRAM) to produce:
1) `out_cutout_rgba`: transparent RGBA PNG of the character (for clean downloads & compositing).
2) `out_neutral_rgb`: character composited over flat neutral studio gray (#E2E4E8) so FLUX.1 Kontext
   receives zero background bleed when relocating the avatar to new scenarios, poses, and outfits.

Usage: avatar_cutout_worker.py <job.json> <result.json>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any


def _detect_primary_face(image: Any, model_path: Path) -> list[float] | None:
    if not model_path.exists():
        return None
    try:
        from ultralytics import YOLO

        res = YOLO(str(model_path)).predict(image, conf=0.25, device="cpu", verbose=False)
        boxes: list[list[float]] = []
        for r in res:
            for b in r.boxes.xyxy.tolist():
                boxes.append([float(v) for v in b])
        if not boxes:
            return None
        return max(boxes, key=lambda b: (b[2] - b[0]) * (b[3] - b[1]))
    except Exception:  # noqa: BLE001
        return None


def _refine_silhouette(mask: Any, anchor_xy: tuple[int, int] | None) -> Any:
    """Keep main person component, fill all internal holes (hair/shirt creases), and smooth jagged edges."""
    import numpy as np

    try:
        from scipy import ndimage

        lab, n = ndimage.label(mask)
        if n > 1:
            if anchor_xy is not None:
                ax, ay = anchor_xy
                if 0 <= ay < mask.shape[0] and 0 <= ax < mask.shape[1] and lab[ay, ax] > 0:
                    mask = lab == lab[ay, ax]
                else:
                    sizes = ndimage.sum(mask, lab, range(1, n + 1))
                    mask = lab == (int(np.argmax(sizes)) + 1)
            else:
                sizes = ndimage.sum(mask, lab, range(1, n + 1))
                mask = lab == (int(np.argmax(sizes)) + 1)

        # Morphological closing seals thin notches along arms/clothing/hairline, then fill all internal holes
        struct = ndimage.generate_binary_structure(2, 2)
        closed = ndimage.binary_closing(mask, structure=struct, iterations=4)
        filled = ndimage.binary_fill_holes(closed)
        # Re-open slightly by 1 px so closing does not bloat outside background corners
        cleaned = ndimage.binary_opening(filled, structure=struct, iterations=1)
        return ndimage.binary_fill_holes(cleaned)
    except Exception:  # noqa: BLE001
        return mask


def main() -> int:
    from PIL import Image, ImageFilter

    job = json.loads(Path(sys.argv[1]).read_text(encoding="utf-8"))
    res_path = Path(sys.argv[2])
    report: dict[str, Any] = {"ok": False}
    try:
        img = Image.open(job["image"]).convert("RGB")
        w, h = img.size
        sam_path = Path(job["sam_model"])
        face_path = Path(job["face_model"])
        bg_rgb = tuple(int(c) for c in (job.get("bg_rgb") or [226, 228, 232]))

        face = _detect_primary_face(img, face_path)
        pos_pts: list[list[float]] = []
        neg_pts: list[list[float]] = [
            [8.0, 8.0],
            [float(w - 9), 8.0],
            [8.0, float(h - 9)],
            [float(w - 9), float(h - 9)],
        ]
        anchor_xy: tuple[int, int] | None = None
        if face is not None:
            fx1, fy1, fx2, fy2 = face
            fcx = (fx1 + fx2) / 2.0
            fcy = (fy1 + fy2) / 2.0
            fw = max(20.0, fx2 - fx1)
            fh = max(20.0, fy2 - fy1)
            anchor_xy = (int(fcx), int(fcy))
            pos_pts.append([fcx, fcy])
            # Protect hair crown and left/right hair volume so blonde/light hair is never clipped by MobileSAM
            hair_top = max(6.0, fy1 - 0.35 * fh)
            pos_pts.append([fcx, hair_top])
            if fx1 - 0.25 * fw > 12.0:
                pos_pts.append([fx1 - 0.25 * fw, fcy])
            if fx2 + 0.25 * fw < w - 12.0:
                pos_pts.append([fx2 + 0.25 * fw, fcy])
            for mult in (0.9, 2.0, 3.2):
                py = fy2 + mult * fh
                if py < h * 0.94:
                    pos_pts.append([fcx, py])
            if fx1 - 1.8 * fw > 16:
                neg_pts.append([8.0, fcy])
            if fx2 + 1.8 * fw < w - 16:
                neg_pts.append([float(w - 9), fcy])
        else:
            pos_pts = [[w * 0.5, h * 0.32], [w * 0.5, h * 0.55], [w * 0.5, h * 0.75]]
            anchor_xy = (w // 2, h // 2)

        alpha_np: Any = None
        used_sam = False
        if sam_path.exists():
            from ultralytics import SAM

            sam = SAM(str(sam_path))
            all_pts = pos_pts + neg_pts
            all_lbl = [1] * len(pos_pts) + [0] * len(neg_pts)
            res = sam(img, points=[all_pts], labels=[all_lbl], device="cpu", verbose=False)
            if res and res[0].masks is not None:
                cand = res[0].masks.data.cpu().numpy()[0] > 0.5
                cand = _refine_silhouette(cand, anchor_xy)
                cov = float(cand.sum()) / float(max(1, w * h))
                if 0.08 <= cov <= 0.94:
                    alpha_np = cand
                    used_sam = True

        if alpha_np is None:
            # Safe fallback: keep full image if SAM unavailable or coverage degenerate
            alpha_img = Image.new("L", (w, h), 255)
            cov = 1.0
        else:
            raw_a = Image.fromarray((alpha_np * 255).astype("uint8"), mode="L")
            # Smooth anti-aliased edge feathering (removes jagged 256px SAM staircase on hair/clothes)
            alpha_img = raw_a.filter(ImageFilter.GaussianBlur(2.2))
            cov = float(alpha_np.sum()) / float(max(1, w * h))

        rgba = img.convert("RGBA")
        rgba.putalpha(alpha_img)
        out_rgba = Path(job["out_cutout_rgba"])
        out_rgba.parent.mkdir(parents=True, exist_ok=True)
        rgba.save(out_rgba, format="PNG")

        neutral_bg = Image.new("RGB", (w, h), bg_rgb)
        neutral_bg.paste(img, mask=alpha_img)
        out_neutral = Path(job["out_neutral_rgb"])
        out_neutral.parent.mkdir(parents=True, exist_ok=True)
        neutral_bg.save(out_neutral, format="PNG")

        report = {
            "ok": True,
            "used_sam": used_sam,
            "face_detected": face is not None,
            "coverage": round(cov, 4),
            "width": w,
            "height": h,
        }
    except Exception as exc:  # noqa: BLE001
        report = {"ok": False, "error": f"{type(exc).__name__}: {exc}"[:300]}
    res_path.write_text(json.dumps(report), encoding="utf-8")
    return 0 if report.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
