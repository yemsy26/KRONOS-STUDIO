"""Automatic VLM bounding-box mask generation for surgical localized inpainting."""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

MIN_BOX_SPAN_NORM = 15  # >= 1.5% on Qwen-VL 0..1000 axis
MIN_MASK_COVERAGE_RATIO = 0.004  # >= 0.4% of frame (rejects degenerate specks)
MAX_MASK_COVERAGE_RATIO = 0.48  # <= 48% of frame (never accidentally mask whole image)
MAX_AUTO_MASK_BOXES = 6


def _parse_single_box(item: Any) -> list[int] | None:
    raw = item.get("bbox_2d") if isinstance(item, dict) else item
    if not isinstance(raw, (list, tuple)) or len(raw) != 4:
        return None
    try:
        x1, y1, x2, y2 = (round(float(v)) for v in raw)
    except (TypeError, ValueError):
        return None
    x1, x2 = max(0, min(1000, min(x1, x2))), max(0, min(1000, max(x1, x2)))
    y1, y2 = max(0, min(1000, min(y1, y2))), max(0, min(1000, max(y1, y2)))
    if (x2 - x1) < MIN_BOX_SPAN_NORM or (y2 - y1) < MIN_BOX_SPAN_NORM:
        return None
    return [x1, y1, x2, y2]


def validate_auto_mask_boxes(raw_boxes: Any) -> list[list[int]]:
    """Validate normalized 0..1000 VLM bounding boxes for localized surgical masking.

    Returns a clean list of `[x1, y1, x2, y2]` boxes ONLY when their union covers a sane
    localized portion of the image (`0.4%`..`48%`); returns `[]` otherwise so global edits
    or degenerate outputs safely skip auto-masking.
    """
    if not raw_boxes or not isinstance(raw_boxes, (list, tuple)):
        return []

    # Accept either [[x1, y1, x2, y2], ...] or a flat single box [x1, y1, x2, y2]
    candidates: list[Any]
    if len(raw_boxes) == 4 and all(isinstance(v, (int, float)) for v in raw_boxes):
        candidates = [raw_boxes]
    else:
        candidates = list(raw_boxes)

    valid: list[list[int]] = []
    for item in candidates:
        parsed = _parse_single_box(item)
        if parsed is not None and parsed not in valid:
            valid.append(parsed)
        if len(valid) >= MAX_AUTO_MASK_BOXES:
            break

    if not valid:
        return []

    # Measure union coverage on a 100x100 grid (exact to 0.01% without allocating full images)
    grid = bytearray(100 * 100)
    for x1, y1, x2, y2 in valid:
        gx1, gx2 = max(0, x1 // 10), min(100, (x2 + 9) // 10)
        gy1, gy2 = max(0, y1 // 10), min(100, (y2 + 9) // 10)
        for gy in range(gy1, gy2):
            row_off = gy * 100
            for gx in range(gx1, gx2):
                grid[row_off + gx] = 1
    coverage = sum(grid) / 10000.0
    if coverage < MIN_MASK_COVERAGE_RATIO or coverage > MAX_MASK_COVERAGE_RATIO:
        return []
    return valid


def render_auto_mask_png(
    boxes: list[list[int]],
    *,
    image_size: tuple[int, int],
    dest_path: Path,
    pad_ratio: float = 0.10,
) -> Path:
    """Render white-on-black RGB PNG mask matching `image_size` for ComfyUI `LoadImageMask`."""
    width, height = int(image_size[0]), int(image_size[1])
    if width < 64 or height < 64:
        raise ValueError(f"Invalid image_size for auto-mask: {image_size}")
    clean_boxes = validate_auto_mask_boxes(boxes)
    if not clean_boxes:
        raise ValueError("Cannot render auto-mask from empty or invalid bounding boxes.")

    mask = Image.new("RGB", (width, height), (0, 0, 0))
    draw = ImageDraw.Draw(mask)
    for x1, y1, x2, y2 in clean_boxes:
        px1 = round((x1 / 1000.0) * width)
        py1 = round((y1 / 1000.0) * height)
        px2 = round((x2 / 1000.0) * width)
        py2 = round((y2 / 1000.0) * height)
        bw = max(1, px2 - px1)
        bh = max(1, py2 - py1)
        pad_x = max(18, min(72, round(bw * pad_ratio)))
        pad_y = max(18, min(72, round(bh * pad_ratio)))
        rx1 = max(0, px1 - pad_x)
        ry1 = max(0, py1 - pad_y)
        rx2 = min(width - 1, px2 + pad_x)
        ry2 = min(height - 1, py2 + pad_y)
        radius = max(10, min(rx2 - rx1, ry2 - ry1) // 6)
        draw.rounded_rectangle([rx1, ry1, rx2, ry2], radius=radius, fill=(255, 255, 255))

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    mask.save(dest_path, format="PNG")
    return dest_path


@contextmanager
def temporary_auto_mask(
    boxes: list[list[int]],
    *,
    image_size: tuple[int, int],
    temp_dir: Path,
) -> Iterator[Path]:
    """Context manager yielding a temporary auto-mask PNG and guaranteeing cleanup."""
    temp_dir.mkdir(parents=True, exist_ok=True)
    dest = temp_dir / f"kronos_automask_{uuid.uuid4().hex[:12]}.png"
    render_auto_mask_png(boxes, image_size=image_size, dest_path=dest)
    try:
        yield dest
    finally:
        dest.unlink(missing_ok=True)
