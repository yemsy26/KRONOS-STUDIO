"""0-VRAM animated graphic cards (bullets, comparison, steps, stat, code), lower-thirds & thumbnails."""

from __future__ import annotations

import math
import re
import subprocess
import textwrap
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable

CardTemplate = Literal["bullets", "comparison", "steps", "stat", "code"]

_BOLD_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeuib.ttf",
    r"C:\Windows\Fonts\arialbd.ttf",
    r"C:\Windows\Fonts\calibrib.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_REG_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\segoeui.ttf",
    r"C:\Windows\Fonts\arial.ttf",
    r"C:\Windows\Fonts\calibri.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_MONO_FONT_CANDIDATES: tuple[str, ...] = (
    r"C:\Windows\Fonts\consola.ttf",
    r"C:\Windows\Fonts\CascadiaMono.ttf",
    r"C:\Windows\Fonts\lucon.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
)


def _load_font(
    size: int,
    *,
    bold: bool = False,
    mono: bool = False,
) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        _MONO_FONT_CANDIDATES
        if mono
        else (_BOLD_FONT_CANDIDATES if bold else _REG_FONT_CANDIDATES)
    )
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=max(12, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _cover_resize(src: Image.Image, width: int, height: int) -> Image.Image:
    sw, sh = src.size
    scale = max(width / max(sw, 1), height / max(sh, 1))
    nw, nh = max(width, round(sw * scale)), max(height, round(sh * scale))
    resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
    left, top = (nw - width) // 2, (nh - height) // 2
    return resized.crop((left, top, left + width, top + height))


def _make_studio_backdrop(width: int, height: int, backdrop_image: Path | None = None) -> Image.Image:
    """Create a rich dark editorial backdrop (blurred tinted photo or smooth midnight gradient)."""
    if backdrop_image is not None and backdrop_image.exists():
        try:
            with Image.open(backdrop_image) as raw:
                cropped = _cover_resize(raw.convert("RGB"), width, height)
                blurred = cropped.filter(ImageFilter.GaussianBlur(radius=max(14, width // 60)))
                return ImageEnhance.Brightness(blurred).enhance(0.32)
        except OSError:
            pass

    base = Image.new("RGB", (width, height), (12, 16, 28))
    draw = ImageDraw.Draw(base)
    for y in range(0, height, 4):
        t = y / max(height - 1, 1)
        r = round(13 + 11 * t)
        g = round(17 + 14 * t)
        b = round(31 + 18 * (1.0 - abs(t - 0.5) * 1.4))
        draw.rectangle([(0, y), (width, min(height, y + 4))], fill=(r, g, b))

    glow = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    gdraw = ImageDraw.Draw(glow)
    rad = int(min(width, height) * 0.45)
    cx, cy = int(width * 0.82), int(height * 0.18)
    gdraw.ellipse([(cx - rad, cy - rad), (cx + rad, cy + rad)], fill=(245, 158, 11, 42))
    glow = glow.filter(ImageFilter.GaussianBlur(radius=max(40, rad // 3)))
    return Image.alpha_composite(base.convert("RGBA"), glow).convert("RGB")


def render_lower_third_png(
    *,
    title: str,
    badge: str,
    width: int,
    height: int,
    output_path: Path,
) -> Path:
    """Render a crisp transparent RGBA chapter lower-third overlay for illustrated scenes."""
    w, h = max(320, int(width)), max(240, int(height))
    is_portrait = h > w
    canvas = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(canvas)

    clean_title = (title or "").strip()[:48]
    clean_badge = (badge or "").strip().upper()[:24]
    if not clean_title:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        canvas.save(output_path, "PNG")
        return output_path

    scale_ref = w if is_portrait else h
    f_badge = _load_font(max(16, round(scale_ref * 0.021)), bold=True)
    f_title = _load_font(max(24, round(scale_ref * 0.034)), bold=True)

    pad_x = round(w * 0.055)
    top_y = round(h * (0.09 if is_portrait else 0.065))

    tb_badge = draw.textbbox((0, 0), clean_badge, font=f_badge) if clean_badge else (0, 0, 0, 0)
    tb_title = draw.textbbox((0, 0), clean_title, font=f_title)
    text_w = max(tb_badge[2] - tb_badge[0], tb_title[2] - tb_title[0])
    box_w = min(w - pad_x * 2, text_w + round(scale_ref * 0.075))
    box_h = (tb_badge[3] - tb_badge[1]) + (tb_title[3] - tb_title[1]) + round(scale_ref * 0.048)

    draw.rounded_rectangle(
        [(pad_x, top_y), (pad_x + box_w, top_y + box_h)],
        radius=max(10, round(scale_ref * 0.015)),
        fill=(10, 14, 24, 198),
        outline=(255, 255, 255, 38),
        width=2,
    )
    bar_w = max(5, round(scale_ref * 0.007))
    draw.rounded_rectangle(
        [(pad_x, top_y), (pad_x + bar_w, top_y + box_h)],
        radius=3,
        fill=(245, 158, 11, 255),
    )

    inner_x = pad_x + bar_w + round(scale_ref * 0.022)
    cur_y = top_y + round(scale_ref * 0.015)
    if clean_badge:
        draw.text((inner_x, cur_y), clean_badge, font=f_badge, fill=(251, 191, 36, 255))
        cur_y += (tb_badge[3] - tb_badge[1]) + round(scale_ref * 0.010)
    draw.text((inner_x, cur_y), clean_title, font=f_title, fill=(248, 250, 252, 255))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(output_path, "PNG")
    return output_path


def _draw_card_shell(
    backdrop: Image.Image,
    *,
    series_title: str,
    card_title: str,
    title_alpha: float,
    reserve_pip_right: bool = False,
) -> tuple[Image.Image, Image.Image, ImageDraw.ImageDraw, dict[str, int]]:
    """Draw shared frosted glass card container + header and return geometry metrics."""
    w, h = backdrop.size
    is_portrait = h > w
    scale_ref = w if is_portrait else h

    frame = backdrop.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin_x = round(w * (0.075 if is_portrait else 0.055 if reserve_pip_right else 0.085))
    right_margin = round(w * 0.285) if (reserve_pip_right and not is_portrait) else margin_x
    margin_top = round(h * (0.11 if is_portrait else 0.10))
    margin_bottom = round(h * (0.24 if is_portrait else 0.16))

    draw.rounded_rectangle(
        [(margin_x, margin_top), (w - right_margin, h - margin_bottom)],
        radius=max(18, round(scale_ref * 0.026)),
        fill=(14, 19, 32, 212),
        outline=(255, 255, 255, 42),
        width=2,
    )

    inner_pad = round(scale_ref * 0.050)
    x0 = margin_x + inner_pad
    y = margin_top + inner_pad
    usable_w = (w - right_margin - inner_pad) - x0

    f_kicker = _load_font(max(16, round(scale_ref * 0.022)), bold=True)
    f_title = _load_font(max(30, round(scale_ref * (0.050 if is_portrait else 0.054))), bold=True)

    a_title = max(0, min(255, round(255 * title_alpha)))
    if series_title:
        draw.text((x0, y), series_title.upper()[:48], font=f_kicker, fill=(251, 191, 36, a_title))
        y += round(scale_ref * 0.040)

    wrap_title_chars = 22 if is_portrait else 34
    for tline in textwrap.wrap(card_title.strip() or "Resumen", width=wrap_title_chars)[:2]:
        draw.text((x0, y), tline, font=f_title, fill=(248, 250, 252, a_title))
        tb = draw.textbbox((0, 0), tline, font=f_title)
        y += tb[3] + round(scale_ref * 0.012)

    y += round(scale_ref * 0.010)
    rule_w = round(usable_w * 0.22 * max(0.05, title_alpha))
    draw.rounded_rectangle(
        [(x0, y), (x0 + rule_w, y + max(5, round(scale_ref * 0.007)))],
        radius=3,
        fill=(245, 158, 11, a_title),
    )
    y += round(scale_ref * 0.038)

    metrics = {
        "w": w,
        "h": h,
        "is_portrait": 1 if is_portrait else 0,
        "scale_ref": scale_ref,
        "x0": x0,
        "y0": y,
        "usable_w": usable_w,
        "y_max": h - margin_bottom - inner_pad,
    }
    return frame, overlay, draw, metrics


def _compose_bullets_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    visible_items: int,
    title_alpha: float,
    latest_alpha: float,
    reserve_pip_right: bool = False,
) -> Image.Image:
    frame, overlay, draw, m = _draw_card_shell(
        backdrop,
        series_title=series_title,
        card_title=card_title,
        title_alpha=title_alpha,
        reserve_pip_right=reserve_pip_right,
    )
    scale_ref = m["scale_ref"]
    is_portrait = bool(m["is_portrait"])
    x0, y, y_max = m["x0"], m["y0"], m["y_max"]

    f_bullet = _load_font(max(22, round(scale_ref * (0.035 if is_portrait else 0.037))), bold=False)
    f_num = _load_font(max(20, round(scale_ref * 0.030)), bold=True)

    wrap_bullet_chars = 28 if is_portrait else 48
    badge_d = max(34, round(scale_ref * 0.048))
    for idx_b, bullet in enumerate(bullets[:4]):
        if idx_b >= visible_items:
            break
        b_alpha_f = latest_alpha if idx_b == visible_items - 1 else 1.0
        a_b = max(0, min(255, round(255 * b_alpha_f)))
        bx = x0 + round((1.0 - b_alpha_f) * 24)

        draw.ellipse([(bx, y + 2), (bx + badge_d, y + 2 + badge_d)], fill=(245, 158, 11, a_b))
        num_str = str(idx_b + 1)
        nb = draw.textbbox((0, 0), num_str, font=f_num)
        draw.text(
            (bx + (badge_d - (nb[2] - nb[0])) // 2, y + 2 + (badge_d - (nb[3] - nb[1])) // 2 - 2),
            num_str,
            font=f_num,
            fill=(15, 23, 42, a_b),
        )

        tx = bx + badge_d + round(scale_ref * 0.024)
        ty = y + 4
        for bl in textwrap.wrap(bullet.strip(), width=wrap_bullet_chars)[:2]:
            draw.text((tx, ty), bl, font=f_bullet, fill=(226, 232, 240, a_b))
            bb = draw.textbbox((0, 0), bl, font=f_bullet)
            ty += (bb[3] - bb[1]) + round(scale_ref * 0.010)
        y = max(y + badge_d + round(scale_ref * 0.030), ty + round(scale_ref * 0.024))
        if y > y_max:
            break

    return Image.alpha_composite(frame, overlay).convert("RGB")


def _compose_comparison_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    card_data: dict[str, Any],
    progress: float,
    title_alpha: float,
    reserve_pip_right: bool = False,
) -> Image.Image:
    """Two-column side-by-side comparison card (A vs B / Before vs After / Myth vs Fact)."""
    frame, overlay, draw, m = _draw_card_shell(
        backdrop,
        series_title=series_title,
        card_title=card_title,
        title_alpha=title_alpha,
        reserve_pip_right=reserve_pip_right,
    )
    scale_ref = m["scale_ref"]
    is_portrait = bool(m["is_portrait"])
    x0, y0, usable_w, y_max = m["x0"], m["y0"], m["usable_w"], m["y_max"]

    left_title = str(card_data.get("left_title") or "Opción A").strip()[:28]
    right_title = str(card_data.get("right_title") or "Opción B").strip()[:28]
    raw_l = card_data.get("left_items")
    raw_r = card_data.get("right_items")
    left_items = [str(x).strip() for x in raw_l if str(x).strip()][:3] if isinstance(raw_l, list) else []
    right_items = [str(x).strip() for x in raw_r if str(x).strip()][:3] if isinstance(raw_r, list) else []
    if not left_items and not right_items:
        half = max(1, len(bullets) // 2)
        left_items = bullets[:half] or ["Enfoque tradicional"]
        right_items = bullets[half:] or ["Enfoque optimizado"]

    f_col_h = _load_font(max(22, round(scale_ref * 0.033)), bold=True)
    f_item = _load_font(max(19, round(scale_ref * (0.029 if is_portrait else 0.031))), bold=False)
    f_vs = _load_font(max(18, round(scale_ref * 0.026)), bold=True)

    a_left = max(0, min(255, round(255 * min(1.0, max(0.0, (progress - 0.08) / 0.25)))))
    a_right = max(0, min(255, round(255 * min(1.0, max(0.0, (progress - 0.36) / 0.25)))))

    avail_h = max(180, y_max - y0)
    if is_portrait:
        # Stacked top/bottom sleek comparison boxes for vertical 9:16 readability
        gap_y = round(scale_ref * 0.034)
        box_h = max(120, (avail_h - gap_y) // 2)
        cols = [
            (x0, y0, usable_w, box_h, left_title, left_items, (56, 189, 248), a_left),
            (x0, y0 + box_h + gap_y, usable_w, box_h, right_title, right_items, (52, 211, 153), a_right),
        ]
        vs_cx, vs_cy = x0 + usable_w // 2, y0 + box_h + gap_y // 2
    else:
        gap_x = round(usable_w * 0.05)
        box_w = (usable_w - gap_x) // 2
        cols = [
            (x0, y0, box_w, avail_h, left_title, left_items, (56, 189, 248), a_left),
            (x0 + box_w + gap_x, y0, box_w, avail_h, right_title, right_items, (52, 211, 153), a_right),
        ]
        vs_cx, vs_cy = x0 + box_w + gap_x // 2, y0 + avail_h // 2

    pad = round(scale_ref * 0.030)
    wrap_w = 26 if is_portrait else 24
    for cx, cy, cw, ch, col_title, items, accent, alpha in cols:
        if alpha <= 4:
            continue
        r, g, b = accent
        draw.rounded_rectangle(
            [(cx, cy), (cx + cw, cy + ch)],
            radius=max(12, round(scale_ref * 0.018)),
            fill=(20, 28, 46, round(alpha * 0.88)),
            outline=(r, g, b, round(alpha * 0.65)),
            width=2,
        )
        # Colored header strip
        hh = max(40, round(scale_ref * 0.062))
        draw.rounded_rectangle(
            [(cx, cy), (cx + cw, cy + hh)],
            radius=max(12, round(scale_ref * 0.018)),
            fill=(r, g, b, round(alpha * 0.22)),
        )
        draw.text((cx + pad, cy + round(hh * 0.22)), col_title, font=f_col_h, fill=(r, g, b, alpha))

        iy = cy + hh + round(scale_ref * 0.022)
        for item in items:
            draw.ellipse(
                [(cx + pad, iy + 8), (cx + pad + 10, iy + 18)],
                fill=(r, g, b, alpha),
            )
            for line in textwrap.wrap(item, width=wrap_w)[:2]:
                draw.text((cx + pad + 20, iy), line, font=f_item, fill=(235, 240, 248, alpha))
                lb = draw.textbbox((0, 0), line, font=f_item)
                iy += (lb[3] - lb[1]) + 6
            iy += round(scale_ref * 0.016)
            if iy > cy + ch - pad:
                break

    # Center VS badge
    if a_right > 16:
        vs_r = max(22, round(scale_ref * 0.032))
        draw.ellipse(
            [(vs_cx - vs_r, vs_cy - vs_r), (vs_cx + vs_r, vs_cy + vs_r)],
            fill=(245, 158, 11, a_right),
            outline=(15, 23, 42, a_right),
            width=3,
        )
        vb = draw.textbbox((0, 0), "VS", font=f_vs)
        draw.text(
            (vs_cx - (vb[2] - vb[0]) // 2, vs_cy - (vb[3] - vb[1]) // 2 - 2),
            "VS",
            font=f_vs,
            fill=(15, 23, 42, a_right),
        )

    return Image.alpha_composite(frame, overlay).convert("RGB")


def _compose_steps_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    visible_items: int,
    title_alpha: float,
    latest_alpha: float,
    reserve_pip_right: bool = False,
) -> Image.Image:
    """Connected workflow timeline (1 -> 2 -> 3 -> 4) illuminating step-by-step."""
    frame, overlay, draw, m = _draw_card_shell(
        backdrop,
        series_title=series_title,
        card_title=card_title,
        title_alpha=title_alpha,
        reserve_pip_right=reserve_pip_right,
    )
    scale_ref = m["scale_ref"]
    is_portrait = bool(m["is_portrait"])
    x0, y0, usable_w, y_max = m["x0"], m["y0"], m["usable_w"], m["y_max"]

    steps = bullets[:4] or ["Inicio", "Proceso", "Resultado"]
    n = len(steps)
    f_step = _load_font(max(21, round(scale_ref * (0.032 if is_portrait else 0.034))), bold=True)
    f_num = _load_font(max(20, round(scale_ref * 0.030)), bold=True)

    node_r = max(20, round(scale_ref * 0.028))
    cx = x0 + node_r + 6
    avail_h = max(160, y_max - y0)
    row_h = max(node_r * 2 + 24, avail_h // max(1, n))

    # Draw vertical spine connecting nodes
    if n > 1:
        y_first = y0 + node_r + 8
        y_last = y0 + (n - 1) * row_h + node_r + 8
        draw.line([(cx, y_first), (cx, y_last)], fill=(71, 85, 105, 160), width=max(4, round(scale_ref * 0.005)))
        if visible_items > 1:
            active_idx = min(n - 1, visible_items - 1)
            y_prog = y0 + (active_idx - 1) * row_h + node_r + 8 + round(row_h * latest_alpha)
            draw.line([(cx, y_first), (cx, min(y_last, y_prog))], fill=(245, 158, 11, 240), width=max(5, round(scale_ref * 0.006)))

    wrap_w = 24 if is_portrait else 44
    box_x = cx + node_r + round(scale_ref * 0.032)
    box_w = max(160, (x0 + usable_w) - box_x)
    for i, label in enumerate(steps):
        cy = y0 + i * row_h + node_r + 8
        is_lit = i < visible_items
        is_current = i == visible_items - 1
        alpha_f = latest_alpha if is_current else (1.0 if is_lit else 0.32)
        a = max(40, min(255, round(255 * alpha_f)))

        node_fill = (245, 158, 11, a) if is_current else ((52, 211, 153, a) if is_lit else (30, 41, 59, 180))
        draw.ellipse(
            [(cx - node_r, cy - node_r), (cx + node_r, cy + node_r)],
            fill=node_fill,
            outline=(255, 255, 255, a if is_lit else 70),
            width=2,
        )
        ns = str(i + 1)
        nb = draw.textbbox((0, 0), ns, font=f_num)
        draw.text(
            (cx - (nb[2] - nb[0]) // 2, cy - (nb[3] - nb[1]) // 2 - 2),
            ns,
            font=f_num,
            fill=(15, 23, 42, 255) if is_lit else (148, 163, 184, 220),
        )

        # Pill panel for step label
        bh = max(node_r * 2 + 8, min(row_h - 14, round(scale_ref * 0.11)))
        by = cy - bh // 2
        draw.rounded_rectangle(
            [(box_x, by), (box_x + box_w, by + bh)],
            radius=max(10, round(scale_ref * 0.015)),
            fill=(30, 41, 59, round(a * 0.78)) if is_lit else (15, 23, 42, 110),
            outline=(245, 158, 11, round(a * 0.85)) if is_current else (255, 255, 255, 35),
            width=2,
        )
        lines = textwrap.wrap(label, width=wrap_w)[:2]
        ty = by + max(10, (bh - len(lines) * round(scale_ref * 0.042)) // 2)
        for ln in lines:
            draw.text(
                (box_x + round(scale_ref * 0.025), ty),
                ln,
                font=f_step,
                fill=(248, 250, 252, a) if is_lit else (148, 163, 184, 150),
            )
            lb = draw.textbbox((0, 0), ln, font=f_step)
            ty += (lb[3] - lb[1]) + 6

    return Image.alpha_composite(frame, overlay).convert("RGB")


def _trim_words(text: str, max_chars: int) -> str:
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[:max_chars].rsplit(" ", 1)[0].rstrip(",;:-")
    return cut or clean[:max_chars]


def _compose_stat_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    card_data: dict[str, Any],
    progress: float,
    title_alpha: float,
    reserve_pip_right: bool = False,
) -> Image.Image:
    """Big animated hero KPI / statistic card with smooth visual progress bar."""
    frame, overlay, draw, m = _draw_card_shell(
        backdrop,
        series_title=series_title,
        card_title=card_title,
        title_alpha=title_alpha,
        reserve_pip_right=reserve_pip_right,
    )
    scale_ref = m["scale_ref"]
    is_portrait = bool(m["is_portrait"])
    x0, y0, usable_w, y_max = m["x0"], m["y0"], m["usable_w"], m["y_max"]

    stat_value = str(card_data.get("stat_value") or "").strip()[:18]
    if not stat_value:
        # Extract first number/percent token from card title or bullets as graceful fallback
        joined = f"{card_title} {' '.join(bullets)}"
        m_num = re.search(r"\b\d+(?:[.,]\d+)?\s*(?:%|x|×|k|m|gb|ms|km/s|h|s)?", joined, re.IGNORECASE)
        stat_value = m_num.group(0).strip() if m_num else "100%"
    stat_label = _trim_words(
        str(card_data.get("stat_label") or (bullets[0] if bullets else card_title)),
        76,
    )
    raw_pct = card_data.get("stat_percent")
    try:
        target_pct = max(8.0, min(100.0, float(raw_pct))) if raw_pct is not None else 78.0
    except (TypeError, ValueError):
        target_pct = 78.0

    # Ease-out reveal curve
    t = min(1.0, max(0.0, (progress - 0.08) / 0.50))
    eased = 1.0 - (1.0 - t) ** 3
    a_stat = max(0, min(255, round(255 * min(1.0, progress / 0.25))))

    # Animated numeric interpolation when stat starts with an integer/float
    display_val = stat_value
    m_lead = re.match(r"^([^0-9]*)(\d+(?:\.\d+)?)(.*)$", stat_value)
    if m_lead and eased < 0.99:
        prefix, num_s, suffix = m_lead.groups()
        val_f = float(num_s) * eased
        display_val = (
            f"{prefix}{val_f:.1f}{suffix}" if "." in num_s else f"{prefix}{round(val_f)}{suffix}"
        )

    f_hero = _load_font(max(56, round(scale_ref * (0.145 if is_portrait else 0.165))), bold=True)
    f_label = _load_font(max(24, round(scale_ref * 0.038)), bold=True)
    f_note = _load_font(max(20, round(scale_ref * 0.030)), bold=False)

    # Big glowing stat number
    y = y0 + round(scale_ref * 0.010)
    draw.text((x0 + 3, y + 4), display_val, font=f_hero, fill=(0, 0, 0, round(a_stat * 0.55)))
    draw.text((x0, y), display_val, font=f_hero, fill=(251, 191, 36, a_stat))
    hb = draw.textbbox((0, 0), display_val, font=f_hero)
    y += hb[3] + round(scale_ref * 0.036)

    # Animated progress bar
    bar_h = max(16, round(scale_ref * 0.026))
    bar_r = bar_h // 2
    draw.rounded_rectangle([(x0, y), (x0 + usable_w, y + bar_h)], radius=bar_r, fill=(30, 41, 59, 220))
    fill_w = max(bar_h, round(usable_w * (target_pct / 100.0) * eased))
    draw.rounded_rectangle([(x0, y), (x0 + fill_w, y + bar_h)], radius=bar_r, fill=(52, 211, 153, a_stat))
    y += bar_h + round(scale_ref * 0.034)

    # Main stat explanation + supporting points
    for line in textwrap.wrap(stat_label, width=28 if is_portrait else 44)[:2]:
        draw.text((x0, y), line, font=f_label, fill=(248, 250, 252, a_stat))
        lb = draw.textbbox((0, 0), line, font=f_label)
        y += lb[3] + 8

    extra_notes = [b for b in bullets if b.strip() and b.strip() != stat_label][:2]
    y += round(scale_ref * 0.014)
    for note in extra_notes:
        if y > y_max - 24:
            break
        for nl in textwrap.wrap(f"• {note}", width=34 if is_portrait else 54)[:2]:
            draw.text((x0, y), nl, font=f_note, fill=(203, 213, 225, a_stat))
            nb = draw.textbbox((0, 0), nl, font=f_note)
            y += nb[3] + 6

    return Image.alpha_composite(frame, overlay).convert("RGB")


_CODE_KEYWORDS: frozenset[str] = frozenset(
    {
        "def", "class", "return", "import", "from", "async", "await", "if", "else", "elif",
        "for", "while", "in", "const", "let", "var", "function", "export", "SELECT", "FROM",
        "WHERE", "docker", "git", "python", "npm", "pip", "curl", "true", "false", "None",
    }
)


def _compose_code_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    card_data: dict[str, Any],
    visible_lines: int,
    title_alpha: float,
    frame_idx: int,
    reserve_pip_right: bool = False,
) -> Image.Image:
    """Dark IDE/terminal code tutorial card revealing lines progressively with syntax tinting."""
    frame, overlay, draw, m = _draw_card_shell(
        backdrop,
        series_title=series_title,
        card_title=card_title,
        title_alpha=title_alpha,
        reserve_pip_right=reserve_pip_right,
    )
    scale_ref = m["scale_ref"]
    is_portrait = bool(m["is_portrait"])
    x0, y0, usable_w, y_max = m["x0"], m["y0"], m["usable_w"], m["y_max"]

    filename = str(card_data.get("code_filename") or "ejemplo.py").strip()[:32]
    raw_lines = card_data.get("code_lines")
    code_lines = (
        [str(x).rstrip() for x in raw_lines if str(x).strip()][:8]
        if isinstance(raw_lines, list) and raw_lines
        else [b for b in bullets if b.strip()][:6]
    ) or ["# Ejemplo práctico", "print('Hola KRONOS')"]

    # Editor chrome window
    win_top = y0
    win_bottom = min(y_max, y0 + max(240, round((y_max - y0) * 0.94)))
    bar_h = max(36, round(scale_ref * 0.052))
    draw.rounded_rectangle(
        [(x0, win_top), (x0 + usable_w, win_bottom)],
        radius=max(12, round(scale_ref * 0.018)),
        fill=(13, 17, 23, 245),
        outline=(56, 68, 86, 200),
        width=2,
    )
    draw.rounded_rectangle(
        [(x0, win_top), (x0 + usable_w, win_top + bar_h)],
        radius=max(12, round(scale_ref * 0.018)),
        fill=(22, 27, 34, 245),
    )

    # Traffic lights + filename tab
    dot_r = max(5, round(bar_h * 0.17))
    dot_y = win_top + bar_h // 2
    for idx_d, col in enumerate(((248, 113, 113), (251, 191, 36), (52, 211, 153))):
        dx = x0 + 20 + idx_d * (dot_r * 3 + 4)
        draw.ellipse([(dx - dot_r, dot_y - dot_r), (dx + dot_r, dot_y + dot_r)], fill=(*col, 240))

    f_tab = _load_font(max(15, round(scale_ref * 0.020)), mono=True)
    f_code = _load_font(max(18, round(scale_ref * (0.026 if is_portrait else 0.028))), mono=True)
    draw.text((x0 + 24 + dot_r * 10, win_top + round(bar_h * 0.25)), filename, font=f_tab, fill=(148, 163, 184, 240))

    # Syntax-tinted progressive lines
    cy = win_top + bar_h + round(scale_ref * 0.028)
    line_step = max(28, round(scale_ref * 0.044))
    max_chars = 30 if is_portrait else 54
    shown = code_lines[: max(1, visible_lines)]
    for idx_l, raw_line in enumerate(shown, start=1):
        if cy > win_bottom - line_step:
            break
        ln_txt = raw_line[:max_chars]
        # Line number gutter
        draw.text((x0 + 18, cy), f"{idx_l:02d}", font=f_code, fill=(71, 85, 105, 220))
        cx = x0 + 58
        stripped = ln_txt.lstrip()
        if stripped.startswith(("#", "//", "--")):
            draw.text((cx, cy), ln_txt, font=f_code, fill=(125, 145, 170, 235))
        else:
            for tok in re.findall(r'"[^"]*"|\'[^\']*\'|\s+|\w+|[^\s\w]+', ln_txt):
                if tok.startswith(('"', "'")):
                    col = (52, 211, 153, 250)
                elif tok in _CODE_KEYWORDS:
                    col = (167, 139, 250, 255)
                elif tok.isdigit():
                    col = (251, 191, 36, 255)
                else:
                    col = (232, 238, 246, 250)
                draw.text((cx, cy), tok, font=f_code, fill=col)
                tb = draw.textbbox((0, 0), tok, font=f_code)
                cx += tb[2] - tb[0]
        # Subtle blinking cursor at end of newest line
        if idx_l == len(shown) and (frame_idx // 10) % 2 == 0:
            draw.rectangle([(cx + 3, cy + 2), (cx + 12, cy + line_step - 10)], fill=(251, 191, 36, 230))
        cy += line_step

    return Image.alpha_composite(frame, overlay).convert("RGB")


def render_graphic_card_clip(
    *,
    output_path: Path,
    series_title: str,
    card_title: str,
    bullets: list[str],
    duration_s: float,
    width: int,
    height: int,
    fps: int = 30,
    backdrop_image: Path | None = None,
    template: CardTemplate = "bullets",
    card_data: dict[str, Any] | None = None,
    reserve_pip_right: bool = False,
    crf: int = 17,
    timeout_sec: float = 60.0,
) -> Path:
    """Render an animated educational/tutorial card clip via Pillow -> FFmpeg (0 MB VRAM)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    dur = max(1.2, float(duration_s))
    total_frames = max(fps, round(dur * fps))

    backdrop = _make_studio_backdrop(w, h, backdrop_image=backdrop_image)
    clean_bullets = [b.strip() for b in bullets if b.strip()][:4]
    data = dict(card_data or {})
    tpl: CardTemplate = template if template in ("bullets", "comparison", "steps", "stat", "code") else "bullets"

    # Compute reveal timeline items
    if tpl == "code":
        raw_cl = data.get("code_lines")
        n_items = len(raw_cl) if isinstance(raw_cl, list) and raw_cl else max(1, len(clean_bullets))
    else:
        n_items = max(1, len(clean_bullets))

    title_fade_frames = max(6, round(fps * 0.35))
    item_fade_frames = max(6, round(fps * 0.30))
    span_start = round(total_frames * 0.12)
    span_end = round(total_frames * 0.72)
    step = max(1, (span_end - span_start) // max(1, n_items))
    reveal_starts = [span_start + i * step for i in range(n_items)]

    cmd = [
        ffmpeg,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "rgb24",
        "-s",
        f"{w}x{h}",
        "-r",
        str(fps),
        "-i",
        "pipe:0",
        "-an",
        "-c:v",
        "libx264",
        "-preset",
        "fast",
        "-crf",
        str(crf),
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(dest),
    ]
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    assert proc.stdin is not None

    last_key: tuple[int, ...] | None = None
    last_bytes = b""
    try:
        for fi in range(total_frames):
            t_alpha = min(1.0, (fi + 1) / float(title_fade_frames))
            progress = fi / float(max(1, total_frames - 1))
            vis_count = sum(1 for st in reveal_starts if fi >= st)
            if vis_count > 0:
                latest_st = reveal_starts[vis_count - 1]
                b_alpha = min(1.0, (fi - latest_st + 1) / float(item_fade_frames))
            else:
                b_alpha = 1.0

            if tpl in ("comparison", "stat"):
                key: tuple[int, ...] = (round(t_alpha * 16), round(progress * 40))
            elif tpl == "code":
                key = (round(t_alpha * 16), vis_count, (fi // 10) % 2)
            else:
                key = (round(t_alpha * 20), vis_count, round(b_alpha * 20))

            if key != last_key:
                if tpl == "comparison":
                    img = _compose_comparison_frame(
                        backdrop=backdrop,
                        series_title=series_title,
                        card_title=card_title,
                        bullets=clean_bullets,
                        card_data=data,
                        progress=progress,
                        title_alpha=t_alpha,
                        reserve_pip_right=reserve_pip_right,
                    )
                elif tpl == "steps":
                    img = _compose_steps_frame(
                        backdrop=backdrop,
                        series_title=series_title,
                        card_title=card_title,
                        bullets=clean_bullets,
                        visible_items=vis_count,
                        title_alpha=t_alpha,
                        latest_alpha=b_alpha,
                        reserve_pip_right=reserve_pip_right,
                    )
                elif tpl == "stat":
                    img = _compose_stat_frame(
                        backdrop=backdrop,
                        series_title=series_title,
                        card_title=card_title,
                        bullets=clean_bullets,
                        card_data=data,
                        progress=progress,
                        title_alpha=t_alpha,
                        reserve_pip_right=reserve_pip_right,
                    )
                elif tpl == "code":
                    img = _compose_code_frame(
                        backdrop=backdrop,
                        series_title=series_title,
                        card_title=card_title,
                        bullets=clean_bullets,
                        card_data=data,
                        visible_lines=vis_count,
                        title_alpha=t_alpha,
                        frame_idx=fi,
                        reserve_pip_right=reserve_pip_right,
                    )
                else:
                    img = _compose_bullets_frame(
                        backdrop=backdrop,
                        series_title=series_title,
                        card_title=card_title,
                        bullets=clean_bullets,
                        visible_items=vis_count,
                        title_alpha=t_alpha,
                        latest_alpha=b_alpha,
                        reserve_pip_right=reserve_pip_right,
                    )
                last_bytes = img.tobytes()
                last_key = key
            proc.stdin.write(last_bytes)
        proc.stdin.close()
        stderr_out = proc.stderr.read().decode("utf-8", errors="ignore") if proc.stderr else ""
        rc = proc.wait(timeout=timeout_sec)
    except Exception as exc:
        proc.kill()
        proc.wait()
        raise MediaEngineError(f"render_graphic_card_clip failed: {exc}") from exc

    if rc != 0 or not dest.exists() or dest.stat().st_size < 1024:
        raise MediaEngineError(f"render_graphic_card_clip ffmpeg error (rc={rc}): {stderr_out[:300]}")
    return dest


def render_series_thumbnail(
    *,
    output_path: Path,
    title_es: str,
    kicker_es: str,
    aspect_ratio: Literal["16:9", "9:16"] = "16:9",
    hero_image: Path | None = None,
    presenter_image: Path | None = None,
) -> Path:
    """Generate a high-contrast YouTube (1280x720) or TikTok/Reel (1080x1920) cover PNG (0 VRAM, <0.4s)."""
    is_portrait = aspect_ratio == "9:16"
    w, h = (1080, 1920) if is_portrait else (1280, 720)
    scale_ref = w if is_portrait else h

    # 1. Background canvas from hero scene (or presenter, or dark studio gradient)
    bg_src = hero_image if (hero_image is not None and hero_image.exists()) else presenter_image
    if bg_src is not None and bg_src.exists():
        with Image.open(bg_src) as raw:
            base = _cover_resize(raw.convert("RGB"), w, h)
            base = ImageEnhance.Contrast(base).enhance(1.14)
            base = ImageEnhance.Color(base).enhance(1.12)
    else:
        base = _make_studio_backdrop(w, h)

    canvas = base.convert("RGBA")

    # 2. If BOTH presenter portrait and distinct B-roll scene exist, create crisp editorial split-blend
    if (
        presenter_image is not None
        and presenter_image.exists()
        and hero_image is not None
        and hero_image.exists()
        and presenter_image.resolve() != hero_image.resolve()
    ):
        with Image.open(presenter_image) as p_raw:
            p_rgb = p_raw.convert("RGB")
            if is_portrait:
                # Top-right floating studio portrait medallion over vibrant vertical scene
                pw = round(w * 0.42)
                ph = round(pw * 1.24)
                p_crop = _cover_resize(p_rgb, pw, ph).convert("RGBA")
                mask = Image.new("L", (pw, ph), 0)
                ImageDraw.Draw(mask).rounded_rectangle([(0, 0), (pw - 1, ph - 1)], radius=32, fill=255)
                px = w - pw - round(w * 0.06)
                py = round(h * 0.08)
                canvas.paste(p_crop, (px, py), mask)
                b_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
                ImageDraw.Draw(b_ov).rounded_rectangle(
                    [(px, py), (px + pw, py + ph)],
                    radius=32,
                    outline=(245, 158, 11, 240),
                    width=6,
                )
                canvas = Image.alpha_composite(canvas, b_ov)
            else:
                # Classic YouTube right-half presenter portrait with smooth feather seam
                pw = round(w * 0.48)
                p_crop = _cover_resize(p_rgb, pw, h).convert("RGBA")
                feather = Image.new("L", (pw, h), 255)
                fdraw = ImageDraw.Draw(feather)
                fade_w = round(pw * 0.28)
                for fx in range(fade_w):
                    val = round(255 * (0.5 - 0.5 * math.cos(math.pi * fx / max(1, fade_w))))
                    fdraw.line([(fx, 0), (fx, h)], fill=val)
                canvas.paste(p_crop, (w - pw, 0), feather)

    # 3. High-contrast cinematic dark gradient scrim for headline legibility
    scrim = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    sdraw = ImageDraw.Draw(scrim)
    if is_portrait:
        # Bottom gradient scrim on vertical Reel/TikTok cover
        scrim_top = round(h * 0.44)
        for y in range(scrim_top, h, 3):
            t = (y - scrim_top) / max(1, h - scrim_top)
            a = round(235 * (t ** 1.35))
            sdraw.rectangle([(0, y), (w, min(h, y + 3))], fill=(8, 12, 22, a))
    else:
        # Left-to-right gradient scrim on horizontal YouTube cover
        scrim_end = round(w * 0.72)
        for x in range(0, scrim_end, 3):
            t = 1.0 - (x / max(1, scrim_end))
            a = round(235 * (t ** 1.25))
            sdraw.rectangle([(x, 0), (min(w, x + 3), h)], fill=(8, 12, 22, a))
    canvas = Image.alpha_composite(canvas, scrim)

    # 4. Bold typography (kicker pill + huge high-contrast title + accent bar)
    typo = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    tdraw = ImageDraw.Draw(typo)
    f_kicker = _load_font(max(22, round(scale_ref * 0.032)), bold=True)
    f_title = _load_font(max(54, round(scale_ref * (0.095 if is_portrait else 0.110))), bold=True)

    pad_x = round(w * 0.065)
    kicker_txt = (kicker_es or "KRONOS STUDIO").strip().upper()[:24]
    kb = tdraw.textbbox((0, 0), kicker_txt, font=f_kicker)
    pill_w = (kb[2] - kb[0]) + 40
    pill_h = (kb[3] - kb[1]) + 26

    title_lines = textwrap.wrap((title_es or "Episodio KRONOS").strip().upper(), width=14 if is_portrait else 16)[:3]
    line_advances = []
    for tl in title_lines:
        tb = tdraw.textbbox((0, 0), tl, font=f_title)
        line_advances.append(tb[3] + 10)
    total_txt_h = pill_h + 26 + sum(line_advances) + 36

    start_y = (h - total_txt_h - round(h * 0.10)) if is_portrait else max(56, (h - total_txt_h) // 2)

    # Amber kicker pill with exact optically centered text
    tdraw.rounded_rectangle(
        [(pad_x, start_y), (pad_x + pill_w, start_y + pill_h)],
        radius=10,
        fill=(245, 158, 11, 255),
    )
    kx = pad_x + (pill_w - (kb[2] - kb[0])) // 2 - kb[0]
    ky = start_y + (pill_h - (kb[3] - kb[1])) // 2 - kb[1]
    tdraw.text((kx, ky), kicker_txt, font=f_kicker, fill=(15, 23, 42, 255))

    y = start_y + pill_h + 20
    for idx_t, tl in enumerate(title_lines):
        fill_col = (251, 191, 36, 255) if (idx_t == len(title_lines) - 1 and len(title_lines) > 1) else (255, 255, 255, 255)
        for dx, dy in ((0, 5), (4, 4), (-2, 4)):
            tdraw.text((pad_x + dx, y + dy), tl, font=f_title, fill=(0, 0, 0, 210))
        tdraw.text((pad_x, y), tl, font=f_title, fill=fill_col)
        y += line_advances[idx_t]

    # Clean bottom amber accent bar safely below the final line's descenders
    tdraw.rounded_rectangle(
        [(pad_x, y + 14), (pad_x + round(w * 0.24), y + 25)],
        radius=5,
        fill=(245, 158, 11, 255),
    )

    # Crisp frame border
    tdraw.rectangle([(0, 0), (w - 1, h - 1)], outline=(245, 158, 11, 120), width=4)

    final_img = Image.alpha_composite(canvas, typo).convert("RGB")
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    final_img.save(dest, "PNG", optimize=True)
    return dest
