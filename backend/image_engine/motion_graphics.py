"""0-VRAM animated graphic cards & lower-third chapter overlays for tutorials and mini-series."""

from __future__ import annotations

import subprocess
import textwrap
from pathlib import Path

from PIL import Image, ImageDraw, ImageEnhance, ImageFilter, ImageFont

from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable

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


def _load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _BOLD_FONT_CANDIDATES if bold else _REG_FONT_CANDIDATES
    for path_str in candidates:
        p = Path(path_str)
        if p.exists():
            try:
                return ImageFont.truetype(str(p), size=max(12, int(size)))
            except OSError:
                continue
    return ImageFont.load_default()


def _make_studio_backdrop(width: int, height: int, backdrop_image: Path | None = None) -> Image.Image:
    """Create a rich dark editorial backdrop (blurred tinted photo or smooth midnight gradient)."""
    if backdrop_image is not None and backdrop_image.exists():
        try:
            with Image.open(backdrop_image) as raw:
                src = raw.convert("RGB")
                # Cover crop
                sw, sh = src.size
                scale = max(width / max(sw, 1), height / max(sh, 1))
                nw, nh = max(width, round(sw * scale)), max(height, round(sh * scale))
                resized = src.resize((nw, nh), Image.Resampling.LANCZOS)
                left, top = (nw - width) // 2, (nh - height) // 2
                cropped = resized.crop((left, top, left + width, top + height))
                blurred = cropped.filter(ImageFilter.GaussianBlur(radius=max(14, width // 60)))
                return ImageEnhance.Brightness(blurred).enhance(0.32)
        except OSError:
            pass

    # Smooth vertical midnight-slate gradient with subtle warm glow
    base = Image.new("RGB", (width, height), (12, 16, 28))
    draw = ImageDraw.Draw(base)
    for y in range(0, height, 4):
        t = y / max(height - 1, 1)
        r = round(13 + 11 * t)
        g = round(17 + 14 * t)
        b = round(31 + 18 * (1.0 - abs(t - 0.5) * 1.4))
        draw.rectangle([(0, y), (width, min(height, y + 4))], fill=(r, g, b))

    # Subtle ambient accent glow in upper-right corner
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
    # Place cleanly in upper-left safe zone so bottom dynamic subtitles never collide!
    top_y = round(h * (0.09 if is_portrait else 0.065))

    tb_badge = draw.textbbox((0, 0), clean_badge, font=f_badge) if clean_badge else (0, 0, 0, 0)
    tb_title = draw.textbbox((0, 0), clean_title, font=f_title)
    text_w = max(tb_badge[2] - tb_badge[0], tb_title[2] - tb_title[0])
    box_w = min(w - pad_x * 2, text_w + round(scale_ref * 0.075))
    box_h = (tb_badge[3] - tb_badge[1]) + (tb_title[3] - tb_title[1]) + round(scale_ref * 0.048)

    # Frosted dark pill with amber left bar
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


def _compose_card_frame(
    *,
    backdrop: Image.Image,
    series_title: str,
    card_title: str,
    bullets: list[str],
    visible_bullets: int,
    title_alpha: float,
    latest_bullet_alpha: float,
) -> Image.Image:
    """Render one crisp progressive-reveal educational/tutorial card frame."""
    w, h = backdrop.size
    is_portrait = h > w
    scale_ref = w if is_portrait else h

    frame = backdrop.convert("RGBA")
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    margin_x = round(w * (0.075 if is_portrait else 0.09))
    margin_top = round(h * (0.13 if is_portrait else 0.12))
    # Reserve bottom 24% in 9:16 (and 16% in 16:9) for dynamic karaoke subtitles
    margin_bottom = round(h * (0.24 if is_portrait else 0.16))

    # Main frosted glass container
    card_rect = [(margin_x, margin_top), (w - margin_x, h - margin_bottom)]
    draw.rounded_rectangle(
        card_rect,
        radius=max(18, round(scale_ref * 0.026)),
        fill=(14, 19, 32, 208),
        outline=(255, 255, 255, 42),
        width=2,
    )

    inner_pad = round(scale_ref * 0.055)
    x0 = margin_x + inner_pad
    y = margin_top + inner_pad
    usable_w = (w - margin_x - inner_pad) - x0

    f_kicker = _load_font(max(18, round(scale_ref * 0.024)), bold=True)
    f_title = _load_font(max(34, round(scale_ref * (0.054 if is_portrait else 0.058))), bold=True)
    f_bullet = _load_font(max(24, round(scale_ref * (0.036 if is_portrait else 0.038))), bold=False)
    f_num = _load_font(max(22, round(scale_ref * 0.032)), bold=True)

    a_title = max(0, min(255, round(255 * title_alpha)))
    if series_title:
        draw.text((x0, y), series_title.upper()[:48], font=f_kicker, fill=(251, 191, 36, a_title))
        y += round(scale_ref * 0.044)

    # Wrapped card headline
    wrap_title_chars = 22 if is_portrait else 32
    for tline in textwrap.wrap(card_title.strip() or "Resumen", width=wrap_title_chars)[:3]:
        draw.text((x0, y), tline, font=f_title, fill=(248, 250, 252, a_title))
        tb = draw.textbbox((0, 0), tline, font=f_title)
        y += (tb[3] - tb[1]) + round(scale_ref * 0.016)

    # Amber accent rule
    y += round(scale_ref * 0.014)
    rule_w = round(usable_w * 0.24 * max(0.05, title_alpha))
    draw.rounded_rectangle([(x0, y), (x0 + rule_w, y + max(5, round(scale_ref * 0.007)))], radius=3, fill=(245, 158, 11, a_title))
    y += round(scale_ref * 0.045)

    # Progressive numbered bullet rows
    wrap_bullet_chars = 28 if is_portrait else 48
    badge_d = max(36, round(scale_ref * 0.050))
    for idx_b, bullet in enumerate(bullets[:4]):
        if idx_b >= visible_bullets:
            break
        b_alpha_f = latest_bullet_alpha if idx_b == visible_bullets - 1 else 1.0
        a_b = max(0, min(255, round(255 * b_alpha_f)))
        slide_dx = round((1.0 - b_alpha_f) * 24)
        bx = x0 + slide_dx

        # Numbered circle badge
        draw.ellipse(
            [(bx, y + 2), (bx + badge_d, y + 2 + badge_d)],
            fill=(245, 158, 11, a_b),
        )
        num_str = str(idx_b + 1)
        nb = draw.textbbox((0, 0), num_str, font=f_num)
        nx = bx + (badge_d - (nb[2] - nb[0])) // 2
        ny = y + 2 + (badge_d - (nb[3] - nb[1])) // 2 - 2
        draw.text((nx, ny), num_str, font=f_num, fill=(15, 23, 42, a_b))

        # Bullet text
        tx = bx + badge_d + round(scale_ref * 0.025)
        ty = y + 4
        lines_b = textwrap.wrap(bullet.strip(), width=wrap_bullet_chars)[:2]
        for bl in lines_b:
            draw.text((tx, ty), bl, font=f_bullet, fill=(226, 232, 240, a_b))
            bb = draw.textbbox((0, 0), bl, font=f_bullet)
            ty += (bb[3] - bb[1]) + round(scale_ref * 0.010)
        y = max(y + badge_d + round(scale_ref * 0.032), ty + round(scale_ref * 0.026))
        if y > h - margin_bottom - inner_pad:
            break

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
    crf: int = 17,
    timeout_sec: float = 60.0,
) -> Path:
    """Render an animated educational/tutorial card clip directly via Pillow -> FFmpeg (0 MB VRAM)."""
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    w = max(320, (int(width) // 2) * 2)
    h = max(240, (int(height) // 2) * 2)
    dur = max(1.2, float(duration_s))
    total_frames = max(fps, round(dur * fps))

    backdrop = _make_studio_backdrop(w, h, backdrop_image=backdrop_image)
    clean_bullets = [b.strip() for b in bullets if b.strip()][:4]
    n_bullets = len(clean_bullets)

    # Pre-compute frame triggers so static intervals reuse cached RGB bytes (ultra-fast ~0.8s render!)
    title_fade_frames = max(6, round(fps * 0.35))
    bullet_fade_frames = max(6, round(fps * 0.30))
    reveal_starts: list[int] = []
    if n_bullets > 0:
        span_start = round(total_frames * 0.14)
        span_end = round(total_frames * 0.72)
        step = max(1, (span_end - span_start) // max(1, n_bullets))
        reveal_starts = [span_start + i * step for i in range(n_bullets)]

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

    last_key: tuple[int, int, int] | None = None
    last_bytes = b""
    try:
        for fi in range(total_frames):
            t_alpha = min(1.0, (fi + 1) / float(title_fade_frames))
            vis_count = sum(1 for st in reveal_starts if fi >= st)
            if vis_count > 0:
                latest_st = reveal_starts[vis_count - 1]
                b_alpha = min(1.0, (fi - latest_st + 1) / float(bullet_fade_frames))
            else:
                b_alpha = 1.0
            key = (round(t_alpha * 20), vis_count, round(b_alpha * 20))
            if key != last_key:
                img = _compose_card_frame(
                    backdrop=backdrop,
                    series_title=series_title,
                    card_title=card_title,
                    bullets=clean_bullets,
                    visible_bullets=vis_count,
                    title_alpha=t_alpha,
                    latest_bullet_alpha=b_alpha,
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
