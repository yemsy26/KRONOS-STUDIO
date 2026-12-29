"""0-VRAM pixel-faithful WhatsApp viral Chat Story video renderer (Pillow + FFmpeg concat).

Renders authentic WhatsApp chat bubbles with:
- Classic beige doodle wallpaper in viral centered strip (9:16 Reels/Shorts or 16:9 YouTube) or full chat mode
- Circular character avatars on left (incoming white bubble) and right (outgoing green bubble + blue ✓✓)
- Consecutive bubble stacking when the same character sends 2–3 messages in a row
- Centered WhatsApp group system event pills ("Mike añadió a Carlos", "Carlos salió del grupo")
- Native Windows Segoe UI Emoji color rendering + smooth 30 fps pop-in slide animation
- Ultra-fast FFmpeg concat encoding capable of 1–12 minute 1080p stories in seconds at 0 GB VRAM
"""

from __future__ import annotations

import math
import re
import subprocess
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from backend.image_engine.video_utils import find_ffmpeg_executable
from backend.llm.chat_story_director import ChatCharacterSpec, ChatMessageItem

_FONT_REG_CANDIDATES = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_BOLD_CANDIDATES = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)
_FONT_EMOJI_CANDIDATES = (
    "C:/Windows/Fonts/seguiemj.ttf",
)


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _hex_to_rgb(hex_color: str, fallback: tuple[int, int, int] = (29, 136, 184)) -> tuple[int, int, int]:
    s = (hex_color or "").strip().lstrip("#")
    if len(s) == 6:
        try:
            return (int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16))
        except ValueError:
            pass
    return fallback


def _is_emoji_char(ch: str) -> bool:
    cp = ord(ch)
    return (
        0x1F300 <= cp <= 0x1FAFF
        or 0x2600 <= cp <= 0x27BF
        or cp in (0xFE0F, 0x200D)
    )


def _split_text_emoji_runs(text: str) -> list[tuple[str, bool]]:
    """Split text into contiguous normal-text runs and emoji runs for native color emoji rendering."""
    runs: list[tuple[str, bool]] = []
    buf = ""
    cur_emoji: bool | None = None
    for ch in text:
        is_em = _is_emoji_char(ch)
        if cur_emoji is None:
            cur_emoji = is_em
            buf = ch
        elif is_em == cur_emoji:
            buf += ch
        else:
            runs.append((buf, cur_emoji))
            buf = ch
            cur_emoji = is_em
    if buf and cur_emoji is not None:
        runs.append((buf, cur_emoji))
    return runs


def _measure_mixed_width(
    draw: ImageDraw.ImageDraw,
    text: str,
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
) -> int:
    total = 0.0
    for seg, is_em in _split_text_emoji_runs(text):
        fnt = emoji_font if (is_em and emoji_font is not None) else text_font
        try:
            total += draw.textlength(seg, font=fnt)
        except Exception:  # noqa: BLE001
            bb = draw.textbbox((0, 0), seg, font=fnt)
            total += max(0, bb[2] - bb[0])
    return math.ceil(total)


def _draw_mixed_line(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    text: str,
    *,
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
    fill: tuple[int, int, int],
) -> None:
    x, y = float(xy[0]), float(xy[1])
    for seg, is_em in _split_text_emoji_runs(text):
        if is_em and emoji_font is not None:
            try:
                draw.text((x, y + 7), seg, font=emoji_font, embedded_color=True)
            except TypeError:
                draw.text((x, y), seg, font=text_font, fill=fill)
            try:
                x += draw.textlength(seg, font=emoji_font)
            except Exception:  # noqa: BLE001
                bb = draw.textbbox((0, 0), seg, font=emoji_font)
                x += max(0, bb[2] - bb[0])
        else:
            draw.text((x, y), seg, font=text_font, fill=fill)
            try:
                x += draw.textlength(seg, font=text_font)
            except Exception:  # noqa: BLE001
                bb = draw.textbbox((0, 0), seg, font=text_font)
                x += max(0, bb[2] - bb[0])


def _wrap_mixed_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    max_width: int,
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
) -> list[str]:
    words = text.split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        if _measure_mixed_width(draw, cand, text_font, emoji_font) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _build_whatsapp_doodle_tile(width: int, height: int) -> Image.Image:
    """Create the iconic warm beige WhatsApp wallpaper with subtle geometric/icon doodles."""
    img = Image.new("RGB", (width, height), (236, 229, 221))
    draw = ImageDraw.Draw(img)
    ink = (223, 214, 203)
    step = 118
    for row, y in enumerate(range(-20, height + step, step)):
        x_off = (step // 2) if (row % 2 == 1) else 0
        for col, x in enumerate(range(-20 + x_off, width + step, step)):
            kind = (row * 5 + col * 3) % 6
            if kind == 0:
                # Tiny chat bubble outline
                draw.rounded_rectangle((x, y, x + 38, y + 26), radius=8, outline=ink, width=2)
                draw.polygon([(x + 6, y + 26), (x + 14, y + 26), (x + 4, y + 34)], outline=ink)
            elif kind == 1:
                # Tiny smiley circle
                draw.ellipse((x + 6, y + 4, x + 34, y + 32), outline=ink, width=2)
                draw.ellipse((x + 14, y + 13, x + 17, y + 16), fill=ink)
                draw.ellipse((x + 23, y + 13, x + 26, y + 16), fill=ink)
                draw.arc((x + 13, y + 15, x + 27, y + 26), 15, 165, fill=ink, width=2)
            elif kind == 2:
                # Tiny heart / diamond spark
                draw.polygon([(x + 20, y + 4), (x + 32, y + 18), (x + 20, y + 32), (x + 8, y + 18)], outline=ink)
            elif kind == 3:
                # Tiny phone/camera outline
                draw.rounded_rectangle((x + 4, y + 8, x + 38, y + 32), radius=5, outline=ink, width=2)
                draw.ellipse((x + 15, y + 14, x + 27, y + 26), outline=ink, width=2)
            elif kind == 4:
                # Tiny musical note / waves
                draw.ellipse((x + 8, y + 22, x + 18, y + 30), outline=ink, width=2)
                draw.line((x + 18, y + 26, x + 18, y + 6, x + 32, y + 10, x + 32, y + 22), fill=ink, width=2)
            else:
                # Tiny star burst
                cx, cy = x + 20, y + 18
                draw.line((cx - 10, cy, cx + 10, cy), fill=ink, width=2)
                draw.line((cx, cy - 10, cx, cy + 10), fill=ink, width=2)
                draw.line((cx - 6, cy - 6, cx + 6, cy + 6), fill=ink, width=2)
                draw.line((cx - 6, cy + 6, cx + 6, cy - 6), fill=ink, width=2)
    return img


def _make_circular_avatar(
    avatar_path: Path | None,
    *,
    name: str,
    color_hex: str,
    size: int,
) -> Image.Image:
    """Create a crisp anti-aliased circular RGBA avatar from an image or fallback monogram."""
    ss = size * 2
    if avatar_path is not None and avatar_path.exists():
        try:
            with Image.open(avatar_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                fitted = ImageOps.fit(rgb, (ss, ss), method=Image.Resampling.LANCZOS, centering=(0.5, 0.35))
        except OSError:
            fitted = None
    else:
        fitted = None

    if fitted is None:
        base_rgb = _hex_to_rgb(color_hex)
        fitted = Image.new("RGB", (ss, ss), base_rgb)
        d = ImageDraw.Draw(fitted)
        # Subtle inner highlight ring
        hl = tuple(min(255, c + 28) for c in base_rgb)
        d.ellipse((10, 10, ss - 10, ss - 10), outline=hl, width=6)
        initials = "".join(w[0].upper() for w in name.split()[:2]) or "?"
        fnt = _load_font(_FONT_BOLD_CANDIDATES, int(ss * 0.42))
        bb = d.textbbox((0, 0), initials, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text(((ss - tw) / 2 - bb[0], (ss - th) / 2 - bb[1]), initials, font=fnt, fill=(255, 255, 255))

    mask = Image.new("L", (ss, ss), 0)
    md = ImageDraw.Draw(mask)
    md.ellipse((2, 2, ss - 3, ss - 3), fill=255)

    out_ss = Image.new("RGBA", (ss, ss), (0, 0, 0, 0))
    out_ss.paste(fitted, (0, 0), mask)
    return out_ss.resize((size, size), Image.Resampling.LANCZOS)


def _draw_double_check(draw: ImageDraw.ImageDraw, x: int, y: int, scale: float = 1.0) -> None:
    """Draw WhatsApp crisp blue read-receipt double checkmarks (✓✓)."""
    blue = (83, 189, 235)
    w = max(2, round(2.4 * scale))
    # First check
    p1 = (x, y + round(6 * scale))
    p2 = (x + round(4.5 * scale), y + round(11 * scale))
    p3 = (x + round(13 * scale), y + round(1 * scale))
    draw.line([p1, p2, p3], fill=blue, width=w, joint="curve")
    # Second check shifted +7px right
    dx = round(7 * scale)
    q1 = (x + dx + round(1.5 * scale), y + round(8 * scale))
    q2 = (x + dx + round(4.5 * scale), y + round(11 * scale))
    q3 = (x + dx + round(13 * scale), y + round(1 * scale))
    draw.line([q1, q2, q3], fill=blue, width=w, joint="curve")


def _make_rounded_photo(photo_path: Path | None, *, width: int, height: int, radius: int = 16) -> Image.Image:
    """Fit an in-chat smartphone photo into a crisp rounded RGBA rectangle."""
    if photo_path is not None and photo_path.exists():
        try:
            with Image.open(photo_path) as im:
                rgb = ImageOps.exif_transpose(im).convert("RGB")
                fitted = ImageOps.fit(rgb, (width, height), method=Image.Resampling.LANCZOS)
        except OSError:
            fitted = None
    else:
        fitted = None

    if fitted is None:
        fitted = Image.new("RGB", (width, height), (28, 37, 46))
        d = ImageDraw.Draw(fitted)
        d.rounded_rectangle((12, 12, width - 12, height - 12), radius=12, outline=(72, 92, 108), width=3)
        fnt = _load_font(_FONT_BOLD_CANDIDATES, 26)
        label = "Foto enviada"
        bb = d.textbbox((0, 0), label, font=fnt)
        tw, th = bb[2] - bb[0], bb[3] - bb[1]
        d.text(((width - tw) // 2 - bb[0], (height - th) // 2 - bb[1]), label, font=fnt, fill=(185, 200, 212))

    mask = Image.new("L", (width, height), 0)
    md = ImageDraw.Draw(mask)
    md.rounded_rectangle((0, 0, width - 1, height - 1), radius=radius, fill=255)
    out = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    out.paste(fitted, (0, 0), mask)
    return out


def _measure_and_draw_bubble(
    canvas: Image.Image | None,
    *,
    msg: ChatMessageItem,
    char: ChatCharacterSpec,
    strip_w: int,
    y_top: int,
    avatar_size: int,
    show_tail_and_avatar: bool,
    avatar_img: Image.Image | None,
    name_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    text_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    emoji_font: ImageFont.FreeTypeFont | ImageFont.ImageFont | None,
    time_font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    y_offset_anim: int = 0,
    opacity_scale: float = 1.0,
    photo_img: Image.Image | None = None,
) -> int:
    """Measure bubble height (when `canvas` is None) or draw the WhatsApp bubble onto `canvas`."""
    probe = ImageDraw.Draw(canvas if canvas is not None else Image.new("RGB", (16, 16)))
    margin_x = max(28, int(strip_w * 0.036))
    gap_avatar = max(18, int(strip_w * 0.020))
    pad_x = 26
    pad_top = 14
    pad_bot = 16
    max_bubble_w = int(strip_w - margin_x * 2 - avatar_size - gap_avatar - 24)
    is_photo = msg.kind == "photo"
    is_voice = msg.kind == "voice_note"
    photo_w = min(max_bubble_w - 28, int(strip_w * 0.62)) if is_photo else 0
    photo_h = int(photo_w * 0.68) if is_photo else 0
    voice_bar_h = 62 if is_voice else 0
    voice_min_w = min(max_bubble_w - pad_x * 2, 430) if is_voice else 0
    max_text_w = max(240, (photo_w - 16) if is_photo else (max_bubble_w - pad_x * 2 - 20))

    display_text = f"🎙️ {msg.text_es}" if is_voice and not msg.text_es.startswith("🎙") else msg.text_es
    lines = _wrap_mixed_text(
        probe,
        display_text,
        max_width=max_text_w,
        text_font=text_font,
        emoji_font=emoji_font,
    )
    name_bb = probe.textbbox((0, 0), char.name, font=name_font)
    name_w = max(0, name_bb[2] - name_bb[0])
    name_h = max(22, name_bb[3] - name_bb[1])

    line_h = int(getattr(text_font, "size", 36) * 1.32)
    text_block_h = max(line_h, len(lines) * line_h)

    ts_bb = probe.textbbox((0, 0), msg.timestamp_label, font=time_font)
    ts_w = max(0, ts_bb[2] - ts_bb[0])
    ts_h = max(18, ts_bb[3] - ts_bb[1])
    check_w = 34 if char.side == "right" else 0
    meta_w = ts_w + check_w + 18

    line_widths = [_measure_mixed_width(probe, ln, text_font, emoji_font) for ln in lines]
    max_line_w = max(line_widths) if line_widths else 120
    last_line_w = line_widths[-1] if line_widths else 120

    # Inline timestamp on last line if it fits comfortably; otherwise tuck cleanly on right bottom
    inline_ts = (not is_photo) and ((last_line_w + meta_w + 16) <= max_text_w)
    content_w = max(
        name_w + 40,
        photo_w,
        voice_min_w,
        max_line_w,
        (last_line_w + meta_w + 16) if inline_ts else max(max_line_w, meta_w + 20),
    )
    bubble_w = min(max_bubble_w, max(260, content_w + (28 if is_photo else pad_x * 2)))
    photo_block_h = (photo_h + 14) if is_photo else 0
    voice_block_h = (voice_bar_h + 12) if is_voice else 0
    reaction_extra_h = 20 if msg.reaction_emoji else 0
    bubble_h = pad_top + name_h + 10 + photo_block_h + voice_block_h + text_block_h + (0 if inline_ts else ts_h + 6) + pad_bot

    if canvas is None:
        return max(bubble_h + reaction_extra_h, avatar_size if show_tail_and_avatar else (bubble_h + reaction_extra_h))

    y0 = y_top + y_offset_anim
    is_right = char.side == "right"
    if is_right:
        av_x = strip_w - margin_x - avatar_size
        bx1 = av_x - gap_avatar
        bx0 = bx1 - bubble_w
        fill_rgb = (217, 253, 211)  # Authentic WhatsApp outgoing light green (#D9FDD3)
    else:
        av_x = margin_x
        bx0 = av_x + avatar_size + gap_avatar
        bx1 = bx0 + bubble_w
        fill_rgb = (255, 255, 255)  # Authentic WhatsApp incoming white

    by0 = y0
    by1 = y0 + bubble_h

    layer = Image.new("RGBA", canvas.size, (0, 0, 0, 0))
    ld = ImageDraw.Draw(layer)

    # Soft bottom elevation shadow
    ld.rounded_rectangle(
        (bx0, by0 + 4, bx1, by1 + 4),
        radius=22,
        fill=(120, 114, 106, int(48 * opacity_scale)),
    )
    # Bubble body
    ld.rounded_rectangle(
        (bx0, by0, bx1, by1),
        radius=22,
        fill=(*fill_rgb, int(255 * opacity_scale)),
    )
    # Classic WhatsApp directional tail
    if show_tail_and_avatar:
        if is_right:
            ld.polygon(
                [(bx1 - 12, by1 - 24), (bx1 + 14, by1 - 2), (bx1 - 18, by1)],
                fill=(*fill_rgb, int(255 * opacity_scale)),
            )
        else:
            ld.polygon(
                [(bx0 + 12, by1 - 24), (bx0 - 14, by1 - 2), (bx0 + 18, by1)],
                fill=(*fill_rgb, int(255 * opacity_scale)),
            )

    # Sender name in signature color
    inner_x = bx0 + (14 if is_photo else pad_x)
    name_rgb = _hex_to_rgb(char.name_color_hex)
    ld.text((bx0 + pad_x, by0 + pad_top - name_bb[1]), char.name, font=name_font, fill=(*name_rgb, 255))

    # Optional in-chat smartphone photo inside the bubble
    cur_y = by0 + pad_top + name_h + 10
    if is_photo:
        draw_photo = photo_img if photo_img is not None else _make_rounded_photo(None, width=photo_w, height=photo_h)
        if draw_photo.size != (photo_w, photo_h):
            draw_photo = draw_photo.resize((photo_w, photo_h), Image.Resampling.LANCZOS)
        if opacity_scale < 0.99:
            faded_p = draw_photo.copy()
            alpha_p = faded_p.getchannel("A").point(lambda p: int(p * opacity_scale))
            faded_p.putalpha(alpha_p)
            layer.alpha_composite(faded_p, (inner_x, cur_y))
        else:
            layer.alpha_composite(draw_photo, (inner_x, cur_y))
        cur_y += photo_h + 14

    # Authentic WhatsApp voice-note player bar (`[AUDIO: ...]`) with play triangle, waveform & duration
    if is_voice:
        vn_x0 = bx0 + pad_x
        vn_x1 = bx1 - pad_x
        vn_cy = cur_y + voice_bar_h // 2
        play_r = 22
        play_cx = vn_x0 + play_r
        accent_play = (18, 140, 126, 255) if is_right else (37, 211, 102, 255)
        ld.ellipse(
            (play_cx - play_r, vn_cy - play_r, play_cx + play_r, vn_cy + play_r),
            fill=accent_play,
        )
        # Crisp white play triangle
        ld.polygon(
            [
                (play_cx - 6, vn_cy - 10),
                (play_cx - 6, vn_cy + 10),
                (play_cx + 11, vn_cy),
            ],
            fill=(255, 255, 255, 255),
        )
        dur_lbl = (msg.voice_duration_label or "0:04").strip()
        dur_bb = ld.textbbox((0, 0), dur_lbl, font=time_font)
        dur_w = max(36, dur_bb[2] - dur_bb[0])
        dur_h = max(18, dur_bb[3] - dur_bb[1])
        ld.text((vn_x1 - dur_w, vn_cy - dur_h // 2 - dur_bb[1]), dur_lbl, font=time_font, fill=(84, 101, 111, 255))

        # Waveform vertical bars + active scrubber dot
        wf_x0 = play_cx + play_r + 16
        wf_x1 = vn_x1 - dur_w - 16
        wf_span = max(80, wf_x1 - wf_x0)
        bar_step = 9
        n_bars = max(10, wf_span // bar_step)
        pattern = (0.35, 0.72, 0.95, 0.55, 0.85, 0.42, 0.98, 0.65, 0.48, 0.90, 0.60, 0.38, 0.82, 0.52)
        active_bars = int(n_bars * 0.42)
        for bi in range(n_bars):
            bx_bar = wf_x0 + bi * bar_step
            if bx_bar + 4 > wf_x1:
                break
            amp = pattern[(bi + msg.index * 3) % len(pattern)]
            half_h = max(4, int(amp * 19))
            bar_col = (83, 189, 235, 255) if bi <= active_bars else (164, 178, 186, 255)
            ld.rounded_rectangle((bx_bar, vn_cy - half_h, bx_bar + 4, vn_cy + half_h), radius=2, fill=bar_col)
        dot_x = wf_x0 + active_bars * bar_step
        ld.ellipse((dot_x - 6, vn_cy - 6, dot_x + 6, vn_cy + 6), fill=(83, 189, 235, 255))
        cur_y += voice_bar_h + 12

    # Message text lines + color emojis
    for ln in lines:
        _draw_mixed_line(
            ld,
            (bx0 + pad_x, cur_y),
            ln,
            text_font=text_font,
            emoji_font=emoji_font,
            fill=(17, 27, 33),
        )
        cur_y += line_h

    # Bottom-right timestamp + optional blue double checks
    ts_x = bx1 - pad_x - ts_w - check_w
    ts_y = by1 - pad_bot - ts_h + 2
    ld.text((ts_x, ts_y - ts_bb[1]), msg.timestamp_label, font=time_font, fill=(102, 119, 129, 255))
    if is_right:
        _draw_double_check(ld, ts_x + ts_w + 8, ts_y + 3, scale=1.15)

    # Optional floating WhatsApp reaction pill anchored cleanly at bottom-left (NEVER covers right timestamp/✓✓)
    if msg.reaction_emoji:
        rx = bx0 + 20
        ry = by1 - 6
        ld.rounded_rectangle((rx, ry + 2, rx + 50, ry + 36), radius=16, fill=(100, 100, 100, 55))
        ld.rounded_rectangle((rx, ry, rx + 50, ry + 34), radius=16, fill=(255, 255, 255, 250), outline=(224, 224, 224, 255), width=2)
        if emoji_font is not None:
            try:
                ld.text((rx + 10, ry + 4), msg.reaction_emoji[:2], font=emoji_font, embedded_color=True)
            except TypeError:
                ld.text((rx + 12, ry + 4), msg.reaction_emoji[:2], font=time_font, fill=(17, 27, 33, 255))

    # Circular avatar
    if show_tail_and_avatar and avatar_img is not None:
        av_y = by0 + 4
        if opacity_scale < 0.99:
            faded = avatar_img.copy()
            alpha = faded.getchannel("A").point(lambda p: int(p * opacity_scale))
            faded.putalpha(alpha)
            layer.alpha_composite(faded, (av_x, av_y))
        else:
            layer.alpha_composite(avatar_img, (av_x, av_y))

    canvas.alpha_composite(layer)
    return max(bubble_h + reaction_extra_h, avatar_size if show_tail_and_avatar else (bubble_h + reaction_extra_h))


def _draw_system_pill(
    canvas: Image.Image,
    *,
    text: str,
    strip_w: int,
    y_center: int,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    y_offset_anim: int = 0,
) -> None:
    """Draw a centered WhatsApp group system notification pill ('Mike añadió a Carlos')."""
    d = ImageDraw.Draw(canvas)
    bb = d.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    px, py = 26, 12
    pw, ph = min(strip_w - 80, tw + px * 2), th + py * 2
    x0 = (strip_w - pw) // 2
    y0 = y_center - ph // 2 + y_offset_anim
    d.rounded_rectangle((x0, y0 + 2, x0 + pw, y0 + ph + 2), radius=16, fill=(160, 152, 144, 70))
    d.rounded_rectangle((x0, y0, x0 + pw, y0 + ph), radius=16, fill=(247, 245, 242, 245))
    d.text(
        (x0 + (pw - tw) // 2 - bb[0], y0 + (ph - th) // 2 - bb[1]),
        text,
        font=font,
        fill=(84, 101, 111, 255),
    )


def _build_atmospheric_backdrop_frame(
    *,
    width: int,
    height: int,
    genre: str,
    phase: float,
    hero_bg_rgba: Image.Image | None = None,
) -> Image.Image:
    """Render a sleek dark atmospheric backdrop with gentle glow drift (0 VRAM, zero dead black void)."""
    palettes = {
        "horror": ((12, 10, 18), (68, 20, 34), (24, 38, 62)),
        "suspense": ((9, 13, 24), (22, 54, 92), (42, 24, 68)),
        "comedy": ((10, 20, 18), (22, 74, 58), (24, 48, 72)),
        "drama": ((18, 10, 22), (72, 24, 56), (30, 24, 58)),
        "mystery": ((12, 10, 26), (48, 28, 86), (20, 48, 72)),
    }
    base_rgb, glow1_rgb, glow2_rgb = palettes.get(genre, ((10, 14, 24), (26, 56, 88), (38, 26, 66)))

    if hero_bg_rgba is not None:
        # Subtle slow pan/zoom feel across the dimmed blurred room atmosphere
        canvas = hero_bg_rgba.copy()
    else:
        # Render fast low-res gradient + drifting dual ambient glows and upscale smoothly (~2ms!)
        gw, gh = 180, 320 if height > width else 100
        low = Image.new("RGBA", (gw, gh), (*base_rgb, 255))
        ld = ImageDraw.Draw(low)
        # Gentle sinusoidal drift across episode timeline
        cx1 = int(gw * (0.28 + 0.16 * math.sin(phase * math.tau)))
        cy1 = int(gh * (0.22 + 0.08 * math.cos(phase * math.tau)))
        r1 = int(gw * 0.72)
        ld.ellipse((cx1 - r1, cy1 - r1, cx1 + r1, cy1 + r1), fill=(*glow1_rgb, 115))

        cx2 = int(gw * (0.74 - 0.14 * math.cos(phase * math.tau * 0.8)))
        cy2 = int(gh * (0.78 - 0.07 * math.sin(phase * math.tau * 0.8)))
        r2 = int(gw * 0.68)
        ld.ellipse((cx2 - r2, cy2 - r2, cx2 + r2, cy2 + r2), fill=(*glow2_rgb, 105))
        low = low.filter(ImageFilter.GaussianBlur(radius=28))
        canvas = low.resize((width, height), Image.Resampling.BILINEAR)

    return canvas


def _truncate_clean_words(text: str, max_chars: int = 58) -> str:
    """Truncate text cleanly on a word boundary so titles NEVER cut mid-word."""
    clean = re.sub(r"\s+", " ", (text or "").strip())
    if len(clean) <= max_chars:
        return clean
    cut = clean[: max_chars + 1].rsplit(" ", 1)[0].rstrip(" ,.:;-–—")
    return cut if len(cut) >= max(8, max_chars // 2) else clean[:max_chars].rstrip()


def render_chat_story_video(
    *,
    messages: list[ChatMessageItem],
    message_durations_s: list[float],
    characters: list[ChatCharacterSpec],
    avatar_paths: dict[str, Path | None],
    output_path: Path,
    work_dir: Path,
    group_name_es: str = "El Grupo",
    aspect_ratio: Literal["9:16", "16:9"] = "9:16",
    layout_mode: Literal["viral_strip", "full_chat"] = "viral_strip",
    fps: int = 30,
    photo_paths: dict[int, Path | None] | None = None,
    story_title_es: str = "",
    genre: str = "suspense",
    part_number: int = 1,
    backdrop_photo_path: Path | None = None,
) -> dict[str, Any]:
    """Render a 1080p WhatsApp viral chat story MP4 (0 VRAM) synced to exact per-message durations."""
    if not messages:
        raise ValueError("La historia de chat no tiene mensajes para renderizar.")

    is_portrait = aspect_ratio == "9:16"
    width, height = (1080, 1920) if is_portrait else (1920, 1080)
    strip_w = width if is_portrait else 1420
    strip_x0 = (width - strip_w) // 2

    scale = 1.0 if is_portrait else 1.08
    avatar_size = int(96 * scale)
    name_font = _load_font(_FONT_BOLD_CANDIDATES, int(28 * scale))
    text_font = _load_font(_FONT_REG_CANDIDATES, int(39 * scale))
    emoji_font = _load_font(_FONT_EMOJI_CANDIDATES, int(37 * scale))
    time_font = _load_font(_FONT_REG_CANDIDATES, int(23 * scale))
    sys_font = _load_font(_FONT_BOLD_CANDIDATES, int(25 * scale))
    header_title_font = _load_font(_FONT_BOLD_CANDIDATES, int(34 * scale))
    header_sub_font = _load_font(_FONT_REG_CANDIDATES, int(22 * scale))

    char_map = {c.name: c for c in characters}
    fallback_char = characters[0]
    avatars: dict[str, Image.Image] = {
        c.name: _make_circular_avatar(
            avatar_paths.get(c.slug) or avatar_paths.get(c.name),
            name=c.name,
            color_hex=c.name_color_hex,
            size=avatar_size,
        )
        for c in characters
    }
    raw_photo_paths = photo_paths or {}
    photo_box_w = min(int(strip_w - max(28, int(strip_w * 0.036)) * 2 - avatar_size - 42) - 28, int(strip_w * 0.62))
    photo_box_h = int(photo_box_w * 0.68)
    prepared_photos: dict[int, Image.Image] = {
        m.index: _make_rounded_photo(
            raw_photo_paths.get(m.index),
            width=photo_box_w,
            height=photo_box_h,
        )
        for m in messages
        if m.kind == "photo"
    }

    # Pre-render reusable WhatsApp doodle tile + optional dimmed blurred room atmosphere (0 VRAM)
    doodle_bg = _build_whatsapp_doodle_tile(strip_w, height)
    hero_bg_rgba: Image.Image | None = None
    if backdrop_photo_path is not None and backdrop_photo_path.exists():
        try:
            with Image.open(backdrop_photo_path) as im_bg:
                bg_fit = ImageOps.fit(
                    ImageOps.exif_transpose(im_bg).convert("RGB"),
                    (width, height),
                    method=Image.Resampling.LANCZOS,
                )
                bg_blur = bg_fit.filter(ImageFilter.GaussianBlur(radius=22)).convert("RGBA")
                dim_ov = Image.new("RGBA", (width, height), (8, 11, 18, 212))
                hero_bg_rgba = Image.alpha_composite(bg_blur, dim_ov)
        except OSError:
            hero_bg_rgba = None

    badge_font = _load_font(_FONT_BOLD_CANDIDATES, int(23 * scale))
    ep_title_font = _load_font(_FONT_BOLD_CANDIDATES, int(34 * scale))
    status_font = _load_font(_FONT_REG_CANDIDATES, int(23 * scale))
    clean_ep_title = _truncate_clean_words(story_title_es or group_name_es, max_chars=48)
    total_msgs_f = float(max(1, len(messages)))

    # Cache 12 smooth atmospheric backdrop frames across the episode (ultra-fast even for 10-min videos!)
    n_bg_keyframes = 12
    cached_backdrops: list[Image.Image] = [
        _build_atmospheric_backdrop_frame(
            width=width,
            height=height,
            genre=genre,
            phase=kf / float(n_bg_keyframes),
            hero_bg_rgba=hero_bg_rgba,
        )
        for kf in range(n_bg_keyframes)
    ]

    frames_dir = work_dir / "chat_frames"
    frames_dir.mkdir(parents=True, exist_ok=True)

    # Track visible bubble stack per beat:
    # - In `viral_strip` mode: stack up to 4 consecutive micro-bursts from the same speaker;
    #   when speaker changes or a system_event fires, start a fresh crisp strip over the living backdrop!
    # - In `full_chat` mode: show a rolling window of the latest 5–6 messages inside a full phone UI.
    visible_window: list[ChatMessageItem] = []
    concat_entries: list[tuple[Path, float]] = []
    total_duration_s = 0.0
    pop_steps = 5
    pop_frame_s = 1.0 / float(fps)

    def _compose_frame(
        window: list[ChatMessageItem],
        *,
        anim_progress: float,
        msg_idx: int = 0,
        next_speaker_name: str = "",
    ) -> Image.Image:
        bg_kf_idx = int((msg_idx / total_msgs_f) * n_bg_keyframes) % n_bg_keyframes
        frame = cached_backdrops[bg_kf_idx].copy() if layout_mode == "viral_strip" else Image.new("RGBA", (width, height), (0, 0, 0, 255))
        if layout_mode == "full_chat":
            strip_img = doodle_bg.copy().convert("RGBA")
            # WhatsApp classic teal header bar
            header_h = 128 if is_portrait else 102
            hd = ImageDraw.Draw(strip_img)
            hd.rectangle((0, 0, strip_w, header_h), fill=(7, 94, 84, 255))
            hd.text((34, 22), group_name_es, font=header_title_font, fill=(255, 255, 255, 255))
            members_str = ", ".join(c.name for c in characters[:5])
            hd.text((34, 68), members_str, font=header_sub_font, fill=(210, 236, 232, 255))

            # Measure total block height to anchor smoothly
            gap_y = 18
            heights: list[int] = []
            for j, item in enumerate(window):
                if item.kind == "system_event":
                    heights.append(64)
                else:
                    c_item = char_map.get(item.speaker, fallback_char)
                    show_av = (j == 0) or (window[j - 1].kind != "message") or (window[j - 1].speaker != item.speaker)
                    heights.append(
                        _measure_and_draw_bubble(
                            None,
                            msg=item,
                            char=c_item,
                            strip_w=strip_w,
                            y_top=0,
                            avatar_size=avatar_size,
                            show_tail_and_avatar=show_av,
                            avatar_img=None,
                            name_font=name_font,
                            text_font=text_font,
                            emoji_font=emoji_font,
                            time_font=time_font,
                        )
                    )
            avail_h = height - header_h - 60
            total_h = sum(heights) + gap_y * max(0, len(heights) - 1)
            cur_y = header_h + 36 if total_h <= avail_h else (height - 40 - total_h)
            for j, item in enumerate(window):
                is_newest = j == len(window) - 1
                ease = 1.0 - (1.0 - anim_progress) ** 3
                y_anim = round((1.0 - ease) * 28) if is_newest else 0
                op = max(0.25, ease) if is_newest else 1.0
                if item.kind == "system_event":
                    _draw_system_pill(
                        strip_img,
                        text=item.text_es,
                        strip_w=strip_w,
                        y_center=cur_y + heights[j] // 2,
                        font=sys_font,
                        y_offset_anim=y_anim,
                    )
                else:
                    c_item = char_map.get(item.speaker, fallback_char)
                    show_av = (j == 0) or (window[j - 1].kind != "message") or (window[j - 1].speaker != item.speaker)
                    _measure_and_draw_bubble(
                        strip_img,
                        msg=item,
                        char=c_item,
                        strip_w=strip_w,
                        y_top=cur_y,
                        avatar_size=avatar_size,
                        show_tail_and_avatar=show_av,
                        avatar_img=avatars.get(c_item.name),
                        name_font=name_font,
                        text_font=text_font,
                        emoji_font=emoji_font,
                        time_font=time_font,
                        y_offset_anim=y_anim,
                        opacity_scale=op,
                        photo_img=prepared_photos.get(item.index),
                    )
                cur_y += heights[j] + gap_y
            frame.alpha_composite(strip_img, (strip_x0, 0))
            return frame.convert("RGB")

        # ── `viral_strip` mode: exact centered WhatsApp band on sleek black canvas (tight micro-burst stacks!) ──
        pad_band_y = 30
        gap_y = 11
        heights = []
        for j, item in enumerate(window):
            if item.kind == "system_event":
                heights.append(66)
            else:
                c_item = char_map.get(item.speaker, fallback_char)
                show_av = (j == 0) or (window[j - 1].kind != "message") or (window[j - 1].speaker != item.speaker)
                heights.append(
                    _measure_and_draw_bubble(
                        None,
                        msg=item,
                        char=c_item,
                        strip_w=strip_w,
                        y_top=0,
                        avatar_size=avatar_size,
                        show_tail_and_avatar=show_av,
                        avatar_img=None,
                        name_font=name_font,
                        text_font=text_font,
                        emoji_font=emoji_font,
                        time_font=time_font,
                    )
                )

        band_h = max(210, sum(heights) + gap_y * max(0, len(heights) - 1) + pad_band_y * 2)
        band_h = min(height - 160, band_h)
        band = doodle_bg.crop((0, 0, strip_w, band_h)).convert("RGBA")

        cur_y = (band_h - (sum(heights) + gap_y * max(0, len(heights) - 1))) // 2
        for j, item in enumerate(window):
            is_newest = j == len(window) - 1
            ease = 1.0 - (1.0 - anim_progress) ** 3
            y_anim = round((1.0 - ease) * 26) if is_newest else 0
            op = max(0.25, ease) if is_newest else 1.0
            if item.kind == "system_event":
                _draw_system_pill(
                    band,
                    text=item.text_es,
                    strip_w=strip_w,
                    y_center=cur_y + heights[j] // 2,
                    font=sys_font,
                    y_offset_anim=y_anim,
                )
            else:
                c_item = char_map.get(item.speaker, fallback_char)
                show_av = (j == 0) or (window[j - 1].kind != "message") or (window[j - 1].speaker != item.speaker)
                _measure_and_draw_bubble(
                    band,
                    msg=item,
                    char=c_item,
                    strip_w=strip_w,
                    y_top=cur_y,
                    avatar_size=avatar_size,
                    show_tail_and_avatar=show_av,
                    avatar_img=avatars.get(c_item.name),
                    name_font=name_font,
                    text_font=text_font,
                    emoji_font=emoji_font,
                    time_font=time_font,
                    y_offset_anim=y_anim,
                    opacity_scale=op,
                    photo_img=prepared_photos.get(item.index),
                )
            cur_y += heights[j] + gap_y

        band_y0 = (height - band_h) // 2
        # Soft accent borders + crisp glassmorphic HUD composited via transparent RGBA layer
        hud_ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
        fd = ImageDraw.Draw(hud_ov)
        accent_map = {
            "horror": (224, 72, 86),
            "suspense": (64, 178, 240),
            "comedy": (56, 206, 152),
            "drama": (236, 118, 178),
            "mystery": (162, 134, 246),
        }
        acc_rgb = accent_map.get(genre, (64, 178, 240))
        fd.rectangle((strip_x0, max(0, band_y0 - 4), strip_x0 + strip_w, band_y0), fill=(*acc_rgb, 185))
        fd.rectangle((strip_x0, band_y0 + band_h, strip_x0 + strip_w, min(height, band_y0 + band_h + 4)), fill=(*acc_rgb, 135))
        frame.alpha_composite(band, (strip_x0, band_y0))

        # Top clean original series header (positioned cleanly in FB/Reels safe area above the chat strip!)
        if is_portrait and band_y0 > 240:
            ep_badge = f"EPISODIO {part_number} · FICCIÓN EN CHAT" if part_number >= 1 else "HISTORIA DE FICCIÓN"
            bb_k = fd.textbbox((0, 0), ep_badge, font=badge_font)
            kw, kh = bb_k[2] - bb_k[0], bb_k[3] - bb_k[1]
            kx0 = (width - (kw + 48)) // 2
            ky0 = max(148, min(band_y0 - 185, 255))
            fd.rounded_rectangle(
                (kx0, ky0, kx0 + kw + 48, ky0 + kh + 22),
                radius=20,
                fill=(12, 16, 26, 175),
                outline=(*acc_rgb, 220),
                width=2,
            )
            fd.text((kx0 + 24 - bb_k[0], ky0 + 11 - bb_k[1]), ep_badge, font=badge_font, fill=(246, 249, 255, 255))

            title_y = ky0 + kh + 38
            bb_t = fd.textbbox((0, 0), clean_ep_title, font=ep_title_font)
            tw = bb_t[2] - bb_t[0]
            tx = (width - tw) // 2
            fd.text((tx + 2, title_y + 2), clean_ep_title, font=ep_title_font, fill=(0, 0, 0, 180))
            fd.text((tx, title_y), clean_ep_title, font=ep_title_font, fill=(248, 250, 255, 250))

            # Sleek thin story-progress bar under title
            bar_w = int(width * 0.52)
            bar_x0 = (width - bar_w) // 2
            bar_y0 = title_y + (bb_t[3] - bb_t[1]) + 24
            prog_frac = min(1.0, max(0.03, (msg_idx + 1) / total_msgs_f))
            fd.rounded_rectangle((bar_x0, bar_y0, bar_x0 + bar_w, bar_y0 + 7), radius=4, fill=(255, 255, 255, 48))
            fd.rounded_rectangle((bar_x0, bar_y0, bar_x0 + max(14, int(bar_w * prog_frac)), bar_y0 + 7), radius=4, fill=(*acc_rgb, 240))

        # Bottom live typing/group status pill (safely above Facebook Reels caption zone!)
        bot_space = height - (band_y0 + band_h)
        if is_portrait and bot_space > 200:
            dots = "." * ((msg_idx % 3) + 1)
            status_txt = (
                f"{next_speaker_name} está escribiendo{dots}"
                if next_speaker_name
                else f"{group_name_es} · Historia original de ficción"
            )
            bb_s = fd.textbbox((0, 0), status_txt, font=status_font)
            sw, sh = bb_s[2] - bb_s[0], bb_s[3] - bb_s[1]
            sx0 = (width - (sw + 48)) // 2
            sy0 = min(height - 320, band_y0 + band_h + 42)
            fd.rounded_rectangle(
                (sx0, sy0, sx0 + sw + 48, sy0 + sh + 22),
                radius=20,
                fill=(12, 16, 26, 168),
                outline=(255, 255, 255, 64),
                width=1,
            )
            fd.text((sx0 + 24 - bb_s[0], sy0 + 11 - bb_s[1]), status_txt, font=status_font, fill=(228, 236, 246, 245))

        frame.alpha_composite(hud_ov)

        return frame.convert("RGB")

    for idx, msg in enumerate(messages):
        dur_s = max(0.38, float(message_durations_s[idx]) if idx < len(message_durations_s) else 1.8)
        if layout_mode == "viral_strip":
            if (
                msg.kind == "message"
                and visible_window
                and visible_window[-1].kind == "message"
                and visible_window[-1].speaker == msg.speaker
                and len(visible_window) < 4
            ):
                visible_window = [*visible_window, msg]
            else:
                visible_window = [msg]
        else:
            visible_window = [*visible_window, msg][-6:]

        next_spk = ""
        if idx + 1 < len(messages) and messages[idx + 1].kind != "system_event":
            next_spk = messages[idx + 1].speaker

        # Smooth 5-frame pop-in animation (~0.17s) + crisp hold frame for exact spoken duration
        anim_total_s = 0.0
        for step_i in range(pop_steps):
            prog = (step_i + 1) / float(pop_steps + 1)
            pop_img = _compose_frame(visible_window, anim_progress=prog, msg_idx=idx, next_speaker_name=next_spk)
            pop_path = frames_dir / f"m{idx:04d}_p{step_i}.png"
            pop_img.save(pop_path, compress_level=1)
            concat_entries.append((pop_path, pop_frame_s))
            anim_total_s += pop_frame_s

        hold_s = max(0.20, dur_s - anim_total_s)
        hold_img = _compose_frame(visible_window, anim_progress=1.0, msg_idx=idx, next_speaker_name=next_spk)
        hold_path = frames_dir / f"m{idx:04d}_hold.png"
        hold_img.save(hold_path, compress_level=1)
        concat_entries.append((hold_path, hold_s))
        total_duration_s += anim_total_s + hold_s

    # Write FFmpeg concat demuxer script (repeating final frame per FFmpeg concat spec)
    concat_file = work_dir / "chat_frames.ffconcat"
    lines_out = ["ffconcat version 1.0"]
    for img_p, seg_d in concat_entries:
        safe_p = str(img_p.resolve()).replace("\\", "/").replace("'", "'\\''")
        lines_out.append(f"file '{safe_p}'")
        lines_out.append(f"duration {seg_d:.4f}")
    if concat_entries:
        last_safe = str(concat_entries[-1][0].resolve()).replace("\\", "/").replace("'", "'\\''")
        lines_out.append(f"file '{last_safe}'")
    concat_file.write_text("\n".join(lines_out) + "\n", encoding="utf-8")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = find_ffmpeg_executable()
    cmd = [
        ffmpeg_bin,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "concat",
        "-safe",
        "0",
        "-i",
        str(concat_file),
        "-vf",
        f"fps={fps},format=yuv420p",
        "-c:v",
        "libx264",
        "-preset",
        "veryfast",
        "-crf",
        "19",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600, check=False)
    if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 2048:
        err = (proc.stderr or proc.stdout or "ffmpeg chat render failed").strip()[:300]
        raise RuntimeError(f"Error renderizando Historia de Chat: {err}")

    return {
        "rendered": True,
        "width": width,
        "height": height,
        "fps": fps,
        "duration_s": round(total_duration_s, 3),
        "message_count": len(messages),
        "photo_count": len(prepared_photos),
    }


def render_chat_story_thumbnail(
    *,
    output_path: Path,
    title_es: str,
    hook_quote_es: str,
    speaker: ChatCharacterSpec,
    avatar_path: Path | None = None,
    hero_photo_path: Path | None = None,
    genre: str = "suspense",
    part_number: int = 1,
    aspect_ratio: Literal["9:16", "16:9"] = "9:16",
    timestamp_label: str = "02:07",
) -> Path:
    """Render a high-CTR, Facebook-brand-safe 0-VRAM PNG cover for a Chat Story."""
    is_portrait = aspect_ratio == "9:16"
    w, h = (1080, 1920) if is_portrait else (1280, 720)

    # Rich dramatic backdrop (blurred hero in-chat photo or genre palette)
    palette = {
        "horror": ((28, 8, 12), (220, 46, 62)),
        "suspense": ((12, 18, 34), (56, 189, 248)),
        "comedy": ((14, 30, 22), (52, 211, 153)),
        "drama": ((32, 12, 28), (244, 114, 182)),
        "mystery": ((18, 14, 34), (167, 139, 250)),
    }
    bg_dark, accent_rgb = palette.get(genre, ((14, 20, 32), (52, 211, 153)))

    if hero_photo_path is not None and hero_photo_path.exists():
        try:
            with Image.open(hero_photo_path) as im:
                bg = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)
                bg = bg.filter(ImageFilter.GaussianBlur(radius=14))
                dark_ov = Image.new("RGBA", (w, h), (*bg_dark, 178))
                canvas = Image.alpha_composite(bg.convert("RGBA"), dark_ov)
        except OSError:
            canvas = _build_atmospheric_backdrop_frame(width=w, height=h, genre=genre, phase=0.15)
    else:
        canvas = _build_atmospheric_backdrop_frame(width=w, height=h, genre=genre, phase=0.15)

    cover_ov = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    d = ImageDraw.Draw(cover_ov)
    # Original fiction brand-safe kicker badge (NEVER uses trademarked "WhatsApp" brand name!)
    kicker_map = {
        "horror": "TERROR SUAVE · FICCIÓN",
        "suspense": "MISTERIO EN CHAT · FICCIÓN",
        "comedy": "COMEDIA EN CHAT · FICCIÓN",
        "drama": "HISTORIA EN CHAT · FICCIÓN",
        "mystery": "MISTERIO NOCTURNO · FICCIÓN",
    }
    kicker = (
        f"EPISODIO {part_number} · {kicker_map.get(genre, 'HISTORIA EN CHAT')}"
        if part_number >= 2
        else kicker_map.get(genre, "HISTORIA EN CHAT · FICCIÓN")
    )
    k_font = _load_font(_FONT_BOLD_CANDIDATES, 31 if is_portrait else 27)
    k_bb = d.textbbox((0, 0), kicker, font=k_font)
    kw, kh = k_bb[2] - k_bb[0], k_bb[3] - k_bb[1]
    pad_kx, pad_ky = 32, 14
    kx0 = (w - (kw + pad_kx * 2)) // 2
    ky0 = int(h * (0.14 if is_portrait else 0.08))
    d.rounded_rectangle((kx0, ky0, kx0 + kw + pad_kx * 2, ky0 + kh + pad_ky * 2), radius=24, fill=(*accent_rgb, 245))
    d.text((kx0 + pad_kx - k_bb[0], ky0 + pad_ky - k_bb[1]), kicker, font=k_font, fill=(10, 14, 20, 255))

    # Big bold title with adaptive sizing (up to 3 full lines -> NEVER cuts off words!)
    clean_title_up = _truncate_clean_words(title_es, max_chars=72).upper()
    chosen_sz = 72 if is_portrait else 60
    t_font = _load_font(_FONT_BOLD_CANDIDATES, chosen_sz)
    title_lines = _wrap_mixed_text(d, clean_title_up, max_width=int(w * 0.86), text_font=t_font, emoji_font=None)
    if len(title_lines) > 3:
        chosen_sz = 56 if is_portrait else 48
        t_font = _load_font(_FONT_BOLD_CANDIDATES, chosen_sz)
        title_lines = _wrap_mixed_text(d, clean_title_up, max_width=int(w * 0.88), text_font=t_font, emoji_font=None)[:3]
    elif len(title_lines) == 3:
        chosen_sz = 62 if is_portrait else 52
        t_font = _load_font(_FONT_BOLD_CANDIDATES, chosen_sz)
        title_lines = _wrap_mixed_text(d, clean_title_up, max_width=int(w * 0.88), text_font=t_font, emoji_font=None)[:3]

    ty = ky0 + kh + pad_ky * 2 + (42 if is_portrait else 24)
    t_line_h = int(chosen_sz * 1.18)
    for tl in title_lines:
        bb = d.textbbox((0, 0), tl, font=t_font)
        tw = bb[2] - bb[0]
        tx = (w - tw) // 2
        d.text((tx + 4, ty + 4), tl, font=t_font, fill=(0, 0, 0, 190))
        d.text((tx, ty), tl, font=t_font, fill=(255, 255, 255, 255))
        ty += t_line_h
    canvas.alpha_composite(cover_ov)

    # Foreground viral teaser chat bubble using the EXACT opening speaker & real clock timestamp
    strip_w = int(w * (0.94 if is_portrait else 0.82))
    strip_h = 330 if is_portrait else 255
    band = _build_whatsapp_doodle_tile(strip_w, strip_h).convert("RGBA")
    av_sz = 108 if is_portrait else 92
    av_img = _make_circular_avatar(avatar_path, name=speaker.name, color_hex=speaker.name_color_hex, size=av_sz)
    teaser_msg = ChatMessageItem(
        index=0,
        kind="message",
        speaker=speaker.name,
        text_es=hook_quote_es,
        timestamp_label=timestamp_label or "02:07",
    )
    nf = _load_font(_FONT_BOLD_CANDIDATES, 30 if is_portrait else 26)
    tf = _load_font(_FONT_REG_CANDIDATES, 42 if is_portrait else 36)
    ef = _load_font(_FONT_EMOJI_CANDIDATES, 40 if is_portrait else 34)
    tmf = _load_font(_FONT_REG_CANDIDATES, 24 if is_portrait else 20)
    bh = _measure_and_draw_bubble(
        None,
        msg=teaser_msg,
        char=speaker,
        strip_w=strip_w,
        y_top=0,
        avatar_size=av_sz,
        show_tail_and_avatar=True,
        avatar_img=None,
        name_font=nf,
        text_font=tf,
        emoji_font=ef,
        time_font=tmf,
    )
    _measure_and_draw_bubble(
        band,
        msg=teaser_msg,
        char=speaker,
        strip_w=strip_w,
        y_top=max(18, (strip_h - bh) // 2),
        avatar_size=av_sz,
        show_tail_and_avatar=True,
        avatar_img=av_img,
        name_font=nf,
        text_font=tf,
        emoji_font=ef,
        time_font=tmf,
    )
    # Round corners of teaser WhatsApp strip
    band_mask = Image.new("L", (strip_w, strip_h), 0)
    ImageDraw.Draw(band_mask).rounded_rectangle((0, 0, strip_w - 1, strip_h - 1), radius=28, fill=255)
    rounded_band = Image.new("RGBA", (strip_w, strip_h), (0, 0, 0, 0))
    rounded_band.paste(band, (0, 0), band_mask)

    bx = (w - strip_w) // 2
    by = ty + (64 if is_portrait else 34)
    by = min(by, h - strip_h - 48)
    canvas.alpha_composite(rounded_band, (bx, by))

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG")
    return output_path
