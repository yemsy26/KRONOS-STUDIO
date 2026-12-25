"""Cinematic 1080p TV Game-Show & Viral Challenge video renderer (0 VRAM CPU Pillow + FFmpeg).

Renders every round with:
- Smooth 30 fps Ken Burns motion over real photorealistic `Z-Image-Turbo` scenes (zero flat 2D shaders!)
- Strict Facebook Reels / TikTok safe-zone layout (all HUD cards & timer strictly above y=1260 in 9:16)
- Difficulty badge (`NIVEL 1/3 · FÁCIL` -> `EXPERTO`), glossy dark translucent option cards (`A / B / C`)
- Exact second-by-second visual countdown (`5..4..3..2..1`) + animated color-shifting progress bar
- Vivid emerald green answer reveal highlight + crisp explanation banner
- Automatic high-CTR YouTube / Reels PNG cover thumbnail (`render_challenge_thumbnail`)
"""

from __future__ import annotations

import subprocess
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageDraw, ImageFilter, ImageFont, ImageOps

from backend.image_engine.motion_engine import render_ken_burns_clip
from backend.image_engine.video_utils import find_ffmpeg_executable
from backend.llm.challenge_director import ChallengeRound

_FONT_REG = (
    "C:/Windows/Fonts/segoeui.ttf",
    "C:/Windows/Fonts/arial.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
)
_FONT_BOLD = (
    "C:/Windows/Fonts/segoeuib.ttf",
    "C:/Windows/Fonts/arialbd.ttf",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
)

_DIFF_COLORS: dict[str, tuple[int, int, int]] = {
    "FÁCIL": (16, 185, 129),    # emerald
    "MEDIO": (245, 158, 11),    # amber
    "DIFÍCIL": (249, 115, 22),  # orange
    "EXPERTO": (239, 68, 68),   # crimson
}


def _load_font(candidates: tuple[str, ...], size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _wrap_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    *,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    max_width: int,
) -> list[str]:
    words = (text or "").split()
    if not words:
        return [""]
    lines: list[str] = []
    cur = words[0]
    for w in words[1:]:
        cand = f"{cur} {w}"
        bb = draw.textbbox((0, 0), cand, font=font)
        if (bb[2] - bb[0]) <= max_width:
            cur = cand
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _draw_centered_text(
    draw: ImageDraw.ImageDraw,
    *,
    cx: int,
    y: int,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
    fill: tuple[int, int, int, int],
    shadow: bool = True,
) -> int:
    bb = draw.textbbox((0, 0), text, font=font)
    tw, th = bb[2] - bb[0], bb[3] - bb[1]
    x = cx - tw // 2 - bb[0]
    if shadow:
        draw.text((x + 3, y + 3 - bb[1]), text, font=font, fill=(0, 0, 0, 195))
    draw.text((x, y - bb[1]), text, font=font, fill=fill)
    return th


def _render_round_hud_overlay(
    *,
    width: int,
    height: int,
    rnd: ChallengeRound,
    total_rounds: int,
    phase: Literal["setup", "countdown", "reveal"],
    countdown_num: int = 0,
    countdown_total: int = 5,
    output_png: Path,
) -> Path:
    """Render a transparent 1080p RGBA TV-show HUD overlay (Facebook Reels safe zone compliant)."""
    is_portrait = height > width
    ov = Image.new("RGBA", (width, height), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Smooth seamless top readability scrim fading cleanly to 0 (zero horizontal band seam!)
    scrim_h = int(height * (0.68 if is_portrait else 0.76))
    for y in range(0, scrim_h, 4):
        frac = y / float(max(1, scrim_h))
        alpha = int((185 if is_portrait else 160) * ((1.0 - frac) ** 1.35))
        if alpha > 0:
            d.rectangle((0, y, width, min(height, y + 4)), fill=(8, 12, 20, alpha))

    cx = width // 2
    pad_x = int(width * (0.065 if is_portrait else 0.11))
    card_w = width - pad_x * 2
    diff_rgb = _DIFF_COLORS.get(rnd.difficulty_es, (245, 158, 11))

    # 1. Top Level & Category Pill
    pill_y = int(height * (0.062 if is_portrait else 0.055))
    pill_font = _load_font(_FONT_BOLD, 30 if is_portrait else 26)
    pill_txt = f"NIVEL {rnd.index}/{total_rounds} · {rnd.difficulty_es} · {rnd.badge_es}"
    pbb = d.textbbox((0, 0), pill_txt, font=pill_font)
    pw, ph = pbb[2] - pbb[0], pbb[3] - pbb[1]
    px0 = cx - (pw + 54) // 2
    d.rounded_rectangle(
        (px0, pill_y, px0 + pw + 54, pill_y + ph + 26),
        radius=26,
        fill=(12, 16, 26, 228),
        outline=(*diff_rgb, 245),
        width=3,
    )
    d.text((px0 + 27 - pbb[0], pill_y + 13 - pbb[1]), pill_txt, font=pill_font, fill=(255, 255, 255, 255))

    # 2. Bold Question Panel (top safe zone)
    q_font = _load_font(_FONT_BOLD, 48 if is_portrait else 44)
    q_lines = _wrap_text(d, rnd.question_screen_es, font=q_font, max_width=card_w - 56)[:3]
    q_line_h = int((48 if is_portrait else 44) * 1.24)
    q_box_y = pill_y + ph + 48
    q_box_h = len(q_lines) * q_line_h + 44
    d.rounded_rectangle(
        (pad_x, q_box_y, pad_x + card_w, q_box_y + q_box_h),
        radius=26,
        fill=(10, 14, 24, 215),
        outline=(255, 255, 255, 42),
        width=2,
    )
    cur_y = q_box_y + 22
    for ln in q_lines:
        _draw_centered_text(d, cx=cx, y=cur_y, text=ln, font=q_font, fill=(255, 255, 255, 255))
        cur_y += q_line_h

    # 3. Option Cards (`A / B / C` or `VERDADERO / FALSO`) — strictly inside Reels safe zone (y < 1220!)
    opt_y = q_box_y + q_box_h + (28 if is_portrait else 24)
    if rnd.options:
        opt_font = _load_font(_FONT_BOLD, 34 if is_portrait else 30)
        opt_h = 84 if is_portrait else 70
        opt_gap = 16 if is_portrait else 14
        for oi, opt_txt in enumerate(rnd.options[:3]):
            is_winner = phase == "reveal" and rnd.correct_option_index == oi
            is_dimmed = phase == "reveal" and rnd.correct_option_index is not None and rnd.correct_option_index != oi
            if is_winner:
                bg = (16, 185, 129, 242)
                border = (167, 243, 208, 255)
                txt_fill = (6, 24, 18, 255)
            elif is_dimmed:
                bg = (12, 16, 26, 130)
                border = (148, 163, 184, 55)
                txt_fill = (148, 163, 184, 170)
            else:
                bg = (15, 21, 35, 218)
                border = (255, 255, 255, 75)
                txt_fill = (248, 250, 252, 255)

            d.rounded_rectangle(
                (pad_x, opt_y, pad_x + card_w, opt_y + opt_h),
                radius=20,
                fill=bg,
                outline=border,
                width=4 if is_winner else 2,
            )
            obb = d.textbbox((0, 0), opt_txt, font=opt_font)
            oh = obb[3] - obb[1]
            d.text(
                (pad_x + 30 - obb[0], opt_y + (opt_h - oh) // 2 - obb[1]),
                opt_txt,
                font=opt_font,
                fill=txt_fill,
            )
            if is_winner:
                # Crisp vector check badge on right (zero missing-glyph boxes in any font!)
                br = 22
                bcx = pad_x + card_w - 42
                bcy = opt_y + opt_h // 2
                d.ellipse((bcx - br, bcy - br, bcx + br, bcy + br), fill=(6, 78, 59, 255))
                d.line(
                    [(bcx - 10, bcy + 1), (bcx - 3, bcy + 9), (bcx + 11, bcy - 8)],
                    fill=(236, 253, 245, 255),
                    width=5,
                    joint="curve",
                )
            opt_y += opt_h + opt_gap

    # 4. Dynamic Countdown Timer (`5..1` + color-shifting progress bar) OR Reveal Solution Banner
    # Kept strictly <= y=1240 in 9:16 so Facebook Reels bottom caption & right buttons NEVER overlap!
    zone_y = min(opt_y + 22, int(height * (0.595 if is_portrait else 0.72)))
    if phase == "countdown" and countdown_num > 0:
        frac = countdown_num / float(max(1, countdown_total))
        t_rgb = (16, 185, 129) if frac > 0.55 else ((245, 158, 11) if frac > 0.25 else (239, 68, 68))
        # Circular glowing countdown dial
        r = 68 if is_portrait else 56
        cy = zone_y + r
        d.ellipse((cx - r - 8, cy - r - 8, cx + r + 8, cy + r + 8), fill=(*t_rgb, 70))
        d.ellipse((cx - r, cy - r, cx + r, cy + r), fill=(10, 14, 24, 240), outline=(*t_rgb, 255), width=7)
        num_font = _load_font(_FONT_BOLD, 74 if is_portrait else 62)
        _draw_centered_text(
            d,
            cx=cx,
            y=cy - (38 if is_portrait else 32),
            text=str(countdown_num),
            font=num_font,
            fill=(255, 255, 255, 255),
            shadow=False,
        )
        # Sleek countdown bar underneath
        bar_y = cy + r + 24
        bar_h = 18
        d.rounded_rectangle((pad_x, bar_y, pad_x + card_w, bar_y + bar_h), radius=9, fill=(15, 23, 42, 210))
        fill_w = max(24, int(card_w * frac))
        d.rounded_rectangle((pad_x, bar_y, pad_x + fill_w, bar_y + bar_h), radius=9, fill=(*t_rgb, 245))

    elif phase == "reveal":
        ans_font = _load_font(_FONT_BOLD, 40 if is_portrait else 36)
        ans_lines = _wrap_text(d, f"RESPUESTA: {rnd.answer_short_es}", font=ans_font, max_width=card_w - 52)[:2]
        ans_lh = int((40 if is_portrait else 36) * 1.22)
        box_h = len(ans_lines) * ans_lh + 44
        d.rounded_rectangle(
            (pad_x, zone_y, pad_x + card_w, zone_y + box_h),
            radius=24,
            fill=(6, 78, 59, 240),
            outline=(52, 211, 153, 255),
            width=4,
        )
        ry = zone_y + 22
        for al in ans_lines:
            _draw_centered_text(d, cx=cx, y=ry, text=al, font=ans_font, fill=(236, 253, 245, 255))
            ry += ans_lh

    output_png.parent.mkdir(parents=True, exist_ok=True)
    ov.save(output_png, format="PNG", compress_level=1)
    return output_png


def render_challenge_round_clip(
    *,
    scene_image_path: Path,
    rnd: ChallengeRound,
    total_rounds: int,
    setup_s: float,
    countdown_s: int,
    reveal_s: float,
    output_path: Path,
    work_dir: Path,
    width: int = 1080,
    height: int = 1920,
    fps: int = 30,
) -> dict[str, Any]:
    """Render one complete 1080p cinematic challenge round (Ken Burns scene + live HUD + 5..1 timer + reveal)."""
    work_dir.mkdir(parents=True, exist_ok=True)
    setup_d = max(1.5, float(setup_s))
    cd_n = max(3, min(7, int(countdown_s)))
    reveal_d = max(2.2, float(reveal_s))
    total_d = round(setup_d + float(cd_n) + reveal_d, 3)

    # 1. Silky 30 fps Ken Burns background clip from photorealistic Z-Image-Turbo scene
    bg_clip = work_dir / f"r{rnd.index:02d}_bg.mp4"
    motions = ("zoom_in", "pan_right", "zoom_out", "pan_left")
    render_ken_burns_clip(
        image_path=scene_image_path,
        output_path=bg_clip,
        duration_s=total_d,
        width=width,
        height=height,
        fps=fps,
        motion=motions[(rnd.index - 1) % len(motions)],
    )

    # 2. Generate crisp transparent RGBA HUD overlays (setup + cd_N..1 + reveal)
    overlays: list[tuple[Path, float, float]] = []
    p_setup = _render_round_hud_overlay(
        width=width,
        height=height,
        rnd=rnd,
        total_rounds=total_rounds,
        phase="setup",
        output_png=work_dir / f"r{rnd.index:02d}_setup.png",
    )
    overlays.append((p_setup, 0.0, setup_d))

    cd_start = setup_d
    for step_i in range(cd_n):
        num = cd_n - step_i
        t0 = cd_start + float(step_i)
        t1 = cd_start + float(step_i + 1)
        p_cd = _render_round_hud_overlay(
            width=width,
            height=height,
            rnd=rnd,
            total_rounds=total_rounds,
            phase="countdown",
            countdown_num=num,
            countdown_total=cd_n,
            output_png=work_dir / f"r{rnd.index:02d}_cd{num}.png",
        )
        overlays.append((p_cd, t0, t1))

    rev_start = cd_start + float(cd_n)
    p_rev = _render_round_hud_overlay(
        width=width,
        height=height,
        rnd=rnd,
        total_rounds=total_rounds,
        phase="reveal",
        output_png=work_dir / f"r{rnd.index:02d}_reveal.png",
    )
    overlays.append((p_rev, rev_start, total_d + 0.1))

    # 3. Single-pass FFmpeg overlay composition (0 VRAM, ~2-4s per round!)
    ffmpeg_bin = find_ffmpeg_executable()
    cmd = [ffmpeg_bin, "-hide_banner", "-loglevel", "error", "-y", "-i", str(bg_clip)]
    for ov_path, _t0, _t1 in overlays:
        cmd.extend(["-i", str(ov_path)])

    filter_parts: list[str] = []
    prev_label = "[0:v]"
    for idx_ov, (_ov_path, t0, t1) in enumerate(overlays, start=1):
        out_label = f"[v{idx_ov}]" if idx_ov < len(overlays) else "[vout]"
        filter_parts.append(
            f"{prev_label}[{idx_ov}:v]overlay=0:0:enable='between(t,{t0:.3f},{t1:.3f})'{out_label}"
        )
        prev_label = out_label

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[vout]",
            "-r",
            str(fps),
            "-pix_fmt",
            "yuv420p",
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
    )
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=180, check=False)
    if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 2048:
        err = (proc.stderr or proc.stdout or "ffmpeg challenge round failed").strip()[:280]
        raise RuntimeError(f"Error renderizando ronda {rnd.index}: {err}")

    return {
        "round_index": rnd.index,
        "duration_s": total_d,
        "countdown_start_s": round(cd_start, 3),
        "reveal_start_s": round(rev_start, 3),
    }


def render_challenge_thumbnail(
    *,
    output_path: Path,
    title_es: str,
    hook_question_es: str,
    hero_image_path: Path | None,
    badge_es: str = "RETO VIRAL",
    aspect_ratio: Literal["9:16", "16:9"] = "9:16",
) -> Path:
    """Render a high-CTR 0-VRAM Facebook Reels / YouTube PNG cover for `Reto Viral Pro`."""
    is_portrait = aspect_ratio == "9:16"
    w, h = (1080, 1920) if is_portrait else (1280, 720)

    if hero_image_path is not None and hero_image_path.exists():
        try:
            with Image.open(hero_image_path) as im:
                bg = ImageOps.fit(ImageOps.exif_transpose(im).convert("RGB"), (w, h), method=Image.Resampling.LANCZOS)
                bg = bg.filter(ImageFilter.GaussianBlur(radius=3))
                scrim = Image.new("RGBA", (w, h), (10, 14, 24, 150))
                canvas = Image.alpha_composite(bg.convert("RGBA"), scrim)
        except OSError:
            canvas = Image.new("RGBA", (w, h), (12, 18, 32, 255))
    else:
        canvas = Image.new("RGBA", (w, h), (12, 18, 32, 255))

    d = ImageDraw.Draw(canvas)
    cx = w // 2
    # Crimson/amber top kicker pill
    k_font = _load_font(_FONT_BOLD, 34 if is_portrait else 28)
    kicker = f"{badge_es.upper()} · 5 SEGUNDOS"
    kbb = d.textbbox((0, 0), kicker, font=k_font)
    kw, kh = kbb[2] - kbb[0], kbb[3] - kbb[1]
    kx0 = cx - (kw + 60) // 2
    ky0 = int(h * (0.14 if is_portrait else 0.10))
    d.rounded_rectangle((kx0, ky0, kx0 + kw + 60, ky0 + kh + 26), radius=26, fill=(245, 158, 11, 250))
    d.text((kx0 + 30 - kbb[0], ky0 + 13 - kbb[1]), kicker, font=k_font, fill=(14, 18, 26, 255))

    # Huge white headline
    t_font = _load_font(_FONT_BOLD, 78 if is_portrait else 66)
    t_lines = _wrap_text(d, title_es.upper(), font=t_font, max_width=int(w * 0.86))[:2]
    ty = ky0 + kh + (62 if is_portrait else 38)
    t_lh = int((78 if is_portrait else 66) * 1.18)
    for tl in t_lines:
        _draw_centered_text(d, cx=cx, y=ty, text=tl, font=t_font, fill=(255, 255, 255, 255))
        ty += t_lh

    # Foreground question card
    q_font = _load_font(_FONT_BOLD, 44 if is_portrait else 36)
    q_w = int(w * 0.86)
    q_lines = _wrap_text(d, hook_question_es, font=q_font, max_width=q_w - 60)[:3]
    q_lh = int((44 if is_portrait else 36) * 1.24)
    q_h = len(q_lines) * q_lh + 56
    qx0 = (w - q_w) // 2
    qy0 = min(ty + (68 if is_portrait else 38), h - q_h - 60)
    d.rounded_rectangle(
        (qx0, qy0, qx0 + q_w, qy0 + q_h),
        radius=28,
        fill=(10, 14, 24, 232),
        outline=(52, 211, 153, 255),
        width=4,
    )
    cy = qy0 + 28
    for ql in q_lines:
        _draw_centered_text(d, cx=cx, y=cy, text=ql, font=q_font, fill=(248, 250, 252, 255))
        cy += q_lh

    output_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.convert("RGB").save(output_path, format="PNG")
    return output_path
