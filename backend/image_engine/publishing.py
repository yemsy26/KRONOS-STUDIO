"""Local publishing copies. Masters remain the only inputs to edits and continuations."""

from __future__ import annotations

import asyncio
import json
import math
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
from fractions import Fraction
from pathlib import Path
from typing import Any, Literal

from PIL import Image, ImageEnhance, ImageFilter, ImageOps

from backend.image_engine.video_utils import find_ffmpeg_executable

Profile = Literal["vertical", "feed", "square", "landscape", "web"]
PROFILES = {
    "vertical": ("Reels · TikTok · Shorts", 1080, 1920),
    "feed": ("Instagram · Facebook", 1080, 1350),
    "square": ("Cuadrado", 1080, 1080),
    "landscape": ("YouTube · Horizontal", 1920, 1080),
    "web": ("Web", 0, 0),
}


def _plain(prompt: str) -> str:
    prompt = re.sub(r'"[^"]*"|“[^”]*”|«[^»]*»', "", prompt)
    return "".join(c for c in unicodedata.normalize("NFD", prompt.lower()) if not unicodedata.combining(c))


def export_only(prompt: str) -> bool:
    text = _plain(prompt).strip()
    text = re.sub(r"^por favor[ ,]+", "", text)
    direct = re.match(r"^(?:exporta|descarga)(?:r|lo|la|me)?\b", text)
    convert = re.match(
        r"^(?:(?:optimiza|prepara)(?:lo|la)? para|convierte(?:lo|la)? a) "
        r"(?:(?:mi|la|las|una) )?(?:pagina web|webp?|redes sociales|instagram|facebook|"
        r"tik\s*tok|reels?|shorts?|you\s*tube|9:16|16:9|1:1|4:5)\b", text
    )
    return bool(direct or convert) and not re.search(
        r"\b(?:genera|crea|anima|agrega|anade|ponle|quita|cambia|redobla|convierte a video|"
        r"(?:con|sin) (?:audio|musica|sonido|voz|subtitulos?))\b", text
    )


def requested_media(prompt: str) -> str | None:
    text = _plain(prompt)
    if re.search(r"\b(?:video|clip|mp4)\b", text):
        return "video"
    if re.search(r"\b(?:imagen|foto|fotografia|jpg|png)\b", text):
        return "image"
    return None


def targets(prompt: str, *, video: bool, size: tuple[int, int] = (0, 0)) -> list[str]:
    text = _plain(prompt)
    if re.search(r"\b(?:sin exportar|solo (?:el )?original|no exportes)\b", text):
        return []
    result = []
    text = re.sub(r"\byou\s*tube\s+shorts?\b|\bshorts? (?:de |para )?youtube\b", "reels", text)
    text = re.sub(r"\b(?:reels?|historias?|stories) (?:de |para )?(?:instagram|facebook)\b|"
                  r"\b(?:instagram|facebook) (?:reels?|stories)\b", "reels", text)
    vertical = re.search(r"\b(?:tik\s*tok|reels?|stories)\b|\b(?:para|un|en formato) shorts?\b|^shorts?\b", text)
    youtube = re.search(r"\byou\s*tube\b", text)
    feed = re.search(r"\b(?:instagram|facebook|feed|linkedin)\b", text)
    social = re.search(r"\b(?:redes sociales|para (?:mis |las )?redes|social media)\b", text)
    explicit = export_only(prompt) or re.search(r"\bexporta\w*\b", text)
    if vertical:
        result.append("vertical")
    if youtube:
        result.append("landscape")
    if feed:
        result.append("feed")
    web = re.search(r"\b(?:web|webp|website|blog|landing page|sitio online)\b", text.replace("camara web", ""))
    if result or social or explicit:
        ratios = [key for key, pattern in (
            ("vertical", r"\b(?:9:16|vertical)\b"), ("landscape", r"\b(?:16:9|horizontal)\b"),
            ("square", r"\b(?:1:1|cuadrad[oa])\b"), ("feed", r"\b4:5\b")
        ) if re.search(pattern, text)]
        if ratios and len(result) <= 1:
            result = ratios
        if not result and (social or not web):
            w, h = size
            result.append("landscape" if w > h else "square" if w == h and w else
                          "vertical" if video or (h and w / h < 0.7) else "feed")
    if web:
        result.append("web")
    return list(dict.fromkeys(result))


def export_path(root: Path, asset: dict[str, Any], profile: str) -> Path:
    if profile not in PROFILES or not re.fullmatch(r"[a-zA-Z0-9_-]+", asset["id"]):
        raise ValueError("Perfil o archivo inválido.")
    ext = "mp4" if asset["asset_type"] == "video" else "webp" if profile == "web" else "jpg"
    path = (root / "exports" / f"{asset['id']}_{profile}.{ext}").resolve()
    if root.resolve() not in path.parents:
        raise ValueError("Ruta de exportación inválida.")
    return path


def _size(profile: str, w: int, h: int, video: bool) -> tuple[int, int]:
    if profile != "web":
        return PROFILES[profile][1:]
    scale = min(1.0, (1280 if video else 1600) / max(w, h))
    step = 2 if video else 1
    return tuple(max(step, round(n * scale / step) * step) for n in (w, h))


def _fit(sw: int, sh: int, w: int, h: int) -> bool:
    # Trim only codec alignment margins such as 1920x1088 -> 1920x1080.
    return abs((sw * h) / (sh * w) - 1) < 0.012


def _image(src: Path, dest: Path, profile: str) -> dict:
    with Image.open(src) as original:
        im = ImageOps.exif_transpose(original).convert("RGBA")
    w, h = _size(profile, *im.size, False)
    if profile == "web":
        im.thumbnail((w, h), Image.Resampling.LANCZOS)
        im.save(dest, "WEBP", quality=83, method=5)
    else:
        base = Image.new("RGB", im.size, "white")
        base.paste(im, mask=im.getchannel("A"))
        if _fit(*base.size, w, h):
            im = ImageOps.fit(base, (w, h), Image.Resampling.LANCZOS)
        else:
            bg = ImageOps.fit(base, (w // 4, h // 4)).filter(ImageFilter.GaussianBlur(12))
            im = ImageEnhance.Brightness(bg).enhance(0.6).resize((w, h))
            fg = ImageOps.contain(base, (w, h), Image.Resampling.LANCZOS)
            im.paste(fg, ((w - fg.width) // 2, (h - fg.height) // 2))
        im.save(dest, "JPEG", quality=92, optimize=True, progressive=True, subsampling=0)
    return {"width": im.width, "height": im.height}


def _probe(path: Path) -> dict:
    cmd = [shutil.which("ffprobe") or "ffprobe", "-v", "error", "-show_entries",
           "stream=codec_type,codec_name,width,height,pix_fmt,avg_frame_rate,duration:format=duration",
           "-of", "json", str(path)]
    info = json.loads(subprocess.check_output(cmd, stderr=subprocess.PIPE, timeout=20))
    streams = info["streams"]
    video = next((s for s in streams if s["codec_type"] == "video"), None)
    if not video:
        raise ValueError("Falta la pista de video.")
    return {**video, "seconds": float(video.get("duration") or info["format"]["duration"]),
            "audio": next((s["codec_name"] for s in streams if s["codec_type"] == "audio"), None)}


def _filters(sw: int, sh: int, w: int, h: int, fps: str, web: bool) -> str:
    if web:
        graph = f"[0:v]scale={w}:{h}:flags=lanczos"
    elif _fit(sw, sh, w, h):
        graph = (f"[0:v]scale={w}:{h}:force_original_aspect_ratio=increase:"
                 f"force_divisible_by=2:flags=lanczos,crop={w}:{h}")
    else:
        # Blur a small background, then place the complete frame above it.
        graph = (f"[0:v]split[base][front];[base]scale={w//4}:{h//4}:force_original_aspect_ratio=increase,"
                 f"crop={w//4}:{h//4},boxblur=12:2,eq=brightness=-0.14,scale={w}:{h},setsar=1[bg];"
                 f"[front]scale={w}:{h}:force_original_aspect_ratio=decrease:force_divisible_by=2:"
                 "flags=lanczos,setsar=1[fg];[bg][fg]overlay=(W-w)/2:(H-h)/2:shortest=1")
    return graph + f",setsar=1,fps={fps},format=yuv420p[out]"


async def _video(src: Path, dest: Path, profile: str) -> dict:
    meta = await asyncio.to_thread(_probe, src)
    sw, sh = meta["width"], meta["height"]
    w, h = _size(profile, sw, sh, True)
    rate = Fraction(meta["avg_frame_rate"])
    web = profile == "web"
    if rate <= 0 or not math.isfinite(meta["seconds"]):
        raise ValueError("Duración o frecuencia de video inválida.")
    fps = min(rate, 30) if web else min(rate, 60) if profile == "landscape" else Fraction(30)
    graph = _filters(sw, sh, w, h, str(fps), web)
    quality, limit, buffer = (25, "3500k", "7000k") if web else (19, "12M", "24M")
    codecs = ("libx264",) if os.getenv("CUDA_VISIBLE_DEVICES") == "-1" else ("h264_nvenc", "libx264")
    for codec in codecs:
        encoder = (["-preset", "p5", "-rc", "vbr", "-cq", str(quality), "-b:v", "0"]
                   if codec == "h264_nvenc" else ["-preset", "fast", "-crf", str(quality), "-threads", "4"])
        cmd = [find_ffmpeg_executable(), "-v", "error", "-nostdin", "-y", "-i", str(src),
               "-filter_complex_threads", "3", "-filter_complex", graph, "-map", "[out]",
               "-map", "0:a:0?", "-map_metadata", "-1", "-map_chapters", "-1",
               "-c:v", codec, *encoder, "-profile:v", "high", "-g", str(max(1, round(float(fps) * 2))),
               "-maxrate", limit, "-bufsize", buffer, "-c:a", "aac", "-ar", "48000", "-ac", "2",
               "-b:a", "128k" if web else "192k", "-movflags", "+faststart", str(dest)]
        proc = await asyncio.create_subprocess_exec(*cmd, stderr=asyncio.subprocess.PIPE)
        try:
            _, err = await asyncio.wait_for(proc.communicate(), timeout=max(90, meta["seconds"] * 6))
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if proc.returncode:
            if codec == "h264_nvenc":
                continue
            raise RuntimeError(err.decode(errors="replace")[-400:])
        out = await asyncio.to_thread(_probe, dest)
        if ((out["width"], out["height"]) != (w, h) or out["codec_name"] != "h264"
                or out["pix_fmt"] != "yuv420p" or out["audio"] != ("aac" if meta["audio"] else None)
                or abs(out["seconds"] - meta["seconds"]) > 1 / float(fps) + 0.002):
            raise ValueError("La copia no conservó el formato, las pistas o la duración.")
        return {"width": w, "height": h, "fps": float(fps), "encoder": codec}


async def prepare_export(root: Path, asset: dict[str, Any], profile: str) -> dict:
    src = (root / asset["file_path"]).resolve()
    if root.resolve() not in src.parents or not src.is_file():
        raise FileNotFoundError("No se encontró el original.")
    path = export_path(root, asset, profile)
    path.parent.mkdir(exist_ok=True)
    if path.is_file() and path.stat().st_size and path.stat().st_mtime_ns >= src.stat().st_mtime_ns:
        if asset["asset_type"] == "video":
            meta = await asyncio.to_thread(_probe, path)
            details = {"width": meta["width"], "height": meta["height"]}
        else:
            with Image.open(path) as im:
                details = {"width": im.width, "height": im.height}
    else:
        with tempfile.TemporaryDirectory(dir=path.parent) as temp:
            dest = Path(temp) / path.name
            if asset["asset_type"] == "video":
                details = await _video(src, dest, profile)
            else:
                details = await asyncio.to_thread(_image, src, dest, profile)
            dest.replace(path)
    return {**details, "profile": profile, "label": PROFILES[profile][0],
            "format": path.suffix[1:].upper(), "size_bytes": path.stat().st_size,
            "url": f"/api/assets/{asset['id']}/exports/{profile}"}
