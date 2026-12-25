"""Fast autonomous video post-editing without re-rendering Wan 2.2 (V3.7).

Supports instant chat commands over an existing video (attached or latest in chat):
- Strip audio losslessly (`-c:v copy -an`)
- Re-dub / change voice, dialogue, music, or Foley (`audio_plan -> TTS/Foley/LipSync -> -14 LUFS`)
- Upscale to HD/1080p (`2xNomosUni SPAN fp16` preserving audio)
- Burn clean cinema-grade ASS subtitles via FFmpeg `libass` (from quoted text, saved dialogue timeline,
  or offline CPU `faster-whisper-base` transcription).
"""

from __future__ import annotations

import asyncio
import json
import re
import subprocess
import tempfile
from pathlib import Path
from typing import Any

from pydantic import BaseModel, Field

from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable

_NEW_CREATION_BLOCKERS: tuple[str, ...] = (
    "crea un video",
    "crea una escena",
    "crea una imagen",
    "genera un video",
    "genera una escena",
    "genera una imagen",
    "haz un video",
    "hazme un video",
    "haz una escena",
    "haz una imagen",
    "hazme una imagen",
    "nuevo video",
    "nueva escena",
    "otra escena",
    "siguiente toma",
    "continua la escena",
    "continúa la escena",
    "dibuja ",
    "create a video",
    "generate a video",
    "make a video",
    "new video",
    "new scene",
)

_STRIP_AUDIO_CUES: tuple[str, ...] = (
    "quítale el audio",
    "quitale el audio",
    "quita el audio",
    "quitar el audio",
    "quitarle el audio",
    "elimina el audio",
    "eliminar el audio",
    "borra el audio",
    "borrar el audio",
    "quítale el sonido",
    "quitale el sonido",
    "quita el sonido",
    "quitar el sonido",
    "elimina el sonido",
    "borra el sonido",
    "silencia el video",
    "silencia este video",
    "siléncialo",
    "silencialo",
    "mutea",
    "déjalo mudo",
    "dejalo mudo",
    "déjalo sin audio",
    "dejalo sin audio",
    "déjalo sin sonido",
    "dejalo sin sonido",
    "hazlo mudo",
    "remove audio",
    "strip audio",
    "mute video",
    "mute this",
)

_VOICE_CHANGE_CUES: tuple[str, ...] = (
    "cámbiale la voz",
    "cambiale la voz",
    "cambia la voz",
    "cambiar la voz",
    "cambiarle la voz",
    "otra voz",
    "nueva voz",
    "voz diferente",
    "redobla",
    "redóblalo",
    "redoblalo",
    "doblaje",
    "ponle voz",
    "ponle una voz",
    "ponle voces",
    "agrégale voz",
    "agregale voz",
    "añádele voz",
    "anadele voz",
    "ponle narración",
    "ponle narracion",
    "ponle un narrador",
    "ponle una narradora",
    "ponle narrador",
    "cambia al narrador",
    "cambia la narración",
    "cambia la narracion",
    "cambia el diálogo",
    "cambia el dialogo",
    "cámbiale el diálogo",
    "cambiale el dialogo",
    "cambia lo que dice",
    "haz que diga",
    "que ahora diga",
    "change voice",
    "change the voice",
    "redub",
    "add voiceover",
    "add narration",
)

_AUDIO_REPLACE_CUES: tuple[str, ...] = (
    "ponle música",
    "ponle musica",
    "agrégale música",
    "agregale musica",
    "añádele música",
    "anadele musica",
    "cámbiale la música",
    "cambiale la musica",
    "cambia la música",
    "cambia la musica",
    "ponle banda sonora",
    "cámbiale el audio",
    "cambiale el audio",
    "cambia el audio",
    "cambiar el audio",
    "cambiarle el audio",
    "cámbiale el sonido",
    "cambiale el sonido",
    "cambia el sonido",
    "cambiar el sonido",
    "ponle audio",
    "agrégale audio",
    "agregale audio",
    "añádele audio",
    "anadele audio",
    "ponle sonido",
    "agrégale sonido",
    "agregale sonido",
    "quita la voz y deja",
    "quítale la voz y deja",
    "quitale la voz y deja",
    "sin voz solo",
    "sin voces solo",
    "deja solo el ambiente",
    "deja solo la música",
    "deja solo la musica",
    "solo música",
    "solo musica",
    "solo foley",
    "add music",
    "replace audio",
    "change audio",
)

_FOLEY_ONLY_CUES: tuple[str, ...] = (
    "quita la voz",
    "quítale la voz",
    "quitale la voz",
    "sin voz",
    "sin voces",
    "solo ambiente",
    "solo el ambiente",
    "solo foley",
    "solo sonido ambiente",
    "solo música",
    "solo musica",
    "sin diálogo",
    "sin dialogo",
    "no voice",
    "remove voice",
)

_MUSIC_CUES: tuple[str, ...] = (
    "música",
    "musica",
    "banda sonora",
    "soundtrack",
    "instrumental",
    "orquesta",
    "piano",
    "guitarra",
    "melodía",
    "melodia",
    "music",
    "score",
)

_UPSCALE_1080P_CUES: tuple[str, ...] = (
    "súbelo a 1080",
    "subelo a 1080",
    "sube a 1080",
    "subir a 1080",
    "subirlo a 1080",
    "súbelo a hd",
    "subelo a hd",
    "sube a hd",
    "sube a full hd",
    "súbelo a full hd",
    "subelo a full hd",
    "sube la resolución",
    "sube la resolucion",
    "mejora la resolución",
    "mejora la resolucion",
    "mejora a 1080",
    "reescala",
    "reescálalo",
    "reescalalo",
    "escala a 1080",
    "a 1080p",
    "en 1080p",
    "a full hd",
    "upscale",
)

_SUBTITLE_CUES: tuple[str, ...] = (
    "subtítulos",
    "subtitulos",
    "subtítulo",
    "subtitulo",
    "subtitula",
    "subtitúlalo",
    "subtitulalo",
    "ponle texto abajo",
    "subtitles",
    "captions",
)

_NO_SUBTITLE_CUES: tuple[str, ...] = (
    "sin subtítulos",
    "sin subtitulos",
    "no subtitles",
    "quita los subtítulos",
    "quita los subtitulos",
)

_PURE_MUTE_RE = re.compile(
    r"^(?:solo\s+|d[eé]jalo\s+|hazlo\s+|el\s+video\s+)?(?:sin\s+(?:audio|sonido)|mudo|muted|silencio)[.,!?\s]*$"
)
_QUOTED_LINE_RE = re.compile(r'"([^"]{2,260})"|«([^»]{2,260})»|“([^”]{2,260})”')
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?…])\s+")


class VideoPostEditIntent(BaseModel):
    """Structured plan of fast post-edit operations over an existing video (zero Wan 2.2 re-render)."""

    is_post_edit: bool = False
    strip_audio: bool = False
    replace_audio: bool = False
    wants_voice_change: bool = False
    wants_music: bool = False
    wants_foley_only: bool = False
    upscale_1080p: bool = False
    add_subtitles: bool = False
    explicit_subtitle_texts: list[str] = Field(default_factory=list)
    summary_es: str = ""


class SubtitleCue(BaseModel):
    """One timed caption line rendered onto a video via FFmpeg libass."""

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    text: str = Field(min_length=1, max_length=320)


class WordCue(BaseModel):
    """Single word-level timestamp for dynamic social-media karaoke subtitles."""

    start_s: float = Field(ge=0.0)
    end_s: float = Field(gt=0.0)
    word: str = Field(min_length=1)


def extract_quoted_texts(prompt: str) -> list[str]:
    """Return all non-empty quoted phrases from `prompt` in order."""
    out: list[str] = []
    for match in _QUOTED_LINE_RE.finditer(prompt or ""):
        txt = (match.group(1) or match.group(2) or match.group(3) or "").strip()
        if txt:
            out.append(txt)
    return out


def detect_video_post_edit_intent(
    user_prompt: str,
    *,
    has_video_context: bool,
) -> VideoPostEditIntent:
    """Detect whether `user_prompt` asks for fast video post-editing rather than Wan 2.2 rendering."""
    raw = (user_prompt or "").strip()
    if not has_video_context or not raw:
        return VideoPostEditIntent(is_post_edit=False)

    low = f" {raw.lower()} "
    if any(blocker in low for blocker in _NEW_CREATION_BLOCKERS):
        return VideoPostEditIntent(is_post_edit=False)

    short_pure_mute = bool(_PURE_MUTE_RE.match(raw.lower()))
    strip_audio = short_pure_mute or any(cue in low for cue in _STRIP_AUDIO_CUES)
    wants_voice_change = any(cue in low for cue in _VOICE_CHANGE_CUES)
    wants_audio_replace = any(cue in low for cue in _AUDIO_REPLACE_CUES)
    wants_foley_only = any(cue in low for cue in _FOLEY_ONLY_CUES)
    wants_music = any(cue in low for cue in _MUSIC_CUES)
    replace_audio = wants_voice_change or wants_audio_replace

    if replace_audio:
        strip_audio = False

    upscale_1080p = any(cue in low for cue in _UPSCALE_1080P_CUES)
    has_no_sub = any(cue in low for cue in _NO_SUBTITLE_CUES)
    add_subtitles = (not has_no_sub) and any(cue in low for cue in _SUBTITLE_CUES)

    if not (strip_audio or replace_audio or upscale_1080p or add_subtitles):
        return VideoPostEditIntent(is_post_edit=False)

    explicit_subs = extract_quoted_texts(raw) if (add_subtitles and not replace_audio) else []

    ops: list[str] = []
    if strip_audio:
        ops.append("quitar audio")
    if replace_audio:
        if wants_voice_change and wants_music:
            ops.append("cambiar voz y música")
        elif wants_voice_change:
            ops.append("cambiar voz/doblaje")
        elif wants_music:
            ops.append("agregar/cambiar música")
        elif wants_foley_only:
            ops.append("dejar solo sonido ambiente")
        else:
            ops.append("reemplazar audio")
    if upscale_1080p:
        ops.append("reescalar a 1080p")
    if add_subtitles:
        ops.append("subtítulos limpios")

    return VideoPostEditIntent(
        is_post_edit=True,
        strip_audio=strip_audio,
        replace_audio=replace_audio,
        wants_voice_change=wants_voice_change,
        wants_music=wants_music,
        wants_foley_only=wants_foley_only,
        upscale_1080p=upscale_1080p,
        add_subtitles=add_subtitles,
        explicit_subtitle_texts=explicit_subs,
        summary_es=" + ".join(ops),
    )


def strip_audio_from_video(
    *,
    video_path: Path,
    output_path: Path,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Losslessly remove all audio streams from `video_path` (`-c:v copy -an`)."""
    src = Path(video_path)
    dst = Path(output_path)
    if not src.exists() or src.stat().st_size == 0:
        raise FileNotFoundError(f"Video file missing or empty: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-i",
        str(src),
        "-c:v",
        "copy",
        "-an",
        "-movflags",
        "+faststart",
        str(dst),
    ]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        dst.unlink(missing_ok=True)
        raise MediaEngineError("Tiempo agotado al quitar audio del video.") from exc

    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size < 512:
        dst.unlink(missing_ok=True)
        err = (proc.stderr or proc.stdout or "sin salida válida").strip()
        raise MediaEngineError(f"ffmpeg falló al quitar audio: {err}")

    return {"stripped": True, "output_path": dst, "size_bytes": dst.stat().st_size}


def _escape_ass_text(text: str) -> str:
    cleaned = re.sub(r"\s+", " ", (text or "").strip())
    return cleaned.replace("\\", r"\\").replace("{", r"\{").replace("}", r"\}")


def wrap_subtitle_text(text: str, *, max_chars_per_line: int = 42) -> str:
    """Wrap subtitle text cleanly into at most 2 balanced lines using ASS `\\N` breaks."""
    cleaned = _escape_ass_text(text)
    if len(cleaned) <= max_chars_per_line:
        return cleaned
    words = cleaned.split(" ")
    if len(words) <= 1:
        return cleaned
    # Split near visual midpoint so both lines look balanced (cinema standard)
    target = len(cleaned) / 2.0
    best_idx = 1
    best_diff = float("inf")
    running = 0
    for idx in range(1, len(words)):
        running += len(words[idx - 1]) + (1 if idx > 1 else 0)
        diff = abs(running - target)
        if diff < best_diff:
            best_diff = diff
            best_idx = idx
    line1 = " ".join(words[:best_idx]).strip()
    line2 = " ".join(words[best_idx:]).strip()
    return f"{line1}\\N{line2}" if line2 else line1


def _format_ass_time(seconds: float) -> str:
    total_cs = max(0, round(float(seconds) * 100))
    cs = total_cs % 100
    total_s = total_cs // 100
    s = total_s % 60
    total_m = total_s // 60
    m = total_m % 60
    h = total_m // 60
    return f"{h}:{m:02d}:{s:02d}.{cs:02d}"


def build_subtitles_from_texts(
    texts: list[str],
    *,
    duration_s: float,
    max_chunk_chars: int = 78,
) -> list[SubtitleCue]:
    """Convert raw phrases into evenly timed, readable cinema subtitle cues."""
    chunks: list[str] = []
    for raw in texts:
        cleaned = re.sub(r"\s+", " ", (raw or "").strip())
        if not cleaned:
            continue
        sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(cleaned) if s.strip()]
        for sent in sentences:
            if len(sent) <= max_chunk_chars:
                chunks.append(sent)
            else:
                words = sent.split(" ")
                mid = max(1, len(words) // 2)
                chunks.append(" ".join(words[:mid]))
                chunks.append(" ".join(words[mid:]))
    if not chunks:
        return []

    dur = max(1.0, float(duration_s))
    pad_start = min(0.2, dur * 0.04)
    pad_end = min(0.15, dur * 0.03)
    usable = max(0.6, dur - pad_start - pad_end)
    weights = [max(4, len(c)) for c in chunks]
    total_w = float(sum(weights))

    cues: list[SubtitleCue] = []
    cursor = pad_start
    for idx, (chunk, weight) in enumerate(zip(chunks, weights, strict=True)):
        span = usable * (weight / total_w)
        end_t = dur - pad_end if idx == len(chunks) - 1 else min(dur - pad_end, cursor + span)
        end_t = max(cursor + 0.35, end_t)
        cues.append(SubtitleCue(start_s=round(cursor, 3), end_s=round(end_t, 3), text=chunk))
        cursor = end_t
    return cues


def build_subtitles_from_dialogue_timeline(
    timeline: list[dict[str, Any]],
    *,
    duration_s: float,
    max_chunk_chars: int = 82,
) -> list[SubtitleCue]:
    """Convert saved `audio_dialogue_lines` (`start_s`, `end_s`, `text`) into clean subtitle cues."""
    dur = max(1.0, float(duration_s))
    cues: list[SubtitleCue] = []
    for row in timeline:
        if not isinstance(row, dict):
            continue
        txt = re.sub(r"\s+", " ", str(row.get("text") or "").strip())
        if not txt:
            continue
        try:
            start_s = max(0.0, float(row.get("start_s", 0.0)))
            end_s = float(row.get("end_s", start_s + 2.0))
        except (TypeError, ValueError):
            continue
        end_s = min(dur, max(start_s + 0.45, end_s))
        if start_s >= dur:
            continue
        if len(txt) <= max_chunk_chars:
            cues.append(SubtitleCue(start_s=round(start_s, 3), end_s=round(end_s, 3), text=txt))
        else:
            words = txt.split(" ")
            mid = max(1, len(words) // 2)
            half_t = start_s + (end_s - start_s) * 0.5
            cues.append(
                SubtitleCue(start_s=round(start_s, 3), end_s=round(half_t, 3), text=" ".join(words[:mid]))
            )
            cues.append(
                SubtitleCue(start_s=round(half_t, 3), end_s=round(end_s, 3), text=" ".join(words[mid:]))
            )
    cues.sort(key=lambda c: c.start_s)
    return cues


def build_ass_document(
    cues: list[SubtitleCue],
    *,
    width: int,
    height: int,
) -> str:
    """Render cinema-grade `.ass` subtitle script scaled proportionally to `(width, height)`."""
    w = max(320, int(width))
    h = max(240, int(height))
    is_portrait = h > w
    font_size = max(24, round((w if is_portrait else h) * (0.050 if is_portrait else 0.052)))
    outline = max(2, round(font_size * 0.065))
    shadow = max(1, round(font_size * 0.045))
    margin_v = max(34, round(h * (0.085 if is_portrait else 0.065)))
    margin_lr = max(32, round(w * 0.06))
    max_chars = 28 if is_portrait else 42

    lines = [
        "[Script Info]",
        "Title: KRONOS STUDIO Clean Subtitles",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Cinema,Arial,{font_size},&H00FFFFFF,&H000000FF,&H00121212,&H78000000,"
            f"0,0,0,0,100,100,0.4,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]
    for cue in cues:
        start_ts = _format_ass_time(cue.start_s)
        end_ts = _format_ass_time(cue.end_s)
        wrapped = wrap_subtitle_text(cue.text, max_chars_per_line=max_chars)
        lines.append(f"Dialogue: 0,{start_ts},{end_ts},Cinema,,0,0,0,,{wrapped}")
    return "\n".join(lines) + "\n"


def burn_subtitles_into_video(
    *,
    video_path: Path,
    output_path: Path,
    cues: list[SubtitleCue],
    width: int,
    height: int,
    crf: int = 17,
    timeout_sec: float = 120.0,
) -> dict[str, Any]:
    """Burn crisp cinema-grade `.ass` subtitles into `video_path` while copying audio losslessly."""
    src = Path(video_path)
    dst = Path(output_path)
    if not src.exists() or src.stat().st_size == 0:
        raise FileNotFoundError(f"Video file missing or empty: {src}")
    if not cues:
        return {"burned": False, "cue_count": 0, "reason": "no_cues"}

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()
    ass_text = build_ass_document(cues, width=width, height=height)

    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as td:
        td_path = Path(td)
        ass_file = td_path / "captions.ass"
        ass_file.write_text(ass_text, encoding="utf-8")

        # Run FFmpeg with cwd=td_path and relative `ass=captions.ass` so Windows drive-letter
        # colons (`C:\...`) never break FFmpeg's libass filter argument parser.
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src.resolve()),
            "-vf",
            "ass=captions.ass",
            "-c:v",
            "libx264",
            "-crf",
            str(max(14, min(23, int(crf)))),
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(dst.resolve()),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(td_path),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            dst.unlink(missing_ok=True)
            raise MediaEngineError("Tiempo agotado al incrustar subtítulos.") from exc

    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size < 1024:
        dst.unlink(missing_ok=True)
        err = (proc.stderr or proc.stdout or "sin salida válida").strip()
        raise MediaEngineError(f"ffmpeg falló al incrustar subtítulos: {err}")

    return {
        "burned": True,
        "cue_count": len(cues),
        "output_path": dst,
        "size_bytes": dst.stat().st_size,
    }


async def transcribe_video_subtitles_offline(
    *,
    video_path: Path,
    runtime_python: Path,
    language: str = "es",
    timeout_sec: float = 45.0,
) -> list[SubtitleCue]:
    """Transcribe spoken audio offline on CPU (0 MiB VRAM) via cached `faster-whisper-base`."""
    if not video_path.exists() or not runtime_python.exists():
        return []
    script = (
        "import json, sys; "
        "from faster_whisper import WhisperModel; "
        "m = WhisperModel('base', device='cpu', compute_type='int8', local_files_only=True); "
        "segs, _ = m.transcribe(sys.argv[1], language=sys.argv[2], vad_filter=True); "
        "out = [{'start_s': round(s.start, 3), 'end_s': round(s.end, 3), 'text': s.text.strip()} "
        "for s in segs if s.text.strip()]; "
        "print(json.dumps(out, ensure_ascii=False))"
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            str(runtime_python),
            "-c",
            script,
            str(video_path.resolve()),
            language,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except (OSError, TimeoutError):
        return []
    if proc.returncode != 0:
        return []
    try:
        rows = json.loads(stdout_bytes.decode("utf-8", errors="ignore").strip() or "[]")
    except ValueError:
        return []
    cues: list[SubtitleCue] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        txt = str(row.get("text") or "").strip()
        if not txt:
            continue
        start_s = max(0.0, float(row.get("start_s", 0.0)))
        end_s = max(start_s + 0.35, float(row.get("end_s", start_s + 1.5)))
        cues.append(SubtitleCue(start_s=round(start_s, 3), end_s=round(end_s, 3), text=txt))
    return cues


def build_word_cues_from_segments(
    segments: list[tuple[float, float, str]],
) -> list[WordCue]:
    """Derive proportional per-word timings from timed narration segments `(start_s, end_s, text)`."""
    words_out: list[WordCue] = []
    for start_s, end_s, text in segments:
        tokens = [t.strip() for t in re.split(r"\s+", (text or "").strip()) if t.strip()]
        if not tokens:
            continue
        seg_start = max(0.0, float(start_s))
        seg_dur = max(0.3, float(end_s) - seg_start)
        weights = [max(2, len(re.sub(r"[^\wáéíóúñÁÉÍÓÚÑ]", "", tok))) for tok in tokens]
        total_w = float(sum(weights))
        cursor = seg_start
        for idx, (tok, w_len) in enumerate(zip(tokens, weights, strict=True)):
            span = seg_dur * (w_len / total_w)
            w_end = seg_start + seg_dur if idx == len(tokens) - 1 else min(seg_start + seg_dur, cursor + span)
            w_end = max(cursor + 0.06, w_end)
            words_out.append(WordCue(start_s=round(cursor, 3), end_s=round(w_end, 3), word=tok))
            cursor = w_end
    return words_out


async def transcribe_word_timings_offline(
    *,
    video_path: Path,
    runtime_python: Path,
    language: str = "es",
    timeout_sec: float = 60.0,
) -> list[WordCue]:
    """Extract word-level timestamps on CPU (0 MiB VRAM) via cached `faster-whisper-base`."""
    if not video_path.exists() or not runtime_python.exists():
        return []
    script = (
        "import json, sys; "
        "from faster_whisper import WhisperModel; "
        "m = WhisperModel('base', device='cpu', compute_type='int8', local_files_only=True); "
        "segs, _ = m.transcribe(sys.argv[1], language=sys.argv[2], vad_filter=True, word_timestamps=True); "
        "out = []; "
        "for s in segs:\n"
        "  for w in (s.words or []):\n"
        "    txt = (w.word or '').strip()\n"
        "    if txt: out.append({'start_s': round(float(w.start), 3), 'end_s': round(float(w.end), 3), 'word': txt})\n"
        "print(json.dumps(out, ensure_ascii=False))"
    )
    try:
        proc = await asyncio.create_subprocess_exec(
            str(runtime_python),
            "-c",
            script,
            str(video_path.resolve()),
            language,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        stdout_bytes, _stderr_bytes = await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
    except (OSError, TimeoutError):
        return []
    if proc.returncode != 0:
        return []
    try:
        rows = json.loads(stdout_bytes.decode("utf-8", errors="ignore").strip() or "[]")
    except ValueError:
        return []
    cues: list[WordCue] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        w_txt = str(row.get("word") or "").strip()
        if not w_txt:
            continue
        st = max(0.0, float(row.get("start_s", 0.0)))
        en = max(st + 0.05, float(row.get("end_s", st + 0.25)))
        cues.append(WordCue(start_s=round(st, 3), end_s=round(en, 3), word=w_txt))
    return cues


def build_karaoke_ass_document(
    word_cues: list[WordCue],
    *,
    width: int,
    height: int,
) -> str:
    """Build modern Reels/TikTok/YouTube dynamic ASS subtitles highlighting the active spoken word."""
    w = max(320, int(width))
    h = max(240, int(height))
    is_portrait = h > w
    scale_ref = w if is_portrait else h
    font_size = max(32, round(scale_ref * (0.062 if is_portrait else 0.056)))
    outline = max(3, round(font_size * 0.085))
    shadow = max(2, round(font_size * 0.055))
    margin_v = max(48, round(h * (0.14 if is_portrait else 0.075)))
    margin_lr = max(36, round(w * 0.07))
    max_words_per_chunk = 3 if is_portrait else 5

    chunks: list[list[WordCue]] = []
    cur: list[WordCue] = []
    for wc in word_cues:
        if cur:
            gap = wc.start_s - cur[-1].end_s
            prev_ends_sent = cur[-1].word.endswith((".", "!", "?", ";", ":"))
            if len(cur) >= max_words_per_chunk or gap > 0.45 or prev_ends_sent:
                chunks.append(cur)
                cur = []
        cur.append(wc)
    if cur:
        chunks.append(cur)

    lines = [
        "[Script Info]",
        "Title: KRONOS STUDIO Dynamic Subtitles",
        "ScriptType: v4.00+",
        f"PlayResX: {w}",
        f"PlayResY: {h}",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        (
            f"Style: Dynamic,Arial,{font_size},&H00FFFFFF,&H0000D4FF,&H000E0E0E,&H88000000,"
            f"-1,0,0,0,100,100,0.6,0,1,{outline},{shadow},2,{margin_lr},{margin_lr},{margin_v},1"
        ),
        "",
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    for chunk in chunks:
        for active_idx, active_word in enumerate(chunk):
            st = active_word.start_s
            if active_idx + 1 < len(chunk):
                en = max(st + 0.05, chunk[active_idx + 1].start_s)
            else:
                en = max(st + 0.12, active_word.end_s + 0.08)
            parts: list[str] = []
            for j, item in enumerate(chunk):
                safe = _escape_ass_text(item.word)
                if j == active_idx:
                    parts.append(f"{{\\c&H0024BFEE&\\fscx108\\fscy108}}{safe}{{\\r}}")
                else:
                    parts.append(safe)
            lines.append(
                f"Dialogue: 0,{_format_ass_time(st)},{_format_ass_time(en)},Dynamic,,0,0,0,,{' '.join(parts)}"
            )
    return "\n".join(lines) + "\n"


def burn_karaoke_subtitles_into_video(
    *,
    video_path: Path,
    output_path: Path,
    word_cues: list[WordCue],
    width: int,
    height: int,
    crf: int = 16,
    timeout_sec: float = 150.0,
) -> dict[str, Any]:
    """Burn dynamic word-by-word karaoke `.ass` captions while copying audio losslessly."""
    src = Path(video_path)
    dst = Path(output_path)
    if not src.exists() or src.stat().st_size == 0:
        raise FileNotFoundError(f"Video file missing or empty: {src}")
    if not word_cues:
        return {"burned": False, "word_count": 0, "reason": "no_word_cues"}

    dst.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()
    ass_text = build_karaoke_ass_document(word_cues, width=width, height=height)

    with tempfile.TemporaryDirectory(dir=str(dst.parent)) as td:
        td_path = Path(td)
        ass_file = td_path / "dynamic_captions.ass"
        ass_file.write_text(ass_text, encoding="utf-8")
        cmd = [
            ffmpeg_exe,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src.resolve()),
            "-vf",
            "ass=dynamic_captions.ass",
            "-c:v",
            "libx264",
            "-crf",
            str(max(14, min(23, int(crf)))),
            "-preset",
            "fast",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "copy",
            "-movflags",
            "+faststart",
            str(dst.resolve()),
        ]
        try:
            proc = subprocess.run(
                cmd,
                cwd=str(td_path),
                capture_output=True,
                text=True,
                timeout=timeout_sec,
                check=False,
            )
        except subprocess.TimeoutExpired as exc:
            dst.unlink(missing_ok=True)
            raise MediaEngineError("Tiempo agotado al incrustar subtítulos dinámicos.") from exc

    if proc.returncode != 0 or not dst.exists() or dst.stat().st_size < 1024:
        dst.unlink(missing_ok=True)
        err = (proc.stderr or proc.stdout or "sin salida válida").strip()
        raise MediaEngineError(f"ffmpeg falló al incrustar subtítulos dinámicos: {err}")

    return {
        "burned": True,
        "word_count": len(word_cues),
        "output_path": dst,
        "size_bytes": dst.stat().st_size,
    }
