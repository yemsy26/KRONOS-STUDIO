"""0-VRAM voice sample studio: FFmpeg noise-cleaning/normalization + offline faster-whisper transcription."""

from __future__ import annotations

import asyncio
import difflib
import json
import os
import re
import subprocess
import tempfile
import unicodedata
import wave
from pathlib import Path
from typing import Any

from backend.image_engine.video_utils import find_ffmpeg_executable

# Phonetically balanced ~5.8–6.6s lively Spanish calibration phrase covering tricky Spanish clusters
# (`qu`, `cu`, `g/l/p`, `rr/r`, `ch`, `ñ/s`) with warm playful comedy energy (never solemn/monotone!).
VOICE_CALIBRATION_SENTENCE_ES = (
    "Oye, quiero contarte cuál fue el golpe raro de anoche que nos asustó pero dio mucha risa."
)
DEFAULT_RECORDING_GUIDE_ES = VOICE_CALIBRATION_SENTENCE_ES


_TEEN_CHAT_EXPANSIONS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bxfa\b", re.IGNORECASE), "por favor"),
    (re.compile(r"\b(?:xq|pq|xk)\b", re.IGNORECASE), "porque"),
    (re.compile(r"\btb\b", re.IGNORECASE), "también"),
    (re.compile(r"\bq\b", re.IGNORECASE), "qué"),
    (re.compile(r"\bpa\b", re.IGNORECASE), "para"),
    (re.compile(r"\bntp\b", re.IGNORECASE), "no te preocupes"),
    (re.compile(r"\btqm\b", re.IGNORECASE), "te quiero mucho"),
    # Time suffixes that F5-TTS misreads ("dos AM" -> "dos amo"!)
    (re.compile(r"\b(\d{1,2}|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)\s*a\.?\s*m\.?\b", re.IGNORECASE), r"\1 de la mañana"),
    (re.compile(r"\b(\d{1,2}|una|dos|tres|cuatro|cinco|seis|siete|ocho|nueve|diez|once|doce)\s*p\.?\s*m\.?\b", re.IGNORECASE), r"\1 de la noche"),
    # English/chat slang & acronyms that trigger English phoneme glitches in F5-TTS-Spanish
    (re.compile(r"\bomg\b", re.IGNORECASE), "dios mío"),
    (re.compile(r"\b(?:ok|okay)\b", re.IGNORECASE), "bueno"),
    (re.compile(r"\bwtf\b", re.IGNORECASE), "qué locura"),
    (re.compile(r"\b(?:lol|lmao)\b", re.IGNORECASE), "qué risa"),
    (re.compile(r"\bdm\b", re.IGNORECASE), "mensaje"),
    (re.compile(r"\bbro\b", re.IGNORECASE), "hermano"),
    (re.compile(r"\bcreepy\b", re.IGNORECASE), "raro"),
    (re.compile(r"\bspooky\b", re.IGNORECASE), "raro"),
    (re.compile(r"\bfake\b", re.IGNORECASE), "falso"),
    (re.compile(r"\brandom\b", re.IGNORECASE), "raro"),
    (re.compile(r"\bcringe\b", re.IGNORECASE), "pena ajena"),
    (re.compile(r"\bspoiler\b", re.IGNORECASE), "adelanto"),
    (re.compile(r"\bstalker\b", re.IGNORECASE), "acosador"),
    (re.compile(r"\bfail\b", re.IGNORECASE), "error"),
    (re.compile(r"\ball-?\s*stars?\b", re.IGNORECASE), "tenis clásicos"),
    (re.compile(r"\bporfa\b", re.IGNORECASE), "por favor"),
    (re.compile(r"\bal[oó]o*\b", re.IGNORECASE), "aló"),
    (re.compile(r"\buh+\b", re.IGNORECASE), "mm"),
    (re.compile(r"\bsh+\b", re.IGNORECASE), "silencio"),
    (re.compile(r"\bonline\b", re.IGNORECASE), "en línea"),
    (re.compile(r"\bwhatsapp\b", re.IGNORECASE), "guasap"),
    (re.compile(r"\btiktok\b", re.IGNORECASE), "tic toc"),
    (re.compile(r"\blike\b", re.IGNORECASE), "me gusta"),
    (re.compile(r"\bac\b"), "aire acondicionado"),
    (re.compile(r"\blinks?\b", re.IGNORECASE), "enlace"),
    (re.compile(r"\bwi-?fi\b", re.IGNORECASE), "internet"),
    (re.compile(r"\bchat\b", re.IGNORECASE), "grupo"),
    (re.compile(r"\bscreenshots?\b", re.IGNORECASE), "captura"),
    (re.compile(r"\bcloset\b", re.IGNORECASE), "armario"),
    (re.compile(r"\bflash\b", re.IGNORECASE), "luz"),
    # Prevent F5-TTS English 'Qu -> Kw' prior on sentence-initial 'Quizás' ("Kwisás" -> "Tal vez")
    (re.compile(r"\bquiz[aá]s?\b", re.IGNORECASE), "tal vez"),
)

# Stretched chat laughter ('jajajaja', 'jejeje', 'hahaha') that F5-TTS garbles as 'yajajaja'
_CHAT_LAUGH_RE = re.compile(r"\b(?:[jh][aeio]){2,}[jh]?\b", re.IGNORECASE)
# Any letter repeated 3+ times ('Daleeee', 'decimeeee', 'másss', 'Nooooo', 'Rasguñoss') -> clean Spanish word
_STRETCHED_LETTER_RE = re.compile(r"([A-Za-zÁÉÍÓÚÜÑáéíóúüñ])\1{2,}")
_TRAILING_DOUBLE_S_RE = re.compile(r"([a-záéíóúüñ])ss+\b", re.IGNORECASE)


def sanitize_spanish_dialogue_for_f5(
    text: str,
    *,
    preserve_expressive_punctuation: bool = False,
) -> str:
    """Clean casual Spanish text so TTS articulates every word cleanly without clipping or English glitches.

    - Collapses stretched chat letters ('Daleeee'->'Dale', 'másss'->'más', 'Nooooo'->'No').
    - Normalizes stretched laughs ('jajajaja' -> 'Ja, ja,') so TTS never reads 'yajajaja'.
    - Expands casual shorthand ('q', 'xfa', 'xq') and English chat acronyms ('OMG', 'OK', 'AM', 'WTF', 'online')
      into pure natural Spanish phonetics without changing the on-screen captions/bubbles.
    - Restores missing opening '¿' on EVERY question clause (even multi-clause lines like '¿Dibujado?, ¿qué onda?')
      so Spanish intonation stays natural and never fires English 'Qu -> Kw'.
    - When `preserve_expressive_punctuation=True` (used for Qwen3-TTS-1.7B-Base Creator Personas), preserves
      single expressive `¡...!` exclamations (restoring missing opening `¡`) so neural prosody lifts naturally
      on hooks and emphasis while keeping F5-TTS chat stories 100% untouched (`False` default).
    - Inserts gentle breath pauses between run-on clauses so words never slam together without rest.
    """
    out = (text or "").strip()
    if not out:
        return ""
    # 0) Strip stray markdown/asterisk stage directions ('*manda audio*') and quote noise ("...", '...')
    out = re.sub(r"\*[^*]{2,48}\*?", " ", out)
    out = out.replace('"', "").replace("“", "").replace("”", "").replace("‘", "").replace("’", "")
    out = re.sub(r"(?:^|(?<=\s))'|'(?=$|[\s.,;:!?])", "", out)
    # 1) Normalize stretched chat laughs before collapsing letters
    out = _CHAT_LAUGH_RE.sub("Ja, ja,", out)
    # 2) Collapse 3+ repeated characters ('Daleeee'->'Dale', 'másss'->'más', 'Nooooo'->'No')
    out = _STRETCHED_LETTER_RE.sub(r"\1", out)
    out = _TRAILING_DOUBLE_S_RE.sub(r"\1s", out)
    # 3) Expand Spanish shorthand + English/time abbreviations
    for pat, repl in _TEEN_CHAT_EXPANSIONS:
        out = pat.sub(repl, out)
    out = out.replace("…", ", ")
    out = re.sub(r"\.{2,}", ", ", out)
    if preserve_expressive_punctuation:
        # Collapse multi-bang/mixed punctuation into clean single Spanish marks for expressive neural prosody
        out = re.sub(r"!{2,}", "!", out)
        out = re.sub(r"[?!]{2,}", "?", out)
        out = re.sub(r"\?{2,}", "?", out)
        out = re.sub(r"¡{2,}", "¡", out)
        out = re.sub(r"¿{2,}", "¿", out)
    else:
        # Collapse pure `!!!` to `.` BEFORE collapsing mixed `?!` / `!?` to `?` so `!!!!` never turns into `?`!
        out = re.sub(r"!{2,}", ".", out)
        out = re.sub(r"[?!]{2,}", "?", out)
        out = re.sub(r"\?{2,}", "?", out)
        # Replace exclamation marks with calm periods so F5-TTS keeps smooth studio headroom
        out = out.replace("¡", "").replace("!", ".")
    # Downcase ALL-CAPS words (>=3 letters) so TTS speaks naturally instead of shouting/spelling
    def _calm_caps(m: re.Match[str]) -> str:
        tok = m.group(0)
        return tok.lower() if tok.isupper() and len(tok) >= 3 else tok

    out = re.sub(r"\b[A-ZÁÉÍÓÚÜÑ]{3,}\b", _calm_caps, out)
    # Restore missing opening '¿' on EVERY question clause (e.g. "Dibujado? Qué onda?" -> "¿Dibujado?, ¿qué onda?")
    if "?" in out:
        segs = out.split("?")
        rebuilt: list[str] = []
        for idx_s, seg in enumerate(segs[:-1]):
            s_clean = seg.strip(" ,.")
            if not s_clean:
                continue
            if "¿" not in s_clean:
                # If a sentence break precedes the question inside this segment, insert '¿' right after the break
                m_prev = re.search(r"^(.*[.!]\s+)([^.!]+)$", s_clean)
                if m_prev:
                    prefix_p, q_part = m_prev.group(1), m_prev.group(2).strip(" ,")
                    s_clean = f"{prefix_p}¿{q_part}"
                else:
                    # Lowercase initial 'Qu'/'C' inside secondary question clauses so 'Qué' is never read as 'Kwe'
                    if idx_s > 0 and s_clean[:2] in ("Qu", "QU"):
                        s_clean = s_clean[0].lower() + s_clean[1:]
                    s_clean = f"¿{s_clean}"
            rebuilt.append(f"{s_clean}?")
        tail = segs[-1].strip(" ,")
        sep = " " if preserve_expressive_punctuation else ", "
        out = sep.join(rebuilt) + (f" {tail}" if tail else "")
    # Restore missing opening '¡' on exclaimed clauses when expressive punctuation is preserved
    if preserve_expressive_punctuation and "!" in out:
        esegs = out.split("!")
        erebuilt: list[str] = []
        for seg in esegs[:-1]:
            s_clean = seg.strip()
            if not s_clean:
                continue
            if "¡" not in s_clean:
                m_prev = re.search(r"^(.*[.?,]\s+)([^.?,]+)$", s_clean)
                if m_prev:
                    prefix_p, e_part = m_prev.group(1), m_prev.group(2).strip()
                    s_clean = f"{prefix_p}¡{e_part}"
                else:
                    s_clean = f"¡{s_clean}"
            erebuilt.append(f"{s_clean}!")
        etail = esegs[-1].strip()
        out = " ".join(erebuilt) + (f" {etail}" if etail else "")
    # Gentle breath comma after leading standalone Spanish interjections / vocatives if missing
    # (never split verb + direct complement like "Escúchame un segundo", "Mira esto", "Espera un momento")
    out = re.sub(
        r"^([¡¿]?)(Oigan|Chicos|Oye|Esperen|Miren|Piénsalo|Cállate|Tranquilo|Tranquila|Calma|Bueno|Dale|A ver|La verdad)\s+(?=[A-Za-zÁÉÍÓÚÜÑáéíóúüñ])",
        r"\1\2, ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(
        r"^([¡¿]?)(Escucha|Escúchame|Espera|Mira)\s+(?!(?:un|una|esto|eso|bien|aquí|acá|lo|la|el|los|las|que|qué|si|a)\b)(?=[A-Za-zÁÉÍÓÚÜÑáéíóúüñ])",
        r"\1\2, ",
        out,
        flags=re.IGNORECASE,
    )
    out = re.sub(r"\s*,\s*,+", ", ", out)
    out = re.sub(r"\s*\.\s*\.+", ".", out)
    out = re.sub(r"\s+", " ", out).strip(" ,")
    if out and out[0].islower():
        out = out[0].upper() + out[1:]
    return out


def probe_wav_info(wav_path: Path) -> tuple[float, int]:
    """Return `(duration_s, sample_rate)` of a PCM WAV file."""
    with wave.open(str(wav_path), "rb") as wf:
        sr = int(wf.getframerate() or 24000)
        frames = int(wf.getnframes() or 0)
        return round(frames / float(max(1, sr)), 2), sr


def prepare_voice_sample_wav(
    *,
    input_audio_path: Path,
    output_wav_path: Path,
    max_duration_s: float = 11.5,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Convert any uploaded/recorded audio (webm/ogg/mp3/m4a/wav) into a clean 24 kHz mono F5-TTS ref WAV."""
    src = Path(input_audio_path)
    if not src.exists() or src.stat().st_size < 256:
        raise ValueError("El archivo de audio está vacío o dañado.")

    dest = Path(output_wav_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg = find_ffmpeg_executable()

    # Pass 1: studio voice filter chain (highpass 80 Hz + light denoise + trim silence + normalize + gentle 120ms head/tail pad)
    # Leading/trailing silence padding prevents F5-TTS from clipping the very first syllable ('Oigan' -> 'Igan').
    af_clean = (
        "highpass=f=80,lowpass=f=11000,afftdn=nf=-25,"
        "silenceremove=start_periods=1:start_threshold=-42dB:start_silence=0.12:"
        "stop_periods=-1:stop_duration=0.45:stop_threshold=-42dB,"
        "loudnorm=I=-16:TP=-1.5:LRA=11,"
        "adelay=120|120,apad=pad_dur=0.14"
    )
    af_fallback = "highpass=f=80,lowpass=f=11000,loudnorm=I=-16:TP=-1.5:LRA=11,adelay=120|120,apad=pad_dur=0.14"

    def _run_ffmpeg(af_chain: str) -> subprocess.CompletedProcess[str]:
        cmd = [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-i",
            str(src),
            "-vn",
            "-t",
            f"{max(2.0, float(max_duration_s)):.2f}",
            "-af",
            af_chain,
            "-ac",
            "1",
            "-ar",
            "24000",
            "-c:a",
            "pcm_s16le",
            str(dest),
        ]
        return subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)

    proc = _run_ffmpeg(af_clean)
    dur_s = 0.0
    sr = 24000
    if proc.returncode == 0 and dest.exists() and dest.stat().st_size > 2048:
        try:
            dur_s, sr = probe_wav_info(dest)
        except (OSError, wave.Error):
            dur_s = 0.0

    # If aggressive silence-trim over-trimmed a quiet mic recording, retry without silence trim
    if dur_s < 1.0:
        proc = _run_ffmpeg(af_fallback)
        if proc.returncode != 0 or not dest.exists() or dest.stat().st_size <= 2048:
            err = (proc.stderr or proc.stdout or "formato de audio no compatible").strip()[:240]
            raise ValueError(f"No se pudo procesar el audio: {err}")
        dur_s, sr = probe_wav_info(dest)

    if dur_s < 1.0:
        dest.unlink(missing_ok=True)
        raise ValueError(
            "La grabación es demasiado corta (mínimo 1.5s; ideal 4–10s hablando con claridad)."
        )

    return {
        "wav_path": dest,
        "duration_s": dur_s,
        "sample_rate": sr,
        "size_bytes": dest.stat().st_size,
    }


async def transcribe_voice_sample_offline(
    *,
    wav_path: Path,
    runtime_python: Path,
    language: str = "es",
    timeout_sec: float = 45.0,
) -> str:
    """Auto-transcribe a short voice reference WAV on CPU via faster-whisper (0 VRAM)."""
    if not wav_path.exists() or not runtime_python.exists():
        return ""

    script = (
        "import json, sys\n"
        "from faster_whisper import WhisperModel\n"
        "wav_p, out_p, lang = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "m = WhisperModel('base', device='cpu', compute_type='int8', cpu_threads=3, local_files_only=True)\n"
        "segs, _ = m.transcribe(wav_p, language=lang, beam_size=3, condition_on_previous_text=False)\n"
        "txt = ' '.join(s.text.strip() for s in segs if s.text.strip()).strip()\n"
        "open(out_p, 'w', encoding='utf-8').write(json.dumps({'text': txt}, ensure_ascii=False))\n"
    )
    with tempfile.TemporaryDirectory(dir=str(wav_path.parent)) as td:
        td_path = Path(td)
        py_file = td_path / "transcribe_ref.py"
        out_file = td_path / "out.json"
        py_file.write_text(script, encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            str(runtime_python),
            str(py_file),
            str(wav_path),
            str(out_file),
            language,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(proc.communicate(), timeout=timeout_sec)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return ""
        if proc.returncode != 0 or not out_file.exists():
            return ""
        try:
            data = json.loads(out_file.read_text(encoding="utf-8"))
            return re.sub(r"\s+", " ", str(data.get("text") or "")).strip()[:320]
        except (OSError, ValueError):
            return ""


def _norm_es_speech(text: str) -> str:
    plain = "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )
    return re.sub(r"[^a-z0-9 ]+", " ", plain).strip()


def spanish_speech_similarity(expected_es: str, heard_es: str) -> float:
    """Compute strict intelligibility similarity (0.0–1.0) between intended Spanish line and Whisper transcript."""
    exp = re.sub(r"\s+", " ", _norm_es_speech(expected_es))
    hrd = re.sub(r"\s+", " ", _norm_es_speech(heard_es))
    if not exp:
        return 1.0
    if not hrd:
        return 0.0
    char_ratio = difflib.SequenceMatcher(None, exp, hrd).ratio()
    exp_words = [w for w in exp.split() if len(w) >= 2]
    hrd_words = set(hrd.split())
    if not exp_words:
        return round(char_ratio, 3)

    # Require near-exact word match (>=0.90) so truncated/slurred words ('ritual'->'ritu', 'deben'->'eben') are caught!
    def _word_ok(w: str) -> bool:
        if w in hrd_words:
            return True
        return any(difflib.SequenceMatcher(None, w, hw).ratio() >= 0.90 for hw in hrd_words)

    matched_all = sum(1 for w in exp_words if _word_ok(w))
    word_recall = matched_all / float(len(exp_words))
    content_words = [w for w in exp_words if len(w) >= 4]
    content_recall = (
        sum(1 for w in content_words if _word_ok(w)) / float(len(content_words))
        if content_words
        else word_recall
    )
    return round(0.25 * char_ratio + 0.30 * word_recall + 0.45 * content_recall, 3)


async def verify_tts_lines_intelligibility_offline(
    *,
    items: list[tuple[int, Path, str]],
    runtime_python: Path,
    language: str = "es",
    min_similarity: float = 0.62,
    timeout_sec: float | None = None,
) -> dict[int, dict[str, Any]]:
    """Batch-verify synthesized Spanish WAV clips on CPU via local faster-whisper (0 VRAM).

    Returns `{msg_idx: {"heard": str, "similarity": float, "passed": bool}}`.
    Gracefully returns `{}` if local faster-whisper model is unavailable.
    """
    valid = [(idx, p, txt) for idx, p, txt in items if p.exists() and p.stat().st_size > 1024 and txt.strip()]
    if not valid or not runtime_python.exists():
        return {}
    effective_timeout = (
        float(timeout_sec)
        if timeout_sec is not None
        else max(120.0, len(valid) * 1.15 + 45.0)
    )

    manifest = [{"idx": idx, "wav": str(p.resolve()), "expected": txt} for idx, p, txt in valid]
    script = (
        "import json, sys\n"
        "from faster_whisper import WhisperModel\n"
        "in_p, out_p, lang = sys.argv[1], sys.argv[2], sys.argv[3]\n"
        "jobs = json.loads(open(in_p, 'r', encoding='utf-8').read())\n"
        "m = WhisperModel('base', device='cpu', compute_type='int8', cpu_threads=3, local_files_only=True)\n"
        "res = {}\n"
        "for j in jobs:\n"
        "    try:\n"
        "        segs, _ = m.transcribe(j['wav'], language=lang, beam_size=2, condition_on_previous_text=False)\n"
        "        heard = ' '.join(s.text.strip() for s in segs if s.text.strip()).strip()\n"
        "    except Exception:\n"
        "        heard = ''\n"
        "    res[str(j['idx'])] = heard\n"
        "open(out_p, 'w', encoding='utf-8').write(json.dumps(res, ensure_ascii=False))\n"
    )
    env = os.environ.copy()
    env["HF_HUB_OFFLINE"] = "1"
    runtime_root = runtime_python.parent.parent.parent
    hf_cache = runtime_root / "cache" / "huggingface"
    if hf_cache.exists():
        env["HF_HOME"] = str(hf_cache)
        env["HUGGINGFACE_HUB_CACHE"] = str(hf_cache / "hub")

    with tempfile.TemporaryDirectory(dir=str(valid[0][1].parent)) as td:
        td_path = Path(td)
        py_file = td_path / "qc_batch.py"
        in_file = td_path / "jobs.json"
        out_file = td_path / "qc_out.json"
        py_file.write_text(script, encoding="utf-8")
        in_file.write_text(json.dumps(manifest, ensure_ascii=False), encoding="utf-8")
        proc = await asyncio.create_subprocess_exec(
            str(runtime_python),
            str(py_file),
            str(in_file),
            str(out_file),
            language,
            env=env,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
        )
        try:
            await asyncio.wait_for(proc.communicate(), timeout=effective_timeout)
        except TimeoutError:
            proc.kill()
            await proc.wait()
            return {}
        if proc.returncode != 0 or not out_file.exists():
            return {}
        try:
            heard_map = json.loads(out_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}

    out: dict[int, dict[str, Any]] = {}
    for idx, _p, exp_txt in valid:
        heard = re.sub(r"\s+", " ", str(heard_map.get(str(idx)) or "")).strip()
        sim = spanish_speech_similarity(exp_txt, heard)
        out[idx] = {
            "heard": heard,
            "similarity": sim,
            "passed": sim >= min_similarity,
        }
    return out
