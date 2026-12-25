"""Local speech checks for the isolated TTS runtime. No downloads or GPU allocation."""

import re
import unicodedata
from difflib import SequenceMatcher
from pathlib import Path


def words(text: str) -> list[str]:
    plain = unicodedata.normalize("NFKD", text.casefold()).encode("ascii", "ignore").decode()
    return re.findall(r"[a-z0-9]+", plain)


def _incomplete(expected: list[str], spoken: list[str]) -> bool:
    """Check omissions in order, independently of the overall character score."""
    matcher = SequenceMatcher(None, expected, spoken, autojunk=False)
    for op, a, b, c, d in matcher.get_opcodes():
        if op == "delete":
            return True
        if op != "replace":
            continue
        src, dst = expected[a:b], spoken[c:d]
        # A number can expand into several words in either direction.
        if any(w.isdigit() for w in src + dst):
            continue
        left, right = "".join(src), "".join(dst)
        if left == right:
            continue
        if len(dst) < len(src) or (b == len(expected) and left.startswith(right)
                                  and len(left) - len(right) >= 2):
            return True
        if (a == 0 or b == len(expected)) and SequenceMatcher(None, left, right).ratio() < 0.72:
            return True
    return False


def spanish_duration(text: str, ref_seconds: float, repair: bool) -> float | None:
    """F5 fix_duration includes the reference. Short samples distort its rate estimate."""
    tokens = words(text)
    if not repair and (ref_seconds >= 2 or len(tokens) < 4):
        return None
    letters = sum(len(w) for w in tokens if w.isalpha())
    return ref_seconds + max(1., len(tokens) / (2.6 if repair else 3.25), letters / 15)


def compare(expected: str, heard: str | None, duration: float, active_s: float, *, spanish=True) -> dict:
    tokens = words(expected)
    result = {"transcribed": heard is not None, "active_s": round(active_s, 3),
              "expected_words": len(tokens)}
    if active_s < 0.06:
        result["issue"] = "silencio"
    elif heard is not None:
        spoken = words(heard)
        result["heard_words"] = len(spoken)
        score = SequenceMatcher(None, " ".join(tokens), " ".join(spoken), autojunk=False).ratio()
        result["match"] = round(score, 2)
        numeric = any(w.isdigit() for w in tokens + spoken)
        if not spoken or (score < 0.62 and not numeric):
            result["issue"] = "voz distinta del guion"
        elif _incomplete(tokens, spoken):
            result["issue"] = "frase incompleta"
        elif score < 0.82 and not numeric:
            result["issue"] = "voz distinta del guion"
    # Catch implausibly compressed lines even when local ASR is unavailable.
    letters = sum(len(w) for w in tokens if w.isalpha())
    if "issue" not in result and (
        duration < len(tokens) * 0.115 or (len(tokens) > 1 and active_s < 0.09 * len(tokens))
        or (len(tokens) >= 4 and duration + 0.08 < letters / 25)
    ):
        result["issue"] = "voz demasiado breve"
    elif spanish and len(tokens) >= 4 and all(w.isalpha() for w in tokens):
        # Leading breaths or trailing silence must not hide rushed speech.
        minimum = max(len(tokens) / 4.8, letters / 22)
        result["words_per_s"] = round(len(tokens) / max(.01, active_s), 2)
        result["max_tempo"] = round(max(1., active_s / minimum), 4)
        if "issue" not in result and active_s < minimum:
            result["issue"] = "voz demasiado rápida"
    return result


def local_recognizer():
    try:
        from faster_whisper import WhisperModel

        return WhisperModel("base", device="cpu", compute_type="int8", cpu_threads=3,
                            local_files_only=True)
    except (ImportError, OSError, ValueError, RuntimeError):
        return None


def inspect_voice(row, expected, recognizer, language):
    import numpy as np
    import soundfile as sf

    path = Path(row["output_wav"])
    wave, sr = sf.read(path, dtype="float32", always_2d=True)
    block = max(1, sr // 50)
    mono = wave.mean(axis=1)
    windows = mono[:len(mono) // block * block].reshape(-1, block)
    rms = np.sqrt(np.mean(windows ** 2, axis=1))
    active_s = float(np.count_nonzero(rms > max(0.0035, float(rms.max(initial=0)) * 0.035))) / 50
    heard = None
    if recognizer is not None and active_s >= 0.06:
        try:
            segments, _ = recognizer.transcribe(
                str(path), language=language, beam_size=3, condition_on_previous_text=False
            )
            heard = " ".join(segment.text for segment in segments)
        except (OSError, RuntimeError, ValueError):
            pass
    return compare(expected, heard, len(mono) / sr, active_s, spanish=language == "es")


def verified_synthesis(job, synthesize):
    """Keep accepted WAVs and their original indices. Retry only failed lines, in one batch."""
    result = synthesize(job)
    if not result.get("ok") or not job["lines"]:
        return result
    recognizer = local_recognizer()
    languages = {c["speaker_id"]: c.get("language", "Spanish").lower() for c in job["cast"]}
    refs = dict(job.get("voice_references") or {})
    accepted = {}
    alternatives = {}
    pending = job["lines"]
    for attempt in range(2):
        rows = {r["index"]: r for r in result["lines"]}
        retry = []
        for item in pending:
            index, speaker = item["index"], item["speaker_id"]
            row = rows.get(index)
            check = {"issue": "pista ausente"}
            if row and Path(row["output_wav"]).is_file():
                lang = languages.get(speaker, "spanish")
                spanish = lang.startswith(("es", "span", "castellano"))
                check = inspect_voice(row, item["text"], recognizer, "es" if spanish else None)
            if attempt and index in alternatives:
                alt = rows.get(alternatives[index])
                if alt and Path(alt["output_wav"]).is_file():
                    alternate = inspect_voice(alt, item["text"], recognizer, "es")
                    if not alternate.get("issue") and (
                        check.get("issue") or alternate.get("match", 0) > check.get("match", 0)
                    ):
                        row, check = {**alt, "index": index}, alternate
            if check.get("issue"):
                if attempt:
                    raise ValueError(f"Voz de {speaker}, frase {index + 1}: {check['issue']}.")
                retry.append(item)
            else:
                row["voice_check"] = {**check, "retried": bool(attempt)}
                accepted[index] = row
                if row["duration_s"] >= 1.0:
                    refs.setdefault(speaker, {"ref_wav": row["output_wav"], "ref_text": item["text"]})
        if not retry:
            break
        pending = retry
        batch = []
        for i, item in enumerate(retry):
            batch.append({**item, "repair_seed": 2*i + 1})
            if (item["speaker_id"] in refs and len(words(item["text"])) <= 12
                    and languages.get(item["speaker_id"], "spanish").startswith(("es", "span", "castellano"))):
                extra = max(line["index"] for line in job["lines"]) + 1 + i
                alternatives[item["index"]] = extra
                dest = Path(item["output_wav"]).with_suffix(".alternate.wav")
                batch.append({**item, "index": extra, "repair_seed": 2*i, "output_wav": str(dest)})
        result = synthesize({**job, "lines": batch, "voice_references": refs, "repair": True})
        if not result.get("ok"):
            return result
    return {**result, "lines": [accepted[k] for k in sorted(accepted)]}
