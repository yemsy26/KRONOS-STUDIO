"""CPU-only ES<->EN translation bridge for KRONOS STUDIO (0 MB VRAM, dialogue-safe).

Translates Spanish visual prompts into clean English before local LLM brains run (eliminating
cross-language code-switching regardless of model size or Spanish fluency) and translates
English assistant replies/reasoning back into natural Spanish on exit.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
import time
from pathlib import Path
from typing import Any, Literal

from backend.config import Settings, get_settings
from backend.llm.agent_guard import (
    ENGLISH_ONLY_MARKERS,
    SPANISH_DETECTION_MARKERS,
    WORD_TOKEN_RE,
    looks_like_english_only,
    looks_predominantly_english,
)

TRANSLATOR_WORKER_PATH = Path(__file__).resolve().parent / "translator_worker.py"

_QUOTED_DIALOGUE_RE = re.compile(
    r'("[^"\n]{2,}"|«[^»\n]{2,}»|“[^”\n]{2,}”)'
)
_LEADING_THIRD_PERSON_GEN_RE = re.compile(
    r"^\s*(?:generates|creates|makes|produces|draws|edits|changes|removes|fixes)\b",
    re.IGNORECASE,
)
_THIRD_TO_IMPERATIVE: dict[str, str] = {
    "generates": "Generate",
    "creates": "Create",
    "makes": "Make",
    "produces": "Produce",
    "draws": "Draw",
    "edits": "Edit",
    "changes": "Change",
    "removes": "Remove",
    "fixes": "Fix",
}


def protect_quoted_dialogues(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Replace Spanish spoken quotes with NMT-safe alphabetic tokens so TTS dialogue stays untouched."""
    replacements: list[tuple[str, str]] = []

    def _sub(match: re.Match[str]) -> str:
        idx = len(replacements)
        suffix = chr(65 + idx) if idx < 26 else f"X{idx}"
        token = f"ZDLG{suffix}"
        replacements.append((token, match.group(0)))
        return token

    protected = _QUOTED_DIALOGUE_RE.sub(_sub, text)
    return protected, replacements


def restore_quoted_dialogues(text: str, replacements: list[tuple[str, str]]) -> str:
    """Restore protected Spanish spoken quotes verbatim after ES->EN translation."""
    out = text
    for token, original in replacements:
        pattern = re.compile(re.escape(token), re.IGNORECASE)
        out = pattern.sub(lambda _m, orig=original: orig, out)
    return out


def polish_cinema_english(translated: str, source_spanish: str) -> str:
    """Fix literal MarianMT photography/cinema idioms while keeping meaning 100% faithful."""
    out = (translated or "").strip()
    if not out:
        return out
    src_low = (source_spanish or "").lower()

    # Convert Spanish imperative mistranslated as 3rd-person singular ("generates an image" -> "Generate an image")
    def _fix_lead(m: re.Match[str]) -> str:
        return _THIRD_TO_IMPERATIVE.get(m.group(0).strip().lower(), m.group(0))

    out = _LEADING_THIRD_PERSON_GEN_RE.sub(_fix_lead, out)

    if any(k in src_low for k in ("cuerpo completo", "cuerpo entero")):
        out = re.sub(r"\bfull-bodied\b", "full-body (head to toe)", out, flags=re.IGNORECASE)
    if "primer plano" in src_low:
        out = re.sub(r"\b(?:first\s+plane|foreground\s+shot)\b", "close-up shot", out, flags=re.IGNORECASE)
    if "plano medio" in src_low:
        out = re.sub(r"\b(?:medium|middle|half)\s+plane\b", "medium shot", out, flags=re.IGNORECASE)
    if "plano general" in src_low:
        out = re.sub(r"\bgeneral\s+plane\b", "wide establishing shot", out, flags=re.IGNORECASE)
    if "plano americano" in src_low:
        out = re.sub(r"\bamerican\s+plane\b", "medium-wide cowboy shot", out, flags=re.IGNORECASE)
    if any(k in src_low for k in ("voz en off", "en off")):
        out = re.sub(r"\bvoice\s+in\s+off\b", "voiceover", out, flags=re.IGNORECASE)

    return re.sub(r"\s{2,}", " ", out).strip()


class LocalTranslationBridge:
    """Persistent CPU-only CTranslate2 ES<->EN translator managed cleanly with zero VRAM usage."""

    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self._proc: asyncio.subprocess.Process | None = None
        self._lock = asyncio.Lock()

    @property
    def runtime_python(self) -> Path:
        return self.settings.comfyui_python

    @property
    def models_dir(self) -> Path:
        return self.settings.comfyui_models_root / self.settings.translation_models_subdir

    @property
    def es_en_dir(self) -> Path:
        return self.models_dir / "opus-mt-es-en-ct2"

    @property
    def en_es_dir(self) -> Path:
        return self.models_dir / "opus-mt-en-es-ct2"

    def detect_capabilities(self) -> dict[str, Any]:
        enabled = bool(self.settings.translation_bridge_enabled)
        py_ok = self.runtime_python.exists()
        es_en_ok = (self.es_en_dir / "model.bin").exists() and (self.es_en_dir / "source.spm").exists()
        en_es_ok = (self.en_es_dir / "model.bin").exists() and (self.en_es_dir / "source.spm").exists()
        return {
            "enabled": enabled,
            "available": bool(enabled and py_ok and es_en_ok and en_es_ok),
            "engine": "ctranslate2_marian_int8_cpu",
            "es_en_ready": es_en_ok,
            "en_es_ready": en_es_ok,
            "models_dir": str(self.models_dir),
        }

    async def _ensure_worker(self) -> asyncio.subprocess.Process | None:
        if self._proc is not None and self._proc.returncode is None:
            return self._proc
        caps = self.detect_capabilities()
        if not caps["available"]:
            return None
        try:
            proc = await asyncio.create_subprocess_exec(
                str(self.runtime_python),
                str(TRANSLATOR_WORKER_PATH),
                str(self.models_dir),
                stdin=asyncio.subprocess.PIPE,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
            assert proc.stdout is not None
            ready_raw = await asyncio.wait_for(proc.stdout.readline(), timeout=15.0)
            ready = json.loads(ready_raw.decode("utf-8", errors="replace") or "{}")
            if not ready.get("ready"):
                await self._terminate_proc(proc)
                return None
            self._proc = proc
            return proc
        except (OSError, TimeoutError, ValueError):
            self._proc = None
            return None

    @staticmethod
    async def _terminate_proc(proc: asyncio.subprocess.Process | None) -> None:
        if proc is None or proc.returncode is not None:
            return
        try:
            if proc.stdin is not None and not proc.stdin.is_closing():
                proc.stdin.close()
            await asyncio.wait_for(proc.wait(), timeout=2.0)
        except (OSError, TimeoutError):
            with contextlib.suppress(ProcessLookupError):
                proc.kill()
            with contextlib.suppress(OSError, TimeoutError):
                await asyncio.wait_for(proc.wait(), timeout=2.0)

    async def close(self) -> None:
        """Stop persistent CPU worker cleanly on server shutdown."""
        async with self._lock:
            proc = self._proc
            self._proc = None
        await self._terminate_proc(proc)

    async def _translate_raw(
        self, direction: Literal["es2en", "en2es"], text: str
    ) -> tuple[str | None, int]:
        t0 = time.perf_counter()
        async with self._lock:
            proc = await self._ensure_worker()
            if proc is None or proc.stdin is None or proc.stdout is None:
                return None, 0
            try:
                payload = json.dumps({"dir": direction, "text": text}, ensure_ascii=False) + "\n"
                proc.stdin.write(payload.encode("utf-8"))
                await proc.stdin.drain()
                raw_resp = await asyncio.wait_for(proc.stdout.readline(), timeout=20.0)
                if not raw_resp:
                    await self._terminate_proc(proc)
                    self._proc = None
                    return None, int((time.perf_counter() - t0) * 1000)
                data = json.loads(raw_resp.decode("utf-8", errors="replace"))
                if data.get("ok") and isinstance(data.get("text"), str):
                    return data["text"].strip(), int((time.perf_counter() - t0) * 1000)
                return None, int((time.perf_counter() - t0) * 1000)
            except (OSError, TimeoutError, ValueError):
                await self._terminate_proc(proc)
                self._proc = None
                return None, int((time.perf_counter() - t0) * 1000)

    async def es_to_en(
        self, text: str, *, preserve_dialogues: bool = True
    ) -> tuple[str, int]:
        """Translate Spanish instructions to clean English while preserving Spanish spoken quotes."""
        clean = (text or "").strip()
        if not clean or looks_like_english_only(clean):
            return clean, 0
        if not self.detect_capabilities()["available"]:
            return clean, 0

        work_text = clean
        replacements: list[tuple[str, str]] = []
        if preserve_dialogues:
            work_text, replacements = protect_quoted_dialogues(clean)

        translated, dur_ms = await self._translate_raw("es2en", work_text)
        if not translated:
            return clean, dur_ms

        polished = polish_cinema_english(translated, clean)
        if replacements:
            polished = restore_quoted_dialogues(polished, replacements)
        return (polished or clean), dur_ms

    async def en_to_es(self, text: str) -> tuple[str, int]:
        """Translate English LLM chat reply or reasoning back into natural Spanish."""
        clean = (text or "").strip()
        if not clean:
            return clean, 0
        if not self.detect_capabilities()["available"]:
            return clean, 0
        # Skip only when already predominantly Spanish (never skip valid short English replies)
        low = clean.lower()
        if not looks_predominantly_english(clean):
            if any(ch in low for ch in "áéíóúñü¿¡"):
                return clean, 0
            toks = WORD_TOKEN_RE.findall(low)
            es_hits = sum(1 for t in toks if t in SPANISH_DETECTION_MARKERS)
            en_hits = sum(1 for t in toks if t in ENGLISH_ONLY_MARKERS)
            if es_hits >= 2 and es_hits > en_hits:
                return clean, 0

        translated, dur_ms = await self._translate_raw("en2es", clean)
        return (translated or clean), dur_ms
