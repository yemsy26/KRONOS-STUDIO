"""Per-chat persistent voice bank for cross-scene Spanish voice consistency via F5-TTS cloning."""

from __future__ import annotations

import json
import re
import shutil
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from backend.audio_engine.audio_director import AudioScript

_SPEAKER_ALIAS_GROUPS: tuple[frozenset[str], ...] = (
    frozenset({"narrador", "voz_en_off", "locutor", "narrator", "voiceover", "announcer"}),
    frozenset({"narradora", "locutora"}),
    frozenset({"protagonista", "personaje", "hablante", "joven", "escritor", "hombre"}),
    frozenset({"mujer", "chica", "guerrera", "protagonista_f"}),
)

_FEMALE_DESC_CUES = ("female", "woman", "girl", "mujer", "femenin", "chica", "narradora", "locutora")
_MALE_DESC_CUES = ("male", "man", "boy", "hombre", "masculin", "chico", "narrador", "locutor", "anciano")


def _normalize_speaker_id(speaker_id: str) -> str:
    clean = re.sub(r"[^a-zA-Z0-9_-]", "_", (speaker_id or "").strip().lower()).strip("_")
    return clean[:36] or "narrador"


def _infer_gender_hint(speaker_id: str, voice_description: str = "") -> str:
    low = f" {speaker_id.lower()} {voice_description.lower()} "
    if any(cue in low for cue in _FEMALE_DESC_CUES):
        return "female"
    if any(cue in low for cue in _MALE_DESC_CUES):
        return "male"
    return "unknown"


class VoiceProfile(BaseModel):
    """Persisted acoustic reference clip for one recurring speaker inside a chat thread."""

    speaker_id: str
    ref_wav_path: str
    ref_text: str
    voice_description: str = ""
    gender_hint: str = "unknown"
    duration_s: float = 0.0
    sample_rate: int = 24000


class ChatVoiceBank:
    """Stores and resolves per-chat speaker voice references under `data/voices/{chat_id}/`."""

    def __init__(self, root_dir: Path) -> None:
        self.root_dir = Path(root_dir)

    def _chat_dir(self, chat_id: str) -> Path:
        safe = re.sub(r"[^a-zA-Z0-9_-]", "_", str(chat_id))[:64] or "default"
        return self.root_dir / safe

    def _manifest_path(self, chat_id: str) -> Path:
        return self._chat_dir(chat_id) / "voice_bank.json"

    def list_voices(self, chat_id: str) -> dict[str, VoiceProfile]:
        """Return all valid saved `VoiceProfile` entries whose reference WAV still exists on disk."""
        manifest = self._manifest_path(chat_id)
        if not manifest.exists():
            return {}
        try:
            raw = json.loads(manifest.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return {}
        out: dict[str, VoiceProfile] = {}
        for sid, row in (raw.get("voices") or {}).items():
            if not isinstance(row, dict):
                continue
            try:
                prof = VoiceProfile.model_validate(row)
            except ValueError:
                continue
            ref_p = Path(prof.ref_wav_path)
            if ref_p.exists() and ref_p.stat().st_size > 1024 and len(prof.ref_text.strip()) >= 4:
                out[_normalize_speaker_id(sid)] = prof
        return out

    def _save_manifest(self, chat_id: str, voices: dict[str, VoiceProfile]) -> None:
        cdir = self._chat_dir(chat_id)
        cdir.mkdir(parents=True, exist_ok=True)
        payload = {"voices": {sid: prof.model_dump() for sid, prof in voices.items()}}
        self._manifest_path(chat_id).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def register_voice(
        self,
        *,
        chat_id: str,
        speaker_id: str,
        source_wav: Path,
        ref_text: str,
        voice_description: str = "",
        duration_s: float = 0.0,
        sample_rate: int = 24000,
        overwrite: bool = False,
    ) -> VoiceProfile | None:
        """Persist a clean 1.0–12.0 s synthesized clip as the canonical voice reference for `speaker_id`."""
        sid = _normalize_speaker_id(speaker_id)
        clean_text = re.sub(r"\s+", " ", (ref_text or "").strip())
        src = Path(source_wav)
        if not src.exists() or src.stat().st_size < 2048 or len(clean_text) < 6:
            return None
        if duration_s > 0.0 and (duration_s < 0.9 or duration_s > 14.0):
            return None

        voices = self.list_voices(chat_id)
        if sid in voices and not overwrite:
            return voices[sid]

        cdir = self._chat_dir(chat_id)
        cdir.mkdir(parents=True, exist_ok=True)
        dest_wav = cdir / f"{sid}.wav"
        shutil.copy2(src, dest_wav)

        prof = VoiceProfile(
            speaker_id=sid,
            ref_wav_path=str(dest_wav.resolve()),
            ref_text=clean_text[:320],
            voice_description=voice_description[:320],
            gender_hint=_infer_gender_hint(sid, voice_description),
            duration_s=round(float(duration_s), 2),
            sample_rate=int(sample_rate or 24000),
        )
        voices[sid] = prof
        self._save_manifest(chat_id, voices)
        return prof

    def _find_matching_profile(
        self,
        *,
        speaker_id: str,
        voice_description: str,
        saved: dict[str, VoiceProfile],
        allow_single_fallback: bool,
    ) -> VoiceProfile | None:
        sid = _normalize_speaker_id(speaker_id)
        if sid in saved:
            return saved[sid]

        target_gender = _infer_gender_hint(sid, voice_description)
        for group in _SPEAKER_ALIAS_GROUPS:
            if sid in group:
                for alias in group:
                    if alias in saved:
                        cand = saved[alias]
                        if (
                            target_gender == "unknown"
                            or cand.gender_hint == "unknown"
                            or target_gender == cand.gender_hint
                        ):
                            return cand

        if allow_single_fallback and len(saved) == 1:
            only_prof = next(iter(saved.values()))
            if (
                target_gender == "unknown"
                or only_prof.gender_hint == "unknown"
                or target_gender == only_prof.gender_hint
            ):
                return only_prof
        return None

    def resolve_references_for_script(
        self,
        *,
        chat_id: str,
        script: AudioScript,
        allow_single_fallback: bool = True,
    ) -> dict[str, dict[str, str]]:
        """Map `speaker_id -> {"ref_wav": ..., "ref_text": ...}` for every recurring speaker in `script`."""
        saved = self.list_voices(chat_id)
        if not saved or not script.dialogue_lines:
            return {}

        cast_desc = {_normalize_speaker_id(c.speaker_id): c.voice_description for c in script.cast}
        unique_speakers = list(dict.fromkeys(_normalize_speaker_id(ln.speaker_id) for ln in script.dialogue_lines))
        use_single = bool(allow_single_fallback and len(unique_speakers) == 1)

        refs: dict[str, dict[str, str]] = {}
        for raw_sid in dict.fromkeys(ln.speaker_id for ln in script.dialogue_lines):
            norm = _normalize_speaker_id(raw_sid)
            matched = self._find_matching_profile(
                speaker_id=norm,
                voice_description=cast_desc.get(norm, ""),
                saved=saved,
                allow_single_fallback=use_single,
            )
            if matched is not None:
                refs[raw_sid] = {
                    "ref_wav": matched.ref_wav_path,
                    "ref_text": matched.ref_text,
                    "matched_speaker_id": matched.speaker_id,
                }
        return refs

    def format_cast_prompt_hint(self, chat_id: str) -> str:
        """Format saved recurring chat voices so AudioDirector reuses consistent `speaker_id`s."""
        voices = self.list_voices(chat_id)
        if not voices:
            return ""
        items = [
            f"{prof.speaker_id} ({prof.voice_description[:90] or prof.gender_hint})"
            for prof in voices.values()
        ]
        return (
            "RECURRING CHAT CAST (reuse these exact `speaker_id` names when the same speaker "
            "appears again so their cloned voice stays 100% consistent across scenes): "
            + "; ".join(items)
        )

    def summarize(self, chat_id: str) -> list[dict[str, Any]]:
        return [
            {"speaker_id": p.speaker_id, "duration_s": p.duration_s, "gender_hint": p.gender_hint}
            for p in self.list_voices(chat_id).values()
        ]
