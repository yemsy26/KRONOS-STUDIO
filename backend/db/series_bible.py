"""Persistent Series Bible store (characters, presenters, sets & reusable presenter loops in SQLite)."""

from __future__ import annotations

import json
import re
import shutil
import tempfile
import unicodedata
import uuid
import zipfile
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.database import Database, utc_now_iso

EntityKind = Literal["character", "set"]
VoiceSourceKind = Literal["recorded", "uploaded", "designed"]

_MY_VOICE_CUES: tuple[str, ...] = (
    "con mi voz",
    "usa mi voz",
    "usando mi voz",
    "mi propia voz",
    "la voz mía",
    "la voz mia",
)

_VOICE_MENTION_RE = re.compile(
    r"\b(?:con\s+la\s+voz(?:\s+de)?|usa(?:ndo)?\s+la\s+voz(?:\s+de)?|voz(?:\s+de)?)\s+"
    r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ._-]{1,36})[\"”»]?",
    re.IGNORECASE,
)

_REUSE_PRESENTER_CUES: tuple[str, ...] = (
    "mi presentador",
    "mi presentadora",
    "mismo presentador",
    "misma presentadora",
    "mismo personaje",
    "misma personaje",
    "mismo profesor",
    "misma profesora",
    "el presentador guardado",
    "la presentadora guardada",
    "con el mismo anfitrión",
    "con el mismo anfitrion",
)

_REUSE_SET_CUES: tuple[str, ...] = (
    "mismo escenario",
    "mismo estudio",
    "mi estudio",
    "mi escenario",
    "el escenario guardado",
    "el estudio guardado",
)

_SAVE_ENTITY_RE = re.compile(
    r"\b(?:guarda(?:r)?|registra(?:r)?|recuerda)\s+"
    r"(?:(?:a\s+)?(?:este|esta|el|la|un|una)\s+)?"
    r"(personaje|avatar|modelo|presentador(?:a)?|profesor(?:a)?|anfitri[oó]n(?:a)?|escenario|estudio|set)\s+"
    r"(?:como|llamad[oa]|(?:con|de)\s+(?:el\s+)?nombre(?:\s+de)?)\s+"
    r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ._-]{1,38})[\"”»]?",
    re.IGNORECASE,
)

# When the user attaches/edits an existing image and says "crea un avatar con nombre Jessica",
# "quiero crear un avatar llamado Jessica", or "convierte esto en avatar Jessica", treat it as saving that image.
_CREATE_ENTITY_FROM_IMAGE_RE = re.compile(
    r"^\s*(?:por\s+favor\s+)?(?:quiero\s+)?(?:crea(?:me|r)?|haz(?:me)?|hacer|genera(?:me|r)?|convierte(?:lo|la|me)?\s+(?:esto\s+|esta\s+(?:imagen|foto)\s+)?en|usa(?:r)?\s+(?:esta\s+(?:imagen|foto)\s+)?como)\s+"
    r"(?:un|una|el|la|este|esta)?\s*"
    r"(personaje|avatar|modelo|presentador(?:a)?|escenario|estudio|set)\s+"
    r"(?:(?:con|de)\s+esta\s+(?:imagen|foto)\s+)?"
    r"(?:(?:como|llamad[oa]|que\s+se\s+llame|(?:con|de|bajo)\s+(?:el\s+)?nombre(?:\s+de)?)\s+)?"
    r"[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ._-]{1,32})[\"”»]?\s*[.!?]*\s*$",
    re.IGNORECASE,
)


def _strip_accents(text: str) -> str:
    return "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )


def slugify_entity_name(name: str) -> str:
    plain = _strip_accents(name).strip()
    slug = re.sub(r"[^a-z0-9]+", "_", plain).strip("_")
    return slug[:48] or "entidad"


class SeriesEntity(BaseModel):
    """Persistent character/presenter or set reusable across episodes and chats."""

    id: str
    name: str
    slug: str
    kind: EntityKind
    visual_prompt_en: str = ""
    reference_image_path: str = ""
    presenter_loop_path: str = ""
    voice_speaker_id: str = ""
    voice_description: str = ""
    personality_es: str = ""
    persona_archetype: str = ""
    speech_style_es: str = ""
    niche_es: str = ""
    scenario_preset: str = ""
    platform_target: str = "TikTok"
    lora_filename: str = ""
    lora_trigger_word: str = ""
    lora_strength: float = 0.85
    lora_checkpoint: str = ""
    gender: Literal["female", "male", "neutral"] = "neutral"
    chat_id: str | None = None
    created_at: str = ""
    updated_at: str = ""


class SeriesVoice(BaseModel):
    """Reusable named voice profile (recorded mic, uploaded audio, or AI-designed) for F5-TTS cloning."""

    id: str
    name: str
    slug: str
    source_kind: VoiceSourceKind = "uploaded"
    wav_path: str = ""
    ref_text: str = ""
    voice_description: str = ""
    gender: Literal["female", "male", "neutral"] = "neutral"
    duration_s: float = 0.0
    sample_rate: int = 24000
    created_at: str = ""
    updated_at: str = ""


class SeriesEpisode(BaseModel):
    """Persisted episode record enabling multi-episode season continuity across turns and chats."""

    id: str
    series_slug: str
    series_title: str
    episode_number: int = 1
    episode_title: str = ""
    topic_summary_es: str = ""
    covered_points: list[str] = Field(default_factory=list)
    presenter_slug: str = ""
    set_slug: str = ""
    visual_style_en: str = ""
    aspect_ratio: Literal["16:9", "9:16"] = "16:9"
    format_kind: str = "educational"
    generation_id: str = ""
    chat_id: str | None = None
    created_at: str = ""


def detect_explicit_save_entity_command(
    prompt: str,
    *,
    has_input_image: bool = False,
) -> tuple[EntityKind, str] | None:
    """Detect chat commands like 'guarda este personaje como Profesor Kronos' or
    (when editing/attaching an image) 'crea un avatar con nombre Jessica'."""
    text = (prompt or "").strip()
    match = _SAVE_ENTITY_RE.search(text)
    if not match and has_input_image and len(text) <= 90:
        match = _CREATE_ENTITY_FROM_IMAGE_RE.search(text)
    if not match:
        return None
    raw_kind = _strip_accents(match.group(1))
    raw_name = re.sub(r"\s+", " ", match.group(2)).strip(" .,;:!?")
    if len(raw_name) < 2:
        return None
    if raw_name.lower() in {"sin fondo", "nuevo", "nueva", "adulto", "adulta", "ficticio", "ficticia"}:
        return None
    kind: EntityKind = "set" if raw_kind in ("escenario", "estudio", "set") else "character"
    return kind, raw_name


class SeriesBibleStore:
    """SQLite-backed Series Bible persisting reusable portraits, sets, loops, and voices across episodes."""

    def __init__(self, db: Database, data_path: Path) -> None:
        self.db = db
        self.data_path = Path(data_path)
        self.assets_dir = self.data_path / "series_bible"
        self.voices_dir = self.assets_dir / "voices"

    def ensure_dirs(self) -> None:
        self.assets_dir.mkdir(parents=True, exist_ok=True)
        self.voices_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _row_to_entity(row: Any) -> SeriesEntity:
        raw_gender = str(row["gender"] or "neutral").lower()
        gender: Literal["female", "male", "neutral"] = (
            raw_gender if raw_gender in ("female", "male", "neutral") else "neutral"  # type: ignore[assignment]
        )
        row_d = dict(row)
        return SeriesEntity(
            id=str(row["id"]),
            name=str(row["name"]),
            slug=str(row["slug"]),
            kind=str(row["kind"]),  # type: ignore[arg-type]
            visual_prompt_en=str(row["visual_prompt_en"] or ""),
            reference_image_path=str(row["reference_image_path"] or ""),
            presenter_loop_path=str(row["presenter_loop_path"] or ""),
            voice_speaker_id=str(row["voice_speaker_id"] or ""),
            voice_description=str(row["voice_description"] or ""),
            personality_es=str(row_d.get("personality_es") or ""),
            persona_archetype=str(row_d.get("persona_archetype") or ""),
            speech_style_es=str(row_d.get("speech_style_es") or ""),
            niche_es=str(row_d.get("niche_es") or ""),
            scenario_preset=str(row_d.get("scenario_preset") or ""),
            platform_target=str(row_d.get("platform_target") or "TikTok"),
            lora_filename=str(row_d.get("lora_filename") or ""),
            lora_trigger_word=str(row_d.get("lora_trigger_word") or ""),
            lora_strength=float(row_d.get("lora_strength") if row_d.get("lora_strength") is not None else 0.85),
            lora_checkpoint=str(row_d.get("lora_checkpoint") or ""),
            gender=gender,
            chat_id=row["chat_id"],
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    def resolve_path(self, rel_path: str) -> Path | None:
        if not rel_path:
            return None
        candidate = (self.data_path / rel_path).resolve()
        if self.data_path.resolve() not in candidate.parents:
            return None
        return candidate if candidate.exists() else None

    def list_entities(self, *, kind: EntityKind | None = None) -> list[SeriesEntity]:
        with self.db.read_connection() as conn:
            if kind:
                rows = conn.execute(
                    "SELECT * FROM series_entities WHERE kind = ? ORDER BY updated_at DESC;",
                    (kind,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM series_entities ORDER BY kind ASC, updated_at DESC;"
                ).fetchall()
        return [self._row_to_entity(r) for r in rows]

    def get_by_slug(self, slug: str) -> SeriesEntity | None:
        clean_slug = slugify_entity_name(slug)
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM series_entities WHERE slug = ?;",
                (clean_slug,),
            ).fetchone()
        return self._row_to_entity(row) if row else None

    def assign_lora_to_entity(
        self,
        slug: str,
        *,
        lora_filename: str,
        trigger_word: str = "",
        strength: float = 0.85,
        checkpoint: str = "",
    ) -> SeriesEntity:
        """Bind or clear a local SDXL character LoRA `.safetensors` on a saved avatar entity."""
        ent = self.get_by_slug(slug)
        if ent is None:
            raise ValueError(f"Personaje '{slug}' no encontrado en la Biblia.")
        clean_file = Path(lora_filename).name.strip() if lora_filename.strip() else ""
        clean_trig = (
            re.sub(r"[^a-zA-Z0-9_-]+", "_", trigger_word.strip()).strip("_")[:48]
            if trigger_word.strip()
            else (f"krnav_{ent.slug}" if clean_file else "")
        )
        clamped_strength = max(0.1, min(1.5, float(strength)))
        clean_ckpt = Path(checkpoint).name.strip() if checkpoint.strip() else ""
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE series_entities
                SET lora_filename = ?, lora_trigger_word = ?, lora_strength = ?, lora_checkpoint = ?, updated_at = ?
                WHERE slug = ?;
                """,
                (clean_file, clean_trig, clamped_strength, clean_ckpt, now, ent.slug),
            )
        updated = self.get_by_slug(ent.slug)
        assert updated is not None
        return updated

    def upsert_entity(
        self,
        *,
        name: str,
        kind: EntityKind,
        visual_prompt_en: str = "",
        source_image_path: Path | None = None,
        source_loop_path: Path | None = None,
        voice_speaker_id: str = "",
        voice_description: str = "",
        personality_es: str = "",
        persona_archetype: str = "",
        speech_style_es: str = "",
        niche_es: str = "",
        scenario_preset: str = "",
        platform_target: str = "",
        gender: Literal["female", "male", "neutral"] = "neutral",
        chat_id: str | None = None,
    ) -> SeriesEntity:
        """Create or update a persistent Series Bible entity, copying reference media into `data/series_bible/`."""
        self.ensure_dirs()
        clean_name = re.sub(r"\s+", " ", (name or "").strip())[:48] or (
            "Presentador" if kind == "character" else "Estudio"
        )
        slug = slugify_entity_name(clean_name)
        existing = self.get_by_slug(slug)
        now = utc_now_iso()

        rel_img = existing.reference_image_path if existing else ""
        if source_image_path is not None and source_image_path.exists():
            ext = source_image_path.suffix.lower() if source_image_path.suffix else ".png"
            dest_img = self.assets_dir / f"{slug}_ref{ext}"
            if source_image_path.resolve() != dest_img.resolve():
                shutil.copy2(source_image_path, dest_img)
            rel_img = f"series_bible/{dest_img.name}"

        rel_loop = existing.presenter_loop_path if existing else ""
        if source_loop_path is not None and source_loop_path.exists():
            dest_loop = self.assets_dir / f"{slug}_loop.mp4"
            if source_loop_path.resolve() != dest_loop.resolve():
                shutil.copy2(source_loop_path, dest_loop)
            rel_loop = f"series_bible/{dest_loop.name}"

        final_prompt = (visual_prompt_en or (existing.visual_prompt_en if existing else "")).strip()
        final_voice_id = (
            voice_speaker_id
            or (existing.voice_speaker_id if existing else "")
            or (f"presenter_{slug}" if kind == "character" else "")
        )
        final_voice_desc = (voice_description or (existing.voice_description if existing else "")).strip()
        final_personality = (
            personality_es.strip()
            if personality_es is not None and personality_es.strip()
            else (existing.personality_es if existing else "")
        )
        final_archetype = (
            persona_archetype.strip()
            if persona_archetype and persona_archetype.strip()
            else (existing.persona_archetype if existing else "")
        )
        final_speech_style = (
            speech_style_es.strip()
            if speech_style_es and speech_style_es.strip()
            else (existing.speech_style_es if existing else "")
        )
        final_niche = (
            niche_es.strip()
            if niche_es and niche_es.strip()
            else (existing.niche_es if existing else "")
        )
        final_scenario = (
            scenario_preset.strip()
            if scenario_preset and scenario_preset.strip()
            else (existing.scenario_preset if existing else "")
        )
        final_platform = (
            platform_target.strip()
            if platform_target and platform_target.strip()
            else (existing.platform_target if existing else "TikTok")
        )
        final_gender = gender if gender != "neutral" else (existing.gender if existing else "neutral")

        with self.db.transaction() as conn:
            if existing:
                conn.execute(
                    """
                    UPDATE series_entities
                    SET name = ?, kind = ?, visual_prompt_en = ?, reference_image_path = ?,
                        presenter_loop_path = ?, voice_speaker_id = ?, voice_description = ?,
                        personality_es = ?, persona_archetype = ?, speech_style_es = ?,
                        niche_es = ?, scenario_preset = ?, platform_target = ?,
                        gender = ?, chat_id = COALESCE(?, chat_id), updated_at = ?
                    WHERE slug = ?;
                    """,
                    (
                        clean_name,
                        kind,
                        final_prompt,
                        rel_img,
                        rel_loop,
                        final_voice_id,
                        final_voice_desc,
                        final_personality,
                        final_archetype,
                        final_speech_style,
                        final_niche,
                        final_scenario,
                        final_platform,
                        final_gender,
                        chat_id,
                        now,
                        slug,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO series_entities (
                        id, name, slug, kind, visual_prompt_en, reference_image_path,
                        presenter_loop_path, voice_speaker_id, voice_description,
                        personality_es, persona_archetype, speech_style_es,
                        niche_es, scenario_preset, platform_target,
                        gender, chat_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        uuid.uuid4().hex,
                        clean_name,
                        slug,
                        kind,
                        final_prompt,
                        rel_img,
                        rel_loop,
                        final_voice_id,
                        final_voice_desc,
                        final_personality,
                        final_archetype,
                        final_speech_style,
                        final_niche,
                        final_scenario,
                        final_platform,
                        final_gender,
                        chat_id,
                        now,
                        now,
                    ),
                )
        updated = self.get_by_slug(slug)
        assert updated is not None
        return updated

    def update_entity_profile(
        self,
        slug: str,
        *,
        personality_es: str | None = None,
        persona_archetype: str | None = None,
        speech_style_es: str | None = None,
        niche_es: str | None = None,
        scenario_preset: str | None = None,
        platform_target: str | None = None,
        visual_prompt_en: str | None = None,
        voice_description: str | None = None,
        gender: Literal["female", "male", "neutral"] | None = None,
        voice_slug: str | None = None,
        update_voice: bool = False,
        source_image_path: Path | None = None,
    ) -> SeriesEntity | None:
        """Edit an existing character's personality/niche/scenario, gender, avatar photo, or linked voice."""
        existing = self.get_by_slug(slug)
        if existing is None:
            return None
        self.ensure_dirs()
        rel_img = existing.reference_image_path
        if source_image_path is not None and source_image_path.exists():
            ext = source_image_path.suffix.lower() if source_image_path.suffix else ".png"
            dest_img = self.assets_dir / f"{existing.slug}_ref{ext}"
            if source_image_path.resolve() != dest_img.resolve():
                shutil.copy2(source_image_path, dest_img)
            rel_img = f"series_bible/{dest_img.name}"

        next_personality = (
            re.sub(r"\s+", " ", personality_es.strip())[:240]
            if personality_es is not None
            else existing.personality_es
        )
        next_archetype = (
            persona_archetype.strip()[:32]
            if persona_archetype is not None
            else existing.persona_archetype
        )
        next_speech_style = (
            re.sub(r"\s+", " ", speech_style_es.strip())[:220]
            if speech_style_es is not None
            else existing.speech_style_es
        )
        next_niche = (
            re.sub(r"\s+", " ", niche_es.strip())[:140]
            if niche_es is not None
            else existing.niche_es
        )
        next_scenario = (
            scenario_preset.strip()[:48]
            if scenario_preset is not None
            else existing.scenario_preset
        )
        next_platform = (
            platform_target.strip()[:32]
            if platform_target is not None and platform_target.strip()
            else existing.platform_target
        )
        next_prompt = (
            visual_prompt_en.strip()[:960]
            if visual_prompt_en is not None
            else existing.visual_prompt_en
        )
        next_voice_desc = (
            voice_description.strip()[:320]
            if voice_description is not None
            else existing.voice_description
        )
        next_gender = gender if gender is not None else existing.gender
        next_voice_id = existing.voice_speaker_id
        if update_voice:
            if voice_slug and voice_slug.strip():
                voice = self.get_voice_by_slug(voice_slug)
                if voice is None:
                    raise ValueError(f"Voz '{voice_slug}' no encontrada en la Biblia de Serie.")
                next_voice_id = f"voice:{voice.slug}"
            else:
                next_voice_id = f"chat_{existing.slug}"

        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE series_entities
                SET personality_es = ?, persona_archetype = ?, speech_style_es = ?,
                    niche_es = ?, scenario_preset = ?, platform_target = ?,
                    visual_prompt_en = ?, voice_description = ?, gender = ?,
                    voice_speaker_id = ?, reference_image_path = ?, updated_at = ?
                WHERE slug = ?;
                """,
                (
                    next_personality,
                    next_archetype,
                    next_speech_style,
                    next_niche,
                    next_scenario,
                    next_platform,
                    next_prompt,
                    next_voice_desc,
                    next_gender,
                    next_voice_id,
                    rel_img,
                    utc_now_iso(),
                    existing.slug,
                ),
            )
        return self.get_by_slug(existing.slug)

    def delete_entity(self, slug: str) -> bool:
        existing = self.get_by_slug(slug)
        if not existing:
            return False
        for rel in (existing.reference_image_path, existing.presenter_loop_path):
            p = self.resolve_path(rel)
            if p is not None and self.assets_dir.resolve() in p.parents:
                p.unlink(missing_ok=True)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM series_entities WHERE slug = ?;", (existing.slug,))
        return True

    def find_matching_entities(
        self,
        prompt: str,
        *,
        presenter_name_hint: str = "",
        set_name_hint: str = "",
    ) -> tuple[SeriesEntity | None, SeriesEntity | None]:
        """Match any saved character/presenter and set mentioned in `prompt` or via reuse phrases."""
        plain_prompt = f" {_strip_accents(prompt)} "
        entities = self.list_entities()
        chars = [e for e in entities if e.kind == "character"]
        sets = [e for e in entities if e.kind == "set"]

        matched_char: SeriesEntity | None = None
        if presenter_name_hint:
            matched_char = self.get_by_slug(presenter_name_hint)
        if matched_char is None:
            for ent in chars:
                plain_name = _strip_accents(ent.name)
                if plain_name and f" {plain_name} " in plain_prompt:
                    matched_char = ent
                    break
        if matched_char is None and chars and any(c in plain_prompt for c in _REUSE_PRESENTER_CUES):
            matched_char = chars[0]

        matched_set: SeriesEntity | None = None
        if set_name_hint:
            matched_set = self.get_by_slug(set_name_hint)
        if matched_set is None:
            for ent in sets:
                plain_name = _strip_accents(ent.name)
                if plain_name and f" {plain_name} " in plain_prompt:
                    matched_set = ent
                    break
        if matched_set is None and sets and any(c in plain_prompt for c in _REUSE_SET_CUES):
            matched_set = sets[0]

        return matched_char, matched_set

    @staticmethod
    def _row_to_episode(row: Any) -> SeriesEpisode:
        raw_ar = str(row["aspect_ratio"] or "16:9")
        ar: Literal["16:9", "9:16"] = "9:16" if raw_ar == "9:16" else "16:9"
        try:
            pts = json.loads(str(row["covered_points_json"] or "[]"))
            points = [str(x).strip() for x in pts if str(x).strip()] if isinstance(pts, list) else []
        except (ValueError, TypeError):
            points = []
        return SeriesEpisode(
            id=str(row["id"]),
            series_slug=str(row["series_slug"]),
            series_title=str(row["series_title"]),
            episode_number=int(row["episode_number"] or 1),
            episode_title=str(row["episode_title"] or ""),
            topic_summary_es=str(row["topic_summary_es"] or ""),
            covered_points=points,
            presenter_slug=str(row["presenter_slug"] or ""),
            set_slug=str(row["set_slug"] or ""),
            visual_style_en=str(row["visual_style_en"] or ""),
            aspect_ratio=ar,
            format_kind=str(row["format_kind"] or "educational"),
            generation_id=str(row["generation_id"] or ""),
            chat_id=row["chat_id"],
            created_at=str(row["created_at"] or ""),
        )

    def record_episode(
        self,
        *,
        series_title: str,
        series_slug: str = "",
        episode_number: int | None = None,
        episode_title: str = "",
        topic_summary_es: str = "",
        covered_points: list[str] | None = None,
        presenter_slug: str = "",
        set_slug: str = "",
        visual_style_en: str = "",
        aspect_ratio: Literal["16:9", "9:16"] = "16:9",
        format_kind: str = "educational",
        generation_id: str = "",
        chat_id: str | None = None,
    ) -> SeriesEpisode:
        """Persist a completed episode so future chapters continue seamlessly without repeating points."""
        clean_title = re.sub(r"\s+", " ", (series_title or "").strip())[:70] or "Serie KRONOS"
        slug = slugify_entity_name(series_slug or clean_title)
        existing = self.list_episodes(series_slug=slug)
        next_num = (
            int(episode_number)
            if (episode_number is not None and episode_number >= 1)
            else ((max(ep.episode_number for ep in existing) + 1) if existing else 1)
        )
        pts = [re.sub(r"\s+", " ", p.strip())[:90] for p in (covered_points or []) if p.strip()][:12]
        ep_id = uuid.uuid4().hex
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO series_episodes (
                    id, series_slug, series_title, episode_number, episode_title,
                    topic_summary_es, covered_points_json, presenter_slug, set_slug,
                    visual_style_en, aspect_ratio, format_kind, generation_id, chat_id, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                """,
                (
                    ep_id,
                    slug,
                    clean_title,
                    next_num,
                    (episode_title or clean_title)[:80],
                    (topic_summary_es or "")[:320],
                    json.dumps(pts, ensure_ascii=False),
                    presenter_slug,
                    set_slug,
                    visual_style_en[:280],
                    aspect_ratio,
                    format_kind,
                    generation_id,
                    chat_id,
                    now,
                ),
            )
        eps = self.list_episodes(series_slug=slug)
        return next(ep for ep in eps if ep.id == ep_id)

    def list_episodes(
        self,
        *,
        series_slug: str | None = None,
        chat_id: str | None = None,
    ) -> list[SeriesEpisode]:
        with self.db.read_connection() as conn:
            if series_slug:
                clean = slugify_entity_name(series_slug)
                rows = conn.execute(
                    "SELECT * FROM series_episodes WHERE series_slug = ? ORDER BY episode_number ASC, created_at ASC;",
                    (clean,),
                ).fetchall()
            elif chat_id:
                rows = conn.execute(
                    "SELECT * FROM series_episodes WHERE chat_id = ? ORDER BY created_at DESC;",
                    (chat_id,),
                ).fetchall()
            else:
                rows = conn.execute(
                    "SELECT * FROM series_episodes ORDER BY created_at DESC;"
                ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def list_episodes_by_presenter(self, presenter_slug: str, *, limit: int = 30) -> list[SeriesEpisode]:
        """Return chronological episodes hosted by a specific creator persona for niche anti-repetition."""
        clean = slugify_entity_name(presenter_slug)
        with self.db.read_connection() as conn:
            rows = conn.execute(
                """
                SELECT * FROM series_episodes
                WHERE presenter_slug = ?
                ORDER BY episode_number ASC, created_at ASC
                LIMIT ?;
                """,
                (clean, max(1, min(100, int(limit)))),
            ).fetchall()
        return [self._row_to_episode(r) for r in rows]

    def delete_series_episodes(self, series_slug: str) -> int:
        clean = slugify_entity_name(series_slug)
        with self.db.transaction() as conn:
            cur = conn.execute("DELETE FROM series_episodes WHERE series_slug = ?;", (clean,))
            return int(cur.rowcount or 0)

    def find_series_for_continuation(
        self,
        prompt: str,
        *,
        chat_id: str | None = None,
    ) -> list[SeriesEpisode]:
        """Resolve ordered prior episodes of the series the user wants to continue."""
        plain_prompt = f" {_strip_accents(prompt)} "
        all_eps = self.list_episodes()
        if not all_eps:
            return []

        # 1. Explicit series title match anywhere in prompt (works across chats!)
        seen_slugs: set[str] = set()
        for ep in all_eps:
            if ep.series_slug in seen_slugs:
                continue
            seen_slugs.add(ep.series_slug)
            plain_title = _strip_accents(ep.series_title)
            if len(plain_title) >= 4 and f" {plain_title} " in plain_prompt:
                return self.list_episodes(series_slug=ep.series_slug)

        # 2. Most recent series inside the current chat ("haz el episodio 2 de esta serie")
        if chat_id:
            chat_eps = self.list_episodes(chat_id=chat_id)
            if chat_eps:
                return self.list_episodes(series_slug=chat_eps[0].series_slug)

        # 3. Fallback to most recently created series globally
        return self.list_episodes(series_slug=all_eps[0].series_slug)

    # ── Named Reusable Voice Library (`series_voices`) ──

    @staticmethod
    def _row_to_voice(row: Any) -> SeriesVoice:
        raw_gender = str(row["gender"] or "neutral").lower()
        gender: Literal["female", "male", "neutral"] = (
            raw_gender if raw_gender in ("female", "male", "neutral") else "neutral"  # type: ignore[assignment]
        )
        raw_src = str(row["source_kind"] or "uploaded").lower()
        src_kind: VoiceSourceKind = (
            raw_src if raw_src in ("recorded", "uploaded", "designed") else "uploaded"  # type: ignore[assignment]
        )
        return SeriesVoice(
            id=str(row["id"]),
            name=str(row["name"]),
            slug=str(row["slug"]),
            source_kind=src_kind,
            wav_path=str(row["wav_path"] or ""),
            ref_text=str(row["ref_text"] or ""),
            voice_description=str(row["voice_description"] or ""),
            gender=gender,
            duration_s=float(row["duration_s"] or 0.0),
            sample_rate=int(row["sample_rate"] or 24000),
            created_at=str(row["created_at"] or ""),
            updated_at=str(row["updated_at"] or ""),
        )

    def list_voices(self) -> list[SeriesVoice]:
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM series_voices ORDER BY updated_at DESC;"
            ).fetchall()
        return [self._row_to_voice(r) for r in rows]

    def get_voice_by_slug(self, slug: str) -> SeriesVoice | None:
        clean_slug = slugify_entity_name(slug)
        with self.db.read_connection() as conn:
            row = conn.execute(
                "SELECT * FROM series_voices WHERE slug = ?;",
                (clean_slug,),
            ).fetchone()
        return self._row_to_voice(row) if row else None

    def upsert_voice(
        self,
        *,
        name: str,
        source_kind: VoiceSourceKind = "uploaded",
        source_wav_path: Path,
        ref_text: str,
        voice_description: str = "",
        gender: Literal["female", "male", "neutral"] = "neutral",
        duration_s: float = 0.0,
        sample_rate: int = 24000,
    ) -> SeriesVoice:
        """Persist a named reusable voice clip inside `data/series_bible/voices/` and SQLite."""
        self.ensure_dirs()
        clean_name = re.sub(r"\s+", " ", (name or "").strip())[:48] or "Mi Voz"
        slug = slugify_entity_name(clean_name)
        existing = self.get_voice_by_slug(slug)
        now = utc_now_iso()

        src = Path(source_wav_path)
        if not src.exists() or src.stat().st_size < 1024:
            raise FileNotFoundError(f"Muestra WAV inválida para voz '{clean_name}': {src}")
        dest_wav = self.voices_dir / f"{slug}.wav"
        if src.resolve() != dest_wav.resolve():
            shutil.copy2(src, dest_wav)
        rel_wav = f"series_bible/voices/{dest_wav.name}"
        clean_ref = re.sub(r"\s+", " ", (ref_text or "").strip())[:320]

        with self.db.transaction() as conn:
            if existing:
                conn.execute(
                    """
                    UPDATE series_voices
                    SET name = ?, source_kind = ?, wav_path = ?, ref_text = ?,
                        voice_description = ?, gender = ?, duration_s = ?, sample_rate = ?, updated_at = ?
                    WHERE slug = ?;
                    """,
                    (
                        clean_name,
                        source_kind,
                        rel_wav,
                        clean_ref,
                        voice_description.strip()[:320],
                        gender,
                        round(float(duration_s), 2),
                        int(sample_rate or 24000),
                        now,
                        slug,
                    ),
                )
            else:
                conn.execute(
                    """
                    INSERT INTO series_voices (
                        id, name, slug, source_kind, wav_path, ref_text,
                        voice_description, gender, duration_s, sample_rate, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
                    """,
                    (
                        uuid.uuid4().hex,
                        clean_name,
                        slug,
                        source_kind,
                        rel_wav,
                        clean_ref,
                        voice_description.strip()[:320],
                        gender,
                        round(float(duration_s), 2),
                        int(sample_rate or 24000),
                        now,
                        now,
                    ),
                )
        saved = self.get_voice_by_slug(slug)
        assert saved is not None
        return saved

    def delete_voice(self, slug: str) -> bool:
        existing = self.get_voice_by_slug(slug)
        if not existing:
            return False
        p = self.resolve_path(existing.wav_path)
        if p is not None and self.assets_dir.resolve() in p.parents:
            p.unlink(missing_ok=True)
        with self.db.transaction() as conn:
            conn.execute("DELETE FROM series_voices WHERE slug = ?;", (existing.slug,))
            # Unbind any character pointing to this deleted named voice
            conn.execute(
                "UPDATE series_entities SET voice_speaker_id = 'presenter_' || slug WHERE voice_speaker_id = ?;",
                (f"voice:{existing.slug}",),
            )
        return True

    def assign_voice_to_entity(self, entity_slug: str, voice_slug: str | None) -> SeriesEntity | None:
        """Bind (or unbind when `voice_slug` is None/empty) a named SeriesVoice to a character."""
        ent = self.get_by_slug(entity_slug)
        if ent is None:
            return None
        if voice_slug:
            voice = self.get_voice_by_slug(voice_slug)
            if voice is None:
                raise ValueError(f"Voz '{voice_slug}' no encontrada.")
            new_speaker_id = f"voice:{voice.slug}"
            new_desc = voice.voice_description or ent.voice_description
            new_gender = voice.gender if voice.gender != "neutral" else ent.gender
        else:
            new_speaker_id = f"presenter_{ent.slug}" if ent.kind == "character" else ""
            new_desc = ent.voice_description
            new_gender = ent.gender
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                UPDATE series_entities
                SET voice_speaker_id = ?, voice_description = ?, gender = ?, updated_at = ?
                WHERE slug = ?;
                """,
                (new_speaker_id, new_desc, new_gender, now, ent.slug),
            )
        return self.get_by_slug(ent.slug)

    def resolve_entity_linked_voice(self, entity: SeriesEntity | None) -> SeriesVoice | None:
        """Return the named `SeriesVoice` explicitly bound to `entity`, if any."""
        if entity is None or not entity.voice_speaker_id.startswith("voice:"):
            return None
        v_slug = entity.voice_speaker_id.removeprefix("voice:").strip()
        voice = self.get_voice_by_slug(v_slug)
        if voice is None:
            return None
        wav_p = self.resolve_path(voice.wav_path)
        return voice if (wav_p is not None and wav_p.exists()) else None

    def find_matching_voice(self, prompt: str) -> SeriesVoice | None:
        """Match a saved named voice mentioned in `prompt` ('con la voz de Carlos', 'con mi voz', etc.)."""
        voices = [v for v in self.list_voices() if self.resolve_path(v.wav_path) is not None]
        if not voices:
            return None

        plain_prompt = f" {_strip_accents(prompt)} "

        # 1. Explicit voice name match (longest name first so 'Voz Carlos Epica' beats 'Carlos')
        for v in sorted(voices, key=lambda x: len(x.name), reverse=True):
            plain_name = _strip_accents(v.name)
            if not plain_name:
                continue
            # Require either voice cue in prompt or exact 'voz <name>' / 'voz de <name>' phrase
            if (
                f" voz de {plain_name} " in plain_prompt
                or f" voz {plain_name} " in plain_prompt
                or (" voz " in plain_prompt and f" {plain_name} " in plain_prompt)
            ):
                return v

        # 2. Match explicit regex capture against slugs
        m = _VOICE_MENTION_RE.search(prompt or "")
        if m:
            raw_cand = _strip_accents(m.group(1))
            for v in voices:
                pn = _strip_accents(v.name)
                if pn and raw_cand.startswith(pn):
                    return v

        # 3. "con mi voz" / "usa mi voz" -> prefer recorded mic voice, then 'mi_voz', then most recent
        if any(cue in plain_prompt for cue in _MY_VOICE_CUES):
            recorded = [v for v in voices if v.source_kind == "recorded"]
            if recorded:
                return recorded[0]
            by_slug = next((v for v in voices if v.slug == "mi_voz"), None)
            return by_slug or voices[0]

        return None

    # ── Portable Community Backup / Restore (.zip) ──

    def export_bible_zip(self, dest_zip: Path) -> dict[str, int]:
        """Bundle all characters, sets, named voices, season episodes, and asset files into a portable `.zip`."""
        entities = self.list_entities()
        voices = self.list_voices()
        episodes = self.list_episodes()
        dest = Path(dest_zip)
        dest.parent.mkdir(parents=True, exist_ok=True)

        manifest: dict[str, Any] = {
            "schema_version": 1,
            "exported_at": utc_now_iso(),
            "entities": [e.model_dump() for e in entities],
            "voices": [v.model_dump() for v in voices],
            "episodes": [ep.model_dump() for ep in episodes],
        }
        added_files: set[str] = set()
        with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("bible_manifest.json", json.dumps(manifest, ensure_ascii=False, indent=2))
            for ent in entities:
                for rel_field in (ent.reference_image_path, ent.presenter_loop_path):
                    if not rel_field:
                        continue
                    p = self.resolve_path(rel_field)
                    arc = f"files/{Path(rel_field).as_posix().lstrip('/')}"
                    if p is not None and p.exists() and arc not in added_files:
                        zf.write(p, arcname=arc)
                        added_files.add(arc)
            for v in voices:
                if not v.wav_path:
                    continue
                p = self.resolve_path(v.wav_path)
                arc = f"files/{Path(v.wav_path).as_posix().lstrip('/')}"
                if p is not None and p.exists() and arc not in added_files:
                    zf.write(p, arcname=arc)
                    added_files.add(arc)

        return {
            "entities": len(entities),
            "voices": len(voices),
            "episodes": len(episodes),
            "files": len(added_files),
        }

    def import_bible_zip(self, src_zip: Path) -> dict[str, int]:
        """Safely import a portable `.zip` Bible bundle (merges voices, characters/sets, and seasons)."""
        src = Path(src_zip)
        if not src.exists() or not zipfile.is_zipfile(src):
            raise ValueError("El archivo no es un respaldo .zip válido de KRONOS STUDIO.")

        with zipfile.ZipFile(src, "r") as zf:
            names = set(zf.namelist())
            if "bible_manifest.json" not in names:
                raise ValueError("El archivo .zip no contiene bible_manifest.json.")
            try:
                manifest = json.loads(zf.read("bible_manifest.json").decode("utf-8"))
            except (UnicodeDecodeError, ValueError) as exc:
                raise ValueError("Manifiesto bible_manifest.json inválido.") from exc
            if not isinstance(manifest, dict):
                raise TypeError("Formato de manifiesto inválido.")

            # Extract embedded asset files safely inside an isolated temporary directory (Zip Slip guard!)
            self.ensure_dirs()
            with tempfile.TemporaryDirectory(dir=str(self.data_path)) as td:
                td_root = Path(td).resolve()
                extracted_map: dict[str, Path] = {}
                for info in zf.infolist():
                    if info.is_dir() or not info.filename.startswith("files/"):
                        continue
                    rel_part = info.filename.removeprefix("files/").lstrip("/")
                    if ".." in Path(rel_part).parts:
                        continue
                    target = (td_root / rel_part).resolve()
                    if td_root not in target.parents:
                        continue
                    if info.file_size > 80 * 1024 * 1024:
                        continue
                    target.parent.mkdir(parents=True, exist_ok=True)
                    target.write_bytes(zf.read(info.filename))
                    extracted_map[rel_part] = target

                imp_voices = 0
                for row in manifest.get("voices") or []:
                    if not isinstance(row, dict):
                        continue
                    wav_rel = str(row.get("wav_path") or "").lstrip("/")
                    wav_local = extracted_map.get(wav_rel)
                    name = str(row.get("name") or "").strip()
                    if not name or wav_local is None or not wav_local.exists():
                        continue
                    raw_src = str(row.get("source_kind") or "uploaded")
                    sk: VoiceSourceKind = raw_src if raw_src in ("recorded", "uploaded", "designed") else "uploaded"  # type: ignore[assignment]
                    raw_g = str(row.get("gender") or "neutral")
                    g: Literal["female", "male", "neutral"] = raw_g if raw_g in ("female", "male", "neutral") else "neutral"  # type: ignore[assignment]
                    self.upsert_voice(
                        name=name,
                        source_kind=sk,
                        source_wav_path=wav_local,
                        ref_text=str(row.get("ref_text") or ""),
                        voice_description=str(row.get("voice_description") or ""),
                        gender=g,
                        duration_s=float(row.get("duration_s") or 0.0),
                        sample_rate=int(row.get("sample_rate") or 24000),
                    )
                    imp_voices += 1

                imp_entities = 0
                for row in manifest.get("entities") or []:
                    if not isinstance(row, dict):
                        continue
                    name = str(row.get("name") or "").strip()
                    if not name:
                        continue
                    raw_kind = str(row.get("kind") or "character")
                    ek: EntityKind = "set" if raw_kind == "set" else "character"
                    raw_g = str(row.get("gender") or "neutral")
                    g = raw_g if raw_g in ("female", "male", "neutral") else "neutral"  # type: ignore[assignment]
                    img_rel = str(row.get("reference_image_path") or "").lstrip("/")
                    loop_rel = str(row.get("presenter_loop_path") or "").lstrip("/")
                    self.upsert_entity(
                        name=name,
                        kind=ek,
                        visual_prompt_en=str(row.get("visual_prompt_en") or ""),
                        source_image_path=extracted_map.get(img_rel),
                        source_loop_path=extracted_map.get(loop_rel),
                        voice_speaker_id=str(row.get("voice_speaker_id") or ""),
                        voice_description=str(row.get("voice_description") or ""),
                        personality_es=str(row.get("personality_es") or ""),
                        persona_archetype=str(row.get("persona_archetype") or ""),
                        speech_style_es=str(row.get("speech_style_es") or ""),
                        niche_es=str(row.get("niche_es") or ""),
                        scenario_preset=str(row.get("scenario_preset") or ""),
                        platform_target=str(row.get("platform_target") or "TikTok"),
                        gender=g,
                    )
                    imp_entities += 1

                imp_episodes = 0
                existing_ep_keys = {
                    (ep.series_slug, ep.episode_number) for ep in self.list_episodes()
                }
                for row in manifest.get("episodes") or []:
                    if not isinstance(row, dict):
                        continue
                    stitle = str(row.get("series_title") or "").strip()
                    sslug = str(row.get("series_slug") or "").strip() or slugify_entity_name(stitle)
                    ep_num = int(row.get("episode_number") or 1)
                    if not stitle or (sslug, ep_num) in existing_ep_keys:
                        continue
                    raw_ar = str(row.get("aspect_ratio") or "9:16")
                    ar: Literal["16:9", "9:16"] = "16:9" if raw_ar == "16:9" else "9:16"
                    self.record_episode(
                        series_title=stitle,
                        series_slug=sslug,
                        episode_number=ep_num,
                        episode_title=str(row.get("episode_title") or stitle),
                        topic_summary_es=str(row.get("topic_summary_es") or ""),
                        covered_points=[str(x) for x in (row.get("covered_points") or [])],
                        presenter_slug=str(row.get("presenter_slug") or ""),
                        set_slug=str(row.get("set_slug") or ""),
                        visual_style_en=str(row.get("visual_style_en") or ""),
                        aspect_ratio=ar,
                        format_kind=str(row.get("format_kind") or "educational"),
                    )
                    existing_ep_keys.add((sslug, ep_num))
                    imp_episodes += 1

        return {
            "imported_entities": imp_entities,
            "imported_voices": imp_voices,
            "imported_episodes": imp_episodes,
        }
