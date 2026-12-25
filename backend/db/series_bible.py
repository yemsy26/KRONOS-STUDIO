"""Persistent Series Bible store (characters, presenters, sets & reusable presenter loops in SQLite)."""

from __future__ import annotations

import json
import re
import shutil
import unicodedata
import uuid
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field

from backend.db.database import Database, utc_now_iso

EntityKind = Literal["character", "set"]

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
    r"(?:(?:a\s+)?(?:este|esta|el|la)\s+)?"
    r"(personaje|presentador(?:a)?|profesor(?:a)?|anfitri[oó]n(?:a)?|escenario|estudio|set)\s+"
    r"(?:como|llamad[oa])\s+[\"“«]?([A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9][A-Za-zÁÉÍÓÚÜÑáéíóúüñ0-9 ._-]{1,38})[\"”»]?",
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
    gender: Literal["female", "male", "neutral"] = "neutral"
    chat_id: str | None = None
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


def detect_explicit_save_entity_command(prompt: str) -> tuple[EntityKind, str] | None:
    """Detect chat commands like 'guarda este personaje como Profesor Kronos'."""
    match = _SAVE_ENTITY_RE.search(prompt or "")
    if not match:
        return None
    raw_kind = _strip_accents(match.group(1))
    raw_name = re.sub(r"\s+", " ", match.group(2)).strip(" .,;:!?")
    if len(raw_name) < 2:
        return None
    kind: EntityKind = "set" if raw_kind in ("escenario", "estudio", "set") else "character"
    return kind, raw_name


class SeriesBibleStore:
    """SQLite-backed Series Bible persisting reusable portraits, sets, loops, and voices across episodes."""

    def __init__(self, db: Database, data_path: Path) -> None:
        self.db = db
        self.data_path = Path(data_path)
        self.assets_dir = self.data_path / "series_bible"

    def ensure_dirs(self) -> None:
        self.assets_dir.mkdir(parents=True, exist_ok=True)

    @staticmethod
    def _row_to_entity(row: Any) -> SeriesEntity:
        raw_gender = str(row["gender"] or "neutral").lower()
        gender: Literal["female", "male", "neutral"] = (
            raw_gender if raw_gender in ("female", "male", "neutral") else "neutral"  # type: ignore[assignment]
        )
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
        final_gender = gender if gender != "neutral" else (existing.gender if existing else "neutral")

        with self.db.transaction() as conn:
            if existing:
                conn.execute(
                    """
                    UPDATE series_entities
                    SET name = ?, kind = ?, visual_prompt_en = ?, reference_image_path = ?,
                        presenter_loop_path = ?, voice_speaker_id = ?, voice_description = ?,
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
                        gender, chat_id, created_at, updated_at
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?);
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
                        final_gender,
                        chat_id,
                        now,
                        now,
                    ),
                )
        updated = self.get_by_slug(slug)
        assert updated is not None
        return updated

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
