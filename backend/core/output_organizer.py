"""Organized output directory planner, local File Explorer launcher, and legacy folder organizer.

Stores every generated video and image in clean human-readable folders by local creation date and type:
`data/outputs/<YYYY-MM-DD>/<categoria>/<HHMM>_<titulo_slug>_<id6>.<ext>`
so creators can open and use files directly in Windows Explorer without downloading duplicate copies.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
import sys
import unicodedata
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

from backend.db.database import Database

logger = logging.getLogger(__name__)

OutputCategory = Literal[
    "historias_chat",
    "retos_virales",
    "series_tutoriales",
    "videos_cine",
    "fotos_movil",
    "estudio_avatar",
    "imagenes",
]


def _slugify_filename_part(text: str, max_len: int = 38) -> str:
    plain = "".join(
        ch for ch in unicodedata.normalize("NFD", (text or "").lower()) if not unicodedata.combining(ch)
    )
    slug = re.sub(r"[^a-z0-9]+", "_", plain).strip("_")
    return slug[:max_len].strip("_") or "creacion"


def to_relative_data_path(data_dir: Path, target_path: Path) -> str:
    """Return a POSIX relative path under `data_dir` (e.g. `outputs/2026-12-26/historias_chat/...mp4`)."""
    base = data_dir.resolve()
    tgt = target_path.resolve()
    try:
        return tgt.relative_to(base).as_posix()
    except ValueError:
        return f"outputs/{tgt.name}"


def build_organized_output_path(
    *,
    data_dir: Path,
    category: OutputCategory,
    title_or_prompt: str,
    gen_id: str,
    ext: str,
    suffix: str = "",
    created_dt: datetime | None = None,
) -> tuple[Path, str]:
    """Create `data/outputs/<YYYY-MM-DD>/<category>/` and return `(abs_path, rel_posix_path)`."""
    now = created_dt or datetime.now()
    date_folder = now.strftime("%Y-%m-%d")
    time_prefix = now.strftime("%H%M")
    clean_ext = ext if ext.startswith(".") else f".{ext}"
    slug = _slugify_filename_part(title_or_prompt)
    short_id = re.sub(r"[^a-zA-Z0-9]", "", gen_id)[:6] or "000000"
    clean_suffix = _slugify_filename_part(suffix, max_len=16) if suffix else ""
    stem = (
        f"{time_prefix}_{slug}_{short_id}_{clean_suffix}"
        if clean_suffix
        else f"{time_prefix}_{slug}_{short_id}"
    )

    folder = (data_dir / "outputs" / date_folder / category).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    abs_path = folder / f"{stem}{clean_ext.lower()}"
    return abs_path, to_relative_data_path(data_dir, abs_path)


def move_file_into_organized_folder(
    *,
    src_path: Path,
    data_dir: Path,
    category: OutputCategory,
    title_or_prompt: str,
    gen_id: str,
    suffix: str = "",
    created_dt: datetime | None = None,
) -> tuple[Path, str]:
    """Move an existing output file into its organized `YYYY-MM-DD/<category>/` folder."""
    ext = src_path.suffix.lower() or ".png"
    dest_path, rel_path = build_organized_output_path(
        data_dir=data_dir,
        category=category,
        title_or_prompt=title_or_prompt,
        gen_id=gen_id,
        ext=ext,
        suffix=suffix,
        created_dt=created_dt,
    )
    if src_path.resolve() != dest_path.resolve():
        shutil.move(str(src_path), str(dest_path))
    return dest_path, rel_path


def cleanup_empty_output_parents(path: Path, outputs_root: Path) -> None:
    """Remove empty `<category>` / `<YYYY-MM-DD>` subfolders cleanly after deleting an asset."""
    root = outputs_root.resolve()
    cur = path.resolve().parent
    while cur != root and root in cur.parents:
        try:
            if any(cur.iterdir()):
                break
            cur.rmdir()
            cur = cur.parent
        except OSError:
            break


def open_path_in_file_manager(
    *,
    data_dir: Path,
    target_path: Path,
    select_file: bool = True,
) -> dict[str, Any]:
    """Open the local OS file manager directly at `target_path` (strictly inside `data_dir`)."""
    base = data_dir.resolve()
    target = target_path.resolve()
    if target != base and base not in target.parents:
        raise ValueError("Ruta fuera del directorio de datos permitido.")

    if not target.exists():
        # If exact file was moved/missing, try opening its parent folder if inside data_dir
        if target.parent.exists() and (target.parent == base or base in target.parent.parents):
            target = target.parent
            select_file = False
        else:
            raise FileNotFoundError("El archivo o carpeta ya no existe en disco.")

    folder = target.parent if target.is_file() else target
    if os.environ.get("KRONOS_DISABLE_OS_OPEN") == "1":
        return {"opened": True, "simulated": True, "path": str(target), "folder": str(folder)}

    if sys.platform.startswith("win"):
        if select_file and target.is_file():
            # Pass raw Windows command string (`explorer.exe /select,"<path>"`) — passing a list causes
            # Python's list2cmdline to quote BEFORE `/select,` whenever the path has spaces (e.g. `KRONOS STUDIO`),
            # which makes Windows Explorer ignore `/select` and open Documents/Home instead!
            win_target = os.path.normpath(str(target)).replace('"', "")
            subprocess.Popen(f'explorer.exe /select,"{win_target}"')
        else:
            win_folder = os.path.normpath(str(folder)).replace('"', "")
            subprocess.Popen(f'explorer.exe "{win_folder}"')
    elif sys.platform == "darwin":
        args = ["open", "-R", str(target)] if (select_file and target.is_file()) else ["open", str(folder)]
        subprocess.Popen(args)
    else:
        subprocess.Popen(["xdg-open", str(folder)])

    return {"opened": True, "simulated": False, "path": str(target), "folder": str(folder)}


def _infer_legacy_category(asset_type: str, params: dict[str, Any]) -> OutputCategory:
    fmt = str(params.get("creative_format") or "").strip().lower()
    if fmt == "chat_story" or params.get("chat_story"):
        return "historias_chat"
    if fmt == "viral_challenge" or params.get("viral_challenge"):
        return "retos_virales"
    if fmt == "series_tutorial" or params.get("hybrid_series"):
        return "series_tutoriales"
    if fmt == "social_photo" or params.get("social_photo"):
        return "fotos_movil"
    if asset_type == "video":
        return "videos_cine"
    return "imagenes"


def reorganize_legacy_flat_outputs(db: Database, data_dir: Path) -> dict[str, Any]:
    """Move legacy flat files directly inside `data/outputs/` into `YYYY-MM-DD/<categoria>/` and update DB."""
    import json

    outputs_root = (data_dir / "outputs").resolve()
    if not outputs_root.exists():
        return {"moved": 0, "skipped": 0, "missing": 0}

    moved = 0
    skipped = 0
    missing = 0

    with db.connect() as conn:
        rows = conn.execute(
            """
            SELECT a.id, a.file_path, a.asset_type, a.role, a.original_filename, a.created_at,
                   g.id AS gen_id, g.positive_prompt, g.params_json
            FROM assets a
            LEFT JOIN generations g
              ON g.output_asset_id = a.id
              OR g.params_json LIKE '%' || a.id || '%'
            WHERE a.file_path LIKE 'outputs/%'
            ORDER BY a.created_at ASC
            """
        ).fetchall()

        seen_assets: set[str] = set()
        for r in rows:
            aid = str(r["id"])
            if aid in seen_assets:
                continue
            seen_assets.add(aid)

            rel = str(r["file_path"] or "").replace("\\", "/")
            # Already organized inside `outputs/YYYY-MM-DD/...`?
            parts = rel.split("/")
            if len(parts) >= 4 and re.match(r"^\d{4}-\d{2}-\d{2}$", parts[1]):
                skipped += 1
                continue

            src = (data_dir / rel).resolve()
            if not src.exists() or not src.is_file():
                missing += 1
                continue

            try:
                params = json.loads(r["params_json"] or "{}") if r["params_json"] else {}
            except ValueError:
                params = {}

            cat = _infer_legacy_category(str(r["asset_type"] or "image"), params)
            is_cover = "_cover" in src.stem.lower() or "portada" in str(r["original_filename"] or "").lower()
            title = (
                str(params.get("story_title") or params.get("challenge_title") or params.get("episode_title") or params.get("avatar_name") or r["positive_prompt"] or src.stem)
            )
            try:
                dt = datetime.fromisoformat(str(r["created_at"])).astimezone()
            except ValueError:
                dt = datetime.fromtimestamp(src.stat().st_mtime)

            new_abs, new_rel = move_file_into_organized_folder(
                src_path=src,
                data_dir=data_dir,
                category=cat,
                title_or_prompt=title,
                gen_id=str(r["gen_id"] or aid),
                suffix="portada" if is_cover else "",
                created_dt=dt,
            )
            conn.execute("UPDATE assets SET file_path = ? WHERE id = ?", (new_rel, aid))
            moved += 1
            logger.debug("Reorganized asset %s -> %s", aid[:8], new_abs)

    return {"moved": moved, "skipped": skipped, "missing": missing}
