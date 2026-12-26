"""Repository layer for persistent chats, assets, messages, generations, and stage metrics."""

from __future__ import annotations

import json
import uuid
from typing import Any

from backend.db.database import Database, utc_now_iso


def _new_id() -> str:
    return uuid.uuid4().hex


def _decode_json(raw: str | None) -> dict[str, Any]:
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {"value": parsed}
    except json.JSONDecodeError:
        return {}


class KronosRepository:
    """Data access layer for KRONOS STUDIO SQLite persistence."""

    def __init__(self, db: Database) -> None:
        self.db = db

    # ------------------------------------------------------------------
    # Chats
    # ------------------------------------------------------------------

    def create_chat(
        self,
        *,
        title: str = "Nuevo estudio",
        brain_provider: str = "lmstudio",
        brain_model: str = "",
        profile_id: str = "realism",
    ) -> dict[str, Any]:
        chat_id = _new_id()
        now = utc_now_iso()
        clean_title = title.strip() or "Nuevo estudio"
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO chats (
                    id, title, brain_provider, brain_model, profile_id,
                    is_archived, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, 0, ?, ?)
                """,
                (chat_id, clean_title, brain_provider, brain_model, profile_id, now, now),
            )
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return dict(row)

    def get_chat(self, chat_id: str) -> dict[str, Any] | None:
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return dict(row) if row else None

    def list_chats(self, *, include_archived: bool = False) -> list[dict[str, Any]]:
        query = """
            SELECT
                c.*,
                (SELECT COUNT(*) FROM messages m WHERE m.chat_id = c.id) AS message_count,
                (SELECT COUNT(*) FROM generations g WHERE g.chat_id = c.id AND g.status = 'completed') AS generation_count
            FROM chats c
            WHERE (? = 1 OR c.is_archived = 0)
            ORDER BY c.updated_at DESC
        """
        with self.db.read_connection() as conn:
            rows = conn.execute(query, (1 if include_archived else 0,)).fetchall()
        return [dict(r) for r in rows]

    def update_chat(
        self,
        chat_id: str,
        *,
        title: str | None = None,
        brain_provider: str | None = None,
        brain_model: str | None = None,
        profile_id: str | None = None,
        is_archived: bool | None = None,
    ) -> dict[str, Any] | None:
        updates: list[str] = []
        values: list[Any] = []
        if title is not None:
            clean_title = title.strip()
            if not clean_title:
                raise ValueError("Chat title cannot be empty.")
            updates.append("title = ?")
            values.append(clean_title)
        if brain_provider is not None:
            updates.append("brain_provider = ?")
            values.append(brain_provider)
        if brain_model is not None:
            updates.append("brain_model = ?")
            values.append(brain_model)
        if profile_id is not None:
            updates.append("profile_id = ?")
            values.append(profile_id)
        if is_archived is not None:
            updates.append("is_archived = ?")
            values.append(1 if is_archived else 0)

        if not updates:
            return self.get_chat(chat_id)

        updates.append("updated_at = ?")
        values.append(utc_now_iso())
        values.append(chat_id)

        with self.db.transaction() as conn:
            cursor = conn.execute(
                f"UPDATE chats SET {', '.join(updates)} WHERE id = ?",
                values,
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
        return dict(row) if row else None

    def delete_chat(self, chat_id: str) -> bool:
        with self.db.transaction() as conn:
            cursor = conn.execute("DELETE FROM chats WHERE id = ?", (chat_id,))
        return cursor.rowcount > 0

    # ------------------------------------------------------------------
    # Assets
    # ------------------------------------------------------------------

    def create_asset(
        self,
        *,
        chat_id: str,
        role: str,
        file_path: str,
        mime_type: str,
        asset_type: str = "image",
        original_filename: str | None = None,
        width: int | None = None,
        height: int | None = None,
        duration_ms: int | None = None,
        size_bytes: int = 0,
        sha256: str = "",
        asset_id: str | None = None,
    ) -> dict[str, Any]:
        aid = asset_id or _new_id()
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO assets (
                    id, chat_id, asset_type, role, file_path, original_filename,
                    mime_type, width, height, duration_ms, size_bytes, sha256, created_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    aid,
                    chat_id,
                    asset_type,
                    role,
                    file_path,
                    original_filename,
                    mime_type,
                    width,
                    height,
                    duration_ms,
                    size_bytes,
                    sha256,
                    now,
                ),
            )
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (aid,)).fetchone()
        return dict(row)

    def get_asset(self, asset_id: str) -> dict[str, Any] | None:
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
        return dict(row) if row else None

    def delete_asset(self, asset_id: str) -> dict[str, Any] | None:
        """Delete an asset record from SQLite (FK ON DELETE SET NULL decouples generations/messages)."""
        with self.db.transaction() as conn:
            row = conn.execute("SELECT * FROM assets WHERE id = ?", (asset_id,)).fetchone()
            if not row:
                return None
            conn.execute("DELETE FROM assets WHERE id = ?", (asset_id,))
        return dict(row)

    def list_chat_assets(self, chat_id: str) -> list[dict[str, Any]]:
        with self.db.read_connection() as conn:
            return [dict(row) for row in conn.execute("SELECT * FROM assets WHERE chat_id = ?", (chat_id,))]

    def get_latest_chat_output_asset(self, chat_id: str, asset_type: str | None = None) -> dict[str, Any] | None:
        """Return the most recent generated output asset (image or video) in `chat_id`."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM assets
                WHERE chat_id = ? AND role = 'output'
                  AND (? IS NULL OR asset_type = ?)
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (chat_id, asset_type, asset_type),
            ).fetchone()
        return dict(row) if row else None

    def get_latest_chat_video_asset(self, chat_id: str) -> dict[str, Any] | None:
        """Return the most recent generated/uploaded video asset in `chat_id` for fast chat post-edits."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT *
                FROM assets
                WHERE chat_id = ? AND asset_type = 'video'
                ORDER BY created_at DESC, rowid DESC
                LIMIT 1
                """,
                (chat_id,),
            ).fetchone()
        return dict(row) if row else None

    def get_asset_origin_generation(self, asset_id: str) -> dict[str, Any] | None:
        """Return the generation that produced `asset_id`, if any (Asset Scene Memory)."""
        with self.db.read_connection() as conn:
            row = conn.execute(
                """
                SELECT id, profile_id, modality, mode, engine_name, input_asset_id,
                       positive_prompt, negative_prompt, edit_instruction, params_json
                FROM generations
                WHERE output_asset_id = ? AND status = 'completed'
                ORDER BY created_at DESC
                LIMIT 1
                """,
                (asset_id,),
            ).fetchone()
        if not row:
            return None
        return self._format_generation(dict(row))

    def get_asset_scene_lineage(self, asset_id: str, *, max_depth: int = 4) -> dict[str, Any]:
        """Walk parent assets back to the foundational visual scene so edits/continuations retain full context."""
        chain: list[dict[str, Any]] = []
        seen: set[str] = set()
        current_id: str | None = asset_id

        for _ in range(max(1, max_depth)):
            if not current_id or current_id in seen:
                break
            seen.add(current_id)
            gen = self.get_asset_origin_generation(current_id)
            if not gen:
                break
            chain.append(gen)
            parent_id = gen.get("input_asset_id")
            current_id = str(parent_id) if parent_id else None

        if not chain:
            return {
                "origin_generation": None,
                "base_scene_prompt": None,
                "recent_scene_prompt": None,
                "combined_scene_prompt": None,
                "depth": 0,
            }

        origin_gen = chain[0]
        origin_params = origin_gen.get("params") or {}
        origin_scene_ctx = str(origin_params.get("scene_context") or "").strip()
        used_video_scene_ctx = (
            origin_gen.get("modality") == "video" and bool(origin_scene_ctx)
        )
        recent_prompt = (
            origin_scene_ctx
            if used_video_scene_ctx
            else (str(origin_gen.get("positive_prompt") or "").strip() or None)
        )

        # Prefer the earliest unmasked visual scene (t2i / t2v / unmasked edit) as the foundational anchor
        base_prompt: str | None = None
        for ancestor in reversed(chain):
            params = ancestor.get("params") or {}
            if params.get("masked_inpaint"):
                continue
            kf_prompt = str(params.get("keyframe_prompt") or "").strip()
            pos = str(ancestor.get("positive_prompt") or "").strip()
            if kf_prompt:
                base_prompt = kf_prompt
                break
            if pos:
                base_prompt = pos
                break
        if base_prompt is None:
            base_prompt = recent_prompt

        if base_prompt and recent_prompt and base_prompt != recent_prompt:
            recent_label = (
                "LATEST VISUAL STATE (identity & setting only)"
                if used_video_scene_ctx
                else "LATEST APPLIED ACTION/EDIT"
            )
            combined_prompt: str | None = (
                f"BASE VISUAL SCENE: {base_prompt[:380]}\n"
                f"{recent_label}: {recent_prompt[:240]}"
            )
        else:
            combined_prompt = recent_prompt or base_prompt

        return {
            "origin_generation": origin_gen,
            "base_scene_prompt": base_prompt,
            "recent_scene_prompt": recent_prompt,
            "combined_scene_prompt": combined_prompt,
            "depth": len(chain),
        }

    def get_video_clip_chain(self, asset_id: str, *, max_depth: int = 12) -> list[dict[str, Any]]:
        """Return chronological list of video assets `[clip1, clip2, ..., asset_id]` in a continuation chain."""
        chain_assets: list[dict[str, Any]] = []
        seen: set[str] = set()
        current_id: str | None = asset_id

        for _ in range(max(1, max_depth)):
            if not current_id or current_id in seen:
                break
            seen.add(current_id)
            asset = self.get_asset(current_id)
            if not asset or asset.get("asset_type") != "video":
                break
            chain_assets.append(asset)
            gen = self.get_asset_origin_generation(current_id)
            if not gen:
                break
            params = gen.get("params") or {}
            parent_id = params.get("source_video_asset_id") or gen.get("input_asset_id")
            current_id = str(parent_id) if parent_id else None

        chain_assets.reverse()
        return chain_assets

    # ------------------------------------------------------------------
    # Messages
    # ------------------------------------------------------------------

    def add_message(
        self,
        *,
        chat_id: str,
        role: str,
        content: str,
        input_asset_id: str | None = None,
    ) -> dict[str, Any]:
        msg_id = _new_id()
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO messages (id, chat_id, role, content, input_asset_id, created_at)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (msg_id, chat_id, role, content, input_asset_id, now),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            row = conn.execute("SELECT * FROM messages WHERE id = ?", (msg_id,)).fetchone()
        return dict(row)

    def list_messages(self, chat_id: str) -> list[dict[str, Any]]:
        with self.db.read_connection() as conn:
            rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC",
                (chat_id,),
            ).fetchall()
        return [dict(r) for r in rows]

    # ------------------------------------------------------------------
    # Generations & Stage Timings
    # ------------------------------------------------------------------

    def create_generation(
        self,
        *,
        chat_id: str,
        brain_provider: str,
        brain_model: str,
        profile_id: str,
        mode: str = "t2i",
        modality: str = "image",
        engine_name: str = "comfyui_flux_kontext",
        checkpoint_name: str = "flux1-kontext-dev-Q4_K_M.gguf",
        user_message_id: str | None = None,
        input_asset_id: str | None = None,
        params: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        gen_id = _new_id()
        now = utc_now_iso()
        with self.db.transaction() as conn:
            conn.execute(
                """
                INSERT INTO generations (
                    id, chat_id, user_message_id, modality, mode, status,
                    brain_provider, brain_model, profile_id, engine_name, checkpoint_name,
                    params_json, input_asset_id, created_at
                ) VALUES (?, ?, ?, ?, ?, 'queued', ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    gen_id,
                    chat_id,
                    user_message_id,
                    modality,
                    mode,
                    brain_provider,
                    brain_model,
                    profile_id,
                    engine_name,
                    checkpoint_name,
                    json.dumps(params or {}, ensure_ascii=False),
                    input_asset_id,
                    now,
                ),
            )
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (now, chat_id))
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (gen_id,)).fetchone()
        return self._format_generation(dict(row))

    def update_generation(
        self,
        generation_id: str,
        *,
        status: str | None = None,
        profile_id: str | None = None,
        assistant_message_id: str | None = None,
        positive_prompt: str | None = None,
        negative_prompt: str | None = None,
        edit_instruction: str | None = None,
        llm_reasoning: str | None = None,
        params: dict[str, Any] | None = None,
        output_asset_id: str | None = None,
        total_duration_ms: int | None = None,
        error_message: str | None = None,
        completed: bool = False,
    ) -> dict[str, Any] | None:
        fields: dict[str, Any] = {}
        if status is not None:
            fields["status"] = status
        if profile_id is not None:
            fields["profile_id"] = profile_id
        if assistant_message_id is not None:
            fields["assistant_message_id"] = assistant_message_id
        if positive_prompt is not None:
            fields["positive_prompt"] = positive_prompt
        if negative_prompt is not None:
            fields["negative_prompt"] = negative_prompt
        if edit_instruction is not None:
            fields["edit_instruction"] = edit_instruction
        if llm_reasoning is not None:
            fields["llm_reasoning"] = llm_reasoning
        if params is not None:
            fields["params_json"] = json.dumps(params, ensure_ascii=False)
        if output_asset_id is not None:
            fields["output_asset_id"] = output_asset_id
        if total_duration_ms is not None:
            fields["total_duration_ms"] = total_duration_ms
        if error_message is not None:
            fields["error_message"] = error_message
        if completed:
            fields["completed_at"] = utc_now_iso()

        if not fields:
            return self.get_generation(generation_id)

        assignments = ", ".join(f"{k} = ?" for k in fields)
        values = [*fields.values(), generation_id]

        with self.db.transaction() as conn:
            cursor = conn.execute(
                f"UPDATE generations SET {assignments} WHERE id = ?",
                values,
            )
            if cursor.rowcount == 0:
                return None
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (generation_id,)).fetchone()
            conn.execute("UPDATE chats SET updated_at = ? WHERE id = ?", (utc_now_iso(), row["chat_id"]))
        return self._format_generation(dict(row))

    def get_generation(self, generation_id: str) -> dict[str, Any] | None:
        with self.db.read_connection() as conn:
            row = conn.execute("SELECT * FROM generations WHERE id = ?", (generation_id,)).fetchone()
            if not row:
                return None
            stages = conn.execute(
                "SELECT * FROM generation_stages WHERE generation_id = ? ORDER BY id ASC",
                (generation_id,),
            ).fetchall()
        gen = self._format_generation(dict(row))
        gen["stages"] = [self._format_stage(dict(s)) for s in stages]
        return gen

    def start_stage(
        self,
        *,
        generation_id: str,
        stage_name: str,
        vram_used_mb: int | None = None,
        ram_used_mb: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            cursor = conn.execute(
                """
                INSERT INTO generation_stages (
                    generation_id, stage_name, status, started_at,
                    vram_used_mb, ram_used_mb, details_json
                ) VALUES (?, ?, 'running', ?, ?, ?, ?)
                """,
                (
                    generation_id,
                    stage_name,
                    now,
                    vram_used_mb,
                    ram_used_mb,
                    json.dumps(details or {}, ensure_ascii=False),
                ),
            )
            stage_id = cursor.lastrowid
            row = conn.execute("SELECT * FROM generation_stages WHERE id = ?", (stage_id,)).fetchone()
        return self._format_stage(dict(row))

    def finish_stage(
        self,
        stage_id: int,
        *,
        status: str = "completed",
        duration_ms: int | None = None,
        vram_used_mb: int | None = None,
        ram_used_mb: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> dict[str, Any] | None:
        now = utc_now_iso()
        with self.db.transaction() as conn:
            existing = conn.execute(
                "SELECT * FROM generation_stages WHERE id = ?", (stage_id,)
            ).fetchone()
            if not existing:
                return None
            merged_details = _decode_json(existing["details_json"])
            if details:
                merged_details.update(details)
            conn.execute(
                """
                UPDATE generation_stages
                SET status = ?,
                    ended_at = ?,
                    duration_ms = COALESCE(?, duration_ms),
                    vram_used_mb = COALESCE(?, vram_used_mb),
                    ram_used_mb = COALESCE(?, ram_used_mb),
                    details_json = ?
                WHERE id = ?
                """,
                (
                    status,
                    now,
                    duration_ms,
                    vram_used_mb,
                    ram_used_mb,
                    json.dumps(merged_details, ensure_ascii=False),
                    stage_id,
                ),
            )
            row = conn.execute("SELECT * FROM generation_stages WHERE id = ?", (stage_id,)).fetchone()
        return self._format_stage(dict(row))

    # ------------------------------------------------------------------
    # Hydrated Chat Thread View
    # ------------------------------------------------------------------

    def get_chat_thread(self, chat_id: str) -> dict[str, Any] | None:
        """Return chat metadata with ordered messages, linked assets, generations, and stage timings."""
        with self.db.read_connection() as conn:
            chat_row = conn.execute("SELECT * FROM chats WHERE id = ?", (chat_id,)).fetchone()
            if not chat_row:
                return None

            asset_rows = conn.execute(
                "SELECT * FROM assets WHERE chat_id = ?", (chat_id,)
            ).fetchall()
            assets_by_id = {row["id"]: dict(row) for row in asset_rows}

            gen_rows = conn.execute(
                "SELECT * FROM generations WHERE chat_id = ? ORDER BY created_at ASC",
                (chat_id,),
            ).fetchall()
            stage_rows = conn.execute(
                """
                SELECT gs.*
                FROM generation_stages gs
                JOIN generations g ON g.id = gs.generation_id
                WHERE g.chat_id = ?
                ORDER BY gs.id ASC
                """,
                (chat_id,),
            ).fetchall()
            msg_rows = conn.execute(
                "SELECT * FROM messages WHERE chat_id = ? ORDER BY created_at ASC",
                (chat_id,),
            ).fetchall()

        stages_by_gen: dict[str, list[dict[str, Any]]] = {}
        for s in stage_rows:
            sd = self._format_stage(dict(s))
            stages_by_gen.setdefault(sd["generation_id"], []).append(sd)

        gens_by_assistant_msg: dict[str, dict[str, Any]] = {}
        generations: list[dict[str, Any]] = []
        for g in gen_rows:
            gd = self._format_generation(dict(g))
            gd["stages"] = stages_by_gen.get(gd["id"], [])
            gd["input_asset"] = assets_by_id.get(gd["input_asset_id"]) if gd["input_asset_id"] else None
            gd["output_asset"] = assets_by_id.get(gd["output_asset_id"]) if gd["output_asset_id"] else None
            generations.append(gd)
            if gd["assistant_message_id"]:
                gens_by_assistant_msg[gd["assistant_message_id"]] = gd

        messages: list[dict[str, Any]] = []
        for m in msg_rows:
            md = dict(m)
            md["input_asset"] = assets_by_id.get(md["input_asset_id"]) if md["input_asset_id"] else None
            md["generation"] = gens_by_assistant_msg.get(md["id"])
            messages.append(md)

        return {
            "chat": dict(chat_row),
            "messages": messages,
            "generations": generations,
        }

    @staticmethod
    def _format_generation(row: dict[str, Any]) -> dict[str, Any]:
        row["params"] = _decode_json(row.pop("params_json", "{}"))
        return row

    @staticmethod
    def _format_stage(row: dict[str, Any]) -> dict[str, Any]:
        row["details"] = _decode_json(row.pop("details_json", "{}"))
        return row
