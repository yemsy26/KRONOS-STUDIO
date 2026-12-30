"""SQLite connection manager with WAL mode and schema bootstrapping."""

from __future__ import annotations

import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import UTC, datetime
from pathlib import Path

SCHEMA_PATH = Path(__file__).resolve().parent / "schema.sql"
CURRENT_SCHEMA_VERSION = 1


def utc_now_iso() -> str:
    """Return current UTC timestamp in ISO-8601 format with millisecond precision."""
    return datetime.now(UTC).isoformat(timespec="milliseconds")


class Database:
    """Thread-safe SQLite database wrapper configured for WAL mode."""

    def __init__(self, db_path: Path) -> None:
        self.db_path = Path(db_path)

    def connect(self) -> sqlite3.Connection:
        """Open a SQLite connection with WAL, foreign keys, and row factory enabled."""
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            self.db_path,
            timeout=30.0,
            isolation_level=None,  # explicit transaction control
            check_same_thread=False,
        )
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode = WAL;")
        conn.execute("PRAGMA synchronous = NORMAL;")
        conn.execute("PRAGMA foreign_keys = ON;")
        conn.execute("PRAGMA busy_timeout = 5000;")
        conn.execute("PRAGMA temp_store = MEMORY;")
        return conn

    @contextmanager
    def transaction(self) -> Iterator[sqlite3.Connection]:
        """Yield a connection inside an explicit BEGIN/COMMIT/ROLLBACK transaction."""
        conn = self.connect()
        try:
            conn.execute("BEGIN IMMEDIATE;")
            yield conn
            conn.execute("COMMIT;")
        except Exception:
            if conn.in_transaction:
                conn.execute("ROLLBACK;")
            raise
        finally:
            conn.close()

    @contextmanager
    def read_connection(self) -> Iterator[sqlite3.Connection]:
        """Yield a read-only connection that closes automatically."""
        conn = self.connect()
        try:
            yield conn
        finally:
            conn.close()

    def initialize(self) -> dict[str, object]:
        """Create schema tables/indexes idempotently and return DB status."""
        schema_sql = SCHEMA_PATH.read_text(encoding="utf-8")
        conn = self.connect()
        try:
            conn.executescript(schema_sql)
            # Safe additive column migrations for existing local SQLite databases
            ent_cols = {
                str(r["name"])
                for r in conn.execute("PRAGMA table_info(series_entities);").fetchall()
            }
            if "personality_es" not in ent_cols:
                conn.execute(
                    "ALTER TABLE series_entities ADD COLUMN personality_es TEXT NOT NULL DEFAULT '';"
                )
            for col_name, col_def in (
                ("persona_archetype", "TEXT NOT NULL DEFAULT ''"),
                ("speech_style_es", "TEXT NOT NULL DEFAULT ''"),
                ("niche_es", "TEXT NOT NULL DEFAULT ''"),
                ("scenario_preset", "TEXT NOT NULL DEFAULT ''"),
                ("platform_target", "TEXT NOT NULL DEFAULT 'TikTok'"),
                ("lora_filename", "TEXT NOT NULL DEFAULT ''"),
                ("lora_trigger_word", "TEXT NOT NULL DEFAULT ''"),
                ("lora_strength", "REAL NOT NULL DEFAULT 0.85"),
                ("lora_checkpoint", "TEXT NOT NULL DEFAULT ''"),
            ):
                if col_name not in ent_cols:
                    conn.execute(
                        f"ALTER TABLE series_entities ADD COLUMN {col_name} {col_def};"
                    )
            # executescript resets implicit transactions; re-assert pragmas for return diagnostics
            conn.execute("PRAGMA foreign_keys = ON;")
            conn.execute(
                "INSERT OR IGNORE INTO schema_migrations (version, applied_at) VALUES (?, ?);",
                (CURRENT_SCHEMA_VERSION, utc_now_iso()),
            )
            journal_mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
            foreign_keys = conn.execute("PRAGMA foreign_keys;").fetchone()[0]
            tables = [
                row["name"]
                for row in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name;"
                ).fetchall()
            ]
            return {
                "db_path": str(self.db_path),
                "journal_mode": str(journal_mode).lower(),
                "foreign_keys": bool(foreign_keys),
                "schema_version": CURRENT_SCHEMA_VERSION,
                "tables": tables,
            }
        finally:
            conn.close()
