-- KRONOS STUDIO (V1) SQLite Schema
-- Requires: PRAGMA foreign_keys = ON; PRAGMA journal_mode = WAL;

CREATE TABLE IF NOT EXISTS schema_migrations (
    version INTEGER PRIMARY KEY,
    applied_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chats (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    brain_provider TEXT NOT NULL CHECK (brain_provider IN ('lmstudio', 'ollama')),
    brain_model TEXT NOT NULL DEFAULT '',
    profile_id TEXT NOT NULL DEFAULT 'realism',
    is_archived INTEGER NOT NULL DEFAULT 0 CHECK (is_archived IN (0, 1)),
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS assets (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    asset_type TEXT NOT NULL DEFAULT 'image' CHECK (asset_type IN ('image', 'video')),
    role TEXT NOT NULL CHECK (role IN ('upload', 'output', 'mask', 'reference')),
    file_path TEXT NOT NULL,
    original_filename TEXT,
    mime_type TEXT NOT NULL,
    width INTEGER,
    height INTEGER,
    duration_ms INTEGER,
    size_bytes INTEGER NOT NULL DEFAULT 0,
    sha256 TEXT NOT NULL DEFAULT '',
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS messages (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    role TEXT NOT NULL CHECK (role IN ('user', 'assistant', 'system')),
    content TEXT NOT NULL,
    input_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    created_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS generations (
    id TEXT PRIMARY KEY,
    chat_id TEXT NOT NULL REFERENCES chats(id) ON DELETE CASCADE,
    user_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    assistant_message_id TEXT REFERENCES messages(id) ON DELETE SET NULL,
    modality TEXT NOT NULL DEFAULT 'image' CHECK (modality IN ('image', 'video')),
    mode TEXT NOT NULL DEFAULT 't2i' CHECK (mode IN ('t2i', 'edit', 'upscale', 'video')),
    status TEXT NOT NULL DEFAULT 'queued' CHECK (status IN ('queued', 'running', 'completed', 'failed', 'cancelled')),
    brain_provider TEXT NOT NULL CHECK (brain_provider IN ('lmstudio', 'ollama')),
    brain_model TEXT NOT NULL,
    profile_id TEXT NOT NULL,
    engine_name TEXT NOT NULL DEFAULT 'comfyui_flux_kontext',
    checkpoint_name TEXT NOT NULL DEFAULT 'flux1-kontext-dev-Q4_K_M.gguf',
    positive_prompt TEXT NOT NULL DEFAULT '',
    negative_prompt TEXT NOT NULL DEFAULT '',
    edit_instruction TEXT NOT NULL DEFAULT '',
    llm_reasoning TEXT NOT NULL DEFAULT '',
    params_json TEXT NOT NULL DEFAULT '{}',
    input_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    output_asset_id TEXT REFERENCES assets(id) ON DELETE SET NULL,
    total_duration_ms INTEGER,
    error_message TEXT,
    created_at TEXT NOT NULL,
    completed_at TEXT
);

CREATE TABLE IF NOT EXISTS generation_stages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    generation_id TEXT NOT NULL REFERENCES generations(id) ON DELETE CASCADE,
    stage_name TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('running', 'completed', 'failed', 'skipped')),
    started_at TEXT NOT NULL,
    ended_at TEXT,
    duration_ms INTEGER,
    vram_used_mb INTEGER,
    ram_used_mb INTEGER,
    details_json TEXT NOT NULL DEFAULT '{}'
);

CREATE INDEX IF NOT EXISTS idx_chats_updated
    ON chats (is_archived, updated_at DESC);

CREATE INDEX IF NOT EXISTS idx_assets_chat
    ON assets (chat_id, created_at);

CREATE INDEX IF NOT EXISTS idx_messages_chat
    ON messages (chat_id, created_at);

CREATE INDEX IF NOT EXISTS idx_generations_chat
    ON generations (chat_id, created_at);

CREATE INDEX IF NOT EXISTS idx_generations_assistant_msg
    ON generations (assistant_message_id);

CREATE INDEX IF NOT EXISTS idx_stages_generation
    ON generation_stages (generation_id, id);

CREATE TABLE IF NOT EXISTS series_entities (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    kind TEXT NOT NULL CHECK (kind IN ('character', 'set')),
    visual_prompt_en TEXT NOT NULL DEFAULT '',
    reference_image_path TEXT NOT NULL DEFAULT '',
    presenter_loop_path TEXT NOT NULL DEFAULT '',
    voice_speaker_id TEXT NOT NULL DEFAULT '',
    voice_description TEXT NOT NULL DEFAULT '',
    personality_es TEXT NOT NULL DEFAULT '',
    persona_archetype TEXT NOT NULL DEFAULT '',
    speech_style_es TEXT NOT NULL DEFAULT '',
    niche_es TEXT NOT NULL DEFAULT '',
    scenario_preset TEXT NOT NULL DEFAULT '',
    platform_target TEXT NOT NULL DEFAULT 'TikTok',
    gender TEXT NOT NULL DEFAULT 'neutral',
    chat_id TEXT,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_entities_kind
    ON series_entities (kind, updated_at DESC);

CREATE TABLE IF NOT EXISTS series_episodes (
    id TEXT PRIMARY KEY,
    series_slug TEXT NOT NULL,
    series_title TEXT NOT NULL,
    episode_number INTEGER NOT NULL DEFAULT 1,
    episode_title TEXT NOT NULL DEFAULT '',
    topic_summary_es TEXT NOT NULL DEFAULT '',
    covered_points_json TEXT NOT NULL DEFAULT '[]',
    presenter_slug TEXT NOT NULL DEFAULT '',
    set_slug TEXT NOT NULL DEFAULT '',
    visual_style_en TEXT NOT NULL DEFAULT '',
    aspect_ratio TEXT NOT NULL DEFAULT '16:9',
    format_kind TEXT NOT NULL DEFAULT 'educational',
    generation_id TEXT NOT NULL DEFAULT '',
    chat_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_episodes_slug
    ON series_episodes (series_slug, episode_number DESC);

CREATE INDEX IF NOT EXISTS idx_series_episodes_chat
    ON series_episodes (chat_id, created_at DESC);

CREATE TABLE IF NOT EXISTS series_voices (
    id TEXT PRIMARY KEY,
    name TEXT NOT NULL,
    slug TEXT NOT NULL UNIQUE,
    source_kind TEXT NOT NULL DEFAULT 'uploaded' CHECK (source_kind IN ('recorded', 'uploaded', 'designed')),
    wav_path TEXT NOT NULL DEFAULT '',
    ref_text TEXT NOT NULL DEFAULT '',
    voice_description TEXT NOT NULL DEFAULT '',
    gender TEXT NOT NULL DEFAULT 'neutral',
    duration_s REAL NOT NULL DEFAULT 0.0,
    sample_rate INTEGER NOT NULL DEFAULT 24000,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_series_voices_updated
    ON series_voices (updated_at DESC);

CREATE TABLE IF NOT EXISTS chat_series_showrunners (
    id TEXT PRIMARY KEY,
    slug TEXT NOT NULL UNIQUE,
    title TEXT NOT NULL,
    platform TEXT NOT NULL DEFAULT 'Facebook',
    tone TEXT NOT NULL DEFAULT '',
    min_duration_s INTEGER NOT NULL DEFAULT 300,
    max_duration_s INTEGER NOT NULL DEFAULT 600,
    aspect_ratio TEXT NOT NULL DEFAULT '9:16',
    cast_json TEXT NOT NULL DEFAULT '[]',
    guest_pool_json TEXT NOT NULL DEFAULT '[]',
    phenomena_pool_json TEXT NOT NULL DEFAULT '[]',
    locations_pool_json TEXT NOT NULL DEFAULT '[]',
    rules_json TEXT NOT NULL DEFAULT '{}',
    active INTEGER NOT NULL DEFAULT 1,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS chat_daily_episodes (
    id TEXT PRIMARY KEY,
    showrunner_slug TEXT NOT NULL,
    dia TEXT NOT NULL,
    episodio_num INTEGER NOT NULL DEFAULT 1,
    protagonista_problema TEXT NOT NULL,
    fenomeno TEXT NOT NULL,
    ubicacion_casa TEXT NOT NULL,
    hubo_invitado INTEGER NOT NULL DEFAULT 0,
    invitado_tipo TEXT NOT NULL DEFAULT '',
    invitado_quien TEXT NOT NULL DEFAULT '',
    gancho_resumen TEXT NOT NULL DEFAULT '',
    firma_tematica_hash TEXT NOT NULL DEFAULT '',
    rol_padres_es TEXT NOT NULL DEFAULT '',
    estado_grupo_es TEXT NOT NULL DEFAULT '',
    resumen_ejecutivo_es TEXT NOT NULL DEFAULT '',
    proxima_rotacion_json TEXT NOT NULL DEFAULT '{}',
    script_blocks_json TEXT NOT NULL DEFAULT '[]',
    generation_id TEXT NOT NULL DEFAULT '',
    chat_id TEXT,
    created_at TEXT NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_chat_daily_episodes_slug
    ON chat_daily_episodes (showrunner_slug, episodio_num DESC);

CREATE INDEX IF NOT EXISTS idx_chat_daily_episodes_dia
    ON chat_daily_episodes (showrunner_slug, dia DESC);
