export type BrainProvider = "lmstudio" | "ollama";
export type ModalityId = "image" | "video";
export type CreativeFormatId =
  | "auto"
  | "image"
  | "social_photo"
  | "avatar_studio"
  | "cine_video"
  | "series_tutorial"
  | "chat_story"
  | "viral_challenge";
export type AvatarContentLevel = "leve" | "sugerente" | "explicito";
export type AvatarAspectRatio = "4:5" | "9:16" | "1:1" | "16:9";

export interface AvatarStudioParams {
  avatar_slug: string;
  avatar_name: string;
  content_level: AvatarContentLevel;
  scene_es: string;
  pose_es: string;
  outfit_es: string;
  aspect_ratio: AvatarAspectRatio;
  create_new_reference: boolean;
  sdxl_checkpoint?: string;
  lora_strength?: number;
}

export interface LocalLoraOption {
  filename: string;
  size_mb: number;
  is_kronos_avatar: boolean;
}

export interface LoraTrainingStatus {
  job_id: string;
  avatar_slug: string;
  avatar_name: string;
  state: "idle" | "preparing_dataset" | "training" | "saving" | "completed" | "failed" | "cancelled";
  phase: string;
  dataset_done: number;
  dataset_total: number;
  step: number;
  total_steps: number;
  loss: number;
  eta_s: number;
  vram_peak_mb: number;
  checkpoint_name: string;
  lora_filename: string;
  trigger_word: string;
  message: string;
  error: string;
  started_at: number;
}

export interface AvatarStudioPresetsPayload {
  levels: Array<{ id: AvatarContentLevel; label_es: string; desc_es: string; ready: boolean }>;
  scenarios: string[];
  poses: string[];
  outfits_leve: string[];
  outfits_sugerente: string[];
  aspects: AvatarAspectRatio[];
  sdxl_checkpoints?: string[];
  default_sdxl_checkpoint?: string;
  local_loras?: LocalLoraOption[];
  lora_training?: LoraTrainingStatus;
}
export type ImageEngineId = "z_image_turbo" | "flux_kontext" | "sdxl_checkpoint";
export type VideoEngineId = "wan22_ti2v_5b" | "wan22_a14b_cine";
export type VideoAspectKind = "landscape" | "portrait" | "square";
export type QualityPresetId = "fast" | "balanced" | "quality";

export interface VideoEngineOption {
  id: VideoEngineId;
  label: string;
  description: string;
  unet_name: string;
  text_encoder: string;
  vae_name: string;
  available: boolean;
  vhs_installed: boolean;
  missing_files: string[];
  supports_t2v: boolean;
  supports_i2v: boolean;
  t2v_via_keyframe?: boolean;
}

export interface VideoPreset {
  id: QualityPresetId;
  label: string;
  description: string;
  steps: number;
  cfg: number;
  shift: number;
  sampler_name: string;
  scheduler: string;
  fps: number;
  frames: number;
  duration_s: number;
  resolutions: {
    landscape: [number, number];
    portrait: [number, number];
    square: [number, number];
  };
}

export interface ImageEngineOption {
  id: ImageEngineId;
  label: string;
  description: string;
  default_checkpoint: string;
  checkpoints: string[];
  available: boolean;
  supports_negative_cfg: boolean;
}

export interface QualityPreset {
  id: QualityPresetId;
  label: string;
  description: string;
  steps: number;
  resolutions: {
    square: [number, number];
    portrait: [number, number];
    full_body?: [number, number];
    landscape: [number, number];
  };
}

export interface GpuTelemetry {
  available: boolean;
  name: string;
  vram_total_mb: number;
  vram_used_mb: number;
  vram_free_mb: number;
  gpu_util_pct: number;
}

export interface RamTelemetry {
  ram_total_mb: number;
  ram_used_mb: number;
  ram_available_mb: number;
  ram_percent: number;
}

export interface TelemetryPayload {
  gpu: GpuTelemetry;
  ram: RamTelemetry;
  captured_at: string;
  vram_owner: "idle" | "llm" | "comfyui";
  active_job: ActiveJobRef | null;
}

export interface ActiveJobRef {
  job_id: string;
  chat_id: string;
  status: string;
  events_url?: string;
}

export interface EngineHealth {
  provider?: BrainProvider;
  engine_name?: string;
  online: boolean;
  base_url: string;
  loaded_models?: string[];
  available_models_count?: number;
  version?: string;
  gpu_name?: string;
  queue_running?: number;
  queue_pending?: number;
  error?: string | null;
}

export interface SystemStatus {
  telemetry: {
    gpu: GpuTelemetry;
    ram: RamTelemetry;
    captured_at: string;
  };
  vram_owner: "idle" | "llm" | "comfyui";
  active_job: ActiveJobRef | null;
  engines: {
    lmstudio: EngineHealth;
    ollama: EngineHealth;
    comfyui: EngineHealth;
  };
  config: {
    primary_image_model: string;
    lmstudio_context_length: number;
    comfyui_lowvram: boolean;
    comfyui_reserve_vram_gb: number;
    vram_min_free_mb: number;
    ram_min_free_mb: number;
    video_ready: boolean;
    v1_modality: string;
  };
}

export interface LLMModelInfo {
  id: string;
  provider: BrainProvider;
  display_name: string;
  size_bytes: number;
  architecture: string;
  params: string;
  quantization: string;
  supports_vision: boolean;
  supports_tools: boolean;
  is_loaded: boolean;
  loaded_context_length: number | null;
  max_context_length: number | null;
}

export interface ModelsResponse {
  lmstudio: LLMModelInfo[];
  ollama: LLMModelInfo[];
  errors: {
    lmstudio: string | null;
    ollama: string | null;
  };
  defaults: {
    brain_provider: BrainProvider;
    lmstudio_model: string;
    ollama_model?: string;
    profile_id: string;
    context_length: number;
  };
}

export interface GenerationProfile {
  id: string;
  name: string;
  short_label: string;
  description: string;
  recommended_mode: "auto" | "t2i" | "edit";
  defaults: {
    width: number;
    height: number;
    steps: number;
    guidance: number;
    sampler_name: string;
    scheduler: string;
    denoise: number;
  };
}

export interface ChatSummary {
  id: string;
  title: string;
  brain_provider: BrainProvider;
  brain_model: string;
  profile_id: string;
  is_archived: number;
  created_at: string;
  updated_at: string;
  message_count?: number;
  generation_count?: number;
}

export interface ExportRecord {
  profile: string;
  label: string;
  url: string;
  format: "MP4" | "JPG" | "WEBP";
  size_bytes: number;
  width: number;
  height: number;
}

export interface AssetRecord {
  id: string;
  chat_id: string;
  asset_type: "image" | "video";
  role: "upload" | "output" | "mask" | "reference";
  file_path: string;
  original_filename: string | null;
  mime_type: string;
  width: number | null;
  height: number | null;
  duration_ms?: number | null;
  size_bytes: number;
  sha256: string;
  created_at: string;
  url: string;
}

export interface GenerationStageRecord {
  id: number;
  generation_id: string;
  stage_name: string;
  status: "running" | "completed" | "failed" | "skipped";
  started_at: string;
  ended_at: string | null;
  duration_ms: number | null;
  vram_used_mb: number | null;
  ram_used_mb: number | null;
  details: Record<string, unknown>;
}

export interface GenerationRecord {
  id: string;
  chat_id: string;
  user_message_id: string | null;
  assistant_message_id: string | null;
  modality: "image" | "video";
  mode: "t2i" | "edit" | "upscale" | "video";
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  brain_provider: BrainProvider;
  brain_model: string;
  profile_id: string;
  engine_name: string;
  checkpoint_name: string;
  positive_prompt: string;
  negative_prompt: string;
  edit_instruction: string;
  llm_reasoning: string;
  params: Record<string, unknown>;
  input_asset_id: string | null;
  output_asset_id: string | null;
  input_asset: AssetRecord | null;
  output_asset: AssetRecord | null;
  total_duration_ms: number | null;
  error_message: string | null;
  created_at: string;
  completed_at: string | null;
  stages: GenerationStageRecord[];
}

export interface MessageRecord {
  id: string;
  chat_id: string;
  role: "user" | "assistant" | "system";
  content: string;
  input_asset_id: string | null;
  input_asset: AssetRecord | null;
  generation: GenerationRecord | null;
  created_at: string;
}

export interface ChatThread {
  chat: ChatSummary;
  messages: MessageRecord[];
  generations: GenerationRecord[];
}

export interface PipelineProgressEvent {
  generation_id: string;
  stage: string;
  status: "running" | "completed" | "failed" | "cancelled" | "skipped";
  message: string;
  step: number | null;
  total_steps: number | null;
  progress_pct: number | null;
  elapsed_ms: number;
  stage_elapsed_ms: number;
  vram_used_mb: number | null;
  vram_free_mb: number | null;
  ram_available_mb: number | null;
  timestamp: string;
  details: Record<string, unknown>;
}

export type DetailerMode = "off" | "face" | "face_hands";
export type DetailerPreference = "auto" | DetailerMode;

export interface DetailerCapabilities {
  available: boolean;
  nodes_installed: boolean;
  face_ready: boolean;
  hand_ready: boolean;
  face_model: string;
  hand_model: string;
  bbox_models: string[];
}

export interface GenerationParamsOverride {
  width?: number;
  height?: number;
  steps?: number;
  guidance?: number;
  denoise?: number;
  seed?: number;
  detailer_mode?: DetailerPreference;
  frames?: number;
  fps?: number;
  shift?: number;
  aspect_ratio?: VideoAspectKind;
  use_fast_lora?: boolean;
  avatar_studio?: AvatarStudioParams;
}

export interface SeriesEntityRecord {
  id: string;
  name: string;
  slug: string;
  kind: "character" | "set";
  visual_prompt_en: string;
  reference_image_path: string;
  presenter_loop_path: string;
  voice_speaker_id: string;
  voice_description: string;
  personality_es: string;
  persona_archetype: string;
  speech_style_es: string;
  niche_es: string;
  scenario_preset: string;
  platform_target: string;
  gender: "female" | "male" | "neutral";
  chat_id: string | null;
  created_at: string;
  updated_at: string;
  image_url: string | null;
  has_cutout?: boolean;
  cutout_url?: string | null;
  lora_filename?: string;
  lora_trigger_word?: string;
  lora_strength?: number;
  lora_checkpoint?: string;
  lora_ready?: boolean;
  dataset_images_count?: number;
  has_presenter_loop: boolean;
  linked_voice_slug: string | null;
  episodes_count?: number;
  daily_tutorial_prompt_es?: string;
}

export interface CreatorArchetypeOption {
  id: string;
  label_es: string;
  short_desc_es: string;
  catchphrases_es: string[];
}

export interface CreatorScenarioOption {
  id: string;
  label_es: string;
  short_desc_es: string;
}

export interface CreatorPresetsPayload {
  archetypes: CreatorArchetypeOption[];
  scenarios: CreatorScenarioOption[];
  platforms: string[];
}

export type VoiceSourceKind = "recorded" | "uploaded" | "designed";

export interface SeriesVoiceRecord {
  id: string;
  name: string;
  slug: string;
  source_kind: VoiceSourceKind;
  wav_path: string;
  ref_text: string;
  voice_description: string;
  gender: "female" | "male" | "neutral";
  duration_s: number;
  sample_rate: number;
  created_at: string;
  updated_at: string;
  audio_url: string | null;
}

export interface SeriesEpisodeRecord {
  id: string;
  series_slug: string;
  series_title: string;
  episode_number: number;
  episode_title: string;
  topic_summary_es: string;
  covered_points: string[];
  presenter_slug: string;
  set_slug: string;
  visual_style_en: string;
  aspect_ratio: "16:9" | "9:16";
  format_kind: string;
  generation_id: string;
  chat_id: string | null;
  created_at: string;
}

export interface DailyShowrunnerCastMember {
  slug: string;
  name: string;
  full_name: string;
  side: "left" | "right";
  gender: "female" | "male" | "neutral";
  personality_es: string;
  writing_style_es: string;
}

export interface DailyShowrunnerConfig {
  id: string;
  slug: string;
  title: string;
  platform: string;
  tone: string;
  min_duration_s: number;
  max_duration_s: number;
  aspect_ratio: "9:16" | "16:9";
  cast: DailyShowrunnerCastMember[];
  active: boolean;
}

export interface DailyEpisodeLogRecord {
  id: string;
  showrunner_slug: string;
  dia: string;
  episodio_num: number;
  protagonista_problema: string;
  fenomeno: string;
  ubicacion_casa: string;
  hubo_invitado: boolean;
  invitado_tipo: string;
  invitado_quien: string;
  gancho_resumen: string;
  firma_tematica_hash: string;
  rol_padres_es: string;
  estado_grupo_es: string;
  resumen_ejecutivo_es: string;
  created_at: string;
}

export interface DailyRotationPreview {
  showrunner_slug: string;
  dia: string;
  episodio_num: number;
  protagonista_slug: string;
  protagonista_name: string;
  fenomeno: string;
  ubicacion_casa: string;
  include_guest: boolean;
  guest_type: string;
  guest_description_es: string;
  blocked_protagonist: string;
  blocked_phenomenon: string;
  blocked_location: string;
  blocked_guest_type: string;
  next_suggested_rotation: Record<string, string>;
}

export interface DailyShowrunnerState {
  seeded: boolean;
  showrunner: DailyShowrunnerConfig;
  history: DailyEpisodeLogRecord[];
  history_json: Array<Record<string, unknown>>;
  next_rotation: DailyRotationPreview;
  daily_prompt_es: string;
}

export interface ShowrunnerContractPayload {
  metadata: {
    serie: string;
    dia_o_fecha: string;
    episodio_num: number;
    protagonista_problema: string;
    fenomeno: string;
    ubicacion_casa: string;
    hubo_invitado: { activo: boolean; tipo: string; quien: string };
    gancho_resumen: string;
    firma_tematica_hash: string;
  };
  guion_bloques: Array<{
    rango: string;
    bloque: string;
    titulo: string;
    mensajes: string[];
  }>;
  registro_actualizado: {
    nuevo_episodio: Record<string, unknown>;
    proxima_rotacion_sugerida: Record<string, string>;
  };
  resumen_ejecutivo_es: string;
}
