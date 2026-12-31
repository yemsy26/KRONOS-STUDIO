import type {
  ActiveJobRef,
  AssetRecord,
  BrainProvider,
  ChatSummary,
  ChatThread,
  CreativeFormatId,
  DailyShowrunnerState,
  DetailerCapabilities,
  ExportRecord,
  GenerationParamsOverride,
  GenerationProfile,
  ImageEngineId,
  ImageEngineOption,
  ModalityId,
  ModelsResponse,
  QualityPreset,
  QualityPresetId,
  SeriesEntityRecord,
  SeriesEpisodeRecord,
  SeriesVoiceRecord,
  SystemStatus,
  TelemetryPayload,
  VideoEngineId,
  VideoEngineOption,
  VideoPreset,
} from "./types";

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const res = await fetch(url, init);
  if (!res.ok) {
    let detail = `HTTP ${res.status}`;
    try {
      const body = await res.json();
      if (body && typeof body.detail === "string") {
        detail = body.detail;
      }
    } catch {
      // ignore parse failure
    }
    throw new Error(detail);
  }
  return (await res.json()) as T;
}

export const api = {
  prepareExport: (asset: AssetRecord, profile: string) =>
    requestJson<ExportRecord>(
      `/api/chats/${asset.chat_id}/assets/${asset.id}/exports/${profile}`,
      { method: "POST" },
    ),
  getSystemStatus: () => requestJson<SystemStatus>("/api/system/status"),
  getTelemetry: () => requestJson<TelemetryPayload>("/api/system/telemetry"),
  getModels: () => requestJson<ModelsResponse>("/api/system/models"),
  getProfiles: async (): Promise<{
    profiles: GenerationProfile[];
    qualityPresets: QualityPreset[];
    imageEngines: ImageEngineOption[];
    videoEngines: VideoEngineOption[];
    videoPresets: VideoPreset[];
    videoPresetsByEngine: Record<string, VideoPreset[]>;
    detailer: DetailerCapabilities | null;
    accelerators: {
      sage_attention: boolean;
      flux_turbo_available: boolean;
      sdxl_dmd2_available: boolean;
    };
  }> => {
    const data = await requestJson<{
      profiles: GenerationProfile[];
      quality_presets?: QualityPreset[];
      image_engines?: ImageEngineOption[];
      video_engines?: VideoEngineOption[];
      video_presets?: VideoPreset[];
      video_presets_by_engine?: Record<string, VideoPreset[]>;
      detailer?: DetailerCapabilities;
      accelerators?: {
        sage_attention?: boolean;
        flux_turbo_available?: boolean;
        sdxl_dmd2_available?: boolean;
      };
    }>("/api/system/profiles");
    return {
      profiles: data.profiles,
      qualityPresets: data.quality_presets ?? [],
      imageEngines: data.image_engines ?? [],
      videoEngines: data.video_engines ?? [],
      videoPresets: data.video_presets ?? [],
      videoPresetsByEngine: data.video_presets_by_engine ?? {},
      detailer: data.detailer ?? null,
      accelerators: {
        sage_attention: Boolean(data.accelerators?.sage_attention),
        flux_turbo_available: Boolean(data.accelerators?.flux_turbo_available),
        sdxl_dmd2_available: Boolean(data.accelerators?.sdxl_dmd2_available),
      },
    };
  },
  freeVram: () =>
    requestJson<Record<string, unknown>>("/api/system/vram/free", {
      method: "POST",
    }),

  listChats: async (q = ""): Promise<ChatSummary[]> => {
    const query = q.trim() ? `?q=${encodeURIComponent(q.trim())}` : "";
    const data = await requestJson<{ chats: ChatSummary[] }>(`/api/chats${query}`);
    return data.chats;
  },
  createChat: async (payload: {
    title?: string;
    brain_provider?: BrainProvider;
    brain_model?: string;
    profile_id?: string;
  }): Promise<ChatSummary> => {
    const data = await requestJson<{ chat: ChatSummary }>("/api/chats", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return data.chat;
  },
  getChatThread: (chatId: string) => requestJson<ChatThread>(`/api/chats/${chatId}`),
  updateChat: async (
    chatId: string,
    payload: {
      title?: string;
      brain_provider?: BrainProvider;
      brain_model?: string;
      profile_id?: string;
      is_archived?: boolean;
    },
  ): Promise<ChatSummary> => {
    const data = await requestJson<{ chat: ChatSummary }>(`/api/chats/${chatId}`, {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    return data.chat;
  },
  deleteChat: (chatId: string) =>
    requestJson<{ deleted: boolean }>(`/api/chats/${chatId}`, {
      method: "DELETE",
    }),

  uploadImage: async (
    chatId: string,
    file: File,
    role: "upload" | "mask" = "upload",
  ): Promise<AssetRecord> => {
    const form = new FormData();
    form.append("file", file);
    const data = await requestJson<{ asset: AssetRecord }>(
      `/api/chats/${chatId}/assets?role=${encodeURIComponent(role)}`,
      {
        method: "POST",
        body: form,
      },
    );
    return data.asset;
  },

  startGeneration: (
    chatId: string,
    payload: {
      prompt: string;
      brain_provider?: BrainProvider;
      brain_model?: string;
      profile_id?: string;
      modality?: ModalityId;
      image_engine?: ImageEngineId;
      video_engine?: VideoEngineId;
      checkpoint_name?: string | null;
      quality_preset?: QualityPresetId;
      input_asset_id?: string | null;
      mask_asset_id?: string | null;
      auto_route?: boolean;
      lock_modality?: boolean;
      creative_format?: CreativeFormatId;
      params?: GenerationParamsOverride;
    },
  ) =>
    requestJson<ActiveJobRef>(`/api/chats/${chatId}/generate`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    }),

  getActiveJob: async (): Promise<ActiveJobRef | null> => {
    const data = await requestJson<{ active_job: ActiveJobRef | null }>("/api/jobs/active");
    return data.active_job;
  },
  cancelJob: (jobId: string) =>
    requestJson<{ job_id: string; cancel_requested: boolean }>(`/api/jobs/${jobId}/cancel`, {
      method: "POST",
    }),

  stitchSceneVideo: (chatId: string, assetId: string) =>
    requestJson<{
      asset: AssetRecord;
      clip_count: number;
      duration_s: number;
      generation_id: string;
    }>(`/api/chats/${chatId}/videos/${assetId}/stitch`, {
      method: "POST",
    }),

  listSeriesEntities: async (): Promise<SeriesEntityRecord[]> => {
    const data = await requestJson<{ entities: SeriesEntityRecord[] }>("/api/series/entities");
    return data.entities;
  },
  getCreatorPresets: async (): Promise<import("./types").CreatorPresetsPayload> => {
    return requestJson<import("./types").CreatorPresetsPayload>("/api/series/creator-presets");
  },
  getAvatarStudioPresets: async (): Promise<import("./types").AvatarStudioPresetsPayload> => {
    return requestJson<import("./types").AvatarStudioPresetsPayload>("/api/series/avatar-studio-presets");
  },
  getLoraTrainingStatus: async (): Promise<import("./types").LoraTrainingStatus> => {
    return requestJson<import("./types").LoraTrainingStatus>("/api/series/lora-training/status");
  },
  cancelLoraTraining: async (): Promise<{ cancelled: boolean; status: import("./types").LoraTrainingStatus }> => {
    return requestJson<{ cancelled: boolean; status: import("./types").LoraTrainingStatus }>(
      "/api/series/lora-training/cancel",
      { method: "POST" },
    );
  },
  startEntityLoraTraining: async (
    entitySlug: string,
    payload: { checkpoint_name?: string; steps?: number; rank?: number; resolution?: number; angle_count?: number },
  ): Promise<import("./types").LoraTrainingStatus> => {
    return requestJson<import("./types").LoraTrainingStatus>(
      `/api/series/entities/${encodeURIComponent(entitySlug)}/train-lora`,
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );
  },
  saveEntityFromAsset: async (payload: {
    asset_id: string;
    name: string;
    gender?: "female" | "male" | "neutral";
  }): Promise<{ entity: SeriesEntityRecord; cutout_ok: boolean }> => {
    return requestJson<{ entity: SeriesEntityRecord; cutout_ok: boolean }>(
      "/api/series/entities/from-asset",
      {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );
  },
  assignEntityLora: async (
    entitySlug: string,
    payload: { lora_filename: string; trigger_word?: string; strength?: number; checkpoint?: string },
  ): Promise<SeriesEntityRecord> => {
    const data = await requestJson<{ entity: SeriesEntityRecord }>(
      `/api/series/entities/${encodeURIComponent(entitySlug)}/lora`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );
    return data.entity;
  },
  deleteSeriesEntity: (slug: string) =>
    requestJson<{ deleted: boolean; slug: string }>(
      `/api/series/entities/${encodeURIComponent(slug)}`,
      { method: "DELETE" },
    ),
  assignEntityVoice: async (
    entitySlug: string,
    voiceSlug: string | null,
  ): Promise<SeriesEntityRecord> => {
    const data = await requestJson<{ entity: SeriesEntityRecord }>(
      `/api/series/entities/${encodeURIComponent(entitySlug)}/voice`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ voice_slug: voiceSlug }),
      },
    );
    return data.entity;
  },
  createSeriesEntity: async (payload: {
    name: string;
    personality_es?: string;
    persona_archetype?: string;
    speech_style_es?: string;
    niche_es?: string;
    scenario_preset?: string;
    platform_target?: string;
    gender?: "female" | "male" | "neutral";
    voice_slug?: string;
    avatar?: File | null;
  }): Promise<SeriesEntityRecord> => {
    const form = new FormData();
    form.append("name", payload.name);
    form.append("personality_es", payload.personality_es ?? "");
    form.append("persona_archetype", payload.persona_archetype ?? "");
    form.append("speech_style_es", payload.speech_style_es ?? "");
    form.append("niche_es", payload.niche_es ?? "");
    form.append("scenario_preset", payload.scenario_preset ?? "");
    form.append("platform_target", payload.platform_target ?? "TikTok");
    form.append("gender", payload.gender ?? "neutral");
    form.append("voice_slug", payload.voice_slug ?? "");
    form.append("kind", "character");
    if (payload.avatar) {
      form.append("avatar", payload.avatar, payload.avatar.name);
    }
    const data = await requestJson<{ entity: SeriesEntityRecord }>("/api/series/entities", {
      method: "POST",
      body: form,
    });
    return data.entity;
  },
  updateSeriesEntity: async (
    entitySlug: string,
    payload: {
      personality_es?: string;
      persona_archetype?: string;
      speech_style_es?: string;
      niche_es?: string;
      scenario_preset?: string;
      platform_target?: string;
      gender?: "female" | "male" | "neutral";
      voice_slug?: string | null;
      update_voice?: boolean;
    },
  ): Promise<SeriesEntityRecord> => {
    const data = await requestJson<{ entity: SeriesEntityRecord }>(
      `/api/series/entities/${encodeURIComponent(entitySlug)}`,
      {
        method: "PATCH",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      },
    );
    return data.entity;
  },
  uploadSeriesEntityAvatar: async (
    entitySlug: string,
    file: File,
  ): Promise<SeriesEntityRecord> => {
    const form = new FormData();
    form.append("file", file, file.name);
    const data = await requestJson<{ entity: SeriesEntityRecord }>(
      `/api/series/entities/${encodeURIComponent(entitySlug)}/image`,
      {
        method: "POST",
        body: form,
      },
    );
    return data.entity;
  },
  listSeriesVoices: async (): Promise<{
    voices: SeriesVoiceRecord[];
    guide_text_es: string;
  }> => {
    const data = await requestJson<{
      voices: SeriesVoiceRecord[];
      guide_text_es?: string;
    }>("/api/series/voices");
    return {
      voices: data.voices,
      guide_text_es: data.guide_text_es ?? "",
    };
  },
  uploadSeriesVoice: async (payload: {
    file: Blob;
    filename: string;
    name: string;
    ref_text?: string;
    gender?: "female" | "male" | "neutral";
    source_kind?: "recorded" | "uploaded";
  }): Promise<{ voice: SeriesVoiceRecord; auto_transcribed: boolean }> => {
    const form = new FormData();
    form.append("file", payload.file, payload.filename);
    form.append("name", payload.name);
    form.append("ref_text", payload.ref_text ?? "");
    form.append("gender", payload.gender ?? "neutral");
    form.append("source_kind", payload.source_kind ?? "recorded");
    return requestJson<{ voice: SeriesVoiceRecord; auto_transcribed: boolean }>(
      "/api/series/voices/upload",
      {
        method: "POST",
        body: form,
      },
    );
  },
  designSeriesVoice: async (payload: {
    name: string;
    voice_description: string;
    gender?: "female" | "male" | "neutral";
    sample_text?: string;
  }): Promise<{ voice: SeriesVoiceRecord }> => {
    return requestJson<{ voice: SeriesVoiceRecord }>("/api/series/voices/design", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
  },
  deleteSeriesVoice: (slug: string) =>
    requestJson<{ deleted: boolean; slug: string }>(
      `/api/series/voices/${encodeURIComponent(slug)}`,
      { method: "DELETE" },
    ),
  importSeriesBible: async (
    file: File,
  ): Promise<{
    imported_entities: number;
    imported_voices: number;
    imported_episodes: number;
  }> => {
    const form = new FormData();
    form.append("file", file);
    return requestJson<{
      imported_entities: number;
      imported_voices: number;
      imported_episodes: number;
    }>("/api/series/bible/import", {
      method: "POST",
      body: form,
    });
  },
  listSeriesEpisodes: async (seriesSlug?: string): Promise<SeriesEpisodeRecord[]> => {
    const q = seriesSlug ? `?series_slug=${encodeURIComponent(seriesSlug)}` : "";
    const data = await requestJson<{ episodes: SeriesEpisodeRecord[] }>(`/api/series/episodes${q}`);
    return data.episodes;
  },
  deleteSeriesEpisodes: (seriesSlug: string) =>
    requestJson<{ deleted: boolean; series_slug: string; removed_count: number }>(
      `/api/series/episodes/${encodeURIComponent(seriesSlug)}`,
      { method: "DELETE" },
    ),
  getDailyShowrunner: (slug?: string): Promise<DailyShowrunnerState> => {
    const q = slug ? `?slug=${encodeURIComponent(slug)}` : "";
    return requestJson<DailyShowrunnerState>(`/api/series/showrunner${q}`);
  },
  seedDefaultShowrunner: (overwriteCast = false): Promise<DailyShowrunnerState> =>
    requestJson<DailyShowrunnerState>(
      `/api/series/showrunner/seed-default?overwrite_cast=${overwriteCast ? "true" : "false"}`,
      { method: "POST" },
    ),
  deleteDailyEpisode: (
    episodeId: string,
  ): Promise<{ deleted: boolean; id: string; state: DailyShowrunnerState }> =>
    requestJson<{ deleted: boolean; id: string; state: DailyShowrunnerState }>(
      `/api/series/showrunner/episodes/${encodeURIComponent(episodeId)}`,
      { method: "DELETE" },
    ),
  openAssetFolder: (
    assetId: string,
  ): Promise<{ opened: boolean; path: string; folder: string; relative_path: string }> =>
    requestJson<{ opened: boolean; path: string; folder: string; relative_path: string }>(
      `/api/assets/${encodeURIComponent(assetId)}/open-folder`,
      { method: "POST" },
    ),
  deleteAsset: (
    assetId: string,
  ): Promise<{ deleted: boolean; asset_id: string; removed_files: number }> =>
    requestJson<{ deleted: boolean; asset_id: string; removed_files: number }>(
      `/api/assets/${encodeURIComponent(assetId)}`,
      { method: "DELETE" },
    ),
  openOutputsFolder: (): Promise<{ opened: boolean; path: string; folder: string }> =>
    requestJson<{ opened: boolean; path: string; folder: string }>(
      "/api/system/outputs/open-folder",
      { method: "POST" },
    ),
  organizeOutputsFolder: (): Promise<{ moved: number; skipped: number; missing: number; outputs_dir: string }> =>
    requestJson<{ moved: number; skipped: number; missing: number; outputs_dir: string }>(
      "/api/system/outputs/organize",
      { method: "POST" },
    ),
};

export function formatDuration(ms: number | null | undefined): string {
  if (ms === null || ms === undefined || Number.isNaN(ms)) return "—";
  if (ms < 1000) return `${ms} ms`;
  const totalSec = ms / 1000;
  if (totalSec < 60) return `${totalSec.toFixed(1)} s`;
  const mins = Math.floor(totalSec / 60);
  const remSec = totalSec - mins * 60;
  return `${mins}m ${remSec.toFixed(1)}s`;
}

export function formatChrono(ms: number): string {
  const safe = Math.max(0, ms);
  const mins = Math.floor(safe / 60000);
  const secs = Math.floor((safe % 60000) / 1000);
  const tenths = Math.floor((safe % 1000) / 100);
  return `${String(mins).padStart(2, "0")}:${String(secs).padStart(2, "0")}.${tenths}`;
}

export function formatRelativeTime(iso: string): string {
  const diffSec = Math.max(0, Math.floor((Date.now() - new Date(iso).getTime()) / 1000));
  if (diffSec < 60) return "ahora";
  if (diffSec < 3600) return `hace ${Math.floor(diffSec / 60)}m`;
  if (diffSec < 86400) return `hace ${Math.floor(diffSec / 3600)}h`;
  return new Date(iso).toLocaleDateString("es-ES", { day: "2-digit", month: "short" });
}
