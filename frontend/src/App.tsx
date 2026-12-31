import { AlertCircle, RotateCcw, Upload, X } from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import { Composer } from "./components/Composer";
import { MaskEditorModal } from "./components/MaskEditorModal";
import { MessageThread } from "./components/MessageThread";
import { SeriesBibleDrawer } from "./components/SeriesBibleDrawer";
import { Sidebar } from "./components/Sidebar";
import { StudioHeader } from "./components/StudioHeader";
import type {
  ActiveJobRef,
  AssetRecord,
  AvatarStudioParams,
  AvatarStudioPresetsPayload,
  BrainProvider,
  ChatSummary,
  ChatThread,
  CreativeFormatId,
  DetailerCapabilities,
  DetailerMode,
  GenerationParamsOverride,
  GenerationProfile,
  ImageEngineId,
  ImageEngineOption,
  LoraTrainingStatus,
  ModalityId,
  ModelsResponse,
  PipelineProgressEvent,
  QualityPresetId,
  SeriesEntityRecord,
  SystemStatus,
  TelemetryPayload,
  VideoEngineId,
  VideoEngineOption,
  VideoPreset,
} from "./types";

const STORAGE_KEY_MODALITY = "kronos_modality";
const STORAGE_KEY_ENGINE = "kronos_image_engine";
const STORAGE_KEY_VIDEO_ENGINE = "kronos_video_engine";
const STORAGE_KEY_CHECKPOINT = "kronos_sdxl_checkpoint";
const STORAGE_KEY_PRESET = "kronos_quality_preset";
const STORAGE_KEY_DETAILER = "kronos_detailer_mode";
const STORAGE_KEY_AUTO_MODE = "kronos_auto_mode";
const STORAGE_KEY_MANUAL_PROFILE = "kronos_manual_profile";
const STORAGE_KEY_CREATIVE_FORMAT = "kronos_creative_format";

function readStoredCreativeFormat(): CreativeFormatId {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_CREATIVE_FORMAT);
    if (
      val === "auto" ||
      val === "image" ||
      val === "social_photo" ||
      val === "avatar_studio" ||
      val === "cine_video" ||
      val === "series_tutorial" ||
      val === "chat_story" ||
      val === "viral_challenge"
    ) {
      return val;
    }
    return "auto";
  } catch {
    return "auto";
  }
}

function readStoredModality(): ModalityId {
  try {
    return window.localStorage.getItem(STORAGE_KEY_MODALITY) === "video" ? "video" : "image";
  } catch {
    return "image";
  }
}

function readStoredAutoMode(): boolean {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_AUTO_MODE);
    if (val === "false") return false;
    return true;
  } catch {
    return true;
  }
}

function readStoredManualProfile(): string {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_MANUAL_PROFILE);
    return val && val !== "auto" ? val : "realism";
  } catch {
    return "realism";
  }
}

function readStoredDetailer(): DetailerMode {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_DETAILER);
    if (val === "off" || val === "face" || val === "face_hands") return val;
    return "off";
  } catch {
    return "off";
  }
}

function readStoredEngine(): ImageEngineId {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_ENGINE);
    if (val === "sdxl_checkpoint" || val === "flux_kontext" || val === "z_image_turbo") {
      return val;
    }
    return "z_image_turbo";
  } catch {
    return "z_image_turbo";
  }
}

function readStoredVideoEngine(): VideoEngineId {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_VIDEO_ENGINE);
    return val === "wan22_ti2v_5b" ? "wan22_ti2v_5b" : "wan22_a14b_cine";
  } catch {
    return "wan22_a14b_cine";
  }
}

function readStoredPreset(): QualityPresetId {
  try {
    const val = window.localStorage.getItem(STORAGE_KEY_PRESET);
    if (val === "fast" || val === "balanced" || val === "quality") return val;
    return "fast";
  } catch {
    return "fast";
  }
}

function readStoredCheckpoint(): string {
  try {
    return window.localStorage.getItem(STORAGE_KEY_CHECKPOINT) ?? "";
  } catch {
    return "";
  }
}

export function App() {
  const [chats, setChats] = useState<ChatSummary[]>([]);
  const [activeChatId, setActiveChatId] = useState<string | null>(null);
  const [thread, setThread] = useState<ChatThread | null>(null);
  const [searchQuery, setSearchQuery] = useState("");

  const [systemStatus, setSystemStatus] = useState<SystemStatus | null>(null);
  const [telemetry, setTelemetry] = useState<TelemetryPayload | null>(null);
  const [modelsData, setModelsData] = useState<ModelsResponse | null>(null);
  const [profiles, setProfiles] = useState<GenerationProfile[]>([]);
  const [imageEngines, setImageEngines] = useState<ImageEngineOption[]>([]);
  const [videoEngines, setVideoEngines] = useState<VideoEngineOption[]>([]);
  const [videoPresets, setVideoPresets] = useState<VideoPreset[]>([]);
  const [videoPresetsByEngine, setVideoPresetsByEngine] = useState<Record<string, VideoPreset[]>>({});
  const [accelerators, setAccelerators] = useState({
    sage_attention: false,
    flux_turbo_available: false,
    sdxl_dmd2_available: false,
  });
  const [detailerCaps, setDetailerCaps] = useState<DetailerCapabilities | null>(null);
  const [showSeriesBible, setShowSeriesBible] = useState(false);

  // Composer state synced to active chat + persisted studio preferences
  const [provider, setProvider] = useState<BrainProvider>("ollama");
  const [modelId, setModelId] = useState("");
  const [modality, setModality] = useState<ModalityId>(readStoredModality);
  const [autoMode, setAutoMode] = useState<boolean>(readStoredAutoMode);
  const [creativeFormat, setCreativeFormat] = useState<CreativeFormatId>(readStoredCreativeFormat);
  const [avatarStudioEntities, setAvatarStudioEntities] = useState<SeriesEntityRecord[]>([]);
  const [avatarStudioPresets, setAvatarStudioPresets] = useState<AvatarStudioPresetsPayload | null>(null);
  const [loraTrainingStatus, setLoraTrainingStatus] = useState<LoraTrainingStatus | null>(null);
  const [dismissedLoraJobId, setDismissedLoraJobId] = useState<string>("");
  const [avatarStudioConfig, setAvatarStudioConfig] = useState<AvatarStudioParams>({
    avatar_slug: "",
    avatar_name: "",
    content_level: "leve",
    scene_es: "",
    pose_es: "",
    outfit_es: "",
    aspect_ratio: "4:5",
    create_new_reference: false,
    sdxl_checkpoint: "",
    lora_strength: 0.85,
  });

  const refreshAvatarStudioEntities = useCallback(async () => {
    try {
      const [ents, presets] = await Promise.all([
        api.listSeriesEntities(),
        api.getAvatarStudioPresets(),
      ]);
      setAvatarStudioEntities(ents.filter((e) => e.kind === "character"));
      setAvatarStudioPresets(presets);
      if (presets.lora_training) {
        setLoraTrainingStatus(presets.lora_training);
      }
    } catch {
      // ignore non-fatal list errors
    }
  }, []);

  useEffect(() => {
    if (creativeFormat !== "avatar_studio") return;
    void refreshAvatarStudioEntities();
  }, [creativeFormat, refreshAvatarStudioEntities]);
  const [manualProfileId, setManualProfileId] = useState<string>(readStoredManualProfile);
  const [imageEngine, setImageEngine] = useState<ImageEngineId>(readStoredEngine);
  const [videoEngine, setVideoEngine] = useState<VideoEngineId>(readStoredVideoEngine);
  const [checkpointName, setCheckpointName] = useState<string>(readStoredCheckpoint);
  const [qualityPreset, setQualityPreset] = useState<QualityPresetId>(readStoredPreset);
  const [detailerMode, setDetailerMode] = useState<DetailerMode>(readStoredDetailer);
  const profileId = autoMode ? "auto" : manualProfileId;
  const [prompt, setPrompt] = useState("");
  const [attachedAsset, setAttachedAsset] = useState<AssetRecord | null>(null);
  const [maskAsset, setMaskAsset] = useState<AssetRecord | null>(null);
  const [animateLocked, setAnimateLocked] = useState(false);
  const [showMaskEditor, setShowMaskEditor] = useState(false);
  const [paramsOverride, setParamsOverride] = useState<GenerationParamsOverride>({});

  // Live execution & UI feedback state
  const [activeJob, setActiveJob] = useState<ActiveJobRef | null>(null);
  const [liveStartedAtMs, setLiveStartedAtMs] = useState<number | null>(null);
  const [liveEvents, setLiveEvents] = useState<PipelineProgressEvent[]>([]);
  const [isCancelling, setIsCancelling] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [isFreeingVram, setIsFreeingVram] = useState(false);
  const [isDraggingFile, setIsDraggingFile] = useState(false);
  const [notice, setNotice] = useState<{ kind: "error" | "info"; text: string; retryable?: boolean } | null>(null);

  const sseRef = useRef<EventSource | null>(null);
  const lastSubmittedRef = useRef<{
    prompt: string;
    inputAsset: AssetRecord | null;
    maskAsset: AssetRecord | null;
  } | null>(null);

  const showNotice = useCallback((kind: "error" | "info", text: string, retryable = false) => {
    setNotice({ kind, text, retryable });
  }, []);

  const loraTrainingActive = Boolean(
    loraTrainingStatus &&
      (loraTrainingStatus.state === "preparing_dataset" ||
        loraTrainingStatus.state === "training" ||
        loraTrainingStatus.state === "saving"),
  );

  useEffect(() => {
    if (!loraTrainingActive) return;
    const timer = window.setInterval(() => {
      void api
        .getLoraTrainingStatus()
        .then((st) => {
          setLoraTrainingStatus(st);
          if (st.state === "completed" || st.state === "failed" || st.state === "cancelled") {
            void refreshAvatarStudioEntities();
            if (st.state === "completed") {
              showNotice("info", st.message || "LoRA entrenado y vinculado al avatar.");
            } else if (st.state === "failed" && st.error) {
              showNotice("error", `Entrenamiento LoRA falló: ${st.error}`);
            }
          }
        })
        .catch(() => undefined);
    }, 2500);
    return () => window.clearInterval(timer);
  }, [loraTrainingActive, refreshAvatarStudioEntities, showNotice]);

  const handleStartLoraTraining = async (slug: string, checkpointName?: string, steps = 280) => {
    setNotice(null);
    try {
      const st = await api.startEntityLoraTraining(slug, {
        checkpoint_name: checkpointName || "",
        steps,
      });
      setDismissedLoraJobId("");
      setLoraTrainingStatus(st);
      showNotice("info", st.message || "Entrenamiento LoRA iniciado en GPU local.");
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo iniciar entrenamiento LoRA.");
    }
  };

  const handleCancelLoraTraining = async () => {
    try {
      const res = await api.cancelLoraTraining();
      setLoraTrainingStatus(res.status);
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo cancelar el entrenamiento.");
    }
  };

  const handleAssignEntityLora = async (slug: string, loraFilename: string, checkpointName?: string) => {
    setNotice(null);
    try {
      await api.assignEntityLora(slug, {
        lora_filename: loraFilename,
        strength: avatarStudioConfig.lora_strength ?? 0.85,
        checkpoint: checkpointName || "",
      });
      await refreshAvatarStudioEntities();
      showNotice(
        "info",
        loraFilename
          ? `LoRA '${loraFilename}' vinculado correctamente al avatar.`
          : "LoRA desvinculado del avatar.",
      );
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo vincular el LoRA.");
    }
  };

  const loadChats = useCallback(async (q = "") => {
    const list = await api.listChats(q);
    setChats(list);
    return list;
  }, []);

  const loadThread = useCallback(async (chatId: string) => {
    const data = await api.getChatThread(chatId);
    setThread(data);
    setActiveChatId(chatId);
    setProvider(data.chat.brain_provider);
    setModelId(data.chat.brain_model);
    if (data.chat.profile_id && data.chat.profile_id !== "auto") {
      setManualProfileId(data.chat.profile_id);
    }
  }, []);

  const refreshSystem = useCallback(async () => {
    const [status, models, profData] = await Promise.all([
      api.getSystemStatus(),
      api.getModels(),
      api.getProfiles(),
    ]);
    setSystemStatus(status);
    setModelsData(models);
    setProfiles(profData.profiles);
    setImageEngines(profData.imageEngines);
    setVideoEngines(profData.videoEngines);
    setVideoPresets(profData.videoPresets);
    setVideoPresetsByEngine(profData.videoPresetsByEngine);
    setAccelerators(profData.accelerators);
    setDetailerCaps(profData.detailer);
    const anyVideoAvailable = profData.videoEngines.some((e) => e.available);
    const cineInfo = profData.videoEngines.find((e) => e.id === "wan22_a14b_cine");
    const wan5bInfo = profData.videoEngines.find((e) => e.id === "wan22_ti2v_5b");
    if (!anyVideoAvailable) {
      setModality("image");
    } else if (cineInfo && !cineInfo.available) {
      setVideoEngine("wan22_ti2v_5b");
    } else if (wan5bInfo && !wan5bInfo.available && cineInfo?.available) {
      setVideoEngine("wan22_a14b_cine");
    }
    const zImageInfo = profData.imageEngines.find((e) => e.id === "z_image_turbo");
    const sdxlInfo = profData.imageEngines.find((e) => e.id === "sdxl_checkpoint");
    if (zImageInfo && !zImageInfo.available) {
      setImageEngine((prev) => (prev === "z_image_turbo" ? "flux_kontext" : prev));
    }
    if (sdxlInfo && !sdxlInfo.available) {
      setImageEngine((prev) => (prev === "sdxl_checkpoint" ? "flux_kontext" : prev));
    } else if (sdxlInfo?.default_checkpoint) {
      setCheckpointName((prev) =>
        prev && sdxlInfo.checkpoints.includes(prev) ? prev : sdxlInfo.default_checkpoint,
      );
    }
    return { status, models };
  }, []);

  const attachJobStream = useCallback(
    (job: ActiveJobRef) => {
      sseRef.current?.close();
      setActiveJob(job);
      setLiveStartedAtMs(Date.now());
      setLiveEvents([]);
      setIsCancelling(false);

      const es = new EventSource(`/api/jobs/${job.job_id}/events`);
      sseRef.current = es;

      es.addEventListener("progress", (ev) => {
        try {
          const parsed = JSON.parse((ev as MessageEvent).data) as PipelineProgressEvent;
          setLiveEvents((prev) => [...prev, parsed]);
        } catch {
          // ignore malformed frame
        }
      });

      const finalize = async (
        kind: "completed" | "cancelled" | "error",
        message?: string,
      ) => {
        es.close();
        sseRef.current = null;
        setActiveJob(null);
        setLiveStartedAtMs(null);
        setIsCancelling(false);
        await Promise.all([
          loadChats(searchQuery),
          loadThread(job.chat_id),
          refreshSystem().catch(() => undefined),
          api.getTelemetry().then(setTelemetry).catch(() => undefined),
        ]);
        if (kind === "completed") {
          try {
            const ents = await api.listSeriesEntities();
            const chars = ents.filter((e) => e.kind === "character");
            setAvatarStudioEntities(chars);
            const latestThread = await api.getChatThread(job.chat_id);
            const lastGen = latestThread.generations[latestThread.generations.length - 1];
            const gParams = (lastGen?.params ?? {}) as Record<string, unknown>;
            if (
              gParams.avatar_studio &&
              gParams.is_new_avatar &&
              typeof gParams.avatar_slug === "string" &&
              gParams.avatar_slug
            ) {
              const newSlug = gParams.avatar_slug;
              setAvatarStudioConfig((prev) => ({
                ...prev,
                avatar_slug: newSlug,
                avatar_name: "",
                create_new_reference: false,
              }));
            }
            if (gParams.lora_training_started) {
              setDismissedLoraJobId("");
              const st = await api.getLoraTrainingStatus();
              setLoraTrainingStatus(st);
            }
          } catch {
            // non-fatal avatar list refresh
          }
          // Always sync live LoRA status after any chat turn in case a background training job started
          void api
            .getLoraTrainingStatus()
            .then((st) => {
              if (st && st.state !== "idle") {
                setLoraTrainingStatus(st);
              }
            })
            .catch(() => undefined);
        }
        if (kind === "error" || kind === "cancelled") {
          const last = lastSubmittedRef.current;
          if (last) {
            setPrompt((prev) => (prev.trim() ? prev : last.prompt));
            if (last.inputAsset) {
              setAttachedAsset((prev) => prev ?? last.inputAsset);
            }
            if (last.maskAsset) {
              setMaskAsset((prev) => prev ?? last.maskAsset);
            }
          }
          if (kind === "error" && message) {
            showNotice("error", message, Boolean(last));
          } else if (kind === "cancelled") {
            showNotice("info", "Generación cancelada y GPU liberada. Mandato restaurado en el cuadro.", Boolean(last));
          }
        }
      };

      es.addEventListener("completed", () => {
        void finalize("completed");
      });

      es.addEventListener("cancelled", () => {
        void finalize("cancelled");
      });

      es.addEventListener("error", (ev) => {
        const msgEvent = ev as MessageEvent;
        if (msgEvent.data) {
          try {
            const parsed = JSON.parse(msgEvent.data) as { message?: string };
            void finalize("error", parsed.message ?? "Error durante la generación.");
            return;
          } catch {
            // fall through
          }
        }
        // Only treat connection drop as error if stream actually closed
        if (es.readyState === EventSource.CLOSED) {
          void finalize("error", "Se perdió la conexión con el stream de generación.");
        }
      });
    },
    [loadChats, loadThread, refreshSystem, searchQuery, showNotice],
  );

  // Initial bootstrap
  useEffect(() => {
    let mounted = true;
    void (async () => {
      try {
        const [{ models }, existingChats, runningJob, loraSt] = await Promise.all([
          refreshSystem(),
          loadChats(""),
          api.getActiveJob(),
          api.getLoraTrainingStatus().catch(() => null),
        ]);
        if (!mounted) return;
        if (loraSt && loraSt.state !== "idle") {
          setLoraTrainingStatus(loraSt);
        }

        if (existingChats.length > 0) {
          await loadThread(existingChats[0].id);
        } else {
          const defaultProvider = models.defaults.brain_provider;
          const defaultModel =
            defaultProvider === "ollama"
              ? models.ollama.find((m) => m.id === models.defaults.ollama_model)?.id ||
                models.ollama.find((m) => m.supports_vision)?.id ||
                models.ollama[0]?.id ||
                ""
              : models.lmstudio.find((m) => m.id === models.defaults.lmstudio_model)?.id ||
                models.lmstudio.find((m) => m.supports_vision)?.id ||
                models.lmstudio[0]?.id ||
                "";
          const created = await api.createChat({
            title: "Estudio principal",
            brain_provider: defaultProvider,
            brain_model: defaultModel,
            profile_id: "auto",
          });
          await loadChats("");
          await loadThread(created.id);
        }

        if (runningJob) {
          attachJobStream(runningJob);
        }
      } catch (err) {
        if (mounted) {
          showNotice(
            "error",
            err instanceof Error ? err.message : "No se pudo conectar al backend de KRONOS.",
          );
        }
      }
    })();

    return () => {
      mounted = false;
      sseRef.current?.close();
    };
  }, [attachJobStream, loadChats, loadThread, refreshSystem, showNotice]);

  // Persist studio mode, modality, engine, checkpoint, quality preset, manual profile & detailer across reloads
  useEffect(() => {
    try {
      window.localStorage.setItem(STORAGE_KEY_MODALITY, modality);
      window.localStorage.setItem(STORAGE_KEY_AUTO_MODE, String(autoMode));
      window.localStorage.setItem(STORAGE_KEY_MANUAL_PROFILE, manualProfileId);
      window.localStorage.setItem(STORAGE_KEY_ENGINE, imageEngine);
      window.localStorage.setItem(STORAGE_KEY_VIDEO_ENGINE, videoEngine);
      window.localStorage.setItem(STORAGE_KEY_PRESET, qualityPreset);
      window.localStorage.setItem(STORAGE_KEY_DETAILER, detailerMode);
      if (checkpointName) {
        window.localStorage.setItem(STORAGE_KEY_CHECKPOINT, checkpointName);
      }
    } catch {
      // ignore storage quota / private mode failures
    }
  }, [modality, autoMode, manualProfileId, imageEngine, videoEngine, qualityPreset, checkpointName, detailerMode]);

  // Live hardware telemetry polling (every 3s)
  useEffect(() => {
    const tick = () => {
      void api.getTelemetry().then(setTelemetry).catch(() => undefined);
    };
    tick();
    const id = window.setInterval(tick, 3000);
    return () => window.clearInterval(id);
  }, []);

  // Re-probe available LLM brains & engines when returning to the tab (no F5 needed after deleting/installing models)
  useEffect(() => {
    let lastRefreshAt = Date.now();
    const maybeRefresh = () => {
      if (document.visibilityState === "hidden") return;
      const now = Date.now();
      if (now - lastRefreshAt < 5000) return;
      lastRefreshAt = now;
      void refreshSystem().catch(() => undefined);
      void api
        .getLoraTrainingStatus()
        .then((st) => {
          if (st && st.state !== "idle") {
            setLoraTrainingStatus(st);
          }
        })
        .catch(() => undefined);
    };
    window.addEventListener("focus", maybeRefresh);
    document.addEventListener("visibilitychange", maybeRefresh);
    return () => {
      window.removeEventListener("focus", maybeRefresh);
      document.removeEventListener("visibilitychange", maybeRefresh);
    };
  }, [refreshSystem]);

  // Debounced sidebar search
  useEffect(() => {
    const id = window.setTimeout(() => {
      void loadChats(searchQuery).catch(() => undefined);
    }, 180);
    return () => window.clearTimeout(id);
  }, [loadChats, searchQuery]);

  // Auto-heal stale/deleted provider or model (e.g. after removing LM Studio or old Ollama models)
  useEffect(() => {
    if (!modelsData) return;
    const currentList = provider === "lmstudio" ? modelsData.lmstudio : modelsData.ollama;
    const fallbackProvider: BrainProvider = provider === "lmstudio" ? "ollama" : "lmstudio";
    const fallbackList = fallbackProvider === "lmstudio" ? modelsData.lmstudio : modelsData.ollama;

    if (currentList.length === 0 && fallbackList.length > 0) {
      const nextModel =
        fallbackProvider === "ollama"
          ? (fallbackList.find((m) => m.id === modelsData.defaults.ollama_model)?.id ??
            fallbackList.find((m) => m.supports_vision)?.id ??
            fallbackList[0].id)
          : fallbackList[0].id;
      setProvider(fallbackProvider);
      setModelId(nextModel);
      if (activeChatId) {
        void api
          .updateChat(activeChatId, { brain_provider: fallbackProvider, brain_model: nextModel })
          .catch(() => undefined);
      }
      return;
    }

    if (currentList.length > 0 && (!modelId || !currentList.some((m) => m.id === modelId))) {
      const nextModel =
        provider === "ollama"
          ? (currentList.find((m) => m.id === modelsData.defaults.ollama_model)?.id ??
            currentList.find((m) => m.supports_vision)?.id ??
            currentList[0].id)
          : currentList[0].id;
      setModelId(nextModel);
      if (activeChatId) {
        void api.updateChat(activeChatId, { brain_model: nextModel }).catch(() => undefined);
      }
    }
  }, [modelsData, provider, modelId, activeChatId]);

  // Ensure selected model stays valid when switching provider
  const handleProviderChange = async (nextProvider: BrainProvider) => {
    setProvider(nextProvider);
    const list = nextProvider === "lmstudio" ? modelsData?.lmstudio ?? [] : modelsData?.ollama ?? [];
    const nextModel =
      nextProvider === "ollama"
        ? (list.find((m) => m.id === modelsData?.defaults.ollama_model)?.id ??
          list.find((m) => m.supports_vision)?.id ??
          list[0]?.id ??
          "")
        : list[0]?.id ?? "";
    setModelId(nextModel);
    if (activeChatId) {
      await api.updateChat(activeChatId, {
        brain_provider: nextProvider,
        brain_model: nextModel,
      });
      await loadChats(searchQuery);
    }
  };

  const handleModelChange = async (nextModel: string) => {
    setModelId(nextModel);
    if (activeChatId) {
      await api.updateChat(activeChatId, { brain_model: nextModel });
    }
  };

  const handleAutoModeChange = async (nextAuto: boolean) => {
    setAutoMode(nextAuto);
    const nextProfile = nextAuto ? "auto" : manualProfileId;
    if (activeChatId) {
      await api.updateChat(activeChatId, { profile_id: nextProfile });
      await loadChats(searchQuery);
    }
  };

  const handleProfileChange = async (nextProfile: string) => {
    if (nextProfile === "auto") {
      await handleAutoModeChange(true);
      return;
    }
    setAutoMode(false);
    setManualProfileId(nextProfile);
    if (activeChatId) {
      await api.updateChat(activeChatId, { profile_id: nextProfile });
      await loadChats(searchQuery);
    }
  };

  const handleCreateChat = async () => {
    try {
      const list = provider === "lmstudio" ? modelsData?.lmstudio ?? [] : modelsData?.ollama ?? [];
      const defaultForProvider =
        provider === "ollama"
          ? modelsData?.defaults.ollama_model
          : modelsData?.defaults.lmstudio_model;
      const chosenModel =
        (modelId && list.some((m) => m.id === modelId) ? modelId : "") ||
        (defaultForProvider && list.some((m) => m.id === defaultForProvider)
          ? defaultForProvider
          : "") ||
        list.find((m) => m.supports_vision)?.id ||
        list[0]?.id ||
        "";
      const created = await api.createChat({
        title: `Estudio ${chats.length + 1}`,
        brain_provider: provider,
        brain_model: chosenModel,
        profile_id: profileId,
      });
      setAttachedAsset(null);
      setPrompt("");
      await loadChats(searchQuery);
      await loadThread(created.id);
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo crear el chat.");
    }
  };

  const handleRenameChat = async (chatId: string, newTitle: string) => {
    try {
      const updated = await api.updateChat(chatId, { title: newTitle });
      setChats((prev) => prev.map((c) => (c.id === chatId ? { ...c, title: updated.title } : c)));
      setThread((prev) =>
        prev && prev.chat.id === chatId ? { ...prev, chat: { ...prev.chat, title: updated.title } } : prev,
      );
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo renombrar el chat.");
    }
  };

  const handleDeleteChat = async (chatId: string) => {
    try {
      await api.deleteChat(chatId);
      const remaining = await loadChats(searchQuery);
      if (activeChatId === chatId) {
        setAttachedAsset(null);
        if (remaining.length > 0) {
          await loadThread(remaining[0].id);
        } else {
          setThread(null);
          setActiveChatId(null);
        }
      }
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudo eliminar el chat.");
    }
  };

  const handleFileUpload = async (file: File) => {
    if (!activeChatId) {
      showNotice("error", "Crea o selecciona un chat antes de adjuntar una imagen.");
      return;
    }
    setIsUploading(true);
    setNotice(null);
    try {
      const asset = await api.uploadImage(activeChatId, file, "upload");
      setAttachedAsset(asset);
      setMaskAsset(null);
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "Error al subir la imagen.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleMaskApply = async (maskFile: File) => {
    if (!activeChatId) return;
    setShowMaskEditor(false);
    setIsUploading(true);
    setNotice(null);
    try {
      const uploadedMask = await api.uploadImage(activeChatId, maskFile, "mask");
      setMaskAsset(uploadedMask);
      showNotice(
        "info",
        "Máscara aplicada: solo se regenerará la zona pintada (rostro y fondo intactos).",
      );
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "Error al guardar la máscara.");
    } finally {
      setIsUploading(false);
    }
  };

  const handleSubmitGeneration = async (override?: {
    prompt?: string;
    inputAsset?: AssetRecord | null;
    maskAsset?: AssetRecord | null;
  }) => {
    if (!activeChatId) return;
    const isOverride = Boolean(override);
    const effectiveInputAsset = isOverride ? (override?.inputAsset ?? null) : attachedAsset;
    const effectiveMaskAsset = isOverride ? (override?.maskAsset ?? null) : maskAsset;
    const isAvatarStudio =
      !isOverride &&
      autoMode &&
      !animateLocked &&
      effectiveInputAsset?.asset_type !== "video" &&
      creativeFormat === "avatar_studio";
    const rawPrompt = isOverride ? (override?.prompt ?? "").trim() : prompt.trim();
    if (!isAvatarStudio && !rawPrompt) return;
    setNotice(null);

    let currentPrompt = rawPrompt;
    if (isAvatarStudio && !currentPrompt) {
      const picked = avatarStudioEntities.find((e) => e.slug === avatarStudioConfig.avatar_slug);
      if (picked && !avatarStudioConfig.create_new_reference) {
        const bits = [
          avatarStudioConfig.scene_es,
          avatarStudioConfig.pose_es,
          avatarStudioConfig.outfit_es,
        ].filter(Boolean);
        currentPrompt =
          bits.length > 0
            ? `Sesión Estudio de Avatar con ${picked.name}: ${bits.join(", ")}`
            : `Sesión Estudio de Avatar con ${picked.name}`;
      } else {
        const nm = avatarStudioConfig.avatar_name.trim() || "Nuevo Avatar";
        currentPrompt = `Crear avatar ficticio adulto sin fondo llamado ${nm}`;
      }
    }
    const currentAsset = isAvatarStudio ? null : effectiveInputAsset;
    const currentMask = isAvatarStudio ? null : effectiveMaskAsset;
    lastSubmittedRef.current = {
      prompt: currentPrompt,
      inputAsset: currentAsset,
      maskAsset: currentMask,
    };

    try {
      const effectiveModality: ModalityId = autoMode
        ? animateLocked || currentAsset?.asset_type === "video"
          ? "video"
          : "image"
        : modality;
      const fastLoraReady =
        !autoMode &&
        effectiveModality === "image" &&
        qualityPreset === "fast" &&
        !currentMask &&
        ((imageEngine === "flux_kontext" && accelerators.flux_turbo_available) ||
          (imageEngine === "sdxl_checkpoint" && accelerators.sdxl_dmd2_available));
      const mergedParams: GenerationParamsOverride = autoMode
        ? effectiveModality === "video"
          ? {}
          : isAvatarStudio
            ? { detailer_mode: "off", avatar_studio: avatarStudioConfig }
            : { detailer_mode: "auto" }
        : effectiveModality === "video"
          ? {
              ...(paramsOverride.aspect_ratio && currentAsset?.asset_type !== "video"
                ? { aspect_ratio: paramsOverride.aspect_ratio }
                : {}),
              ...(paramsOverride.frames ? { frames: paramsOverride.frames } : {}),
              ...(paramsOverride.steps ? { steps: paramsOverride.steps } : {}),
              ...(paramsOverride.guidance ? { guidance: paramsOverride.guidance } : {}),
              ...(paramsOverride.seed ? { seed: paramsOverride.seed } : {}),
            }
          : {
              ...paramsOverride,
              ...(fastLoraReady && !paramsOverride.steps ? { use_fast_lora: true } : {}),
              ...(detailerCaps?.available ? { detailer_mode: detailerMode } : {}),
            };
      const effectiveFormat: CreativeFormatId =
        autoMode && !animateLocked && currentAsset?.asset_type !== "video" ? creativeFormat : "auto";
      const job = await api.startGeneration(activeChatId, {
        prompt: currentPrompt,
        brain_provider: provider,
        brain_model: modelId,
        profile_id: autoMode ? "auto" : manualProfileId,
        modality:
          effectiveFormat === "chat_story" ||
          effectiveFormat === "viral_challenge" ||
          effectiveFormat === "series_tutorial" ||
          effectiveFormat === "cine_video"
            ? "video"
            : effectiveFormat === "image" ||
                effectiveFormat === "social_photo" ||
                effectiveFormat === "avatar_studio"
              ? "image"
              : effectiveModality,
        image_engine: imageEngine,
        video_engine: videoEngine,
        checkpoint_name:
          !autoMode && effectiveModality === "image" && imageEngine === "sdxl_checkpoint"
            ? checkpointName || null
            : null,
        quality_preset: qualityPreset,
        input_asset_id: currentAsset?.id ?? null,
        mask_asset_id:
          effectiveModality === "image" && currentAsset && currentMask ? currentMask.id : null,
        auto_route: autoMode,
        lock_modality: autoMode && (animateLocked || currentAsset?.asset_type === "video"),
        creative_format: effectiveFormat,
        params: Object.keys(mergedParams).length > 0 ? mergedParams : undefined,
      });
      if (!isOverride) {
        setPrompt("");
        setAttachedAsset(null);
        setMaskAsset(null);
        setAnimateLocked(false);
      }
      attachJobStream(job);
      // Refresh thread quickly so user message appears right away
      window.setTimeout(() => {
        void loadThread(activeChatId).catch(() => undefined);
      }, 250);
    } catch (err) {
      showNotice(
        "error",
        err instanceof Error ? err.message : "No se pudo iniciar la generación.",
        Boolean(lastSubmittedRef.current),
      );
    }
  };

  const handleCancel = async () => {
    if (!activeJob) return;
    setIsCancelling(true);
    try {
      await api.cancelJob(activeJob.job_id);
    } catch (err) {
      setIsCancelling(false);
      showNotice("error", err instanceof Error ? err.message : "No se pudo cancelar.");
    }
  };

  const handleFreeVram = async () => {
    setIsFreeingVram(true);
    setNotice(null);
    try {
      await api.freeVram();
      await Promise.all([refreshSystem(), api.getTelemetry().then(setTelemetry)]);
      showNotice("info", "VRAM y RAM liberadas en LM Studio, Ollama y ComfyUI.");
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "Error al liberar memoria.");
    } finally {
      setIsFreeingVram(false);
    }
  };

  const handleStitchVideoScene = async (asset: AssetRecord) => {
    if (!activeChatId) return;
    setNotice(null);
    try {
      const res = await api.stitchSceneVideo(activeChatId, asset.id);
      await Promise.all([loadChats(searchQuery), loadThread(activeChatId)]);
      showNotice(
        "info",
        `Escena unida en un solo MP4 continuo (${res.clip_count} clips · ${res.duration_s}s).`,
      );
    } catch (err) {
      showNotice("error", err instanceof Error ? err.message : "No se pudieron unir los clips.");
    }
  };

  return (
    <div
      className="flex h-full w-full overflow-hidden bg-[#090b10]"
      onDragOver={(e) => {
        if (e.dataTransfer.types.includes("Files")) {
          e.preventDefault();
          setIsDraggingFile(true);
        }
      }}
      onDragLeave={(e) => {
        if (e.currentTarget === e.target) setIsDraggingFile(false);
      }}
      onDrop={(e) => {
        e.preventDefault();
        setIsDraggingFile(false);
        const file = Array.from(e.dataTransfer.files).find((f) => f.type.startsWith("image/"));
        if (file) void handleFileUpload(file);
      }}
    >
      <Sidebar
        chats={chats}
        activeChatId={activeChatId}
        searchQuery={searchQuery}
        profiles={profiles}
        busyChatId={activeJob?.chat_id ?? null}
        onSearchChange={setSearchQuery}
        onSelectChat={(id) => {
          setAttachedAsset(null);
          setMaskAsset(null);
          setAnimateLocked(false);
          void loadThread(id);
        }}
        onCreateChat={() => void handleCreateChat()}
        onRenameChat={handleRenameChat}
        onDeleteChat={handleDeleteChat}
      />

      <main className="relative flex min-w-0 flex-1 flex-col">
        <StudioHeader
          activeChat={thread?.chat ?? null}
          systemStatus={systemStatus}
          telemetry={telemetry}
          isGenerating={activeJob !== null}
          isFreeingVram={isFreeingVram}
          onRenameChat={handleRenameChat}
          onFreeVram={handleFreeVram}
          onRefreshStatus={async () => {
            await refreshSystem();
            showNotice("info", "Estado de motores y modelos actualizado.");
          }}
          onOpenSeriesBible={() => setShowSeriesBible(true)}
          onOpenOutputsFolder={async () => {
            try {
              const info = await api.openOutputsFolder();
              showNotice("info", `Carpeta abierta en tu PC: ${info.folder}`);
            } catch (err) {
              showNotice("error", err instanceof Error ? err.message : "No se pudo abrir la carpeta.");
            }
          }}
        />

        {notice && (
          <div
            className={`flex items-center justify-between border-b px-5 py-2 text-xs ${
              notice.kind === "error"
                ? "border-rose-500/30 bg-rose-500/10 text-rose-200"
                : "border-emerald-500/30 bg-emerald-500/10 text-emerald-200"
            }`}
          >
            <div className="flex items-center gap-2">
              <AlertCircle className="h-3.5 w-3.5 shrink-0" />
              <span>{notice.text}</span>
            </div>
            <div className="flex items-center gap-1">
              {notice.retryable && lastSubmittedRef.current && activeJob === null && (
                <button
                  type="button"
                  onClick={() => {
                    const last = lastSubmittedRef.current;
                    if (last) {
                      void handleSubmitGeneration({
                        prompt: last.prompt,
                        inputAsset: last.inputAsset,
                        maskAsset: last.maskAsset,
                      });
                    }
                  }}
                  className="rounded p-1 opacity-85 hover:bg-white/10 hover:opacity-100"
                  title="Reenviar último mandato"
                  aria-label="Reenviar último mandato"
                >
                  <RotateCcw className="h-3.5 w-3.5" />
                </button>
              )}
              <button
                type="button"
                onClick={() => setNotice(null)}
                className="rounded p-0.5 opacity-70 hover:opacity-100"
                title="Cerrar aviso"
                aria-label="Cerrar aviso"
              >
                <X className="h-3.5 w-3.5" />
              </button>
            </div>
          </div>
        )}

        <MessageThread
          messages={thread?.messages ?? []}
          profiles={profiles}
          videoAvailable={Boolean(videoEngines.some((e) => e.available))}
          isGenerating={activeJob !== null && activeJob.chat_id === activeChatId}
          liveStartedAtMs={liveStartedAtMs}
          liveEvents={liveEvents}
          isCancelling={isCancelling}
          onCancelGeneration={() => void handleCancel()}
          onResendPrompt={(text, asset) =>
            void handleSubmitGeneration({ prompt: text, inputAsset: asset ?? null, maskAsset: null })
          }
          onLoadPromptToComposer={(text, asset) => {
            setPrompt(text);
            if (asset) {
              setAttachedAsset(asset);
              setMaskAsset(null);
            }
          }}
          onUseOutputAsReference={(asset) => {
            setModality("image");
            setAnimateLocked(false);
            setAttachedAsset(asset);
            setMaskAsset(null);
            showNotice("info", "Imagen cargada como referencia. Puedes pintar máscara para editar solo una zona.");
          }}
          onSaveOutputAsAvatar={async (asset, name) => {
            setNotice(null);
            try {
              const res = await api.saveEntityFromAsset({ asset_id: asset.id, name });
              await refreshAvatarStudioEntities();
              setAvatarStudioConfig((prev) => ({
                ...prev,
                avatar_slug: res.entity.slug,
                avatar_name: "",
                create_new_reference: false,
              }));
              showNotice(
                "info",
                `Avatar '${res.entity.name}' guardado en Biblia → Elenco${res.cutout_ok ? " (sin fondo listo)" : ""}. Ya puedes usarlo en Auto o escribir 'Entrena el LoRA de ${res.entity.name}'.`,
              );
            } catch (err) {
              showNotice(
                "error",
                err instanceof Error ? err.message : "No se pudo guardar la imagen como avatar.",
              );
            }
          }}
          onAnimateOutputImage={(asset) => {
            setModality("video");
            setAnimateLocked(true);
            setAttachedAsset(asset);
            setMaskAsset(null);
            showNotice(
              "info",
              "Imagen cargada para animar con Wan 2.2 Cine 14B (I2V). Describe el movimiento.",
            );
          }}
          onContinueVideoScene={(asset) => {
            setModality("video");
            setAnimateLocked(true);
            setAttachedAsset(asset);
            setMaskAsset(null);
            showNotice(
              "info",
              "Último cuadro del clip preparado para continuar la escena (misma resolución). Describe cómo sigue la acción.",
            );
          }}
          onStitchVideoScene={(asset) => void handleStitchVideoScene(asset)}
          onOpenAssetFolder={async (asset) => {
            try {
              const info = await api.openAssetFolder(asset.id);
              showNotice("info", `Archivo abierto en tu PC: ${info.path}`);
            } catch (err) {
              showNotice(
                "error",
                err instanceof Error ? err.message : "No se pudo abrir la carpeta del archivo.",
              );
            }
          }}
          onDeleteAsset={async (asset) => {
            try {
              const res = await api.deleteAsset(asset.id);
              if (attachedAsset?.id === asset.id) {
                setAttachedAsset(null);
                setMaskAsset(null);
                setAnimateLocked(false);
              }
              if (activeChatId) {
                await loadThread(activeChatId);
              }
              showNotice(
                "info",
                `Archivo eliminado del disco (${res.removed_files} elemento${res.removed_files === 1 ? "" : "s"} liberado${res.removed_files === 1 ? "" : "s"}).`,
              );
            } catch (err) {
              showNotice(
                "error",
                err instanceof Error ? err.message : "No se pudo eliminar el archivo.",
              );
            }
          }}
          onReuseSeed={(seed) => {
            setAutoMode(false);
            setParamsOverride((prev) => ({ ...prev, seed }));
            showNotice("info", `Modo Manual activado con semilla ${seed} en Parámetros.`);
          }}
          onPickStarter={(starterPrompt, starterProfile) => {
            setModality("image");
            if (attachedAsset?.asset_type === "video") {
              setAttachedAsset(null);
              setMaskAsset(null);
            }
            setPrompt(starterPrompt);
            if (!autoMode) {
              void handleProfileChange(starterProfile);
            }
          }}
        />

        {loraTrainingStatus &&
          loraTrainingStatus.state !== "idle" &&
          (loraTrainingActive || loraTrainingStatus.job_id !== dismissedLoraJobId) && (
            <div
              className={`border-t px-5 py-2.5 text-xs ${
                loraTrainingActive
                  ? "border-fuchsia-500/35 bg-fuchsia-500/10 text-fuchsia-100"
                  : loraTrainingStatus.state === "completed"
                    ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-100"
                    : "border-rose-500/35 bg-rose-500/10 text-rose-100"
              }`}
            >
              <div className="mx-auto max-w-4xl space-y-1.5">
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="font-semibold">
                      {loraTrainingActive
                        ? `Entrenando LoRA · ${loraTrainingStatus.avatar_name}`
                        : loraTrainingStatus.state === "completed"
                          ? `LoRA listo · ${loraTrainingStatus.avatar_name}`
                          : loraTrainingStatus.state === "cancelled"
                            ? `Entrenamiento LoRA cancelado · ${loraTrainingStatus.avatar_name}`
                            : `Error entrenando LoRA · ${loraTrainingStatus.avatar_name}`}
                    </span>
                    <span className="text-[11px] opacity-90">
                      {loraTrainingStatus.error || loraTrainingStatus.message}
                    </span>
                  </div>
                  <div className="flex items-center gap-1.5">
                    {loraTrainingActive ? (
                      <button
                        type="button"
                        onClick={() => void handleCancelLoraTraining()}
                        className="rounded-md border border-rose-400/50 bg-rose-500/20 px-2.5 py-0.5 text-[11px] font-medium text-rose-200 hover:bg-rose-500/30"
                      >
                        Cancelar
                      </button>
                    ) : (
                      <>
                        {loraTrainingStatus.state === "completed" && loraTrainingStatus.avatar_slug && (
                          <button
                            type="button"
                            onClick={() => {
                              setAutoMode(true);
                              setCreativeFormat("avatar_studio");
                              try {
                                window.localStorage.setItem(STORAGE_KEY_CREATIVE_FORMAT, "avatar_studio");
                              } catch {
                                // ignore storage errors
                              }
                              setAvatarStudioConfig((prev) => ({
                                ...prev,
                                avatar_slug: loraTrainingStatus.avatar_slug,
                                avatar_name: "",
                                create_new_reference: false,
                                content_level: "explicito",
                              }));
                              setDismissedLoraJobId(loraTrainingStatus.job_id);
                              void refreshAvatarStudioEntities();
                            }}
                            className="rounded-md border border-emerald-400/50 bg-emerald-500/20 px-2.5 py-0.5 text-[11px] font-medium text-emerald-100 hover:bg-emerald-500/30"
                          >
                            Usar en Estudio de Avatar
                          </button>
                        )}
                        <button
                          type="button"
                          onClick={() => setDismissedLoraJobId(loraTrainingStatus.job_id)}
                          className="rounded p-0.5 opacity-75 hover:opacity-100"
                          title="Ocultar aviso"
                        >
                          <X className="h-3.5 w-3.5" />
                        </button>
                      </>
                    )}
                  </div>
                </div>
                {loraTrainingActive && (
                  <div className="space-y-1">
                    <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900/90">
                      <div
                        className="h-full bg-fuchsia-400 transition-all duration-300"
                        style={{
                          width: `${
                            loraTrainingStatus.state === "preparing_dataset"
                              ? Math.max(
                                  5,
                                  Math.round(
                                    (loraTrainingStatus.dataset_done /
                                      Math.max(1, loraTrainingStatus.dataset_total)) *
                                      45,
                                  ),
                                )
                              : Math.min(
                                  100,
                                  45 +
                                    Math.round(
                                      (loraTrainingStatus.step /
                                        Math.max(1, loraTrainingStatus.total_steps)) *
                                        55,
                                    ),
                                )
                          }%`,
                        }}
                      />
                    </div>
                    <div className="flex flex-wrap items-center gap-3 text-[10px] text-fuchsia-200/85">
                      <span>
                        Ángulos: {loraTrainingStatus.dataset_done}/{loraTrainingStatus.dataset_total}
                      </span>
                      <span>
                        Pasos: {loraTrainingStatus.step}/{loraTrainingStatus.total_steps}
                      </span>
                      {loraTrainingStatus.checkpoint_name && (
                        <span>Base: {loraTrainingStatus.checkpoint_name}</span>
                      )}
                      {loraTrainingStatus.vram_peak_mb > 0 && (
                        <span>Pico VRAM: {Math.round(loraTrainingStatus.vram_peak_mb)} MiB</span>
                      )}
                    </div>
                  </div>
                )}
              </div>
            </div>
          )}

        <Composer
          prompt={prompt}
          provider={provider}
          modelId={modelId}
          modality={autoMode ? (animateLocked || attachedAsset?.asset_type === "video" ? "video" : "image") : modality}
          autoMode={autoMode}
          creativeFormat={creativeFormat}
          avatarStudioConfig={avatarStudioConfig}
          avatarStudioEntities={avatarStudioEntities}
          avatarStudioPresets={avatarStudioPresets}
          loraTrainingStatus={loraTrainingStatus}
          onAvatarStudioConfigChange={setAvatarStudioConfig}
          onRefreshAvatarStudioEntities={() => void refreshAvatarStudioEntities()}
          onStartLoraTraining={(slug, ckpt, steps) => void handleStartLoraTraining(slug, ckpt, steps)}
          onCancelLoraTraining={() => void handleCancelLoraTraining()}
          onAssignEntityLora={(slug, loraFile, ckpt) => void handleAssignEntityLora(slug, loraFile, ckpt)}
          profileId={profileId}
          imageEngine={imageEngine}
          videoEngine={videoEngine}
          checkpointName={checkpointName}
          imageEngines={imageEngines}
          videoEngines={videoEngines}
          videoPresets={videoPresetsByEngine[videoEngine] ?? videoPresets}
          qualityPreset={qualityPreset}
          detailerMode={detailerMode}
          detailerCapabilities={detailerCaps}
          lmstudioModels={modelsData?.lmstudio ?? []}
          ollamaModels={modelsData?.ollama ?? []}
          profiles={profiles}
          attachedAsset={attachedAsset}
          maskAsset={maskAsset}
          paramsOverride={paramsOverride}
          isUploading={isUploading}
          isGenerating={activeJob !== null}
          onPromptChange={setPrompt}
          onProviderChange={(p) => void handleProviderChange(p)}
          onModelChange={(m) => void handleModelChange(m)}
          onModalityChange={(nextMod) => {
            setModality(nextMod);
            if (nextMod === "video") {
              setMaskAsset(null);
            } else if (attachedAsset?.asset_type === "video") {
              setAttachedAsset(null);
              setMaskAsset(null);
            }
          }}
          onAutoModeChange={(nextAuto) => void handleAutoModeChange(nextAuto)}
          onCreativeFormatChange={(nextFmt) => {
            setCreativeFormat(nextFmt);
            try {
              window.localStorage.setItem(STORAGE_KEY_CREATIVE_FORMAT, nextFmt);
            } catch {
              // ignore storage errors
            }
          }}
          onProfileChange={(p) => void handleProfileChange(p)}
          onImageEngineChange={setImageEngine}
          onVideoEngineChange={setVideoEngine}
          onCheckpointChange={setCheckpointName}
          onQualityPresetChange={setQualityPreset}
          onDetailerModeChange={setDetailerMode}
          onParamsChange={setParamsOverride}
          onFileSelected={(f) => void handleFileUpload(f)}
          onRemoveAttachment={() => {
            setAttachedAsset(null);
            setMaskAsset(null);
            setAnimateLocked(false);
            if (autoMode) setModality("image");
          }}
          onOpenMaskEditor={() => setShowMaskEditor(true)}
          onClearMask={() => setMaskAsset(null)}
          onSubmit={() => void handleSubmitGeneration()}
        />

        {showMaskEditor && attachedAsset && (
          <MaskEditorModal
            imageUrl={attachedAsset.url}
            onCancel={() => setShowMaskEditor(false)}
            onApplyMask={(maskFile) => void handleMaskApply(maskFile)}
          />
        )}

        {showSeriesBible && (
          <SeriesBibleDrawer
            onClose={() => setShowSeriesBible(false)}
            onInsertPrompt={(snippet) => setPrompt(snippet)}
            loraTrainingStatus={loraTrainingStatus}
            onStartLoraTraining={(slug, ckpt, steps) => void handleStartLoraTraining(slug, ckpt, steps)}
            onCancelLoraTraining={() => void handleCancelLoraTraining()}
          />
        )}

        {/* Drag-and-Drop Overlay */}
        {isDraggingFile && (
          <div className="pointer-events-none absolute inset-0 z-40 flex items-center justify-center bg-slate-950/80 backdrop-blur-xs">
            <div className="flex flex-col items-center rounded-2xl border-2 border-dashed border-amber-400/70 bg-[#10141d] px-10 py-8 text-center">
              <Upload className="h-9 w-9 text-amber-400" />
              <p className="mt-3 text-sm font-semibold text-amber-200">
                Suelta la imagen aquí para adjuntarla al chat
              </p>
              <p className="mt-1 text-xs text-slate-400">
                Se activará el modo Edición / Transformación (FLUX.1 Kontext)
              </p>
            </div>
          </div>
        )}
      </main>
    </div>
  );
}
