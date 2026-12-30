import {
  AlertTriangle,
  Brain,
  Brush,
  Camera,
  Cpu,
  Eye,
  Film,
  Gauge,
  Image as ImageIcon,
  Layers,
  MessageSquare,
  Paperclip,
  ScanFace,
  Send,
  SlidersHorizontal,
  Sparkles,
  Trophy,
  Upload,
  UserRound,
  X,
} from "lucide-react";
import { useRef, useState } from "react";
import type {
  AssetRecord,
  AvatarAspectRatio,
  AvatarContentLevel,
  AvatarStudioParams,
  AvatarStudioPresetsPayload,
  BrainProvider,
  CreativeFormatId,
  DetailerCapabilities,
  DetailerMode,
  GenerationParamsOverride,
  GenerationProfile,
  ImageEngineId,
  ImageEngineOption,
  LLMModelInfo,
  LoraTrainingStatus,
  ModalityId,
  QualityPresetId,
  SeriesEntityRecord,
  VideoAspectKind,
  VideoEngineId,
  VideoEngineOption,
  VideoPreset,
} from "../types";

const VIDEO_ASPECT_OPTIONS: Array<{ id?: VideoAspectKind; label: string }> = [
  { id: undefined, label: "Auto" },
  { id: "landscape", label: "16:9" },
  { id: "portrait", label: "9:16" },
  { id: "square", label: "1:1" },
];

const VIDEO_DURATION_OPTIONS: Array<{ frames: number; label: string }> = [
  { frames: 49, label: "2s (49f)" },
  { frames: 73, label: "3s (73f)" },
  { frames: 97, label: "4s (97f)" },
  { frames: 121, label: "5s (121f)" },
];

const DETAILER_OPTIONS: Array<{ id: DetailerMode; label: string; hint: string }> = [
  {
    id: "off",
    label: "Off",
    hint: "Off por defecto en todos los presets (en Corregir / Mejorar se activa automáticamente sobre rostro/manos)",
  },
  { id: "face", label: "Rostro", hint: "Refinado local YOLO + FaceDetailer sobre rostros detectados" },
  {
    id: "face_hands",
    label: "Rostro+Manos",
    hint: "Refinado local sobre rostros y manos detectadas",
  },
];

const QUALITY_OPTIONS: Array<{ id: QualityPresetId; label: string; hint: string }> = [
  { id: "fast", label: "Ágil", hint: "FLUX 14p (euler/beta) · SDXL 20p 1 MP (dpmpp_2m/karras)" },
  { id: "balanced", label: "Estándar", hint: "FLUX 20p (euler/beta) · SDXL 26p (dpmpp_2m_sde_gpu + PAG)" },
  { id: "quality", label: "Máxima", hint: "FLUX 26p (euler/beta) · SDXL 30p + PAG + Hi-Res Polish 1.25×" },
];

const ASPECT_PRESETS: Array<{ label: string; width?: number; height?: number }> = [
  { label: "Auto (encuadre)", width: undefined, height: undefined },
  { label: "1:1 (896)", width: 896, height: 896 },
  { label: "1:1 (1024)", width: 1024, height: 1024 },
  { label: "Retrato (768×1152)", width: 768, height: 1152 },
  { label: "Paisaje (1152×768)", width: 1152, height: 768 },
];

const CREATIVE_FORMAT_OPTIONS: Array<{ id: CreativeFormatId; label: string }> = [
  { id: "auto", label: "Auto (elige solo)" },
  { id: "image", label: "Imagen / Edición" },
  { id: "social_photo", label: "Foto Móvil (Avatar Redes · Identidad Fija)" },
  { id: "avatar_studio", label: "Estudio de Avatar (Sin Fondo · Poses · Ropa)" },
  { id: "cine_video", label: "Cine IA (Wan 2.2)" },
  { id: "series_tutorial", label: "Tutorial / Serie (Presentador 3D)" },
  { id: "chat_story", label: "Historia Chat (WhatsApp · Multi-voz)" },
  { id: "viral_challenge", label: "Reto Viral (Reels / Facebook)" },
];

interface ComposerProps {
  prompt: string;
  provider: BrainProvider;
  modelId: string;
  modality: ModalityId;
  autoMode: boolean;
  creativeFormat: CreativeFormatId;
  avatarStudioConfig?: AvatarStudioParams;
  avatarStudioEntities?: SeriesEntityRecord[];
  avatarStudioPresets?: AvatarStudioPresetsPayload | null;
  loraTrainingStatus?: LoraTrainingStatus | null;
  onAvatarStudioConfigChange?: (next: AvatarStudioParams) => void;
  onRefreshAvatarStudioEntities?: () => void;
  onStartLoraTraining?: (slug: string, checkpointName?: string, steps?: number) => void;
  onCancelLoraTraining?: () => void;
  onAssignEntityLora?: (slug: string, loraFilename: string, checkpointName?: string) => void;
  profileId: string;
  imageEngine: ImageEngineId;
  videoEngine: VideoEngineId;
  checkpointName: string;
  imageEngines: ImageEngineOption[];
  videoEngines: VideoEngineOption[];
  videoPresets: VideoPreset[];
  qualityPreset: QualityPresetId;
  detailerMode: DetailerMode;
  detailerCapabilities: DetailerCapabilities | null;
  lmstudioModels: LLMModelInfo[];
  ollamaModels: LLMModelInfo[];
  profiles: GenerationProfile[];
  attachedAsset: AssetRecord | null;
  maskAsset: AssetRecord | null;
  paramsOverride: GenerationParamsOverride;
  isUploading: boolean;
  isGenerating: boolean;
  onPromptChange: (val: string) => void;
  onProviderChange: (p: BrainProvider) => void;
  onModelChange: (m: string) => void;
  onModalityChange: (m: ModalityId) => void;
  onAutoModeChange: (auto: boolean) => void;
  onCreativeFormatChange: (fmt: CreativeFormatId) => void;
  onProfileChange: (p: string) => void;
  onImageEngineChange: (engine: ImageEngineId) => void;
  onVideoEngineChange: (engine: VideoEngineId) => void;
  onCheckpointChange: (ckpt: string) => void;
  onQualityPresetChange: (q: QualityPresetId) => void;
  onDetailerModeChange: (m: DetailerMode) => void;
  onParamsChange: (next: GenerationParamsOverride) => void;
  onFileSelected: (file: File) => void;
  onRemoveAttachment: () => void;
  onOpenMaskEditor: () => void;
  onClearMask: () => void;
  onSubmit: () => void;
}

export function Composer({
  prompt,
  provider,
  modelId,
  modality,
  autoMode,
  creativeFormat,
  avatarStudioConfig,
  avatarStudioEntities = [],
  avatarStudioPresets = null,
  loraTrainingStatus = null,
  onAvatarStudioConfigChange,
  onRefreshAvatarStudioEntities,
  onStartLoraTraining,
  onCancelLoraTraining,
  onAssignEntityLora,
  profileId,
  imageEngine,
  videoEngine,
  checkpointName,
  imageEngines,
  videoEngines,
  videoPresets,
  qualityPreset,
  detailerMode,
  detailerCapabilities,
  lmstudioModels,
  ollamaModels,
  profiles,
  attachedAsset,
  maskAsset,
  paramsOverride,
  isUploading,
  isGenerating,
  onPromptChange,
  onProviderChange,
  onModelChange,
  onModalityChange,
  onAutoModeChange,
  onCreativeFormatChange,
  onProfileChange,
  onImageEngineChange,
  onVideoEngineChange,
  onCheckpointChange,
  onQualityPresetChange,
  onDetailerModeChange,
  onParamsChange,
  onFileSelected,
  onRemoveAttachment,
  onOpenMaskEditor,
  onClearMask,
  onSubmit,
}: ComposerProps) {
  const fileInputRef = useRef<HTMLInputElement | null>(null);
  const [showAdvanced, setShowAdvanced] = useState(false);

  const modelsForProvider = provider === "lmstudio" ? lmstudioModels : ollamaModels;
  const selectedModelMeta = modelsForProvider.find((m) => m.id === modelId);
  const zImageOption = imageEngines.find((e) => e.id === "z_image_turbo");
  const zImageAvailable = Boolean(zImageOption?.available);
  const sdxlOption = imageEngines.find((e) => e.id === "sdxl_checkpoint");
  const sdxlCheckpoints = sdxlOption?.checkpoints ?? [];
  const sdxlAvailable = Boolean(sdxlOption?.available);
  const wan5bOption = videoEngines.find((e) => e.id === "wan22_ti2v_5b");
  const wan14bOption = videoEngines.find((e) => e.id === "wan22_a14b_cine");
  const videoAvailable = Boolean(wan5bOption?.available || wan14bOption?.available);
  const wan14bAvailable = Boolean(wan14bOption?.available);
  const isVideo = modality === "video";
  const isVideoContinuation = isVideo && attachedAsset?.asset_type === "video";
  const activeVideoPreset = videoPresets.find((p) => p.id === qualityPreset);
  const activeVideoFps = activeVideoPreset?.fps ?? (videoEngine === "wan22_a14b_cine" ? 16 : 24);
  const isAvatarStudio = autoMode && creativeFormat === "avatar_studio" && !isVideo;
  const avCfg: AvatarStudioParams = avatarStudioConfig ?? {
    avatar_slug: "",
    avatar_name: "",
    content_level: "leve",
    scene_es: "",
    pose_es: "",
    outfit_es: "",
    aspect_ratio: "4:5",
    create_new_reference: false,
  };
  const selectedAvatarEntity = avatarStudioEntities.find((e) => e.slug === avCfg.avatar_slug) ?? null;
  const loraBusy = Boolean(
    loraTrainingStatus &&
      (loraTrainingStatus.state === "preparing_dataset" ||
        loraTrainingStatus.state === "training" ||
        loraTrainingStatus.state === "saving"),
  );
  const explicitReady = Boolean(
    selectedAvatarEntity && !avCfg.create_new_reference && selectedAvatarEntity.lora_ready,
  );
  const avatarStudioReady =
    isAvatarStudio &&
    !loraBusy &&
    (avCfg.content_level === "explicito"
      ? explicitReady
      : prompt.trim().length > 0 ||
        Boolean(selectedAvatarEntity && !avCfg.create_new_reference) ||
        avCfg.avatar_name.trim().length >= 2);
  const canSubmit =
    (isAvatarStudio ? avatarStudioReady : prompt.trim().length > 0) &&
    !isGenerating &&
    !isUploading &&
    !loraBusy &&
    (autoMode ? true : modelId.length > 0 && (!isVideo || videoAvailable));

  return (
    <div className="border-t border-slate-800/80 bg-[#0d1017] px-4 py-3 sm:px-6">
      <div className="mx-auto max-w-4xl space-y-2.5">
        {/* Manual Brain + Modality + Engine Strip (hidden in autonomous Auto mode to prevent conflicts) */}
        {!autoMode && (
          <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {/* Brain Provider Segmented Switch */}
            <div className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]">
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => onProviderChange("lmstudio")}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition ${
                  provider === "lmstudio"
                    ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/35"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Brain className="h-3 w-3" />
                LM Studio
              </button>
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => onProviderChange("ollama")}
                className={`flex items-center gap-1 rounded-md px-2.5 py-1 font-medium transition ${
                  provider === "ollama"
                    ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/35"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Brain className="h-3 w-3" />
                Ollama
              </button>
            </div>

            {/* Model Selector */}
            <div className="flex items-center gap-1.5">
              <select
                aria-label="Seleccionar modelo LLM"
                disabled={isGenerating || modelsForProvider.length === 0}
                value={modelId}
                onChange={(e) => onModelChange(e.target.value)}
                className="max-w-[260px] truncate rounded-lg border border-slate-800 bg-[#090b10] px-2.5 py-1.5 text-[11px] text-slate-200 outline-none focus:border-amber-500/60 disabled:opacity-50"
              >
                {modelsForProvider.length === 0 ? (
                  <option value="">
                    {provider === "ollama"
                      ? "Sin modelos en Ollama (usa `ollama pull`)"
                      : "Sin modelos en LM Studio"}
                  </option>
                ) : (
                  modelsForProvider.map((m) => (
                    <option key={m.id} value={m.id}>
                      {m.id} {m.params ? `(${m.params})` : ""}
                    </option>
                  ))
                )}
              </select>

              {selectedModelMeta?.supports_vision && (
                <span
                  className="inline-flex items-center gap-1 rounded-md bg-emerald-500/10 px-2 py-1 text-[10px] font-medium text-emerald-300 ring-1 ring-emerald-500/30"
                  title="Modelo multimodal con visión: analiza imágenes adjuntas antes de editar"
                >
                  <Eye className="h-3 w-3" />
                  VLM
                </span>
              )}
            </div>
          </div>

          <div className="flex flex-wrap items-center gap-1.5">
            {/* Modality Segmented Switch: Imagen | Video */}
            <div
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
              title="Alternar entre estudio de Imagen (V1) y estudio de Video Wan 2.2 (V2)"
            >
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => onModalityChange("image")}
                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition ${
                  !isVideo
                    ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/35"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <ImageIcon className="h-3 w-3" />
                Imagen
              </button>
              <button
                type="button"
                disabled={isGenerating || !videoAvailable}
                onClick={() => onModalityChange("video")}
                title={
                  videoAvailable
                    ? "Wan 2.2 (Cine 14B LightX2V 4p y Compacto 5B en 8 GB VRAM)"
                    : `Modelos Wan 2.2 faltantes: ${(wan5bOption?.missing_files ?? []).join(", ")}`
                }
                className={`inline-flex items-center gap-1 rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                  isVideo
                    ? "bg-fuchsia-500/20 text-fuchsia-200 ring-1 ring-fuchsia-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Film className="h-3 w-3" />
                Video
              </button>
            </div>

            {isVideo ? (
              <div
                className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
                title="Motor de video Wan 2.2 en ComfyUI"
              >
                <Cpu className="mx-1.5 h-3 w-3 text-fuchsia-400/80" />
                <button
                  type="button"
                  disabled={isGenerating || !wan14bAvailable}
                  onClick={() => onVideoEngineChange("wan22_a14b_cine")}
                  title={
                    wan14bAvailable
                      ? wan14bOption?.description ?? "Wan 2.2 A14B MoE + LightX2V 4 pasos (16 fps)"
                      : `Wan 2.2 Cine 14B faltante: ${(wan14bOption?.missing_files ?? []).join(", ")}`
                  }
                  className={`rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                    videoEngine === "wan22_a14b_cine" && wan14bAvailable
                      ? "bg-fuchsia-500/20 text-fuchsia-200 ring-1 ring-fuchsia-500/40"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  Cine 14B (4p)
                </button>
                {wan5bOption?.available && (
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onVideoEngineChange("wan22_ti2v_5b")}
                    title={wan5bOption.description ?? "Wan 2.2 TI2V 5B compacto (24 fps)"}
                    className={`rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      videoEngine === "wan22_ti2v_5b" || !wan14bAvailable
                        ? "bg-fuchsia-500/20 text-fuchsia-200 ring-1 ring-fuchsia-500/40"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    5B Compacto
                  </button>
                )}
              </div>
            ) : (
              <>
                {/* Image Engine Compact Switch: Z-Image-Turbo | FLUX.1 Kontext | SDXL */}
                <div
                  className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
                  title="Motor de generación de imagen en ComfyUI"
                >
                  <Cpu className="mx-1.5 h-3 w-3 text-slate-500" />
                  <button
                    type="button"
                    disabled={isGenerating || !zImageAvailable}
                    onClick={() => onImageEngineChange("z_image_turbo")}
                    className={`rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      imageEngine === "z_image_turbo" && zImageAvailable
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                    title={
                      zImageAvailable
                        ? zImageOption?.description ?? "Z-Image-Turbo 6B (8 pasos · fotorrealismo y cuerpo completo superior)"
                        : "Z-Image-Turbo no instalado todavía"
                    }
                  >
                    Z-Image
                  </button>
                  <button
                    type="button"
                    disabled={isGenerating}
                    onClick={() => onImageEngineChange("flux_kontext")}
                    className={`rounded-md px-2 py-0.5 font-medium transition ${
                      imageEngine === "flux_kontext" || (imageEngine === "z_image_turbo" && !zImageAvailable)
                        ? "bg-amber-500/20 text-amber-300 ring-1 ring-amber-500/35"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                    title="FLUX.1 Kontext Dev Q4_K_M (T2I y edición guiada con ReferenceLatent)"
                  >
                    FLUX.1 Kontext
                  </button>
                  <button
                    type="button"
                    disabled={isGenerating || !sdxlAvailable}
                    onClick={() => onImageEngineChange("sdxl_checkpoint")}
                    className={`rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      imageEngine === "sdxl_checkpoint"
                        ? "bg-sky-500/20 text-sky-300 ring-1 ring-sky-500/35"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                    title={
                      sdxlAvailable
                        ? `SDXL con CFG y prompt negativo real (${checkpointName || sdxlCheckpoints[0]})`
                        : "No se detectaron checkpoints SDXL locales"
                    }
                  >
                    SDXL
                  </button>
                </div>

                {imageEngine === "sdxl_checkpoint" && sdxlCheckpoints.length > 1 && (
                  <select
                    aria-label="Seleccionar checkpoint SDXL"
                    disabled={isGenerating}
                    value={checkpointName}
                    onChange={(e) => onCheckpointChange(e.target.value)}
                    className="max-w-[200px] truncate rounded-lg border border-sky-500/40 bg-[#090b10] px-2 py-1 text-[11px] text-sky-200 outline-none"
                  >
                    {sdxlCheckpoints.map((ckpt) => (
                      <option key={ckpt} value={ckpt}>
                        {ckpt}
                      </option>
                    ))}
                  </select>
                )}
              </>
            )}

            {/* Speed / Quality Preset Selector (manual mode) */}
            <div
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
              title={isVideo ? "Calidad y duración de video Wan 2.2" : "Velocidad y calidad de muestreo"}
            >
              <Gauge className="mx-1.5 h-3 w-3 text-slate-500" />
              {QUALITY_OPTIONS.map((opt) => {
                const videoPresetMeta = videoPresets.find((vp) => vp.id === opt.id);
                const hint = isVideo ? (videoPresetMeta?.description ?? opt.hint) : opt.hint;
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={isGenerating}
                    title={hint}
                    onClick={() => onQualityPresetChange(opt.id)}
                    className={`rounded-md px-2 py-0.5 font-medium transition ${
                      qualityPreset === opt.id
                        ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/35"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>

            <button
              type="button"
              onClick={() => setShowAdvanced((v) => !v)}
              className={`inline-flex items-center gap-1.5 rounded-lg border px-2.5 py-1 text-[11px] transition ${
                showAdvanced
                  ? "border-amber-500/50 bg-amber-500/10 text-amber-200"
                  : "border-slate-800 bg-[#090b10] text-slate-400 hover:text-slate-200"
              }`}
            >
              <SlidersHorizontal className="h-3.5 w-3.5" />
              Parámetros
            </button>
          </div>
        </div>
        )}

        {/* Studio Mode Bar: Clean Auto vs Expandable Manual Controls */}
        <div className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex flex-wrap items-center gap-2">
            {/* Auto / Manual Segmented Switch */}
            <div
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
              title={
                isVideo
                  ? "Auto decide relación de aspecto, duración y movimiento automáticamente"
                  : "Auto oculta los ajustes manuales y decide perfil, encuadre y refinado de rostro/manos/pies según tu solicitud"
              }
            >
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => {
                  setShowAdvanced(false);
                  onAutoModeChange(true);
                }}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-0.5 font-medium transition ${
                  autoMode
                    ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <Sparkles className="h-3 w-3" />
                Auto
              </button>
              <button
                type="button"
                disabled={isGenerating}
                onClick={() => onAutoModeChange(false)}
                className={`inline-flex items-center gap-1 rounded-md px-2.5 py-0.5 font-medium transition ${
                  !autoMode
                    ? "bg-amber-500/20 text-amber-200 ring-1 ring-amber-500/40"
                    : "text-slate-400 hover:text-slate-200"
                }`}
              >
                <SlidersHorizontal className="h-3 w-3" />
                Manual
              </button>
            </div>

            {autoMode ? (
              isVideoContinuation || (isVideo && attachedAsset) ? (
                <div className="inline-flex items-center gap-1.5 rounded-full border border-emerald-500/20 bg-emerald-500/[0.06] px-2.5 py-0.5 text-[11px] text-slate-300">
                  <span className="h-1.5 w-1.5 rounded-full bg-emerald-400" />
                  <span>
                    {isVideoContinuation
                      ? `Continuación autónoma · último cuadro bloqueado · Wan 2.2 Cine 14B (${activeVideoFps} fps)`
                      : `Animación autónoma (I2V) · Wan 2.2 Cine 14B (${activeVideoFps} fps)`}
                  </span>
                </div>
              ) : (
                <div className="inline-flex flex-wrap items-center gap-1.5">
                  <div
                    className={`inline-flex items-center gap-1.5 rounded-lg border px-2 py-0.5 text-[11px] transition ${
                      creativeFormat === "chat_story"
                        ? "border-emerald-500/40 bg-emerald-500/10 text-emerald-200"
                        : creativeFormat === "social_photo"
                          ? "border-sky-500/45 bg-sky-500/10 text-sky-200"
                          : creativeFormat === "avatar_studio"
                            ? "border-rose-500/45 bg-rose-500/10 text-rose-200"
                            : creativeFormat === "viral_challenge"
                            ? "border-orange-500/45 bg-orange-500/10 text-orange-200"
                            : creativeFormat === "series_tutorial"
                              ? "border-amber-500/40 bg-amber-500/10 text-amber-200"
                              : creativeFormat === "cine_video"
                                ? "border-fuchsia-500/40 bg-fuchsia-500/10 text-fuchsia-200"
                                : "border-slate-800 bg-[#090b10] text-slate-300"
                    }`}
                    title="Elige un formato de estudio específico o déjalo en Auto para que el sistema decida por tu texto"
                  >
                    {creativeFormat === "chat_story" ? (
                      <MessageSquare className="h-3 w-3 text-emerald-400" />
                    ) : creativeFormat === "social_photo" ? (
                      <Camera className="h-3 w-3 text-sky-400" />
                    ) : creativeFormat === "avatar_studio" ? (
                      <UserRound className="h-3 w-3 text-rose-400" />
                    ) : creativeFormat === "viral_challenge" ? (
                      <Trophy className="h-3 w-3 text-orange-400" />
                    ) : (
                      <Layers className="h-3 w-3 text-slate-400" />
                    )}
                    <span className="text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                      Estilo:
                    </span>
                    <select
                      aria-label="Seleccionar formato o estilo creativo"
                      disabled={isGenerating}
                      value={creativeFormat}
                      onChange={(e) => onCreativeFormatChange(e.target.value as CreativeFormatId)}
                      className="cursor-pointer bg-transparent text-[11px] font-medium text-inherit outline-none disabled:opacity-50"
                    >
                      {CREATIVE_FORMAT_OPTIONS.map((opt) => (
                        <option
                          key={opt.id}
                          value={opt.id}
                          className="bg-[#0d1017] text-slate-100"
                        >
                          {opt.label}
                        </option>
                      ))}
                    </select>
                  </div>
                  {creativeFormat === "social_photo" && (
                    <span className="hidden rounded-full border border-sky-500/30 bg-sky-500/[0.08] px-2 py-0.5 text-[10px] text-sky-200 sm:inline">
                      4:5 / 9:16 · Cámara Móvil · Mismo Rostro en Biblia
                    </span>
                  )}
                  {creativeFormat === "avatar_studio" && (
                    <span className="hidden rounded-full border border-rose-500/35 bg-rose-500/[0.08] px-2 py-0.5 text-[10px] text-rose-200 sm:inline">
                      Avatar Ficticio Adulto · Sin Fondo · Identidad Fija
                    </span>
                  )}
                  {creativeFormat === "chat_story" && (
                    <span className="hidden rounded-full border border-emerald-500/25 bg-emerald-500/[0.08] px-2 py-0.5 text-[10px] text-emerald-300 sm:inline">
                      0 VRAM · 1–16 min · Elenco Biblia
                    </span>
                  )}
                  {creativeFormat === "viral_challenge" && (
                    <span className="hidden rounded-full border border-orange-500/30 bg-orange-500/[0.08] px-2 py-0.5 text-[10px] text-orange-200 sm:inline">
                      5..1 · Escenas IA 1080p · Copy Facebook
                    </span>
                  )}
                </div>
              )
            ) : isVideo ? (
              <div className="flex flex-wrap items-center gap-2">
                {isVideoContinuation ? (
                  <span className="rounded-full border border-fuchsia-500/35 bg-fuchsia-500/10 px-2.5 py-0.5 text-[11px] font-medium text-fuchsia-200">
                    Resolución fija:{" "}
                    {attachedAsset?.width && attachedAsset?.height
                      ? `${attachedAsset.width}×${attachedAsset.height} · 24 fps`
                      : "igual al clip"}
                  </span>
                ) : (
                  <div className="flex items-center gap-1">
                    <span className="text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
                      Formato:
                    </span>
                    {VIDEO_ASPECT_OPTIONS.map((opt) => {
                      const active = paramsOverride.aspect_ratio === opt.id;
                      return (
                        <button
                          key={opt.label}
                          type="button"
                          disabled={isGenerating}
                          onClick={() =>
                            onParamsChange({ ...paramsOverride, aspect_ratio: opt.id })
                          }
                          className={`rounded-full border px-2 py-0.5 text-[11px] font-medium transition ${
                            active
                              ? "border-fuchsia-400/60 bg-fuchsia-500/15 text-fuchsia-200"
                              : "border-slate-800 bg-[#090b10] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                          }`}
                        >
                          {opt.label}
                        </button>
                      );
                    })}
                  </div>
                )}
                <div className="flex items-center gap-1">
                  <span className="text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
                    Duración:
                  </span>
                  {VIDEO_DURATION_OPTIONS.map((opt) => {
                    const active =
                      paramsOverride.frames === opt.frames ||
                      (paramsOverride.frames === undefined &&
                        activeVideoPreset?.frames === opt.frames);
                    return (
                      <button
                        key={opt.frames}
                        type="button"
                        disabled={isGenerating}
                        onClick={() =>
                          onParamsChange({ ...paramsOverride, frames: opt.frames })
                        }
                        className={`rounded-full border px-2 py-0.5 text-[11px] font-medium transition ${
                          active
                            ? "border-fuchsia-400/60 bg-fuchsia-500/15 text-fuchsia-200"
                            : "border-slate-800 bg-[#090b10] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                        }`}
                      >
                        {opt.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            ) : (
              <div className="flex flex-wrap items-center gap-1.5">
                <span className="text-[10px] font-semibold tracking-wider text-slate-500 uppercase">
                  Perfil:
                </span>
                {profiles.map((prof) => {
                  const active = prof.id === profileId;
                  return (
                    <button
                      key={prof.id}
                      type="button"
                      disabled={isGenerating}
                      onClick={() => onProfileChange(prof.id)}
                      title={prof.description}
                      className={`rounded-full border px-2.5 py-0.5 text-[11px] font-medium transition ${
                        active
                          ? "border-amber-400/60 bg-amber-500/15 text-amber-200"
                          : "border-slate-800 bg-[#090b10] text-slate-400 hover:border-slate-700 hover:text-slate-200"
                      }`}
                    >
                      {prof.short_label}
                    </button>
                  );
                })}
              </div>
            )}
          </div>

          {!isVideo && !autoMode && detailerCapabilities?.available && (
            <div
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
              title="Control manual de FaceDetailer (Impact Pack + YOLO). Las guardas de pies/dedos siguen activas automáticamente si los mencionas."
            >
              <ScanFace className="mx-1.5 h-3 w-3 text-violet-400/80" />
              {DETAILER_OPTIONS.map((opt) => {
                const disabledOpt =
                  isGenerating || (opt.id === "face_hands" && !detailerCapabilities.hand_ready);
                return (
                  <button
                    key={opt.id}
                    type="button"
                    disabled={disabledOpt}
                    title={opt.hint}
                    onClick={() => onDetailerModeChange(opt.id)}
                    className={`rounded-md px-2 py-0.5 font-medium transition disabled:cursor-not-allowed disabled:opacity-40 ${
                      detailerMode === opt.id
                        ? "bg-violet-500/20 text-violet-200 ring-1 ring-violet-500/40"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    {opt.label}
                  </button>
                );
              })}
            </div>
          )}

          {autoMode && (
            <div
              className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]"
              title="Velocidad y calidad de muestreo"
            >
              <Gauge className="mx-1.5 h-3 w-3 text-slate-500" />
              {QUALITY_OPTIONS.map((opt) => (
                <button
                  key={opt.id}
                  type="button"
                  disabled={isGenerating}
                  title={opt.hint}
                  onClick={() => onQualityPresetChange(opt.id)}
                  className={`rounded-md px-2 py-0.5 font-medium transition ${
                    qualityPreset === opt.id
                      ? "bg-emerald-500/20 text-emerald-300 ring-1 ring-emerald-500/35"
                      : "text-slate-400 hover:text-slate-200"
                  }`}
                >
                  {opt.label}
                </button>
              ))}
            </div>
          )}
        </div>

        {/* Optional Collapsible Parameter Overrides (Manual mode only) */}
        {!autoMode && showAdvanced && (
          <div className="grid grid-cols-1 gap-3 rounded-xl border border-slate-800 bg-[#090b10] p-3 text-xs sm:grid-cols-4">
            {!isVideo && (
              <div className="sm:col-span-2">
                <label className="block text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                  Resolución (T2I)
                </label>
                <div className="mt-1.5 flex flex-wrap gap-1.5">
                  {ASPECT_PRESETS.map((preset) => {
                    const selected =
                      paramsOverride.width === preset.width &&
                      paramsOverride.height === preset.height;
                    return (
                      <button
                        key={preset.label}
                        type="button"
                        onClick={() =>
                          onParamsChange({
                            ...paramsOverride,
                            width: preset.width,
                            height: preset.height,
                          })
                        }
                        className={`rounded-md border px-2 py-1 text-[11px] transition ${
                          selected
                            ? "border-amber-500/60 bg-amber-500/15 text-amber-200"
                            : "border-slate-800 bg-[#10141d] text-slate-400 hover:text-slate-200"
                        }`}
                      >
                        {preset.label}
                      </button>
                    );
                  })}
                </div>
              </div>
            )}

            <div>
              <label className="block text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                Pasos · Guía (opcional)
              </label>
              <div className="mt-1.5 flex items-center gap-2">
                <input
                  type="number"
                  min={4}
                  max={40}
                  placeholder={
                    isVideo
                      ? String(activeVideoPreset?.steps ?? 16)
                      : imageEngine === "sdxl_checkpoint"
                        ? qualityPreset === "fast"
                          ? "20"
                          : qualityPreset === "balanced"
                            ? "26"
                            : "30"
                        : qualityPreset === "fast"
                          ? "14"
                          : qualityPreset === "balanced"
                            ? "20"
                            : "26"
                  }
                  value={paramsOverride.steps ?? ""}
                  onChange={(e) =>
                    onParamsChange({
                      ...paramsOverride,
                      steps: e.target.value ? Number(e.target.value) : undefined,
                    })
                  }
                  className="w-16 rounded border border-slate-800 bg-[#10141d] px-2 py-1 font-mono text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-amber-500/60"
                />
                <input
                  type="number"
                  step={0.1}
                  min={1}
                  max={12}
                  placeholder={
                    isVideo
                      ? "5.0"
                      : imageEngine === "sdxl_checkpoint"
                        ? "5.5"
                        : attachedAsset
                          ? "2.5"
                          : "3.3"
                  }
                  value={paramsOverride.guidance ?? ""}
                  onChange={(e) =>
                    onParamsChange({
                      ...paramsOverride,
                      guidance: e.target.value ? Number(e.target.value) : undefined,
                    })
                  }
                  className="w-16 rounded border border-slate-800 bg-[#10141d] px-2 py-1 font-mono text-xs text-slate-200 placeholder-slate-500 outline-none focus:border-amber-500/60"
                />
              </div>
            </div>

            <div>
              <label className="block text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                Semilla (opcional)
              </label>
              <div className="mt-1.5 flex items-center gap-1">
                <input
                  type="number"
                  placeholder="Aleatoria"
                  value={paramsOverride.seed ?? ""}
                  onChange={(e) =>
                    onParamsChange({
                      ...paramsOverride,
                      seed: e.target.value ? Number(e.target.value) : undefined,
                    })
                  }
                  className="w-full rounded border border-slate-800 bg-[#10141d] px-2 py-1 font-mono text-xs text-slate-200 placeholder-slate-600 outline-none focus:border-amber-500/60"
                />
                {paramsOverride.seed !== undefined && (
                  <button
                    type="button"
                    onClick={() => onParamsChange({ ...paramsOverride, seed: undefined })}
                    className="rounded p-1 text-slate-500 hover:text-slate-200"
                    title="Volver a semilla aleatoria"
                  >
                    <X className="h-3.5 w-3.5" />
                  </button>
                )}
              </div>
            </div>
          </div>
        )}

        {/* Attached Reference Image Preview Chip */}
        {attachedAsset && (
          <div className="space-y-1.5">
            <div
              className={`flex items-center justify-between rounded-xl border px-3 py-2 ${
                isVideo
                  ? "border-fuchsia-500/35 bg-fuchsia-500/[0.07]"
                  : "border-amber-500/35 bg-amber-500/[0.07]"
              }`}
            >
              <div className="flex items-center gap-3">
                {isVideoContinuation ? (
                  <video
                    src={attachedAsset.url}
                    muted
                    playsInline
                    preload="metadata"
                    className="h-11 w-16 rounded-lg bg-black object-cover ring-1 ring-fuchsia-500/40"
                  />
                ) : (
                  <img
                    src={attachedAsset.url}
                    alt="Referencia adjunta"
                    className={`h-11 w-11 rounded-lg object-cover ring-1 ${
                      isVideo ? "ring-fuchsia-500/40" : "ring-amber-500/40"
                    }`}
                  />
                )}
                <div className="text-xs">
                  <div className="flex flex-wrap items-center gap-1.5">
                    <span
                      className={`font-semibold ${
                        isVideo ? "text-fuchsia-200" : "text-amber-200"
                      }`}
                    >
                      {isVideoContinuation
                        ? "Continuar escena (desde último cuadro)"
                        : isVideo
                          ? "Imagen-a-Video (I2V · Frame inicial bloqueado)"
                          : maskAsset
                            ? "Inpainting Local (Máscara activa)"
                            : "Modo Edición / Transformación"}
                    </span>
                    <span
                      className={`rounded px-1.5 py-0.5 text-[10px] ${
                        isVideo
                          ? "bg-fuchsia-500/20 text-fuchsia-200"
                          : maskAsset
                            ? "bg-rose-500/20 text-rose-200"
                            : "bg-amber-500/20 text-amber-300"
                      }`}
                    >
                      {isVideoContinuation
                        ? attachedAsset.width && attachedAsset.height
                          ? `Misma resolución (${attachedAsset.width}×${attachedAsset.height} · ${activeVideoFps} fps)`
                          : `Wan 2.2 Continuación · ${activeVideoFps} fps`
                        : isVideo
                          ? videoEngine === "wan22_a14b_cine" && wan14bAvailable
                            ? `Wan 2.2 Cine 14B · ${activeVideoFps} fps`
                            : `Wan 2.2 TI2V 5B · ${activeVideoFps} fps`
                          : maskAsset
                            ? "DifferentialDiffusion · Fondo 100% bloqueado"
                            : imageEngine === "sdxl_checkpoint"
                              ? "SDXL Img2Img"
                              : imageEngine === "z_image_turbo"
                                ? "ReferenceLatent (FLUX auto)"
                                : "ReferenceLatent"}
                    </span>
                  </div>
                  <p className="mt-0.5 text-[11px] text-slate-400">
                    {attachedAsset.original_filename ?? (isVideoContinuation ? "clip.mp4" : "imagen.png")}
                    {attachedAsset.width && attachedAsset.height
                      ? ` · ${attachedAsset.width}×${attachedAsset.height} px`
                      : ""}
                  </p>
                </div>
              </div>
              <div className="flex items-center gap-1.5">
                {!isVideo && (
                  <>
                    <button
                      type="button"
                      disabled={isGenerating || isUploading}
                      onClick={onOpenMaskEditor}
                      className={`inline-flex items-center gap-1 rounded-lg border px-2.5 py-1 text-[11px] font-medium transition ${
                        maskAsset
                          ? "border-rose-400/50 bg-rose-500/20 text-rose-200 hover:bg-rose-500/30"
                          : "border-amber-400/40 bg-amber-500/10 text-amber-200 hover:bg-amber-500/20"
                      }`}
                      title="Pinta con pincel solo la zona a editar (pies, manos, ropa) manteniendo rostro y fondo intactos"
                    >
                      <Brush className="h-3 w-3" />
                      {maskAsset ? "Editar máscara" : "Pintar máscara"}
                    </button>
                    {maskAsset && (
                      <button
                        type="button"
                        disabled={isGenerating}
                        onClick={onClearMask}
                        className="rounded-lg border border-slate-700 bg-slate-800/70 px-2 py-1 text-[11px] text-slate-300 hover:bg-slate-800"
                        title="Quitar máscara local"
                      >
                        Quitar
                      </button>
                    )}
                  </>
                )}
                <button
                  type="button"
                  onClick={onRemoveAttachment}
                  className="rounded-lg p-1.5 text-slate-400 hover:bg-slate-800 hover:text-slate-100"
                  title={isVideoContinuation ? "Quitar clip adjunto" : "Quitar imagen adjunta"}
                >
                  <X className="h-4 w-4" />
                </button>
              </div>
            </div>

            {selectedModelMeta && !selectedModelMeta.supports_vision && (
              <div className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-3 py-1.5 text-[11px] text-amber-200">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                <span>
                  <strong>{selectedModelMeta.id}</strong> no tiene visión:{" "}
                  {isVideoContinuation
                    ? "usará el último cuadro del clip, la memoria de escena y tu descripción para continuar la acción sin cortes."
                    : isVideo
                      ? "usará memoria de escena del estudio y tu descripción de movimiento para animar la imagen."
                      : "aplicará edición conservadora guiada solo por tu texto. Para analizar visualmente defectos/ropa de la foto, selecciona un modelo VLM con visión (ej. qwen3-vl:8b-instruct en Ollama)."}
                </span>
              </div>
            )}
          </div>
        )}

        {/* Estudio de Avatar Control Panel (only visible when Estilo: Estudio de Avatar is selected) */}
        {isAvatarStudio && onAvatarStudioConfigChange && (
          <div className="space-y-2 rounded-xl border border-rose-500/30 bg-[#0b0e16] p-3 text-[11px]">
            <div className="flex flex-wrap items-center justify-between gap-2">
              <div className="flex flex-wrap items-center gap-2">
                {selectedAvatarEntity?.image_url && !avCfg.create_new_reference && (
                  <img
                    src={selectedAvatarEntity.image_url}
                    alt={selectedAvatarEntity.name}
                    className="h-8 w-8 rounded-lg border border-rose-500/40 object-cover"
                  />
                )}
                <div className="flex items-center gap-1.5">
                  <span className="text-[10px] font-semibold tracking-wider text-rose-300 uppercase">
                    Avatar:
                  </span>
                  <select
                    aria-label="Seleccionar avatar guardado o crear nuevo"
                    disabled={isGenerating}
                    value={avCfg.create_new_reference ? "__new__" : avCfg.avatar_slug}
                    onChange={(e) => {
                      const v = e.target.value;
                      if (v === "__new__" || v === "") {
                        onAvatarStudioConfigChange({
                          ...avCfg,
                          avatar_slug: "",
                          create_new_reference: true,
                        });
                      } else {
                        onAvatarStudioConfigChange({
                          ...avCfg,
                          avatar_slug: v,
                          create_new_reference: false,
                        });
                      }
                    }}
                    className="max-w-[210px] truncate rounded-lg border border-slate-700 bg-[#090b10] px-2 py-1 text-[11px] text-slate-100 outline-none focus:border-rose-500/60"
                  >
                    <option value="__new__">+ Nuevo avatar sin fondo</option>
                    {avatarStudioEntities
                      .filter((ent) => ent.image_url)
                      .map((ent) => (
                        <option key={ent.slug} value={ent.slug}>
                          {ent.name}
                          {ent.lora_ready ? " · LoRA" : ent.has_cutout ? " (sin fondo)" : ""}
                        </option>
                      ))}
                  </select>
                  {onRefreshAvatarStudioEntities && (
                    <button
                      type="button"
                      onClick={onRefreshAvatarStudioEntities}
                      className="rounded-md border border-slate-800 px-1.5 py-1 text-[10px] text-slate-400 hover:border-slate-600 hover:text-slate-200"
                      title="Actualizar lista de avatares guardados"
                    >
                      ↻
                    </button>
                  )}
                </div>

                {(avCfg.create_new_reference || !avCfg.avatar_slug) && (
                  <input
                    type="text"
                    disabled={isGenerating}
                    value={avCfg.avatar_name}
                    onChange={(e) =>
                      onAvatarStudioConfigChange({
                        ...avCfg,
                        avatar_name: e.target.value,
                        create_new_reference: true,
                      })
                    }
                    placeholder="Nombre del avatar (ej. Camila Vega)"
                    className="w-48 rounded-lg border border-slate-700 bg-[#090b10] px-2 py-1 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-rose-500/60"
                  />
                )}

                {selectedAvatarEntity?.cutout_url && !avCfg.create_new_reference && (
                  <a
                    href={selectedAvatarEntity.cutout_url}
                    download
                    className="rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-0.5 text-[10px] font-medium text-emerald-300 hover:bg-emerald-500/20"
                    title="Descargar recorte PNG transparente sin fondo"
                  >
                    PNG sin fondo
                  </a>
                )}
              </div>

              <div className="flex flex-wrap items-center gap-2">
                {/* Content Level */}
                <div className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5">
                  {(
                    [
                      { id: "leve", label: "Leve" },
                      { id: "sugerente", label: "Sugerente" },
                      { id: "explicito", label: "Explícito" },
                    ] as Array<{ id: AvatarContentLevel; label: string }>
                  ).map((lvl) => (
                    <button
                      key={lvl.id}
                      type="button"
                      disabled={isGenerating}
                      onClick={() =>
                        onAvatarStudioConfigChange({ ...avCfg, content_level: lvl.id })
                      }
                      className={`rounded-md px-2 py-0.5 text-[10px] font-medium transition ${
                        avCfg.content_level === lvl.id
                          ? lvl.id === "explicito"
                            ? "bg-fuchsia-500/25 text-fuchsia-200 ring-1 ring-fuchsia-500/45"
                            : "bg-rose-500/25 text-rose-200 ring-1 ring-rose-500/45"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {lvl.label}
                    </button>
                  ))}
                </div>

                {/* Aspect Ratio */}
                <div className="inline-flex items-center rounded-lg border border-slate-800 bg-[#090b10] p-0.5">
                  {(["4:5", "9:16", "1:1", "16:9"] as AvatarAspectRatio[]).map((ar) => (
                    <button
                      key={ar}
                      type="button"
                      disabled={isGenerating}
                      onClick={() => onAvatarStudioConfigChange({ ...avCfg, aspect_ratio: ar })}
                      className={`rounded-md px-1.5 py-0.5 text-[10px] font-medium transition ${
                        avCfg.aspect_ratio === ar
                          ? "bg-slate-700 text-slate-100"
                          : "text-slate-400 hover:text-slate-200"
                      }`}
                    >
                      {ar}
                    </button>
                  ))}
                </div>
              </div>
            </div>

            {/* Phase B2 Live LoRA Training Bar */}
            {loraBusy && loraTrainingStatus && (
              <div className="space-y-1.5 rounded-lg border border-fuchsia-500/40 bg-fuchsia-500/10 px-2.5 py-2 text-[11px] text-fuchsia-100">
                <div className="flex items-center justify-between gap-2">
                  <span className="font-medium">
                    Entrenando LoRA ({loraTrainingStatus.avatar_name}): {loraTrainingStatus.message}
                  </span>
                  {onCancelLoraTraining && (
                    <button
                      type="button"
                      onClick={onCancelLoraTraining}
                      className="rounded-md border border-rose-400/50 bg-rose-500/20 px-2 py-0.5 text-[10px] font-medium text-rose-200 hover:bg-rose-500/30"
                    >
                      Cancelar
                    </button>
                  )}
                </div>
                <div className="h-1.5 w-full overflow-hidden rounded-full bg-slate-900">
                  <div
                    className="h-full bg-fuchsia-400 transition-all duration-300"
                    style={{
                      width: `${
                        loraTrainingStatus.state === "preparing_dataset"
                          ? Math.max(
                              6,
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
              </div>
            )}

            {/* Phase B2 Character LoRA & SDXL Checkpoint Strip (shown on Explicit OR when an existing avatar is selected) */}
            {selectedAvatarEntity && !avCfg.create_new_reference && !loraBusy && (
              <div className="flex flex-wrap items-center justify-between gap-2 rounded-lg border border-slate-800/90 bg-[#080a10] px-2.5 py-1.5 text-[10px]">
                <div className="flex flex-wrap items-center gap-2">
                  {selectedAvatarEntity.lora_ready ? (
                    <span className="inline-flex items-center gap-1 rounded-full border border-emerald-500/40 bg-emerald-500/10 px-2 py-0.5 font-medium text-emerald-300">
                      LoRA listo · {selectedAvatarEntity.lora_filename}
                    </span>
                  ) : (
                    <span className="text-slate-400">
                      Sin LoRA propio{avCfg.content_level === "explicito" ? " (obligatorio para Explícito)" : " (opcional para poses libres)"}
                    </span>
                  )}

                  {(avatarStudioPresets?.sdxl_checkpoints?.length ?? 0) > 0 && (
                    <select
                      aria-label="Checkpoint SDXL para LoRA y nivel Explícito"
                      disabled={isGenerating}
                      value={
                        avCfg.sdxl_checkpoint ||
                        avatarStudioPresets?.default_sdxl_checkpoint ||
                        selectedAvatarEntity.lora_checkpoint ||
                        ""
                      }
                      onChange={(e) =>
                        onAvatarStudioConfigChange({ ...avCfg, sdxl_checkpoint: e.target.value })
                      }
                      className="max-w-[200px] truncate rounded-md border border-slate-700 bg-[#0d1017] px-1.5 py-0.5 text-[10px] text-slate-200 outline-none"
                      title="Checkpoint SDXL local (agrega tus checkpoints adultos en modelos_activos/checkpoints/)"
                    >
                      {(avatarStudioPresets?.sdxl_checkpoints ?? []).map((ck) => (
                        <option key={ck} value={ck}>
                          SDXL: {ck}
                        </option>
                      ))}
                    </select>
                  )}

                  {selectedAvatarEntity.lora_ready && avCfg.content_level === "explicito" && (
                    <select
                      aria-label="Fuerza del LoRA del avatar"
                      disabled={isGenerating}
                      value={String(avCfg.lora_strength ?? selectedAvatarEntity.lora_strength ?? 0.85)}
                      onChange={(e) =>
                        onAvatarStudioConfigChange({
                          ...avCfg,
                          lora_strength: Number(e.target.value),
                        })
                      }
                      className="rounded-md border border-slate-700 bg-[#0d1017] px-1.5 py-0.5 text-[10px] text-slate-200 outline-none"
                      title="Fuerza de identidad del LoRA (0.85 recomendado)"
                    >
                      <option value="0.75">Fuerza 0.75</option>
                      <option value="0.85">Fuerza 0.85</option>
                      <option value="1">Fuerza 1.0</option>
                    </select>
                  )}
                </div>

                <div className="flex flex-wrap items-center gap-1.5">
                  {onAssignEntityLora && (avatarStudioPresets?.local_loras?.length ?? 0) > 0 && (
                    <select
                      aria-label="Vincular archivo LoRA local"
                      disabled={isGenerating}
                      value={selectedAvatarEntity.lora_filename || ""}
                      onChange={(e) =>
                        onAssignEntityLora(
                          selectedAvatarEntity.slug,
                          e.target.value,
                          avCfg.sdxl_checkpoint || avatarStudioPresets?.default_sdxl_checkpoint,
                        )
                      }
                      className="max-w-[165px] truncate rounded-md border border-slate-700 bg-[#0d1017] px-1.5 py-0.5 text-[10px] text-slate-300 outline-none"
                      title="Vincular un .safetensors ya existente en modelos_activos/loras/"
                    >
                      <option value="">Vincular LoRA local...</option>
                      {(avatarStudioPresets?.local_loras ?? []).map((lf) => (
                        <option key={lf.filename} value={lf.filename}>
                          {lf.filename} ({lf.size_mb} MB)
                        </option>
                      ))}
                    </select>
                  )}

                  {onStartLoraTraining && (
                    <button
                      type="button"
                      disabled={isGenerating}
                      onClick={() =>
                        onStartLoraTraining(
                          selectedAvatarEntity.slug,
                          avCfg.sdxl_checkpoint ||
                            avatarStudioPresets?.default_sdxl_checkpoint ||
                            selectedAvatarEntity.lora_checkpoint,
                          280,
                        )
                      }
                      className="rounded-md border border-fuchsia-500/45 bg-fuchsia-500/15 px-2 py-0.5 text-[10px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/25 disabled:opacity-40"
                      title="Genera 12 ángulos del avatar y entrena su LoRA SDXL local en 8 GB VRAM (~25-35 min)"
                    >
                      {selectedAvatarEntity.lora_ready ? "Re-entrenar LoRA" : "Entrenar LoRA (12 ángulos)"}
                    </button>
                  )}
                </div>
              </div>
            )}

            {avCfg.content_level === "explicito" && (!selectedAvatarEntity || avCfg.create_new_reference) && (
              <div className="flex items-center gap-2 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] text-amber-200">
                <AlertTriangle className="h-3.5 w-3.5 shrink-0 text-amber-400" />
                <span>
                  Primero crea tu avatar ficticio en nivel <strong>Leve</strong> sin fondo, selecciónalo arriba y pulsa <strong>Entrenar LoRA</strong> para desbloquear el nivel <strong>Explícito</strong> con identidad fija.
                </span>
              </div>
            )}

            <div className="grid grid-cols-1 gap-2 sm:grid-cols-3">
                <div>
                  <input
                    type="text"
                    list="kronos-avatar-scenarios"
                    disabled={isGenerating || (avCfg.create_new_reference || !avCfg.avatar_slug)}
                    value={avCfg.scene_es}
                    onChange={(e) =>
                      onAvatarStudioConfigChange({ ...avCfg, scene_es: e.target.value })
                    }
                    placeholder={
                      avCfg.create_new_reference || !avCfg.avatar_slug
                        ? "Escenario: fondo neutro (sin fondo)"
                        : "Escenario / lugar (ej. Playa atardecer)"
                    }
                    className="w-full rounded-lg border border-slate-800 bg-[#090b10] px-2.5 py-1 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-rose-500/50 disabled:opacity-45"
                  />
                  <datalist id="kronos-avatar-scenarios">
                    {(avatarStudioPresets?.scenarios ?? []).map((s) => (
                      <option key={s} value={s} />
                    ))}
                  </datalist>
                </div>
                <div>
                  <input
                    type="text"
                    list="kronos-avatar-poses"
                    disabled={isGenerating}
                    value={avCfg.pose_es}
                    onChange={(e) =>
                      onAvatarStudioConfigChange({ ...avCfg, pose_es: e.target.value })
                    }
                    placeholder="Pose (ej. De pie relajada, Sentada...)"
                    className="w-full rounded-lg border border-slate-800 bg-[#090b10] px-2.5 py-1 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-rose-500/50"
                  />
                  <datalist id="kronos-avatar-poses">
                    {(avatarStudioPresets?.poses ?? []).map((p) => (
                      <option key={p} value={p} />
                    ))}
                  </datalist>
                </div>
                <div>
                  <input
                    type="text"
                    list="kronos-avatar-outfits"
                    disabled={isGenerating}
                    value={avCfg.outfit_es}
                    onChange={(e) =>
                      onAvatarStudioConfigChange({ ...avCfg, outfit_es: e.target.value })
                    }
                    placeholder={
                      avCfg.content_level === "explicito"
                        ? "Vestimenta / sin ropa (opcional)"
                        : "Vestimenta / ropa (ej. Vestido satinado...)"
                    }
                    className="w-full rounded-lg border border-slate-800 bg-[#090b10] px-2.5 py-1 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-rose-500/50"
                  />
                  <datalist id="kronos-avatar-outfits">
                    {(avCfg.content_level === "sugerente"
                      ? (avatarStudioPresets?.outfits_sugerente ?? [])
                      : (avatarStudioPresets?.outfits_leve ?? [])
                    ).map((o) => (
                      <option key={o} value={o} />
                    ))}
                  </datalist>
                </div>
              </div>
          </div>
        )}

        {/* Prompt Input Box */}
        <div className="flex items-end gap-2 rounded-2xl border border-slate-700/80 bg-[#090b10] p-2 transition focus-within:border-amber-500/60">
          <input
            ref={fileInputRef}
            type="file"
            accept="image/png,image/jpeg,image/webp"
            className="hidden"
            onChange={(e) => {
              const file = e.target.files?.[0];
              if (file) onFileSelected(file);
              e.target.value = "";
            }}
          />

          <button
            type="button"
            disabled={isGenerating || isUploading}
            onClick={() => fileInputRef.current?.click()}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-xl border border-slate-800 bg-[#10141d] text-slate-300 transition hover:border-amber-500/50 hover:text-amber-300 disabled:opacity-40"
            title="Adjuntar imagen para corregir o transformar"
          >
            {isUploading ? (
              <Upload className="h-4 w-4 animate-bounce text-amber-300" />
            ) : (
              <Paperclip className="h-4 w-4" />
            )}
          </button>

          <textarea
            rows={2}
            value={prompt}
            disabled={isGenerating}
            onChange={(e) => onPromptChange(e.target.value)}
            onPaste={(e) => {
              const file = Array.from(e.clipboardData.files).find((f) =>
                f.type.startsWith("image/"),
              );
              if (file) {
                e.preventDefault();
                onFileSelected(file);
              }
            }}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey) {
                e.preventDefault();
                if (canSubmit) onSubmit();
              }
            }}
            placeholder={
              isVideo
                ? isVideoContinuation
                  ? "Describe cómo continúa la acción desde el último cuadro del clip... (Enter para continuar)"
                  : attachedAsset
                    ? "Describe el movimiento y la cámara para animar esta imagen... (Enter para animar)"
                    : "Describe tu video desde cero... (Enter para generar)"
                : attachedAsset
                  ? "Describe qué corregir, editar, transformar o animar en esta imagen... (Enter para ejecutar)"
                  : autoMode && creativeFormat === "chat_story"
                    ? "Ej: Historia de terror en grupo de WhatsApp de 10 minutos sobre una puerta oculta en la casa... (Enter para generar)"
                    : autoMode && creativeFormat === "viral_challenge"
                      ? "Ej: Reto de 3 niveles (misterio detective, 3 puertas y mito o verdad) para Facebook Reels... (Enter para generar)"
                      : autoMode && creativeFormat === "avatar_studio"
                        ? avCfg.create_new_reference || !avCfg.avatar_slug
                          ? "Describe los rasgos del nuevo avatar ficticio adulto (edad 24-30, cabello, rostro, estilo) para crearlo sin fondo..."
                          : "Detalles opcionales de luz, expresión o cámara (o pulsa Generar usando los controles de arriba)..."
                        : autoMode && creativeFormat === "series_tutorial"
                        ? "Ej: Explica cómo funciona un tema con presentador 3D y portada... (Enter para generar)"
                        : autoMode
                          ? "Escribe qué quieres crear (imagen, video, tutorial, historia WhatsApp o reto viral) o adjunta una foto... (Enter para generar)"
                        : "Describe la imagen a crear o arrastra/pega una foto para editar... (Enter para generar)"
            }
            className="max-h-36 min-h-[42px] flex-1 resize-none bg-transparent px-1.5 py-2 text-sm text-slate-100 placeholder-slate-500 outline-none"
          />

          <button
            type="button"
            disabled={!canSubmit}
            onClick={onSubmit}
            className={`flex h-10 items-center gap-1.5 rounded-xl px-4 text-xs font-semibold text-slate-950 transition disabled:cursor-not-allowed disabled:bg-slate-800 disabled:text-slate-500 ${
              isVideo ? "bg-fuchsia-400 hover:bg-fuchsia-300" : "bg-amber-500 hover:bg-amber-400"
            }`}
          >
            {isVideo ? <Film className="h-3.5 w-3.5" /> : <Send className="h-3.5 w-3.5" />}
            {isVideo
              ? isVideoContinuation
                ? "Continuar"
                : attachedAsset
                  ? "Animar"
                  : "Generar video"
              : attachedAsset
                ? "Editar"
                : "Generar"}
          </button>
        </div>
      </div>
    </div>
  );
}
