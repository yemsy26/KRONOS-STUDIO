import {
  Check,
  ChevronDown,
  ChevronUp,
  Clock,
  Copy,
  Download,
  FastForward,
  Film,
  FolderOpen,
  ImagePlus,
  Layers,
  Maximize2,
  Pencil,
  RotateCcw,
  Sparkles,
  Trash2,
  UserPlus,
  Wand2,
  X,
} from "lucide-react";
import { useEffect, useRef, useState } from "react";
import { formatDuration } from "../api";
import type {
  AssetRecord,
  GenerationProfile,
  GenerationRecord,
  MessageRecord,
  PipelineProgressEvent,
  ShowrunnerContractPayload,
} from "../types";
import { BeforeAfterCompare } from "./BeforeAfterCompare";
import { ExportOptions } from "./ExportOptions";
import { LiveProgressCard } from "./LiveProgressCard";

const STAGE_LABELS: Record<string, string> = {
  vram_prepare: "Preparar VRAM",
  keyframe_plan: "Plan Fotograma",
  keyframe_execute: "Fotograma Clave",
  llm_plan: "Cerebro LLM/VLM",
  vram_release_llm: "Descarga LLM",
  comfy_boot: "ComfyUI Boot",
  comfy_execute: "Render GPU",
  post_cleanup: "Limpieza GPU",
  series_plan: "Guion Episodio",
  chat_story_plan: "Guion Chat",
  chat_avatars: "Avatares Chat",
  chat_story_render: "Render WhatsApp",
  challenge_plan: "Guion Reto Viral",
  challenge_visuals: "Escenas Reto IA",
  challenge_render: "Montaje 5..1 1080p",
  audio_tts: "Voz F5-TTS",
  series_visuals: "Escenarios IA",
  audio_lipsync: "Presentador Lip-Sync",
  series_compose: "Montaje 1080p",
  audio_music: "Música Instrumental",
  audio_mix: "Mezcla -14 LUFS",
  series_subtitles: "Subtítulos Karaoke",
  export: "Exportación local",
};

const QUICK_STARTERS: Array<{
  title: string;
  profileId: string;
  prompt: string;
}> = [
  {
    title: "Retrato editorial 85mm",
    profileId: "realism",
    prompt:
      "Retrato fotográfico editorial de un relojero en su taller iluminado por ventana lateral al atardecer, lente 85mm, textura natural de piel y metales.",
  },
  {
    title: "Escena anime cinematográfica",
    profileId: "anime",
    prompt:
      "Estación de tren japonesa bajo lluvia suave al anochecer con reflejos cálidos en el asfalto y un viajero con paraguas transparente, estilo anime moderno de alto presupuesto.",
  },
  {
    title: "Producto comercial de estudio",
    profileId: "objects_apparel",
    prompt:
      "Fotografía comercial de estudio de unos auriculares inalámbricos negros mate con acentos de latón cepillado sobre piedra volcánica oscura, iluminación suave controlada.",
  },
  {
    title: "Transformación / Edición con foto",
    profileId: "real_to_anime",
    prompt:
      "Adjunta o arrastra una imagen aquí y pídeme: pasar de real a anime, anime a real, cambiar ropa/objetos o corregir defectos conservando la identidad.",
  },
];

interface MessageThreadProps {
  messages: MessageRecord[];
  profiles: GenerationProfile[];
  videoAvailable: boolean;
  isGenerating: boolean;
  liveStartedAtMs: number | null;
  liveEvents: PipelineProgressEvent[];
  isCancelling: boolean;
  onCancelGeneration: () => void;
  onResendPrompt: (promptText: string, inputAsset?: AssetRecord | null) => void;
  onLoadPromptToComposer: (promptText: string, inputAsset?: AssetRecord | null) => void;
  onUseOutputAsReference: (asset: AssetRecord) => void;
  onSaveOutputAsAvatar: (asset: AssetRecord, name: string) => Promise<void>;
  onAnimateOutputImage: (asset: AssetRecord) => void;
  onContinueVideoScene: (asset: AssetRecord) => void;
  onStitchVideoScene: (asset: AssetRecord) => void;
  onOpenAssetFolder: (asset: AssetRecord) => Promise<void>;
  onDeleteAsset: (asset: AssetRecord) => Promise<void>;
  onReuseSeed: (seed: number) => void;
  onPickStarter: (prompt: string, profileId: string) => void;
}

export function MessageThread({
  messages,
  profiles,
  videoAvailable,
  isGenerating,
  liveStartedAtMs,
  liveEvents,
  isCancelling,
  onCancelGeneration,
  onResendPrompt,
  onLoadPromptToComposer,
  onUseOutputAsReference,
  onSaveOutputAsAvatar,
  onAnimateOutputImage,
  onContinueVideoScene,
  onStitchVideoScene,
  onOpenAssetFolder,
  onDeleteAsset,
  onReuseSeed,
  onPickStarter,
}: MessageThreadProps) {
  const bottomRef = useRef<HTMLDivElement | null>(null);
  const [lightboxUrl, setLightboxUrl] = useState<string | null>(null);
  const [copiedUserMsgId, setCopiedUserMsgId] = useState<string | null>(null);

  const copyUserPrompt = async (msgId: string, text: string) => {
    try {
      await navigator.clipboard.writeText(text);
      setCopiedUserMsgId(msgId);
      window.setTimeout(() => setCopiedUserMsgId((cur) => (cur === msgId ? null : cur)), 1500);
    } catch {
      // ignore clipboard errors
    }
  };

  useEffect(() => {
    bottomRef.current?.scrollIntoView({ behavior: "smooth" });
  }, [messages.length, isGenerating, liveEvents.length]);

  const profileName = (id: string) =>
    profiles.find((p) => p.id === id)?.short_label ?? id;

  return (
    <div className="studio-grid-bg relative flex-1 overflow-y-auto px-4 py-6 sm:px-8">
      <div className="mx-auto max-w-4xl space-y-5">
        {messages.length === 0 && !isGenerating ? (
          <div className="flex flex-col items-center justify-center py-10 text-center">
            <div className="flex h-12 w-12 items-center justify-center rounded-2xl bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30">
              <Sparkles className="h-6 w-6" />
            </div>
            <h2 className="mt-4 text-lg font-semibold text-slate-100">
              Estudio de Imagen Local · FLUX.1 Kontext Dev
            </h2>
            <p className="mt-1.5 max-w-xl text-xs leading-relaxed text-slate-400">
              Describe la imagen que deseas crear desde cero, o arrastra una fotografía para
              corregirla, cambiar prendas/objetos o transformarla entre Realismo y Anime. La VRAM
              se libera automáticamente entre el cerebro LLM y ComfyUI.
            </p>

            <div className="mt-7 grid w-full grid-cols-1 gap-2.5 text-left sm:grid-cols-2">
              {QUICK_STARTERS.map((item) => (
                <button
                  key={item.title}
                  type="button"
                  onClick={() => onPickStarter(item.prompt, item.profileId)}
                  className="group rounded-xl border border-slate-800/90 bg-[#10141d]/90 p-3.5 transition hover:border-amber-500/40 hover:bg-[#141a26]"
                >
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-100 group-hover:text-amber-300">
                      {item.title}
                    </span>
                    <span className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-400">
                      {profileName(item.profileId)}
                    </span>
                  </div>
                  <p className="mt-1.5 line-clamp-2 text-[11px] leading-relaxed text-slate-400">
                    {item.prompt}
                  </p>
                </button>
              ))}
            </div>
          </div>
        ) : (
          messages.map((msg, idx) =>
            msg.role === "user" ? (
              (() => {
                const nextMsg = messages[idx + 1];
                const isUnanswered = !nextMsg || nextMsg.role === "user";
                return (
                  <div key={msg.id} className="group flex flex-col items-end gap-1">
                    <div className="max-w-2xl rounded-2xl border border-amber-500/25 bg-amber-500/[0.08] px-4 py-3 text-sm text-slate-100">
                      {msg.input_asset && (
                        <div className="mb-2.5 flex items-center gap-3 rounded-xl border border-slate-800 bg-[#090b10]/80 p-2">
                          {msg.input_asset.asset_type === "video" ? (
                            <video
                              src={msg.input_asset.url}
                              muted
                              playsInline
                              preload="metadata"
                              className="h-16 w-24 rounded-lg bg-black object-cover ring-1 ring-fuchsia-500/40"
                            />
                          ) : (
                            <img
                              src={msg.input_asset.url}
                              alt={msg.input_asset.original_filename ?? "Referencia"}
                              onClick={() => setLightboxUrl(msg.input_asset!.url)}
                              className="h-16 w-16 cursor-zoom-in rounded-lg object-cover ring-1 ring-slate-700"
                            />
                          )}
                          <div className="min-w-0 text-xs">
                            <span
                              className={`inline-block rounded px-1.5 py-0.5 text-[10px] font-medium ${
                                msg.input_asset.asset_type === "video"
                                  ? "bg-fuchsia-500/15 text-fuchsia-200"
                                  : "bg-amber-500/15 text-amber-300"
                              }`}
                            >
                              {msg.input_asset.asset_type === "video"
                                ? "Continuar desde clip"
                                : "Imagen adjunta"}
                            </span>
                            <p className="mt-1 truncate text-slate-300">
                              {msg.input_asset.original_filename ??
                                (msg.input_asset.asset_type === "video" ? "clip.mp4" : "referencia.png")}
                            </p>
                            {msg.input_asset.width && msg.input_asset.height && (
                              <p className="text-[10px] text-slate-500 tabular-nums">
                                {msg.input_asset.width}×{msg.input_asset.height} px
                              </p>
                            )}
                          </div>
                        </div>
                      )}
                      <p className="whitespace-pre-wrap text-[13px] leading-relaxed">{msg.content}</p>
                    </div>
                    <div
                      className={`flex items-center gap-1 pr-1 transition-opacity ${
                        isUnanswered ? "opacity-100" : "opacity-60 group-hover:opacity-100"
                      }`}
                    >
                      <button
                        type="button"
                        onClick={() => void copyUserPrompt(msg.id, msg.content)}
                        title="Copiar mandato"
                        aria-label="Copiar mandato"
                        className="rounded-lg border border-slate-800 bg-[#10141d] p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-slate-100"
                      >
                        {copiedUserMsgId === msg.id ? (
                          <Check className="h-3.5 w-3.5 text-emerald-400" />
                        ) : (
                          <Copy className="h-3.5 w-3.5" />
                        )}
                      </button>
                      <button
                        type="button"
                        disabled={isGenerating}
                        onClick={() => onLoadPromptToComposer(msg.content, msg.input_asset)}
                        title="Editar mandato en el cuadro"
                        aria-label="Editar mandato en el cuadro"
                        className="rounded-lg border border-slate-800 bg-[#10141d] p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-slate-100 disabled:cursor-not-allowed disabled:opacity-40"
                      >
                        <Pencil className="h-3.5 w-3.5" />
                      </button>
                      <button
                        type="button"
                        disabled={isGenerating}
                        onClick={() => onResendPrompt(msg.content, msg.input_asset)}
                        title="Reenviar mandato"
                        aria-label="Reenviar mandato"
                        className={`rounded-lg border p-1.5 transition disabled:cursor-not-allowed disabled:opacity-40 ${
                          isUnanswered
                            ? "border-amber-500/45 bg-amber-500/15 text-amber-300 hover:bg-amber-500/25"
                            : "border-slate-800 bg-[#10141d] text-slate-400 hover:border-amber-500/40 hover:text-amber-300"
                        }`}
                      >
                        <RotateCcw className="h-3.5 w-3.5" />
                      </button>
                    </div>
                  </div>
                );
              })()
            ) : (
              <AssistantGenerationCard
                key={msg.id}
                message={msg}
                videoAvailable={videoAvailable}
                profileLabel={
                  msg.generation
                    ? msg.generation.modality === "video" || msg.generation.mode === "video"
                      ? "Video Wan 2.2"
                      : profileName(msg.generation.profile_id)
                    : "Estudio"
                }
                onInspectUrl={setLightboxUrl}
                onUseOutputAsReference={onUseOutputAsReference}
                onSaveOutputAsAvatar={onSaveOutputAsAvatar}
                onAnimateOutputImage={onAnimateOutputImage}
                onContinueVideoScene={onContinueVideoScene}
                onStitchVideoScene={onStitchVideoScene}
                onOpenAssetFolder={onOpenAssetFolder}
                onDeleteAsset={onDeleteAsset}
                onReuseSeed={onReuseSeed}
                isGenerating={isGenerating}
              />
            ),
          )
        )}

        {isGenerating && liveStartedAtMs !== null && (
          <LiveProgressCard
            startedAtMs={liveStartedAtMs}
            events={liveEvents}
            isCancelling={isCancelling}
            onCancel={onCancelGeneration}
          />
        )}

        <div ref={bottomRef} />
      </div>

      {/* Fullscreen Lightbox */}
      {lightboxUrl && (
        <div
          onClick={() => setLightboxUrl(null)}
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/85 p-6 backdrop-blur-sm"
        >
          <button
            type="button"
            onClick={() => setLightboxUrl(null)}
            className="absolute top-4 right-4 rounded-full bg-slate-900/90 p-2 text-slate-200 ring-1 ring-slate-700 hover:bg-slate-800"
            aria-label="Cerrar vista ampliada"
          >
            <X className="h-5 w-5" />
          </button>
          <img
            src={lightboxUrl}
            alt="Vista completa"
            onClick={(e) => e.stopPropagation()}
            className="max-h-[90vh] max-w-[92vw] rounded-xl border border-slate-700 object-contain shadow-2xl"
          />
        </div>
      )}
    </div>
  );
}

function AssistantGenerationCard({
  message,
  videoAvailable,
  profileLabel,
  onInspectUrl,
  onUseOutputAsReference,
  onSaveOutputAsAvatar,
  onAnimateOutputImage,
  onContinueVideoScene,
  onStitchVideoScene,
  onOpenAssetFolder,
  onDeleteAsset,
  onReuseSeed,
  isGenerating,
}: {
  message: MessageRecord;
  videoAvailable: boolean;
  profileLabel: string;
  onInspectUrl: (url: string) => void;
  onUseOutputAsReference: (asset: AssetRecord) => void;
  onSaveOutputAsAvatar: (asset: AssetRecord, name: string) => Promise<void>;
  onAnimateOutputImage: (asset: AssetRecord) => void;
  onContinueVideoScene: (asset: AssetRecord) => void;
  onStitchVideoScene: (asset: AssetRecord) => void;
  onOpenAssetFolder: (asset: AssetRecord) => Promise<void>;
  onDeleteAsset: (asset: AssetRecord) => Promise<void>;
  onReuseSeed: (seed: number) => void;
  isGenerating: boolean;
}) {
  const [showRecipe, setShowRecipe] = useState(true);
  const [copiedKey, setCopiedKey] = useState<string | null>(null);
  const [confirmDelete, setConfirmDelete] = useState(false);
  const [deletingAsset, setDeletingAsset] = useState(false);
  const [showSaveAvatarForm, setShowSaveAvatarForm] = useState(false);
  const [avatarNameDraft, setAvatarNameDraft] = useState("");
  const [savingAvatar, setSavingAvatar] = useState(false);
  const gen: GenerationRecord | null = message.generation;
  const syncChecks = Array.isArray(gen?.params.sync_checks) ? gen.params.sync_checks : [];
  const voices = Array.isArray(gen?.params.voice_checks) ? gen.params.voice_checks : [];
  const cast = gen?.params.cast_check as { usable?: number[]; expected?: number; retried?: boolean } | undefined;
  if (gen?.params.export_only && gen.input_asset) {
    return (
      <div className="rounded-2xl border border-slate-800 bg-[#10141d] p-4 text-sm text-slate-200">
        {message.content}
        <ExportOptions asset={gen.input_asset} params={gen.params} />
      </div>
    );
  }

  const copyText = (key: string, text: string) => {
    void navigator.clipboard?.writeText(text);
    setCopiedKey(key);
    window.setTimeout(() => setCopiedKey(null), 1500);
  };

  const seed = typeof gen?.params?.seed === "number" ? gen.params.seed : null;
  const steps = gen?.params?.steps;
  const guidance = gen?.params?.guidance;
  const samplerName = gen?.params?.sampler_name;
  const scheduler = gen?.params?.scheduler;
  const qualityPreset = gen?.params?.quality_preset;
  const pagScale = typeof gen?.params?.pag_scale === "number" ? gen.params.pag_scale : 0;
  const hiresPolish = Boolean(gen?.params?.hires_polish);
  const detailerMode =
    typeof gen?.params?.detailer_mode === "string" ? gen.params.detailer_mode : "off";
  const detailerAuto = Boolean(gen?.params?.detailer_auto);
  const autoDetailerReason =
    typeof gen?.params?.auto_detailer_reason === "string" ? gen.params.auto_detailer_reason : "";
  const anatomyGuards = Array.isArray(gen?.params?.anatomy_guards)
    ? gen.params.anatomy_guards.filter((g): g is string => typeof g === "string")
    : [];
  const maskedInpaint = Boolean(gen?.params?.masked_inpaint);
  const requestedAuto = gen?.params?.requested_profile === "auto";
  const interpretedSpanish =
    typeof gen?.params?.interpreted_spanish === "string"
      ? gen.params.interpreted_spanish.trim()
      : "";
  const sceneContext =
    typeof gen?.params?.scene_context === "string"
      ? gen.params.scene_context.trim()
      : "";
  const autoRouteReason =
    typeof gen?.params?.auto_route_reason === "string"
      ? gen.params.auto_route_reason.trim()
      : "";
  const denoise = typeof gen?.params?.denoise === "number" ? gen.params.denoise : null;
  const isVideo =
    gen?.modality === "video" ||
    gen?.mode === "video" ||
    gen?.engine_name === "comfyui_wan22" ||
    gen?.engine_name === "comfyui_wan22_a14b" ||
    gen?.engine_name === "ffmpeg_stitch" ||
    gen?.output_asset?.asset_type === "video";
  const isHybridSeries =
    Boolean(gen?.params?.hybrid_series) || gen?.engine_name === "kronos_hybrid_series";
  const thumbnailUrl =
    typeof gen?.params?.thumbnail_url === "string" && gen.params.thumbnail_url.trim().length > 0
      ? gen.params.thumbnail_url.trim()
      : null;
  const isStitched = Boolean(gen?.params?.stitched) || gen?.engine_name === "ffmpeg_stitch";
  const isA14bCine =
    gen?.engine_name === "comfyui_wan22_a14b" || gen?.params?.video_engine === "wan22_a14b_cine";
  const isContinuation = Boolean(gen?.params?.is_continuation);
  const stitchedClipCount =
    typeof gen?.params?.clip_count === "number" ? gen.params.clip_count : null;
  const videoModeLabel = isHybridSeries
    ? gen?.params?.presenter_mode
      ? "Serie · Presentador"
      : "Serie Híbrida"
    : isStitched
      ? `Escena Unida${stitchedClipCount ? ` (${stitchedClipCount} clips)` : ""}`
      : isContinuation
        ? "Continuación"
        : gen?.params?.video_mode === "t2v_keyframe" || gen?.params?.auto_keyframe_t2v
          ? "T2V · Keyframe"
          : gen?.params?.video_mode === "i2v"
            ? "I2V"
            : "T2V";
  const videoFrames = typeof gen?.params?.frames === "number" ? gen.params.frames : null;
  const videoFps = typeof gen?.params?.fps === "number" ? gen.params.fps : null;
  const videoShift = typeof gen?.params?.shift === "number" ? gen.params.shift : null;
  const videoDurationSec =
    typeof gen?.params?.duration_s === "number"
      ? gen.params.duration_s
      : gen?.output_asset?.duration_ms
        ? Number((gen.output_asset.duration_ms / 1000).toFixed(1))
        : null;
  const isZImage =
    !isVideo &&
    (gen?.engine_name === "comfyui_z_image_turbo" || gen?.params?.image_engine === "z_image_turbo");
  const isLoraTrainer =
    gen?.engine_name === "avatar_lora_trainer" || Boolean(gen?.params?.lora_training_started);
  const isSdxl =
    !isVideo &&
    !isZImage &&
    !isLoraTrainer &&
    (gen?.engine_name === "comfyui_sdxl" ||
      gen?.engine_name === "comfyui_sdxl_checkpoint" ||
      gen?.params?.image_engine === "sdxl_checkpoint" ||
      gen?.params?.engine === "comfyui_sdxl");
  const engineShortName = isLoraTrainer
    ? "Entrenador LoRA SDXL"
    : isHybridSeries
    ? "KRONOS Serie Híbrida"
    : isStitched
      ? "FFmpeg Concat"
      : isA14bCine
        ? "Wan 2.2 Cine 14B"
        : isVideo
          ? "Wan 2.2 TI2V 5B"
          : isZImage
            ? "Z-Image-Turbo"
            : isSdxl
              ? "SDXL"
              : "FLUX.1 Kontext";
  const totalStageMs =
    gen?.stages?.reduce((acc, s) => acc + Math.max(0, s.duration_ms ?? 0), 0) ||
    gen?.total_duration_ms ||
    1;

  return (
    <div className="rounded-2xl border border-slate-800/90 bg-[#10141d] p-4 shadow-md shadow-black/25">
      {/* Assistant Summary */}
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div className="flex items-center gap-2">
          <div
            className={`flex h-6 w-6 items-center justify-center rounded-md ring-1 ${
              isVideo
                ? "bg-fuchsia-500/15 text-fuchsia-300 ring-fuchsia-500/35"
                : "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30"
            }`}
          >
            {isVideo ? <Film className="h-3.5 w-3.5" /> : <Wand2 className="h-3.5 w-3.5" />}
          </div>
          <span className="text-xs font-semibold text-slate-200">KRONOS STUDIO</span>
          {gen && (
            <>
              <span
                className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                  isVideo
                    ? "bg-fuchsia-500/15 text-fuchsia-200 ring-1 ring-fuchsia-500/35"
                    : isSdxl
                      ? "bg-sky-500/15 text-sky-300 ring-1 ring-sky-500/30"
                      : "bg-slate-800 text-amber-300"
                }`}
              >
                {isLoraTrainer
                  ? "Entrenador LoRA"
                  : isVideo
                    ? isStitched
                      ? videoModeLabel
                      : `${isA14bCine ? "Wan 2.2 Cine 14B" : "Wan 2.2 5B"} · ${videoModeLabel}`
                    : isSdxl
                      ? gen.mode === "edit"
                        ? "SDXL Img2Img"
                        : "T2I SDXL"
                      : gen.mode === "edit"
                        ? "Edición Kontext"
                        : "T2I Kontext"}
              </span>
              <span className="rounded bg-slate-800/80 px-1.5 py-0.5 text-[10px] text-slate-400">
                {profileLabel}
              </span>
            </>
          )}
        </div>

        {gen?.total_duration_ms !== null && gen?.total_duration_ms !== undefined && (
          <span className="inline-flex items-center gap-1 rounded-full border border-slate-800 bg-[#090b10] px-2.5 py-0.5 font-mono text-[11px] text-emerald-300 tabular-nums">
            <Clock className="h-3 w-3" />
            {formatDuration(gen.total_duration_ms)}
          </span>
        )}
      </div>

      <p className="mt-2.5 whitespace-pre-line text-[13px] leading-relaxed text-slate-300">
        {message.content}
      </p>

      {/* Output Visual (Video Player or Image / Before-After) */}
      {gen?.output_asset && (
        <div className="mt-3.5 space-y-2.5">
          {isVideo ? (
            <div className="overflow-hidden rounded-xl border border-fuchsia-500/25 bg-[#090b10]">
              <video
                src={gen.output_asset.url}
                controls
                loop
                playsInline
                preload="metadata"
                className="block max-h-[540px] w-full bg-black object-contain"
              />
            </div>
          ) : gen.mode === "edit" && gen.input_asset ? (
            <BeforeAfterCompare
              beforeUrl={gen.input_asset.url}
              afterUrl={gen.output_asset.url}
              onInspectUrl={onInspectUrl}
            />
          ) : (
            <div className="group relative overflow-hidden rounded-xl border border-slate-800 bg-[#090b10]">
              <img
                src={gen.output_asset.url}
                alt="Imagen generada"
                onClick={() => onInspectUrl(gen.output_asset!.url)}
                className="block max-h-[540px] w-full cursor-zoom-in object-contain"
              />
              <button
                type="button"
                onClick={() => onInspectUrl(gen.output_asset!.url)}
                className="absolute top-2.5 right-2.5 rounded-lg bg-slate-950/80 p-1.5 text-slate-200 opacity-0 ring-1 ring-slate-700 transition group-hover:opacity-100 hover:bg-slate-900"
                title="Ampliar imagen"
              >
                <Maximize2 className="h-4 w-4" />
              </button>
            </div>
          )}

          {/* Action Toolbar */}
          <div className="flex flex-wrap items-center justify-between gap-2 pt-0.5">
            <div className="flex flex-wrap items-center gap-2 text-[11px] text-slate-400 tabular-nums">
              {gen.output_asset.width && gen.output_asset.height && (
                <span>
                  {gen.output_asset.width}×{gen.output_asset.height} px
                </span>
              )}
              {isVideo && videoFrames && videoFps && (
                <span className="text-fuchsia-300">
                  · {videoFrames}f @ {videoFps} fps
                  {videoDurationSec ? ` (${videoDurationSec}s)` : ""}
                </span>
              )}
              <span>
                ·{" "}
                {gen.output_asset.size_bytes >= 1024 * 1024
                  ? `${(gen.output_asset.size_bytes / (1024 * 1024)).toFixed(2)} MB`
                  : `${(gen.output_asset.size_bytes / 1024).toFixed(0)} KB`}
              </span>
              {steps !== undefined && <span>· {String(steps)} pasos</span>}
              {guidance !== undefined && <span>· G {String(guidance)}</span>}
              {seed !== null && (
                <button
                  type="button"
                  onClick={() => onReuseSeed(seed)}
                  className="rounded bg-slate-800/80 px-1.5 py-0.5 font-mono text-[10px] text-slate-300 hover:bg-slate-700 hover:text-amber-300"
                  title="Reutilizar esta semilla en el compositor"
                >
                  seed:{seed}
                </button>
              )}
            </div>

            <div className="flex flex-wrap items-center gap-1.5">
              {!isVideo && (
                <>
                  <button
                    type="button"
                    onClick={() => onUseOutputAsReference(gen.output_asset!)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                  >
                    <ImagePlus className="h-3.5 w-3.5" />
                    Editar esta imagen
                  </button>
                  {!showSaveAvatarForm ? (
                    <button
                      type="button"
                      disabled={savingAvatar}
                      onClick={() => {
                        setShowSaveAvatarForm(true);
                        setAvatarNameDraft("");
                      }}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
                      title="Guardar esta imagen generada como Avatar en Biblia → Elenco (con recorte sin fondo, listo para Auto o entrenar LoRA)"
                    >
                      <UserPlus className="h-3.5 w-3.5" />
                      Guardar como Avatar
                    </button>
                  ) : (
                    <div className="inline-flex items-center gap-1 rounded-lg border border-rose-500/45 bg-rose-500/10 px-1.5 py-0.5">
                      <input
                        type="text"
                        autoFocus
                        disabled={savingAvatar}
                        value={avatarNameDraft}
                        onChange={(e) => setAvatarNameDraft(e.target.value)}
                        onKeyDown={(e) => {
                          if (e.key === "Enter" && avatarNameDraft.trim().length >= 2) {
                            e.preventDefault();
                            setSavingAvatar(true);
                            void onSaveOutputAsAvatar(gen.output_asset!, avatarNameDraft.trim()).finally(() => {
                              setSavingAvatar(false);
                              setShowSaveAvatarForm(false);
                            });
                          } else if (e.key === "Escape") {
                            setShowSaveAvatarForm(false);
                          }
                        }}
                        placeholder="Nombre del avatar..."
                        className="w-32 bg-transparent px-1 py-0.5 text-[11px] text-rose-100 placeholder-rose-300/60 outline-none"
                      />
                      <button
                        type="button"
                        disabled={savingAvatar || avatarNameDraft.trim().length < 2}
                        onClick={() => {
                          setSavingAvatar(true);
                          void onSaveOutputAsAvatar(gen.output_asset!, avatarNameDraft.trim()).finally(() => {
                            setSavingAvatar(false);
                            setShowSaveAvatarForm(false);
                          });
                        }}
                        className="rounded bg-rose-500/30 px-2 py-0.5 text-[10px] font-semibold text-rose-100 hover:bg-rose-500/45 disabled:opacity-40"
                      >
                        {savingAvatar ? "Guardando..." : "Guardar"}
                      </button>
                      <button
                        type="button"
                        disabled={savingAvatar}
                        onClick={() => setShowSaveAvatarForm(false)}
                        className="rounded p-0.5 text-rose-300 hover:text-rose-100"
                        title="Cancelar"
                      >
                        <X className="h-3 w-3" />
                      </button>
                    </div>
                  )}
                  {videoAvailable && (
                    <button
                      type="button"
                      onClick={() => onAnimateOutputImage(gen.output_asset!)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-fuchsia-500/35 bg-fuchsia-500/10 px-2.5 py-1 text-[11px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/20"
                      title="Enviar esta imagen a Wan 2.2 TI2V 5B (I2V) para animarla en video MP4"
                    >
                      <Film className="h-3.5 w-3.5" />
                      Animar esta imagen
                    </button>
                  )}
                </>
              )}
              {isVideo && videoAvailable && (
                <>
                  <button
                    type="button"
                    onClick={() => onContinueVideoScene(gen.output_asset!)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-fuchsia-500/40 bg-fuchsia-500/15 px-2.5 py-1 text-[11px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/25"
                    title="Extraer el último cuadro de este clip y continuar la escena con Wan 2.2"
                  >
                    <FastForward className="h-3.5 w-3.5" />
                    Continuar escena
                  </button>
                  {isContinuation && !isStitched && (
                    <button
                      type="button"
                      onClick={() => onStitchVideoScene(gen.output_asset!)}
                      className="inline-flex items-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-2.5 py-1 text-[11px] font-medium text-emerald-200 transition hover:bg-emerald-500/25"
                      title="Unir toda la cadena de clips encadenados en un solo video MP4 continuo"
                    >
                      <Layers className="h-3.5 w-3.5" />
                      Unir clips
                    </button>
                  )}
                </>
              )}
              <button
                type="button"
                onClick={() => void onOpenAssetFolder(gen.output_asset!)}
                className="inline-flex items-center gap-1.5 rounded-lg border border-sky-500/40 bg-sky-500/15 px-2.5 py-1 text-[11px] font-medium text-sky-200 transition hover:bg-sky-500/25"
                title={`Abrir en el Explorador de archivos (${gen.output_asset.file_path}) sin duplicar el archivo`}
              >
                <FolderOpen className="h-3.5 w-3.5" />
                Abrir carpeta
              </button>
              {!confirmDelete ? (
                <button
                  type="button"
                  disabled={isGenerating || deletingAsset}
                  onClick={() => setConfirmDelete(true)}
                  className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/35 bg-rose-500/10 px-2.5 py-1 text-[11px] font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-40"
                  title="Eliminar este archivo del disco y liberar espacio"
                >
                  <Trash2 className="h-3.5 w-3.5" />
                  Eliminar
                </button>
              ) : (
                <span className="inline-flex items-center gap-1 rounded-lg border border-rose-500/50 bg-rose-500/15 px-2 py-0.5 text-[11px] text-rose-100">
                  ¿Borrar del disco?
                  <button
                    type="button"
                    disabled={deletingAsset}
                    onClick={async () => {
                      setDeletingAsset(true);
                      try {
                        await onDeleteAsset(gen.output_asset!);
                      } finally {
                        setDeletingAsset(false);
                        setConfirmDelete(false);
                      }
                    }}
                    className="rounded bg-rose-600 px-1.5 py-0.5 text-[10px] font-semibold text-white hover:bg-rose-500"
                  >
                    {deletingAsset ? "..." : "Sí"}
                  </button>
                  <button
                    type="button"
                    onClick={() => setConfirmDelete(false)}
                    className="rounded bg-slate-800 px-1.5 py-0.5 text-[10px] text-slate-300 hover:bg-slate-700"
                  >
                    No
                  </button>
                </span>
              )}
              <a
                href={gen.output_asset.url}
                download={
                  gen.output_asset.original_filename ??
                  (isVideo
                    ? `kronos_video_${gen.id.slice(0, 8)}.mp4`
                    : `kronos_${gen.id.slice(0, 8)}.png`)
                }
                className="inline-flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1 text-[11px] font-medium text-slate-300 transition hover:bg-slate-700"
                title="Descargar copia adicional al navegador"
              >
                <Download className="h-3.5 w-3.5" />
                Copiar {isVideo ? "MP4" : "PNG"}
              </a>
              {isVideo && thumbnailUrl && (
                <>
                  <button
                    type="button"
                    onClick={() => onInspectUrl(thumbnailUrl)}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                    title="Ver portada automática generada para redes sociales"
                  >
                    <Maximize2 className="h-3.5 w-3.5" />
                    Ver portada
                  </button>
                  <a
                    href={thumbnailUrl}
                    download={`kronos_portada_${gen.id.slice(0, 8)}.png`}
                    className="inline-flex items-center gap-1.5 rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                    title="Descargar miniatura/portada en PNG"
                  >
                    <Download className="h-3.5 w-3.5" />
                    Portada PNG
                  </a>
                </>
              )}
              <button
                type="button"
                onClick={() => setShowRecipe((v) => !v)}
                className="inline-flex items-center gap-1 rounded-lg border border-slate-800 bg-[#090b10] px-2.5 py-1 text-[11px] text-slate-300 transition hover:border-slate-700"
              >
                {showRecipe ? "Ocultar diagnóstico" : "Ver prompt y tiempos"}
                {showRecipe ? (
                  <ChevronUp className="h-3.5 w-3.5" />
                ) : (
                  <ChevronDown className="h-3.5 w-3.5" />
                )}
              </button>
            </div>
          </div>

          {/* Exact organized local file path in PC (`data/outputs/YYYY-MM-DD/categoria/...`) */}
          {gen.output_asset.file_path && (
            <div className="flex items-center justify-between gap-2 rounded-lg border border-slate-800/80 bg-[#090b10] px-2.5 py-1 text-[10px] text-slate-400">
              <span className="truncate font-mono" title={gen.output_asset.file_path}>
                {gen.output_asset.file_path}
              </span>
              <button
                type="button"
                onClick={() => void onOpenAssetFolder(gen.output_asset!)}
                className="shrink-0 text-sky-300 hover:underline"
              >
                Ver en PC
              </button>
            </div>
          )}
        </div>
      )}

      {gen?.output_asset && <ExportOptions asset={gen.output_asset} params={gen.params} />}
      {Boolean(gen?.params?.showrunner_contract) && (() => {
        const contract = gen!.params.showrunner_contract as ShowrunnerContractPayload;
        return (
          <details className="mt-3 rounded-xl border border-cyan-500/30 bg-[#090b10] p-3 text-xs text-slate-300">
            <summary className="flex cursor-pointer items-center justify-between gap-2 font-medium text-cyan-200">
              <span>
                Contrato Serie Diaria · Ep #{contract.metadata.episodio_num} ({contract.metadata.dia_o_fecha}) · hash:{contract.metadata.firma_tematica_hash}
              </span>
            </summary>
            <div className="mt-3 space-y-3 text-[11px]">
              {/* [1] METADATA */}
              <div className="rounded-lg border border-slate-800 bg-[#10141d] p-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-cyan-300">[1] METADATA</span>
                  <button
                    type="button"
                    onClick={() =>
                      copyText("sr_json", JSON.stringify(contract.registro_actualizado, null, 2))
                    }
                    className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-cyan-200"
                  >
                    {copiedKey === "sr_json" ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    Copiar JSON
                  </button>
                </div>
                <div className="mt-1.5 grid grid-cols-2 gap-1 text-slate-300">
                  <div>
                    <span className="text-slate-500">Protagonista:</span>{" "}
                    {contract.metadata.protagonista_problema}
                  </div>
                  <div>
                    <span className="text-slate-500">Invitado:</span>{" "}
                    {contract.metadata.hubo_invitado.activo
                      ? `${contract.metadata.hubo_invitado.tipo} (${contract.metadata.hubo_invitado.quien})`
                      : "Ninguno"}
                  </div>
                  <div className="col-span-2">
                    <span className="text-slate-500">Fenómeno:</span> {contract.metadata.fenomeno}
                  </div>
                  <div className="col-span-2">
                    <span className="text-slate-500">Ubicación:</span>{" "}
                    {contract.metadata.ubicacion_casa}
                  </div>
                  <div className="col-span-2">
                    <span className="text-slate-500">Gancho:</span>{" "}
                    {contract.metadata.gancho_resumen}
                  </div>
                </div>
              </div>

              {/* [2] GUION 5 BLOQUES */}
              <div className="rounded-lg border border-slate-800 bg-[#10141d] p-2.5">
                <div className="flex items-center justify-between">
                  <span className="font-semibold text-amber-300">[2] GUIÓN DE CHAT (5 BLOQUES)</span>
                  <button
                    type="button"
                    onClick={() =>
                      copyText(
                        "sr_script",
                        contract.guion_bloques
                          .map((b) => `=== ${b.titulo} ===\n${b.mensajes.join("\n")}`)
                          .join("\n\n"),
                      )
                    }
                    className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-amber-200"
                  >
                    {copiedKey === "sr_script" ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    Copiar guión
                  </button>
                </div>
                <div className="mt-2 max-h-60 space-y-2 overflow-y-auto pr-1">
                  {contract.guion_bloques.map((blk) => (
                    <div key={blk.titulo}>
                      <p className="font-semibold text-slate-200">{blk.titulo}</p>
                      <div className="mt-0.5 space-y-0.5 pl-2 font-mono text-[10px] text-slate-400">
                        {blk.mensajes.map((line, li) => (
                          <p key={li}>{line}</p>
                        ))}
                      </div>
                    </div>
                  ))}
                </div>
              </div>

              {/* [3] REGISTRO ACTUALIZADO */}
              <div className="rounded-lg border border-slate-800 bg-[#10141d] p-2.5">
                <span className="font-semibold text-emerald-300">[3] REGISTRO ACTUALIZADO (DB / JSON)</span>
                <pre className="mt-1.5 max-h-40 overflow-auto rounded bg-[#090b10] p-2 font-mono text-[10px] text-slate-300">
                  {JSON.stringify(contract.registro_actualizado, null, 2)}
                </pre>
              </div>
            </div>
          </details>
        );
      })()}
      {voices.length > 0 && (
        <div className="mt-3 flex flex-wrap gap-x-3 gap-y-1 text-xs text-slate-400">
          {cast?.usable && (
            <span className={cast.usable.length < (cast.expected ?? 1) ? "text-amber-300" : ""}>
              Rostros aptos al inicio · {cast.usable.length} de {cast.expected} previstos
              {cast.retried && " · segundo encuadre"}
            </span>
          )}
          <span>Frases transcritas · {voices.filter((v) => v.transcribed).length} de {voices.length}</span>
          <span>Frases recuperadas · {voices.filter((v) => v.retried).length}</span>
        </div>
      )}
      {syncChecks.length > 0 && (
        <details className="mt-3 rounded-xl border border-slate-800 bg-[#090b10] p-3 text-xs text-slate-300">
          <summary className="cursor-pointer">
            Movimiento labial por toma · {syncChecks.some((row) => row.issues.length) ? "Revisar" : "Medido"}
          </summary>
          <p className="my-2 text-slate-400">
            Cobertura de fotogramas con voz. Esta medida no certifica la pronunciación de cada sílaba.
          </p>
          {syncChecks.map((row, i) => (
            <div key={i} className={row.issues.length ? "py-1 text-amber-300" : "py-1"}>
              Toma {row.shot} · {row.start_s.toFixed(2)}–{row.end_s.toFixed(2)} s · {row.speaker} ·{" "}
              {Math.round(row.coverage * 100)}% · pausa máxima sin animación {row.max_gap_ms} ms
              {row.issues.length > 0 && " · " + row.issues.join(", ")}
            </div>
          ))}
        </details>
      )}
      {/* Prompt, Parameters & Per-Stage Timing Diagnostic Panel (open by default) */}
      {gen && showRecipe && (
        <div className="mt-3.5 space-y-3 rounded-xl border border-slate-800 bg-[#090b10] p-3.5 text-xs">
          {/* Prompts sent to ComfyUI */}
          <div className="space-y-2.5">
            {autoRouteReason && (
              <div className="rounded-lg border border-emerald-500/25 bg-emerald-500/[0.06] px-2.5 py-1.5 text-[11px] text-emerald-200">
                <span className="font-semibold text-emerald-300">Ruta autónoma:</span>{" "}
                {autoRouteReason}
              </div>
            )}
            {interpretedSpanish && (
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-semibold tracking-wider text-indigo-300 uppercase">
                    Intención interpretada (ES → Pre-traducción)
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText("es", interpretedSpanish)}
                    className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-slate-200"
                  >
                    {copiedKey === "es" ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    Copiar
                  </button>
                </div>
                <p className="mt-1 rounded-lg border border-indigo-500/25 bg-indigo-500/[0.06] p-2 text-[11px] leading-relaxed text-indigo-100">
                  {interpretedSpanish}
                </p>
              </div>
            )}

            {sceneContext && (
              <div>
                <span className="text-[10px] font-semibold tracking-wider text-cyan-300 uppercase">
                  Contexto de escena anclado
                </span>
                <p className="mt-1 rounded-lg border border-cyan-500/25 bg-cyan-500/[0.06] p-2 text-[11px] leading-relaxed text-cyan-100">
                  {sceneContext}
                </p>
              </div>
            )}

            {gen.positive_prompt && (
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-semibold tracking-wider text-emerald-400 uppercase">
                    Prompt Positivo enviado a ComfyUI ({engineShortName})
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText("pos", gen.positive_prompt)}
                    className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-slate-200"
                  >
                    {copiedKey === "pos" ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    Copiar
                  </button>
                </div>
                <p className="mt-1 rounded-lg border border-slate-800 bg-[#10141d] p-2.5 font-mono text-[11px] leading-relaxed text-slate-200">
                  {gen.positive_prompt}
                </p>
              </div>
            )}

            {gen.negative_prompt && (
              <div>
                <div className="flex items-center justify-between">
                  <span className="text-[10px] font-semibold tracking-wider text-rose-400 uppercase">
                    {isVideo
                      ? "Prompt Negativo temporal (CFG Wan 2.2)"
                      : isSdxl
                        ? "Prompt Negativo activo (CFG SDXL)"
                        : "Prompt Negativo / Restricciones registradas"}
                  </span>
                  <button
                    type="button"
                    onClick={() => copyText("neg", gen.negative_prompt)}
                    className="inline-flex items-center gap-1 text-[10px] text-slate-400 hover:text-slate-200"
                  >
                    {copiedKey === "neg" ? (
                      <Check className="h-3 w-3 text-emerald-400" />
                    ) : (
                      <Copy className="h-3 w-3" />
                    )}
                    Copiar
                  </button>
                </div>
                <p className="mt-1 rounded-lg border border-slate-800 bg-[#10141d] p-2 font-mono text-[11px] text-slate-400">
                  {gen.negative_prompt}
                </p>
              </div>
            )}

            {gen.edit_instruction && (
              <div>
                <span className="text-[10px] font-semibold tracking-wider text-amber-400 uppercase">
                  Instrucción de edición (Kontext)
                </span>
                <p className="mt-1 rounded-lg border border-slate-800 bg-[#10141d] p-2 font-mono text-[11px] text-amber-200/90">
                  {gen.edit_instruction}
                </p>
              </div>
            )}

            {gen.llm_reasoning && (
              <div>
                <span className="text-[10px] font-semibold tracking-wider text-sky-400 uppercase">
                  Razonamiento del cerebro
                </span>
                <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
                  {gen.llm_reasoning}
                </p>
              </div>
            )}
          </div>

          {/* Final Parameters Summary */}
          <div className="flex flex-wrap gap-1.5 border-t border-slate-800/80 pt-2.5 text-[10px] text-slate-300">
            <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
              Cerebro: {gen.brain_provider}/{gen.brain_model}
            </span>
            <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
              Motor: {gen.checkpoint_name}
            </span>
            {qualityPreset !== undefined && (
              <span className="rounded bg-amber-500/15 px-2 py-0.5 font-mono text-amber-300">
                Preset: {String(qualityPreset)}
              </span>
            )}
            {steps !== undefined && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Pasos: {String(steps)}
              </span>
            )}
            {guidance !== undefined && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Guía: {String(guidance)}
              </span>
            )}
            {samplerName !== undefined && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Sampler: {String(samplerName)}/{String(scheduler ?? "beta")}
              </span>
            )}
            {isVideo && videoFrames && videoFps && (
              <span className="rounded bg-fuchsia-500/15 px-2 py-0.5 font-mono text-fuchsia-200">
                Video: {videoModeLabel} · {videoFrames}f @ {videoFps} fps
                {videoDurationSec ? ` (${videoDurationSec}s)` : ""}
              </span>
            )}
            {isVideo && videoShift !== null && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Shift: {videoShift}
              </span>
            )}
            {pagScale > 0 && (
              <span className="rounded bg-sky-500/15 px-2 py-0.5 font-mono text-sky-300">
                PAG: {pagScale}
              </span>
            )}
            {hiresPolish && (
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-emerald-300">
                Hi-Res 1.25×
              </span>
            )}
            {detailerAuto ? (
              <span
                className="rounded bg-violet-500/15 px-2 py-0.5 font-mono text-violet-300"
                title={autoDetailerReason || "Refinado inteligente automático"}
              >
                {detailerMode === "face_hands"
                  ? "Refinado Auto → Rostro+Manos"
                  : detailerMode === "face"
                    ? "Refinado Auto → Rostro"
                    : "Refinado Auto → Sin pasos extra"}
              </span>
            ) : (
              detailerMode !== "off" && (
                <span className="rounded bg-violet-500/15 px-2 py-0.5 font-mono text-violet-300">
                  {detailerMode === "face_hands" ? "Face+Hands Detailer" : "FaceDetailer"}
                </span>
              )
            )}
            {anatomyGuards.includes("feet") && (
              <span
                className="rounded bg-teal-500/15 px-2 py-0.5 font-mono text-teal-300"
                title="Guardas anatómicas de pies y dedos activas automáticamente"
              >
                Guardas Pies/Dedos
              </span>
            )}
            {anatomyGuards.includes("hands") && detailerMode !== "face_hands" && (
              <span
                className="rounded bg-indigo-500/15 px-2 py-0.5 font-mono text-indigo-300"
                title="Guardas anatómicas de manos/dedos activas sin paso YOLO extra"
              >
                Guardas Manos
              </span>
            )}
            {maskedInpaint && (
              <span className="rounded bg-rose-500/15 px-2 py-0.5 font-mono text-rose-300">
                Máscara local
              </span>
            )}
            {requestedAuto && (
              <span className="rounded bg-emerald-500/15 px-2 py-0.5 font-mono text-emerald-300">
                Perfil Auto → {profileLabel}
              </span>
            )}
            {gen.mode === "edit" && denoise !== null && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Denoise: {denoise}
              </span>
            )}
            {seed !== null && (
              <span className="rounded bg-slate-800/90 px-2 py-0.5 font-mono">
                Seed: {seed}
              </span>
            )}
          </div>

          {/* Stage Timings with Proportional Bars */}
          {gen.stages && gen.stages.length > 0 && (
            <div className="border-t border-slate-800/80 pt-2.5">
              <div className="mb-1.5 text-[10px] font-semibold tracking-wider text-slate-400 uppercase">
                Desglose real de tiempos por etapa
              </div>
              <div className="grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
                {gen.stages.map((st) => {
                  const pct = Math.max(
                    3,
                    Math.min(100, Math.round(((st.duration_ms ?? 0) / totalStageMs) * 100)),
                  );
                  return (
                    <div
                      key={st.id}
                      className="rounded-lg border border-slate-800/90 bg-[#10141d] px-2.5 py-1.5"
                    >
                      <div className="truncate text-[10px] text-slate-400">
                        {st.stage_name === "comfy_execute"
                          ? engineShortName
                          : (STAGE_LABELS[st.stage_name] ?? st.stage_name)}
                      </div>
                      <div className="mt-0.5 flex items-baseline justify-between">
                        <span className="font-mono text-[11px] font-semibold text-slate-200 tabular-nums">
                          {formatDuration(st.duration_ms)}
                        </span>
                        <span className="font-mono text-[9px] text-slate-500 tabular-nums">
                          {pct}%
                        </span>
                      </div>
                      <div className="mt-1 h-1 w-full overflow-hidden rounded-full bg-slate-800">
                        <div
                          className="h-full rounded-full bg-amber-400/80"
                          style={{ width: `${pct}%` }}
                        />
                      </div>
                    </div>
                  );
                })}
              </div>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
