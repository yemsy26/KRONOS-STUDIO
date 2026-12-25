import { CheckCircle2, Circle, Loader2, Square, Timer, XCircle } from "lucide-react";
import { useEffect, useState } from "react";
import { formatChrono, formatDuration } from "../api";
import type { PipelineProgressEvent } from "../types";

const BASE_STAGE_ORDER: Array<{ id: string; label: string }> = [
  { id: "vram_prepare", label: "Preparar memoria" },
  { id: "llm_plan", label: "Cerebro LLM / VLM" },
  { id: "vram_release_llm", label: "Descargar LLM" },
  { id: "comfy_boot", label: "Motor ComfyUI" },
  { id: "comfy_execute", label: "Render GPU" },
  { id: "post_cleanup", label: "Liberar GPU" },
];

const KEYFRAME_STAGE_ORDER: Array<{ id: string; label: string }> = [
  { id: "vram_prepare", label: "Preparar memoria" },
  { id: "keyframe_plan", label: "Plan fotograma" },
  { id: "keyframe_execute", label: "Fotograma clave" },
  { id: "llm_plan", label: "VLM Movimiento" },
  { id: "comfy_execute", label: "Wan Cine 14B" },
  { id: "post_cleanup", label: "Liberar GPU" },
];

const SERIES_STAGE_ORDER: Array<{ id: string; label: string }> = [
  { id: "series_plan", label: "Guion episodio" },
  { id: "audio_tts", label: "Voz F5-TTS" },
  { id: "series_visuals", label: "Escenarios IA" },
  { id: "series_compose", label: "Montaje 1080p" },
  { id: "audio_mix", label: "Mezcla -14 LUFS" },
  { id: "series_subtitles", label: "Subtítulos" },
];

const CHAT_STORY_STAGE_ORDER: Array<{ id: string; label: string }> = [
  { id: "chat_story_plan", label: "Guion Chat" },
  { id: "audio_tts", label: "Voces Multi-Voz" },
  { id: "chat_avatars", label: "Avatares" },
  { id: "chat_story_render", label: "Render 1080p" },
  { id: "audio_mix", label: "Audio -14 LUFS" },
];

const CHALLENGE_STAGE_ORDER: Array<{ id: string; label: string }> = [
  { id: "challenge_plan", label: "Guion Reto" },
  { id: "audio_tts", label: "Voz F5-TTS" },
  { id: "challenge_visuals", label: "Escenas IA" },
  { id: "challenge_render", label: "Montaje 5..1" },
  { id: "audio_mix", label: "SFX -14 LUFS" },
];

interface LiveProgressCardProps {
  startedAtMs: number;
  events: PipelineProgressEvent[];
  isCancelling: boolean;
  onCancel: () => void;
}

export function LiveProgressCard({
  startedAtMs,
  events,
  isCancelling,
  onCancel,
}: LiveProgressCardProps) {
  const [elapsedMs, setElapsedMs] = useState(() => Math.max(0, Date.now() - startedAtMs));

  useEffect(() => {
    const timer = window.setInterval(() => {
      setElapsedMs(Math.max(0, Date.now() - startedAtMs));
    }, 100);
    return () => window.clearInterval(timer);
  }, [startedAtMs]);

  const latest = events.length > 0 ? events[events.length - 1] : null;

  // Build per-stage state map from event stream
  const stageState = new Map<
    string,
    { status: PipelineProgressEvent["status"]; durationMs: number | null }
  >();
  for (const ev of events) {
    stageState.set(ev.stage, {
      status: ev.status,
      durationMs: ev.status === "completed" || ev.status === "skipped" ? ev.stage_elapsed_ms : null,
    });
  }

  const hasChallengeStage = events.some(
    (e) =>
      e.stage === "challenge_plan" ||
      e.stage === "challenge_visuals" ||
      e.stage === "challenge_render",
  );
  const hasChatStoryStage = events.some(
    (e) =>
      e.stage === "chat_story_plan" ||
      e.stage === "chat_story_render" ||
      e.stage === "chat_avatars",
  );
  const hasSeriesStage = events.some(
    (e) =>
      e.stage === "series_plan" ||
      e.stage === "series_visuals" ||
      e.stage === "series_compose",
  );
  const hasKeyframeStage = events.some(
    (e) => e.stage === "keyframe_plan" || e.stage === "keyframe_execute",
  );
  const stageOrder = [
    ...(hasChallengeStage
      ? CHALLENGE_STAGE_ORDER
      : hasChatStoryStage
      ? CHAT_STORY_STAGE_ORDER
      : hasSeriesStage
      ? SERIES_STAGE_ORDER
      : hasKeyframeStage
        ? KEYFRAME_STAGE_ORDER
        : BASE_STAGE_ORDER),
  ];
  if (hasSeriesStage && stageState.has("audio_lipsync")) {
    const visIdx = stageOrder.findIndex((s) => s.id === "series_visuals");
    stageOrder.splice(visIdx >= 0 ? visIdx + 1 : 3, 0, {
      id: "audio_lipsync",
      label: "Presentador Lip-Sync",
    });
  }
  if (stageState.has("export")) {
    if (stageState.size === 1) stageOrder.length = 0;
    stageOrder.push({ id: "export", label: "Exportar copias" });
  }

  // Latest KSampler step progress if present
  const stepEvent = [...events].reverse().find((e) => e.step !== null && e.total_steps !== null);

  return (
    <div className="rounded-2xl border border-amber-500/35 bg-[#10141d] p-4 shadow-lg shadow-black/30">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-amber-500/15 text-amber-300 ring-1 ring-amber-500/30">
            <Loader2 className="h-4 w-4 animate-spin" />
          </div>
          <div>
            <p className="text-xs font-semibold text-slate-100">
              {latest?.message ?? "Iniciando pipeline KRONOS..."}
            </p>
            <div className="mt-0.5 flex items-center gap-2 text-[11px] text-slate-400">
              <span className="inline-flex items-center gap-1 font-mono text-amber-300 tabular-nums">
                <Timer className="h-3 w-3" />
                {formatChrono(elapsedMs)}
              </span>
              {latest?.vram_free_mb !== null && latest?.vram_free_mb !== undefined && (
                <span className="tabular-nums">
                  · VRAM libre: {(latest.vram_free_mb / 1024).toFixed(1)} GB
                </span>
              )}
              {latest?.ram_available_mb !== null && latest?.ram_available_mb !== undefined && (
                <span className="hidden tabular-nums sm:inline">
                  · RAM libre: {(latest.ram_available_mb / 1024).toFixed(1)} GB
                </span>
              )}
            </div>
          </div>
        </div>

        <button
          type="button"
          disabled={isCancelling}
          onClick={onCancel}
          className="inline-flex items-center gap-1.5 rounded-lg border border-rose-500/40 bg-rose-500/10 px-3 py-1.5 text-xs font-medium text-rose-200 transition hover:bg-rose-500/20 disabled:opacity-50"
        >
          <Square className="h-3 w-3 fill-current" />
          {isCancelling ? "Cancelando..." : "Cancelar"}
        </button>
      </div>

      {/* KSampler live step bar */}
      {stepEvent && stepEvent.total_steps && (
        <div className="mt-3.5 rounded-xl border border-slate-800 bg-[#090b10] px-3 py-2">
          <div className="flex items-center justify-between text-[11px]">
            <span className="font-medium text-amber-300">
              Muestreo ComfyUI · Paso {stepEvent.step} / {stepEvent.total_steps}
            </span>
            <span className="font-mono text-slate-300 tabular-nums">
              {Math.round(stepEvent.progress_pct ?? 0)}%
            </span>
          </div>
          <div className="mt-1.5 h-2 w-full overflow-hidden rounded-full bg-slate-800">
            <div
              className="h-full rounded-full bg-gradient-to-r from-amber-500 to-emerald-400 transition-all duration-300"
              style={{ width: `${Math.min(100, stepEvent.progress_pct ?? 0)}%` }}
            />
          </div>
        </div>
      )}

      {/* 6-Stage Stepper */}
      <div className="mt-3.5 grid grid-cols-2 gap-1.5 sm:grid-cols-3 lg:grid-cols-6">
        {stageOrder.map((st) => {
          const info = stageState.get(st.id);
          const status = info?.status ?? "pending";
          return (
            <div
              key={st.id}
              className={`rounded-lg border px-2.5 py-2 text-[11px] transition ${
                status === "running"
                  ? "border-amber-500/50 bg-amber-500/10 text-amber-200"
                  : status === "completed"
                    ? "border-emerald-500/30 bg-emerald-500/[0.06] text-emerald-200"
                    : status === "failed"
                      ? "border-rose-500/40 bg-rose-500/10 text-rose-200"
                      : "border-slate-800/80 bg-[#090b10]/70 text-slate-500"
              }`}
            >
              <div className="flex items-center gap-1.5">
                {status === "running" ? (
                  <Loader2 className="h-3 w-3 shrink-0 animate-spin text-amber-400" />
                ) : status === "completed" ? (
                  <CheckCircle2 className="h-3 w-3 shrink-0 text-emerald-400" />
                ) : status === "failed" ? (
                  <XCircle className="h-3 w-3 shrink-0 text-rose-400" />
                ) : (
                  <Circle className="h-3 w-3 shrink-0 text-slate-600" />
                )}
                <span className="truncate font-medium">{st.label}</span>
              </div>
              <div className="mt-1 font-mono text-[10px] opacity-80 tabular-nums">
                {info?.durationMs !== null && info?.durationMs !== undefined
                  ? formatDuration(info.durationMs)
                  : status === "running"
                    ? "en curso"
                    : "pendiente"}
              </div>
            </div>
          );
        })}
      </div>
    </div>
  );
}
