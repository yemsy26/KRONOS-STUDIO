import { BookOpen, Check, Cpu, FolderOpen, HardDrive, Pencil, RefreshCw, Trash, X } from "lucide-react";
import { useState } from "react";
import type { ChatSummary, SystemStatus, TelemetryPayload } from "../types";

interface StudioHeaderProps {
  activeChat: ChatSummary | null;
  systemStatus: SystemStatus | null;
  telemetry: TelemetryPayload | null;
  isGenerating: boolean;
  isFreeingVram: boolean;
  onRenameChat: (chatId: string, title: string) => Promise<void>;
  onFreeVram: () => Promise<void>;
  onRefreshStatus: () => Promise<void>;
  onOpenSeriesBible: () => void;
  onOpenOutputsFolder: () => Promise<void>;
}

export function StudioHeader({
  activeChat,
  systemStatus,
  telemetry,
  isGenerating,
  isFreeingVram,
  onRenameChat,
  onFreeVram,
  onRefreshStatus,
  onOpenSeriesBible,
  onOpenOutputsFolder,
}: StudioHeaderProps) {
  const [editingTitle, setEditingTitle] = useState(false);
  const [draft, setDraft] = useState("");

  const gpu = telemetry?.gpu ?? systemStatus?.telemetry.gpu;
  const ram = telemetry?.ram ?? systemStatus?.telemetry.ram;
  const owner = telemetry?.vram_owner ?? systemStatus?.vram_owner ?? "idle";

  const vramPct =
    gpu && gpu.vram_total_mb > 0
      ? Math.min(100, Math.round((gpu.vram_used_mb / gpu.vram_total_mb) * 100))
      : 0;
  const ramPct = ram ? Math.round(ram.ram_percent) : 0;

  const vramBarColor =
    vramPct >= 82 ? "bg-rose-500" : vramPct >= 55 ? "bg-amber-400" : "bg-emerald-400";
  const ramBarColor =
    ramPct >= 85 ? "bg-rose-500" : ramPct >= 65 ? "bg-amber-400" : "bg-sky-400";

  const ownerBadge =
    owner === "llm"
      ? { label: "Cerebro LLM", cls: "bg-sky-500/15 text-sky-300 ring-sky-500/30" }
      : owner === "comfyui"
        ? { label: "ComfyUI GPU", cls: "bg-amber-500/15 text-amber-300 ring-amber-500/30" }
        : { label: "GPU Libre", cls: "bg-emerald-500/15 text-emerald-300 ring-emerald-500/30" };

  const commitTitle = async () => {
    if (activeChat && draft.trim()) {
      await onRenameChat(activeChat.id, draft.trim());
    }
    setEditingTitle(false);
  };

  return (
    <header className="flex flex-wrap items-center justify-between gap-3 border-b border-slate-800/80 bg-[#0d1017]/95 px-5 py-2.5 backdrop-blur">
      {/* Active Chat Title */}
      <div className="flex min-w-0 items-center gap-2">
        {activeChat ? (
          editingTitle ? (
            <div className="flex items-center gap-1.5">
              <input
                autoFocus
                value={draft}
                onChange={(e) => setDraft(e.target.value)}
                onKeyDown={(e) => {
                  if (e.key === "Enter") void commitTitle();
                  if (e.key === "Escape") setEditingTitle(false);
                }}
                className="w-64 rounded-md border border-amber-500/60 bg-[#090b10] px-2.5 py-1 text-sm font-medium text-slate-100 outline-none"
              />
              <button
                type="button"
                onClick={() => void commitTitle()}
                className="rounded p-1 text-emerald-400 hover:bg-emerald-500/15"
              >
                <Check className="h-4 w-4" />
              </button>
              <button
                type="button"
                onClick={() => setEditingTitle(false)}
                className="rounded p-1 text-slate-400 hover:bg-slate-800"
              >
                <X className="h-4 w-4" />
              </button>
            </div>
          ) : (
            <button
              type="button"
              onClick={() => {
                setDraft(activeChat.title);
                setEditingTitle(true);
              }}
              className="group flex items-center gap-2 rounded-md px-1.5 py-1 text-left transition hover:bg-slate-800/60"
              title="Clic para renombrar este chat"
            >
              <h1 className="max-w-xs truncate text-sm font-semibold text-slate-100">
                {activeChat.title}
              </h1>
              <Pencil className="h-3.5 w-3.5 text-slate-500 opacity-0 transition group-hover:opacity-100" />
            </button>
          )
        ) : (
          <h1 className="text-sm font-semibold text-slate-400">Sin hilo seleccionado</h1>
        )}

        <span
          className={`hidden items-center gap-1 rounded-full px-2 py-0.5 text-[11px] font-medium ring-1 sm:inline-flex ${ownerBadge.cls}`}
        >
          <span className="h-1.5 w-1.5 rounded-full bg-current" />
          {ownerBadge.label}
        </span>
      </div>

      {/* Live Hardware Telemetry & Engine Status */}
      <div className="flex flex-wrap items-center gap-3">
        {/* Engine indicators */}
        <div className="hidden items-center gap-2 rounded-lg border border-slate-800/80 bg-[#090b10] px-2.5 py-1 text-[11px] xl:flex">
          <EngineDot label="LM Studio" online={systemStatus?.engines.lmstudio.online} />
          <span className="text-slate-700">·</span>
          <EngineDot label="Ollama" online={systemStatus?.engines.ollama.online} />
          <span className="text-slate-700">·</span>
          <EngineDot label="ComfyUI" online={systemStatus?.engines.comfyui.online} standby />
        </div>

        {/* VRAM Bar */}
        {gpu?.available && (
          <div className="flex items-center gap-2 rounded-lg border border-slate-800/80 bg-[#090b10] px-2.5 py-1.5">
            <Cpu className="h-3.5 w-3.5 text-amber-400" />
            <div className="w-28">
              <div className="flex justify-between text-[10px] leading-none">
                <span className="font-medium text-slate-300">VRAM</span>
                <span className="tabular-nums text-slate-400">
                  {(gpu.vram_used_mb / 1024).toFixed(1)}/{(gpu.vram_total_mb / 1024).toFixed(1)} GB
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${vramBarColor}`}
                  style={{ width: `${vramPct}%` }}
                />
              </div>
            </div>
          </div>
        )}

        {/* RAM Bar */}
        {ram && (
          <div className="hidden items-center gap-2 rounded-lg border border-slate-800/80 bg-[#090b10] px-2.5 py-1.5 md:flex">
            <HardDrive className="h-3.5 w-3.5 text-sky-400" />
            <div className="w-28">
              <div className="flex justify-between text-[10px] leading-none">
                <span className="font-medium text-slate-300">RAM</span>
                <span className="tabular-nums text-slate-400">
                  {(ram.ram_available_mb / 1024).toFixed(1)} GB libre
                </span>
              </div>
              <div className="mt-1 h-1.5 w-full overflow-hidden rounded-full bg-slate-800">
                <div
                  className={`h-full rounded-full transition-all duration-500 ${ramBarColor}`}
                  style={{ width: `${ramPct}%` }}
                />
              </div>
            </div>
          </div>
        )}

        {/* Controls */}
        <div className="flex items-center gap-1.5">
          <button
            type="button"
            onClick={() => void onOpenOutputsFolder()}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-sky-500/50 hover:bg-sky-500/10 hover:text-sky-200"
            title="Abrir la carpeta local de videos e imágenes organizados por fecha y tipo"
          >
            <FolderOpen className="h-3.5 w-3.5 text-sky-400" />
            Salidas
          </button>
          <button
            type="button"
            onClick={onOpenSeriesBible}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-amber-500/50 hover:bg-amber-500/10 hover:text-amber-200"
            title="Ver personajes, escenarios y temporadas guardadas en la Biblia de Serie"
          >
            <BookOpen className="h-3.5 w-3.5 text-amber-400" />
            Biblia
          </button>
          <button
            type="button"
            disabled={isGenerating || isFreeingVram}
            onClick={() => void onFreeVram()}
            className="flex items-center gap-1.5 rounded-lg border border-slate-700/80 bg-slate-800/70 px-2.5 py-1.5 text-[11px] font-medium text-slate-200 transition hover:border-emerald-500/50 hover:bg-emerald-500/10 hover:text-emerald-200 disabled:cursor-not-allowed disabled:opacity-40"
            title="Descargar modelos de LM Studio, Ollama y ComfyUI para dejar la GPU limpia"
          >
            <Trash className="h-3.5 w-3.5" />
            {isFreeingVram ? "Liberando..." : "Liberar VRAM"}
          </button>
          <button
            type="button"
            onClick={() => void onRefreshStatus()}
            className="rounded-lg border border-slate-800 bg-[#090b10] p-1.5 text-slate-400 transition hover:border-slate-700 hover:text-slate-200"
            title="Actualizar estado de motores y modelos"
          >
            <RefreshCw className="h-3.5 w-3.5" />
          </button>
        </div>
      </div>
    </header>
  );
}

function EngineDot({
  label,
  online,
  standby = false,
}: {
  label: string;
  online?: boolean;
  standby?: boolean;
}) {
  const color = online
    ? "bg-emerald-400"
    : standby
      ? "bg-amber-400/70"
      : "bg-slate-600";
  return (
    <span
      className="flex items-center gap-1.5 text-slate-300"
      title={online ? `${label}: Activo` : standby ? `${label}: Auto-arranque bajo demanda` : `${label}: Inactivo`}
    >
      <span className={`h-1.5 w-1.5 rounded-full ${color}`} />
      {label}
    </span>
  );
}
