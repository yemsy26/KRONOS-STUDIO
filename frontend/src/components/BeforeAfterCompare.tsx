import { Columns2, Eye, SlidersHorizontal } from "lucide-react";
import { useState } from "react";

interface BeforeAfterCompareProps {
  beforeUrl: string;
  afterUrl: string;
  onInspectUrl: (url: string) => void;
}

export function BeforeAfterCompare({
  beforeUrl,
  afterUrl,
  onInspectUrl,
}: BeforeAfterCompareProps) {
  const [viewMode, setViewMode] = useState<"slider" | "after" | "side">("slider");
  const [splitPct, setSplitPct] = useState(50);

  return (
    <div className="space-y-2">
      <div className="flex items-center justify-between">
        <span className="text-[11px] font-medium text-amber-300/90">
          Comparación Antes / Después (FLUX.1 Kontext Edit)
        </span>
        <div className="inline-flex rounded-lg border border-slate-800 bg-[#090b10] p-0.5 text-[11px]">
          <button
            type="button"
            onClick={() => setViewMode("slider")}
            className={`flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
              viewMode === "slider"
                ? "bg-slate-800 text-amber-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <SlidersHorizontal className="h-3 w-3" />
            Deslizador
          </button>
          <button
            type="button"
            onClick={() => setViewMode("side")}
            className={`flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
              viewMode === "side"
                ? "bg-slate-800 text-amber-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Columns2 className="h-3 w-3" />
            Lado a lado
          </button>
          <button
            type="button"
            onClick={() => setViewMode("after")}
            className={`flex items-center gap-1 rounded-md px-2 py-0.5 transition ${
              viewMode === "after"
                ? "bg-slate-800 text-amber-300"
                : "text-slate-400 hover:text-slate-200"
            }`}
          >
            <Eye className="h-3 w-3" />
            Resultado
          </button>
        </div>
      </div>

      {viewMode === "slider" && (
        <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#090b10] select-none">
          <img
            src={afterUrl}
            alt="Resultado editado"
            className="block max-h-[540px] w-full object-contain"
          />
          <div
            className="pointer-events-none absolute inset-0 overflow-hidden"
            style={{ clipPath: `inset(0 ${100 - splitPct}% 0 0)` }}
          >
            <img
              src={beforeUrl}
              alt="Imagen original"
              className="block h-full w-full object-contain"
            />
          </div>
          {/* Divider line */}
          <div
            className="pointer-events-none absolute inset-y-0 w-0.5 bg-amber-400 shadow-[0_0_10px_rgba(251,191,36,0.9)]"
            style={{ left: `${splitPct}%` }}
          >
            <div className="absolute top-1/2 left-1/2 flex h-7 w-7 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-amber-300 bg-slate-950/90 text-[10px] font-bold text-amber-300 shadow">
              ↔
            </div>
          </div>

          <span className="pointer-events-none absolute top-2.5 left-2.5 rounded bg-slate-950/80 px-2 py-0.5 text-[10px] font-semibold text-slate-200 ring-1 ring-slate-700/80">
            ANTES
          </span>
          <span className="pointer-events-none absolute top-2.5 right-2.5 rounded bg-amber-500/90 px-2 py-0.5 text-[10px] font-semibold text-slate-950">
            DESPUÉS
          </span>

          <input
            type="range"
            min={0}
            max={100}
            value={splitPct}
            onChange={(e) => setSplitPct(Number(e.target.value))}
            aria-label="Comparar antes y después"
            className="absolute inset-0 h-full w-full cursor-ew-resize opacity-0"
          />
        </div>
      )}

      {viewMode === "side" && (
        <div className="grid grid-cols-2 gap-2">
          <div className="relative overflow-hidden rounded-xl border border-slate-800 bg-[#090b10]">
            <span className="absolute top-2 left-2 rounded bg-slate-950/80 px-2 py-0.5 text-[10px] font-semibold text-slate-200">
              ANTES
            </span>
            <img
              src={beforeUrl}
              alt="Original"
              onClick={() => onInspectUrl(beforeUrl)}
              className="max-h-[420px] w-full cursor-zoom-in object-contain"
            />
          </div>
          <div className="relative overflow-hidden rounded-xl border border-amber-500/30 bg-[#090b10]">
            <span className="absolute top-2 left-2 rounded bg-amber-500 px-2 py-0.5 text-[10px] font-semibold text-slate-950">
              DESPUÉS
            </span>
            <img
              src={afterUrl}
              alt="Resultado editado"
              onClick={() => onInspectUrl(afterUrl)}
              className="max-h-[420px] w-full cursor-zoom-in object-contain"
            />
          </div>
        </div>
      )}

      {viewMode === "after" && (
        <div className="overflow-hidden rounded-xl border border-slate-800 bg-[#090b10]">
          <img
            src={afterUrl}
            alt="Resultado editado"
            onClick={() => onInspectUrl(afterUrl)}
            className="max-h-[540px] w-full cursor-zoom-in object-contain"
          />
        </div>
      )}
    </div>
  );
}
