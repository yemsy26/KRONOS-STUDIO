import { Download, Loader2 } from "lucide-react";
import { useState } from "react";
import { api } from "../api";
import type { AssetRecord, ExportRecord } from "../types";

const options: Record<string, string> = {
  vertical: "Reels · TikTok · Shorts (9:16)",
  feed: "Instagram · Facebook (4:5)",
  square: "Cuadrado (1:1)",
  landscape: "YouTube · Horizontal (16:9)",
  web: "Web · Tamaño reducido",
};

export function ExportOptions({ asset, params }: { asset: AssetRecord; params: Record<string, unknown> }) {
  const [copies, setCopies] = useState<ExportRecord[]>(Array.isArray(params.exports) ? params.exports : []);
  const pending = Array.isArray(params.export_errors)
    ? params.export_errors.filter((id) => !copies.some((copy) => copy.profile === id))
    : [];
  const [profile, setProfile] = useState<string>(pending[0] ?? (asset.asset_type === "video" ? "vertical" : "web"));
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState("");

  async function prepare() {
    setBusy(true);
    setError("");
    try {
      const item = await api.prepareExport(asset, profile);
      setCopies((prev) => [item, ...prev.filter((copy) => copy.profile !== item.profile)]);
    } catch (err) {
      setError(err instanceof Error ? err.message : "No se pudo preparar la copia.");
    } finally {
      setBusy(false);
    }
  }

  return (
    <section className="mt-3 space-y-2 border-t border-slate-800 pt-3 text-xs" aria-label="Exportación local">
      <div className="flex flex-wrap items-center gap-2">
        <label className="flex flex-wrap items-center gap-2 text-slate-300">
          Exportar para
          <select
            value={profile}
            disabled={busy}
            onChange={(e) => setProfile(e.target.value)}
            className="rounded-lg border border-slate-700 bg-[#090b10] px-2 py-1.5 text-slate-200"
          >
            {Object.entries(options).map(([id, text]) => <option key={id} value={id}>{text}</option>)}
          </select>
        </label>
        <button type="button" disabled={busy} onClick={prepare}
          className="inline-flex items-center gap-1 rounded-lg bg-emerald-500/15 px-3 py-1.5 text-emerald-200 hover:bg-emerald-500/25 disabled:opacity-60">
          {busy && <Loader2 className="h-3 w-3 animate-spin" />}
          {busy ? "Preparando…" : "Preparar copia"}
        </button>
      </div>
      <div className="flex flex-wrap gap-2" aria-live="polite">
        {copies.map((copy) => (
          <a key={copy.profile} href={copy.url} download
            className="inline-flex flex-wrap items-center gap-1.5 rounded-lg border border-emerald-500/30 px-2 py-1.5 text-emerald-200 hover:bg-emerald-500/10">
            <Download className="h-3.5 w-3.5" />
            {copy.label} · {copy.format} · {copy.width}×{copy.height} ·{" "}
            {copy.size_bytes < 1e6 ? Math.ceil(copy.size_bytes / 1000) + " KB" : (copy.size_bytes / 1e6).toFixed(1) + " MB"}
          </a>
        ))}
      </div>
      {pending.length > 0 && <p className="text-amber-300">Puedes reintentar la exportación para {pending.map((p) => options[p]).join(", ")}. El original sigue disponible.</p>}
      {params.export_cancelled === true && <p className="text-amber-300">Exportación interrumpida. Se conservó el original.</p>}
      {error && <p role="alert" className="text-amber-300">{error}</p>}
    </section>
  );
}
