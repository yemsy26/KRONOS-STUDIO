import { BookOpen, Film, Image as ImageIcon, Loader2, Sparkles, Trash2, User, X } from "lucide-react";
import { useCallback, useEffect, useState } from "react";
import { api } from "../api";
import type { SeriesEntityRecord, SeriesEpisodeRecord } from "../types";

interface SeriesBibleDrawerProps {
  onClose: () => void;
  onInsertPrompt: (snippet: string) => void;
}

export function SeriesBibleDrawer({ onClose, onInsertPrompt }: SeriesBibleDrawerProps) {
  const [tab, setTab] = useState<"entities" | "seasons">("entities");
  const [entities, setEntities] = useState<SeriesEntityRecord[]>([]);
  const [episodes, setEpisodes] = useState<SeriesEpisodeRecord[]>([]);
  const [loading, setLoading] = useState(true);
  const [busyKey, setBusyKey] = useState<string | null>(null);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [ents, eps] = await Promise.all([
        api.listSeriesEntities(),
        api.listSeriesEpisodes(),
      ]);
      setEntities(ents);
      setEpisodes(eps);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadAll();
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onClose();
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [loadAll, onClose]);

  const handleDeleteEntity = async (slug: string) => {
    setBusyKey(`ent:${slug}`);
    try {
      await api.deleteSeriesEntity(slug);
      setEntities((prev) => prev.filter((e) => e.slug !== slug));
    } finally {
      setBusyKey(null);
    }
  };

  const handleDeleteSeason = async (seriesSlug: string) => {
    setBusyKey(`ep:${seriesSlug}`);
    try {
      await api.deleteSeriesEpisodes(seriesSlug);
      setEpisodes((prev) => prev.filter((e) => e.series_slug !== seriesSlug));
    } finally {
      setBusyKey(null);
    }
  };

  // Group episodes by series_slug for clean season cards
  const seasons = Array.from(
    episodes.reduce((map, ep) => {
      const list = map.get(ep.series_slug) ?? [];
      list.push(ep);
      map.set(ep.series_slug, list);
      return map;
    }, new Map<string, SeriesEpisodeRecord[]>()),
  ).map(([slug, list]) => {
    const ordered = [...list].sort((a, b) => a.episode_number - b.episode_number);
    return {
      slug,
      title: ordered[0]?.series_title ?? slug,
      latest: ordered[ordered.length - 1],
      count: ordered.length,
      nextNumber: (ordered[ordered.length - 1]?.episode_number ?? ordered.length) + 1,
    };
  });

  return (
    <div
      className="fixed inset-0 z-50 flex justify-end bg-black/60 backdrop-blur-[2px]"
      onClick={onClose}
    >
      <aside
        className="flex h-full w-full max-w-md flex-col border-l border-slate-800 bg-[#0d1017] shadow-2xl"
        onClick={(e) => e.stopPropagation()}
      >
        <div className="flex items-center justify-between border-b border-slate-800/80 px-5 py-3.5">
          <div className="flex items-center gap-2">
            <BookOpen className="h-4 w-4 text-amber-400" />
            <h2 className="text-sm font-semibold text-slate-100">Biblia de Serie</h2>
          </div>
          <button
            type="button"
            onClick={onClose}
            className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
            aria-label="Cerrar Biblia de Serie"
          >
            <X className="h-4 w-4" />
          </button>
        </div>

        {/* Compact Tabs */}
        <div className="flex gap-1 border-b border-slate-800/80 px-5 py-2.5">
          <button
            type="button"
            onClick={() => setTab("entities")}
            className={`flex-1 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              tab === "entities"
                ? "bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Personajes y Escenarios ({entities.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("seasons")}
            className={`flex-1 rounded-lg px-3 py-1.5 text-xs font-medium transition ${
              tab === "seasons"
                ? "bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Temporadas ({seasons.length})
          </button>
        </div>

        <div className="flex-1 overflow-y-auto p-4">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-xs text-slate-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-amber-400" />
              Cargando Biblia de Serie...
            </div>
          ) : tab === "entities" ? (
            entities.length === 0 ? (
              <div className="rounded-xl border border-slate-800/80 bg-[#090b10] p-5 text-center text-xs text-slate-400">
                <p className="font-medium text-slate-300">Sin personajes ni escenarios guardados</p>
                <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                  Se guardan solos al crear un tutorial con presentador o escribiendo
                  <span className="text-amber-300"> &ldquo;Guarda este personaje como Nombre&rdquo;</span>.
                </p>
              </div>
            ) : (
              <div className="space-y-3">
                {entities.map((ent) => {
                  const isChar = ent.kind === "character";
                  return (
                    <div
                      key={ent.id}
                      className="flex gap-3 rounded-xl border border-slate-800/90 bg-[#10141d] p-3"
                    >
                      <div className="h-16 w-16 shrink-0 overflow-hidden rounded-lg border border-slate-700/70 bg-slate-900">
                        {ent.image_url ? (
                          <img
                            src={ent.image_url}
                            alt={ent.name}
                            className="h-full w-full object-cover object-top"
                          />
                        ) : (
                          <div className="flex h-full w-full items-center justify-center text-slate-600">
                            {isChar ? <User className="h-6 w-6" /> : <ImageIcon className="h-6 w-6" />}
                          </div>
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <p className="truncate text-xs font-semibold text-slate-100">{ent.name}</p>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                              isChar
                                ? "bg-amber-500/15 text-amber-300"
                                : "bg-sky-500/15 text-sky-300"
                            }`}
                          >
                            {isChar ? "Presentador" : "Escenario"}
                          </span>
                        </div>
                        <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">
                          {ent.visual_prompt_en || "Referencia visual guardada"}
                        </p>
                        <div className="mt-2 flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              onInsertPrompt(
                                isChar
                                  ? `Haz un tutorial con ${ent.name} explicando `
                                  : `Haz un video en el escenario ${ent.name} explicando `,
                              );
                              onClose();
                            }}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                          >
                            <Sparkles className="h-3 w-3" />
                            Usar en chat
                          </button>
                          <button
                            type="button"
                            disabled={busyKey === `ent:${ent.slug}`}
                            onClick={() => void handleDeleteEntity(ent.slug)}
                            className="ml-auto rounded-md p-1.5 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40"
                            title="Eliminar de la Biblia de Serie"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    </div>
                  );
                })}
              </div>
            )
          ) : seasons.length === 0 ? (
            <div className="rounded-xl border border-slate-800/80 bg-[#090b10] p-5 text-center text-xs text-slate-400">
              <p className="font-medium text-slate-300">Aún no hay temporadas registradas</p>
              <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                Cada tutorial o mini serie se registra automáticamente para continuarlo diciendo
                <span className="text-amber-300"> &ldquo;Haz el episodio 2 de esta serie&rdquo;</span>.
              </p>
            </div>
          ) : (
            <div className="space-y-3">
              {seasons.map((s) => (
                <div
                  key={s.slug}
                  className="rounded-xl border border-slate-800/90 bg-[#10141d] p-3.5"
                >
                  <div className="flex items-start justify-between gap-2">
                    <div className="min-w-0">
                      <p className="truncate text-xs font-semibold text-slate-100">{s.title}</p>
                      <p className="mt-0.5 text-[11px] text-slate-400">
                        {s.count} {s.count === 1 ? "episodio" : "episodios"} · {s.latest.aspect_ratio}
                        {s.latest.presenter_slug ? ` · ${s.latest.presenter_slug.replace(/_/g, " ")}` : ""}
                      </p>
                    </div>
                    <button
                      type="button"
                      disabled={busyKey === `ep:${s.slug}`}
                      onClick={() => void handleDeleteSeason(s.slug)}
                      className="rounded-md p-1 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40"
                      title="Borrar historial de esta temporada"
                    >
                      <Trash2 className="h-3.5 w-3.5" />
                    </button>
                  </div>
                  {s.latest.episode_title && (
                    <p className="mt-2 truncate text-[11px] text-slate-400">
                      Último: Ep {s.latest.episode_number} — {s.latest.episode_title}
                    </p>
                  )}
                  <button
                    type="button"
                    onClick={() => {
                      onInsertPrompt(
                        `Haz el episodio ${s.nextNumber} de la serie ${s.title} explicando `,
                      );
                      onClose();
                    }}
                    className="mt-2.5 inline-flex items-center gap-1.5 rounded-md border border-fuchsia-500/35 bg-fuchsia-500/10 px-2.5 py-1 text-[11px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/20"
                  >
                    <Film className="h-3 w-3" />
                    Preparar Episodio {s.nextNumber}
                  </button>
                </div>
              ))}
            </div>
          )}
        </div>
      </aside>
    </div>
  );
}
