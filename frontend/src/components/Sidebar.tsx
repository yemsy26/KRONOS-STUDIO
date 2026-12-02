import { Check, Film, Image as ImageIcon, Pencil, Plus, Search, Trash2, X } from "lucide-react";
import { useState } from "react";
import { formatRelativeTime } from "../api";
import type { ChatSummary, GenerationProfile } from "../types";

interface SidebarProps {
  chats: ChatSummary[];
  activeChatId: string | null;
  searchQuery: string;
  profiles: GenerationProfile[];
  busyChatId: string | null;
  onSearchChange: (q: string) => void;
  onSelectChat: (chatId: string) => void;
  onCreateChat: () => void;
  onRenameChat: (chatId: string, newTitle: string) => Promise<void>;
  onDeleteChat: (chatId: string) => Promise<void>;
}

export function Sidebar({
  chats,
  activeChatId,
  searchQuery,
  profiles,
  busyChatId,
  onSearchChange,
  onSelectChat,
  onCreateChat,
  onRenameChat,
  onDeleteChat,
}: SidebarProps) {
  const [editingId, setEditingId] = useState<string | null>(null);
  const [editDraft, setEditDraft] = useState("");
  const [confirmDeleteId, setConfirmDeleteId] = useState<string | null>(null);

  const profileLabel = (id: string) =>
    id === "auto" ? "Auto" : (profiles.find((p) => p.id === id)?.short_label ?? id);

  const commitRename = async (chatId: string) => {
    const trimmed = editDraft.trim();
    if (trimmed) {
      await onRenameChat(chatId, trimmed);
    }
    setEditingId(null);
  };

  return (
    <aside className="flex h-full w-72 shrink-0 flex-col border-r border-slate-800/80 bg-[#0d1017]">
      {/* Brand header */}
      <div className="flex items-center justify-between border-b border-slate-800/80 px-4 py-3.5">
        <div className="flex items-center gap-2.5">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-amber-400 to-amber-600 text-slate-950 shadow-sm shadow-amber-500/20">
            <ImageIcon className="h-4 w-4 stroke-[2.4]" />
          </div>
          <div>
            <div className="flex items-center gap-1.5">
              <span className="text-sm font-semibold tracking-wide text-slate-100">
                KRONOS STUDIO
              </span>
              <span className="rounded bg-amber-500/15 px-1.5 py-0.5 text-[10px] font-semibold tracking-wider text-amber-300 ring-1 ring-amber-500/30">
                V1
              </span>
            </div>
            <p className="text-[11px] text-slate-400">FLUX.1 Kontext · Local</p>
          </div>
        </div>
      </div>

      {/* Create & Search */}
      <div className="space-y-2.5 border-b border-slate-800/70 p-3">
        <button
          type="button"
          onClick={onCreateChat}
          className="flex w-full items-center justify-center gap-2 rounded-lg bg-amber-500 px-3 py-2 text-xs font-semibold text-slate-950 transition hover:bg-amber-400 active:scale-[0.99]"
        >
          <Plus className="h-4 w-4 stroke-[2.5]" />
          Nuevo chat de estudio
        </button>

        <div className="relative">
          <Search className="pointer-events-none absolute top-1/2 left-2.5 h-3.5 w-3.5 -translate-y-1/2 text-slate-500" />
          <input
            type="text"
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
            placeholder="Buscar hilos guardados..."
            className="w-full rounded-lg border border-slate-800 bg-[#090b10] py-1.5 pr-7 pl-8 text-xs text-slate-200 placeholder-slate-500 outline-none transition focus:border-amber-500/60"
          />
          {searchQuery && (
            <button
              type="button"
              onClick={() => onSearchChange("")}
              className="absolute top-1/2 right-2 -translate-y-1/2 text-slate-500 hover:text-slate-300"
              aria-label="Limpiar búsqueda"
            >
              <X className="h-3.5 w-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Persistent Chat List */}
      <div className="flex-1 space-y-1 overflow-y-auto p-2">
        {chats.length === 0 ? (
          <div className="px-3 py-8 text-center text-xs text-slate-500">
            {searchQuery
              ? "Ningún hilo coincide con tu búsqueda."
              : "Aún no hay chats guardados."}
          </div>
        ) : (
          chats.map((chat) => {
            const isActive = chat.id === activeChatId;
            const isEditing = editingId === chat.id;
            const isConfirmingDelete = confirmDeleteId === chat.id;
            const isRunning = busyChatId === chat.id;

            return (
              <div
                key={chat.id}
                onClick={() => {
                  if (!isEditing && !isConfirmingDelete) onSelectChat(chat.id);
                }}
                className={`group relative cursor-pointer rounded-lg border px-3 py-2.5 transition ${
                  isActive
                    ? "border-amber-500/40 bg-amber-500/[0.08]"
                    : "border-transparent bg-transparent hover:border-slate-800 hover:bg-slate-800/40"
                }`}
              >
                {isEditing ? (
                  <div
                    className="flex items-center gap-1"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <input
                      autoFocus
                      value={editDraft}
                      onChange={(e) => setEditDraft(e.target.value)}
                      onKeyDown={(e) => {
                        if (e.key === "Enter") void commitRename(chat.id);
                        if (e.key === "Escape") setEditingId(null);
                      }}
                      className="min-w-0 flex-1 rounded border border-amber-500/60 bg-[#090b10] px-2 py-1 text-xs text-slate-100 outline-none"
                    />
                    <button
                      type="button"
                      onClick={() => void commitRename(chat.id)}
                      className="rounded p-1 text-emerald-400 hover:bg-emerald-500/15"
                      title="Guardar nombre"
                    >
                      <Check className="h-3.5 w-3.5" />
                    </button>
                    <button
                      type="button"
                      onClick={() => setEditingId(null)}
                      className="rounded p-1 text-slate-400 hover:bg-slate-700/60"
                      title="Cancelar"
                    >
                      <X className="h-3.5 w-3.5" />
                    </button>
                  </div>
                ) : isConfirmingDelete ? (
                  <div
                    className="flex items-center justify-between gap-2 text-xs"
                    onClick={(e) => e.stopPropagation()}
                  >
                    <span className="text-rose-300">¿Eliminar hilo?</span>
                    <div className="flex items-center gap-1">
                      <button
                        type="button"
                        onClick={() => {
                          setConfirmDeleteId(null);
                          void onDeleteChat(chat.id);
                        }}
                        className="rounded bg-rose-500/20 px-2 py-0.5 text-[11px] font-medium text-rose-200 ring-1 ring-rose-500/40 hover:bg-rose-500/30"
                      >
                        Borrar
                      </button>
                      <button
                        type="button"
                        onClick={() => setConfirmDeleteId(null)}
                        className="rounded px-1.5 py-0.5 text-[11px] text-slate-400 hover:bg-slate-800"
                      >
                        No
                      </button>
                    </div>
                  </div>
                ) : (
                  <>
                    <div className="flex items-start justify-between gap-2">
                      <div className="flex min-w-0 items-center gap-1.5">
                        {isRunning && (
                          <span className="h-2 w-2 shrink-0 animate-pulse rounded-full bg-amber-400" />
                        )}
                        <span className="truncate text-xs font-medium text-slate-100">
                          {chat.title}
                        </span>
                      </div>
                      <div
                        className="flex shrink-0 items-center gap-0.5 opacity-0 transition group-hover:opacity-100"
                        onClick={(e) => e.stopPropagation()}
                      >
                        <button
                          type="button"
                          onClick={() => {
                            setEditingId(chat.id);
                            setEditDraft(chat.title);
                            setConfirmDeleteId(null);
                          }}
                          className="rounded p-1 text-slate-400 hover:bg-slate-700/70 hover:text-slate-100"
                          title="Renombrar chat"
                        >
                          <Pencil className="h-3 w-3" />
                        </button>
                        <button
                          type="button"
                          disabled={isRunning}
                          onClick={() => {
                            setConfirmDeleteId(chat.id);
                            setEditingId(null);
                          }}
                          className="rounded p-1 text-slate-400 hover:bg-rose-500/20 hover:text-rose-300 disabled:opacity-30"
                          title="Eliminar chat"
                        >
                          <Trash2 className="h-3 w-3" />
                        </button>
                      </div>
                    </div>

                    <div className="mt-1.5 flex items-center justify-between text-[10px] text-slate-500">
                      <span className="rounded bg-slate-800/80 px-1.5 py-0.5 text-slate-400">
                        {profileLabel(chat.profile_id)}
                      </span>
                      <span className="tabular-nums">
                        {chat.generation_count ?? 0} img · {formatRelativeTime(chat.updated_at)}
                      </span>
                    </div>
                  </>
                )}
              </div>
            );
          })
        )}
      </div>

      {/* Modality Footer (V1 Image active, V2 Video prepared) */}
      <div className="border-t border-slate-800/80 p-3">
        <div className="grid grid-cols-2 gap-1.5 rounded-lg bg-[#090b10] p-1 ring-1 ring-slate-800/80">
          <div className="flex items-center justify-center gap-1.5 rounded-md bg-slate-800/90 py-1.5 text-[11px] font-medium text-amber-300">
            <ImageIcon className="h-3.5 w-3.5" />
            Imagen V1
          </div>
          <div
            className="flex cursor-not-allowed items-center justify-center gap-1.5 rounded-md py-1.5 text-[11px] text-slate-500"
            title="Arquitectura preparada para fase futura (V2)"
          >
            <Film className="h-3.5 w-3.5" />
            Video V2
          </div>
        </div>
      </div>
    </aside>
  );
}
