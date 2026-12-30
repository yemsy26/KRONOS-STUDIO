import {
  BookOpen,
  Calendar,
  Check,
  Copy,
  Download,
  Film,
  Image as ImageIcon,
  Loader2,
  Mic,
  Pencil,
  Plus,
  RotateCcw,
  Sparkles,
  Square,
  Trash2,
  Upload,
  User,
  Volume2,
  Wand2,
  X,
} from "lucide-react";
import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "../api";
import type {
  CreatorPresetsPayload,
  DailyShowrunnerState,
  LoraTrainingStatus,
  SeriesEntityRecord,
  SeriesEpisodeRecord,
  SeriesVoiceRecord,
} from "../types";

interface SeriesBibleDrawerProps {
  onClose: () => void;
  onInsertPrompt: (snippet: string) => void;
  loraTrainingStatus?: LoraTrainingStatus | null;
  onStartLoraTraining?: (slug: string, checkpointName?: string, steps?: number) => void;
  onCancelLoraTraining?: () => void;
}

type DrawerTab = "entities" | "voices" | "daily" | "seasons";
type VoiceCreateMode = "record" | "upload" | "design";
type GenderOption = "neutral" | "female" | "male";

const SOURCE_LABELS: Record<SeriesVoiceRecord["source_kind"], { label: string; cls: string }> = {
  recorded: { label: "Grabada", cls: "bg-emerald-500/15 text-emerald-300" },
  uploaded: { label: "Subida", cls: "bg-sky-500/15 text-sky-300" },
  designed: { label: "Voz IA", cls: "bg-fuchsia-500/15 text-fuchsia-300" },
};

const MAX_RECORD_SECONDS = 14;

export function SeriesBibleDrawer({
  onClose,
  onInsertPrompt,
  loraTrainingStatus = null,
  onStartLoraTraining,
  onCancelLoraTraining,
}: SeriesBibleDrawerProps) {
  const loraBusy = Boolean(
    loraTrainingStatus &&
      (loraTrainingStatus.state === "preparing_dataset" ||
        loraTrainingStatus.state === "training" ||
        loraTrainingStatus.state === "saving"),
  );
  const [tab, setTab] = useState<DrawerTab>("entities");
  const [entities, setEntities] = useState<SeriesEntityRecord[]>([]);
  const [voices, setVoices] = useState<SeriesVoiceRecord[]>([]);
  const [episodes, setEpisodes] = useState<SeriesEpisodeRecord[]>([]);
  const [showrunner, setShowrunner] = useState<DailyShowrunnerState | null>(null);
  const [copiedJson, setCopiedJson] = useState(false);
  const [guideTextEs, setGuideTextEs] = useState(
    "Hola, soy la voz oficial de este canal y hoy te voy a explicar paso a paso cómo funciona esta historia.",
  );
  const [loading, setLoading] = useState(true);
  const [busyKey, setBusyKey] = useState<string | null>(null);
  const [notice, setNotice] = useState<{ kind: "ok" | "err"; text: string } | null>(null);

  // Voice Studio state
  const [voiceMode, setVoiceMode] = useState<VoiceCreateMode>("record");
  const [voiceName, setVoiceName] = useState("");
  const [voiceGender, setVoiceGender] = useState<GenderOption>("neutral");
  const [voiceRefText, setVoiceRefText] = useState("");
  const [voiceDesignDesc, setVoiceDesignDesc] = useState("");
  const [uploadFile, setUploadFile] = useState<File | null>(null);
  const [submittingVoice, setSubmittingVoice] = useState(false);

  // Character Creator & inline Persona/Niche editor state
  const [presets, setPresets] = useState<CreatorPresetsPayload>({
    archetypes: [],
    scenarios: [],
    platforms: ["TikTok", "Reels", "YouTube"],
  });
  const [showNewCharForm, setShowNewCharForm] = useState(false);
  const [newCharName, setNewCharName] = useState("");
  const [newCharGender, setNewCharGender] = useState<GenderOption>("neutral");
  const [newCharArchetype, setNewCharArchetype] = useState("");
  const [newCharNiche, setNewCharNiche] = useState("");
  const [newCharScenario, setNewCharScenario] = useState("cuarto_creador");
  const [newCharPlatform, setNewCharPlatform] = useState("TikTok");
  const [newCharSpeechStyle, setNewCharSpeechStyle] = useState("");
  const [newCharPersonality, setNewCharPersonality] = useState("");
  const [newCharVoiceSlug, setNewCharVoiceSlug] = useState("");
  const [newCharAvatar, setNewCharAvatar] = useState<File | null>(null);
  const [editingSlug, setEditingSlug] = useState<string | null>(null);
  const [editPersonality, setEditPersonality] = useState("");
  const [editArchetype, setEditArchetype] = useState("");
  const [editNiche, setEditNiche] = useState("");
  const [editScenario, setEditScenario] = useState("");
  const [editPlatform, setEditPlatform] = useState("TikTok");
  const [editSpeechStyle, setEditSpeechStyle] = useState("");
  const [avatarBust, setAvatarBust] = useState<Record<string, number>>({});

  // Microphone recorder state
  const [recording, setRecording] = useState(false);
  const [recordSeconds, setRecordSeconds] = useState(0);
  const [recordedBlob, setRecordedBlob] = useState<Blob | null>(null);
  const [recordedUrl, setRecordedUrl] = useState<string | null>(null);

  const mediaRecorderRef = useRef<MediaRecorder | null>(null);
  const mediaStreamRef = useRef<MediaStream | null>(null);
  const chunksRef = useRef<Blob[]>([]);
  const timerRef = useRef<number | null>(null);
  const bibleImportInputRef = useRef<HTMLInputElement | null>(null);
  const onCloseRef = useRef(onClose);
  onCloseRef.current = onClose;

  const stopTracks = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== "inactive") {
      try {
        rec.stop();
      } catch {
        // ignore if already stopped
      }
    }
    if (mediaStreamRef.current) {
      for (const track of mediaStreamRef.current.getTracks()) {
        track.stop();
      }
      mediaStreamRef.current = null;
    }
  }, []);

  const clearRecordedClip = useCallback(() => {
    setRecordedBlob(null);
    setRecordedUrl((prev) => {
      if (prev) URL.revokeObjectURL(prev);
      return null;
    });
    setRecordSeconds(0);
  }, []);

  const loadAll = useCallback(async () => {
    setLoading(true);
    try {
      const [ents, vData, eps, sr, pr] = await Promise.all([
        api.listSeriesEntities(),
        api.listSeriesVoices(),
        api.listSeriesEpisodes(),
        api.getDailyShowrunner().catch(() => null),
        api.getCreatorPresets().catch(() => null),
      ]);
      setEntities(ents);
      setVoices(vData.voices);
      if (vData.guide_text_es) {
        setGuideTextEs(vData.guide_text_es);
        setVoiceRefText((prev) => prev || vData.guide_text_es);
      }
      setEpisodes(eps);
      if (sr) setShowrunner(sr);
      if (pr) setPresets(pr);
    } finally {
      setLoading(false);
    }
  }, []);

  // Fetch Bible data ONCE on drawer mount (never on parent telemetry ticks)
  useEffect(() => {
    void loadAll();
  }, [loadAll]);

  // Escape key closes drawer without re-running data fetch or killing mic recording
  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") onCloseRef.current();
    };
    window.addEventListener("keydown", onKey);
    return () => {
      window.removeEventListener("keydown", onKey);
    };
  }, []);

  // Release microphone tracks ONLY when drawer unmounts
  useEffect(() => {
    return () => {
      stopTracks();
    };
  }, [stopTracks]);

  useEffect(() => {
    return () => {
      if (recordedUrl) URL.revokeObjectURL(recordedUrl);
    };
  }, [recordedUrl]);

  const handleStopRecording = useCallback(() => {
    if (timerRef.current !== null) {
      window.clearInterval(timerRef.current);
      timerRef.current = null;
    }
    const rec = mediaRecorderRef.current;
    if (rec && rec.state !== "inactive") {
      rec.stop();
    } else {
      stopTracks();
    }
    setRecording(false);
  }, [stopTracks]);

  const handleStartRecording = async () => {
    setNotice(null);
    if (!navigator.mediaDevices?.getUserMedia || typeof MediaRecorder === "undefined") {
      setNotice({
        kind: "err",
        text: "Este navegador no permite grabar micrófono. Usa la pestaña Subir.",
      });
      return;
    }
    clearRecordedClip();
    try {
      const stream = await navigator.mediaDevices.getUserMedia({
        audio: {
          echoCancellation: true,
          noiseSuppression: true,
          autoGainControl: true,
        },
      });
      mediaStreamRef.current = stream;
      chunksRef.current = [];
      const mimeType = MediaRecorder.isTypeSupported("audio/webm;codecs=opus")
        ? "audio/webm;codecs=opus"
        : MediaRecorder.isTypeSupported("audio/webm")
          ? "audio/webm"
          : "";
      const recorder = mimeType
        ? new MediaRecorder(stream, { mimeType })
        : new MediaRecorder(stream);
      mediaRecorderRef.current = recorder;

      recorder.ondataavailable = (ev) => {
        if (ev.data && ev.data.size > 0) chunksRef.current.push(ev.data);
      };
      recorder.onstop = () => {
        if (mediaStreamRef.current) {
          for (const track of mediaStreamRef.current.getTracks()) {
            track.stop();
          }
          mediaStreamRef.current = null;
        }
        const blob = new Blob(chunksRef.current, {
          type: recorder.mimeType || "audio/webm",
        });
        if (blob.size > 256) {
          setRecordedBlob(blob);
          setRecordedUrl(URL.createObjectURL(blob));
        }
      };

      recorder.start(250);
      setRecording(true);
      setRecordSeconds(0);
      const startedAt = Date.now();
      timerRef.current = window.setInterval(() => {
        const elapsed = Math.floor((Date.now() - startedAt) / 1000);
        setRecordSeconds(elapsed);
        if (elapsed >= MAX_RECORD_SECONDS) {
          handleStopRecording();
        }
      }, 250);
    } catch {
      stopTracks();
      setNotice({
        kind: "err",
        text: "No se pudo acceder al micrófono. Verifica el permiso del navegador.",
      });
    }
  };

  const handleSaveVoice = async () => {
    const cleanName = voiceName.trim();
    if (cleanName.length < 2) {
      setNotice({ kind: "err", text: "Escribe un nombre para la voz (ej. Mi voz o Carlos)." });
      return;
    }
    setNotice(null);
    setSubmittingVoice(true);
    try {
      if (voiceMode === "record") {
        if (!recordedBlob) {
          setNotice({ kind: "err", text: "Graba primero 5 a 10 segundos de tu voz." });
          return;
        }
        const ext = recordedBlob.type.includes("ogg")
          ? "ogg"
          : recordedBlob.type.includes("mp4")
            ? "m4a"
            : "webm";
        const res = await api.uploadSeriesVoice({
          file: recordedBlob,
          filename: `mic_sample.${ext}`,
          name: cleanName,
          ref_text: voiceRefText.trim(),
          gender: voiceGender,
          source_kind: "recorded",
        });
        setVoices((prev) => [res.voice, ...prev.filter((v) => v.slug !== res.voice.slug)]);
        setVoiceName("");
        clearRecordedClip();
        setNotice({
          kind: "ok",
          text: `Voz '${res.voice.name}' guardada (${res.voice.duration_s.toFixed(1)}s). Úsala escribiendo "con la voz de ${res.voice.name}".`,
        });
      } else if (voiceMode === "upload") {
        if (!uploadFile) {
          setNotice({ kind: "err", text: "Selecciona un archivo de audio (WAV, MP3, M4A, OGG o WebM)." });
          return;
        }
        const res = await api.uploadSeriesVoice({
          file: uploadFile,
          filename: uploadFile.name,
          name: cleanName,
          ref_text: voiceRefText.trim(),
          gender: voiceGender,
          source_kind: "uploaded",
        });
        setVoices((prev) => [res.voice, ...prev.filter((v) => v.slug !== res.voice.slug)]);
        setVoiceName("");
        setUploadFile(null);
        setNotice({
          kind: "ok",
          text: res.auto_transcribed
            ? `Voz '${res.voice.name}' guardada y transcrita automáticamente (${res.voice.duration_s.toFixed(1)}s).`
            : `Voz '${res.voice.name}' guardada (${res.voice.duration_s.toFixed(1)}s).`,
        });
      } else {
        const desc = voiceDesignDesc.trim();
        if (desc.length < 4) {
          setNotice({ kind: "err", text: "Describe cómo quieres que suene la voz IA." });
          return;
        }
        const res = await api.designSeriesVoice({
          name: cleanName,
          voice_description: desc,
          gender: voiceGender,
          sample_text: guideTextEs,
        });
        setVoices((prev) => [res.voice, ...prev.filter((v) => v.slug !== res.voice.slug)]);
        setVoiceName("");
        setVoiceDesignDesc("");
        setNotice({
          kind: "ok",
          text: `Voz IA '${res.voice.name}' creada y lista para reutilizar en cualquier serie.`,
        });
      }
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo guardar la voz.",
      });
    } finally {
      setSubmittingVoice(false);
    }
  };

  const handleDeleteVoice = async (slug: string) => {
    setBusyKey(`voice:${slug}`);
    setNotice(null);
    try {
      await api.deleteSeriesVoice(slug);
      setVoices((prev) => prev.filter((v) => v.slug !== slug));
      setEntities((prev) =>
        prev.map((ent) =>
          ent.linked_voice_slug === slug ? { ...ent, linked_voice_slug: null } : ent,
        ),
      );
    } finally {
      setBusyKey(null);
    }
  };

  const handleAssignEntityVoice = async (entitySlug: string, voiceSlug: string) => {
    setBusyKey(`bind:${entitySlug}`);
    setNotice(null);
    try {
      const updated = await api.assignEntityVoice(entitySlug, voiceSlug || null);
      setEntities((prev) => prev.map((e) => (e.slug === entitySlug ? updated : e)));
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo asignar la voz.",
      });
    } finally {
      setBusyKey(null);
    }
  };

  const handleCreateCharacter = async () => {
    const clean = newCharName.trim();
    if (clean.length < 2) {
      setNotice({ kind: "err", text: "Escribe un nombre para tu personaje (mín. 2 caracteres)." });
      return;
    }
    setBusyKey("char:create");
    setNotice(null);
    try {
      const created = await api.createSeriesEntity({
        name: clean,
        personality_es: newCharPersonality.trim(),
        persona_archetype: newCharArchetype,
        speech_style_es: newCharSpeechStyle.trim(),
        niche_es: newCharNiche.trim(),
        scenario_preset: newCharScenario,
        platform_target: newCharPlatform,
        gender: newCharGender,
        voice_slug: newCharVoiceSlug,
        avatar: newCharAvatar,
      });
      setEntities((prev) => [created, ...prev.filter((e) => e.slug !== created.slug)]);
      setAvatarBust((prev) => ({ ...prev, [created.slug]: Date.now() }));
      setNewCharName("");
      setNewCharPersonality("");
      setNewCharArchetype("");
      setNewCharNiche("");
      setNewCharSpeechStyle("");
      setNewCharScenario("cuarto_creador");
      setNewCharPlatform("TikTok");
      setNewCharVoiceSlug("");
      setNewCharAvatar(null);
      setShowNewCharForm(false);
      setNotice({
        kind: "ok",
        text: `Personaje '${created.name}' guardado con identidad y escenario seguro. Usa "Tutorial de hoy" para grabar su primer TikTok.`,
      });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo crear el personaje.",
      });
    } finally {
      setBusyKey(null);
    }
  };

  const handleSavePersonality = async (slug: string) => {
    setBusyKey(`edit:${slug}`);
    setNotice(null);
    try {
      const updated = await api.updateSeriesEntity(slug, {
        personality_es: editPersonality.trim(),
        persona_archetype: editArchetype,
        speech_style_es: editSpeechStyle.trim(),
        niche_es: editNiche.trim(),
        scenario_preset: editScenario,
        platform_target: editPlatform,
      });
      setEntities((prev) => prev.map((e) => (e.slug === slug ? updated : e)));
      setEditingSlug(null);
      setNotice({ kind: "ok", text: `Identidad, nicho y escenario de '${updated.name}' actualizados.` });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo actualizar la personalidad.",
      });
    } finally {
      setBusyKey(null);
    }
  };

  const handleSwapEntityAvatar = async (slug: string, file: File) => {
    setBusyKey(`avatar:${slug}`);
    setNotice(null);
    try {
      const updated = await api.uploadSeriesEntityAvatar(slug, file);
      setEntities((prev) => prev.map((e) => (e.slug === slug ? updated : e)));
      setAvatarBust((prev) => ({ ...prev, [slug]: Date.now() }));
      setNotice({ kind: "ok", text: `Foto de perfil de '${updated.name}' actualizada.` });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo actualizar la foto.",
      });
    } finally {
      setBusyKey(null);
    }
  };

  const handleDeleteEntity = async (slug: string) => {
    setBusyKey(`ent:${slug}`);
    try {
      await api.deleteSeriesEntity(slug);
      setEntities((prev) => prev.filter((e) => e.slug !== slug));
    } finally {
      setBusyKey(null);
    }
  };

  const handleImportBibleZip = async (file: File) => {
    setBusyKey("bible:import");
    setNotice(null);
    try {
      const res = await api.importSeriesBible(file);
      await loadAll();
      setNotice({
        kind: "ok",
        text: `Biblia importada: ${res.imported_entities} personajes, ${res.imported_voices} voces, ${res.imported_episodes} episodios.`,
      });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo importar la Biblia (.zip).",
      });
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

  const handleSeedDailyShowrunner = async (overwrite = false) => {
    setBusyKey("sr:seed");
    setNotice(null);
    try {
      const state = await api.seedDefaultShowrunner(overwrite);
      setShowrunner(state);
      const ents = await api.listSeriesEntities();
      setEntities(ents);
      setNotice({
        kind: "ok",
        text: `Serie "${state.showrunner.title}" activada con Cami, Teo y Luqui listos en Personajes.`,
      });
    } catch (err) {
      setNotice({
        kind: "err",
        text: err instanceof Error ? err.message : "No se pudo activar la serie diaria.",
      });
    } finally {
      setBusyKey(null);
    }
  };

  const handleDeleteDailyEp = async (epId: string) => {
    setBusyKey(`sr:del:${epId}`);
    try {
      const res = await api.deleteDailyEpisode(epId);
      setShowrunner(res.state);
    } finally {
      setBusyKey(null);
    }
  };

  const handleCopyHistoryJson = async () => {
    if (!showrunner) return;
    try {
      await navigator.clipboard.writeText(JSON.stringify(showrunner.history_json, null, 2));
      setCopiedJson(true);
      window.setTimeout(() => setCopiedJson(false), 1800);
    } catch {
      // clipboard blocked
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
          <div className="flex items-center gap-1">
            <a
              href="/api/series/bible/export"
              download="kronos_biblia_backup.zip"
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-amber-300"
              title="Exportar copia de seguridad de tu Biblia (.zip)"
            >
              <Download className="h-3.5 w-3.5" />
            </a>
            <button
              type="button"
              disabled={busyKey === "bible:import"}
              onClick={() => bibleImportInputRef.current?.click()}
              className="rounded-lg p-1.5 text-slate-400 transition hover:bg-slate-800 hover:text-emerald-300 disabled:opacity-40"
              title="Importar Biblia desde archivo .zip"
            >
              <Upload className="h-3.5 w-3.5" />
            </button>
            <input
              ref={bibleImportInputRef}
              type="file"
              accept=".zip,application/zip"
              className="hidden"
              onChange={(e) => {
                const file = e.target.files?.[0];
                if (file) void handleImportBibleZip(file);
                e.target.value = "";
              }}
            />
            <button
              type="button"
              onClick={onClose}
              className="rounded-lg p-1 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
              aria-label="Cerrar Biblia de Serie"
            >
              <X className="h-4 w-4" />
            </button>
          </div>
        </div>

        {/* Compact 4-tab navigation */}
        <div className="grid grid-cols-4 gap-1 border-b border-slate-800/80 px-3 py-2.5">
          <button
            type="button"
            onClick={() => setTab("entities")}
            className={`rounded-lg px-1.5 py-1.5 text-[11px] font-medium transition ${
              tab === "entities"
                ? "bg-amber-500/15 text-amber-200 ring-1 ring-amber-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Elenco ({entities.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("voices")}
            className={`rounded-lg px-1.5 py-1.5 text-[11px] font-medium transition ${
              tab === "voices"
                ? "bg-emerald-500/15 text-emerald-200 ring-1 ring-emerald-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Voces ({voices.length})
          </button>
          <button
            type="button"
            onClick={() => setTab("daily")}
            className={`rounded-lg px-1.5 py-1.5 text-[11px] font-medium transition ${
              tab === "daily"
                ? "bg-cyan-500/15 text-cyan-200 ring-1 ring-cyan-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Serie Diaria
          </button>
          <button
            type="button"
            onClick={() => setTab("seasons")}
            className={`rounded-lg px-1.5 py-1.5 text-[11px] font-medium transition ${
              tab === "seasons"
                ? "bg-fuchsia-500/15 text-fuchsia-200 ring-1 ring-fuchsia-500/40"
                : "text-slate-400 hover:bg-slate-800/60 hover:text-slate-200"
            }`}
          >
            Series ({seasons.length})
          </button>
        </div>

        {notice && (
          <div
            className={`mx-4 mt-3 rounded-lg border px-3 py-2 text-[11px] ${
              notice.kind === "ok"
                ? "border-emerald-500/35 bg-emerald-500/10 text-emerald-200"
                : "border-rose-500/35 bg-rose-500/10 text-rose-200"
            }`}
          >
            {notice.text}
          </div>
        )}

        <div className="flex-1 overflow-y-auto p-4">
          {loading ? (
            <div className="flex items-center justify-center py-12 text-xs text-slate-400">
              <Loader2 className="mr-2 h-4 w-4 animate-spin text-amber-400" />
              Cargando Biblia de Serie...
            </div>
          ) : tab === "entities" ? (
            <div className="space-y-3">
              {/* Collapsible Creator Form so user can define their own fixed cast */}
              <div className="rounded-xl border border-slate-800/90 bg-[#10141d] p-2.5">
                <button
                  type="button"
                  onClick={() => setShowNewCharForm((v) => !v)}
                  className="flex w-full items-center justify-between px-1 py-0.5 text-xs font-medium text-amber-200 transition hover:text-amber-100"
                >
                  <span className="inline-flex items-center gap-1.5">
                    <Plus className="h-3.5 w-3.5" />
                    Crear personaje propio (con rol y voz fija)
                  </span>
                  <span className="text-[10px] text-slate-400">{showNewCharForm ? "Cerrar" : "Abrir"}</span>
                </button>

                {showNewCharForm && (
                  <div className="mt-2.5 space-y-2 border-t border-slate-800/80 pt-2.5">
                    <div className="grid grid-cols-3 gap-2">
                      <input
                        type="text"
                        value={newCharName}
                        onChange={(e) => setNewCharName(e.target.value)}
                        placeholder="Nombre (ej. Mateo)"
                        maxLength={40}
                        className="col-span-2 rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-amber-500/60"
                      />
                      <select
                        value={newCharGender}
                        onChange={(e) => setNewCharGender(e.target.value as GenderOption)}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-xs text-slate-200 outline-none focus:border-amber-500/60"
                      >
                        <option value="neutral">Neutral</option>
                        <option value="male">Masculino</option>
                        <option value="female">Femenino</option>
                      </select>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <select
                        value={newCharArchetype}
                        onChange={(e) => setNewCharArchetype(e.target.value)}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-[11px] text-slate-200 outline-none focus:border-amber-500/60"
                      >
                        <option value="">Personalidad (ej. Tímido / Extrovertido)</option>
                        {presets.archetypes.map((a) => (
                          <option key={a.id} value={a.id}>
                            {a.label_es}
                          </option>
                        ))}
                      </select>
                      <select
                        value={newCharPlatform}
                        onChange={(e) => setNewCharPlatform(e.target.value)}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-[11px] text-slate-200 outline-none focus:border-amber-500/60"
                      >
                        {presets.platforms.map((p) => (
                          <option key={p} value={p}>
                            Plataforma: {p}
                          </option>
                        ))}
                      </select>
                    </div>
                    <div className="grid grid-cols-2 gap-2">
                      <input
                        type="text"
                        value={newCharNiche}
                        onChange={(e) => setNewCharNiche(e.target.value)}
                        placeholder="Nicho del canal (ej. Finanzas, IA, Psicología)"
                        maxLength={140}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-cyan-500/60"
                      />
                      <select
                        value={newCharScenario}
                        onChange={(e) => setNewCharScenario(e.target.value)}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-[11px] text-slate-200 outline-none focus:border-cyan-500/60"
                      >
                        <option value="">Escenario seguro (cámara móvil)</option>
                        {presets.scenarios.map((s) => (
                          <option key={s.id} value={s.id}>
                            {s.label_es}
                          </option>
                        ))}
                      </select>
                    </div>
                    <input
                      type="text"
                      value={newCharSpeechStyle}
                      onChange={(e) => setNewCharSpeechStyle(e.target.value)}
                      placeholder="Forma de hablar / muletillas (ej. habla suave y confiesa errores reales)"
                      maxLength={220}
                      className="w-full rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-amber-500/60"
                    />
                    <textarea
                      rows={2}
                      value={newCharPersonality}
                      onChange={(e) => setNewCharPersonality(e.target.value)}
                      placeholder="Identidad / historia del personaje (ej. Estudiante tímido de 23 años que explica finanzas sin tecnicismos)"
                      maxLength={240}
                      className="w-full resize-none rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-[11px] text-slate-100 placeholder-slate-500 outline-none focus:border-amber-500/60"
                    />
                    <div className="grid grid-cols-2 gap-2">
                      <select
                        value={newCharVoiceSlug}
                        onChange={(e) => setNewCharVoiceSlug(e.target.value)}
                        className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-[11px] text-slate-200 outline-none focus:border-emerald-500/60"
                      >
                        <option value="">Voz automática (6.5s IA)</option>
                        {voices.map((v) => (
                          <option key={v.slug} value={v.slug}>
                            Voz: {v.name}
                          </option>
                        ))}
                      </select>
                      <label className="flex cursor-pointer items-center justify-center gap-1 rounded-lg border border-dashed border-slate-700 bg-[#090b10] px-2 py-1.5 text-[11px] text-slate-300 transition hover:border-amber-500/50">
                        <Upload className="h-3 w-3 shrink-0 text-amber-400" />
                        <span className="truncate">{newCharAvatar ? newCharAvatar.name : "Foto (opcional)"}</span>
                        <input
                          type="file"
                          accept="image/png,image/jpeg,image/webp"
                          className="hidden"
                          onChange={(e) => setNewCharAvatar(e.target.files?.[0] ?? null)}
                        />
                      </label>
                    </div>
                    <button
                      type="button"
                      disabled={busyKey === "char:create"}
                      onClick={() => void handleCreateCharacter()}
                      className="inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-amber-500/20 px-3 py-1.5 text-xs font-semibold text-amber-100 ring-1 ring-amber-500/40 transition hover:bg-amber-500/30 disabled:opacity-45"
                    >
                      {busyKey === "char:create" ? (
                        <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      ) : (
                        <Check className="h-3.5 w-3.5" />
                      )}
                      Guardar personaje en la Biblia
                    </button>
                  </div>
                )}
              </div>

              {loraBusy && loraTrainingStatus && (
                <div className="space-y-1.5 rounded-xl border border-fuchsia-500/40 bg-fuchsia-500/10 p-3 text-[11px] text-fuchsia-100">
                  <div className="flex items-center justify-between gap-2">
                    <span className="font-medium">
                      LoRA ({loraTrainingStatus.avatar_name}): {loraTrainingStatus.message}
                    </span>
                    {onCancelLoraTraining && (
                      <button
                        type="button"
                        onClick={onCancelLoraTraining}
                        className="rounded border border-rose-400/50 bg-rose-500/20 px-2 py-0.5 text-[10px] text-rose-200 hover:bg-rose-500/30"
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

              {entities.length === 0 ? (
                <div className="rounded-xl border border-slate-800/80 bg-[#090b10] p-5 text-center text-xs text-slate-400">
                  <p className="font-medium text-slate-300">Sin personajes ni escenarios guardados</p>
                  <p className="mt-1.5 text-[11px] leading-relaxed text-slate-500">
                    Crea arriba tu elenco fijo o genera tu primera historia para guardarlos automáticamente.
                  </p>
                </div>
              ) : (
                entities.map((ent) => {
                  const isChar = ent.kind === "character";
                  const isEditing = editingSlug === ent.slug;
                  const imgSrc = ent.image_url
                    ? `${ent.image_url}${avatarBust[ent.slug] ? `?t=${avatarBust[ent.slug]}` : ""}`
                    : null;
                  return (
                    <div
                      key={ent.id}
                      className="flex gap-3 rounded-xl border border-slate-800/90 bg-[#10141d] p-3"
                    >
                      <div className="flex shrink-0 flex-col items-center gap-1">
                        <div className="h-16 w-16 overflow-hidden rounded-lg border border-slate-700/70 bg-slate-900">
                          {imgSrc ? (
                            <img
                              src={imgSrc}
                              alt={ent.name}
                              className="h-full w-full object-cover object-top"
                            />
                          ) : (
                            <div className="flex h-full w-full items-center justify-center text-slate-600">
                              {isChar ? <User className="h-6 w-6" /> : <ImageIcon className="h-6 w-6" />}
                            </div>
                          )}
                        </div>
                        {isChar && (
                          <label className="cursor-pointer text-[10px] text-slate-400 transition hover:text-amber-300">
                            Cambiar foto
                            <input
                              type="file"
                              accept="image/png,image/jpeg,image/webp"
                              className="hidden"
                              onChange={(e) => {
                                const f = e.target.files?.[0];
                                if (f) void handleSwapEntityAvatar(ent.slug, f);
                                e.target.value = "";
                              }}
                            />
                          </label>
                        )}
                      </div>
                      <div className="min-w-0 flex-1">
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-1.5">
                            <p className="truncate text-xs font-semibold text-slate-100">{ent.name}</p>
                            {isChar && ent.lora_ready && (
                              <span className="shrink-0 rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-semibold text-emerald-300">
                                LoRA listo
                              </span>
                            )}
                          </div>
                          <span
                            className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${
                              isChar
                                ? "bg-amber-500/15 text-amber-300"
                                : "bg-sky-500/15 text-sky-300"
                            }`}
                          >
                            {isChar ? "Personaje" : "Escenario"}
                          </span>
                        </div>

                        {isChar && isEditing ? (
                          <div className="mt-1.5 space-y-1.5">
                            <div className="grid grid-cols-2 gap-1.5">
                              <select
                                value={editArchetype}
                                onChange={(e) => setEditArchetype(e.target.value)}
                                className="rounded-md border border-slate-700/80 bg-[#090b10] px-1.5 py-1 text-[10px] text-slate-200 outline-none"
                              >
                                <option value="">Sin arquetipo</option>
                                {presets.archetypes.map((a) => (
                                  <option key={a.id} value={a.id}>
                                    {a.label_es}
                                  </option>
                                ))}
                              </select>
                              <select
                                value={editScenario}
                                onChange={(e) => setEditScenario(e.target.value)}
                                className="rounded-md border border-slate-700/80 bg-[#090b10] px-1.5 py-1 text-[10px] text-slate-200 outline-none"
                              >
                                <option value="">Escenario libre</option>
                                {presets.scenarios.map((s) => (
                                  <option key={s.id} value={s.id}>
                                    {s.label_es}
                                  </option>
                                ))}
                              </select>
                            </div>
                            <div className="grid grid-cols-3 gap-1.5">
                              <input
                                type="text"
                                value={editNiche}
                                onChange={(e) => setEditNiche(e.target.value)}
                                placeholder="Nicho (ej. Finanzas, IA)"
                                maxLength={140}
                                className="col-span-2 rounded-md border border-cyan-500/40 bg-[#090b10] px-2 py-1 text-[10px] text-slate-100 outline-none"
                              />
                              <select
                                value={editPlatform}
                                onChange={(e) => setEditPlatform(e.target.value)}
                                className="rounded-md border border-slate-700/80 bg-[#090b10] px-1.5 py-1 text-[10px] text-slate-200 outline-none"
                              >
                                {presets.platforms.map((p) => (
                                  <option key={p} value={p}>
                                    {p}
                                  </option>
                                ))}
                              </select>
                            </div>
                            <input
                              type="text"
                              value={editSpeechStyle}
                              onChange={(e) => setEditSpeechStyle(e.target.value)}
                              placeholder="Forma de hablar / muletillas..."
                              maxLength={220}
                              className="w-full rounded-md border border-slate-700/80 bg-[#090b10] px-2 py-1 text-[10px] text-slate-100 outline-none"
                            />
                            <textarea
                              rows={2}
                              value={editPersonality}
                              onChange={(e) => setEditPersonality(e.target.value)}
                              placeholder="Personalidad / identidad fija..."
                              maxLength={240}
                              className="w-full resize-none rounded-md border border-amber-500/50 bg-[#090b10] px-2 py-1 text-[11px] text-slate-100 outline-none"
                            />
                            <div className="flex items-center gap-1.5">
                              <button
                                type="button"
                                disabled={busyKey === `edit:${ent.slug}`}
                                onClick={() => void handleSavePersonality(ent.slug)}
                                className="inline-flex items-center gap-1 rounded bg-emerald-500/20 px-2 py-0.5 text-[10px] font-medium text-emerald-200 hover:bg-emerald-500/30"
                              >
                                <Check className="h-3 w-3" />
                                Guardar perfil
                              </button>
                              <button
                                type="button"
                                onClick={() => setEditingSlug(null)}
                                className="rounded px-2 py-0.5 text-[10px] text-slate-400 hover:text-slate-200"
                              >
                                Cancelar
                              </button>
                            </div>
                          </div>
                        ) : (
                          <>
                            {isChar && (ent.persona_archetype || ent.niche_es || ent.scenario_preset) && (
                              <div className="mt-1 flex flex-wrap gap-1">
                                {ent.persona_archetype && (
                                  <span className="rounded bg-fuchsia-500/15 px-1.5 py-0.5 text-[9px] font-medium text-fuchsia-200">
                                    {presets.archetypes.find((a) => a.id === ent.persona_archetype)?.label_es ??
                                      ent.persona_archetype}
                                  </span>
                                )}
                                {ent.niche_es && (
                                  <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 text-[9px] font-medium text-cyan-200">
                                    Nicho: {ent.niche_es}
                                  </span>
                                )}
                                {(ent.episodes_count ?? 0) > 0 && (
                                  <span className="rounded bg-emerald-500/15 px-1.5 py-0.5 text-[9px] font-medium text-emerald-200">
                                    {ent.episodes_count} ep.
                                  </span>
                                )}
                              </div>
                            )}
                            <p className="mt-1 line-clamp-2 text-[11px] text-slate-400">
                              {ent.personality_es || ent.visual_prompt_en || "Sin rol definido aún (pulsa Perfil)"}
                            </p>
                          </>
                        )}

                        {isChar && voices.length > 0 && (
                          <div className="mt-2 flex items-center gap-1.5">
                            <Volume2 className="h-3 w-3 shrink-0 text-emerald-400" />
                            <select
                              value={ent.linked_voice_slug ?? ""}
                              disabled={busyKey === `bind:${ent.slug}`}
                              onChange={(e) => void handleAssignEntityVoice(ent.slug, e.target.value)}
                              className="w-full rounded-md border border-slate-700/80 bg-[#090b10] px-2 py-1 text-[11px] text-slate-200 outline-none focus:border-emerald-500/60"
                              aria-label={`Voz asignada a ${ent.name}`}
                            >
                              <option value="">Voz automática del personaje</option>
                              {voices.map((v) => (
                                <option key={v.slug} value={v.slug}>
                                  Voz: {v.name}
                                </option>
                              ))}
                            </select>
                          </div>
                        )}

                        <div className="mt-2 flex flex-wrap items-center gap-1.5">
                          {isChar && ent.image_url && onStartLoraTraining && (
                            <button
                              type="button"
                              disabled={loraBusy}
                              onClick={() => onStartLoraTraining(ent.slug, ent.lora_checkpoint || "", 280)}
                              className="inline-flex items-center gap-1 rounded-md border border-fuchsia-500/45 bg-fuchsia-500/15 px-2 py-1 text-[11px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/25 disabled:opacity-40"
                              title="Genera 12 ángulos y entrena el LoRA SDXL de este avatar en local"
                            >
                              <Wand2 className="h-3 w-3" />
                              {ent.lora_ready ? "Re-entrenar LoRA" : "Entrenar LoRA"}
                            </button>
                          )}
                          {isChar && (ent.niche_es || ent.persona_archetype) && (
                            <button
                              type="button"
                              onClick={() => {
                                onInsertPrompt(
                                  ent.daily_tutorial_prompt_es ||
                                    `Genera el tutorial de hoy para ${ent.platform_target || "TikTok"} con ${ent.name}`,
                                );
                                onClose();
                              }}
                              className="inline-flex items-center gap-1 rounded-md border border-cyan-500/40 bg-cyan-500/15 px-2 py-1 text-[11px] font-medium text-cyan-200 transition hover:bg-cyan-500/25"
                            >
                              <Film className="h-3 w-3" />
                              Tutorial de hoy
                            </button>
                          )}
                          <button
                            type="button"
                            onClick={() => {
                              onInsertPrompt(
                                isChar
                                  ? `Haz un tutorial con ${ent.name} sobre `
                                  : `Haz un video en el escenario ${ent.name} explicando `,
                              );
                              onClose();
                            }}
                            className="inline-flex items-center gap-1 rounded-md border border-amber-500/35 bg-amber-500/10 px-2 py-1 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20"
                          >
                            <Sparkles className="h-3 w-3" />
                            Usar en chat
                          </button>
                          {isChar && !isEditing && (
                            <button
                              type="button"
                              onClick={() => {
                                setEditingSlug(ent.slug);
                                setEditPersonality(ent.personality_es || "");
                                setEditArchetype(ent.persona_archetype || "");
                                setEditNiche(ent.niche_es || "");
                                setEditScenario(ent.scenario_preset || "");
                                setEditPlatform(ent.platform_target || "TikTok");
                                setEditSpeechStyle(ent.speech_style_es || "");
                              }}
                              className="inline-flex items-center gap-1 rounded-md border border-slate-700/80 bg-[#090b10] px-2 py-1 text-[11px] text-slate-300 transition hover:border-amber-500/40 hover:text-amber-200"
                              title="Editar personalidad, nicho y escenario"
                            >
                              <Pencil className="h-3 w-3" />
                              Perfil
                            </button>
                          )}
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
                })
              )}
            </div>
          ) : tab === "voices" ? (
            <div className="space-y-4">
              {/* Compact Voice Studio Creator */}
              <div className="rounded-xl border border-slate-800/90 bg-[#10141d] p-3.5">
                <div className="grid grid-cols-3 gap-1 rounded-lg bg-[#090b10] p-1">
                  <button
                    type="button"
                    onClick={() => {
                      setVoiceMode("record");
                      setVoiceRefText((prev) => prev || guideTextEs);
                    }}
                    className={`flex items-center justify-center gap-1 rounded-md py-1.5 text-[11px] font-medium transition ${
                      voiceMode === "record"
                        ? "bg-emerald-500/20 text-emerald-200"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Mic className="h-3 w-3" />
                    Grabar
                  </button>
                  <button
                    type="button"
                    onClick={() => {
                      setVoiceMode("upload");
                      setVoiceRefText("");
                    }}
                    className={`flex items-center justify-center gap-1 rounded-md py-1.5 text-[11px] font-medium transition ${
                      voiceMode === "upload"
                        ? "bg-sky-500/20 text-sky-200"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Upload className="h-3 w-3" />
                    Subir
                  </button>
                  <button
                    type="button"
                    onClick={() => setVoiceMode("design")}
                    className={`flex items-center justify-center gap-1 rounded-md py-1.5 text-[11px] font-medium transition ${
                      voiceMode === "design"
                        ? "bg-fuchsia-500/20 text-fuchsia-200"
                        : "text-slate-400 hover:text-slate-200"
                    }`}
                  >
                    <Wand2 className="h-3 w-3" />
                    Voz IA
                  </button>
                </div>

                <div className="mt-3 grid grid-cols-3 gap-2">
                  <input
                    type="text"
                    value={voiceName}
                    onChange={(e) => setVoiceName(e.target.value)}
                    placeholder="Nombre (ej. Mi voz)"
                    maxLength={48}
                    className="col-span-2 rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-emerald-500/60"
                  />
                  <select
                    value={voiceGender}
                    onChange={(e) => setVoiceGender(e.target.value as GenderOption)}
                    className="rounded-lg border border-slate-700/80 bg-[#090b10] px-2 py-1.5 text-xs text-slate-200 outline-none focus:border-emerald-500/60"
                  >
                    <option value="neutral">Neutral</option>
                    <option value="male">Masculina</option>
                    <option value="female">Femenina</option>
                  </select>
                </div>

                {voiceMode === "record" && (
                  <div className="mt-3 space-y-2.5">
                    <div className="rounded-lg border border-emerald-500/20 bg-emerald-500/5 p-2.5">
                      <p className="text-[10px] font-medium uppercase tracking-wider text-emerald-300/90">
                        Lee esta frase con calma (5–10s)
                      </p>
                      <textarea
                        rows={2}
                        value={voiceRefText}
                        onChange={(e) => setVoiceRefText(e.target.value)}
                        className="mt-1 w-full resize-none bg-transparent text-[11px] leading-relaxed text-slate-200 outline-none"
                      />
                    </div>

                    <div className="flex items-center gap-2">
                      {!recording ? (
                        <button
                          type="button"
                          onClick={() => void handleStartRecording()}
                          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-emerald-500/40 bg-emerald-500/15 px-3 py-2 text-xs font-medium text-emerald-200 transition hover:bg-emerald-500/25"
                        >
                          <Mic className="h-3.5 w-3.5" />
                          {recordedBlob ? "Grabar de nuevo" : "Grabar mi voz"}
                        </button>
                      ) : (
                        <button
                          type="button"
                          onClick={handleStopRecording}
                          className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg border border-rose-500/50 bg-rose-500/20 px-3 py-2 text-xs font-medium text-rose-200 transition hover:bg-rose-500/30"
                        >
                          <Square className="h-3 w-3 fill-current" />
                          Detener · 00:{String(recordSeconds).padStart(2, "0")} / 00:{MAX_RECORD_SECONDS}
                        </button>
                      )}
                      {recordedBlob && !recording && (
                        <button
                          type="button"
                          onClick={clearRecordedClip}
                          className="rounded-lg border border-slate-700/80 p-2 text-slate-400 transition hover:bg-slate-800 hover:text-slate-200"
                          title="Descartar grabación"
                        >
                          <RotateCcw className="h-3.5 w-3.5" />
                        </button>
                      )}
                    </div>

                    {recordedUrl && (
                      <audio controls src={recordedUrl} className="h-8 w-full" />
                    )}
                  </div>
                )}

                {voiceMode === "upload" && (
                  <div className="mt-3 space-y-2.5">
                    <label className="flex cursor-pointer items-center justify-between rounded-lg border border-dashed border-slate-700 bg-[#090b10] px-3 py-2.5 text-xs text-slate-300 transition hover:border-sky-500/50">
                      <span className="truncate">
                        {uploadFile ? uploadFile.name : "Elegir audio (WAV, MP3, M4A, OGG, WebM)..."}
                      </span>
                      <Upload className="ml-2 h-3.5 w-3.5 shrink-0 text-sky-400" />
                      <input
                        type="file"
                        accept="audio/*,.wav,.mp3,.m4a,.ogg,.webm,.flac"
                        className="hidden"
                        onChange={(e) => setUploadFile(e.target.files?.[0] ?? null)}
                      />
                    </label>
                    <input
                      type="text"
                      value={voiceRefText}
                      onChange={(e) => setVoiceRefText(e.target.value)}
                      placeholder="Texto hablado (opcional — vacío = transcripción automática)"
                      className="w-full rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-1.5 text-[11px] text-slate-200 placeholder-slate-500 outline-none focus:border-sky-500/60"
                    />
                  </div>
                )}

                {voiceMode === "design" && (
                  <div className="mt-3">
                    <textarea
                      rows={2}
                      value={voiceDesignDesc}
                      onChange={(e) => setVoiceDesignDesc(e.target.value)}
                      placeholder="Describe el estilo (ej. Voz masculina grave de documental, ritmo tranquilo y cálido)"
                      maxLength={300}
                      className="w-full resize-none rounded-lg border border-slate-700/80 bg-[#090b10] px-2.5 py-2 text-xs text-slate-100 placeholder-slate-500 outline-none focus:border-fuchsia-500/60"
                    />
                  </div>
                )}

                <button
                  type="button"
                  disabled={submittingVoice || recording}
                  onClick={() => void handleSaveVoice()}
                  className="mt-3 inline-flex w-full items-center justify-center gap-1.5 rounded-lg bg-emerald-500/20 px-3 py-2 text-xs font-semibold text-emerald-100 ring-1 ring-emerald-500/40 transition hover:bg-emerald-500/30 disabled:opacity-45"
                >
                  {submittingVoice ? (
                    <>
                      <Loader2 className="h-3.5 w-3.5 animate-spin" />
                      {voiceMode === "design" ? "Generando voz IA..." : "Limpiando y guardando..."}
                    </>
                  ) : voiceMode === "design" ? (
                    <>
                      <Wand2 className="h-3.5 w-3.5" />
                      Generar y guardar voz IA
                    </>
                  ) : (
                    <>
                      <Volume2 className="h-3.5 w-3.5" />
                      Guardar voz en la Biblia
                    </>
                  )}
                </button>
              </div>

              {/* Saved Voices List */}
              {voices.length === 0 ? (
                <div className="rounded-xl border border-slate-800/80 bg-[#090b10] p-4 text-center text-xs text-slate-400">
                  <p className="font-medium text-slate-300">Sin voces guardadas todavía</p>
                  <p className="mt-1 text-[11px] text-slate-500">
                    Graba 6 segundos de tu voz o diseña una voz IA arriba y luego escríbela en cualquier chat:
                    <span className="text-emerald-300"> &ldquo;con mi voz&rdquo;</span> o
                    <span className="text-emerald-300"> &ldquo;con la voz de Nombre&rdquo;</span>.
                  </p>
                </div>
              ) : (
                <div className="space-y-2.5">
                  {voices.map((v) => {
                    const badge = SOURCE_LABELS[v.source_kind] ?? SOURCE_LABELS.uploaded;
                    return (
                      <div
                        key={v.id}
                        className="rounded-xl border border-slate-800/90 bg-[#10141d] p-3"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <div className="flex min-w-0 items-center gap-2">
                            <Volume2 className="h-3.5 w-3.5 shrink-0 text-emerald-400" />
                            <p className="truncate text-xs font-semibold text-slate-100">{v.name}</p>
                            <span className="text-[10px] text-slate-500">
                              {v.duration_s.toFixed(1)}s
                            </span>
                          </div>
                          <span className={`rounded px-1.5 py-0.5 text-[10px] font-medium ${badge.cls}`}>
                            {badge.label}
                          </span>
                        </div>

                        {v.audio_url && (
                          <audio
                            controls
                            preload="none"
                            src={v.audio_url}
                            className="mt-2 h-8 w-full"
                          />
                        )}

                        <div className="mt-2 flex items-center gap-1.5">
                          <button
                            type="button"
                            onClick={() => {
                              onInsertPrompt(`con la voz de ${v.name}, `);
                              onClose();
                            }}
                            className="inline-flex items-center gap-1 rounded-md border border-emerald-500/35 bg-emerald-500/10 px-2 py-1 text-[11px] font-medium text-emerald-200 transition hover:bg-emerald-500/20"
                          >
                            <Sparkles className="h-3 w-3" />
                            Usar en chat
                          </button>
                          <button
                            type="button"
                            disabled={busyKey === `voice:${v.slug}`}
                            onClick={() => void handleDeleteVoice(v.slug)}
                            className="ml-auto rounded-md p-1.5 text-slate-500 transition hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40"
                            title="Eliminar voz guardada"
                          >
                            <Trash2 className="h-3.5 w-3.5" />
                          </button>
                        </div>
                      </div>
                    );
                  })}
                </div>
              )}
            </div>
          ) : tab === "daily" ? (
            <div className="space-y-3">
              {showrunner ? (
                <>
                  <div className="rounded-xl border border-cyan-500/30 bg-[#10141d] p-3.5">
                    <div className="flex items-start justify-between gap-2">
                      <div>
                        <span className="inline-flex items-center gap-1 rounded bg-cyan-500/15 px-1.5 py-0.5 text-[10px] font-medium text-cyan-200">
                          <Calendar className="h-3 w-3" />
                          {showrunner.showrunner.platform} · {Math.round(showrunner.showrunner.min_duration_s / 60)}–{Math.round(showrunner.showrunner.max_duration_s / 60)} min
                        </span>
                        <h3 className="mt-1.5 text-xs font-semibold text-slate-100">
                          {showrunner.showrunner.title}
                        </h3>
                        <p className="mt-0.5 text-[11px] leading-relaxed text-slate-400">
                          {showrunner.showrunner.tone}
                        </p>
                      </div>
                    </div>

                    {/* Base Cast Chips */}
                    <div className="mt-2.5 flex flex-wrap gap-1.5">
                      {showrunner.showrunner.cast.map((m) => (
                        <span
                          key={m.slug}
                          className="rounded-md border border-slate-700/80 bg-[#090b10] px-2 py-0.5 text-[10px] text-slate-200"
                          title={m.personality_es}
                        >
                          {m.name} ({m.full_name || m.slug})
                        </span>
                      ))}
                    </div>

                    {/* Deterministic Anti-Repetition Next Rotation */}
                    <div className="mt-3 rounded-lg border border-slate-800 bg-[#090b10] p-2.5 text-[11px]">
                      <p className="font-semibold text-cyan-300">
                        Rotación automática · Ep #{showrunner.next_rotation.episodio_num} ({showrunner.next_rotation.dia})
                      </p>
                      <div className="mt-1.5 space-y-1 text-slate-300">
                        <p>
                          <span className="text-slate-500">Protagonista:</span>{" "}
                          <strong className="text-slate-100">{showrunner.next_rotation.protagonista_name}</strong>
                        </p>
                        <p>
                          <span className="text-slate-500">Fenómeno:</span> {showrunner.next_rotation.fenomeno}
                        </p>
                        <p>
                          <span className="text-slate-500">Ubicación:</span> {showrunner.next_rotation.ubicacion_casa}
                        </p>
                        <p>
                          <span className="text-slate-500">Invitado:</span>{" "}
                          {showrunner.next_rotation.include_guest
                            ? showrunner.next_rotation.guest_type
                            : "Ninguno hoy (solo base)"}
                        </p>
                      </div>
                      {showrunner.next_rotation.blocked_protagonist && (
                        <p className="mt-2 border-t border-slate-800/80 pt-1.5 text-[10px] text-amber-300/90">
                          Bloqueado de ayer: {showrunner.next_rotation.blocked_protagonist} ·{" "}
                          {showrunner.next_rotation.blocked_phenomenon}
                        </p>
                      )}
                    </div>

                    <div className="mt-3 flex flex-wrap items-center gap-2">
                      <button
                        type="button"
                        onClick={() => {
                          onInsertPrompt(showrunner.daily_prompt_es);
                          onClose();
                        }}
                        className="inline-flex flex-1 items-center justify-center gap-1.5 rounded-lg bg-cyan-500/20 px-3 py-1.5 text-xs font-medium text-cyan-100 ring-1 ring-cyan-500/40 transition hover:bg-cyan-500/30"
                      >
                        <Sparkles className="h-3.5 w-3.5" />
                        Generar episodio de hoy
                      </button>
                      {!showrunner.seeded && (
                        <button
                          type="button"
                          disabled={busyKey === "sr:seed"}
                          onClick={() => void handleSeedDailyShowrunner(false)}
                          className="rounded-lg border border-amber-500/35 bg-amber-500/10 px-2.5 py-1.5 text-[11px] font-medium text-amber-200 transition hover:bg-amber-500/20 disabled:opacity-40"
                        >
                          Activar elenco
                        </button>
                      )}
                    </div>
                  </div>

                  {/* Anti-Repetition History Log */}
                  <div className="rounded-xl border border-slate-800/90 bg-[#10141d] p-3">
                    <div className="flex items-center justify-between gap-2">
                      <p className="text-[11px] font-semibold text-slate-200">
                        Historial anti-repetición ({showrunner.history.length})
                      </p>
                      <button
                        type="button"
                        onClick={() => void handleCopyHistoryJson()}
                        className="inline-flex items-center gap-1 rounded-md border border-slate-700 bg-[#090b10] px-2 py-1 text-[10px] text-slate-300 transition hover:border-cyan-500/40 hover:text-cyan-200"
                      >
                        {copiedJson ? <Check className="h-3 w-3 text-emerald-400" /> : <Copy className="h-3 w-3" />}
                        {copiedJson ? "Copiado" : "Copiar JSON"}
                      </button>
                    </div>
                    {showrunner.history.length === 0 ? (
                      <p className="mt-2 text-[11px] text-slate-500">
                        Aún no hay episodios diarios generados. Cada video se registra automáticamente con su hash para no repetir mañana.
                      </p>
                    ) : (
                      <div className="mt-2 space-y-2">
                        {[...showrunner.history].reverse().map((ep) => (
                          <div
                            key={ep.id}
                            className="rounded-lg border border-slate-800/80 bg-[#090b10] p-2 text-[11px]"
                          >
                            <div className="flex items-start justify-between gap-2">
                              <span className="font-medium text-slate-200">
                                Ep #{ep.episodio_num} · {ep.dia} ·{" "}
                                <span className="text-cyan-300">{ep.protagonista_problema}</span>
                              </span>
                              <button
                                type="button"
                                disabled={busyKey === `sr:del:${ep.id}`}
                                onClick={() => void handleDeleteDailyEp(ep.id)}
                                className="rounded p-0.5 text-slate-500 hover:bg-rose-500/15 hover:text-rose-300 disabled:opacity-40"
                                title="Quitar del historial"
                              >
                                <Trash2 className="h-3 w-3" />
                              </button>
                            </div>
                            <p className="mt-0.5 text-[10px] text-slate-400">
                              {ep.fenomeno} · {ep.ubicacion_casa}
                            </p>
                            <p className="mt-0.5 font-mono text-[10px] text-slate-500">
                              hash:{ep.firma_tematica_hash}
                              {ep.hubo_invitado ? ` · invitado:${ep.invitado_tipo}` : ""}
                            </p>
                          </div>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              ) : (
                <div className="rounded-xl border border-slate-800 bg-[#090b10] p-4 text-center text-xs text-slate-400">
                  No se pudo cargar la configuración de Serie Diaria.
                </div>
              )}
            </div>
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
                        s.latest.format_kind === "chat_story"
                          ? `Haz la parte ${s.nextNumber} de la historia de chat ${s.title} donde `
                          : s.latest.format_kind === "viral_challenge"
                            ? `Haz un nuevo reto viral más difícil (distinto a ${s.title}) sobre `
                            : `Haz el episodio ${s.nextNumber} de la serie ${s.title} explicando `,
                      );
                      onClose();
                    }}
                    className="mt-2.5 inline-flex items-center gap-1.5 rounded-md border border-fuchsia-500/35 bg-fuchsia-500/10 px-2.5 py-1 text-[11px] font-medium text-fuchsia-200 transition hover:bg-fuchsia-500/20"
                  >
                    <Film className="h-3 w-3" />
                    {s.latest.format_kind === "chat_story"
                      ? `Preparar Parte ${s.nextNumber}`
                      : s.latest.format_kind === "viral_challenge"
                        ? "Nuevo Reto Más Difícil"
                        : `Preparar Episodio ${s.nextNumber}`}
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
