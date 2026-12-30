"""Isolated GPU hybrid TTS worker (`Qwen3-TTS-12Hz-1.7B-VoiceDesign` + `F5-TTS Spanish` voice cloning).

Invoked as a short-lived subprocess so Windows reclaims 100% of VRAM/RAM immediately upon exit:
- New speakers are designed cleanly with `Qwen3-TTS-12Hz-1.7B-VoiceDesign` (unloaded immediately after).
- Recurring speakers (from `ChatVoiceBank` OR subsequent lines of the same speaker in one script)
  are cloned zero-shot with `F5-TTS Spanish` (`F5TTS_Base` + offline `vocos-mel-24khz`, ~744 MiB VRAM,
  ~2.1s/line) for exact cross-scene and intra-scene vocal timbre consistency.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

if __package__:
    from .voice_check import spanish_duration, verified_synthesis
else:
    from voice_check import spanish_duration, verified_synthesis


def _speaker_seed(speaker_id: str) -> int:
    digest = hashlib.sha256(speaker_id.encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") % 2_000_000_000 + 1


def _install_torchaudio_soundfile_shim() -> None:
    """Bypass torchaudio 2.11's missing `torchcodec` dependency on Windows using `soundfile`."""
    import soundfile as sf
    import torch
    import torchaudio

    def _sf_load(path: Any, *_args: Any, **_kwargs: Any) -> tuple[torch.Tensor, int]:
        data, sr = sf.read(str(path), dtype="float32", always_2d=True)
        return torch.from_numpy(data.T.copy()), int(sr)

    torchaudio.load = _sf_load


def _trim_edge_silence(wav: Any, sr: int, *, threshold_db: float = -48.0, pad_ms: float = 85.0) -> Any:
    """Trim dead leading/trailing silence gently without clipping soft opening vowels ('Oigan', 'Espera')."""
    import numpy as np

    arr = np.asarray(wav, dtype=np.float32)
    if arr.ndim > 1:
        mono = np.max(np.abs(arr), axis=-1)
    else:
        mono = np.abs(arr)
    peak = float(mono.max()) if mono.size else 0.0
    if peak < 1e-4 or sr <= 0:
        return arr
    thresh = max(1e-4, peak * (10.0 ** (threshold_db / 20.0)))
    active = np.flatnonzero(mono >= thresh)
    if active.size == 0:
        return arr
    pad = max(0, round((pad_ms / 1000.0) * sr))
    lo = max(0, int(active[0]) - pad)
    hi = min(arr.shape[0], int(active[-1]) + 1 + pad)
    if hi - lo < max(160, round(0.15 * sr)):
        return arr
    return arr[lo:hi].copy()


def _valid_ref(ref_info: dict[str, Any] | None) -> tuple[Path, str] | None:
    if not isinstance(ref_info, dict):
        return None
    wav_raw = str(ref_info.get("ref_wav") or "").strip()
    txt = str(ref_info.get("ref_text") or "").strip()
    if not wav_raw or len(txt) < 4:
        return None
    p = Path(wav_raw)
    if p.exists() and p.stat().st_size > 1024:
        return (p, txt)
    return None


def _run_hybrid_tts(job: dict[str, Any]) -> dict[str, Any]:
    import soundfile as sf
    import torch

    qwen_dir = Path(str(job.get("qwen_model_dir") or ""))
    qwen_ready = qwen_dir.exists() and (qwen_dir / "model.safetensors").exists()

    qwen_base_dir = Path(str(job.get("qwen_base_dir") or ""))
    qwen_base_ready = qwen_base_dir.exists() and (qwen_base_dir / "model.safetensors").exists()
    prefer_qwen_clone = bool(job.get("prefer_qwen_clone")) and qwen_base_ready

    f5_ckpt = Path(str(job.get("f5_spanish_ckpt") or ""))
    f5_vocab = Path(str(job.get("f5_spanish_vocab") or ""))
    f5_vocos = Path(str(job.get("f5_vocos_dir") or ""))
    f5_vocos_ok = f5_vocos.exists() and (
        (f5_vocos / "pytorch_model.bin").exists() or (f5_vocos / "model.safetensors").exists()
    )
    f5_ready = f5_ckpt.exists() and f5_vocab.exists() and f5_vocos_ok

    if not qwen_ready and not qwen_base_ready and not f5_ready:
        return {
            "ok": False,
            "error": f"No TTS weights found at {qwen_dir}, {qwen_base_dir} or {f5_ckpt}",
            "lines": [],
        }

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cast_map: dict[str, dict[str, str]] = {
        str(c["speaker_id"]): c for c in (job.get("cast") or [])
    }
    voice_refs: dict[str, dict[str, Any]] = dict(job.get("voice_references") or {})
    raw_lines: list[dict[str, Any]] = list(job.get("lines") or [])

    # Partition lines:
    # - When `prefer_qwen_clone` & Qwen3-TTS-1.7B-Base ready -> neural LLM voice cloning (highest human realism!)
    # - Otherwise speakers with an existing reference clip -> F5-TTS Spanish clone (ultra-fast for 150-line chat stories!)
    # - Brand-new speakers -> first line designed by Qwen3-TTS VoiceDesign, then subsequent lines cloned!
    qwen_queue: list[dict[str, Any]] = []
    qwen_clone_queue: list[dict[str, Any]] = []
    f5_queue: list[dict[str, Any]] = []
    seen_new_speakers: set[str] = set()

    for item in raw_lines:
        sid = str(item["speaker_id"])
        cast_info = cast_map.get(sid) or {}
        lang = str(item.get("language") or cast_info.get("language") or "Spanish").lower()
        is_spanish = ("span" in lang) or ("espa" in lang) or lang in ("es", "es-es", "es-mx", "es-419")
        has_saved_ref = _valid_ref(voice_refs.get(sid)) is not None

        if prefer_qwen_clone and (has_saved_ref or sid in seen_new_speakers):
            qwen_clone_queue.append(item)
        elif f5_ready and is_spanish and (has_saved_ref or sid in seen_new_speakers):
            f5_queue.append(item)
        elif qwen_ready:
            qwen_queue.append(item)
            seen_new_speakers.add(sid)
        elif qwen_base_ready and has_saved_ref:
            qwen_clone_queue.append(item)
        elif f5_ready and has_saved_ref:
            f5_queue.append(item)

    results_by_idx: dict[int, dict[str, Any]] = {}
    session_refs: dict[str, tuple[Path, str]] = {}
    for sid, ref_info in voice_refs.items():
        parsed = _valid_ref(ref_info)
        if parsed is not None:
            session_refs[sid] = parsed

    # Phase 1: Qwen3-TTS VoiceDesign for brand-new speakers (then unload completely before F5-TTS!)
    if qwen_queue and qwen_ready:
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        qwen_model = Qwen3TTSModel.from_pretrained(
            str(qwen_dir),
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        try:
            for item in qwen_queue:
                sid = str(item["speaker_id"])
                text = str(item["text"]).strip()
                out_wav = Path(str(item["output_wav"]))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                cast_info = cast_map.get(sid) or {}
                voice_desc = str(
                    item.get("voice_description")
                    or cast_info.get("voice_description")
                    or "Natural adult Spanish voice, warm clear cinematic articulation."
                )
                emotion = str(item.get("emotion") or "").strip()
                instruct = (
                    f"{voice_desc} Delivery tone: {emotion}."
                    if emotion and emotion.lower() not in ("natural", "neutral")
                    else voice_desc
                )
                language = str(item.get("language") or cast_info.get("language") or "Spanish")

                if job.get("repair"):
                    instruct += " Speak at a measured conversational pace. Enunciate every word clearly."
                seed = _speaker_seed(f"{sid}_repair" if job.get("repair") else sid)
                torch.manual_seed(seed)
                if torch.cuda.is_available():
                    torch.cuda.manual_seed_all(seed)

                wavs, sr = qwen_model.generate_voice_design(
                    text=text,
                    instruct=instruct,
                    language=language,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.9,
                )
                wav = _trim_edge_silence(wavs[0], int(sr))
                sf.write(str(out_wav), wav, int(sr))
                dur_s = round(len(wav) / float(sr), 3)
                idx = int(item["index"])
                results_by_idx[idx] = {
                    "index": idx,
                    "speaker_id": sid,
                    "output_wav": str(out_wav),
                    "sample_rate": int(sr),
                    "duration_s": dur_s,
                    "start_s": float(item.get("start_s", 0.0)),
                    "engine": "qwen3_tts_voicedesign",
                }
                if sid not in session_refs and dur_s >= 0.9 and len(text) >= 6:
                    session_refs[sid] = (out_wav, text)
        finally:
            del qwen_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Phase 1.5: Qwen3-TTS-12Hz-1.7B-Base neural LLM voice cloning (maximum natural human prosody!)
    if qwen_clone_queue and qwen_base_ready:
        import numpy as np
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        base_model = Qwen3TTSModel.from_pretrained(
            str(qwen_base_dir),
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        try:
            cached_clone_prompts: dict[str, Any] = {}
            repair = bool(job.get("repair"))
            repair_attempt = int(job.get("repair_attempt") or (1 if repair else 0))
            for item in qwen_clone_queue:
                sid = str(item["speaker_id"])
                text = str(item["text"]).strip()
                out_wav = Path(str(item["output_wav"]))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                ref = session_refs.get(sid)
                if ref is None:
                    if f5_ready:
                        f5_queue.append(item)
                    continue
                ref_wav, ref_txt = ref
                cast_info = cast_map.get(sid) or {}
                language = str(item.get("language") or cast_info.get("language") or "Spanish")
                try:
                    if sid not in cached_clone_prompts:
                        cached_clone_prompts[sid] = base_model.create_voice_clone_prompt(
                            ref_audio=str(ref_wav),
                            ref_text=ref_txt,
                            x_vector_only_mode=False,
                        )
                    seed_tag = f"qclone_{sid}_{item.get('repair_seed', item['index'])}" + (
                        f"_repair{repair_attempt}" if repair_attempt > 0 else ""
                    )
                    seed = _speaker_seed(seed_tag)
                    torch.manual_seed(seed)
                    if torch.cuda.is_available():
                        torch.cuda.manual_seed_all(seed)

                    wavs, sr = base_model.generate_voice_clone(
                        text=text,
                        language=language,
                        voice_clone_prompt=cached_clone_prompts[sid],
                        do_sample=True,
                        temperature=0.68 if repair else 0.75,
                        top_p=0.9,
                    )
                    wav = _trim_edge_silence(wavs[0], int(sr))
                    arr_w = np.asarray(wav, dtype=np.float32)
                    peak_w = float(np.max(np.abs(arr_w))) if arr_w.size else 0.0
                    if peak_w > 0.88:
                        arr_w = arr_w * (0.88 / peak_w)
                    sf.write(str(out_wav), arr_w, int(sr))
                    dur_s = round(len(arr_w) / float(sr), 3)
                    idx = int(item["index"])
                    results_by_idx[idx] = {
                        "index": idx,
                        "speaker_id": sid,
                        "output_wav": str(out_wav),
                        "sample_rate": int(sr),
                        "duration_s": dur_s,
                        "start_s": float(item.get("start_s", 0.0)),
                        "engine": "qwen3_tts_voiceclone",
                    }
                except Exception:  # noqa: BLE001 - safe fallback to F5-TTS
                    if f5_ready:
                        f5_queue.append(item)
        finally:
            del base_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Phase 2: F5-TTS Spanish zero-shot voice cloning for recurring & intra-scene lines (~744 MiB VRAM)
    fallback_to_qwen: list[dict[str, Any]] = []
    if f5_queue and f5_ready:
        _install_torchaudio_soundfile_shim()
        from f5_tts.api import F5TTS

        f5_model = F5TTS(
            model="F5TTS_Base",
            ckpt_file=str(f5_ckpt),
            vocab_file=str(f5_vocab),
            vocoder_local_path=str(f5_vocos),
            device=device,
        )
        try:
            for item in f5_queue:
                sid = str(item["speaker_id"])
                text = str(item["text"]).strip()
                out_wav = Path(str(item["output_wav"]))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                ref = session_refs.get(sid)
                if ref is None:
                    fallback_to_qwen.append(item)
                    continue
                ref_wav, ref_txt = ref
                try:
                    repair = bool(job.get("repair"))
                    repair_attempt = int(job.get("repair_attempt") or (1 if repair else 0))
                    fast_batch = bool(job.get("fast_batch_mode"))
                    ref_dur = float(sf.info(str(ref_wav)).duration)
                    duration = spanish_duration(text, ref_dur, repair)
                    if fast_batch or repair:
                        # Prevent F5-TTS flow-matching alignment collapse ("scrambled mixed-voices burst")
                        # whenever a fast reference WAV or inner punctuation (`,` / `.` / `?`) would compress
                        # the generated mel frames below natural Spanish speaking + pause duration!
                        toks = [w for w in text.split() if any(ch.isalpha() for ch in w)]
                        letters = sum(sum(1 for ch in w if ch.isalpha()) for w in toks)
                        inner_commas = text[:-1].count(",")
                        inner_breaks = text[:-1].count(".") + text[:-1].count("?")
                        pause_pad = inner_commas * 0.18 + inner_breaks * 0.28 + (0.22 if repair else 0.0)
                        rate_tok = 2.55 if repair else 2.85
                        rate_chr = 13.0 if repair else 14.2
                        min_gen_s = max(0.95, len(toks) / rate_tok + pause_pad, letters / rate_chr + pause_pad)
                        eff_speed = 0.90 if repair else 0.95
                        ref_bytes = max(1, len(ref_txt.encode("utf-8")))
                        gen_bytes = max(1, len(text.encode("utf-8")))
                        est_default_s = (gen_bytes / float(ref_bytes)) * ref_dur / eff_speed
                        if repair or est_default_s < min_gen_s or len(toks) <= 4 or ref_dur < 4.0:
                            floor_dur = round(ref_dur + min_gen_s, 3)
                            duration = max(duration or 0.0, floor_dur)
                    seed_tag = f"{sid}_{item.get('repair_seed', item['index'])}" + (
                        f"_repair{repair_attempt}" if repair_attempt > 0 else ""
                    )
                    wav, sr, _spec = f5_model.infer(
                        ref_file=str(ref_wav),
                        ref_text=ref_txt,
                        gen_text=text,
                        file_wave=str(out_wav),
                        nfe_step=40 if repair else (36 if fast_batch else 32),
                        cfg_strength=2.10 if repair else (1.90 if fast_batch else 2.0),
                        speed=0.90 if repair else (0.95 if fast_batch else 1.0),
                        seed=_speaker_seed(seed_tag),
                        fix_duration=duration,
                    )
                    wav = _trim_edge_silence(wav, int(sr))
                    # Soft peak-ceiling prevents clipping distortion on emphatic words
                    import numpy as np

                    arr_w = np.asarray(wav, dtype=np.float32)
                    peak_w = float(np.max(np.abs(arr_w))) if arr_w.size else 0.0
                    if peak_w > 0.88:
                        arr_w = arr_w * (0.88 / peak_w)
                    sf.write(str(out_wav), arr_w, int(sr))
                    dur_s = round(len(arr_w) / float(sr), 3)
                    idx = int(item["index"])
                    results_by_idx[idx] = {
                        "index": idx,
                        "speaker_id": sid,
                        "output_wav": str(out_wav),
                        "sample_rate": int(sr),
                        "duration_s": dur_s,
                        "start_s": float(item.get("start_s", 0.0)),
                        "engine": "f5_tts_spanish_clone",
                    }
                except Exception:  # noqa: BLE001
                    fallback_to_qwen.append(item)
        finally:
            del f5_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    # Safe fallback if any F5 line lacked a valid reference clip
    if fallback_to_qwen and qwen_ready:
        from qwen_tts import Qwen3TTSModel

        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        qwen_model = Qwen3TTSModel.from_pretrained(
            str(qwen_dir),
            device_map=device,
            dtype=dtype,
            attn_implementation="sdpa",
        )
        try:
            for item in fallback_to_qwen:
                sid = str(item["speaker_id"])
                text = str(item["text"]).strip()
                out_wav = Path(str(item["output_wav"]))
                out_wav.parent.mkdir(parents=True, exist_ok=True)
                cast_info = cast_map.get(sid) or {}
                voice_desc = str(
                    item.get("voice_description")
                    or cast_info.get("voice_description")
                    or "Natural adult Spanish voice, warm clear cinematic articulation."
                )
                language = str(item.get("language") or cast_info.get("language") or "Spanish")
                wavs, sr = qwen_model.generate_voice_design(
                    text=text,
                    instruct=voice_desc,
                    language=language,
                    do_sample=True,
                    temperature=0.75,
                    top_p=0.9,
                )
                wav = _trim_edge_silence(wavs[0], int(sr))
                sf.write(str(out_wav), wav, int(sr))
                dur_s = round(len(wav) / float(sr), 3)
                idx = int(item["index"])
                results_by_idx[idx] = {
                    "index": idx,
                    "speaker_id": sid,
                    "output_wav": str(out_wav),
                    "sample_rate": int(sr),
                    "duration_s": dur_s,
                    "start_s": float(item.get("start_s", 0.0)),
                    "engine": "qwen3_tts_voicedesign",
                }
        finally:
            del qwen_model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    ordered = [results_by_idx[i] for i in sorted(results_by_idx)]
    engines_used = sorted({str(r["engine"]) for r in ordered})
    return {
        "ok": True,
        "engine": "+".join(engines_used) if engines_used else "qwen3_tts_voicedesign",
        "lines": ordered,
    }


def main() -> int:
    if len(sys.argv) < 3:
        sys.stderr.write("Usage: tts_worker.py <job.json> <result.json>\n")
        return 2

    job_path = Path(sys.argv[1])
    res_path = Path(sys.argv[2])
    job = json.loads(job_path.read_text(encoding="utf-8"))

    try:
        if job.get("fast_batch_mode"):
            payload = _run_hybrid_tts(job)
        else:
            payload = verified_synthesis(job, _run_hybrid_tts)
    except ValueError as exc:
        payload = {"ok": False, "error": str(exc)}

    res_path.parent.mkdir(parents=True, exist_ok=True)
    res_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0 if payload.get("ok") else 1


if __name__ == "__main__":
    raise SystemExit(main())
