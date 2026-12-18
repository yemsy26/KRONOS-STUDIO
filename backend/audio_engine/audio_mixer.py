"""Broadcast-grade FFmpeg audio mixer: multi-voice sequencing, Foley sidechain ducking, and -14 LUFS master."""

from __future__ import annotations

import shutil
import subprocess
import uuid
from pathlib import Path
from typing import Any

from backend.audio_engine.tts_client import SynthesizedLine
from backend.image_engine.base import MediaEngineError
from backend.image_engine.video_utils import find_ffmpeg_executable, probe_video_metadata


def _resolve_non_overlapping_starts(lines: list[SynthesizedLine], min_gap_s: float = 0.14) -> list[tuple[SynthesizedLine, float]]:
    """Prevent accidental speech overlap when a TTS line runs slightly longer than estimated."""
    ordered = sorted(lines, key=lambda item: (item.start_s, item.index))
    placed: list[tuple[SynthesizedLine, float]] = []
    cursor_end = 0.0
    for ln in ordered:
        effective_start = max(ln.start_s, cursor_end + min_gap_s) if placed else max(0.0, ln.start_s)
        placed.append((ln, round(effective_start, 3)))
        cursor_end = effective_start + max(0.2, ln.duration_s)
    return placed


def build_speech_track_wav(
    *,
    dialogue_lines: list[SynthesizedLine],
    duration_s: float,
    output_path: Path,
    only_on_camera: bool = True,
    sample_rate: int = 16000,
    timeout_sec: float = 45.0,
) -> dict[str, Any]:
    """Render a clean mono 16 kHz PCM WAV aligned to the exact final mix timeline for Lip-Sync.

    Computes non-overlapping timestamps across ALL valid lines first (matching `mix_audio_into_video`),
    then keeps only `on_camera=True` lines padded with exact silence elsewhere so the mouth stays
    naturally closed during pauses and off-screen narration.
    """
    valid_all = [
        ln for ln in dialogue_lines if ln.wav_path.exists() and ln.wav_path.stat().st_size > 44
    ]
    if not valid_all:
        return {"created": False, "on_camera_count": 0, "active_intervals": []}

    placed_all = _resolve_non_overlapping_starts(valid_all)
    selected = (
        [(ln, start_s) for ln, start_s in placed_all if ln.on_camera]
        if only_on_camera
        else placed_all
    )
    if not selected:
        return {"created": False, "on_camera_count": 0, "active_intervals": []}

    dur = max(0.5, float(duration_s))
    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = find_ffmpeg_executable()

    cmd: list[str] = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y"]
    filter_parts: list[str] = []
    labels: list[str] = []
    active_intervals: list[tuple[float, float]] = []

    for pos, (ln, start_s) in enumerate(selected):
        cmd.extend(["-i", str(ln.wav_path)])
        delay_ms = max(0, round(start_s * 1000))
        lbl = f"s{pos}"
        filter_parts.append(
            f"[{pos}:a]aformat=sample_rates={sample_rate}:channel_layouts=mono,"
            f"adelay={delay_ms}|{delay_ms}[{lbl}]"
        )
        labels.append(f"[{lbl}]")
        end_s = min(dur, round(start_s + max(0.15, ln.duration_s), 3))
        if start_s < dur:
            active_intervals.append((round(start_s, 3), end_s))

    if len(labels) == 1:
        filter_parts.append(
            f"{labels[0]}apad=whole_dur={dur:.3f},atrim=0:{dur:.3f}[out]"
        )
    else:
        filter_parts.append(
            f"{''.join(labels)}amix=inputs={len(labels)}:duration=longest:dropout_transition=0:normalize=0,"
            f"apad=whole_dur={dur:.3f},atrim=0:{dur:.3f}[out]"
        )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "[out]",
            "-c:a",
            "pcm_s16le",
            "-ar",
            str(sample_rate),
            "-ac",
            "1",
            str(dest),
        ]
    )
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        dest.unlink(missing_ok=True)
        raise MediaEngineError("Tiempo agotado al construir pista de voz para Lip-Sync.") from exc

    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size <= 44:
        dest.unlink(missing_ok=True)
        err = (proc.stderr or proc.stdout or "sin salida válida").strip()
        raise MediaEngineError(f"ffmpeg falló al construir pista de voz para Lip-Sync: {err}")

    return {
        "created": True,
        "output_path": dest,
        "on_camera_count": len(selected),
        "speakers": sorted({ln.speaker_id for ln, _ in selected}),
        "active_intervals": active_intervals,
        "duration_s": round(dur, 3),
    }


def mix_audio_into_video(
    *,
    video_path: Path,
    dialogue_lines: list[SynthesizedLine] | None = None,
    foley_path: Path | None = None,
    output_path: Path | None = None,
    target_lufs: float = -14.0,
    timeout_sec: float = 90.0,
) -> dict[str, Any]:
    """Mix realistic multi-voice dialogue + synchronized Foley into `video_path` at `-14 LUFS` (lossless video copy).

    When both dialogue and Foley are present, applies automatic sidechain compression so ambient SFX
    ducks cleanly under speech and swells smoothly during pauses.
    """
    src_video = Path(video_path)
    if not src_video.exists() or src_video.stat().st_size == 0:
        raise FileNotFoundError(f"Video file missing or empty for audio mix: {src_video}")

    valid_lines = [
        ln for ln in (dialogue_lines or []) if ln.wav_path.exists() and ln.wav_path.stat().st_size > 44
    ]
    has_foley = bool(foley_path is not None and foley_path.exists() and foley_path.stat().st_size > 44)
    if not valid_lines and not has_foley:
        return {"mixed": False, "has_dialogue": False, "has_foley": False, "output_path": src_video}

    ffmpeg_exe = find_ffmpeg_executable()
    meta = probe_video_metadata(src_video)
    video_dur_s = max(1.0, (meta.get("duration_ms") or 3000) / 1000.0)

    in_place = output_path is None
    dest = (
        src_video.with_name(f"{src_video.stem}_mux_{uuid.uuid4().hex[:8]}{src_video.suffix}")
        if in_place
        else Path(output_path)
    )
    dest.parent.mkdir(parents=True, exist_ok=True)

    cmd: list[str] = [ffmpeg_exe, "-hide_banner", "-loglevel", "error", "-y", "-i", str(src_video)]
    input_idx = 1
    filter_parts: list[str] = []

    voice_bus_label: str | None = None
    placed_lines = _resolve_non_overlapping_starts(valid_lines)
    if placed_lines:
        voice_labels: list[str] = []
        for pos, (ln, start_s) in enumerate(placed_lines):
            cmd.extend(["-i", str(ln.wav_path)])
            delay_ms = max(0, round(start_s * 1000))
            lbl = f"vln{pos}"
            filter_parts.append(
                f"[{input_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
                f"highpass=f=75,adelay={delay_ms}|{delay_ms}[{lbl}]"
            )
            voice_labels.append(f"[{lbl}]")
            input_idx += 1

        if len(voice_labels) == 1:
            filter_parts.append(
                f"{voice_labels[0]}acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,"
                f"apad=whole_dur={video_dur_s:.3f},atrim=0:{video_dur_s:.3f}[voice_raw]"
            )
        else:
            joined = "".join(voice_labels)
            filter_parts.append(
                f"{joined}amix=inputs={len(voice_labels)}:duration=longest:dropout_transition=0:normalize=0,"
                f"acompressor=threshold=-18dB:ratio=2.5:attack=10:release=120,"
                f"apad=whole_dur={video_dur_s:.3f},atrim=0:{video_dur_s:.3f}[voice_raw]"
            )
        voice_bus_label = "voice_raw"

    foley_bus_label: str | None = None
    if has_foley and foley_path is not None:
        cmd.extend(["-i", str(foley_path)])
        foley_vol = "0.42" if voice_bus_label else "0.90"
        filter_parts.append(
            f"[{input_idx}:a]aformat=sample_rates=44100:channel_layouts=stereo,"
            f"volume={foley_vol},apad=whole_dur={video_dur_s:.3f},atrim=0:{video_dur_s:.3f}[foley_raw]"
        )
        foley_bus_label = "foley_raw"
        input_idx += 1

    if voice_bus_label and foley_bus_label:
        # Automatic broadcast sidechain ducking: ambient SFX ducks cleanly while characters speak
        filter_parts.append(f"[{voice_bus_label}]asplit=2[voice_mix][voice_sc]")
        filter_parts.append(
            f"[{foley_bus_label}][voice_sc]sidechaincompress=threshold=0.025:ratio=5.0:attack=20:release=320[foley_duck]"
        )
        filter_parts.append(
            "[voice_mix][foley_duck]amix=inputs=2:duration=first:dropout_transition=0:normalize=0,"
            f"loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
        )
    elif voice_bus_label:
        filter_parts.append(
            f"[{voice_bus_label}]loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
        )
    else:
        assert foley_bus_label is not None
        filter_parts.append(
            f"[{foley_bus_label}]loudnorm=I={target_lufs:.1f}:TP=-1.5:LRA=11[aout]"
        )

    cmd.extend(
        [
            "-filter_complex",
            ";".join(filter_parts),
            "-map",
            "0:v:0",
            "-map",
            "[aout]",
            "-c:v",
            "copy",
            "-c:a",
            "aac",
            "-b:a",
            "192k",
            "-ar",
            "44100",
            "-shortest",
            "-movflags",
            "+faststart",
            str(dest),
        ]
    )

    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_sec, check=False)
    except subprocess.TimeoutExpired as exc:
        dest.unlink(missing_ok=True)
        raise MediaEngineError(f"Tiempo agotado al mezclar audio en {src_video.name}.") from exc

    if proc.returncode != 0 or not dest.exists() or dest.stat().st_size < 1024:
        dest.unlink(missing_ok=True)
        err = (proc.stderr or proc.stdout or "sin salida válida").strip()
        raise MediaEngineError(f"ffmpeg falló al mezclar audio: {err}")

    if in_place:
        dest.replace(src_video)
        final_out = src_video
    else:
        final_out = dest

    dialogue_timeline = [
        {
            "speaker_id": ln.speaker_id,
            "text": ln.text,
            "start_s": round(start_s, 3),
            "end_s": round(min(video_dur_s, start_s + max(0.2, ln.duration_s)), 3),
            "on_camera": bool(ln.on_camera),
        }
        for ln, start_s in placed_lines
    ]

    return {
        "mixed": True,
        "has_dialogue": bool(placed_lines),
        "has_foley": has_foley,
        "dialogue_count": len(placed_lines),
        "dialogue_timeline": dialogue_timeline,
        "speakers": sorted({ln.speaker_id for ln, _ in placed_lines}),
        "target_lufs": target_lufs,
        "output_path": final_out,
        "size_bytes": final_out.stat().st_size,
    }


def has_audio_stream(video_path: Path) -> bool:
    """Return True if `video_path` contains a valid decoded audio stream via `ffprobe`."""
    ffprobe = shutil.which("ffprobe")
    if not ffprobe or not video_path.exists():
        return False
    try:
        proc = subprocess.run(
            [
                ffprobe,
                "-v",
                "error",
                "-select_streams",
                "a:0",
                "-show_entries",
                "stream=codec_type",
                "-of",
                "default=nw=1:nk=1",
                str(video_path),
            ],
            capture_output=True,
            text=True,
            timeout=10.0,
            check=False,
        )
        return proc.returncode == 0 and "audio" in (proc.stdout or "").lower()
    except (OSError, subprocess.TimeoutExpired):
        return False
