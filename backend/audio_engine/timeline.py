"""One measured speech timeline for rendering, mouth animation, mixing and subtitles."""

from __future__ import annotations

import asyncio
import math
import subprocess
import wave
from dataclasses import dataclass
from pathlib import Path

from backend.audio_engine.audio_director import AudioScript
from backend.audio_engine.tts_client import SynthesizedLine
from backend.image_engine.video_utils import find_ffmpeg_executable


@dataclass
class PreparedAudio:
    script: AudioScript
    lines: list[SynthesizedLine]
    cloned: list[str]
    music_task: asyncio.Task | None = None


class DialogueTooLong(ValueError):
    """The measured speech cannot fit even after moderate tempo correction."""


def wan_frames(seconds: float, fps: int) -> int:
    """Cover the entire interval, including Wan's shared boundary frame."""
    return min(121, max(17, 4 * math.ceil(seconds * fps / 4 - 1e-8) + 1))


def _measure(path: Path) -> float:
    with wave.open(str(path), "rb") as wav:
        return wav.getnframes() / wav.getframerate()


def fit_dialogue(
    audio: PreparedAudio,
    duration: float,
    count: int,
    fps: int,
    work_dir: Path,
    max_frames: int = 121,
) -> list[float]:
    """Return absolute shot boundaries. Borrow time before moving a line across a cut."""
    lines = sorted(audio.lines, key=lambda line: (line.start_s, line.index))
    gap = 0.14
    for line in lines:
        line.duration_s = _measure(line.wav_path)
    speech = sum(max(0.2, line.duration_s) for line in lines)
    available = duration - gap * (len(lines) - 1) - 0.16
    if lines and speech > available:
        # Only compress dense speech slightly, without changing pitch or trimming words.
        # A line near its articulation limit must not be rushed again during fitting.
        limits = [min(1.15, line.voice_check.get("max_tempo", 1.15)) for line in lines]
        required = sum(max(.2, line.duration_s) / limit for line, limit in zip(lines, limits, strict=True))
        target = available - 0.025 * len(lines)
        if required > target:
            raise DialogueTooLong(
                f"El diálogo requiere al menos {required + gap * len(lines) + .16:.1f} s. "
                "Acorta el texto o aumenta la duración."
            )
        share = (speech - target) / (speech - required)
        for line, limit in zip(lines, limits, strict=True):
            tempo = 1 / (1 - share * (1 - 1 / limit))
            if tempo <= 1:
                continue
            dest = work_dir / f"timed_{line.index}.wav"
            subprocess.run(
                [
                    find_ffmpeg_executable(),
                    "-v",
                    "error",
                    "-y",
                    "-i",
                    str(line.wav_path),
                    "-af",
                    f"atempo={tempo:.6f}",
                    str(dest),
                ],
                timeout=60,
                check=True,
            )
            line.wav_path = dest
            line.duration_s = _measure(dest)

    nominal = duration / count
    capacity = (max_frames - 1) / fps
    groups: list[list[SynthesizedLine]] = [[] for _ in range(count)]
    for line in lines:
        requested = audio.script.dialogue_lines[line.index].shot_index
        idx = requested - 1 if requested else int(line.start_s / nominal)
        groups[min(count - 1, max(0, idx))].append(line)
    ends = [round(i * nominal * fps) / fps for i in range(count)] + [duration]
    # When a line needs more room, extend its shot into the next one if possible.
    for i, group in enumerate(groups[:-1]):
        if not group:
            continue
        need = sum(max(0.2, line.duration_s) + gap for line in group) + 0.15
        limit = min(ends[i] + capacity, ends[i + 2] - min(1.0, nominal))
        if ends[i + 1] < ends[i] + need <= limit:
            ends[i + 1] = min(limit, math.ceil((ends[i] + need) * fps) / fps)

    ordered = [line for group in groups for line in group]
    remaining = sum(max(0.2, line.duration_s) + gap for line in ordered)
    cursor = 0.08
    for i, group in enumerate(groups):
        local = sum(max(0.2, line.duration_s) + gap for line in group)
        for line in group:
            latest = min(ends[i + 1] - local + gap - 0.08, duration - remaining + gap - 0.08)
            preferred = max(ends[i] + 0.08, line.start_s)
            if line.on_camera and i == 0 and line is ordered[0]:
                preferred = min(0.65, preferred)
            line.start_s = round(max(cursor, min(preferred, latest)), 3)
            step = max(0.2, line.duration_s) + gap
            cursor = line.start_s + step
            remaining -= step
            local -= step
    if ordered and cursor - gap > duration:
        raise DialogueTooLong("El diálogo completo no cabe en la duración solicitada.")
    audio.lines = ordered
    return ends
