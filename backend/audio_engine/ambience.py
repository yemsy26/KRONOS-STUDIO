"""Overlapping MMAudio windows with absolute timestamps and bounded gain matching."""

from __future__ import annotations

import itertools
import math
import re
import statistics
import subprocess
from pathlib import Path

from backend.image_engine.video_utils import find_ffmpeg_executable

OVERLAP = 0.40


def windows(duration: float, maximum: float) -> list[tuple[float, float]]:
    # Use centiseconds (MMAudio's precision). Redistribute a short tail across all windows.
    total = math.ceil(duration * 100 - 1e-6)
    size = round(max(2, min(10, maximum)) * 100)
    overlap = round(OVERLAP * 100)
    count = max(1, math.ceil((total - overlap) / (size - overlap)))
    cuts = [round(i * (total - overlap) / count) for i in range(count + 1)]
    return [(a / 100, (b + overlap - a) / 100) for a, b in itertools.pairwise(cuts)]


def speech_safe(start: float, length: float, intervals: list[tuple[float, float]] | None) -> bool:
    # The loader reads four extra frames at 25 fps. Leave a margin around both edges.
    return intervals is None or any(
        a < start + length + 0.25 and b > start - 0.25 for a, b in intervals
    )


def _level(ffmpeg: str, path: Path) -> float | None:
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-nostats",
            "-i",
            str(path),
            "-af",
            "volumedetect",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        timeout=20,
        check=False,
    )
    match = re.search(rb"mean_volume: ([-.0-9]+) dB", proc.stderr)
    return float(match[1]) if match else None


def join_ambience(paths: list[Path], lengths: list[float], duration: float, dest: Path) -> None:
    ffmpeg = find_ffmpeg_executable()
    levels = [_level(ffmpeg, path) for path in paths]
    target = statistics.median([v for v in levels if v is not None and v > -65] or [-36])
    cmd = [ffmpeg, "-v", "error", "-y"]
    filters = []
    last = "a0"
    for i, (path, length, level) in enumerate(zip(paths, lengths, levels, strict=True)):
        cmd.extend(["-i", str(path)])
        gain = max(-4, min(4, target - level)) if level is not None and level > -65 else 0
        filters.append(
            f"[{i}:a]aformat=sample_rates=44100:channel_layouts=stereo,volume={gain:.2f}dB,"
            f"apad=whole_dur={length:.2f},atrim=end={length:.2f},asetpts=PTS-STARTPTS[a{i}]"
        )
        if i:
            filters.append(f"[{last}][a{i}]acrossfade=d={OVERLAP}:c1=qsin:c2=qsin[m{i}]")
            last = f"m{i}"
    filters.append(f"[{last}]atrim=end={duration:.4f},alimiter=limit=0.97:level=0:latency=1[out]")
    cmd.extend(["-filter_complex", ";".join(filters), "-map", "[out]", str(dest)])
    subprocess.run(cmd, check=True, capture_output=True, timeout=max(60, duration))
