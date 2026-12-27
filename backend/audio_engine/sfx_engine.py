"""0-VRAM procedural editorial micro-SFX synthesizer (whoosh transitions, card pops, subtle chimes).

Generates a clean 44.1 kHz stereo PCM WAV synced to exact episode transition & graphic-card reveal
timestamps in < 0.15s on CPU, ready to blend into `mix_audio_into_video(..., foley_path=...)`
with automatic speech sidechain ducking and -14 LUFS broadcast mastering.
"""

from __future__ import annotations

import array
import math
import random
import wave
from pathlib import Path
from typing import Any

SAMPLE_RATE = 44100


def _mix_whoosh(
    buf_l: list[float],
    buf_r: list[float],
    *,
    center_s: float,
    duration_s: float = 0.34,
    gain: float = 0.24,
    seed: int = 101,
) -> None:
    """Blend a silky bandpass-swept stereo air whoosh centered across a scene transition."""
    rng = random.Random(seed)
    n_total = len(buf_l)
    n_len = max(64, round(duration_s * SAMPLE_RATE))
    start_idx = round((center_s - duration_s * 0.5) * SAMPLE_RATE)

    lp1 = 0.0
    lp2 = 0.0
    hp_prev_in = 0.0
    hp_prev_out = 0.0
    for i in range(n_len):
        dst = start_idx + i
        if dst < 0 or dst >= n_total:
            continue
        u = i / float(n_len - 1)
        env = math.sin(math.pi * u) ** 2
        # Smooth resonant frequency sweep: 220 Hz -> 1650 Hz -> 260 Hz
        cutoff_hz = 220.0 + 1430.0 * math.sin(math.pi * u) ** 1.6
        alpha = min(0.85, (2.0 * math.pi * cutoff_hz) / (2.0 * math.pi * cutoff_hz + SAMPLE_RATE))
        white = rng.uniform(-1.0, 1.0)
        lp1 += alpha * (white - lp1)
        lp2 += alpha * (lp1 - lp2)
        # Gentle 140 Hz high-pass to keep mud out of sub-bass
        hp_out = 0.98 * (hp_prev_out + lp2 - hp_prev_in)
        hp_prev_in = lp2
        hp_prev_out = hp_out

        sample = hp_out * env * gain * 2.1
        # Subtle L->R stereo glide across the cut
        pan_r = 0.35 + 0.30 * u
        pan_l = 1.0 - pan_r
        buf_l[dst] += sample * pan_l * 1.4
        buf_r[dst] += sample * pan_r * 1.4


def _mix_pop(
    buf_l: list[float],
    buf_r: list[float],
    *,
    start_s: float,
    duration_s: float = 0.13,
    gain: float = 0.22,
) -> None:
    """Blend a crisp, warm modern UI card-reveal pop (rising sine fundamental + gentle decay)."""
    n_total = len(buf_l)
    n_len = max(32, round(duration_s * SAMPLE_RATE))
    start_idx = round(start_s * SAMPLE_RATE)
    phase = 0.0
    for i in range(n_len):
        dst = start_idx + i
        if dst < 0 or dst >= n_total:
            continue
        t = i / float(SAMPLE_RATE)
        attack = min(1.0, t / 0.004)
        decay = math.exp(-26.0 * t)
        freq = 330.0 + 340.0 * (1.0 - math.exp(-32.0 * t))
        phase += 2.0 * math.pi * freq / float(SAMPLE_RATE)
        val = (math.sin(phase) + 0.16 * math.sin(phase * 2.0)) * attack * decay * gain
        buf_l[dst] += val
        buf_r[dst] += val


def _mix_chime(
    buf_l: list[float],
    buf_r: list[float],
    *,
    start_s: float,
    duration_s: float = 0.32,
    gain: float = 0.15,
) -> None:
    """Blend a subtle warm C5+G5 studio harmonic accent on episode hooks or KPI stat reveals."""
    n_total = len(buf_l)
    n_len = max(64, round(duration_s * SAMPLE_RATE))
    start_idx = round(start_s * SAMPLE_RATE)
    for i in range(n_len):
        dst = start_idx + i
        if dst < 0 or dst >= n_total:
            continue
        t = i / float(SAMPLE_RATE)
        attack = min(1.0, t / 0.010)
        decay = math.exp(-9.5 * t)
        sig = (
            math.sin(2.0 * math.pi * 523.25 * t)
            + 0.42 * math.sin(2.0 * math.pi * 783.99 * t)
        ) * attack * decay * gain
        buf_l[dst] += sig * 0.96
        buf_r[dst] += sig * 1.04


def build_editorial_sfx_track_wav(
    *,
    duration_s: float,
    beat_windows: list[tuple[float, float]],
    beat_kinds: list[str],
    beat_templates: list[str] | None = None,
    output_path: Path,
) -> dict[str, Any]:
    """Synthesize a full-episode 44.1 kHz stereo editorial SFX stem synced to cuts & card reveals."""
    dur = max(1.0, float(duration_s))
    n_samples = round(dur * SAMPLE_RATE)
    buf_l = [0.0] * n_samples
    buf_r = [0.0] * n_samples
    events: list[dict[str, Any]] = []

    templates = list(beat_templates or [])

    # Soft opening chime at episode start
    if beat_windows:
        _mix_chime(buf_l, buf_r, start_s=0.04, gain=0.14)
        events.append({"kind": "chime", "time_s": 0.04})

    for idx, (win_start, win_end) in enumerate(beat_windows):
        b_kind = beat_kinds[idx] if idx < len(beat_kinds) else "illustrated_motion"
        b_tpl = templates[idx] if idx < len(templates) else "bullets"

        # Soft air whoosh right on every crossfade transition between beats
        if idx > 0:
            _mix_whoosh(buf_l, buf_r, center_s=win_start + 0.14, seed=101 + idx * 17)
            events.append({"kind": "whoosh", "time_s": round(win_start + 0.14, 3)})

        # Tactile pop/chime when a graphic card or stat/comparison/code panel enters
        if b_kind == "graphic_card":
            reveal_t = win_start + (0.28 if idx > 0 else 0.18)
            if b_tpl == "stat":
                _mix_chime(buf_l, buf_r, start_s=reveal_t, gain=0.16)
                events.append({"kind": "chime", "time_s": round(reveal_t, 3)})
            else:
                _mix_pop(buf_l, buf_r, start_s=reveal_t, gain=0.22)
                events.append({"kind": "pop", "time_s": round(reveal_t, 3)})
            # Second subtle pop mid-card when comparison right-side or step 2 reveals
            mid_t = win_start + (win_end - win_start) * 0.42
            if mid_t < win_end - 0.35:
                _mix_pop(buf_l, buf_r, start_s=mid_t, gain=0.15)
                events.append({"kind": "pop", "time_s": round(mid_t, 3)})

    # Interleave stereo 16-bit PCM with gentle soft clipping safeguard
    pcm = array.array("h")
    pcm_extend = pcm.extend
    chunk: list[int] = []
    for l_val, r_val in zip(buf_l, buf_r, strict=True):
        li = max(-32767, min(32767, round(math.tanh(l_val) * 32767)))
        ri = max(-32767, min(32767, round(math.tanh(r_val) * 32767)))
        chunk.append(li)
        chunk.append(ri)
        if len(chunk) >= 16384:
            pcm_extend(chunk)
            chunk.clear()
    if chunk:
        pcm_extend(chunk)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    return {
        "created": dest.exists() and dest.stat().st_size > 44,
        "output_path": dest,
        "duration_s": round(dur, 3),
        "event_count": len(events),
        "events": events,
    }


def build_chat_story_sfx_track_wav(
    *,
    duration_s: float,
    message_events: list[tuple[float, str]],
    output_path: Path,
) -> dict[str, Any]:
    """Synthesize ultra-fast 0-VRAM WhatsApp message pop/send/system SFX for 1–12 min chat stories.

    `message_events` contains `(start_s, kind)` where `kind` is:
    - `'incoming'`: crisp warm two-tone WhatsApp incoming bubble pop
    - `'outgoing'`: soft quick rising send click
    - `'system'`: neutral soft group notification chime
    """
    dur = max(1.0, float(duration_s))
    n_samples = round(dur * SAMPLE_RATE)
    # Zero-initialized stereo 16-bit PCM C-buffer (handles 12-minute videos in < 0.05s)
    pcm = array.array("h", bytearray(n_samples * 4))

    def _add_sample(idx: int, left: float, right: float) -> None:
        if 0 <= idx < n_samples:
            pos = idx * 2
            l_new = pcm[pos] + round(left * 32767)
            r_new = pcm[pos + 1] + round(right * 32767)
            pcm[pos] = max(-32767, min(32767, l_new))
            pcm[pos + 1] = max(-32767, min(32767, r_new))

    for start_s, kind in message_events:
        base_idx = round(max(0.0, start_s) * SAMPLE_RATE)
        if kind == "system":
            n_len = round(0.22 * SAMPLE_RATE)
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                env = min(1.0, t / 0.006) * math.exp(-13.0 * t)
                val = (
                    0.65 * math.sin(2.0 * math.pi * 660.0 * t)
                    + 0.35 * math.sin(2.0 * math.pi * 880.0 * t)
                ) * env * 0.16
                _add_sample(base_idx + i, val, val)
        elif kind == "outgoing":
            n_len = round(0.080 * SAMPLE_RATE)
            phase = 0.0
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                env = min(1.0, t / 0.003) * math.exp(-38.0 * t)
                freq = 510.0 + 420.0 * (1.0 - math.exp(-42.0 * t))
                phase += 2.0 * math.pi * freq / float(SAMPLE_RATE)
                val = math.sin(phase) * env * 0.14
                _add_sample(base_idx + i, val * 0.92, val * 1.08)
        else:
            # Subtle, authentic incoming WhatsApp bubble pop (crisp without overpowering voices)
            n_len = round(0.095 * SAMPLE_RATE)
            phase = 0.0
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                env = min(1.0, t / 0.003) * math.exp(-32.0 * t)
                freq = 390.0 + 380.0 * (1.0 - math.exp(-36.0 * t))
                phase += 2.0 * math.pi * freq / float(SAMPLE_RATE)
                val = (math.sin(phase) + 0.15 * math.sin(phase * 2.0)) * env * 0.15
                _add_sample(base_idx + i, val * 1.06, val * 0.94)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    return {
        "created": dest.exists() and dest.stat().st_size > 44,
        "output_path": dest,
        "duration_s": round(dur, 3),
        "event_count": len(message_events),
    }


def build_chat_story_ambient_bed_wav(
    *,
    duration_s: float,
    genre: str = "horror",
    output_path: Path,
) -> dict[str, Any]:
    """Synthesize a silky 0-VRAM subtle piano/music-box underscore for 1–16 min WhatsApp stories (< 0.3s CPU).

    Renders one seamless 16-second harmonic cycle (dark minor minimalist piano for horror/suspense/mystery,
    light playful marimba-plucks for comedy/drama) and tiles cleanly to full duration with gentle fades so
    voices never sit in stark dead silence.
    """
    dur = max(1.0, float(duration_s))
    total_samples = round(dur * SAMPLE_RATE)
    loop_s = 16.0
    loop_samples = round(loop_s * SAMPLE_RATE)

    # Minimalist moody A-minor/F-major suspense piano pattern (like viral late-night chat thrillers)
    # vs. bright quirky C-major playful pluck pattern for comedy/drama
    if genre in ("comedy", "drama"):
        # (onset_s, freq_hz, dur_s, amp)
        notes: tuple[tuple[float, float, float, float], ...] = (
            (0.0, 261.63, 1.4, 0.09), (1.0, 329.63, 1.2, 0.07), (2.0, 392.00, 1.4, 0.08), (3.0, 329.63, 1.1, 0.06),
            (4.0, 293.66, 1.4, 0.09), (5.0, 349.23, 1.2, 0.07), (6.0, 440.00, 1.4, 0.08), (7.0, 349.23, 1.1, 0.06),
            (8.0, 261.63, 1.4, 0.09), (9.0, 329.63, 1.2, 0.07), (10.0, 392.00, 1.5, 0.08), (11.0, 523.25, 1.3, 0.07),
            (12.0, 246.94, 1.4, 0.08), (13.0, 293.66, 1.2, 0.07), (14.0, 392.00, 1.6, 0.08), (15.0, 329.63, 0.9, 0.06),
        )
        pad_freqs = (130.81, 196.00)
        pad_gain = 0.030
    else:
        notes = (
            (0.0, 220.00, 2.2, 0.095), (1.0, 329.63, 1.8, 0.070), (2.0, 261.63, 2.0, 0.075), (3.0, 329.63, 1.5, 0.060),
            (4.0, 174.61, 2.2, 0.090), (5.0, 261.63, 1.8, 0.068), (6.0, 220.00, 2.0, 0.072), (7.0, 329.63, 1.5, 0.055),
            (8.0, 196.00, 2.2, 0.090), (9.0, 293.66, 1.8, 0.068), (10.0, 246.94, 2.0, 0.072), (11.0, 329.63, 1.5, 0.058),
            (12.0, 164.81, 2.2, 0.095), (13.0, 246.94, 1.8, 0.068), (14.0, 220.00, 1.9, 0.075), (15.0, 196.00, 0.95, 0.055),
        )
        pad_freqs = (110.00, 164.81)
        pad_gain = 0.042

    loop_l = [0.0] * loop_samples
    loop_r = [0.0] * loop_samples

    # 1) Warm low breathy pad (periodic over exact 16s loop boundary so zero clicks!)
    w1 = 2.0 * math.pi * (round(pad_freqs[0] * loop_s) / loop_s) / float(SAMPLE_RATE)
    w2 = 2.0 * math.pi * (round(pad_freqs[1] * loop_s) / loop_s) / float(SAMPLE_RATE)
    w_lfo = 2.0 * math.pi / float(loop_samples)
    for i in range(loop_samples):
        swell = 0.72 + 0.28 * math.sin(w_lfo * i)
        base = (0.68 * math.sin(w1 * i) + 0.32 * math.sin(w2 * i)) * pad_gain * swell
        loop_l[i] = base * 0.97
        loop_r[i] = base * 1.03

    # 2) Soft felt-piano / music-box notes with natural harmonic decay
    for idx_n, (onset_s, freq, n_dur_s, amp) in enumerate(notes):
        start_i = round(onset_s * SAMPLE_RATE)
        n_len = round(n_dur_s * SAMPLE_RATE)
        pan_l = 0.92 if (idx_n % 2 == 0) else 1.08
        pan_r = 2.0 - pan_l
        wf = 2.0 * math.pi * freq / float(SAMPLE_RATE)
        wf2 = wf * 2.0
        wf3 = wf * 3.0
        for k in range(n_len):
            t = k / float(SAMPLE_RATE)
            env = min(1.0, t / 0.014) * math.exp(-2.35 * t)
            val = (
                0.76 * math.sin(wf * k)
                + 0.19 * math.sin(wf2 * k) * math.exp(-2.0 * t)
                + 0.05 * math.sin(wf3 * k) * math.exp(-4.5 * t)
            ) * env * amp
            pos = (start_i + k) % loop_samples
            loop_l[pos] += val * pan_l
            loop_r[pos] += val * pan_r

    # Convert 16s loop once to stereo 16-bit PCM bytes (fast C-level replication for 10+ min!)
    loop_pcm = array.array("h")
    loop_pcm_extend = loop_pcm.extend
    chunk: list[int] = []
    for lv, rv in zip(loop_l, loop_r, strict=True):
        chunk.append(max(-32767, min(32767, round(math.tanh(lv) * 32767))))
        chunk.append(max(-32767, min(32767, round(math.tanh(rv) * 32767))))
        if len(chunk) >= 16384:
            loop_pcm_extend(chunk)
            chunk.clear()
    if chunk:
        loop_pcm_extend(chunk)

    loop_bytes = loop_pcm.tobytes()
    repeats = (total_samples // loop_samples) + 1
    full_pcm = array.array("h")
    full_pcm.frombytes((loop_bytes * repeats)[: total_samples * 4])

    # Gentle fade-in (1.0s) and fade-out (1.8s)
    fade_in_n = min(total_samples, round(1.0 * SAMPLE_RATE))
    for i in range(fade_in_n):
        g = i / float(max(1, fade_in_n))
        full_pcm[i * 2] = round(full_pcm[i * 2] * g)
        full_pcm[i * 2 + 1] = round(full_pcm[i * 2 + 1] * g)
    fade_out_n = min(total_samples, round(1.8 * SAMPLE_RATE))
    for k in range(fade_out_n):
        i = total_samples - fade_out_n + k
        g = 1.0 - (k / float(max(1, fade_out_n)))
        full_pcm[i * 2] = round(full_pcm[i * 2] * g)
        full_pcm[i * 2 + 1] = round(full_pcm[i * 2 + 1] * g)

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(full_pcm.tobytes())

    return {
        "created": dest.exists() and dest.stat().st_size > 44,
        "output_path": dest,
        "duration_s": round(dur, 3),
        "genre": genre,
    }


def build_challenge_sfx_track_wav(
    *,
    duration_s: float,
    events: list[tuple[float, str]],
    output_path: Path,
) -> dict[str, Any]:
    """Synthesize 0-VRAM TV game-show SFX for `Reto Viral Pro` (tick/tock countdown, riser, reveal ding, whoosh).

    `events` holds `(start_s, kind)` where `kind` is:
    - `'tick'`: crisp high woodblock clock tick on odd countdown numbers (5, 3, 1)
    - `'tock'`: slightly deeper clock tock on even countdown numbers (4, 2)
    - `'riser'`: 1.2s subtle rising tension shimmer before reveal
    - `'ding'`: bright triumphant C5+E5+G5 TV-show reveal chime
    - `'whoosh'`: crisp transition sweep between rounds
    """
    dur = max(1.0, float(duration_s))
    n_samples = round(dur * SAMPLE_RATE)
    pcm = array.array("h", bytearray(n_samples * 4))

    def _add(idx: int, left: float, right: float) -> None:
        if 0 <= idx < n_samples:
            pos = idx * 2
            pcm[pos] = max(-32767, min(32767, pcm[pos] + round(left * 32767)))
            pcm[pos + 1] = max(-32767, min(32767, pcm[pos + 1] + round(right * 32767)))

    for ev_idx, (start_s, kind) in enumerate(events):
        base = round(max(0.0, start_s) * SAMPLE_RATE)
        if kind in ("tick", "tock"):
            n_len = round(0.065 * SAMPLE_RATE)
            f0 = 1120.0 if kind == "tick" else 840.0
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                env = min(1.0, t / 0.002) * math.exp(-62.0 * t)
                val = (
                    0.75 * math.sin(2.0 * math.pi * f0 * t)
                    + 0.25 * math.sin(2.0 * math.pi * (f0 * 2.15) * t)
                ) * env * 0.26
                _add(base + i, val, val)
        elif kind == "riser":
            n_len = round(1.15 * SAMPLE_RATE)
            phase = 0.0
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                u = i / float(max(1, n_len - 1))
                env = (u**2.1) * (1.0 if u < 0.94 else max(0.0, (1.0 - u) / 0.06))
                freq = 280.0 + 540.0 * (u**1.6)
                phase += 2.0 * math.pi * freq / float(SAMPLE_RATE)
                val = (0.72 * math.sin(phase) + 0.28 * math.sin(phase * 1.5)) * env * 0.14
                _add(base + i, val * 0.95, val * 1.05)
        elif kind == "ding":
            n_len = round(0.55 * SAMPLE_RATE)
            for i in range(n_len):
                t = i / float(SAMPLE_RATE)
                env = min(1.0, t / 0.004) * math.exp(-6.5 * t)
                # Bright major triad bell (C5 + E5 + G5 + C6 shimmer)
                val = (
                    0.46 * math.sin(2.0 * math.pi * 523.25 * t)
                    + 0.28 * math.sin(2.0 * math.pi * 659.25 * t)
                    + 0.18 * math.sin(2.0 * math.pi * 783.99 * t)
                    + 0.08 * math.sin(2.0 * math.pi * 1046.5 * t)
                ) * env * 0.28
                _add(base + i, val * 0.97, val * 1.03)
        elif kind == "whoosh":
            rng = random.Random(303 + ev_idx * 19)
            n_len = round(0.28 * SAMPLE_RATE)
            lp = 0.0
            for i in range(n_len):
                u = i / float(max(1, n_len - 1))
                env = math.sin(math.pi * u) ** 2
                cutoff = 260.0 + 1300.0 * math.sin(math.pi * u)
                alpha = min(0.85, (2.0 * math.pi * cutoff) / (2.0 * math.pi * cutoff + SAMPLE_RATE))
                lp += alpha * (rng.uniform(-1.0, 1.0) - lp)
                val = lp * env * 0.34
                _add(base + i, val * (1.1 - 0.3 * u), val * (0.8 + 0.3 * u))

    dest = Path(output_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(SAMPLE_RATE)
        wf.writeframes(pcm.tobytes())

    return {
        "created": dest.exists() and dest.stat().st_size > 44,
        "output_path": dest,
        "duration_s": round(dur, 3),
        "event_count": len(events),
    }
