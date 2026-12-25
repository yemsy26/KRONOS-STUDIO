"""Measure visible mouth activity against voiced frames, excluding breaths and silence."""

from itertools import groupby, pairwise


def speech_position(frame, fps):
    """Index and fractional offset on Whisper's 50 Hz timeline."""
    position = frame * 50.0 / fps
    left = int(position)
    return left, position - left


def mouth_crop(left, top, right, bottom, mirrored=False):
    """Return translation and canonical orientation of the 256px MuseTalk crop."""
    if not (16 < right-left < 150 and 130 < top < bottom < 248):
        return 0, 0, False
    offset = (left+right) / 2 - 128
    profile = min(1, max(0, (abs(offset)-24) / 30))
    margin = 42 + 6 * profile
    shift = max(0, margin-left) - max(0, right-256+margin)
    # Keep both lips below the mask boundary and leave room for jaw excursion.
    lift = max(0, bottom-212, ((top+bottom)/2-178)*profile)
    # Hysteresis avoids alternating orientations with landmark jitter.
    return max(-38, min(38, shift)), -min(42, max(0, top-144), lift), offset > (24 if mirrored else 36)


def _profile_segments(samples, cuts, max_gap):
    runs = []
    previous = -2
    last_offset = 0
    for i, offset, width, gap, roll in samples:
        if not (52 <= abs(offset) <= 102 and 24 <= width <= 78 and -1 <= gap <= max_gap and abs(roll) <= 15):
            continue
        if i != previous + 1 or i in cuts or offset * last_offset <= 0:
            runs.append([])
        runs[-1].append((i, gap))
        last_offset = offset
        previous = i
    return runs


def still_profile_runs(samples, cuts, fps):
    """Detect closed lips and sustained, slightly parted lips without chasing landmark jitter."""
    # In profile the hidden lip corner can bias the gap by several pixels. A long
    # slow drift is not syllabic motion. Keep the stricter rule on short views.
    handled = set()
    for run in _profile_segments(samples, cuts, 5):
        if len(run) < max(12, round(.7 * fps)):
            continue
        gaps = [g for _, g in run]
        travel = sum(abs(b-a) for a, b in pairwise(gaps))
        if min(gaps) <= 3.5 and max(gaps)-min(gaps) < 2.25 and travel * fps <= 6 * len(run):
            indices = [i for i, _ in run]
            handled.update(indices)
            yield indices
    for run in _profile_segments(samples, cuts, 3):
        if run[0][0] in handled:
            continue
        if len(run) < max(6, round(.4 * fps)):
            continue
        gaps = sorted(gap for _, gap in run)
        k = len(gaps) // 10
        if gaps[-1-k] - gaps[k] < 1.25:
            yield [i for i, _ in run]


def reference_angle(level, baseline, peak, rest):
    """Bound rotation of the reference jaw between a closure and a vowel."""
    strength = min(1., max(0., (level - baseline) / (peak - baseline)))
    return .135 * strength - min(.035, max(0., rest) / 105) * (1 - strength)


def sync_report(alpha, rendered, movement, fps, cuts, intervals, speakers, openings=None, profile_cues=None):
    rows = []
    ends = [0, *sorted(set(cuts)), len(alpha)]
    for shot, (lo, hi) in enumerate(pairwise(ends), 1):
        for turn, (start, end) in enumerate(intervals):
            first, last = max(lo, round(start * fps)), min(hi, round(end * fps))
            expected = [i for i in range(first, last) if alpha[i] >= 0.5]
            if not expected:
                continue
            covered = [i for i in expected if rendered[i]]
            coverage = len(covered) / len(expected)
            # Ignore tiny fragments straddling a cut. Never count interpolated silence as speech.
            missed = (alpha[i] >= 0.5 and not rendered[i] for i in range(first, last))
            longest = max((len(list(run)) for missing, run in groupby(missed) if missing), default=0)
            moving = sum(1 for i in covered if movement[i] > 1.5)
            still = (rendered[i] and alpha[i] >= 0.5 and movement[i] <= 1.5 for i in range(first, last))
            frozen = max((sum(1 for _ in group) for quiet, group in groupby(still) if quiet), default=0)
            issues = []
            gaps = sorted(openings[i] for i in covered if openings and i in openings)
            variation = None
            if len(gaps) >= 8 and len(covered) >= fps * 0.7:
                trim = max(1, len(gaps) // 10)
                variation = round(gaps[-1-trim] - gaps[trim], 2)
                if variation < 1.5:
                    issues.append("articulación débil")
            if len(expected) >= fps * 0.12:
                if coverage < 0.85 or longest > fps * 0.2:
                    issues.append("voz sin labios")
                if len(covered) >= fps * 0.4 and (moving < len(covered) * 0.12 or frozen > fps * 0.45):
                    issues.append("boca estática")
            rows.append({
                "shot": shot, "speaker": speakers[turn][0] if turn < len(speakers) else "",
                "start_s": round(first / fps, 3), "end_s": round(last / fps, 3),
                "speech_frames": len(expected), "covered_frames": len(covered),
                "profile_guided_frames": sum(i in profile_cues for i in covered) if profile_cues else 0,
                "max_gap_ms": round(1000 * longest / fps),
                "max_static_ms": round(1000 * frozen / fps),
                "lip_opening_range_256": variation,
                "coverage": round(coverage, 3), "moving_frames": moving, "issues": issues,
            })
    return rows
