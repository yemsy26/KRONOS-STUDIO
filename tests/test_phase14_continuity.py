import math
import subprocess
from array import array
from pathlib import Path

import pytest

from backend.audio_engine.ambience import OVERLAP, join_ambience, speech_safe, windows
from backend.audio_engine.audio_mixer import mix_audio_into_video, mix_music_under_existing_audio
from backend.image_engine.continuity import (
    FaceCheck,
    better_retry,
    evaluate_faces,
    issues,
    reuse_character,
)
from backend.image_engine.video_qc import VideoQCMetrics
from backend.image_engine.video_utils import probe_video_metadata


def test_identity_requires_evidence():
    assert reuse_character("Un video con la misma detective en un parque")
    assert not reuse_character("Otra actriz, misma iluminación")
    assert not evaluate_faces({"references": 0}, True).checked
    data = {"references": 1, "scores": [0.8, 0.7, None, 0.7, 0.2]}
    assert not evaluate_faces(data, True).drift
    data["scores"] = [0.8, 0.7, 0.6, 0.23, 0.12]
    assert evaluate_faces(data, True).drift
    data["scores"] = [None, 0.8, None, None, None]
    assert evaluate_faces(data, True).missing
    assert not evaluate_faces(data, False).missing
    data.update(scores=[0.75] * 5, detail_ratios=[0.09] * 5)
    assert evaluate_faces(data, True).soft


def test_repair_never_exchanges_one_defect_for_another():
    first = FaceCheck(checked=True, drift=True, similarity=0.25)
    fixed = FaceCheck(checked=True, similarity=0.8)
    ok = VideoQCMetrics(analyzed=True)
    assert better_retry(["identidad"], [], first, fixed, ok)
    assert not better_retry(["identidad"], ["toma congelada"], first, fixed, ok)
    assert not better_retry(["identidad"], [], first, FaceCheck(), ok)
    assert not better_retry(
        ["toma congelada"], [], fixed, FaceCheck(checked=True, similarity=0.4), ok
    )
    assert not better_retry(["identidad"], [], first, fixed, VideoQCMetrics())
    qc = VideoQCMetrics(analyzed=True, has_color_drift=True, is_frozen=True, peak_motion_score=1.3)
    assert not issues(qc, fixed, speaking=True, color=False)
    assert len(issues(qc, fixed, speaking=False, color=True)) == 2


@pytest.mark.parametrize("duration", [9.51, 10, 18.1, 60, 90.023, 120])
def test_windows_preserve_time_and_cover_tail(duration):
    segments = windows(duration, 9)
    assert segments[0][0] == 0
    end = 0
    for start, length in segments:
        assert 1 <= length <= 9
        if start:
            assert end - start == pytest.approx(OVERLAP)
        end = start + length
    assert duration <= end + 1e-6 < duration + 0.011
    assert speech_safe(0, 4, [(4.1, 6)])
    assert not speech_safe(0, 4, [(5, 6)])
    assert speech_safe(0, 4, None)


def ff(*args) -> bytes:
    return subprocess.check_output(["ffmpeg", "-v", "error", "-y", *args], timeout=30)


def rms(samples) -> float:
    return math.sqrt(sum(s * s for s in samples) / len(samples))


def test_ambience_crossfade_real_audio(tmp_path: Path):
    paths = [tmp_path / "a.flac", tmp_path / "b.flac"]
    for path, hz in zip(paths, [440, 660], strict=True):
        ff("-f", "lavfi", "-i", f"sine=frequency={hz}:duration=2", path)
    dest = tmp_path / "joined.flac"
    join_ambience(paths, [2, 2], 3.6, dest)
    pcm = array("h", ff("-i", dest, "-ac", "1", "-ar", "16000", "-f", "s16le", "-"))
    assert len(pcm) == 57600
    # Neither a dip to silence nor a gain spike in the middle of the transition.
    assert 0.85 < rms(pcm[28000:29600]) / rms(pcm[0:1600]) < 1.15
    assert rms(pcm[-1600:]) > 100


def test_music_overlap_retains_entire_video(tmp_path):
    video, music = tmp_path / "test.mp4", tmp_path / "music.wav"
    ff("-f", "lavfi", "-i", "color=size=128x72:rate=24:duration=8", "-c:v", "libx264", video)
    ff(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=523:duration=3",
        "-af",
        "afade=t=in:d=0.3,afade=t=out:st=2.5:d=0.5",
        music,
    )
    mix_audio_into_video(video_path=video, music_path=music)
    pcm = array("h", ff("-i", video, "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "-"))
    assert rms(pcm[47800:48200]) > 300
    mix_music_under_existing_audio(video_path=video, music_path=music)
    assert abs(probe_video_metadata(video)["duration_ms"] - 8000) <= 42
