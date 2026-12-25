import json
import shutil
import subprocess
import wave
from pathlib import Path
from types import SimpleNamespace

import pytest

from backend.audio_engine import AudioScript, DialogueLine, SynthesizedLine, detect_audio_intent
from backend.audio_engine.audio_mixer import build_speech_track_wav
from backend.audio_engine.timeline import PreparedAudio, fit_dialogue, wan_frames
from backend.image_engine.video_utils import conform_shot, stitch_video_clips
from backend.llm.video_director import detect_long_video_request, plan_video_storyboard


@pytest.mark.parametrize("fps", [16, 24])
@pytest.mark.parametrize("secs", [10, 15, 30, 60, 75, 90, 120])
def test_director_covers_target_without_overlong_clips(secs, fps):
    plan = detect_long_video_request(f"video de {secs} segundos", fps=fps, base_clip_duration_s=5.1)
    n = plan.shot_count
    frames = wan_frames(secs / n, fps)
    assert (frames - 1) % 4 == 0
    assert (frames - 1) * n >= secs * fps
    assert frames <= (81 if fps == 16 else 121)
    if secs >= 60:
        assert n == secs // 5


def test_spanish_duration_and_intent():
    assert detect_long_video_request("1 minuto y medio en 9:16").target_duration_s == 90
    assert detect_long_video_request("Reel 9:16 de 01:30").target_duration_s == 90
    assert detect_long_video_request('en 9:16 dice "faltan 60 segundos"').target_duration_s == 0
    assert detect_long_video_request("10 segundos", frame_budget=49).shot_count >= 4
    assert detect_audio_intent("una presentadora explica tres trucos").wants_lipsync


def voice(tmp_path: Path, seconds: float, start: float, idx: int) -> SynthesizedLine:
    dest = tmp_path / f"{idx}.wav"
    with wave.open(str(dest), "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", ""))
        wav.writeframes(b"\x00\x04" * round(seconds * 16000))
    return SynthesizedLine(
        index=idx,
        speaker_id="a",
        wav_path=dest,
        sample_rate=16000,
        duration_s=99,
        start_s=start,
        on_camera=True,
    )


def test_measured_voice_moves_cut_not_words(tmp_path):
    script = AudioScript(
        dialogue_lines=[
            DialogueLine(speaker_id="a", text="Primera frase", shot_index=1),
            DialogueLine(speaker_id="a", text="Segunda frase", shot_index=2),
        ]
    )
    first = voice(tmp_path, 4.2, 1.5, 0)
    second = voice(tmp_path, 1.7, 3.5, 1)
    audio = PreparedAudio(script, [first, second], [])
    ends = fit_dialogue(audio, 8, 2, 16, tmp_path)
    assert 4 < ends[1] < 5
    assert first.duration_s == 4.2
    assert first.start_s + first.duration_s < ends[1] < second.start_s
    assert second.start_s + second.duration_s < 8
    track = build_speech_track_wav(
        dialogue_lines=audio.lines, duration_s=8, output_path=tmp_path / "speech.wav"
    )
    assert track["active_intervals"][0][0] == first.start_s
    assert track["active_intervals"][1][0] == second.start_s


def test_impossible_dialogue_not_silently_cut(tmp_path):
    audio = PreparedAudio(AudioScript(), [voice(tmp_path, 12, 0.3, 0)], [])
    with pytest.raises(ValueError, match="diálogo"):
        fit_dialogue(audio, 4, 1, 16, tmp_path)


def test_small_overrun_uses_same_retimed_wav_for_mix_and_mouth(tmp_path):
    script = AudioScript(dialogue_lines=[DialogueLine(speaker_id="a", text="Una frase")])
    line = voice(tmp_path, 4.1, 0.5, 0)
    original = line.wav_path
    fit_dialogue(PreparedAudio(script, [line], []), 4, 1, 16, tmp_path)
    assert line.wav_path != original
    assert original.exists()
    assert 4.1 / 1.15 - 0.02 <= line.duration_s < 4 - line.start_s
    with wave.open(str(line.wav_path), "rb") as wav:
        assert line.duration_s == wav.getnframes() / wav.getframerate()


async def test_storyboard_batches_keep_original_bible():
    calls = []

    class Director:
        provider = "ollama"

        async def chat(self, **kw):
            calls.append(kw)
            return SimpleNamespace(
                content=json.dumps(
                    {
                        "scene_bible": f"Consistent detective and urban setting {len(calls)}",
                        "shots": [
                            {
                                "action_es": "Mira el camino",
                                "continuity": "continue",
                                "motion_prompt": "A detective slowly walks along the wet street at night.",
                            }
                            for _ in range(6)
                        ],
                    }
                )
            )

    board = await plan_video_storyboard(
        client=Director(),
        model_id="local",
        user_prompt="90 segundos",
        shot_count=18,
        clip_duration_s=5,
    )
    assert len(calls) == 3
    assert [shot.index for shot in board.shots] == list(range(1, 19))
    assert board.scene_bible in calls[-1]["messages"][0].content


@pytest.mark.parametrize(("fps", "seconds"), [(32, 10), (24, 15), (32, 90)])
def test_exact_stitch_real_ffmpeg(tmp_path, fps, seconds):
    src = tmp_path / "src.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=128x72:rate={fps}:duration=5.05",
            "-c:v",
            "libx264",
            str(src),
        ],
        check=True,
    )
    n = detect_long_video_request(f"{seconds} segundos", base_clip_duration_s=5.1).shot_count
    clips = []
    for i in range(n):
        clip = tmp_path / f"{i}.mp4"
        shutil.copyfile(src, clip)
        conform_shot(clip, i * seconds / n, (i + 1) * seconds / n)
        clips.append(clip)
    meta = stitch_video_clips(clips, tmp_path / "joined.mp4")
    assert meta["duration_ms"] == seconds * 1000
    assert meta["fps"] == fps
