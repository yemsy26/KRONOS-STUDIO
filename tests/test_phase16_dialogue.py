import json
import subprocess
from pathlib import Path

import pytest

from backend.audio_engine import AudioScript, DialogueLine, SynthesizedLine
from backend.audio_engine.staging import dialogue_motion, stage_cast
from backend.audio_engine.sync_quality import sync_report
from backend.audio_engine.timeline import PreparedAudio
from backend.config import Settings
from backend.image_engine.continuity import evaluate_faces, retry_strategy
from backend.llm.prompt_translator import rain_contact_prompt


def test_measured_turns_drive_camera_without_leaking_text():
    names = ["investigador", "detective"]
    lines = [DialogueLine(speaker_id=name, text="Frase privada", on_camera=True) for name in names]
    tracks = [
        SynthesizedLine(index=i, speaker_id=name, wav_path=Path("test.wav"), sample_rate=24000,
                        duration_s=3, start_s=4 + i * 3.2, on_camera=True)
        for i, name in enumerate(names)
    ]
    audio = PreparedAudio(AudioScript(dialogue_lines=lines), tracks, [])
    prompt = "La misma detective conversa con otro investigador"
    assert stage_cast(audio, prompt, directed=False) == {}
    sides = stage_cast(audio, prompt, directed=True)
    assert sides == {"detective": "left", "investigador": "right"}
    assert [line.face_position for line in audio.script.dialogue_lines] == ["right", "left"]
    shot = dialogue_motion(tracks, sides, 5, 10, "Exit the street", automatic=True)
    assert "0.0-2.0s: the right actor" in shot and "2.2-5.0s: the left actor" in shot
    assert "Exit" not in shot and "privada" not in shot
    assert "Exit" in dialogue_motion(tracks, sides, 5, 10, "Exit", automatic=False)
    assert dialogue_motion([], sides, 5, 10, "Exit", automatic=True) == "Exit"


def test_turns_with_pauses_and_frozen_lips():
    checks = sync_report(
        [1]*10 + [0]*10 + [1]*40, [True]*20 + [False]*12 + [True]*28, [3]*40 + [0]*20,
        20, [20, 40], [(0, 1.5), (1.5, 3)], [("a", "left"), ("b", "right")],
    )
    assert len(checks) == 4
    assert checks[0]["coverage"] == 1 and not checks[0]["issues"]
    assert checks[1]["max_gap_ms"] == 500 and "voz sin labios" in checks[1]["issues"]
    assert checks[2]["speaker"] == "b" and checks[2]["shot"] == 2
    assert checks[3]["issues"] == ["boca estática"]
    json.dumps(checks)


def test_failures_are_not_repeated_blindly():
    failed = {"plano estable"}
    assert not retry_strategy(["identidad"], failed, dialogue=True, cut=False)
    assert retry_strategy(["rostro ausente"], failed, dialogue=True, cut=True) == "sin corte"
    assert retry_strategy(["toma incompleta"], failed, dialogue=True, cut=False)
    assert retry_strategy(["cambio de color"], failed, dialogue=False, cut=False)


def test_listener_does_not_pass_the_speaker_check():
    data = {"scores": [0.83, 0.76, 0.79], "references": 2, "speaker_missing": True}
    assert evaluate_faces(data, True).missing
    assert not evaluate_faces(data, False).missing


def test_wet_continuation_and_explicit_weather_reset():
    assert "wet fabric" in rain_contact_prompt("Continúa el diálogo", inherited=True)
    assert not rain_contact_prompt("Ahora entran en la oficina", inherited=True)
    assert not rain_contact_prompt("Continúa en un día soleado", inherited=True)
    assert not rain_contact_prompt("Continúa el diálogo")


def test_mouth_motion_and_turn_texture_in_isolated_runtime():
    python = Settings().comfyui_python
    if not python.is_file():
        pytest.skip("Requiere el entorno de MuseTalk de KRONOS")
    subprocess.run([str(python), "-c", """
import numpy as np
from backend.audio_engine.lipsync_worker import _mouth_motion, _restore_lip_sharpness_and_grain
pts = np.zeros((106,2), np.float32)
track = [pts, pts + (8,0), pts + (100,100), None]
assert np.allclose(_mouth_motion(track, 1, {2}), (8,0))
assert np.allclose(_mouth_motion(track, 2, {2}), (0,0))
assert np.allclose(_mouth_motion(track, 3, set()), (0,0))
orig = np.full((64,64,3), 100, np.uint8)
gen = orig.copy()
gen[24:40,24:40] = 205
mask = np.ones((64,64), np.float32)
static = _restore_lip_sharpness_and_grain(orig,gen,mask)
moving = _restore_lip_sharpness_and_grain(orig,gen,mask,motion=(10,0))
assert moving[32,23,0] > moving[23,32,0] >= static[23,32,0]
assert moving[32,32,0] > 160
assert np.all(orig == 100)
"""], check=True, timeout=90)


def test_reacquire_after_reverse_angle_in_isolated_runtime():
    python = Settings().comfyui_python
    if not python.is_file():
        pytest.skip("Requiere el entorno OpenCV de KRONOS")
    subprocess.run([str(python), "-c", """
import numpy as np
from types import SimpleNamespace
from backend.audio_engine.face_analysis import SpeakerTracker
from backend.audio_engine.sync_quality import sync_report
import json
tr = SpeakerTracker.__new__(SpeakerTracker)
tr.analysis = SimpleNamespace(faces=lambda frame: frame)
tr.templates, tr.recent, tr.boxes = {}, {}, {}
a,b,c = np.eye(3)
left,right = (0,0,90,100),(240,0,330,100)
layout = {'actor':'left','partner':'right'}
tr.update([(right,b,1),(left,a,1)],layout)
tr.cut()
assert tr.locate([(left,b,1),(right,a,1)],'actor','left',layout) == right
assert tr.locate([(left,b,1)],'actor','left',layout) is None
assert tr.locate([(left,c,1)],'actor','left',layout) is None
assert tr.locate([(left,a,1),(right,a,1)],'actor','left',layout) is None
tr.cut()
frame = np.zeros((240,400,3),dtype=np.uint8)
tr.boxes = {'actor':left}
for feature, expected in [(a,left),(b,None)]:
    tr.analysis = SimpleNamespace(faces=lambda img: [] if img.shape[1]==400 else [((0,0,135,150),feature,1)])
    assert tr.locate(frame,'actor','left',layout) == expected
tr.cut()
tr.analysis = SimpleNamespace(faces=lambda img: [] if img.shape[1]==400 else [((0,0,135,150),a,1)])
assert tr.locate(frame,'actor','left',layout) is None
json.dumps(sync_report(np.ones(10),np.ones(10),np.zeros(10),10,[],[(0,1)],[]))
"""], check=True, timeout=30)
