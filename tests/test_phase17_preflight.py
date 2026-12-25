import subprocess
from pathlib import Path

import pytest

from backend.audio_engine import voice_check
from backend.audio_engine.staging import expects_pair, face_anchors
from backend.config import Settings


def test_pair_staging_is_not_turn_order():
    prompt = "La misma detective conversa con otro investigador"
    assert expects_pair(prompt)
    assert not expects_pair(prompt + " por teléfono")
    sides = {"investigador": "right", "detective": "left"}
    solo = {"faces": 1, "usable": [0], "lead": 0}
    assert face_anchors(solo, sides, prompt) == {"detective": 0}
    assert not face_anchors({**solo, "lead": None}, sides, prompt)
    reverse = {"faces": 2, "usable": [0, 1], "lead": 1}
    assert face_anchors(reverse, sides, prompt) == {"detective": 1, "investigador": 0}


def test_speech_check_tolerates_spelling_but_not_missing_audio():
    check = voice_check.compare
    assert check("¿Dónde está la pista?", "donde esta la pista", 1.3, 1.1)["match"] == 1
    assert "issue" not in check("Está en el sótano del edificio antiguo.",
                                "Está en el sótano de la edificio antiguo.", 2.0, 1.8)
    assert check("Vamos allá.", "no, no", 0.39, 0.3)["issue"]
    assert check("Vamos al edificio. Yo voy primero.", "Vamos al edificio", 1.2, 1.1)["issue"]
    assert check("Sí.", None, 1.2, 0)["issue"] == "silencio"
    assert "issue" not in check("Sí.", None, 0.38, 0.29)


@pytest.mark.parametrize("successful", [True, False])
def test_only_failed_utterance_retried(tmp_path, monkeypatch, successful):
    monkeypatch.setattr(voice_check, "local_recognizer", lambda: None)
    calls = []

    def synthesize(job):
        calls.append([i["text"] for i in job["lines"]])
        for i in job["lines"]:
            Path(i["output_wav"]).touch()
        return {"ok": True, "lines": [{**i, "duration_s": 1.5} for i in job["lines"]]}

    def inspect(row, *args):
        return {} if not row["index"] or (successful and row["index"] == 2) else {"issue": "silencio"}

    monkeypatch.setattr(voice_check, "inspect_voice", inspect)
    job = {"cast": [], "lines": [
        {"index": i, "text": t, "speaker_id": "detective", "output_wav": str(tmp_path / f"{i}.wav")}
        for i, t in enumerate(["Pista", "Vamos allá"])
    ]}
    if successful:
        result = voice_check.verified_synthesis(job, synthesize)
        assert [r["index"] for r in result["lines"]] == [0, 1]
        assert [r["voice_check"]["retried"] for r in result["lines"]] == [False, True]
    else:
        with pytest.raises(ValueError, match="silencio"):
            voice_check.verified_synthesis(job, synthesize)
    assert calls == [["Pista", "Vamos allá"], ["Vamos allá", "Vamos allá"]]


def test_one_visible_speaker_and_late_arrival():
    python = Settings().comfyui_python
    if not python.is_file():
        pytest.skip("Requiere OpenCV en el entorno aislado")
    subprocess.run([str(python), "-c", """
import numpy as np
from types import SimpleNamespace
from backend.audio_engine.face_analysis import SpeakerTracker
a,b = np.eye(2)
tr = SpeakerTracker.__new__(SpeakerTracker)
tr.analysis = SimpleNamespace(faces=lambda frame: frame)
tr.templates, tr.recent, tr.boxes = {"detective": a}, {}, {}
l,r = (10,0,110,100), (240,0,340,100)
solo = [(l,a,1)]
pair = {"detective":"left", "investigador":"right"}
assert tr.locate(solo,"detective","left",pair) == l
assert tr.locate(solo,"investigador","right",pair) is None
tr.cut()
assert tr.locate(solo + [(r,b,1)],"investigador","right",pair) == r
assert tr.locate(solo,"detective","left",pair) == l
"""], check=True, timeout=30)
