from types import SimpleNamespace

import pytest

from backend.audio_engine import timeline
from backend.audio_engine.sync_quality import reference_angle
from backend.audio_engine.voice_check import compare, spanish_duration
from backend.image_engine.continuity import FaceCheck, VideoQCMetrics, better_retry, evaluate_faces
from backend.llm.scene import direct_hotel_turn

TEXT = "Vamos antes de que las destruyan."


def test_rushed_spanish_even_with_silence_or_perfect_transcription():
    for heard in (TEXT, None):
        assert compare(TEXT, heard, 1.04, .96)["issue"] == "voz demasiado rápida"
        assert compare(TEXT, heard, 2.4, .96)["issue"] == "voz demasiado rápida"
    assert "issue" not in compare(TEXT, TEXT, 1.56, 1.44)
    assert "issue" not in compare(TEXT, TEXT, 1.04, .96, spanish=False)
    assert spanish_duration(TEXT, 1.53, False) == pytest.approx(1.53 + 6/3.25)
    assert spanish_duration(TEXT, 3, False) is None
    assert spanish_duration("¿Dónde?", 1.53, False) is None


def test_timeline_preserves_pace_limit(tmp_path, monkeypatch):
    monkeypatch.setattr(timeline, "_measure", lambda path: 4)
    line = SimpleNamespace(start_s=0., index=0, wav_path=None, voice_check={"max_tempo": 1.01})
    with pytest.raises(timeline.DialogueTooLong):
        timeline.fit_dialogue(SimpleNamespace(lines=[line]), 4, 1, 16, tmp_path)


def test_closed_profile_reference_tracks_vowels_without_opening_in_silence():
    angles = [reference_angle(level, .12, .51, 1.8) for level in (0, .12, .3, .51, 1)]
    assert angles[0] == angles[1] < 0 < angles[2] < angles[3] == angles[4] == .135
    assert reference_angle(0, .12, .51, -.2) == 0


def test_rear_continuation_after_pair_leaves_view():
    def checked(counts):
        return evaluate_faces({"references": 2, "scores": [.6]*5, "pair_visibility": counts}, True)
    assert checked([2, 2, 2, 1, 0, 0, 0]).turned_away
    assert not checked([2, 2, 2, 2, 1, 1, 0]).turned_away
    assert not checked([0]*7).turned_away
    for retry in (True, False):
        plan = SimpleNamespace(negative_prompt="")
        direct_hotel_turn(plan, {"time": "night"}, "Heavy rain", repair=retry, rear=True)
        assert "backs to camera throughout" in plan.edit_instruction
        assert "turn" not in plan.edit_instruction and "pivot" not in plan.edit_instruction
        assert "Heavy rain" in plan.positive_prompt


def test_expected_rear_view_with_no_embeddings_only_for_explicit_turn():
    first = FaceCheck(checked=True, similarity=.58)
    second = evaluate_faces({"references": 2, "scores": [None]*5, "pair_visibility": [0]*7}, False)
    qc = VideoQCMetrics(analyzed=True, motion_score=4.)
    turn = ["giro incompleto hacia la entrada"]
    assert better_retry(turn, [], first, second, qc, rear=True)
    assert not better_retry(turn, [], first, second, qc)
    assert not better_retry(["identidad"], [], first, second, qc)
    qc.is_frozen = True
    assert not better_retry(turn, [], first, second, qc, rear=True)


def test_returning_profile_only_repaired_in_silent_rear_shot(tmp_path, monkeypatch):
    from backend.image_engine import continuity as c

    face = evaluate_faces({"references": 2, "scores": [None]*5,
                           "quiet_visibility": [False]*8 + [True]*5}, False)
    assert face.rear_prefix == pytest.approx(8/14)
    path = tmp_path / "shot.mp4"
    path.write_bytes(b"original")
    calls = []
    monkeypatch.setattr(c, "conform_shot", lambda *a: None)
    monkeypatch.setattr(c, "analyze_video_quality", lambda *a, **kw: VideoQCMetrics(analyzed=True))
    monkeypatch.setattr(c, "check_identity", lambda *a, **kw: face)
    monkeypatch.setattr(c, "rear_motion", lambda *a: calls.append(a))
    args = (None, None, path, 0, 3.75)
    c.assess_shot(*args, [], False, quiet=True, hotel_turn=True)
    c.assess_shot(*args, [(0, .4)], False, quiet=True, hotel_turn=True, rear=True)
    assert not calls
    flags = c.assess_shot(*args, [], False, quiet=True, hotel_turn=True, rear=True)[2]
    assert len(calls) == 1 and "giro incompleto hacia la entrada" in flags
    assert path.read_bytes() == b"original"
