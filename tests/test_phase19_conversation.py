import json
from types import SimpleNamespace

import pytest

from backend.audio_engine.audio_director import plan_audio_script
from backend.audio_engine.staging import dialogue_motion, guard_distance, spaced_motion
from backend.audio_engine.sync_quality import sync_report
from backend.audio_engine.voice_check import compare
from backend.image_engine.continuity import (
    better_opening,
    better_retry,
    evaluate_faces,
    issues,
    retry_strategy,
)


@pytest.mark.parametrize("heard", [
    "Vamos a anche las destru...",
    "Vamos antes de que las",
    "Vamos antes de las destruyan",
    "Antes de que las destruyan",
    "Vamos antes de que las destru",
])
def test_missing_start_middle_and_end(heard):
    result = compare("Vamos antes de que las destruyan.", heard, 1.6, 1.4)
    assert result["issue"] == "frase incompleta"


def test_voice_without_transcriber_and_numbers():
    text = "Vamos antes de que las destruyan."
    assert compare(text, None, .91, .8)["issue"] == "voz demasiado breve"
    assert "issue" not in compare(text, None, 1.6, 1.4)
    assert "issue" not in compare("A las 3 de la tarde", "A las tres de la tarde.", 1.8, 1.6)
    assert compare("A las 3 de la tarde", "A las tres de la", 1.8, 1.6)["issue"]


async def test_keep_labeled_dialogue_intact_before_synthesis():
    async def chat(**kwargs):
        line = {"speaker_id": "detective", "text": "Vamos antes de que las"}
        return SimpleNamespace(content=json.dumps({"dialogue_lines": [line]}))

    script = await plan_audio_script(
        client=SimpleNamespace(chat=chat, provider="ollama"), model_id="local",
        user_prompt="Detective: «Vamos antes de que las destruyan.»",
        wants_dialogue=True, scene_context="", duration_s=5,
    )
    assert script.dialogue_lines[0].text == "Vamos antes de que las destruyan."


@pytest.mark.parametrize(("ending", "count"), [
    ("Al terminar ambos miran a la puerta.", 2),
    ("Continúa la conversación.", 3),
])
async def test_scripted_ending_before_final_action(ending, count):
    async def chat(**kwargs):
        lines = [{"speaker_id": name, "text": text} for name, text in
                 [("ana", "Donde"), ("luis", "En el hotel"), ("ana", "Vamos")]]
        return SimpleNamespace(content=json.dumps({"dialogue_lines": lines}))

    script = await plan_audio_script(
        client=SimpleNamespace(chat=chat, provider="ollama"), model_id="local",
        user_prompt="Ana: «¿Dónde?» Luis: «En el hotel.» " + ending,
        wants_dialogue=True, scene_context="", duration_s=10,
    )
    assert len(script.dialogue_lines) == count


@pytest.mark.parametrize(("timing", "indices"), [("", [1, 2, 3]), ("Desde el segundo 4.", [2, 3, 4])])
async def test_reserve_silent_ending_without_overriding_explicit_timing(timing, indices):
    async def chat(**kwargs):
        lines = [{"speaker_id": s, "text": t, "shot_index": i+2, "start_s": 4+i*3, "on_camera": True}
                 for i, (s, t) in enumerate([("ana", "¿Dónde?"), ("luis", "Aquí."), ("ana", "Vamos.")])]
        return SimpleNamespace(content=json.dumps({"dialogue_lines": lines}))

    script = await plan_audio_script(
        client=SimpleNamespace(chat=chat, provider="ollama"), model_id="local",
        user_prompt=timing + " Ana: «¿Dónde?» Luis: «Aquí.» Ana: «Vamos.» Al terminar miran la puerta.",
        wants_dialogue=True, scene_context="", duration_s=15, shot_actions=["Ana", "Luis", "Ana", "Cierre"],
    )
    assert [line.shot_index for line in script.dialogue_lines] == indices
    if not timing:
        assert [line.start_s for line in script.dialogue_lines] == [.4, 3.83, 7.58]


def test_speaker_overrides_conflicting_action_even_with_requested_profile():
    line = SimpleNamespace(speaker_id="luis", start_s=4, duration_s=1.6)
    result = dialogue_motion([line], {"ana": "left", "luis": "right"}, 4, 7,
                             "She asks a question. He turns slightly.", automatic=False)
    assert "asks" not in result and "turns slightly" in result
    assert "right actor alone speaks" in result and "left actor listens silently" in result


def test_listener_dominance_repair_requires_two_identified_faces():
    def check(listener):
        pairs = [(1.8, value) for value in listener]
        return evaluate_faces({"references": 2, "scores": [.8]*5, "mouth_samples": [pairs]}, True)

    first = check([9, 10, 9, 10, 13, 15, 13, 9, 11])
    silent = check([8, 9, 9, 9, 6, 7, 9, 9, 9])
    assert first.listener_active and not silent.listener_active
    assert not check([14, 12, 9, 7, 6, 5, 4]).listener_active
    assert not check([5, 5, 5, 14, 5, 5, 5]).listener_active
    flags = issues(SimpleNamespace(analyzed=False), first, speaking=True, color=False)
    assert retry_strategy(flags, set(), dialogue=True, cut=False) == "oyente silencioso"
    qc = SimpleNamespace(analyzed=True)
    assert better_retry(flags, [], first, silent, qc)
    assert not better_retry(flags, [], first, check([]), qc)


def test_weak_lips_are_detected_despite_motion_and_coverage():
    def report(gaps):
        return sync_report([1]*32, [True]*32, [4]*32, 32, [], [(0, 1)], [("a", "left")], gaps)[0]
    weak = report({i: 1 + (i % 3)*.2 for i in range(32)})
    assert weak["coverage"] == 1 and weak["issues"] == ["articulación débil"]
    assert not report({i: i%6 for i in range(32)})["issues"]
    assert not report({0: 1})["issues"]


def test_intentional_proximity_respected():
    for cue in ("se besan", "se abrazan", "se acercan", "le susurra al oído", "se acarician"):
        assert not guard_distance("Dos personajes conversan y " + cue)
    assert guard_distance("Hablan acerca de un caso, sin besos")
    assert guard_distance('Detective: «Se besan al final».')
    beat = spaced_motion("They lean forward. She examines the key.")
    assert "lean forward" not in beat and "examines the key" in beat


def test_unwanted_contact_in_pause_requires_confirmed_repair():
    def measure(gaps):
        return evaluate_faces({"references": 2, "scores": [.9]*5, "nose_gaps": gaps}, False)
    first = measure([1.74, 1.6, 1.4, 1.05, .408, .201, .078])
    clean = measure([1, .17, None, .09, .6])
    assert first.too_close and not clean.too_close
    flags = issues(SimpleNamespace(analyzed=False), first, speaking=False, color=False)
    strategy = retry_strategy(flags, set(), dialogue=False, cut=False)
    assert strategy == "separación"
    assert not retry_strategy(flags, {strategy}, dialogue=True, cut=False)
    qc = SimpleNamespace(analyzed=True)
    assert better_retry(flags, [], first, clean, qc)
    assert not better_retry(flags, [], first, measure([None]*5), qc)


def test_opening_must_improve_without_losing_the_lead():
    first = {"expected": 2, "faces": 2, "usable": [0, 1], "lead": 0,
             "too_close": True, "nose_gap": .11}
    next_frame = {**first, "too_close": False, "nose_gap": 1.55}
    assert better_opening(first, next_frame)
    assert not better_opening(first, {**next_frame, "lead": None})
    assert not better_opening(next_frame, first)
