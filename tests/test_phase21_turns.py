import subprocess
from types import SimpleNamespace

import pytest

from backend.audio_engine.staging import quiet_reaction
from backend.config import Settings
from backend.image_engine.continuity import (
    better_retry,
    evaluate_faces,
    protect_turn,
    silent_mouthing,
)
from backend.llm.scene import (
    guide_plan,
    improves_scene,
    loses_scene,
    scene_request,
    scene_retry,
    setting_warning,
    unconfirmed_scene,
)
from backend.llm.video_director import inspect_opening


def test_turn_repair_keeps_action_and_location():
    plan = SimpleNamespace(positive_prompt="They turn towards the door.", edit_instruction="Turn.", negative_prompt="")
    assert not protect_turn(plan, "Respiran en silencio.")
    assert protect_turn(plan, "Giran hacia la puerta", repair=True)
    scene = scene_request("Frente al viejo hotel de noche.")
    guide_plan(plan, scene)
    assert "head rotation" in plan.edit_instruction and "identity swap" in plan.negative_prompt
    assert "They turn towards the door." in plan.positive_prompt
    assert "hotel entrance" in plan.positive_prompt and "luggage trolley" in plan.positive_prompt


def test_silence_preserves_breathing_and_intentional_expression():
    assert quiet_reaction("Al final ambos miran la puerta. Ella dice: «Sonríe».")
    assert not quiet_reaction("Al final ella bosteza.")
    assert not quiet_reaction("Sonríen al girar.")
    assert not silent_mouthing([1, 4, 5, 3, 2])
    assert not silent_mouthing([1, 4, 11, None, 9, 4])
    data = {"references": 2, "scores": [.5]*5, "quiet_gaps": [[1, 4, 10, 12, 4], [2]*5]}
    first = evaluate_faces(data, False)
    assert first.silent_mouthing and not evaluate_faces(data, True).silent_mouthing
    missing = evaluate_faces({**data, "quiet_gaps": [[2]*5, [None]*5]}, False)
    assert not better_retry(["gesto de habla durante el silencio"], [], first, missing, SimpleNamespace(analyzed=True))


def test_secondary_views_require_distinct_direct_matches():
    python = Settings().comfyui_python
    if not python.is_file():
        pytest.skip("Requiere el entorno local de análisis facial")
    subprocess.run([str(python), "-c", """
from backend.audio_engine.face_analysis import CastViews
import numpy as np
def unit(v):
    return v / np.linalg.norm(v)
def faces(*features):
    return [(None, f, 1.) for f in features]
a,b,c,d = np.eye(4)
views = CastViews(faces(a,b))
left, right = unit(.6*a+c),unit(.6*b+d)
turned = unit(.28*a+c)
views.remember(faces(left,left))
views.remember(faces(left))
assert views.score(turned,0) < .3
views.remember(faces(right,left))
assert views.score(turned,0) > .4 and views.score(turned,1) < .3
views.remember(faces(turned,right))
assert len(views.views[0]) == 1
assert views.score(c,0) < .3
assert views.score(unit(.28*a+.26*b+c),0) < .3
assert views.score(right,0) < .3
"""], check=True, timeout=30)


def test_inconsistent_tail_still_fails_despite_verified_angles():
    face = evaluate_faces({"references": 2, "scores": [.42, .54, .49, .14, .12],
                           "anchor_scores": [.29, .54, .49, .14, .12]}, False)
    assert face.drift and face.supported_views == 1 and face.anchor_similarity == .29


@pytest.mark.parametrize(("marker", "expected"), [
    ("none", "unknown"), ("generic_door", "unknown"), ("reception", "match"),
])
async def test_unconfirmed_hotel_requires_evidence(tmp_path, marker, expected):
    async def chat(**kwargs):
        return SimpleNamespace(content='{"time":"night","place":"match","hotel_marker":"' + marker + '"}')

    scene = scene_request("Frente al hotel de noche")
    result, _ = await inspect_opening(SimpleNamespace(chat=chat, provider="ollama"), "local",
                                      tmp_path / "frame.png", scene, [])
    assert result["place"] == expected
    assert bool(scene_retry(scene, result)) == (expected == "unknown")
    assert bool(unconfirmed_scene(result)) == (expected == "unknown")


def test_location_selection_and_unavailable_vision():
    first = {"time": "match", "place": "unknown"}
    clear = {"time": "match", "place": "match"}
    assert improves_scene(first, clear)
    assert loses_scene(first, {"time": "unknown", "place": "match"})
    assert not scene_retry({"place": "outside hotel entrance"}, {"place": "unavailable"})
    assert setting_warning({"place": "unavailable"})
    assert setting_warning({**clear, "continuity": "changed"})
    assert not setting_warning({**clear, "continuity": "same"})
