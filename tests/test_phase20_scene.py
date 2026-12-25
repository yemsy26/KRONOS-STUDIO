from types import SimpleNamespace

import pytest

from backend.audio_engine.sync_quality import mouth_crop, still_profile_runs, sync_report
from backend.image_engine.continuity import better_opening, dialogue_crop
from backend.llm.prompt_translator import rain_contact_prompt
from backend.llm.scene import (
    anchor,
    guide_plan,
    improves_scene,
    loses_scene,
    rain_intensity,
    scene_issues,
    scene_request,
)
from backend.llm.video_director import inspect_opening


def test_dialogue_crop_protects_both_faces_at_native_size():
    size = (1280, 720)
    target = (768, 448)
    boxes = [(378, 200, 468, 347), (857, 98, 984, 299)]
    x0, y0, x1, y1 = dialogue_crop(size, target, boxes)
    assert 0 <= x0 < x1 <= size[0] and 0 <= y0 < y1 <= size[1]
    for left, top, right, bottom in boxes:
        assert x0 < left < right < x1 and y0 < top < bottom < y1
        assert (right-left) * target[0] / (x1-x0) >= 72
    assert dialogue_crop(size, target, [(320, 200, 468, 347), boxes[1]]) is None
    assert dialogue_crop(size, target, [boxes[0]]) is None
    assert dialogue_crop(size, target, [(10, 200, 80, 347), boxes[1]]) is None
    assert dialogue_crop(size, target, [(200, 200, 234, 260), boxes[1]]) is None


def test_profile_guidance_only_for_sustained_closed_side_views():
    def sample(i, offset=70, width=41, gap=1.5, roll=-7):
        return i, offset, width, gap, roll

    held = [sample(i) for i in range(16)]
    assert list(still_profile_runs(held, set(), 32)) == [list(range(16))]
    assert list(still_profile_runs(held, {8}, 32)) == []
    assert list(still_profile_runs(held[:7] + held[8:], set(), 32)) == []
    for args in ({"offset": 0}, {"width": 18}, {"gap": 4}, {"roll": 28}, {"offset": -70}):
        assert not list(still_profile_runs(held[:8] + [sample(i, **args) for i in range(8, 16)], set(), 32))
    varying = [sample(i, gap=.5+2*(i%2)) for i in range(32)]
    assert not list(still_profile_runs(varying, set(), 32))


def test_profile_guidance_does_not_bypass_articulation_checks():
    report = sync_report([1]*32, [True]*32, [3]*32, 32, [], [(0, 1)], [("a", "left")],
                         {i: 1.5 for i in range(32)}, {i: (.5, .04) for i in range(5, 30)})
    assert report[0]["profile_guided_frames"] == 25
    assert report[0]["issues"] == ["articulación débil"]


def test_profile_crop_mirrors_only_right_side_and_respects_mask():
    assert mouth_crop(92, 169, 164, 199) == (0, 0, False)
    assert mouth_crop(15, 20, 250, 49, True) == (0, 0, False)
    dx, dy, mirror = mouth_crop(154, 199, 215, 222)
    assert mirror and dx < 0 and 144 <= 199+dy and 222+dy <= 212
    assert mouth_crop(41, 199, 102, 222) == (-dx, dy, False)
    assert mouth_crop(128, 180, 188, 198, True)[2]
    assert not mouth_crop(128, 180, 188, 198, False)[2]


def test_lock_setting_through_motion_and_repair():
    scene = scene_request("Calle nocturna frente al viejo hotel. Mujer: «En la playa al amanecer».")
    assert scene == {"time": "night", "place": "street facing old hotel entrance"}
    plan = SimpleNamespace(positive_prompt="Daylight. They turn.", edit_instruction="Morning light.", negative_prompt="")
    guide_plan(plan, scene)
    plan.positive_prompt = "Keep the faces. " + plan.positive_prompt
    guide_plan(plan, scene)
    assert plan.positive_prompt.startswith("Night,") and plan.positive_prompt.count("Night,") == 1
    assert "daylight" not in plan.positive_prompt.lower() and "daylight" in plan.negative_prompt
    assert "hotel entrance" in plan.edit_instruction and "They turn" in plan.positive_prompt
    assert anchor("No changes", {}) == "No changes"
    assert scene_request("Siguen hablando", scene) == scene
    assert scene_request("Ahora en la playa de día", scene) == {"time": "day", "place": "beach"}
    assert scene_request("Entran en el hotel", scene) == {"time": "night"}
    assert scene_request("Al amanecer en el bosque") == {"time": "dawn", "place": "forest"}
    assert scene_request("En el faro a las 23:00", location_hint="lighthouse") == {
        "place": "lighthouse", "time": "night",
    }


@pytest.mark.parametrize("prompt", [
    "Ella dice: «Hotel de noche bajo la lluvia»", "Transición del día a la noche",
    "Del amanecer al atardecer", "No es de noche", "Timelapse nocturno",
])
def test_no_fixed_hour(prompt):
    assert "time" not in scene_request(prompt)


@pytest.mark.parametrize("prompt", [
    "Dice: «Llueve».", "Sonido de lluvia", "Llueve tras la ventana", "Sin lluvia",
    "Después de la lluvia", "Llueve y entran al hotel", "Rain outside, camera inside",
    "Lluvia de estrellas", "Llueve fuera, cámara en el interior del auto",
])
def test_no_rain_over_sheltered_dry_or_spoken_scenes(prompt):
    assert not rain_contact_prompt(prompt)


def test_rain_inheritance():
    for text, level in (("Llueve", 2), ("Lluvia intensa", 3), ("Llovizna", 1)):
        assert rain_intensity(text, rain_contact_prompt(text)) == level
    assert rain_intensity("Sigue", rain_contact_prompt("Sigue", inherited=True), 3) == 3
    assert not rain_intensity("Escampa", rain_contact_prompt("Escampa", inherited=True), 3)


async def test_hour_check_uses_full_frame_without_suggesting_answer(tmp_path):
    image = tmp_path / "frame.png"

    async def chat(**kwargs):
        msg = kwargs["messages"][0]
        assert msg.image_path == image and "hotel entrance" in msg.content
        return SimpleNamespace(content='{"time":"day","place":"uncertain"}')

    result, rain = await inspect_opening(SimpleNamespace(chat=chat, provider="ollama"), "model", image,
                                         {"time": "night", "place": "hotel entrance"}, [])
    assert not rain
    assert result == {"time": "mismatch", "place": "unknown", "observed_time": "day"}
    assert scene_issues(result) == ["hora"]
    assert not improves_scene(result, {"time": "unknown"})
    assert improves_scene(result, {"time": "match"})
    assert loses_scene({"place": "match"}, {"place": "unknown"})


def test_location_repair_cannot_discard_profiles_cast_or_wetness():
    first = {"faces": 2, "usable": [0, 1], "expected": 2, "lead": 0, "rain": {"left": "wet"}}
    assert better_opening(first, first, scene_improved=True)
    for change in ({"lead": None}, {"profiles": [1]}, {"rain": {}}, {"too_close": True}, {"usable": [0]}):
        assert not better_opening(first, {**first, **change}, scene_improved=True)
