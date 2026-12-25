import json
from types import SimpleNamespace

import pytest
from PIL import Image

from backend.audio_engine.staging import dialogue_motion
from backend.audio_engine.sync_quality import sync_report
from backend.image_engine.comfy_boot import guard_cache
from backend.image_engine.continuity import better_opening, evaluate_faces, issues, retry_strategy
from backend.llm.prompt_translator import rain_contact_prompt, validate_english_visual_prompt
from backend.llm.video_director import inspect_rain, plan_video_storyboard


class Director:
    provider = "ollama"

    def __init__(self, *replies):
        self.replies = iter(replies)

    async def chat(self, **kwargs):
        return SimpleNamespace(content=next(self.replies))


async def test_bad_motion_twice_keeps_grounded_beats():
    draft = json.dumps({
        "scene_bible": "Two investigators on an empty rainy street.",
        "shots": [
            {"motion_prompt": "The left actor raises a key under the light."},
            {"motion_prompt": "La mujer mira al hombre con las manos juntas.",
             "action_es": "El investigador reconoce la llave."},
            {"motion_prompt": "The right actor points at the door."},
        ],
    })
    board = await plan_video_storyboard(
        client=Director(draft, draft), model_id="test",
        user_prompt='La detective conversa con otro investigador y dice "La pista secreta".',
        shot_count=3, clip_duration_s=4,
    )
    assert board.recovered_shots == [2]
    assert "raises a key" in board.shots[0].motion_prompt
    assert "llave" in board.shots[1].action_es
    assert "points" in board.shots[2].motion_prompt
    assert all(validate_english_visual_prompt(s.motion_prompt) is None for s in board.shots)
    assert all("secreta" not in s.motion_prompt for s in board.shots)


async def test_invalid_json_needs_a_grounded_scene(tmp_path):
    args = {"model_id": "test", "user_prompt": "Una escena", "shot_count": 3, "clip_duration_s": 4}
    with pytest.raises(ValueError, match="referencia"):
        await plan_video_storyboard(client=Director("bad", "{}"), **args)
    frame = tmp_path / "frame.png"
    Image.new("RGB", (100, 100)).save(frame)
    board = await plan_video_storyboard(
        client=Director("bad", "{}"), input_image_path=frame, **args,
    )
    assert board.recovered_shots == [1, 2, 3]


def test_director_keeps_meaningful_action_and_visible_mouth():
    line = SimpleNamespace(speaker_id="a", start_s=4.1, duration_s=1.2)
    motion = "The woman raises a key. She turns away."
    shot = dialogue_motion([line], {"a": "left", "b": "right"}, 4, 7, motion, automatic=True)
    assert "raises a key" in shot and "turns away" not in shot
    assert "0.1-1.3s: the left actor" in shot and "lip corners" in shot


def test_rain_contact_respects_shelter_and_dry_scenes():
    rain = rain_contact_prompt("Dos personas bajo lluvia intensa", pair=True)
    assert "Left actor" in rain and "Right actor" in rain
    assert "drizzle" in rain_contact_prompt("Hay llovizna")
    for prompt in ("No llueve", "Bajo un paraguas", "Desde el interior", "Sin lluvia"):
        assert not rain_contact_prompt(prompt, inherited=True, pair=True)


async def test_rain_check_uses_actor_crops_and_strict_states(tmp_path):
    frame = tmp_path / "test.png"
    Image.new("RGB", (800, 480)).save(frame)
    boxes = [[120, 70, 270, 230], [430, 65, 570, 229]]
    result = await inspect_rain(
        Director('{"left":{"wet":true,"dry":false},"right":"dry"}'), "test", frame, boxes,
    )
    assert result == {"left": "wet", "right": "dry"}
    assert await inspect_rain(Director(), "test", frame, [[120, 290, 275, 477]]) == {}


def test_rain_retry_must_keep_cast_and_improve():
    first = {"expected": 2, "faces": 2, "usable": [0, 1], "lead": 0,
             "rain": {"left": "wet", "right": "dry"}}
    improved = {**first, "rain": {"left": "wet", "right": "wet"}}
    assert better_opening(first, improved)
    for change in ({"profiles": [0]}, {"lead": None}, {"usable": [1]},
                   {"rain": {"left": "wet", "right": "unknown"}}):
        assert not better_opening(first, {**improved, **change})


def test_profile_is_only_a_speech_defect():
    raw = {"references": 2, "scores": [.7]*5, "speaker_profile": True}
    assert not evaluate_faces(raw, False).profile
    flags = issues(SimpleNamespace(analyzed=False), evaluate_faces(raw, True),
                   speaking=True, color=False)
    assert retry_strategy(flags, set(), dialogue=True, cut=False) == "plano estable"
    assert not retry_strategy(flags, {"plano estable"}, dialogue=True, cut=False)


def test_full_coverage_can_hide_a_frozen_phrase():
    check, = sync_report([1]*32, [True]*32, [3]*8 + [0]*16 + [3]*8, 32, [],
                         [(0, 1)], [("investigador", "right")])
    assert check["coverage"] == 1 and check["max_static_ms"] == 500
    assert "boca estática" in check["issues"]


def test_cache_rebuilds_missing_drive_without_masking_other_failures():
    def lookup(name):
        if name == "missing":
            raise FileNotFoundError("offline")
        if name == "denied":
            raise PermissionError("denied")
        return name

    paths = SimpleNamespace(cached_filename_list_=lookup)
    guard_cache(paths)
    assert paths.cached_filename_list_("missing") is None
    assert paths.cached_filename_list_("online") == "online"
    with pytest.raises(PermissionError):
        paths.cached_filename_list_("denied")
