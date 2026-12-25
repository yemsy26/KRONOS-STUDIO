from types import SimpleNamespace

import pytest

from backend.audio_engine.staging import dialogue_motion, spaced_motion
from backend.audio_engine.sync_quality import speech_position
from backend.image_engine.continuity import protect_turn


def test_only_speaker_moves_jaw_before_shared_turn():
    line = SimpleNamespace(start_s=.094, duration_s=1.557, speaker_id="detective")
    motion = dialogue_motion([line], {"detective": "left", "partner": "right"}, 0, 3.75,
                             "Both characters turn heads simultaneously towards the hotel. "
                             "Calm relaxed closed mouth.", automatic=False)
    plan = SimpleNamespace(positive_prompt=spaced_motion(motion), edit_instruction=motion, negative_prompt="")
    assert protect_turn(plan, "Giran hacia la entrada", speaking=True)
    prompt = plan.positive_prompt
    assert "left actor alone speaks" in prompt and "jaw and cheek" in prompt
    assert "right actor listens silently" in prompt and "After the dialogue ends" in prompt
    assert "identity swap" in plan.negative_prompt and "distance" in prompt
    for conflict in ("Only eyes", "heads still", "closed mouth", "Continuous head rotation"):
        assert conflict not in prompt


def test_solo_speech_removes_conflicting_mouth_instruction_but_keeps_action():
    line = SimpleNamespace(start_s=.1, duration_s=1., speaker_id="detective")
    source = "She raises a key. Relaxed closed mouth."
    prompt = dialogue_motion([line], {}, 0, 2, source, automatic=True)
    assert "speaks naturally" in prompt and "closed mouth" not in prompt and "raises a key" in prompt
    assert dialogue_motion([], {}, 0, 2, source, automatic=True) == source


@pytest.mark.parametrize("fps", [16, 24, 25, 29.97, 32])
def test_speech_positions_do_not_accumulate_rounding_error(fps):
    for frame in (0, 1, 2, 17, 237, 960, 1921):
        index, weight = speech_position(frame, fps)
        assert 0 <= weight < 1
        assert (index + weight) / 50 == pytest.approx(frame / fps)
        if fps == 25:
            assert index == 2 * frame and weight == 0
