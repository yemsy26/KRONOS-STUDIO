from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest

from backend.audio_engine.audio_director import detect_audio_intent
from backend.audio_engine.music_client import LocalMusicClient
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.image_engine import continuity
from backend.image_engine.comfyui_client import ComfyUIClient
from backend.llm.scene import direct_hotel_turn, hotel_exit_turn, scene_request


def test_closing_only_mutes_the_speakers():
    intent = detect_audio_intent("Música de suspenso. Ella dice «Vamos». Al final ambos giran en silencio.")
    assert intent.enabled and intent.wants_music and intent.wants_dialogue
    assert not detect_audio_intent("Escena de lluvia sin música").wants_music
    assert not detect_audio_intent("Vídeo sin sonido").enabled


def test_directed_closing():
    scene = scene_request("Frente al viejo hotel de noche.")
    short = "Al final giran hacia la puerta iluminada del hotel."
    assert hotel_exit_turn(short, scene_request(short))
    for line in ("Al terminar ambos miran hacia la puerta iluminada del hotel.",
                 "Los personajes giran hacia la puerta del hotel al finalizar."):
        assert hotel_exit_turn(line, scene)
    for line in ("Al terminar ambos no giran hacia la puerta.", "Ella mira al hotel.",
                 "Él dice «Al terminar ambos miran a la puerta».", "Al final ambos miran la calle."):
        assert not hotel_exit_turn(line, scene)
    for retry in (False, True):
        plan = SimpleNamespace(positive_prompt="Keep frontal", edit_instruction="Only eyes", negative_prompt="dry")
        direct_hotel_turn(plan, scene, "Heavy rain", repair=retry)
        assert "hotel doors" in plan.edit_instruction
        assert "frontal" not in plan.positive_prompt
        assert all(word in plan.positive_prompt for word in ("rain", "Night", "luggage", "backs"))


def test_turn_requires_repeated_frontal_faces(monkeypatch):
    monkeypatch.setattr(continuity, "conform_shot", lambda *a: None)
    monkeypatch.setattr(continuity, "analyze_video_quality", lambda *a, **k: continuity.VideoQCMetrics())
    seen = continuity.FaceCheck(checked=True, frontal_tail=2)
    monkeypatch.setattr(continuity, "check_identity", lambda *a, **k: seen)
    args = (None, None, SimpleNamespace(parent=None), 0, 3, [], False)
    assert not continuity.assess_shot(*args)[2]
    assert "giro incompleto hacia la entrada" in continuity.assess_shot(*args, hotel_turn=True)[2]
    seen.frontal_tail = 1
    assert not continuity.assess_shot(*args, hotel_turn=True)[2]


def test_remote_never_defaults_to_local_gpu(monkeypatch):
    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    with pytest.raises(ValueError, match="scripts/kaggle/launch.py"):
        Settings(kronos_kaggle=True)
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    settings = Settings(kronos_kaggle=True, comfyui_base_url="http://127.0.0.1:18188")
    assert not settings.comfyui_auto_start and settings.default_brain_provider == "ollama"


@pytest.mark.asyncio
async def test_stage_cache_and_queue_guard(monkeypatch):
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "-1")
    settings = Settings(kronos_kaggle=True, comfyui_base_url="http://127.0.0.1:18188")
    client = ComfyUIClient(settings)
    health = SimpleNamespace(online=True, queue_running=0, queue_pending=0)
    monkeypatch.setattr(client, "health", AsyncMock(return_value=health))
    monkeypatch.setattr(client, "free_memory", AsyncMock(return_value=True))
    stage = AsyncMock()
    monkeypatch.setattr("backend.image_engine.comfyui_client.prepare_stage", stage)
    await client._prepare_stage("wan")
    await client._prepare_stage("wan")
    health.queue_running = 1
    with pytest.raises(RuntimeError, match="ocupado"):
        await client._prepare_stage("foley")
    stage.assert_awaited_once_with("wan")
    health.queue_running = 0
    await client._prepare_stage("foley")
    assert stage.await_count == 2


@pytest.mark.asyncio
async def test_music_deadline_and_short_recovery(tmp_path, monkeypatch):
    music = LocalMusicClient(SimpleNamespace(kronos_kaggle=True))
    remote = AsyncMock(side_effect=[TimeoutError(), {"generated": True}, TimeoutError()])
    monkeypatch.setattr("backend.audio_engine.music_client.run_worker", remote)
    params = {"prompt": "suspense", "duration_s": 15, "output_path": tmp_path/"test.wav"}
    result = await music.generate_soundtrack(**params)
    assert result["short_cue"]
    first, second = remote.await_args_list
    assert first.args[-1] > 240 and second.args[1]["duration_s"] == 6
    assert "model_dir" not in first.args[1]
    with pytest.raises(RuntimeError, match="timed out"):
        await music.generate_soundtrack(**params, timeout_sec=1)
    assert remote.await_count == 3
    assert "música" in KronosOrchestrator._audio_warning("Vídeo con música de suspenso", {})
    assert not KronosOrchestrator._audio_warning("Vídeo sin sonido", {})
