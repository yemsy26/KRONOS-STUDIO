"""Phase 30 tests: Ditto TalkingHead 3D avatar primary engine, MuseTalk fallback & 1.2s Cover Intro."""

from __future__ import annotations

import json
import math
import wave
from pathlib import Path
from typing import Any

import pytest
from PIL import Image

from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.lipsync_client import LocalLipSyncClient
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.config import Settings
from backend.core.orchestrator import KronosOrchestrator
from backend.core.vram_manager import (
    GpuTelemetry,
    MemoryReleaseResult,
    MemorySnapshot,
    RamTelemetry,
    VRAMManager,
)
from backend.db.database import Database
from backend.db.repository import KronosRepository
from backend.image_engine.base import BaseMediaEngine, EngineHealthStatus, MediaExecutionResult
from backend.image_engine.presenter_engine import create_presenter_studio_loop
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)
from backend.llm.series_director import (
    detect_series_or_educational_request,
    strip_production_directives_for_script,
)


def _write_test_wav(path: Path, duration_s: float = 1.2, freq: float = 410.0) -> Path:
    sr = 24000
    n_samples = int(sr * duration_s)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n_samples):
            val = int(10500 * math.sin(2.0 * math.pi * freq * i / sr))
            frames.extend(val.to_bytes(2, "little", signed=True))
        wf.writeframes(bytes(frames))
    return path


def test_ditto_client_capabilities_and_cover_intro_directives(tmp_path: Path) -> None:
    fake_py = tmp_path / "python.exe"
    fake_py.write_bytes(b"py")
    models_root = tmp_path / "models"
    settings = Settings(_env_file=None, comfyui_python=fake_py, comfyui_models_root=models_root)
    client = LocalDittoAvatarClient(settings)
    assert client.detect_capabilities()["available"] is False

    # Populate expected Ditto files
    d_root = models_root / "lipsync" / "ditto_talkinghead"
    (d_root / "checkpoints" / "ditto_cfg").mkdir(parents=True)
    (d_root / "checkpoints" / "ditto_pytorch" / "models").mkdir(parents=True)
    (d_root / "checkpoints" / "ditto_pytorch" / "aux_models").mkdir(parents=True)
    (d_root / "stream_pipeline_offline.py").write_text("# ok", encoding="utf-8")
    (d_root / "checkpoints" / "ditto_cfg" / "v0.4_hubert_cfg_pytorch.pkl").write_bytes(b"cfg")
    (d_root / "checkpoints" / "ditto_pytorch" / "models" / "lmdm_v0.4_hubert.pth").write_bytes(b"m")
    (d_root / "checkpoints" / "ditto_pytorch" / "models" / "decoder.pth").write_bytes(b"d")
    (d_root / "checkpoints" / "ditto_pytorch" / "aux_models" / "hubert_streaming_fix_kv.onnx").write_bytes(b"h")
    caps = client.detect_capabilities()
    assert caps["available"] is True
    assert caps["engine"] == "ditto_talkinghead"

    # Cover intro enabled by default; disabled via "sin portada" / "sin intro" & stripped from script
    i_default = detect_series_or_educational_request("Haz un tutorial sobre Python en 3 pasos")
    assert i_default.enabled is True and i_default.wants_cover_intro is True

    i_no_cover = detect_series_or_educational_request(
        "Haz un tutorial sobre Python en 3 pasos sin portada"
    )
    assert i_no_cover.enabled is True and i_no_cover.wants_cover_intro is False
    cleaned = strip_production_directives_for_script(
        "Haz un tutorial sobre Python sin portada ni complicaciones"
    )
    assert "sin portada" not in cleaned.lower()


class _FakeDittoLLM(BaseLLMClient):
    provider = "ollama"

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(provider="ollama", online=True, base_url="http://stub", available_models_count=1)

    async def list_models(self) -> list[LLMModelInfo]:
        return [LLMModelInfo(id="fake-ditto", provider="ollama", display_name="Fake Ditto", supports_vision=True)]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id, "context_length": 4096}

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.2,
        max_tokens: int = 1024,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        payload = {
            "series_title_es": "RAM vs SSD",
            "visual_style_en": "clean dark tech studio photography",
            "presenter_prompt_en": "adult male tech host in studio",
            "music_prompt_en": "subtle pulse",
            "assistant_reply_es": "Tutorial con avatar Ditto 3D y portada animada listo.",
            "reasoning_es": "Avatar 3D Ditto con portada de entrada.",
            "beats": [
                {
                    "index": 1,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Bienvenida",
                    "narration_es": "Hoy vemos la diferencia entre memoria y almacenamiento.",
                    "bullets_es": [],
                    "visual_prompt_en": "Studio view, no text.",
                    "camera_motion": "zoom_in",
                },
                {
                    "index": 2,
                    "kind": "graphic_card",
                    "card_template": "comparison",
                    "card_data": {
                        "left_title": "RAM",
                        "left_items": ["Ultrarrápida"],
                        "right_title": "SSD",
                        "right_items": ["Permanente"],
                    },
                    "show_pip_presenter": True,
                    "title_es": "Comparativa",
                    "narration_es": "La RAM trabaja en vivo y el SSD guarda tus archivos.",
                    "bullets_es": ["RAM rápida", "SSD permanente"],
                    "visual_prompt_en": "Dark backdrop, no text.",
                    "camera_motion": "drift",
                },
                {
                    "index": 3,
                    "kind": "presenter_full",
                    "show_pip_presenter": False,
                    "title_es": "Cierre",
                    "narration_es": "Combina ambos para un equipo siempre fluido.",
                    "bullets_es": [],
                    "visual_prompt_en": "Closing studio view, no text.",
                    "camera_motion": "zoom_out",
                },
            ],
        }
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=json.dumps(payload, ensure_ascii=False),
            duration_ms=15,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class _FakeDittoMedia(BaseMediaEngine):
    engine_name = "comfyui"

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(engine="comfyui", online=True, base_url="http://stub")

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False}

    async def execute(
        self,
        *,
        plan: PromptPlan,
        generation_id: str,
        output_dir: Path,
        input_image_path: Path | None = None,
        mask_image_path: Path | None = None,
        progress_callback: Any = None,
    ) -> MediaExecutionResult:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / f"{generation_id}.png"
        Image.new("RGB", (640, 360), (50, 75, 110)).save(out)
        return MediaExecutionResult(
            mode="t2i",
            engine_name="comfyui_z_image_turbo",
            checkpoint_name=plan.checkpoint_name,
            output_path=out,
            relative_path=f"outputs/{out.name}",
            width=640,
            height=360,
            size_bytes=out.stat().st_size,
            sha256="0" * 64,
            duration_ms=10,
            seed=11,
            prompt_id="d30",
            workflow_json={},
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self, *, unload_models: bool = True) -> bool:
        return True

    async def cancel_running(self) -> bool:
        return True


class _FakeDittoVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(available=True, name="RTX Mock", vram_total_mb=8192, vram_used_mb=600, vram_free_mb=7592),
            ram=RamTelemetry(ram_total_mb=32768, ram_used_mb=9000, ram_available_mb=23768, ram_percent=27.5),
            captured_at="2026-12-25T15:00:00Z",
        )

    async def _ok(self, t: str) -> MemoryReleaseResult:
        s = await self.get_snapshot()
        return MemoryReleaseResult(target=t, released=True, duration_ms=1, before=s, after=s, actions=[])

    async def prepare_for_llm(self, provider: Any) -> MemoryReleaseResult:
        return await self._ok(str(provider))

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        return await self._ok("comfyui")


class _FakeDittoTTS(LocalTTSClient):
    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "f5_tts_spanish_clone"}

    async def synthesize_script(
        self,
        *,
        script: Any,
        output_dir: Path,
        timeout_sec: float = 180.0,
        voice_references: dict[str, dict[str, str]] | None = None,
    ) -> list[SynthesizedLine]:
        return [
            SynthesizedLine(
                index=idx,
                speaker_id=ln.speaker_id,
                wav_path=_write_test_wav(output_dir / f"ln_{idx:02d}.wav", duration_s=1.2),
                sample_rate=24000,
                duration_s=1.2,
                start_s=ln.start_s,
                text=ln.text,
                on_camera=ln.on_camera,
                engine="qwen3_tts_voicedesign",
            )
            for idx, ln in enumerate(script.dialogue_lines)
        ]


class _FakeDittoAvatar(LocalDittoAvatarClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls = 0

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "ditto_talkinghead"}

    async def animate_portrait(
        self,
        *,
        portrait_path: Path,
        speech_wav_path: Path,
        output_path: Path,
        max_size: int = 1280,
        sampling_timesteps: int = 40,
        seed: int = 1024,
        timeout_sec: float | None = None,
    ) -> dict[str, Any]:
        self.calls += 1
        assert portrait_path.exists()
        assert speech_wav_path.exists() and speech_wav_path.stat().st_size > 44
        dur = max(2.0, self._wav_duration_s(speech_wav_path))
        create_presenter_studio_loop(
            portrait_path=portrait_path,
            output_path=output_path,
            width=640,
            height=360,
            duration_s=dur,
            fps=25,
        )
        return {"animated": True, "engine": "ditto_talkinghead", "frames": int(dur * 25)}


class _SpyMuseTalk(LocalLipSyncClient):
    def __init__(self, settings: Settings) -> None:
        super().__init__(settings)
        self.calls = 0

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "musetalk_v15"}

    async def sync_video(self, **kwargs: Any) -> dict[str, Any]:
        self.calls += 1
        return {"synced": False}


@pytest.mark.asyncio
async def test_series_pipeline_uses_ditto_3d_primary_and_prepends_cover_intro(tmp_path: Path) -> None:
    models_root = tmp_path / "models"
    (models_root / "diffusion_models").mkdir(parents=True)
    (models_root / "text_encoders").mkdir(parents=True)
    (models_root / "vae").mkdir(parents=True)
    (models_root / "diffusion_models" / "z-image-turbo-Q5_K_M.gguf").write_bytes(b"z")
    (models_root / "text_encoders" / "Qwen_3_4b-Q6_K.gguf").write_bytes(b"q")
    (models_root / "vae" / "ae.safetensors").write_bytes(b"v")

    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_root,
        default_brain_provider="ollama",
        ollama_default_model="fake-ditto",
    )
    settings.ensure_data_dirs()
    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    ditto = _FakeDittoAvatar(settings)
    muse = _SpyMuseTalk(settings)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=_FakeDittoVRAM(settings),
        lmstudio_client=_FakeDittoLLM(),
        ollama_client=_FakeDittoLLM(),
        image_engine=_FakeDittoMedia(),
        tts_client=_FakeDittoTTS(settings),
        lipsync_client=muse,
        ditto_client=ditto,
    )
    orch.music_client.detect_capabilities = lambda: {"available": False}  # type: ignore[method-assign]

    chat = repo.create_chat(title="Ditto + Cover Intro")
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial para YouTube con el Profesor Kronos comparando RAM vs SSD sin música",
        auto_route=True,
        quality_preset="fast",
    )
    p = res.generation["params"]
    assert p["presenter_lipsynced"] is True
    assert p["presenter_avatar_engine"] == "ditto_talkinghead"
    assert p["cover_intro_included"] is True
    assert ditto.calls == 1
    assert muse.calls == 0
    # Beat 1 voice starts cleanly AFTER the 1.2s cover intro fade (~0.85s + 0.15s = ~1.0s)!
    lines = p["audio_dialogue_lines"]
    assert len(lines) == 3
    assert float(lines[0]["start_s"]) >= 0.90

    # Opt-out ("sin portada") skips cover intro cleanly so Beat 1 starts right at 0.15s
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="Haz un tutorial para YouTube con Profesor Kronos comparando RAM vs SSD sin música sin portada",
        auto_route=True,
        quality_preset="fast",
    )
    p2 = res2.generation["params"]
    assert p2["cover_intro_included"] is False
    assert float(p2["audio_dialogue_lines"][0]["start_s"]) == pytest.approx(0.15, abs=0.05)
