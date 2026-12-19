"""Phase 9 (V3.6) tests: Autonomous 2x SPAN HD/1080p video upscaling + continuation OOM guard."""

from __future__ import annotations

import hashlib
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

from backend.audio_engine import (
    AudioScript,
    LocalTTSClient,
    SynthesizedLine,
    has_audio_stream,
)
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
from backend.image_engine import (
    BaseMediaEngine,
    EngineHealthStatus,
    LocalVideoUpscalerClient,
    MediaExecutionResult,
    ProgressCallback,
    find_ffmpeg_executable,
    probe_video_metadata,
    should_auto_upscale_video,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)


def _make_mp4(dest: Path, *, width: int, height: int, duration_s: float = 1.5, fps: int = 16) -> None:
    ffmpeg = find_ffmpeg_executable()
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_s}",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, res.stderr


def _make_wav(dest: Path, *, freq_hz: float = 300.0, duration_s: float = 0.6) -> None:
    sr = 24000
    n = int(sr * duration_s)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(12000 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            frames.extend(struct.pack("<h", val))
        wf.writeframes(bytes(frames))


class ScriptedLLM(BaseLLMClient):
    provider = "ollama"

    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)

    async def health(self) -> LLMHealthStatus:
        return LLMHealthStatus(
            provider="ollama",
            online=True,
            base_url="http://127.0.0.1:11434",
            loaded_models=[],
            available_models_count=1,
        )

    async def list_models(self) -> list[LLMModelInfo]:
        return [
            LLMModelInfo(
                id="qwen3-vl:8b-instruct",
                provider="ollama",
                display_name="qwen3-vl:8b-instruct",
                supports_vision=False,
            )
        ]

    async def ensure_model_loaded(self, model_id: str, *, context_length: int | None = None) -> dict[str, Any]:
        return {"model_id": model_id}

    async def chat(
        self,
        *,
        model_id: str,
        messages: list[ChatMessageInput],
        temperature: float = 0.35,
        max_tokens: int = 2048,
        context_length: int | None = None,
        json_mode: bool = False,
    ) -> LLMResponse:
        content = self._responses.pop(0) if self._responses else "{}"
        return LLMResponse(
            provider="ollama",
            model=model_id,
            content=content,
            duration_ms=10,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class StubVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="RTX 4060 Mock",
                vram_total_mb=8188,
                vram_used_mb=800,
                vram_free_mb=7388,
                gpu_util_pct=5,
            ),
            ram=RamTelemetry(
                ram_total_mb=32768,
                ram_used_mb=11000,
                ram_available_mb=21768,
                ram_percent=33.6,
            ),
        )

    async def prepare_for_llm(self, provider: str) -> dict[str, Any]:
        return {"owner": "llm"}

    async def prepare_for_comfyui(self, *, enforce_thresholds: bool = True) -> dict[str, Any]:
        snap = await self.get_snapshot()
        return {"owner": "comfyui", "snapshot": snap.model_dump()}

    async def release_comfyui(self, *, free_memory: bool = True) -> MemoryReleaseResult:
        snap = await self.get_snapshot()
        return MemoryReleaseResult(
            target="comfyui",
            released=True,
            duration_ms=5,
            before=snap,
            after=snap,
            details={"free_memory": free_memory},
        )


class StubVideoAndFoleyEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

    def __init__(self, *, clip_fixture: Path, foley_fixture: Path, src_w: int = 960, src_h: int = 544) -> None:
        self.clip_fixture = clip_fixture
        self.foley_fixture = foley_fixture
        self.src_w = src_w
        self.src_h = src_h
        self.recorded_plans: list[PromptPlan] = []

    async def health(self) -> EngineHealthStatus:
        return EngineHealthStatus(
            engine_name=self.engine_name,
            modality="video",
            online=True,
            base_url="http://127.0.0.1:8188",
        )

    async def ensure_running(self) -> dict[str, Any]:
        return {"started": False, "online": True}

    async def get_audio_capabilities(self) -> dict[str, Any]:
        return {"available": True}

    async def generate_video_foley(
        self,
        *,
        video_path: Path,
        duration_s: float,
        prompt: str,
        negative_prompt: str,
        output_path: Path,
        seed: int,
        disable_visual_sync: bool = False,
    ) -> Path:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self.foley_fixture, output_path)
        return output_path

    async def execute(
        self,
        *,
        plan: PromptPlan,
        generation_id: str,
        output_dir: Path,
        input_image_path: Path | None = None,
        mask_image_path: Path | None = None,
        progress_callback: ProgressCallback | None = None,
    ) -> MediaExecutionResult:
        self.recorded_plans.append(plan)
        output_dir.mkdir(parents=True, exist_ok=True)
        dest = output_dir / f"{generation_id}.mp4"
        shutil.copy2(self.clip_fixture, dest)
        raw = dest.read_bytes()
        return MediaExecutionResult(
            modality="video",
            mode="video",
            engine_name=self.engine_name,
            checkpoint_name=plan.checkpoint_name,
            output_path=dest,
            relative_path=f"outputs/{dest.name}",
            mime_type="video/mp4",
            width=plan.params.width,
            height=plan.params.height,
            size_bytes=len(raw),
            sha256=hashlib.sha256(raw).hexdigest(),
            prompt_id=f"vid-{generation_id[:6]}",
            duration_ms=400,
            duration_ms_media=1500,
            fps=16,
            frame_count=24,
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


class StubTTS(LocalTTSClient):
    def __init__(self, settings: Settings, wav_path: Path) -> None:
        super().__init__(settings)
        self._wav_path = wav_path

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True}

    async def synthesize_script(self, *, script: AudioScript, output_dir: Path) -> list[SynthesizedLine]:
        output_dir.mkdir(parents=True, exist_ok=True)
        out = output_dir / "line_0.wav"
        shutil.copy2(self._wav_path, out)
        return [
            SynthesizedLine(
                index=0,
                speaker_id=script.cast[0].speaker_id if script.cast else "narrador",
                wav_path=out,
                sample_rate=24000,
                duration_s=0.6,
                start_s=0.1,
                on_camera=False,
            )
        ]


class FakeUpscalerClient(LocalVideoUpscalerClient):
    """Stub 2x SPAN upscaler returning a real 1920x1088 MP4 fixture and recording every call."""

    def __init__(self, settings: Settings, hd_fixture: Path) -> None:
        super().__init__(settings)
        self._hd_fixture = hd_fixture
        self.calls: list[dict[str, Any]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {
            "available": True,
            "engine": "span_2x_fp16",
            "model_name": "2xNomosUni_span_multijpg_ldl.safetensors",
        }

    async def upscale_video(
        self,
        *,
        video_path: Path,
        output_path: Path,
        max_long_edge: int = 1920,
        preserve_audio: bool = False,
        crf: int = 17,
        timeout_sec: float = 300.0,
    ) -> dict[str, Any]:
        self.calls.append(
            {
                "video_path": str(video_path),
                "preserve_audio": preserve_audio,
                "had_audio_before": has_audio_stream(video_path),
            }
        )
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self._hd_fixture, output_path)
        return {
            "ok": True,
            "upscaled": True,
            "model_name": "2xNomosUni_span_multijpg_ldl.safetensors",
            "architecture": "SPAN",
            "scale": 2,
            "source_width": 960,
            "source_height": 544,
            "width": 1920,
            "height": 1088,
            "fps": 16.0,
            "frames_total": 24,
            "vram_peak_mb": 980,
            "elapsed_s": 1.2,
            "output_path": str(output_path),
        }


def test_should_auto_upscale_video_and_capabilities_probe(tmp_path: Path) -> None:
    assert should_auto_upscale_video("un guerrero bajo la lluvia", width=960, height=544) is True
    assert should_auto_upscale_video("un guerrero", width=1920, height=1088) is False
    assert should_auto_upscale_video("un guerrero", width=1088, height=1920) is False
    assert should_auto_upscale_video("video borrador sin reescalar", width=832, height=480) is False
    assert should_auto_upscale_video("low res test", width=832, height=480) is False
    assert (
        should_auto_upscale_video(
            "un guerrero",
            width=832,
            height=480,
            enabled_by_config=False,
        )
        is False
    )

    models_dir = tmp_path / "models"
    fake_py = tmp_path / "python.exe"
    fake_py.write_bytes(b"exe")
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        comfyui_root=tmp_path / "comfy",
        comfyui_python=fake_py,
    )
    client = LocalVideoUpscalerClient(settings)
    assert client.detect_capabilities()["available"] is False

    up_dir = models_dir / "upscale_models"
    up_dir.mkdir(parents=True, exist_ok=True)
    (up_dir / settings.video_upscale_model).write_bytes(b"\x00" * 150_000)
    caps = client.detect_capabilities()
    assert caps["available"] is True
    assert caps["engine"] == "span_2x_fp16"
    assert caps["model_name"] == settings.video_upscale_model


async def test_orchestrator_auto_upscales_before_audio_mix_and_protects_continuation(
    tmp_path: Path,
) -> None:
    clip_native = tmp_path / "native_960x544.mp4"
    clip_hd = tmp_path / "hd_1920x1088.mp4"
    _make_mp4(clip_native, width=960, height=544, duration_s=1.2)
    _make_mp4(clip_hd, width=1920, height=1088, duration_s=1.2)
    voice_wav = tmp_path / "voice.wav"
    foley_wav = tmp_path / "foley.wav"
    _make_wav(voice_wav, freq_hz=320.0, duration_s=0.5)
    _make_wav(foley_wav, freq_hz=110.0, duration_s=1.2)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        comfyui_root=tmp_path / "comfy",
    )
    settings.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{settings.wan_video_unet}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_vae}",
    ):
        (models_dir / rel).write_bytes(b"stub")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="V3.6 Upscale",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )

    llm = ScriptedLLM(
        responses=[
            # Turn 1: video motion plan
            (
                '{"interpreted_spanish": "Un farero narrando frente al mar.", '
                '"positive_prompt": "A lighthouse keeper stands on wet rocks as waves crash, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Video generado.", "reasoning": "ok"}'
            ),
            # Turn 1: audio plan
            (
                '{"foley_prompt": "ocean waves crashing on rocky shore, coastal wind", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Deep calm Spanish male narrator", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "La noche guarda secretos.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
            # Turn 2 (continuation): video plan
            (
                '{"interpreted_spanish": "El farero levanta la linterna.", '
                '"positive_prompt": "Continuing smoothly from the last frame, the lighthouse keeper raises a lantern.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Continuación generada.", "reasoning": "ok"}'
            ),
        ]
    )
    engine = StubVideoAndFoleyEngine(clip_fixture=clip_native, foley_fixture=foley_wav)
    upscaler = FakeUpscalerClient(settings, hd_fixture=clip_hd)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAM(settings),
        ollama_client=llm,
        image_engine=engine,
        tts_client=StubTTS(settings, voice_wav),
        upscaler_client=upscaler,
    )

    stages_seen: list[str] = []

    def track(ev: Any) -> None:
        if ev.status == "completed":
            stages_seen.append(ev.stage)

    # Turn 1: Voiced video -> must upscale BEFORE audio_mix (zero double encode!)
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="haz un video con narrador de un farero frente al mar",
        modality="video",
        video_engine="wan22_ti2v_5b",
        quality_preset="balanced",
        param_overrides={"width": 960, "height": 544},
        auto_route=False,
        progress_callback=track,
    )
    assert res1.output_asset is not None
    assert res1.output_asset["width"] == 1920
    assert res1.output_asset["height"] == 1088
    assert "video_upscale" in stages_seen
    assert "audio_mix" in stages_seen
    assert stages_seen.index("video_upscale") < stages_seen.index("audio_mix")
    assert len(upscaler.calls) == 1
    assert upscaler.calls[0]["preserve_audio"] is False
    assert upscaler.calls[0]["had_audio_before"] is False

    out_path1 = orch.resolve_asset_path(res1.output_asset)
    assert has_audio_stream(out_path1) is True
    meta1 = probe_video_metadata(out_path1)
    assert meta1["width"] == 1920 and meta1["height"] == 1088

    params1 = res1.generation["params"]
    assert params1["video_upscaled"] is True
    assert not params1.get("cinematic_finish")
    assert params1["native_width"] == 960
    assert params1["native_height"] == 544
    assert params1["actual_width"] == 1920
    assert params1["actual_height"] == 1088

    # Turn 2: Continuar escena from the 1920x1088 upscaled clip -> MUST feed 960x544 (NOT 1920x1088!) to Wan 2.2
    res2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="ahora levanta la linterna sin audio",
        input_asset_id=res1.output_asset["id"],
        modality="video",
        video_engine="wan22_ti2v_5b",
        quality_preset="balanced",
        auto_route=False,
    )
    assert len(engine.recorded_plans) == 2
    cont_plan = engine.recorded_plans[1]
    assert cont_plan.params.width == 960
    assert cont_plan.params.height == 544
    # And the silent continuation ALSO gets upscaled back to 1920x1088!
    assert res2.output_asset is not None
    assert res2.output_asset["width"] == 1920
    assert res2.output_asset["height"] == 1088
    assert res2.generation["params"]["video_upscaled"] is True
    assert res2.generation["params"]["native_width"] == 960
    assert res2.generation["params"]["native_height"] == 544


async def test_orchestrator_skips_upscale_when_user_requests_no_upscale(tmp_path: Path) -> None:
    clip_native = tmp_path / "native_832x480.mp4"
    clip_hd = tmp_path / "hd_1664x960.mp4"
    _make_mp4(clip_native, width=832, height=480, duration_s=1.0)
    _make_mp4(clip_hd, width=1664, height=960, duration_s=1.0)
    foley_wav = tmp_path / "foley.wav"
    _make_wav(foley_wav, freq_hz=110.0, duration_s=1.0)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        comfyui_root=tmp_path / "comfy",
    )
    settings.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{settings.wan_video_unet}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_vae}",
    ):
        (models_dir / rel).write_bytes(b"stub")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Opt-out upscale",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )
    llm = ScriptedLLM(
        responses=[
            (
                '{"interpreted_spanish": "Un lobo corriendo sin audio y sin reescalar.", '
                '"positive_prompt": "A wolf running across snow, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Listo.", "reasoning": "ok"}'
            )
        ]
    )
    engine = StubVideoAndFoleyEngine(
        clip_fixture=clip_native, foley_fixture=foley_wav, src_w=832, src_h=480
    )
    upscaler = FakeUpscalerClient(settings, hd_fixture=clip_hd)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAM(settings),
        ollama_client=llm,
        image_engine=engine,
        upscaler_client=upscaler,
    )
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="un lobo corriendo sin audio y sin reescalar",
        modality="video",
        video_engine="wan22_ti2v_5b",
        param_overrides={"width": 832, "height": 480},
        auto_route=False,
    )
    assert len(upscaler.calls) == 0
    assert res.output_asset is not None
    assert res.output_asset["width"] == 832
    assert res.output_asset["height"] == 480
    assert not res.generation["params"].get("video_upscaled")
    assert res.generation["params"].get("cinematic_finish") is True
