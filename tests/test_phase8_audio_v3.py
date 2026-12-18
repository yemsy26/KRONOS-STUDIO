"""Phase V3.3 unit tests: autonomous multi-voice audio director, MMAudio workflow, and -14 LUFS mixer."""

from __future__ import annotations

import hashlib
import subprocess
from pathlib import Path
from typing import Any

from PIL import Image

from backend.audio_engine import (
    AudioScript,
    LocalTTSClient,
    SynthesizedLine,
    detect_audio_intent,
    has_audio_stream,
    mix_audio_into_video,
    plan_audio_script,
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
from backend.db import Database, KronosRepository
from backend.image_engine import (
    BaseMediaEngine,
    EngineHealthStatus,
    FluxKontextWorkflowBuilder,
    MediaExecutionResult,
    ProgressCallback,
    find_ffmpeg_executable,
)
from backend.llm import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)


def _make_wav_tone(dest: Path, *, freq_hz: int = 440, duration_s: float = 0.7) -> None:
    ffmpeg = find_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency={freq_hz}:duration={duration_s}",
            "-ar",
            "24000",
            "-ac",
            "1",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


def _make_silent_mp4(dest: Path, *, duration_s: float = 2.4) -> None:
    ffmpeg = find_ffmpeg_executable()
    proc = subprocess.run(
        [
            ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size=320x192:rate=24:duration={duration_s}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(dest),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr


class ScriptedAudioLLM(BaseLLMClient):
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

    async def ensure_model_loaded(
        self, model_id: str, *, context_length: int | None = None
    ) -> dict[str, object]:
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
            duration_ms=15,
            context_length=4096,
        )

    async def unload_all(self) -> bool:
        return True


class StubAudioVRAM(VRAMManager):
    async def get_snapshot(self) -> MemorySnapshot:
        return MemorySnapshot(
            gpu=GpuTelemetry(
                available=True,
                name="RTX 4060 Mock",
                vram_total_mb=8188,
                vram_used_mb=900,
                vram_free_mb=7288,
                gpu_util_pct=5,
            ),
            ram=RamTelemetry(
                ram_total_mb=32768,
                ram_used_mb=12000,
                ram_available_mb=20768,
                ram_percent=36.6,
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


def test_audio_intent_detection_and_mmaudio_workflow_builder(tmp_path: Path) -> None:
    # 1. Autonomous intent classification
    i_mute = detect_audio_intent("haz un video de un lobo sin audio")
    assert i_mute.enabled is False and i_mute.wants_foley is False and i_mute.wants_dialogue is False

    i_foley = detect_audio_intent("un samurái caminando bajo la lluvia en Tokio")
    assert i_foley.enabled is True and i_foley.wants_foley is True and i_foley.wants_dialogue is False

    i_multi = detect_audio_intent(
        'dos voces conversando bajo la lluvia: él dice "Nunca nos rendiremos" y ella responde sonriendo'
    )
    assert i_multi.enabled is True and i_multi.wants_dialogue is True and i_multi.wants_foley is True
    assert i_multi.wants_music is False

    i_music = detect_audio_intent("video épico con música de orquesta y viento fuerte")
    assert i_music.wants_music is True

    # 2. MMAudio fp16 44k workflow builder wires VHS_LoadVideoFFmpegPath -> MMAudioSampler -> SaveAudio
    clip_path = tmp_path / "clip.mp4"
    clip_path.write_bytes(b"stub")
    builder = FluxKontextWorkflowBuilder(Settings())
    wf = builder.build_mmaudio_foley(
        video_path=clip_path,
        duration_s=4.5,
        prompt="heavy rain on cobblestones and distant thunder",
        negative_prompt="music, BGM, human speech",
        seed=777,
        start_time_s=0.0,
    )
    assert wf["1"]["class_type"] == "VHS_LoadVideoFFmpegPath"
    assert wf["1"]["inputs"]["force_rate"] == 25
    assert wf["1"]["inputs"]["custom_width"] == 384
    assert wf["2"]["inputs"]["mmaudio_model"] == "mmaudio_large_44k_v2_fp16.safetensors"
    assert wf["3"]["inputs"]["mode"] == "44k"
    assert wf["3"]["inputs"]["precision"] == "fp16"
    assert wf["4"]["inputs"]["images"] == ["1", 0]
    assert wf["4"]["inputs"]["force_offload"] is True
    assert wf["5"]["class_type"] == "SaveAudio"


async def test_audio_director_multi_voice_script_and_lufs_sidechain_mixer(tmp_path: Path) -> None:
    llm = ScriptedAudioLLM(
        responses=[
            (
                '{"foley_prompt": "steady rain falling on wet stone courtyard, soft wind gusts", '
                '"cast": ['
                '{"speaker_id": "anciano", "voice_description": "Deep wise elderly Spanish male voice in his 60s, calm authoritative pacing", "language": "Spanish"}, '
                '{"speaker_id": "guerrera", "voice_description": "Clear determined young Spanish female voice in her 20s, expressive natural rhythm", "language": "Spanish"}'
                '], '
                '"dialogue_lines": ['
                '{"speaker_id": "anciano", "text": "La tormenta apenas comienza.", "start_s": 0.1, "emotion": "calm"}, '
                '{"speaker_id": "guerrera", "text": "Estoy lista para cruzar el puente.", "start_s": 1.1, "emotion": "determined"}'
                ']}'
            )
        ]
    )
    script = await plan_audio_script(
        client=llm,
        model_id="qwen3-vl:8b-instruct",
        user_prompt="un anciano y una guerrera conversando bajo la lluvia",
        scene_context="Old master and young warrior standing in a rainy stone temple courtyard.",
        duration_s=3.0,
        wants_dialogue=True,
        wants_music=False,
    )
    assert len(script.cast) == 2
    assert {c.speaker_id for c in script.cast} == {"anciano", "guerrera"}
    assert len(script.dialogue_lines) == 2
    assert "human speech" in script.foley_negative
    assert "music" in script.foley_negative

    # Real FFmpeg -14 LUFS mix with 2 distinct voice WAVs + Foley track + sidechain ducking
    mp4 = tmp_path / "scene.mp4"
    _make_silent_mp4(mp4, duration_s=2.4)
    assert has_audio_stream(mp4) is False

    v1 = tmp_path / "v1.wav"
    v2 = tmp_path / "v2.wav"
    foley = tmp_path / "foley.wav"
    _make_wav_tone(v1, freq_hz=260, duration_s=0.65)
    _make_wav_tone(v2, freq_hz=520, duration_s=0.65)
    _make_wav_tone(foley, freq_hz=120, duration_s=2.4)

    mix_info = mix_audio_into_video(
        video_path=mp4,
        dialogue_lines=[
            SynthesizedLine(index=0, speaker_id="anciano", wav_path=v1, sample_rate=24000, duration_s=0.65, start_s=0.1),
            SynthesizedLine(index=1, speaker_id="guerrera", wav_path=v2, sample_rate=24000, duration_s=0.65, start_s=0.5),
        ],
        foley_path=foley,
        target_lufs=-14.0,
    )
    assert mix_info["mixed"] is True
    assert mix_info["has_dialogue"] is True
    assert mix_info["has_foley"] is True
    assert mix_info["speakers"] == ["anciano", "guerrera"]
    assert has_audio_stream(mp4) is True


async def test_orchestrator_automatically_adds_multi_voice_and_foley_to_video(tmp_path: Path) -> None:
    mp4_fixture = tmp_path / "raw_video.mp4"
    _make_silent_mp4(mp4_fixture, duration_s=2.4)
    v1_wav = tmp_path / "line0.wav"
    v2_wav = tmp_path / "line1.wav"
    foley_wav = tmp_path / "foley_src.wav"
    _make_wav_tone(v1_wav, freq_hz=240, duration_s=0.6)
    _make_wav_tone(v2_wav, freq_hz=480, duration_s=0.6)
    _make_wav_tone(foley_wav, freq_hz=110, duration_s=2.4)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "loras", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
    )
    settings.ensure_data_dirs()
    for rel in (
        f"diffusion_models/{settings.wan_a14b_i2v_high}",
        f"diffusion_models/{settings.wan_a14b_i2v_low}",
        f"loras/{settings.wan_a14b_i2v_lora_high}",
        f"loras/{settings.wan_a14b_i2v_lora_low}",
        f"text_encoders/{settings.wan_text_encoder}",
        f"vae/{settings.wan_21_vae}",
    ):
        (models_dir / rel).write_bytes(b"mock")

    db = Database(settings.db_path)
    db.initialize()
    repo = KronosRepository(db)
    chat = repo.create_chat(
        title="Autonomous Audio Video",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
        profile_id="auto",
    )
    start_img = settings.outputs_dir / "hero.png"
    Image.new("RGB", (320, 192), (80, 100, 120)).save(start_img)
    sbytes = start_img.read_bytes()
    start_asset = repo.create_asset(
        chat_id=chat["id"],
        role="output",
        asset_type="image",
        file_path="outputs/hero.png",
        original_filename="hero.png",
        mime_type="image/png",
        width=320,
        height=192,
        size_bytes=len(sbytes),
        sha256=hashlib.sha256(sbytes).hexdigest(),
    )

    class AudioAwareVideoEngine(BaseMediaEngine):
        modality = "video"
        engine_name = "comfyui_wan22_a14b"

        async def health(self) -> EngineHealthStatus:
            return EngineHealthStatus(
                engine_name=self.engine_name,
                modality="video",
                online=True,
                base_url="http://127.0.0.1:8188",
            )

        async def ensure_running(self) -> dict[str, Any]:
            return {"started": False, "online": True}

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
            output_dir.mkdir(parents=True, exist_ok=True)
            out = output_dir / f"{generation_id}.mp4"
            raw = mp4_fixture.read_bytes()
            out.write_bytes(raw)
            return MediaExecutionResult(
                modality="video",
                mode="video",
                engine_name=self.engine_name,
                checkpoint_name=plan.checkpoint_name,
                output_path=out,
                relative_path=f"outputs/{out.name}",
                mime_type="video/mp4",
                width=320,
                height=192,
                size_bytes=len(raw),
                sha256=hashlib.sha256(raw).hexdigest(),
                prompt_id="av-001",
                duration_ms=200,
                duration_ms_media=2400,
                fps=32,
                frame_count=77,
            )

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
            seed: int = 42,
        ) -> Path:
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_bytes(foley_wav.read_bytes())
            return output_path

        async def interrupt(self) -> bool:
            return True

        async def free_memory(self) -> bool:
            return True

    class FakeTTSClient(LocalTTSClient):
        def detect_capabilities(self) -> dict[str, Any]:
            return {"available": True, "qwen3_voicedesign_ready": True}

        async def synthesize_script(
            self,
            *,
            script: AudioScript,
            output_dir: Path,
            timeout_sec: float = 240.0,
        ) -> list[SynthesizedLine]:
            output_dir.mkdir(parents=True, exist_ok=True)
            srcs = [v1_wav, v2_wav]
            out: list[SynthesizedLine] = []
            for idx, ln in enumerate(script.dialogue_lines):
                dst = output_dir / f"v_{idx}.wav"
                dst.write_bytes(srcs[idx % len(srcs)].read_bytes())
                out.append(
                    SynthesizedLine(
                        index=idx,
                        speaker_id=ln.speaker_id,
                        wav_path=dst,
                        sample_rate=24000,
                        duration_s=0.6,
                        start_s=ln.start_s,
                    )
                )
            return out

    llm = ScriptedAudioLLM(
        responses=[
            # 1. Video motion plan
            (
                '{"scene_context": "Two warriors speaking in a rainy stone courtyard.", '
                '"positive_prompt": "The warriors turn toward each other at natural real-time speed while rain falls steadily across wet stones.", '
                '"negative_prompt": "blurry", "edit_instruction": "Turn and speak in the rain.", '
                '"assistant_reply": "Generando video con voces realistas y sonido ambiente.", "reasoning": "Audio y video."}'
            ),
            # 2. Autonomous Audio Script (multi-voice + Foley)
            (
                '{"foley_prompt": "steady rainfall hitting stone pavement and soft wind", '
                '"cast": ['
                '{"speaker_id": "narrador", "voice_description": "Warm cinematic Spanish male narrator in his 40s, steady deep tone", "language": "Spanish"}, '
                '{"speaker_id": "guerrera", "voice_description": "Young confident Spanish female warrior voice in her 20s", "language": "Spanish"}'
                '], '
                '"dialogue_lines": ['
                '{"speaker_id": "narrador", "text": "La lluvia cayó sobre el templo.", "start_s": 0.1, "emotion": "dramatic"}, '
                '{"speaker_id": "guerrera", "text": "Nadie detendrá nuestro paso.", "start_s": 1.1, "emotion": "determined"}'
                ']}'
            ),
        ]
    )
    orch = KronosOrchestrator(
        settings=settings,
        repository=repo,
        vram_manager=StubAudioVRAM(settings),
        ollama_client=llm,
        lmstudio_client=llm,
        image_engine=AudioAwareVideoEngine(),
        tts_client=FakeTTSClient(settings),
    )
    res = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="anima esta imagen con narrador y la guerrera hablando bajo la lluvia",
        modality="video",
        video_engine="wan22_a14b_cine",
        input_asset_id=start_asset["id"],
        quality_preset="fast",
    )
    final_mp4 = settings.data_path / res.output_asset["file_path"]
    assert final_mp4.exists()
    assert has_audio_stream(final_mp4) is True
    p = res.generation["params"]
    assert p["audio_mixed"] is True
    assert p["audio_has_dialogue"] is True
    assert p["audio_has_foley"] is True
    assert p["audio_speakers"] == ["guerrera", "narrador"]
    assert p["audio_lufs"] == -14.0
    assert list(settings.temp_dir.glob("audio_*")) == []
