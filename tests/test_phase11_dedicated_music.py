"""Phase 11 (V3.8) tests: Dedicated stereo music score separated from Foley + 3-stem -14 LUFS broadcast mix."""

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
    LocalMusicClient,
    LocalTTSClient,
    SynthesizedLine,
    detect_audio_intent,
    has_audio_stream,
    mix_audio_into_video,
    mix_music_under_existing_audio,
    plan_audio_script,
    sanitize_music_prompt,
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
    MediaExecutionResult,
    ProgressCallback,
    find_ffmpeg_executable,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)


def _make_mp4(dest: Path, *, width: int = 960, height: int = 544, duration_s: float = 1.6) -> None:
    ffmpeg = find_ffmpeg_executable()
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={width}x{height}:rate=16:duration={duration_s}",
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


def _make_wav(
    dest: Path,
    *,
    freq_hz: float = 300.0,
    duration_s: float = 0.8,
    channels: int = 1,
    sr: int = 32000,
) -> None:
    n = int(sr * duration_s)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(channels)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(11000 * math.sin(2.0 * math.pi * freq_hz * i / sr))
            if channels == 2:
                val_r = int(11000 * math.sin(2.0 * math.pi * (freq_hz * 1.25) * i / sr))
                frames.extend(struct.pack("<hh", val, val_r))
            else:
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


class StubVideoFoleyEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

    def __init__(self, *, clip_fixture: Path, foley_fixture: Path) -> None:
        self.clip_fixture = clip_fixture
        self.foley_fixture = foley_fixture
        self.execute_count = 0
        self.foley_count = 0
        self.foley_negatives: list[str] = []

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
        self.foley_count += 1
        self.foley_negatives.append(negative_prompt)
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
        self.execute_count += 1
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
            prompt_id=f"vid-{self.execute_count}",
            duration_ms=300,
            duration_ms_media=1600,
            fps=16,
            frame_count=26,
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


class StubTTS(LocalTTSClient):
    def __init__(self, settings: Settings, wav_path: Path) -> None:
        super().__init__(settings)
        self._wav_path = wav_path
        self.synth_calls = 0

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True}

    async def synthesize_script(self, *, script: AudioScript, output_dir: Path) -> list[SynthesizedLine]:
        self.synth_calls += 1
        output_dir.mkdir(parents=True, exist_ok=True)
        out_list: list[SynthesizedLine] = []
        for idx, line in enumerate(script.dialogue_lines):
            out = output_dir / f"line_{idx}.wav"
            shutil.copy2(self._wav_path, out)
            out_list.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=line.speaker_id,
                    wav_path=out,
                    sample_rate=32000,
                    duration_s=0.6,
                    start_s=line.start_s,
                    text=line.text,
                    on_camera=line.on_camera,
                )
            )
        return out_list


class FakeMusicClient(LocalMusicClient):
    def __init__(self, settings: Settings, music_wav: Path) -> None:
        super().__init__(settings)
        self._music_wav = music_wav
        self.calls: list[dict[str, Any]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "engine": "musicgen_stereo_medium"}

    async def generate_soundtrack(
        self,
        *,
        prompt: str,
        duration_s: float,
        output_path: Path,
        seed: int | None = None,
        guidance_scale: float = 3.0,
        timeout_sec: float = 240.0,
    ) -> dict[str, Any]:
        self.calls.append({"prompt": prompt, "duration_s": duration_s})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(self._music_wav, output_path)
        return {
            "ok": True,
            "generated": True,
            "engine": "musicgen_stereo_medium",
            "output_wav": str(output_path),
            "sample_rate": 32000,
            "channels": 2,
            "duration_s": round(duration_s, 2),
            "vram_peak_mb": 3850,
            "elapsed_s": 1.1,
        }


async def test_music_director_separation_and_capabilities_probe(tmp_path: Path) -> None:
    assert detect_audio_intent("escena con piano suave y lluvia").wants_music is True
    assert detect_audio_intent("tráiler épico con narrador").wants_music is True

    clean_m = sanitize_music_prompt("dramatic orchestra with singing vocals and cello")
    assert "vocal" not in clean_m.split("no vocals")[0].lower()
    assert "instrumental" in clean_m.lower()

    llm = ScriptedLLM(
        [
            (
                '{"foley_prompt": "gentle rain tapping on window glass, distant thunder", '
                '"music_prompt": "melancholic solo cello and soft felt piano underscore, slow cinematic mood", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Deep warm Spanish male narrator", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "La lluvia nunca olvida.", "start_s": 0.2, "emotion": "calm", "on_camera": false}]}'
            )
        ]
    )
    script = await plan_audio_script(
        client=llm,
        model_id="qwen3-vl:8b-instruct",
        user_prompt="narrador bajo la lluvia con música de piano y chelo",
        scene_context="Rainy night window.",
        duration_s=5.0,
        wants_dialogue=True,
        wants_music=True,
        dedicated_music_available=True,
    )
    assert "music" in script.foley_negative.lower()
    assert "human speech" in script.foley_negative.lower()
    assert "cello" in script.music_prompt.lower()
    assert "instrumental" in script.music_prompt.lower()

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
    client = LocalMusicClient(settings)
    assert client.detect_capabilities()["available"] is False
    m_dir = models_dir / "music" / settings.music_model_dir
    m_dir.mkdir(parents=True, exist_ok=True)
    (m_dir / "model.safetensors").write_bytes(b"\x00" * 150_000)
    assert client.detect_capabilities()["available"] is True


def test_three_stem_lufs_mixer_and_additive_music_under_existing_audio(tmp_path: Path) -> None:
    vid = tmp_path / "scene.mp4"
    _make_mp4(vid, duration_s=1.8)
    v_wav = tmp_path / "voice.wav"
    f_wav = tmp_path / "foley.wav"
    m_wav = tmp_path / "music.wav"
    _make_wav(v_wav, freq_hz=310.0, duration_s=0.7, channels=1)
    _make_wav(f_wav, freq_hz=110.0, duration_s=1.8, channels=1)
    _make_wav(m_wav, freq_hz=220.0, duration_s=1.8, channels=2)

    out_3stem = tmp_path / "out_3stem.mp4"
    res = mix_audio_into_video(
        video_path=vid,
        dialogue_lines=[
            SynthesizedLine(
                index=0,
                speaker_id="narrador",
                wav_path=v_wav,
                sample_rate=32000,
                duration_s=0.7,
                start_s=0.2,
                text="Tres pistas independientes.",
            )
        ],
        foley_path=f_wav,
        music_path=m_wav,
        output_path=out_3stem,
        target_lufs=-14.0,
    )
    assert res["mixed"] is True
    assert res["has_dialogue"] is True
    assert res["has_foley"] is True
    assert res["has_music"] is True
    assert res["target_lufs"] == -14.0
    assert has_audio_stream(out_3stem) is True

    # Additive music directly under existing voiced clip
    voiced_only = tmp_path / "voiced_only.mp4"
    mix_audio_into_video(
        video_path=vid,
        dialogue_lines=[
            SynthesizedLine(
                index=0,
                speaker_id="narrador",
                wav_path=v_wav,
                sample_rate=32000,
                duration_s=0.7,
                start_s=0.2,
                text="Voz original intacta.",
            )
        ],
        foley_path=f_wav,
        output_path=voiced_only,
    )
    layered = tmp_path / "layered.mp4"
    add_res = mix_music_under_existing_audio(
        video_path=voiced_only,
        music_path=m_wav,
        output_path=layered,
        target_lufs=-14.0,
    )
    assert add_res["mixed"] is True
    assert add_res["has_music"] is True
    assert add_res["preserved_existing_audio"] is True
    assert has_audio_stream(layered) is True


async def test_orchestrator_3stem_video_and_instant_additive_music_post_edit(tmp_path: Path) -> None:
    clip = tmp_path / "clip.mp4"
    _make_mp4(clip, duration_s=1.6)
    v_wav = tmp_path / "v.wav"
    f_wav = tmp_path / "f.wav"
    m_wav = tmp_path / "m.wav"
    _make_wav(v_wav, freq_hz=330.0, duration_s=0.6, channels=1)
    _make_wav(f_wav, freq_hz=120.0, duration_s=1.6, channels=1)
    _make_wav(m_wav, freq_hz=210.0, duration_s=1.6, channels=2)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        comfyui_root=tmp_path / "comfy",
        video_auto_upscale=False,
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
        title="Dedicated music",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )

    llm = ScriptedLLM(
        [
            # Turn 1: video prompt (NO music requested initially)
            (
                '{"interpreted_spanish": "Un navegante frente a una tormenta en el mar.", '
                '"positive_prompt": "A sailor stands on a wooden ship deck during ocean rain, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Video listo.", "reasoning": "ok"}'
            ),
            # Turn 1: audio plan (dialogue + Foley, no music)
            (
                '{"foley_prompt": "ocean waves hitting wooden hull and steady rain", '
                '"music_prompt": "", '
                '"cast": [{"speaker_id": "capitan", "voice_description": "Weathered deep Spanish male voice", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "capitan", "text": "El horizonte nos llama.", "start_s": 0.1, "emotion": "determined", "on_camera": false}]}'
            ),
            # Turn 2 (post-edit "ponle música épica"): music plan ONLY
            (
                '{"foley_prompt": "", '
                '"music_prompt": "epic orchestral adventure score, soaring strings and warm French horns, instrumental only", '
                '"cast": [], "dialogue_lines": []}'
            ),
            # Turn 3 (fresh video WITH 3 stems directly): video prompt
            (
                '{"interpreted_spanish": "Una violinista bajo la lluvia con narrador y música de chelo.", '
                '"positive_prompt": "A woman stands under city rain at dusk with glowing streetlamps, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Escena musical lista.", "reasoning": "ok"}'
            ),
            # Turn 3: 3-stem audio plan (dialogue + pure Foley + dedicated music)
            (
                '{"foley_prompt": "steady evening rain on asphalt and soft distant breeze", '
                '"music_prompt": "emotional solo cello and soft piano film soundtrack, melancholic tempo", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Warm calm Spanish male narrator", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "Cada gota guarda una melodía.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
        ]
    )
    engine = StubVideoFoleyEngine(clip_fixture=clip, foley_fixture=f_wav)
    tts = StubTTS(settings, v_wav)
    music = FakeMusicClient(settings, m_wav)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAM(settings),
        ollama_client=llm,
        image_engine=engine,
        tts_client=tts,
        music_client=music,
    )

    # Turn 1: Voiced + Foley clip without music
    r1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="haz un video con narrador de un navegante en una tormenta",
        modality="video",
        video_engine="wan22_ti2v_5b",
        param_overrides={"width": 960, "height": 544},
        auto_route=False,
    )
    assert engine.execute_count == 1 and tts.synth_calls == 1 and engine.foley_count == 1
    assert len(music.calls) == 0
    assert r1.generation["params"]["audio_has_music"] is False

    # Turn 2: Instant additive music post-edit ("ponle música épica") -> ZERO re-render of Wan2.2, TTS, OR Foley!
    r2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="ponle música épica de orquesta",
        auto_route=True,
    )
    assert engine.execute_count == 1  # No Wan 2.2
    assert tts.synth_calls == 1  # Preserved existing TTS voice!
    assert engine.foley_count == 1  # Preserved existing Foley!
    assert len(music.calls) == 1
    assert r2.generation["engine_name"] == "video_post_edit"
    assert r2.generation["params"]["audio_has_music"] is True
    assert r2.generation["params"]["audio_dialogue_lines"][0]["text"] == "El horizonte nos llama."
    assert r2.output_asset is not None
    assert has_audio_stream(orch.resolve_asset_path(r2.output_asset)) is True

    # Turn 3: Fresh 3-stem video directly (dialogue + pure music-free Foley + dedicated MusicGen score)
    r3 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="haz un video con narrador bajo la lluvia y música de chelo y piano",
        modality="video",
        video_engine="wan22_ti2v_5b",
        param_overrides={"width": 960, "height": 544},
        auto_route=False,
    )
    assert engine.execute_count == 2 and tts.synth_calls == 2 and engine.foley_count == 2
    assert len(music.calls) == 2
    assert "music" in engine.foley_negatives[-1].lower()
    assert r3.generation["params"]["audio_has_dialogue"] is True
    assert r3.generation["params"]["audio_has_foley"] is True
    assert r3.generation["params"]["audio_has_music"] is True
    assert "cello" in r3.generation["params"]["audio_music_prompt"].lower()
