"""Phase 10 (V3.7) tests: Fast autonomous chat video post-editing (mute, voice redub, 1080p, ASS subtitles)."""

from __future__ import annotations

import asyncio
import hashlib
import math
import shutil
import struct
import subprocess
import wave
from pathlib import Path
from typing import Any

from PIL import Image, ImageChops

from backend.audio_engine import (
    AudioScript,
    LocalTTSClient,
    SynthesizedLine,
    has_audio_stream,
    mix_audio_into_video,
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
    build_ass_document,
    build_subtitles_from_texts,
    burn_subtitles_into_video,
    detect_video_post_edit_intent,
    find_ffmpeg_executable,
    probe_video_metadata,
    strip_audio_from_video,
    wrap_subtitle_text,
)
from backend.llm.base import (
    BaseLLMClient,
    ChatMessageInput,
    LLMHealthStatus,
    LLMModelInfo,
    LLMResponse,
    PromptPlan,
)


def _make_mp4(
    dest: Path,
    *,
    width: int,
    height: int,
    duration_s: float = 1.6,
    fps: int = 16,
    moving: bool = False,
) -> None:
    ffmpeg = find_ffmpeg_executable()
    src_filter = (
        f"testsrc2=size={width}x{height}:rate={fps}:duration={duration_s}"
        if moving
        else f"color=c=#18202c:s={width}x{height}:r={fps}:d={duration_s}"
    )
    res = subprocess.run(
        [
            ffmpeg,
            "-y",
            "-f",
            "lavfi",
            "-i",
            src_filter,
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
        self.received_prompts: list[str] = []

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
        self.received_prompts.append(messages[-1].content)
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


class CountingVideoEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

    def __init__(self, *, clip_fixture: Path, foley_fixture: Path) -> None:
        self.clip_fixture = clip_fixture
        self.foley_fixture = foley_fixture
        self.execute_count = 0
        self.foley_count = 0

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
        lines: list[SynthesizedLine] = []
        for idx, line in enumerate(script.dialogue_lines):
            out = output_dir / f"line_{idx}.wav"
            shutil.copy2(self._wav_path, out)
            lines.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=line.speaker_id,
                    wav_path=out,
                    sample_rate=24000,
                    duration_s=0.6,
                    start_s=line.start_s,
                    text=line.text,
                    on_camera=line.on_camera,
                )
            )
        return lines


class FakeUpscaler(LocalVideoUpscalerClient):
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
        self.calls.append({"preserve_audio": preserve_audio})
        output_path.parent.mkdir(parents=True, exist_ok=True)
        if preserve_audio and has_audio_stream(video_path):
            ffmpeg = find_ffmpeg_executable()
            proc = await asyncio.to_thread(
                subprocess.run,
                [
                    ffmpeg,
                    "-y",
                    "-i",
                    str(self._hd_fixture),
                    "-i",
                    str(video_path),
                    "-map",
                    "0:v:0",
                    "-map",
                    "1:a:0",
                    "-c:v",
                    "copy",
                    "-c:a",
                    "copy",
                    "-shortest",
                    str(output_path),
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            assert proc.returncode == 0, proc.stderr
        else:
            shutil.copy2(self._hd_fixture, output_path)
        return {
            "ok": True,
            "upscaled": True,
            "model_name": "2xNomosUni_span_multijpg_ldl.safetensors",
            "width": 1920,
            "height": 1088,
            "source_width": 960,
            "source_height": 544,
            "frames_total": 26,
            "vram_peak_mb": 980,
        }


def test_post_edit_intent_detector_routes_accurately_and_blocks_creations() -> None:
    i_mute = detect_video_post_edit_intent("quítale el audio", has_video_context=True)
    assert i_mute.is_post_edit is True and i_mute.strip_audio is True and i_mute.replace_audio is False

    i_voice = detect_video_post_edit_intent(
        "cámbiale la voz a una mujer serena", has_video_context=True
    )
    assert i_voice.is_post_edit is True
    assert i_voice.replace_audio is True
    assert i_voice.wants_voice_change is True
    assert i_voice.strip_audio is False

    i_combo = detect_video_post_edit_intent(
        "súbelo a 1080p y ponle subtítulos limpios", has_video_context=True
    )
    assert i_combo.is_post_edit is True
    assert i_combo.upscale_1080p is True
    assert i_combo.add_subtitles is True

    i_quoted = detect_video_post_edit_intent(
        'agrégale subtítulos diciendo "Algunas historias cobran vida al anochecer"',
        has_video_context=True,
    )
    assert i_quoted.is_post_edit is True
    assert i_quoted.add_subtitles is True
    assert i_quoted.explicit_subtitle_texts == ["Algunas historias cobran vida al anochecer"]

    i_foley_only = detect_video_post_edit_intent(
        "quita la voz y deja solo música épica", has_video_context=True
    )
    assert i_foley_only.is_post_edit is True
    assert i_foley_only.replace_audio is True
    assert i_foley_only.wants_foley_only is True
    assert i_foley_only.wants_music is True
    assert i_foley_only.strip_audio is False

    # Must NEVER hijack new video creations, continuations, or chats with no video
    assert (
        detect_video_post_edit_intent(
            "haz un video de un lobo sin audio y con subtítulos", has_video_context=True
        ).is_post_edit
        is False
    )
    assert (
        detect_video_post_edit_intent(
            "ahora el personaje levanta la linterna sin audio", has_video_context=True
        ).is_post_edit
        is False
    )
    assert detect_video_post_edit_intent("quítale el audio", has_video_context=False).is_post_edit is False


def test_strip_audio_and_clean_ass_subtitles_ffmpeg_roundtrip(tmp_path: Path) -> None:
    src = tmp_path / "base.mp4"
    _make_mp4(src, width=960, height=544, duration_s=1.6)
    wav = tmp_path / "v.wav"
    _make_wav(wav, freq_hz=280.0, duration_s=0.8)
    mix_audio_into_video(
        video_path=src,
        dialogue_lines=[
            SynthesizedLine(
                index=0,
                speaker_id="narrador",
                wav_path=wav,
                sample_rate=24000,
                duration_s=0.8,
                start_s=0.1,
                text="La tormenta comienza ahora.",
            )
        ],
    )
    assert has_audio_stream(src) is True

    # 1. Strip audio losslessly
    muted = tmp_path / "muted.mp4"
    strip_res = strip_audio_from_video(video_path=src, output_path=muted)
    assert strip_res["stripped"] is True
    assert has_audio_stream(muted) is False
    assert probe_video_metadata(muted)["width"] == 960

    # 2. Clean ASS subtitle burn preserving audio losslessly
    wrapped = wrap_subtitle_text(
        "Algunas historias solo cobran vida cuando cae la noche sobre la biblioteca",
        max_chars_per_line=40,
    )
    assert r"\N" in wrapped
    cues = build_subtitles_from_texts(["Algunas historias solo cobran vida al anochecer."], duration_s=1.6)
    ass_doc = build_ass_document(cues, width=960, height=544)
    assert "PlayResX: 960" in ass_doc and "Dialogue:" in ass_doc

    subtitled = tmp_path / "subtitled.mp4"
    burn_res = burn_subtitles_into_video(
        video_path=src,
        output_path=subtitled,
        cues=cues,
        width=960,
        height=544,
    )
    assert burn_res["burned"] is True
    assert burn_res["cue_count"] == 1
    assert has_audio_stream(subtitled) is True

    # Verify subtitles actually rendered visually in bottom-third of the frame
    ff = find_ffmpeg_executable()
    f0 = tmp_path / "f_orig.png"
    f1 = tmp_path / "f_sub.png"
    subprocess.run([ff, "-y", "-ss", "0.7", "-i", str(src), "-frames:v", "1", str(f0)], check=True, capture_output=True)
    subprocess.run([ff, "-y", "-ss", "0.7", "-i", str(subtitled), "-frames:v", "1", str(f1)], check=True, capture_output=True)
    im0 = Image.open(f0).convert("RGB").crop((0, 380, 960, 544))
    im1 = Image.open(f1).convert("RGB").crop((0, 380, 960, 544))
    diff = ImageChops.difference(im0, im1)
    assert diff.getbbox() is not None


async def test_orchestrator_fast_chat_post_edits_without_rerendering_wan22(tmp_path: Path) -> None:
    clip_native = tmp_path / "native_960x544.mp4"
    clip_hd = tmp_path / "hd_1920x1088.mp4"
    _make_mp4(clip_native, width=960, height=544, duration_s=1.6, moving=True)
    _make_mp4(clip_hd, width=1920, height=1088, duration_s=1.6, moving=True)
    voice_wav = tmp_path / "voice.wav"
    foley_wav = tmp_path / "foley.wav"
    _make_wav(voice_wav, freq_hz=320.0, duration_s=0.6)
    _make_wav(foley_wav, freq_hz=120.0, duration_s=1.6)

    models_dir = tmp_path / "models"
    for sub in ("diffusion_models", "text_encoders", "vae"):
        (models_dir / sub).mkdir(parents=True, exist_ok=True)
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models_dir,
        comfyui_root=tmp_path / "comfy",
        video_auto_upscale=False,  # Keep Turn 1 at 960x544 so we can test on-demand 1080p post-edit!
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
        title="Post-edit chat",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )

    llm = ScriptedLLM(
        responses=[
            # Turn 1: initial video plan
            (
                '{"interpreted_spanish": "Un escritor frente a la chimenea narrando.", '
                '"positive_prompt": "A young writer sits beside a warm fireplace, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Video listo.", "reasoning": "ok"}'
            ),
            # Turn 1: initial audio plan
            (
                '{"foley_prompt": "crackling fireplace embers in a quiet wooden library", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Warm young Spanish male narrator", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "Algunas historias cobran vida de noche.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
            # Turn 4: voice redub audio plan
            (
                '{"foley_prompt": "crackling fireplace embers in a quiet wooden library", '
                '"cast": [{"speaker_id": "narradora", "voice_description": "Warm expressive Spanish female narrator in her 30s", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narradora", "text": "Algunas historias cobran vida de noche.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
        ]
    )
    engine = CountingVideoEngine(clip_fixture=clip_native, foley_fixture=foley_wav)
    tts = StubTTS(settings, voice_wav)
    upscaler = FakeUpscaler(settings, hd_fixture=clip_hd)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAM(settings),
        ollama_client=llm,
        image_engine=engine,
        tts_client=tts,
        upscaler_client=upscaler,
    )

    # Turn 1: Generate initial voiced 960x544 video
    res1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="haz un video con narrador de un escritor frente a la chimenea",
        modality="video",
        video_engine="wan22_ti2v_5b",
        param_overrides={"width": 960, "height": 544},
        auto_route=False,
    )
    assert engine.execute_count == 1
    assert res1.output_asset is not None
    assert res1.generation["params"]["audio_dialogue_lines"][0]["text"] == "Algunas historias cobran vida de noche."

    # Turn 2: Direct chat follow-up WITHOUT attaching anything -> instant clean subtitles from saved script!
    res_sub = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="agrégale subtítulos limpios",
        auto_route=True,
    )
    assert engine.execute_count == 1  # ZERO Wan 2.2 re-render!
    assert res_sub.output_asset is not None
    assert res_sub.generation["engine_name"] == "video_post_edit"
    assert res_sub.generation["params"]["subtitles_burned"] is True
    assert res_sub.generation["params"]["subtitle_count"] == 1
    assert has_audio_stream(orch.resolve_asset_path(res_sub.output_asset)) is True

    # Turn 3: Direct chat follow-up -> instant lossless audio strip!
    res_mute = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="quítale el audio",
        auto_route=True,
    )
    assert engine.execute_count == 1  # ZERO Wan 2.2 re-render!
    assert res_mute.output_asset is not None
    assert res_mute.generation["params"]["audio_stripped"] is True
    assert has_audio_stream(orch.resolve_asset_path(res_mute.output_asset)) is False

    # Turn 4: Attached original clip -> combo voice redub + 1080p upscale in ONE turn (ZERO Wan 2.2 re-render!)
    res_combo = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="cámbiale la voz a una mujer y súbelo a 1080p",
        input_asset_id=res1.output_asset["id"],
        auto_route=True,
    )
    assert engine.execute_count == 1  # STILL ZERO Wan 2.2 re-render!
    assert tts.synth_calls == 2
    assert len(upscaler.calls) == 1
    assert upscaler.calls[0]["preserve_audio"] is True
    assert res_combo.output_asset is not None
    assert res_combo.output_asset["width"] == 1920
    assert res_combo.output_asset["height"] == 1088
    assert res_combo.generation["params"]["native_width"] == 960
    assert res_combo.generation["params"]["native_height"] == 544
    assert res_combo.generation["params"]["video_upscaled"] is True
    assert has_audio_stream(orch.resolve_asset_path(res_combo.output_asset)) is True
    # Verify existing spoken line was passed into audio_plan so the female voice keeps the exact script!
    assert "Algunas historias cobran vida de noche." in llm.received_prompts[-1]
