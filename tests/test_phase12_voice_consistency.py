"""Phase 12 (V3.9) tests: Cross-scene Spanish voice consistency via ChatVoiceBank + F5-TTS Spanish cloning."""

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
    ChatVoiceBank,
    DialogueLine,
    LocalTTSClient,
    SynthesizedLine,
    VoiceCharacter,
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


def _make_wav(dest: Path, *, freq_hz: float = 300.0, duration_s: float = 1.4, sr: int = 24000) -> None:
    n = int(sr * duration_s)
    with wave.open(str(dest), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        frames = bytearray()
        for i in range(n):
            val = int(11000 * math.sin(2.0 * math.pi * freq_hz * i / sr))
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


class StubVideoFoleyEngine(BaseMediaEngine):
    modality = "video"
    engine_name = "comfyui_wan22"

    def __init__(self, *, clip_fixture: Path, foley_fixture: Path) -> None:
        self.clip_fixture = clip_fixture
        self.foley_fixture = foley_fixture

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
            duration_ms=300,
            duration_ms_media=1600,
            fps=16,
            frame_count=26,
        )

    async def interrupt(self) -> bool:
        return True

    async def free_memory(self) -> bool:
        return True


class HybridStubTTS(LocalTTSClient):
    """Records `voice_references` passed in and labels lines as `f5_tts_spanish_clone` when cloned."""

    def __init__(self, settings: Settings, wav_path: Path) -> None:
        super().__init__(settings)
        self._wav_path = wav_path
        self.received_refs: list[dict[str, dict[str, str]]] = []

    def detect_capabilities(self) -> dict[str, Any]:
        return {"available": True, "qwen3_voicedesign_ready": True, "f5_spanish_ready": True}

    async def synthesize_script(
        self,
        *,
        script: AudioScript,
        output_dir: Path,
        voice_references: dict[str, dict[str, str]] | None = None,
        timeout_sec: float = 240.0,
    ) -> list[SynthesizedLine]:
        refs = dict(voice_references or {})
        self.received_refs.append(refs)
        output_dir.mkdir(parents=True, exist_ok=True)
        out: list[SynthesizedLine] = []
        for idx, line in enumerate(script.dialogue_lines):
            dest = output_dir / f"line_{idx}.wav"
            shutil.copy2(self._wav_path, dest)
            used_clone = line.speaker_id in refs
            out.append(
                SynthesizedLine(
                    index=idx,
                    speaker_id=line.speaker_id,
                    wav_path=dest,
                    sample_rate=24000,
                    duration_s=1.4,
                    start_s=line.start_s,
                    text=line.text,
                    on_camera=line.on_camera,
                    engine="f5_tts_spanish_clone" if used_clone else "qwen3_tts_voicedesign",
                )
            )
        return out


def test_chat_voice_bank_persistence_alias_and_gender_guards(tmp_path: Path) -> None:
    bank = ChatVoiceBank(tmp_path / "voices")
    wav_male = tmp_path / "male.wav"
    _make_wav(wav_male, freq_hz=180.0, duration_s=2.0)

    prof = bank.register_voice(
        chat_id="chat-1",
        speaker_id="narrador",
        source_wav=wav_male,
        ref_text="Algunas historias solo cobran vida de noche.",
        voice_description="Deep calm Spanish male narrator in his 40s",
        duration_s=2.0,
    )
    assert prof is not None and prof.gender_hint == "male"
    assert Path(prof.ref_wav_path).exists()

    # Exact speaker match + alias match (`voz_en_off` -> `narrador`)
    script_alias = AudioScript(
        cast=[VoiceCharacter(speaker_id="voz_en_off", voice_description="Calm adult Spanish male narrator")],
        dialogue_lines=[DialogueLine(speaker_id="voz_en_off", text="El segundo capítulo comienza.", start_s=0.2)],
    )
    refs_alias = bank.resolve_references_for_script(chat_id="chat-1", script=script_alias)
    assert "voz_en_off" in refs_alias
    assert refs_alias["voz_en_off"]["ref_text"] == "Algunas historias solo cobran vida de noche."

    # Gender mismatch guard: NEVER clone a male voice onto a female speaker!
    script_female = AudioScript(
        cast=[VoiceCharacter(speaker_id="guerrera", voice_description="Clear young Spanish female warrior voice")],
        dialogue_lines=[DialogueLine(speaker_id="guerrera", text="Yo cruzaré primero.", start_s=0.2)],
    )
    refs_female = bank.resolve_references_for_script(chat_id="chat-1", script=script_female)
    assert refs_female == {}

    # LocalTTSClient capability check verifies F5-TTS ckpt + vocab + offline vocos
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
    tts_cli = LocalTTSClient(settings)
    assert tts_cli.detect_capabilities()["f5_spanish_ready"] is False
    f5_dir = models_dir / "tts" / "f5_spanish"
    (f5_dir / "vocos").mkdir(parents=True, exist_ok=True)
    (f5_dir / "model_1250000.safetensors").write_bytes(b"ckpt")
    (f5_dir / "vocab.txt").write_text("a\nb\n", encoding="utf-8")
    (f5_dir / "vocos" / "pytorch_model.bin").write_bytes(b"vocos")
    assert tts_cli.detect_capabilities()["f5_spanish_ready"] is True


async def test_orchestrator_maintains_voice_across_scenes_and_updates_on_voice_change(
    tmp_path: Path,
) -> None:
    clip = tmp_path / "clip.mp4"
    _make_mp4(clip, duration_s=1.6)
    v_wav = tmp_path / "voice.wav"
    f_wav = tmp_path / "foley.wav"
    _make_wav(v_wav, freq_hz=260.0, duration_s=1.4)
    _make_wav(f_wav, freq_hz=110.0, duration_s=1.6)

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
        title="Voice consistency",
        brain_provider="ollama",
        brain_model="qwen3-vl:8b-instruct",
    )

    llm = ScriptedLLM(
        [
            # Scene 1: video plan
            (
                '{"interpreted_spanish": "Un escritor frente a la chimenea narrando.", '
                '"positive_prompt": "A young writer sits beside a warm fireplace, locked-off camera.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Escena 1 lista.", "reasoning": "ok"}'
            ),
            # Scene 1: audio plan (brand-new speaker `narrador`)
            (
                '{"foley_prompt": "crackling fireplace embers", "music_prompt": "", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Warm young Spanish male narrator in his 20s", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "Algunas historias cobran vida al caer la noche.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
            # Scene 2: continuation video plan
            (
                '{"interpreted_spanish": "El escritor abre el libro antiguo.", '
                '"positive_prompt": "Continuing smoothly, the writer opens an old leather book beside the fireplace.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Escena 2 lista.", "reasoning": "ok"}'
            ),
            # Scene 2: audio plan (recurring speaker `narrador`!)
            (
                '{"foley_prompt": "turning old paper page and soft fire crackle", "music_prompt": "", '
                '"cast": [{"speaker_id": "narrador", "voice_description": "Warm young Spanish male narrator in his 20s", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narrador", "text": "Acompáñame al segundo capítulo.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
            # Turn 3: post-edit voice change to female (`cámbiale la voz a una mujer`)
            (
                '{"foley_prompt": "turning old paper page and soft fire crackle", "music_prompt": "", '
                '"cast": [{"speaker_id": "narradora", "voice_description": "Expressive warm Spanish female narrator in her 30s", "language": "Spanish"}], '
                '"dialogue_lines": [{"speaker_id": "narradora", "text": "Acompáñame al segundo capítulo.", "start_s": 0.1, "emotion": "calm", "on_camera": false}]}'
            ),
        ]
    )
    tts = HybridStubTTS(settings, v_wav)
    orch = KronosOrchestrator(
        repository=repo,
        settings=settings,
        vram_manager=StubVRAM(settings),
        ollama_client=llm,
        image_engine=StubVideoFoleyEngine(clip_fixture=clip, foley_fixture=f_wav),
        tts_client=tts,
    )

    # Scene 1: brand-new voice designed with Qwen3-TTS and locked into ChatVoiceBank
    r1 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="haz un video con narrador de un escritor frente a la chimenea",
        modality="video",
        video_engine="wan22_ti2v_5b",
        param_overrides={"width": 960, "height": 544},
        auto_route=False,
    )
    assert tts.received_refs[0] == {}
    assert "narrador" in orch.voice_bank.list_voices(chat["id"])
    assert not r1.generation["params"].get("audio_voice_cloned_speakers")

    # Scene 2: continuation automatically clones `narrador` via F5-TTS Spanish!
    assert r1.output_asset is not None
    r2 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="ahora abre el libro y el narrador continúa hablando",
        input_asset_id=r1.output_asset["id"],
        modality="video",
        video_engine="wan22_ti2v_5b",
        auto_route=False,
    )
    assert "narrador" in tts.received_refs[1]
    assert r2.generation["params"]["audio_voice_cloned_speakers"] == ["narrador"]
    assert "RECURRING CHAT CAST" in llm.received_prompts[3]

    # Turn 3: user explicitly asks to change voice -> bypasses old voice clone and persists new female voice!
    r3 = await orch.run_generation(
        chat_id=chat["id"],
        user_prompt="cámbiale la voz a una mujer",
        auto_route=True,
    )
    assert tts.received_refs[2] == {}  # Must NOT force the old male voice when user asked for a new voice!
    assert "narradora" in orch.voice_bank.list_voices(chat["id"])
    assert r3.generation["engine_name"] == "video_post_edit"


async def test_talking_video_keyframe_anchors_chest_up_medium_closeup_and_16_9() -> None:
    from backend.llm.prompt_translator import (
        PromptTranslator,
        has_explicit_visible_text_request,
        sanitize_visual_video_prompt,
        strip_spoken_dialogue_for_visuals,
    )

    # Negated text phrases MUST NEVER count as requesting visible text!
    assert has_explicit_visible_text_request('Una detective dice "Hola". Sin texto en pantalla.') is False
    assert has_explicit_visible_text_request("Video sin subtítulos ni texto") is False
    assert has_explicit_visible_text_request("Un cartel luminoso con texto en pantalla") is True
    stripped = strip_spoken_dialogue_for_visuals(
        'Ella dice: "Esta ciudad guarda secretos." Sin texto en pantalla.'
    )
    assert "Esta ciudad guarda secretos" not in stripped
    assert "texto en pantalla" not in stripped.lower()
    assert "hablando" not in stripped.lower()

    # Lip-sync canvas guard strips Wan 2.2 silent lip-flapping verbs so MuseTalk controls exact speech sync
    clean_motion = sanitize_visual_video_prompt(
        "The female detective stands under rain while speaking firmly to camera as raindrops fall.",
        allow_text=False,
        suppress_lip_flapping=True,
    )
    assert "speaking" not in clean_motion.lower()
    assert "closed mouth" in clean_motion.lower()

    llm = ScriptedLLM(
        [
            (
                '{"scene_context": "Female detective in trench coat on rainy street at night.", '
                '"positive_prompt": "Wide shot of a young female detective in a dark trench coat standing on wet cobblestones under a streetlamp at night in light rain, no text overlay.", '
                '"negative_prompt": "blurry", "edit_instruction": "", '
                '"assistant_reply": "Fotograma listo.", "reasoning": "ok"}'
            )
        ]
    )
    translator = PromptTranslator()
    plan = await translator.translate(
        client=llm,
        model_id="qwen3-vl:8b-instruct",
        user_prompt='Plano medio de una detective joven bajo la lluvia mirando a cámara diciendo "Hola". Sin texto en pantalla.',
        profile_id="realism",
        modality="image",
        image_engine="z_image_turbo",
        quality_preset="fast",
        param_overrides={
            "aspect_ratio": "16:9",
            "width": 1280,
            "height": 720,
            "for_video_keyframe": True,
            "for_talking_character": True,
        },
    )
    assert plan.params.width == 1280 and plan.params.height == 720
    low_pos = plan.positive_prompt.lower()
    assert "medium close-up" in low_pos
    assert "chest up" in low_pos
    assert "wide shot" not in low_pos
    assert "text overlay" not in low_pos
    assert "shallow depth-of-field" not in low_pos


def test_gfpgan_face_restorer_capability_and_stale_temp_cleanup(tmp_path: Path) -> None:
    import os
    import time

    from backend.audio_engine.lipsync_client import LocalLipSyncClient
    from backend.image_engine.video_utils import cleanup_stale_temp_entries

    models = tmp_path / "models"
    settings = Settings(
        _env_file=None,
        kronos_data_dir=tmp_path / "data",
        comfyui_models_root=models,
    )
    client = LocalLipSyncClient(settings)
    assert client.detect_capabilities()["face_restorer_ready"] is False

    gfp_path = models / "lipsync" / "gfpgan" / settings.lipsync_face_restorer
    gfp_path.parent.mkdir(parents=True, exist_ok=True)
    gfp_path.write_bytes(b"stub-gfpgan")
    assert client.detect_capabilities()["face_restorer_ready"] is True

    # Stale temp cleanup removes old managed dirs/files and keeps fresh/unmanaged entries
    temp_root = settings.temp_dir
    temp_root.mkdir(parents=True, exist_ok=True)
    old_comfy = temp_root / "comfy_51234"
    old_voices = temp_root / "abc123_voices"
    fresh_audio = temp_root / "audio_fresh123"
    keep_custom = temp_root / "user_notes.txt"
    for d in (old_comfy, old_voices, fresh_audio):
        d.mkdir()
        (d / "dummy.bin").write_bytes(b"x")
    keep_custom.write_text("keep", encoding="utf-8")

    old_ts = time.time() - 5 * 3600
    for target in (old_comfy, old_voices, keep_custom):
        os.utime(target, (old_ts, old_ts))

    removed = cleanup_stale_temp_entries(temp_root, max_age_hours=2.0)
    assert removed == 2
    assert not old_comfy.exists()
    assert not old_voices.exists()
    assert fresh_audio.exists()
    assert keep_custom.exists()


