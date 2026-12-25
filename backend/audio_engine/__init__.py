"""Autonomous audio engine: multi-voice casting, Qwen3-TTS VoiceDesign, and -14 LUFS FFmpeg mixer."""

from backend.audio_engine.audio_director import (
    AudioIntent,
    AudioScript,
    DialogueLine,
    VoiceCharacter,
    detect_audio_intent,
    plan_audio_script,
    sanitize_music_prompt,
)
from backend.audio_engine.audio_mixer import (
    build_speech_track_wav,
    has_audio_stream,
    mix_audio_into_video,
    mix_music_under_existing_audio,
)
from backend.audio_engine.ditto_client import LocalDittoAvatarClient
from backend.audio_engine.lipsync_client import LocalLipSyncClient
from backend.audio_engine.music_client import LocalMusicClient
from backend.audio_engine.sfx_engine import build_editorial_sfx_track_wav
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine
from backend.audio_engine.voice_bank import ChatVoiceBank, VoiceProfile

__all__ = [
    "AudioIntent",
    "AudioScript",
    "ChatVoiceBank",
    "DialogueLine",
    "LocalDittoAvatarClient",
    "LocalLipSyncClient",
    "LocalMusicClient",
    "LocalTTSClient",
    "SynthesizedLine",
    "VoiceCharacter",
    "VoiceProfile",
    "build_editorial_sfx_track_wav",
    "build_speech_track_wav",
    "detect_audio_intent",
    "has_audio_stream",
    "mix_audio_into_video",
    "mix_music_under_existing_audio",
    "plan_audio_script",
    "sanitize_music_prompt",
]
