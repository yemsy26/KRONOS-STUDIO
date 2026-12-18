"""Autonomous audio engine: multi-voice casting, Qwen3-TTS VoiceDesign, and -14 LUFS FFmpeg mixer."""

from backend.audio_engine.audio_director import (
    AudioIntent,
    AudioScript,
    DialogueLine,
    VoiceCharacter,
    detect_audio_intent,
    plan_audio_script,
)
from backend.audio_engine.audio_mixer import has_audio_stream, mix_audio_into_video
from backend.audio_engine.tts_client import LocalTTSClient, SynthesizedLine

__all__ = [
    "AudioIntent",
    "AudioScript",
    "DialogueLine",
    "LocalTTSClient",
    "SynthesizedLine",
    "VoiceCharacter",
    "detect_audio_intent",
    "has_audio_stream",
    "mix_audio_into_video",
    "plan_audio_script",
]
