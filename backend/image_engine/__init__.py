"""Image / media engine package exports."""

from backend.image_engine.base import (
    BaseMediaEngine,
    EngineHealthStatus,
    MediaEngineError,
    MediaExecutionResult,
    MediaGenerationCancelledError,
    PipelineProgressEvent,
    ProgressCallback,
)
from backend.image_engine.comfyui_client import ComfyUIClient
from backend.image_engine.mask_utils import (
    render_auto_mask_png,
    temporary_auto_mask,
    validate_auto_mask_boxes,
)
from backend.image_engine.upscale_client import (
    LocalVideoUpscalerClient,
    should_auto_upscale_video,
)
from backend.image_engine.video_post_edit import (
    SubtitleCue,
    VideoPostEditIntent,
    build_ass_document,
    build_subtitles_from_dialogue_timeline,
    build_subtitles_from_texts,
    burn_subtitles_into_video,
    detect_video_post_edit_intent,
    strip_audio_from_video,
    transcribe_video_subtitles_offline,
    wrap_subtitle_text,
)
from backend.image_engine.video_qc import (
    VideoQCMetrics,
    VideoVLMAudit,
    analyze_video_quality,
    audit_video_filmstrip_with_vlm,
    build_video_filmstrip,
    extract_sample_frames,
)
from backend.image_engine.video_utils import (
    apply_cinematic_video_finish,
    extract_clean_continuation_frame,
    extract_last_frame,
    find_ffmpeg_executable,
    match_image_color_to_reference,
    probe_video_metadata,
    stitch_video_clips,
    temporary_last_frame,
)
from backend.image_engine.workflow_builder import (
    FluxKontextWorkflowBuilder,
    WorkflowValidationError,
)

__all__ = [
    "BaseMediaEngine",
    "ComfyUIClient",
    "EngineHealthStatus",
    "FluxKontextWorkflowBuilder",
    "LocalVideoUpscalerClient",
    "MediaEngineError",
    "MediaExecutionResult",
    "MediaGenerationCancelledError",
    "PipelineProgressEvent",
    "ProgressCallback",
    "SubtitleCue",
    "VideoPostEditIntent",
    "VideoQCMetrics",
    "VideoVLMAudit",
    "WorkflowValidationError",
    "analyze_video_quality",
    "apply_cinematic_video_finish",
    "audit_video_filmstrip_with_vlm",
    "build_ass_document",
    "build_subtitles_from_dialogue_timeline",
    "build_subtitles_from_texts",
    "build_video_filmstrip",
    "burn_subtitles_into_video",
    "detect_video_post_edit_intent",
    "extract_clean_continuation_frame",
    "extract_last_frame",
    "extract_sample_frames",
    "find_ffmpeg_executable",
    "match_image_color_to_reference",
    "probe_video_metadata",
    "render_auto_mask_png",
    "should_auto_upscale_video",
    "stitch_video_clips",
    "strip_audio_from_video",
    "temporary_auto_mask",
    "temporary_last_frame",
    "transcribe_video_subtitles_offline",
    "validate_auto_mask_boxes",
    "wrap_subtitle_text",
]
