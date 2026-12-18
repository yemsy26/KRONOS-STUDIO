"""Isolated GPU MuseTalk 1.5 lip-sync worker (zero mmcv/mmpose, zero VRAM leak on exit).

Executed inside `C:\\EstudioCineIA_Runtime\\venv\\Scripts\\python.exe` by `LocalLipSyncClient`.
Drives lower-face / mouth motion on moving Wan 2.2 clips from multilingual Spanish speech using
MuseTalk 1.5 (`UNet2DConditionModel` + `sd-vae-ft-mse` + `openai/whisper-tiny`) in float16
(`~2.9 GB` peak VRAM), YOLO face tracking (`face_yolov8m.pt`) and InsightFace 106-point landmarks
(`2d106det.onnx`) with eye-line roll-upright alignment (handles tilted cinematic close-ups cleanly)
and tight surgical mouth+chin feathered blending.
"""

from __future__ import annotations

import json
import math
import shutil
import subprocess
import sys
import time
import traceback
from pathlib import Path
from typing import Any

import cv2
import librosa
import numpy as np
import onnxruntime as ort
import torch
from diffusers import AutoencoderKL, UNet2DConditionModel
from einops import rearrange
from torch import nn
from transformers import AutoFeatureExtractor, WhisperModel
from ultralytics import YOLO


class PositionalEncoding(nn.Module):
    """Exact sinusoidal positional encoding used by MuseTalk 1.5 audio cross-attention."""

    def __init__(self, d_model: int = 384, max_len: int = 5000) -> None:
        super().__init__()
        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        seq_len = x.size(1)
        return x + self.pe[:, :seq_len, :].to(device=x.device, dtype=x.dtype)


def _find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    for cand in (
        Path(r"C:\EstudioCineIA_Runtime\ffmpeg\bin\ffmpeg.exe"),
        Path(r"C:\ffmpeg\bin\ffmpeg.exe"),
    ):
        if cand.exists():
            return str(cand)
    raise RuntimeError("ffmpeg executable not found in PATH.")


def _min_lipsync_face_px(frame_w: int, frame_h: int) -> float:
    """Minimum face bounding-box dimension (px) required for faithful 256x256 MuseTalk synthesis."""
    return max(72.0, min(float(frame_w), float(frame_h)) * 0.135)


def _box_iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0.0, ix2 - ix1), max(0.0, iy2 - iy1)
    inter = iw * ih
    if inter <= 0.0:
        return 0.0
    area_a = max(1.0, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1.0, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / max(1.0, area_a + area_b - inter)


def _detect_106_landmarks(
    sess: ort.InferenceSession,
    frame_bgr: np.ndarray,
    yolo_box: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Run InsightFace 2d106det.onnx on a YOLO face crop and map 106 (x, y) points back to frame."""
    x1, y1, x2, y2 = yolo_box
    bw, bh = x2 - x1, y2 - y1
    if bw < 20.0 or bh < 20.0:
        return None
    cx, cy = (x1 + x2) * 0.5, (y1 + y2) * 0.5
    scale = 192.0 / (max(bw, bh) * 1.5)
    mat = np.array(
        [[scale, 0.0, 96.0 - cx * scale], [0.0, scale, 96.0 - cy * scale]],
        dtype=np.float32,
    )
    crop = cv2.warpAffine(frame_bgr, mat, (192, 192), flags=cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    blob = cv2.dnn.blobFromImage(crop, 1.0, (192, 192), (0.0, 0.0, 0.0), swapRB=True)
    inp_name = sess.get_inputs()[0].name
    raw = sess.run(None, {inp_name: blob})[0][0].reshape(-1, 2)
    pts_crop = (raw + 1.0) * 96.0
    inv_mat = cv2.invertAffineTransform(mat)
    pts = np.hstack([pts_crop, np.ones((pts_crop.shape[0], 1), dtype=np.float32)]) @ inv_mat.T
    if not np.isfinite(pts).all():
        return None
    return pts.astype(np.float32)


def _estimate_eye_roll_deg(pts: np.ndarray | None) -> float:
    """Estimate in-plane head roll angle (degrees) from InsightFace 106-point eye clusters."""
    if pts is None or pts.shape[0] < 106:
        return 0.0
    e1 = pts[33:43].mean(axis=0)
    e2 = pts[87:97].mean(axis=0)
    if e1[0] > e2[0]:
        e1, e2 = e2, e1
    dx = float(e2[0] - e1[0])
    dy = float(e2[1] - e1[1])
    if dx < 6.0:
        return 0.0
    ang = math.degrees(math.atan2(dy, dx))
    return ang if abs(ang) <= 48.0 else 0.0


def _transform_points(pts: np.ndarray, mat_2x3: np.ndarray) -> np.ndarray:
    ones = np.ones((pts.shape[0], 1), dtype=np.float32)
    return (np.hstack([pts.astype(np.float32), ones]) @ mat_2x3.T).astype(np.float32)


def _compute_upright_square_pose(
    pts: np.ndarray | None,
    yolo_box: tuple[float, float, float, float],
    angle_deg: float,
) -> tuple[float, float, float, float]:
    """Compute a 1:1 ISOTROPIC upright square crop `(cx, cy, box_size, angle_deg)` for MuseTalk 1.5.

    Using a strictly square (`sx == sy`) crop eliminates vertical stretching/deformation on narrow or
    open-mouth faces, while centering vertically on `pts[74]` keeps `half_mask` aligned cleanly at
    mid-nose (`y = 128`).
    """
    yx1, yy1, yx2, yy2 = yolo_box
    yw, yh = max(1.0, yx2 - yx1), max(1.0, yy2 - yy1)
    if pts is not None and pts.shape[0] >= 106:
        pivot = (float(pts[74, 0]), float(pts[74, 1]))
        m_rot = cv2.getRotationMatrix2D(pivot, angle_deg, 1.0)
        pts_r = _transform_points(pts, m_rot)
        jaw = pts_r[0:33]
        nose_mid_y = float(pts_r[74, 1])
        chin_y = float(np.max(jaw[:, 1]))
        lx1 = float(np.min(jaw[:, 0]))
        lx2 = float(np.max(jaw[:, 0]))
        jaw_w = lx2 - lx1
        # Stabilize half_dist against live jaw-drop by anchoring minimum/maximum proportion to inter-eye/jaw width
        eye_dist = float(np.linalg.norm(pts_r[87:97].mean(axis=0) - pts_r[33:43].mean(axis=0)))
        raw_half = chin_y - nose_mid_y
        # Cap wild jaw-drop expansion so the square scale stays steady as the mouth opens/closes
        max_half = max(raw_half, jaw_w * 0.68) if jaw_w > 12.0 else raw_half
        half_dist = min(raw_half, max(jaw_w * 0.64, eye_dist * 1.45)) if eye_dist > 8.0 else max_half
        half_dist = max(half_dist, raw_half * 0.86)
        if half_dist >= max(10.0, yh * 0.22) and jaw_w >= max(16.0, yw * 0.40):
            extra_margin = max(4.0, min(14.0, half_dist * 0.12))
            box_size = max(jaw_w * 1.12, half_dist * 2.0 + extra_margin)
            # Center horizontally on jawline center, vertically on nose bridge + tiny downward bias for chin margin
            rcx = (lx1 + lx2) * 0.5
            rcy = nose_mid_y + extra_margin * 0.35
            inv_rot = cv2.invertAffineTransform(m_rot)
            world_c = _transform_points(np.array([[rcx, rcy]], dtype=np.float32), inv_rot)[0]
            return (float(world_c[0]), float(world_c[1]), float(box_size), float(angle_deg))

    box_size = max(yw * 1.08, yh * 1.06)
    return ((yx1 + yx2) * 0.5, (yy1 + yy2) * 0.5 + yh * 0.04, float(box_size), 0.0)


def _smooth_square_poses(values: list[np.ndarray | None]) -> list[np.ndarray | None]:
    """Interpolate 1-2 frame gaps; smooth `box_size` & `angle_deg` heavily while keeping `(cx, cy)` zero-lag."""
    n = len(values)
    filled: list[np.ndarray | None] = [v.copy() if v is not None else None for v in values]
    i = 0
    while i < n:
        if filled[i] is None:
            j = i
            while j < n and filled[j] is None:
                j += 1
            gap = j - i
            if 0 < gap <= 2 and i > 0 and j < n and filled[i - 1] is not None and filled[j] is not None:
                v0, v1 = filled[i - 1], filled[j]
                assert v0 is not None and v1 is not None
                for k in range(gap):
                    t = (k + 1) / float(gap + 1)
                    filled[i + k] = v0 * (1.0 - t) + v1 * t
            i = j
        else:
            i += 1

    # Smooth scale & roll angle across 7 frames so crop size never pumps as mouth opens/closes;
    # keep (cx, cy) tightly locked (0.72 current + 0.14 neighbors) so lips NEVER lag or slide during head motion!
    w_scale = (0.08, 0.12, 0.18, 0.24, 0.18, 0.12, 0.08)
    w_pos = (0.14, 0.72, 0.14)
    smoothed: list[np.ndarray | None] = [None] * n
    for idx in range(n):
        cur = filled[idx]
        if cur is None:
            continue
        pos_acc = np.zeros(2, dtype=np.float64)
        pos_w = 0.0
        for offset, w in zip((-1, 0, 1), w_pos):
            nb = idx + offset
            if 0 <= nb < n and filled[nb] is not None:
                pos_acc += filled[nb][:2].astype(np.float64) * w  # type: ignore[index]
                pos_w += w
        sa_acc = np.zeros(2, dtype=np.float64)
        sa_w = 0.0
        for offset, w in zip((-3, -2, -1, 0, 1, 2, 3), w_scale):
            nb = idx + offset
            if 0 <= nb < n and filled[nb] is not None:
                sa_acc += filled[nb][2:4].astype(np.float64) * w  # type: ignore[index]
                sa_w += w
        out_vec = np.array(
            [
                pos_acc[0] / max(1e-6, pos_w),
                pos_acc[1] / max(1e-6, pos_w),
                sa_acc[0] / max(1e-6, sa_w),
                sa_acc[1] / max(1e-6, sa_w),
            ],
            dtype=np.float32,
        )
        smoothed[idx] = out_vec
    return smoothed


def _compose_isotropic_256_matrix(
    cx: float,
    cy: float,
    box_size: float,
    angle_deg: float,
) -> np.ndarray:
    """Single 2x3 isotropic (sx == sy) similarity matrix mapping frame -> upright 256x256 MuseTalk crop."""
    scale = 256.0 / max(24.0, float(box_size))
    mat = cv2.getRotationMatrix2D((cx, cy), angle_deg, scale)
    mat[0, 2] += 128.0 - cx
    mat[1, 2] += 128.0 - cy
    return mat.astype(np.float32)


def _build_feathered_mouth_mask_256(pts_256: np.ndarray | None) -> np.ndarray:
    """Build a tight surgical [0, 1] mouth + central-chin mask in upright 256x256 MuseTalk space.

    Keeps cheeks, nose tip, nostrils, eyes, hair, and jawline edges 100% original sharp Wan 2.2 pixels.
    """
    mask = np.zeros((256, 256), dtype=np.uint8)
    used_poly = False
    if pts_256 is not None and pts_256.shape[0] >= 106:
        jaw = pts_256[0:33]
        mouth = pts_256[52:72]
        nose_tip_y = float(pts_256[86, 1])
        nose_base_y = float(pts_256[80, 1])
        y_cut = max(130, min(175, round(max(nose_tip_y + 3.0, nose_base_y))))

        mx_min, mx_max = float(np.min(mouth[:, 0])), float(np.max(mouth[:, 0]))
        my_min, my_max = float(np.min(mouth[:, 1])), float(np.max(mouth[:, 1]))
        mw = max(24.0, mx_max - mx_min)
        mh = max(10.0, my_max - my_min)
        mcx = (mx_min + mx_max) * 0.5
        chin_y = float(np.max(jaw[:, 1]))

        x_reach = max(mw * 0.78, 58.0)
        lower_chin = jaw[(jaw[:, 1] >= my_min - mh * 0.2) & (np.abs(jaw[:, 0] - mcx) <= x_reach)]
        mouth_pad = np.array(
            [
                [mx_min - mw * 0.30, max(float(y_cut), my_min - mh * 0.42)],
                [mx_max + mw * 0.30, max(float(y_cut), my_min - mh * 0.42)],
                [mx_min - mw * 0.34, my_max + mh * 0.42],
                [mx_max + mw * 0.34, my_max + mh * 0.42],
                [mcx, min(248.0, chin_y + 8.0)],
            ],
            dtype=np.float32,
        )
        poly_pts = (
            np.vstack([mouth, mouth_pad, lower_chin])
            if lower_chin.shape[0] >= 2
            else np.vstack([mouth, mouth_pad])
        )
        poly_local = np.column_stack(
            [
                np.clip(poly_pts[:, 0], 6.0, 249.0),
                np.clip(poly_pts[:, 1], float(y_cut), 249.0),
            ]
        ).astype(np.int32)
        hull = cv2.convexHull(poly_local)
        if hull is not None and len(hull) >= 3:
            cv2.fillConvexPoly(mask, hull, 255)
            mask[:y_cut, :] = 0
            used_poly = True

    if not used_poly:
        cv2.ellipse(mask, (128, 196), (68, 44), 0, 0, 360, 255, -1)
        mask[:134, :] = 0

    blurred = cv2.GaussianBlur(mask, (19, 19), 0)
    blurred[:6, :] = 0
    blurred[-6:, :] = 0
    blurred[:, :6] = 0
    blurred[:, -6:] = 0
    return (blurred.astype(np.float32) / 255.0)


def _match_and_sharpen_256(orig_256: np.ndarray, recon_256: np.ndarray, face_scale_px: float) -> np.ndarray:
    """Cancel VAE tint/contrast drift and restore close-up luminance crispness in 256x256 space."""
    orig_ref = orig_256[:112, :, :].astype(np.float32)
    recon_ref = recon_256[:112, :, :].astype(np.float32)
    orig_mean = orig_ref.mean(axis=(0, 1))
    recon_mean = recon_ref.mean(axis=(0, 1))
    orig_std = np.maximum(orig_ref.std(axis=(0, 1)), 4.0)
    recon_std = np.maximum(recon_ref.std(axis=(0, 1)), 4.0)
    gain = np.clip(orig_std / recon_std, 0.90, 1.12)
    delta = np.clip(orig_mean - recon_mean, -14.0, 14.0)

    rc = recon_256.astype(np.float32)
    corrected = np.clip(
        (rc - recon_mean[None, None, :]) * gain[None, None, :] + recon_mean[None, None, :] + delta[None, None, :],
        0.0,
        255.0,
    ).astype(np.uint8)

    # Restore micro-sharpness on lips/teeth (Y luminance only so neon/skin hues stay faithful)
    upscale_factor = max(0.0, min(1.0, (face_scale_px - 170.0) / 180.0))
    sharp_amount = 0.40 + 0.50 * upscale_factor
    ycrcb = cv2.cvtColor(corrected, cv2.COLOR_BGR2YCrCb)
    y_ch = ycrcb[:, :, 0].astype(np.float32)
    y_blur = cv2.GaussianBlur(y_ch, (0, 0), sigmaX=1.15)
    ycrcb[:, :, 0] = np.clip(y_ch + sharp_amount * (y_ch - y_blur), 0.0, 255.0).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2BGR)


def _compute_speech_alpha(
    wav_16k: np.ndarray,
    num_frames: int,
    fps: float,
    active_intervals: list[list[float]] | None,
) -> np.ndarray:
    """Compute per-frame smooth [0, 1] speaking envelope so silence keeps crisp original frames."""
    sr = 16000
    rms_per_frame = np.zeros(num_frames, dtype=np.float32)
    win_samples = max(160, round(sr / max(8.0, fps)))
    for i in range(num_frames):
        center = round((i + 0.5) * sr / max(8.0, fps))
        lo = max(0, center - win_samples // 2)
        hi = min(len(wav_16k), center + win_samples // 2)
        if hi > lo:
            seg = wav_16k[lo:hi]
            rms_per_frame[i] = float(np.sqrt(np.mean(seg * seg)))

    active = rms_per_frame > 0.0035
    if active_intervals:
        interval_mask = np.zeros(num_frames, dtype=bool)
        for pair in active_intervals:
            if len(pair) != 2:
                continue
            t0, t1 = float(pair[0]), float(pair[1])
            i0 = max(0, math.floor((t0 - 0.12) * fps))
            i1 = min(num_frames, math.ceil((t1 + 0.14) * fps))
            if i1 > i0:
                interval_mask[i0:i1] = True
        active = active & interval_mask if interval_mask.any() else active

    pad_frames = max(2, min(6, round(fps * 0.12)))
    dilated = active.astype(np.float32)
    if dilated.any():
        kernel = np.ones(pad_frames * 2 + 1, dtype=np.float32)
        dilated = (np.convolve(dilated, kernel, mode="same") > 0).astype(np.float32)
        ramp_w = max(3, min(7, round(fps * 0.10) | 1))
        ramp_k = np.hanning(ramp_w + 2)[1:-1].astype(np.float32)
        ramp_k /= max(1e-6, float(ramp_k.sum()))
        alpha = np.convolve(dilated, ramp_k, mode="same")
        alpha = np.clip(alpha * 1.15, 0.0, 1.0)
        return alpha.astype(np.float32)
    return np.zeros(num_frames, dtype=np.float32)


def _extract_whisper_chunks(
    wav_16k: np.ndarray,
    whisper_dir: Path,
    num_frames: int,
    fps: float,
    device: torch.device,
    weight_dtype: torch.dtype,
) -> torch.Tensor:
    """Official MuseTalk 1.5 Whisper-tiny audio encoder feature extraction aligned to exact video frames."""
    feature_extractor = AutoFeatureExtractor.from_pretrained(str(whisper_dir))
    whisper = WhisperModel.from_pretrained(str(whisper_dir))
    whisper = whisper.to(device=device, dtype=weight_dtype).eval()
    whisper.requires_grad_(False)

    sr = 16000
    seg_len = 30 * sr
    min_samples = max(len(wav_16k), math.ceil((num_frames / max(1.0, fps)) * sr) + sr)
    if len(wav_16k) < min_samples:
        wav_padded = np.pad(wav_16k, (0, min_samples - len(wav_16k)), mode="constant")
    else:
        wav_padded = wav_16k

    segments = [wav_padded[i : i + seg_len] for i in range(0, len(wav_padded), seg_len)]
    whisper_feats: list[torch.Tensor] = []
    with torch.no_grad():
        for seg in segments:
            inp = feature_extractor(seg, return_tensors="pt", sampling_rate=sr).input_features
            inp = inp.to(device=device, dtype=weight_dtype)
            hs = whisper.encoder(inp, output_hidden_states=True).hidden_states
            whisper_feats.append(torch.stack(hs, dim=2))

    del whisper
    if device.type == "cuda":
        torch.cuda.empty_cache()

    whisper_feature = torch.cat(whisper_feats, dim=1)
    audio_fps = 50.0
    whisper_idx_multiplier = audio_fps / max(1.0, float(fps))
    actual_length = max(1, math.floor((len(wav_padded) / sr) * audio_fps))
    whisper_feature = whisper_feature[:, :actual_length, ...]

    pad_left = 2
    pad_right = 2
    feat_len_per_frame = 2 * (pad_left + pad_right + 1)  # 10
    padding_nums = max(2, math.ceil(whisper_idx_multiplier))
    whisper_feature = torch.cat(
        [
            torch.zeros(
                (1, padding_nums * pad_left, whisper_feature.shape[2], whisper_feature.shape[3]),
                device=whisper_feature.device,
                dtype=whisper_feature.dtype,
            ),
            whisper_feature,
            torch.zeros(
                (1, padding_nums * 4 * pad_right + feat_len_per_frame, whisper_feature.shape[2], whisper_feature.shape[3]),
                device=whisper_feature.device,
                dtype=whisper_feature.dtype,
            ),
        ],
        dim=1,
    )

    chunks: list[torch.Tensor] = []
    max_start = max(0, whisper_feature.shape[1] - feat_len_per_frame)
    for frame_idx in range(num_frames):
        audio_idx = min(max_start, math.floor(frame_idx * whisper_idx_multiplier))
        clip = whisper_feature[:, audio_idx : audio_idx + feat_len_per_frame]
        chunks.append(clip)

    audio_prompts = torch.cat(chunks, dim=0)  # [T, 10, 5, 384]
    return rearrange(audio_prompts, "b c h w -> b (c h) w")  # [T, 50, 384]


def run_job(job_path: Path, result_path: Path) -> None:
    t0 = time.perf_counter()
    job: dict[str, Any] = json.loads(job_path.read_text(encoding="utf-8"))
    video_path = Path(job["video_path"])
    speech_wav = Path(job["speech_wav_path"])
    output_path = Path(job["output_path"])
    musetalk_dir = Path(job["musetalk_dir"])
    face_yolo_path = Path(job["face_yolo_path"])
    landmark_onnx_path = Path(job["landmark_onnx_path"]) if job.get("landmark_onnx_path") else None
    active_intervals = job.get("active_intervals")
    batch_size = max(1, min(16, int(job.get("batch_size", 8))))

    if not video_path.exists():
        raise FileNotFoundError(f"Video not found: {video_path}")
    if not speech_wav.exists():
        raise FileNotFoundError(f"Speech WAV not found: {speech_wav}")

    # 1. Read video frames & FPS
    cap = cv2.VideoCapture(str(video_path))
    fps = float(cap.get(cv2.CAP_PROP_FPS) or 24.0)
    if not math.isfinite(fps) or fps <= 1.0:
        fps = 24.0
    frames: list[np.ndarray] = []
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        frames.append(frame)
    cap.release()
    num_frames = len(frames)
    if num_frames == 0:
        raise RuntimeError("Input video contains 0 frames.")
    frame_h, frame_w = frames[0].shape[:2]

    # 2. Load speech audio & compute active speaking alpha envelope
    wav_16k, _ = librosa.load(str(speech_wav), sr=16000, mono=True)
    speech_alpha = _compute_speech_alpha(wav_16k, num_frames, fps, active_intervals)
    if float(speech_alpha.max()) < 0.02:
        result_path.write_text(
            json.dumps(
                {
                    "ok": True,
                    "synced": False,
                    "reason": "silent_speech_track",
                    "frames_total": num_frames,
                    "frames_synced": 0,
                    "faces_detected": 0,
                }
            ),
            encoding="utf-8",
        )
        return

    # 3. Track primary foreground face via YOLO + 106-point ONNX landmarks + eye-line roll alignment
    yolo = YOLO(str(face_yolo_path))
    lm_sess: ort.InferenceSession | None = None
    if landmark_onnx_path is not None and landmark_onnx_path.exists():
        lm_sess = ort.InferenceSession(str(landmark_onnx_path), providers=["CPUExecutionProvider"])

    # Isotropic square pose vector per frame: [cx, cy, box_size, angle_deg]
    raw_poses: list[np.ndarray | None] = []
    landmarks_list: list[np.ndarray | None] = []
    prev_yolo_box: tuple[float, float, float, float] | None = None
    faces_detected = 0
    tiny_faces_skipped = 0
    min_face_px = _min_lipsync_face_px(frame_w, frame_h)

    for idx, frame in enumerate(frames):
        if speech_alpha[idx] < 0.02:
            raw_poses.append(None)
            landmarks_list.append(None)
            continue

        det = yolo(frame, conf=0.35, verbose=False)[0]
        chosen_box: tuple[float, float, float, float] | None = None
        if det.boxes is not None and len(det.boxes) > 0:
            xyxy = det.boxes.xyxy.cpu().numpy()
            confs = det.boxes.conf.cpu().numpy()
            best_score = -1.0
            for b, c in zip(xyxy, confs):
                bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                if min(bw, bh) < min_face_px:
                    if min(bw, bh) >= 24.0:
                        tiny_faces_skipped += 1
                    continue
                cand = (float(b[0]), float(b[1]), float(b[2]), float(b[3]))
                area_norm = (bw * bh) / float(frame_w * frame_h)
                score = float(c) * (0.4 + 3.0 * area_norm)
                if prev_yolo_box is not None:
                    score += 1.2 * _box_iou(prev_yolo_box, cand)
                if score > best_score:
                    best_score = score
                    chosen_box = cand

        if chosen_box is None:
            raw_poses.append(None)
            landmarks_list.append(None)
            continue

        prev_yolo_box = chosen_box
        faces_detected += 1
        pts = _detect_106_landmarks(lm_sess, frame, chosen_box) if lm_sess is not None else None
        angle_deg = _estimate_eye_roll_deg(pts)
        cx, cy, box_size, clean_ang = _compute_upright_square_pose(pts, chosen_box, angle_deg)
        raw_poses.append(np.array([cx, cy, box_size, clean_ang], dtype=np.float32))
        landmarks_list.append(pts)

    del yolo
    del lm_sess
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if faces_detected < 2:
        skip_reason = (
            "face_too_small_for_lipsync" if tiny_faces_skipped >= 2 else "no_face_detected"
        )
        result_path.write_text(
            json.dumps(
                {
                    "ok": True,
                    "synced": False,
                    "reason": skip_reason,
                    "frames_total": num_frames,
                    "frames_synced": 0,
                    "faces_detected": faces_detected,
                    "tiny_faces_skipped": tiny_faces_skipped,
                }
            ),
            encoding="utf-8",
        )
        return

    smooth_poses = _smooth_square_poses(raw_poses)
    active_indices = [
        i for i in range(num_frames) if smooth_poses[i] is not None and speech_alpha[i] >= 0.02
    ]
    if not active_indices:
        result_path.write_text(
            json.dumps(
                {
                    "ok": True,
                    "synced": False,
                    "reason": "no_active_face_frames",
                    "frames_total": num_frames,
                    "frames_synced": 0,
                    "faces_detected": faces_detected,
                }
            ),
            encoding="utf-8",
        )
        return

    # 4. Run Whisper-tiny + MuseTalk 1.5 fp16 UNet & VAE on GPU
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    weight_dtype = torch.float16 if device.type == "cuda" else torch.float32
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    whisper_dir = musetalk_dir / "whisper-tiny"
    vae_dir = musetalk_dir / "sd-vae-ft-mse"
    unet_cfg_path = musetalk_dir / "musetalkV15" / "musetalk.json"
    unet_weights_path = musetalk_dir / "musetalkV15" / "unet.pth"

    whisper_chunks = _extract_whisper_chunks(
        wav_16k=wav_16k,
        whisper_dir=whisper_dir,
        num_frames=num_frames,
        fps=fps,
        device=device,
        weight_dtype=weight_dtype,
    )

    vae = AutoencoderKL.from_pretrained(str(vae_dir))
    vae = vae.to(device=device, dtype=weight_dtype).eval()
    scaling_factor = float(vae.config.scaling_factor)

    unet_cfg = json.loads(unet_cfg_path.read_text(encoding="utf-8"))
    unet = UNet2DConditionModel(**unet_cfg)
    try:
        state_dict = torch.load(str(unet_weights_path), map_location="cpu", weights_only=True)
    except Exception:  # noqa: BLE001
        state_dict = torch.load(str(unet_weights_path), map_location="cpu", weights_only=False)
    unet.load_state_dict(state_dict)
    del state_dict
    unet = unet.to(device=device, dtype=weight_dtype).eval()

    pe = PositionalEncoding(d_model=384).to(device=device, dtype=weight_dtype).eval()
    timesteps = torch.tensor([0], device=device)

    half_mask = torch.zeros((1, 1, 256, 256), device=device, dtype=torch.float32)
    half_mask[:, :, :128, :] = 1.0

    # Batched upright encode -> single-step UNet -> decode -> inverse-warp back to tilted original frame
    out_frames = list(frames)
    with torch.no_grad():
        for b_start in range(0, len(active_indices), batch_size):
            batch_ids = active_indices[b_start : b_start + batch_size]
            crops_rgb: list[np.ndarray] = []
            orig_256_list: list[np.ndarray] = []
            affine_mats: list[np.ndarray] = []
            face_scales: list[float] = []

            for fi in batch_ids:
                pose = smooth_poses[fi]
                assert pose is not None
                cx, cy, box_size, angle = float(pose[0]), float(pose[1]), float(pose[2]), float(pose[3])
                mat = _compose_isotropic_256_matrix(cx, cy, box_size, angle)
                crop_bgr = cv2.warpAffine(
                    frames[fi],
                    mat,
                    (256, 256),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                affine_mats.append(mat)
                orig_256_list.append(crop_bgr)
                face_scales.append(box_size)
                crops_rgb.append(cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB))

            arr = np.stack(crops_rgb, axis=0).astype(np.float32) / 255.0
            ref_t = torch.from_numpy(arr).permute(0, 3, 1, 2).to(device=device)
            masked_t = ref_t * half_mask
            ref_norm = ((ref_t - 0.5) / 0.5).to(dtype=weight_dtype)
            masked_norm = ((masked_t - 0.5) / 0.5).to(dtype=weight_dtype)

            masked_lat = vae.encode(masked_norm).latent_dist.mean * scaling_factor
            ref_lat = vae.encode(ref_norm).latent_dist.mean * scaling_factor
            latent_in = torch.cat([masked_lat, ref_lat], dim=1)

            w_batch = whisper_chunks[batch_ids].to(device=device, dtype=weight_dtype)
            audio_cond = pe(w_batch)
            pred_lat = unet(latent_in, timesteps, encoder_hidden_states=audio_cond).sample
            recon = vae.decode(pred_lat / scaling_factor).sample
            recon = (recon / 2.0 + 0.5).clamp(0.0, 1.0)
            recon_np = (recon.detach().cpu().permute(0, 2, 3, 1).float().numpy() * 255.0).round().astype(np.uint8)
            recon_bgr_batch = recon_np[..., ::-1]

            for local_i, fi in enumerate(batch_ids):
                mat = affine_mats[local_i]
                orig_256 = orig_256_list[local_i]
                gen_256 = _match_and_sharpen_256(orig_256, recon_bgr_batch[local_i], face_scales[local_i])
                pts_256 = _transform_points(landmarks_list[fi], mat) if landmarks_list[fi] is not None else None
                mask_256 = _build_feathered_mouth_mask_256(pts_256) * float(speech_alpha[fi])

                # Compute exact local ROI in original frame so inverse warp only touches the mouth area
                inv_mat = cv2.invertAffineTransform(mat)
                corners = np.array([[0, 0, 1], [256, 0, 1], [256, 256, 1], [0, 256, 1]], dtype=np.float32) @ inv_mat.T
                rx1 = max(0, math.floor(float(np.min(corners[:, 0]))) - 2)
                ry1 = max(0, math.floor(float(np.min(corners[:, 1]))) - 2)
                rx2 = min(frame_w, math.ceil(float(np.max(corners[:, 0]))) + 2)
                ry2 = min(frame_h, math.ceil(float(np.max(corners[:, 1]))) + 2)
                rw, rh = rx2 - rx1, ry2 - ry1
                if rw < 8 or rh < 8:
                    continue

                inv_roi = inv_mat.copy()
                inv_roi[0, 2] -= float(rx1)
                inv_roi[1, 2] -= float(ry1)

                warped_gen = cv2.warpAffine(
                    gen_256,
                    inv_roi,
                    (rw, rh),
                    flags=cv2.INTER_CUBIC,
                    borderMode=cv2.BORDER_REPLICATE,
                )
                warped_mask = cv2.warpAffine(
                    mask_256,
                    inv_roi,
                    (rw, rh),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_CONSTANT,
                    borderValue=0.0,
                )[..., None]

                orig_roi = frames[fi][ry1:ry2, rx1:rx2]
                blended = (
                    orig_roi.astype(np.float32) * (1.0 - warped_mask)
                    + warped_gen.astype(np.float32) * warped_mask
                ).round().astype(np.uint8)

                composed = frames[fi].copy()
                composed[ry1:ry2, rx1:rx2] = blended
                out_frames[fi] = composed

    vram_peak_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 * 1024))
        if device.type == "cuda"
        else 0
    )
    del unet, vae, pe, whisper_chunks
    if device.type == "cuda":
        torch.cuda.empty_cache()

    # 5. Stream composed BGR frames directly into FFmpeg H.264 MP4 (zero PNG temp disk I/O)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_exe = _find_ffmpeg()
    cmd = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-vcodec",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{frame_w}x{frame_h}",
        "-r",
        f"{fps:.4f}",
        "-i",
        "-",
        "-c:v",
        "libx264",
        "-crf",
        "17",
        "-preset",
        "medium",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(output_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    try:
        for fr in out_frames:
            proc.stdin.write(fr.tobytes())
        proc.stdin.close()
    except BrokenPipeError:
        pass
    _, err_bytes = proc.communicate(timeout=120)
    if proc.returncode != 0 or not output_path.exists() or output_path.stat().st_size < 1024:
        err_msg = err_bytes.decode("utf-8", errors="ignore").strip()[-400:]
        raise RuntimeError(f"FFmpeg encode failed (rc={proc.returncode}): {err_msg}")

    result_path.write_text(
        json.dumps(
            {
                "ok": True,
                "synced": True,
                "engine": "musetalk_v15",
                "output_path": str(output_path),
                "frames_total": num_frames,
                "frames_synced": len(active_indices),
                "faces_detected": faces_detected,
                "fps": round(fps, 3),
                "vram_peak_mb": vram_peak_mb,
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        ),
        encoding="utf-8",
    )


def main() -> None:
    if len(sys.argv) != 3:
        print("Usage: lipsync_worker.py <job.json> <result.json>", file=sys.stderr)
        sys.exit(2)
    job_p = Path(sys.argv[1])
    res_p = Path(sys.argv[2])
    try:
        run_job(job_p, res_p)
    except Exception as exc:  # noqa: BLE001
        res_p.write_text(
            json.dumps({"ok": False, "error": str(exc), "traceback": traceback.format_exc()[-1500:]}),
            encoding="utf-8",
        )
        print(f"LIPSYNC WORKER ERROR: {exc}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
