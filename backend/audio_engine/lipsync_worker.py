"""Isolated GPU MuseTalk 1.5 lip-sync worker (zero mmcv/mmpose, zero VRAM leak on exit).

Executed inside `C:\\EstudioCineIA_Runtime\\venv\\Scripts\\python.exe` by `LocalLipSyncClient`.
Drives lower-face / mouth motion on moving Wan 2.2 clips from multilingual Spanish speech using
MuseTalk 1.5 (`UNet2DConditionModel` + `sd-vae-ft-mse` + `openai/whisper-tiny`) in float16
(`~2.4 GB` VRAM), YOLO face tracking (`face_yolov8m.pt`) and InsightFace 106-point landmarks
(`2d106det.onnx`) for exact MuseTalk alignment and seamless feathered jaw blending.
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


def _musetalk_box_from_landmarks(
    pts: np.ndarray | None,
    yolo_box: tuple[float, float, float, float],
    frame_w: int,
    frame_h: int,
) -> tuple[tuple[int, int, int, int], float, float]:
    """Compute exact MuseTalk 1.5 crop box centered vertically at mid nose bridge (`pts[74]`).

    Returns `((x1, y1, x2, y2), nose_mid_y, nose_tip_y)`.
    """
    yx1, yy1, yx2, yy2 = yolo_box
    yw, yh = max(1.0, yx2 - yx1), max(1.0, yy2 - yy1)
    if pts is not None and pts.shape[0] >= 106:
        jaw = pts[0:33]
        nose_mid_y = float(pts[74, 1])
        nose_tip_y = float(pts[86, 1])
        chin_y = float(np.max(jaw[:, 1]))
        lx1 = float(np.min(jaw[:, 0]))
        lx2 = float(np.max(jaw[:, 0]))
        half_dist = chin_y - nose_mid_y
        # Sanity check landmarks against YOLO box so wild outliers fall back cleanly
        if (
            half_dist >= max(10.0, yh * 0.22)
            and (lx2 - lx1) >= max(16.0, yw * 0.45)
            and lx1 >= yx1 - yw * 0.35
            and lx2 <= yx2 + yw * 0.35
            and chin_y <= yy2 + yh * 0.35
        ):
            extra_margin = max(6.0, min(16.0, half_dist * 0.16))
            x1 = max(0, round(lx1))
            x2 = min(frame_w, round(lx2))
            y1 = max(0, round(nose_mid_y - half_dist))
            y2 = min(frame_h, round(chin_y + extra_margin))
            if x2 - x1 >= 24 and y2 - y1 >= 24:
                return (x1, y1, x2, y2), nose_mid_y, nose_tip_y

    # Fallback aligned to YOLO face box
    nose_mid_y = yy1 + yh * 0.54
    nose_tip_y = yy1 + yh * 0.62
    extra_margin = max(6.0, min(16.0, yh * 0.08))
    x1 = max(0, round(yx1))
    x2 = min(frame_w, round(yx2))
    y1 = max(0, round(yy1))
    y2 = min(frame_h, round(yy2 + extra_margin))
    return (x1, y1, x2, y2), nose_mid_y, nose_tip_y


def _smooth_boxes(
    boxes: list[tuple[int, int, int, int] | None],
    frame_w: int,
    frame_h: int,
) -> list[tuple[int, int, int, int] | None]:
    """Smooth contiguous face bounding boxes temporally with a 5-frame triangular kernel."""
    n = len(boxes)
    out: list[tuple[int, int, int, int] | None] = list(boxes)
    # Fill tiny 1-2 frame detection gaps via linear interpolation
    i = 0
    while i < n:
        if out[i] is None:
            j = i
            while j < n and out[j] is None:
                j += 1
            gap = j - i
            if 0 < gap <= 2 and i > 0 and j < n and out[i - 1] is not None and out[j] is not None:
                b0 = out[i - 1]
                b1 = out[j]
                assert b0 is not None and b1 is not None
                for k in range(gap):
                    t = (k + 1) / float(gap + 1)
                    out[i + k] = tuple(round(b0[c] * (1.0 - t) + b1[c] * t) for c in range(4))  # type: ignore[assignment]
            i = j
        else:
            i += 1

    weights = (0.12, 0.22, 0.32, 0.22, 0.12)
    smoothed: list[tuple[int, int, int, int] | None] = [None] * n
    for idx in range(n):
        if out[idx] is None:
            continue
        acc = np.zeros(4, dtype=np.float64)
        w_sum = 0.0
        for offset, w in zip((-2, -1, 0, 1, 2), weights):
            nb = idx + offset
            if 0 <= nb < n and out[nb] is not None:
                acc += np.array(out[nb], dtype=np.float64) * w
                w_sum += w
        vals = acc / max(1e-6, w_sum)
        x1 = max(0, min(frame_w - 24, round(vals[0])))
        y1 = max(0, min(frame_h - 24, round(vals[1])))
        x2 = max(x1 + 24, min(frame_w, round(vals[2])))
        y2 = max(y1 + 24, min(frame_h, round(vals[3])))
        smoothed[idx] = (x1, y1, x2, y2)
    return smoothed


def _build_feathered_jaw_mask(
    box: tuple[int, int, int, int],
    pts: np.ndarray | None,
    nose_mid_y: float,
    nose_tip_y: float,
) -> np.ndarray:
    """Create a smooth [0, 1] lower-face blending mask inside `box` preserving nose tip, eyes & hair."""
    x1, y1, x2, y2 = box
    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
    mask = np.zeros((bh, bw), dtype=np.uint8)
    y_cut_abs = nose_tip_y - max(0.0, (nose_tip_y - nose_mid_y) * 0.20)
    y_cut = max(int(bh * 0.48), min(int(bh * 0.64), round(y_cut_abs - y1)))

    used_poly = False
    if pts is not None and pts.shape[0] >= 106:
        jaw = pts[0:33]
        mouth = pts[52:72]
        lower_jaw = jaw[jaw[:, 1] >= nose_mid_y - 2.0]
        if lower_jaw.shape[0] >= 6:
            cx = (x1 + x2) * 0.5
            # Slight horizontal cheek inset (6%) prevents bleeding into background/hair at jawline
            adj_jaw = lower_jaw.copy()
            adj_jaw[:, 0] = cx + (adj_jaw[:, 0] - cx) * 0.94
            chin_pad = max(3.0, bh * 0.05)
            chin_idx = int(np.argmax(adj_jaw[:, 1]))
            chin_extra = np.array([[adj_jaw[chin_idx, 0], min(float(y2 - 2), adj_jaw[chin_idx, 1] + chin_pad)]])
            poly_pts = np.vstack([adj_jaw, mouth, chin_extra])
            poly_local = np.column_stack(
                [
                    np.clip(poly_pts[:, 0] - x1, 2, bw - 3),
                    np.clip(poly_pts[:, 1] - y1, y_cut, bh - 3),
                ]
            ).astype(np.int32)
            hull = cv2.convexHull(poly_local)
            if hull is not None and len(hull) >= 3:
                cv2.fillConvexPoly(mask, hull, 255)
                mask[:y_cut, :] = 0
                used_poly = True

    if not used_poly:
        center = (bw // 2, int(bh * 0.75))
        axes = (max(4, int(bw * 0.39)), max(4, int(bh * 0.22)))
        cv2.ellipse(mask, center, axes, 0, 0, 360, 255, -1)
        mask[:y_cut, :] = 0

    k = max(7, round(min(bw, bh) * 0.11))
    if k % 2 == 0:
        k += 1
    blurred = cv2.GaussianBlur(mask, (k, k), 0)
    # Keep mask strictly zero at crop border (2 px safety rim) so no hard crop edge ever appears
    rim = max(2, min(4, bw // 30))
    blurred[:rim, :] = 0
    blurred[-rim:, :] = 0
    blurred[:, :rim] = 0
    blurred[:, -rim:] = 0
    return (blurred.astype(np.float32) / 255.0)[..., None]


def _color_match_face_crop(orig_crop: np.ndarray, recon_crop: np.ndarray) -> np.ndarray:
    """Cancel any subtle VAE brightness/tint offset using the unmasked upper-half reference pixels."""
    h = orig_crop.shape[0]
    ref_h = max(8, int(h * 0.44))
    orig_ref = orig_crop[:ref_h, :, :].astype(np.float32)
    recon_ref = recon_crop[:ref_h, :, :].astype(np.float32)
    delta = np.clip(orig_ref.mean(axis=(0, 1)) - recon_ref.mean(axis=(0, 1)), -12.0, 12.0)
    corrected = np.clip(recon_crop.astype(np.float32) + delta[None, None, :], 0.0, 255.0)
    return corrected.astype(np.uint8)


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
        # Keep active strictly inside on-camera intervals (with gentle tail padding)
        active = active & interval_mask if interval_mask.any() else active

    # Dilate active speech by ~3 frames (~0.1s) so brief consonant closures don't drop out
    pad_frames = max(2, min(6, round(fps * 0.12)))
    dilated = active.astype(np.float32)
    if dilated.any():
        kernel = np.ones(pad_frames * 2 + 1, dtype=np.float32)
        dilated = (np.convolve(dilated, kernel, mode="same") > 0).astype(np.float32)
        # Smooth ramp 0 -> 1 -> 0 over ~3 frames (~0.1s)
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
    # Ensure audio covers at least the full video duration (pad trailing zeros if shorter)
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

    # 3. Track primary foreground face via YOLO + 106-point ONNX landmarks
    yolo = YOLO(str(face_yolo_path))
    lm_sess: ort.InferenceSession | None = None
    if landmark_onnx_path is not None and landmark_onnx_path.exists():
        lm_sess = ort.InferenceSession(str(landmark_onnx_path), providers=["CPUExecutionProvider"])

    raw_boxes: list[tuple[int, int, int, int] | None] = []
    landmarks_list: list[np.ndarray | None] = []
    nose_coords: list[tuple[float, float]] = []
    prev_yolo_box: tuple[float, float, float, float] | None = None
    faces_detected = 0

    for idx, frame in enumerate(frames):
        # Skip heavy detection on strictly silent frames for speed
        if speech_alpha[idx] < 0.02:
            raw_boxes.append(None)
            landmarks_list.append(None)
            nose_coords.append((0.0, 0.0))
            continue

        det = yolo(frame, conf=0.35, verbose=False)[0]
        chosen_box: tuple[float, float, float, float] | None = None
        if det.boxes is not None and len(det.boxes) > 0:
            xyxy = det.boxes.xyxy.cpu().numpy()
            confs = det.boxes.conf.cpu().numpy()
            best_score = -1.0
            for b, c in zip(xyxy, confs):
                bw, bh = float(b[2] - b[0]), float(b[3] - b[1])
                if min(bw, bh) < 36.0:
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
            raw_boxes.append(None)
            landmarks_list.append(None)
            nose_coords.append((0.0, 0.0))
            continue

        prev_yolo_box = chosen_box
        faces_detected += 1
        pts = _detect_106_landmarks(lm_sess, frame, chosen_box) if lm_sess is not None else None
        mt_box, nose_mid_y, nose_tip_y = _musetalk_box_from_landmarks(pts, chosen_box, frame_w, frame_h)
        raw_boxes.append(mt_box)
        landmarks_list.append(pts)
        nose_coords.append((nose_mid_y, nose_tip_y))

    del yolo
    del lm_sess
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if faces_detected < 2:
        result_path.write_text(
            json.dumps(
                {
                    "ok": True,
                    "synced": False,
                    "reason": "no_face_detected",
                    "frames_total": num_frames,
                    "frames_synced": 0,
                    "faces_detected": faces_detected,
                }
            ),
            encoding="utf-8",
        )
        return

    smooth_boxes = _smooth_boxes(raw_boxes, frame_w, frame_h)
    active_indices = [
        i for i in range(num_frames) if smooth_boxes[i] is not None and speech_alpha[i] >= 0.02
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

    # Batched encode -> single-step UNet -> decode ONLY on active talking face frames
    out_frames = list(frames)
    with torch.no_grad():
        for b_start in range(0, len(active_indices), batch_size):
            batch_ids = active_indices[b_start : b_start + batch_size]
            crops_rgb: list[np.ndarray] = []
            for fi in batch_ids:
                box = smooth_boxes[fi]
                assert box is not None
                x1, y1, x2, y2 = box
                crop = cv2.resize(frames[fi][y1:y2, x1:x2], (256, 256), interpolation=cv2.INTER_LANCZOS4)
                crops_rgb.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))

            arr = np.stack(crops_rgb, axis=0).astype(np.float32) / 255.0  # [B, 256, 256, 3]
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
                box = smooth_boxes[fi]
                assert box is not None
                x1, y1, x2, y2 = box
                bw, bh = x2 - x1, y2 - y1
                orig_crop = frames[fi][y1:y2, x1:x2]
                gen_crop = cv2.resize(recon_bgr_batch[local_i], (bw, bh), interpolation=cv2.INTER_LANCZOS4)
                gen_crop = _color_match_face_crop(orig_crop, gen_crop)

                nose_mid_y, nose_tip_y = nose_coords[fi]
                if nose_mid_y <= 0.0:
                    nose_mid_y = y1 + bh * 0.50
                    nose_tip_y = y1 + bh * 0.56
                jaw_mask = _build_feathered_jaw_mask(box, landmarks_list[fi], nose_mid_y, nose_tip_y)
                blend_alpha = jaw_mask * float(speech_alpha[fi])
                blended = (
                    orig_crop.astype(np.float32) * (1.0 - blend_alpha)
                    + gen_crop.astype(np.float32) * blend_alpha
                ).round().astype(np.uint8)

                composed = frames[fi].copy()
                composed[y1:y2, x1:x2] = blended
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
