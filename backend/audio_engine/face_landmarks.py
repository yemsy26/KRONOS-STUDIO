"""CPU face landmarks shared by shot selection and audio synchronization."""

import cv2
import numpy as np
import onnxruntime as ort


def landmark_session(path):
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])


def detect_landmarks(
    sess: ort.InferenceSession,
    frame_bgr: np.ndarray,
    yolo_box: tuple[float, float, float, float],
) -> np.ndarray | None:
    """Run InsightFace 2d106det.onnx on a face crop and map 106 (x, y) points back to frame."""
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
