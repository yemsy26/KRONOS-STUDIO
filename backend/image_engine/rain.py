"""CPU rain pass in the existing video encoder. No frame buffer or additional model on GPU."""

from pathlib import Path

import cv2
import numpy as np


class Rain:
    def __init__(self, w: int, h: int, fps: float, level: int, face_model: Path):
        self.fps = fps
        scale = min(1, 960 / max(w, h))
        self.size = (round(w * scale), round(h * scale))
        w, h = self.size
        unit = min(w, h)
        rng = np.random.default_rng(481)
        count = round((110, 220, 370)[level-1] * w * h / (unit**2 * 1.7))
        depth = rng.uniform(.35, 1, count)
        self.start = rng.random((count, 2)) * [w, h]
        self.slope = rng.normal(-.14, .026, count)
        self.speed = depth * unit * (1.3 if level == 1 else 2.2)
        length = self.speed / 44
        self.tail = np.column_stack((length*self.slope, length))
        self.phase = rng.uniform(0, np.pi * 2, count)
        self.light = depth * (32, 51, 66)[level-1]
        self.detector = None
        self.mask = None
        if face_model.is_file():
            try:
                self.detector = cv2.FaceDetectorYN.create(str(face_model), "", self.size, .72)
            except (cv2.error, AttributeError):
                pass

    def apply(self, frame, index):
        w, h = self.size
        if self.detector is not None and index % max(1, round(self.fps / 5)) == 0:
            try:
                faces = self.detector.detect(cv2.resize(frame, self.size))[1]
                self.mask = None
                if faces is not None:
                    mask = np.full((h, w), 255, np.uint8)
                    for x, y, fw, fh in faces[:, :4]:
                        cv2.ellipse(mask, (round(x+fw*.5), round(y+fh*.56)),
                                    (round(fw*.62), round(fh*.6)), 0, 0, 360, 32, -1)
                    self.mask = cv2.GaussianBlur(mask, (0, 0), 5)
            except cv2.error:
                self.detector = self.mask = None

        t = index / self.fps
        travel = self.speed * t
        heads = (self.start + np.column_stack((travel*self.slope, travel))) % (w+32, h+32) - 16
        lines = np.rint(np.column_stack((heads, heads-self.tail))*16).astype(int)
        light = self.light * (.79 + .21*np.sin(13*t+self.phase))
        sheet = np.zeros((h, w), np.uint8)
        for (x, y, u, v), value in zip(lines.tolist(), light.tolist(), strict=True):
            cv2.line(sheet, (x, y), (u, v), value, 1, cv2.LINE_AA, shift=4)
        if self.mask is not None:
            sheet = cv2.multiply(sheet, self.mask, scale=1/255)
        if frame.shape[:2] != sheet.shape:
            sheet = cv2.resize(sheet, (frame.shape[1], frame.shape[0]))
        return cv2.add(frame, cv2.cvtColor(sheet, cv2.COLOR_GRAY2BGR))
