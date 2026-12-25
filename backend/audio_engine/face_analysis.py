"""CPU-only visual continuity checks, run with the isolated OpenCV interpreter."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np


class CastViews:
    """Short-lived pose references. A secondary match can never enroll another view."""

    def __init__(self, refs):
        self.anchors = np.stack([f for _, f, _ in refs])
        self.views = [[] for _ in refs]

    def remember(self, faces):
        if len(faces) != len(self.views) or len(faces) > 2:
            return
        matches = {}
        for _, feature, _ in faces:
            scores = self.anchors @ feature
            i = int(scores.argmax())
            if (i in matches or scores[i] < .32 or
                    (len(scores) == 2 and scores[i] < scores[1-i]+.10)):
                return
            matches[i] = (feature, float(scores[i]))
        for i, sample in matches.items():
            self.views[i].append(sample)

    def score(self, feature, i):
        direct = self.anchors @ feature
        base = float(direct[i])
        if len(self.views) > 2 or not self.views[i] or base < .22:
            return base
        if len(direct) == 2 and base < direct[1-i]+.07:
            return base
        # Require clear agreement with the original cast AND a trusted angle.
        other = max((float(feature @ f) for j, group in enumerate(self.views)
                     if j != i for f, _ in group), default=0.)
        return max(base, max((min(score, sim) for f, score in self.views[i]
                              if (sim := float(feature @ f)) >= max(.55, other+.12)), default=0.))


class FaceAnalysis:
    def __init__(self, models: Path):
        cv2.setNumThreads(2)
        self.min_side = 60
        self.detector = cv2.FaceDetectorYN.create(
            str(models / "face_detection_yunet_2023mar.onnx"), "", (320, 320), 0.80
        )
        self.recognizer = cv2.FaceRecognizerSF.create(
            str(models / "face_recognition_sface_2021dec.onnx"), ""
        )

    def faces(self, image: np.ndarray, profiles=None, noses=None):
        h, w = image.shape[:2]
        ratio = min(1.0, 720 / max(w, h))
        small = cv2.resize(image, (round(w * ratio), round(h * ratio)))
        self.detector.setInputSize((small.shape[1], small.shape[0]))
        rows = self.detector.detect(small)[1]
        result = []
        if rows is None:
            return result
        for row in rows[:8]:
            row[:14] /= ratio
            x, y, width, height = row[:4]
            if min(width, height) < self.min_side:
                continue
            crop = self.recognizer.alignCrop(image, row)
            feature = self.recognizer.feature(crop).flatten()
            feature /= max(1e-8, float(np.linalg.norm(feature)))
            gray = cv2.cvtColor(crop[22:94, 20:92], cv2.COLOR_BGR2GRAY)
            detail = float(cv2.Laplacian(gray, cv2.CV_32F).var())
            box = (x, y, x + width, y + height)
            if noses is not None:
                noses.append((row[8:10].copy(), width))
            if profiles is not None:
                # YuNet eye and mouth spans collapse together when one lip corner is hidden.
                eyes = np.linalg.norm(row[4:6] - row[6:8])
                lips = np.linalg.norm(row[10:12] - row[12:14])
                yaw = abs(row[8] - (row[4] + row[6]) / 2) / width
                if ((eyes < 0.23 * width and lips < 0.21 * width)
                        or (yaw > 0.17 and eyes < 0.32 * width and lips < 0.28 * width)):
                    profiles.add(box)
            result.append((box, feature, detail))
        return result

    @staticmethod
    def nose_gap(noses):
        if len(noses) != 2:
            return None
        (a, w), (b, v) = noses
        if min(w, v) < max(w, v) * 0.6:
            return None
        return round(float(np.linalg.norm(a - b) / ((w + v) / 2)), 3)

    def opening(self, image: Path, reference: Path | None, width: int, height: int) -> dict:
        frame = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        h, w = frame.shape[:2]
        scale = min(width / w, height / h)
        limit = max(72, min(width, height) * 0.135)
        profiles = set()
        noses = []
        faces = sorted(self.faces(frame, profiles, noses), key=lambda f: f[0][0])
        usable = []
        for i, ((x, y, right, bottom), _, _) in enumerate(faces):
            if (x >= 0 and right <= w and bottom <= h and
                    min(right - x, bottom - y) * scale >= limit):
                usable.append(i)
        lead = None
        if reference and reference.is_file():
            prior = cv2.imdecode(np.fromfile(reference, dtype=np.uint8), cv2.IMREAD_COLOR)
            refs = self.faces(prior)
            if len(refs) == 1:
                scores = sorted(((float(f @ refs[0][1]), i) for i, (_, f, _) in enumerate(faces)), reverse=True)
                if scores and scores[0][0] >= 0.36 and (len(scores) == 1 or scores[0][0] - scores[1][0] > 0.06):
                    lead = scores[0][1]
        return {"faces": len(faces), "usable": usable, "lead": lead,
                "nose_gap": self.nose_gap(noses),
                "boxes": [[round(float(v)) for v in box] for box, _, _ in faces],
                "profiles": [i for i in usable if faces[i][0] in profiles]}

    def inspect(self, reference: Path, video: Path, samples: list[float], staging=(),
                spacing=False, landmark_path=None, previous=None, quiet=False) -> dict:
        image = cv2.imdecode(np.fromfile(reference, dtype=np.uint8), cv2.IMREAD_COLOR)
        refs = self.faces(image) if image is not None else []
        if not refs:
            return {"references": 0}
        cap = cv2.VideoCapture(str(video))
        scores, details = [], []
        refs.sort(key=lambda face: face[0][0])
        views = CastViews(refs)
        if previous and len(refs) <= 2:
            prior = cv2.VideoCapture(str(previous))
            try:
                count = int(prior.get(cv2.CAP_PROP_FRAME_COUNT))
                for t in (.70, .86, .97):
                    prior.set(cv2.CAP_PROP_POS_FRAMES, round((count-1)*t))
                    ok, frame = prior.read()
                    if ok:
                        views.remember(self.faces(frame))
            finally:
                prior.release()
        raw_scores = []
        frontal_tail = []
        pair_visibility = []
        quiet_visibility = []
        visibility = {}
        profile_samples = {}
        mouths = {}
        rests = [[], []]
        session = None
        if (staging or quiet) and len(refs) == 2 and landmark_path and Path(landmark_path).is_file():
            try:
                if __package__:
                    from .face_landmarks import detect_landmarks, landmark_session
                else:
                    from face_landmarks import detect_landmarks, landmark_session
                session = landmark_session(landmark_path)
            except Exception:  # noqa: BLE001 - optional ORT providers raise native exceptions
                # Optional model. Keep the existing identity and spacing checks.
                session = None
        gaps = []
        try:
            count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
            # Inspect pauses and the end pose before it becomes the next shot's input.
            # Keep identity and speaker metrics restricted to their original windows.
            spacing_samples = {0.05, 0.23, 0.43, 0.62, 0.78, 0.90, 0.97} if spacing else set()
            quiet_samples = {i/14 for i in range(1, 14)} if quiet and session is not None else set()
            # Decode forward once on short Wan shots. Repeated seeks otherwise
            # decode the same group of pictures for every facial sample.
            last = -1
            for fraction in sorted(set(samples) | spacing_samples | quiet_samples):
                index = round((count - 1) * fraction)
                if index != last:
                    if index-last > 48:
                        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
                    else:
                        for _ in range(index-last-1):
                            cap.grab()
                    ok, frame = cap.read()
                    last = index
                if not ok:
                    continue
                profiles = set()
                noses = []
                candidates = self.faces(frame, profiles, noses if spacing else None)
                if len(refs) == 2 and fraction in spacing_samples:
                    pair_visibility.append(len(candidates))
                if fraction >= .78 and not staging and len(refs) == 2:
                    # Count a face only when it matches a cast member and is not in profile.
                    frontal_tail.append([i for i in range(2) if any(
                        box not in profiles and views.score(f, i) >= max(.32, views.score(f, 1-i)+.07)
                        for box, f, _ in candidates
                    )])
                if fraction in quiet_samples:
                    quiet_visibility.append(bool(candidates))
                    for i in range(2):
                        matches = [box for box, f, _ in candidates
                                   if views.score(f, i) >= max(.25, views.score(f, 1-i)+.07)]
                        pts = detect_landmarks(session, frame, matches[0]) if len(matches) == 1 else None
                        gap = None
                        if pts is not None:
                            height = float(matches[0][3]-matches[0][1])
                            gap = float(np.linalg.norm(pts[60]-pts[62])) * 256 / height
                        rests[i].append(gap)
                if fraction in spacing_samples:
                    gaps.append(self.nose_gap(noses))
                if fraction not in samples:
                    continue
                if len(refs) == len(candidates) == 1:
                    profile_samples.setdefault("solo", []).append(bool(profiles))
                if len(refs) == 2:
                    for start, end, side in staging:
                        if start <= fraction <= end and side in ("left", "right"):
                            target = int(side == "right")
                            # Match against the opening cast, never the current screen side.
                            matches = [
                                box for box, f, _ in candidates
                                if min(box[2]-box[0], box[3]-box[1]) >= max(72, min(frame.shape[:2]) * 0.135)
                                and views.score(f, target) >= max(.32, views.score(f, 1-target) + .05)
                            ]
                            visibility.setdefault(side, []).append(bool(matches))
                            if len(matches) == 1:
                                profile_samples.setdefault(side, []).append(matches[0] in profiles)
                                if session is None or len(candidates) != 2:
                                    continue
                                other = [(box, f) for box, f, _ in candidates if box != matches[0]]
                                if len(other) != 1:
                                    continue
                                box, f = other[0]
                                if views.score(f, 1-target) < max(.32, views.score(f, target)+.05):
                                    continue
                                gaps_pair = []
                                for region in (matches[0], box):
                                    pts = detect_landmarks(session, frame, region)
                                    if pts is not None:
                                        # Inner lip gap in face-height units, independent of camera distance.
                                        gaps_pair.append(float(np.linalg.norm(pts[60]-pts[62])) * 256
                                                         / float(region[3]-region[1]))
                                if len(gaps_pair) == 2:
                                    mouths.setdefault((start, end, side), []).append(gaps_pair)
                if not candidates:
                    scores.append(None)
                    raw_scores.append(None)
                    continue
                matches = [
                    [
                        (views.score(f, i), sharpness / max(1.0, ref_detail), float(f @ ref))
                        for i, (_, ref, ref_detail) in enumerate(refs)
                    ]
                    for _, f, sharpness in candidates
                ]
                if len(refs) == len(candidates) == 2:
                    # Match both actors one-to-one, including when the camera reverses.
                    # One unchanged face must not hide drift in the other one.
                    score, detail, _ = max(
                        min(matches[0][0], matches[1][1]),
                        min(matches[0][1], matches[1][0]),
                    )
                    direct = max(min(matches[0][0][2], matches[1][1][2]),
                                 min(matches[0][1][2], matches[1][0][2]))
                else:
                    score, detail, _ = max(max(row) for row in matches)
                    direct = max(m[2] for row in matches for m in row)
                raw_scores.append(round(direct, 3))
                views.remember(candidates)
                scores.append(round(score, 3))
                details.append(round(detail, 3))
        finally:
            cap.release()
        # Embeddings never leave the process.
        return {"references": len(refs), "scores": scores, "detail_ratios": details,
                "anchor_scores": raw_scores,
                "frontal_tail": frontal_tail,
                "pair_visibility": pair_visibility,
                "quiet_visibility": quiet_visibility,
                "quiet_gaps": rests if quiet else [],
                "mouth_samples": list(mouths.values()),
                "nose_gaps": gaps,
                "speaker_profile": any(sum(v) >= 2 and sum(v) * 2 >= len(v)
                                       for v in profile_samples.values()),
                "speaker_missing": any(len(v) >= 2 and sum(v) < len(v) / 2 for v in visibility.values())}


class SpeakerTracker:
    """Bind speakers only from unambiguous shots or explicit staging, then follow faces."""

    def __init__(self, models: Path):
        self.analysis = FaceAnalysis(models)
        self.templates = {}
        self.recent = {}
        self.boxes = {}

    def cut(self):
        # Keep appearance, discard geometry across edits.
        self.boxes.clear()

    def seed(self, image: Path, anchors: dict):
        frame = cv2.imdecode(np.fromfile(image, dtype=np.uint8), cv2.IMREAD_COLOR)
        faces = sorted(self.analysis.faces(frame), key=lambda f: f[0][0])
        for speaker, idx in anchors.items():
            if 0 <= idx < len(faces):
                self.templates[speaker] = faces[idx][1]

    @staticmethod
    def _overlap(a, b):
        if b is None:
            return 0.0
        w = max(0, min(a[2], b[2]) - max(a[0], b[0]))
        h = max(0, min(a[3], b[3]) - max(a[1], b[1]))
        return w * h / max(1, (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - w*h)

    def update(self, frame, staging):
        """Sample all actors, including listeners, before the first word and between turns."""
        faces = self.analysis.faces(frame)
        if len(faces) == len(staging) == 2 and not self.templates and set(staging.values()) == {"left", "right"}:
            left, right = sorted(faces, key=lambda f: f[0][0])
            if self._overlap(left[0], right[0]) < 0.15:
                for name, side in staging.items():
                    box, feature, _ = left if side == "left" else right
                    self.templates[name] = feature
                    self.boxes[name] = box
                return faces
        matched = {}
        for name, anchor in self.templates.items():
            choices = []
            for i, (box, feature, _) in enumerate(faces):
                similarity = max(float(feature @ anchor), float(feature @ self.recent.get(name, anchor)))
                overlap = self._overlap(box, self.boxes.get(name))
                if similarity >= 0.36 or (similarity >= 0.29 and overlap >= 0.55):
                    choices.append((similarity + 0.16 * overlap, i))
            choices.sort(reverse=True)
            if choices and (len(choices) == 1 or choices[0][0] - choices[1][0] >= 0.06):
                matched[name] = choices[0][1]
        self.boxes = {}
        for name, idx in matched.items():
            if list(matched.values()).count(idx) > 1:
                continue
            box, feature, _ = faces[idx]
            self.boxes[name] = box
            # Only learn new views from confident matches. Never overwrite the anchor.
            if float(feature @ self.templates[name]) >= 0.42 or (
                name in self.recent and float(feature @ self.recent[name]) >= 0.58
            ):
                self.recent[name] = feature
        if len(faces) == 2 and len(staging) == 2 and len(self.templates) == len(self.boxes) == 1:
            known = next(iter(self.boxes))
            missing = next((name for name in staging if name not in self.templates), None)
            other = 1 - matched[known]
            box, feature, _ = faces[other]
            if (missing and float(feature @ self.templates[known]) < 0.30
                    and self._overlap(box, self.boxes[known]) < 0.15
                    and (box[0] < self.boxes[known][0]) == (staging[missing] == "left")):
                self.templates[missing] = feature
                self.boxes[missing] = box
        return faces

    def _reacquire(self, frame, speaker, previous):
        """Try the last face region at a larger scale. Require a fresh identity match."""
        x, y, r, b = previous
        h, w = frame.shape[:2]
        left, top = max(0, int(2*x-r)), max(0, int(2*y-b))
        roi = frame[top:min(h, int(2*b-y)), left:min(w, int(2*r-x))]
        if roi.size == 0 or max(roi.shape[:2]) > 560:
            return None
        for scale in (1.5, 2.):
            found = self.analysis.faces(cv2.resize(roi, None, fx=scale, fy=scale))
            if len(found) != 1:
                continue
            (x, y, r, b), feature, _ = found[0]
            box = (left+x/scale, top+y/scale, left+r/scale, top+b/scale)
            if self._overlap(box, previous) < .4:
                continue
            score = float(feature @ self.templates[speaker])
            if score < .36 or any(float(feature @ other) >= score-.10
                                   for name, other in self.templates.items() if name != speaker):
                continue
            if any(self._overlap(box, other) > .15 for other in self.boxes.values()):
                continue
            self.boxes[speaker] = box
            return box
        return None

    def locate(self, frame: np.ndarray, speaker: str, position: str, staging=None):
        previous = self.boxes.get(speaker)
        faces = self.update(frame, staging or {})
        if speaker in self.templates:
            if (speaker not in self.boxes and previous is not None and len(faces) < len(self.templates)
                    and isinstance(frame, np.ndarray)):
                return self._reacquire(frame, speaker, previous)
            return self.boxes.get(speaker)
        if not faces or staging:
            return None
        if len(faces) > 1 and position in ("left", "right"):
            faces = sorted(faces, key=lambda face: face[0][0], reverse=position == "right")[:1]
        available = [
            (box, feature)
            for box, feature, _ in faces
            if all(float(feature @ other) < 0.36 for other in self.templates.values())
        ]
        if len(available) != 1:
            return None
        box, self.templates[speaker] = available[0]
        self.boxes[speaker] = box
        return box


if __name__ == "__main__":
    if sys.argv[1] == "--opening":
        _, models, image, reference, width, height = sys.argv[1:]
        print(json.dumps(FaceAnalysis(Path(models)).opening(
            Path(image), Path(reference) if reference else None, int(width), int(height)
        )))
        sys.exit(0)
    models, reference, video, samples, *staging = sys.argv[1:]
    print(
        json.dumps(
            FaceAnalysis(Path(models)).inspect(Path(reference), Path(video), json.loads(samples),
                                               json.loads(staging[0]) if staging else [],
                                               "--spacing" in staging,
                                               staging[staging.index("--landmarks")+1] if "--landmarks" in staging else None,
                                               staging[staging.index("--previous")+1] if "--previous" in staging else None,
                                               "--quiet" in staging)
        )
    )
