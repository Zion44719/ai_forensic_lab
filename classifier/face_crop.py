"""
Lightweight face detection for cropping inputs before classification.

Deepfake artifacts concentrate around the face region, so detector
literature (and this module) operates on aligned face crops rather than
full frames. Uses OpenCV's Haar cascade classifiers, which ship inside
the opencv-python(-headless) package itself -- no separate model
download, no internet call, no proprietary weights.

This is a real, working, if comparatively old-school, face detector. It
will miss profile views and small/occluded faces that a modern DNN-based
detector (e.g. MTCNN, RetinaFace) would catch -- documented here rather
than glossed over. Swapping in a DNN-based detector later is a drop-in
change to `detect_faces()`.
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

_CASCADE_PATH = cv2.data.haarcascades + "haarcascade_frontalface_default.xml"
_detector = None


def _get_detector() -> cv2.CascadeClassifier:
    global _detector
    if _detector is None:
        _detector = cv2.CascadeClassifier(_CASCADE_PATH)
    return _detector


@dataclass
class FaceBox:
    x: int
    y: int
    w: int
    h: int

    def crop(self, image: np.ndarray, margin: float = 0.25) -> np.ndarray:
        h_img, w_img = image.shape[:2]
        mx, my = int(self.w * margin), int(self.h * margin)
        x0 = max(0, self.x - mx)
        y0 = max(0, self.y - my)
        x1 = min(w_img, self.x + self.w + mx)
        y1 = min(h_img, self.y + self.h + my)
        return image[y0:y1, x0:x1]


def detect_faces(bgr_image: np.ndarray) -> list[FaceBox]:
    gray = cv2.cvtColor(bgr_image, cv2.COLOR_BGR2GRAY)
    detector = _get_detector()
    boxes = detector.detectMultiScale(
        gray, scaleFactor=1.1, minNeighbors=5, minSize=(48, 48)
    )
    return [FaceBox(int(x), int(y), int(w), int(h)) for (x, y, w, h) in boxes]


def largest_face_crop(bgr_image: np.ndarray, margin: float = 0.25) -> np.ndarray | None:
    faces = detect_faces(bgr_image)
    if not faces:
        return None
    largest = max(faces, key=lambda f: f.w * f.h)
    return largest.crop(bgr_image, margin=margin)
