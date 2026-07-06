"""
Dataset utilities for training on FaceForensics++, DFDC, and Celeb-DF.

None of these datasets are bundled here -- they are gated academic
datasets that require individually registering with and agreeing to
license terms from their respective authors/owners. This module exists
to do real work *once you have your own copy*:

  1. `build_*_manifest()` functions understand each dataset's actual
     on-disk layout (as published) and produce a flat list of
     (video_path, label) pairs.
  2. `extract_frames()` walks that manifest, runs face detection, and
     writes labeled face crops into the simple convention
     `FaceCropDataset` expects:

         output_dir/
           real/*.jpg
           fake/*.jpg

  3. `FaceCropDataset` is a standard torch Dataset over that convention,
     used by both train.py and any custom training loop.

Expected raw layouts (matches the datasets' published structure):

  FaceForensics++ (FF++):
    <root>/original_sequences/youtube/c23/videos/*.mp4      -> real
    <root>/manipulated_sequences/<Method>/c23/videos/*.mp4  -> fake
      where <Method> in {Deepfakes, Face2Face, FaceSwap, NeuralTextures, FaceShifter}

  DFDC (Deepfake Detection Challenge):
    <root>/<part_dir>/metadata.json  -> {"filename.mp4": {"label": "REAL"|"FAKE", ...}, ...}
    <root>/<part_dir>/filename.mp4

  Celeb-DF (v2):
    <root>/Celeb-real/*.mp4        -> real
    <root>/YouTube-real/*.mp4      -> real
    <root>/Celeb-synthesis/*.mp4   -> fake
"""
from __future__ import annotations

import json
import os
from glob import glob

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from PIL import Image

from .face_crop import largest_face_crop

LABEL_REAL = 0
LABEL_FAKE = 1


# ---------------------------------------------------------------------------
# Manifest builders -- one per dataset's published layout
# ---------------------------------------------------------------------------

def build_ffpp_manifest(root: str, methods: tuple[str, ...] = (
    "Deepfakes", "Face2Face", "FaceSwap", "NeuralTextures",
)) -> list[tuple[str, int]]:
    manifest: list[tuple[str, int]] = []
    real_glob = os.path.join(root, "original_sequences", "youtube", "c23", "videos", "*.mp4")
    for path in sorted(glob(real_glob)):
        manifest.append((path, LABEL_REAL))
    for method in methods:
        fake_glob = os.path.join(root, "manipulated_sequences", method, "c23", "videos", "*.mp4")
        for path in sorted(glob(fake_glob)):
            manifest.append((path, LABEL_FAKE))
    return manifest


def build_dfdc_manifest(root: str) -> list[tuple[str, int]]:
    manifest: list[tuple[str, int]] = []
    for metadata_path in sorted(glob(os.path.join(root, "**", "metadata.json"), recursive=True)):
        part_dir = os.path.dirname(metadata_path)
        with open(metadata_path) as f:
            meta = json.load(f)
        for filename, info in meta.items():
            video_path = os.path.join(part_dir, filename)
            if not os.path.exists(video_path):
                continue
            label = LABEL_FAKE if str(info.get("label", "")).upper() == "FAKE" else LABEL_REAL
            manifest.append((video_path, label))
    return manifest


def build_celebdf_manifest(root: str) -> list[tuple[str, int]]:
    manifest: list[tuple[str, int]] = []
    for sub, label in (("Celeb-real", LABEL_REAL), ("YouTube-real", LABEL_REAL), ("Celeb-synthesis", LABEL_FAKE)):
        for path in sorted(glob(os.path.join(root, sub, "*.mp4"))):
            manifest.append((path, label))
    return manifest


# ---------------------------------------------------------------------------
# Frame / face extraction (video -> labeled face-crop JPEGs)
# ---------------------------------------------------------------------------

def extract_frames(
    manifest: list[tuple[str, int]],
    output_dir: str,
    frames_per_video: int = 10,
    require_face: bool = True,
) -> dict[str, int]:
    """
    Walks a (video_path, label) manifest, samples `frames_per_video`
    evenly-spaced frames from each video, runs face detection, and saves
    the (margin-padded) face crop as a JPEG under output_dir/real or
    output_dir/fake.

    Returns counts of frames written per label, for a quick sanity check.
    """
    os.makedirs(os.path.join(output_dir, "real"), exist_ok=True)
    os.makedirs(os.path.join(output_dir, "fake"), exist_ok=True)
    counts = {"real": 0, "fake": 0}

    for video_path, label in manifest:
        label_name = "real" if label == LABEL_REAL else "fake"
        cap = cv2.VideoCapture(video_path)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
        if total <= 0:
            cap.release()
            continue
        indices = np.linspace(0, total - 1, num=min(frames_per_video, total), dtype=int)
        base = os.path.splitext(os.path.basename(video_path))[0]

        idx_set = set(int(i) for i in indices)
        frame_no = 0
        saved = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_no in idx_set:
                crop = largest_face_crop(frame) if require_face else frame
                if crop is not None and crop.size > 0:
                    out_path = os.path.join(output_dir, label_name, f"{base}_{frame_no:06d}.jpg")
                    cv2.imwrite(out_path, crop)
                    counts[label_name] += 1
                    saved += 1
            frame_no += 1
        cap.release()

    return counts


# ---------------------------------------------------------------------------
# Torch Dataset over the extracted convention
# ---------------------------------------------------------------------------

class FaceCropDataset(Dataset):
    """
    Expects:
        root/real/*.jpg|png
        root/fake/*.jpg|png
    """

    def __init__(self, root: str, image_size: int = 224, transform=None):
        self.samples: list[tuple[str, int]] = []
        for label_name, label in (("real", LABEL_REAL), ("fake", LABEL_FAKE)):
            for ext in ("*.jpg", "*.jpeg", "*.png"):
                for path in glob(os.path.join(root, label_name, ext)):
                    self.samples.append((path, label))
        if not self.samples:
            raise RuntimeError(
                f"No images found under {root}/real or {root}/fake. "
                "Run extract_frames() against a dataset manifest first -- "
                "see classifier/README.md."
            )
        self.image_size = image_size
        self.transform = transform

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int):
        path, label = self.samples[idx]
        img = Image.open(path).convert("RGB").resize((self.image_size, self.image_size))
        arr = np.asarray(img, dtype=np.float32) / 255.0
        if self.transform:
            arr = self.transform(arr)
        tensor = torch.from_numpy(arr).permute(2, 0, 1).contiguous()
        return tensor, label
