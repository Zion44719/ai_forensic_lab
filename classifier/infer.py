"""
Inference entry point used by forensics/pipeline.py.

By design, this gracefully no-ops if no trained checkpoint is present --
the rest of the pipeline (Exhibits A-D) is fully functional without it.
Once you've trained a checkpoint with classifier/train.py, drop it at
classifier/weights/model.pt (or pass a path explicitly) and this exhibit
activates automatically.
"""
from __future__ import annotations

import os
from typing import Any

import numpy as np
import torch
from PIL import Image

from .model import build_model
from .face_crop import largest_face_crop

DEFAULT_WEIGHTS_PATH = os.path.join(os.path.dirname(__file__), "weights", "model.pt")

_cached_model = None
_cached_arch = None


def _load_model(weights_path: str):
    global _cached_model, _cached_arch
    if _cached_model is not None and _cached_arch == weights_path:
        return _cached_model
    checkpoint = torch.load(weights_path, map_location="cpu", weights_only=False)
    model = build_model(checkpoint.get("architecture", "simple_cnn"), pretrained=False)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    _cached_model = model
    _cached_arch = weights_path
    return model


def predict(image_path: str, weights_path: str | None = None) -> dict[str, Any]:
    weights_path = weights_path or DEFAULT_WEIGHTS_PATH
    if not os.path.exists(weights_path):
        return {
            "available": False,
            "reason": (
                "No trained checkpoint found at "
                f"'{weights_path}'. This exhibit ships untrained -- see "
                "classifier/README.md for how to train one on "
                "FaceForensics++/DFDC/Celeb-DF."
            ),
        }

    try:
        model = _load_model(weights_path)
    except Exception as exc:
        return {"available": False, "reason": f"Failed to load checkpoint: {exc}"}

    import cv2
    bgr = cv2.imread(image_path)
    if bgr is None:
        return {"available": False, "reason": "Could not read image for classifier input."}

    crop = largest_face_crop(bgr)
    used_full_frame = crop is None
    if crop is None:
        crop = bgr  # fall back to full frame; note this in the result so it's not silently misleading

    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pil = Image.fromarray(rgb).resize((224, 224))
    arr = np.asarray(pil, dtype=np.float32) / 255.0
    tensor = torch.from_numpy(arr).permute(2, 0, 1).unsqueeze(0)

    with torch.no_grad():
        logits = model(tensor)
        probs = torch.softmax(logits, dim=1).squeeze(0)
        fake_prob = float(probs[1].item())

    return {
        "available": True,
        "score": fake_prob,
        "fake_probability": fake_prob,
        "real_probability": float(probs[0].item()),
        "used_face_crop": not used_full_frame,
        "note": (
            "No face detected by the bundled cascade -- classified the full frame instead, "
            "which is out-of-distribution for a face-crop-trained model and less reliable."
            if used_full_frame else
            "Prediction from the detected face crop."
        ),
    }
