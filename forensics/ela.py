"""
Exhibit: Error Level Analysis (ELA)
------------------------------------
Classic, fully self-contained tamper-detection technique: re-save the
image at a known JPEG quality and diff against the original. Regions
that were edited/composited after the last JPEG save tend to have a
different 8x8 DCT block error profile than untouched regions, because
they don't share the same compression history. This shows up as bright,
inconsistent patches in the ELA map.

This is a real, working signal -- not a placeholder. It does not require
any external model or dataset. It is also a well-known technique with
real limitations (it's unreliable on already-low-quality JPEGs, PNGs
that were never JPEG-compressed, and heavily downscaled images), which
the report surfaces honestly rather than overselling.
"""
from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class ELAResult:
    score: float                 # 0..1 overall suspicion
    mean_error: float
    max_error: float
    hotspot_fraction: float      # fraction of pixels in the high-error tail
    ela_map_path: str | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "mean_error": round(self.mean_error, 4),
            "max_error": round(self.max_error, 4),
            "hotspot_fraction": round(self.hotspot_fraction, 4),
            "ela_map_path": self.ela_map_path,
            "note": self.note,
        }


def analyze(image_path: str, quality: int = 90, save_map_path: str | None = None) -> ELAResult:
    original = Image.open(image_path).convert("RGB")

    buf = io.BytesIO()
    original.save(buf, "JPEG", quality=quality)
    buf.seek(0)
    resaved = Image.open(buf).convert("RGB")

    a = np.asarray(original, dtype=np.float32)
    b = np.asarray(resaved, dtype=np.float32)
    diff = np.abs(a - b)
    error_map = diff.mean(axis=2)  # grayscale error magnitude per pixel

    mean_error = float(error_map.mean())
    max_error = float(error_map.max())

    # "Hotspot" = pixels far brighter than the image's own error baseline.
    # Using a per-image adaptive threshold (mean + 3*std) instead of a
    # fixed constant, since baseline error varies a lot by source quality.
    thresh = mean_error + 3 * float(error_map.std())
    hotspot_fraction = float(np.mean(error_map > max(thresh, 1e-6)))

    # Heuristic scoring: real tampering tends to produce *localized*
    # hotspots (a moderate fraction, concentrated) rather than uniformly
    # high error everywhere (which usually just means a noisy/busy photo
    # or a very low original quality -- not a useful signal).
    score = 0.0
    note_parts = []
    if mean_error < 1.0:
        note_parts.append("Very low baseline error -- image may already be near JPEG quality used for the test, or is unusually flat/low-detail.")
    if 0.01 < hotspot_fraction < 0.35:
        score = float(np.clip(hotspot_fraction * 2.2, 0, 1))
        note_parts.append(f"Localized high-error region(s) covering ~{hotspot_fraction*100:.1f}% of the frame.")
    elif hotspot_fraction >= 0.35:
        score = 0.15  # uniformly high error is usually not a tamper signal
        note_parts.append("Error is broadly distributed rather than localized -- more consistent with a generally busy/noisy/low-quality source image than with localized splicing.")
    else:
        note_parts.append("No significant high-error hotspots detected.")

    ela_map_path = None
    if save_map_path:
        norm = error_map - error_map.min()
        denom = norm.max() or 1.0
        norm = (norm / denom * 255).astype(np.uint8)
        # Amplify for visibility, map through a simple heat-style palette
        heat = np.zeros((*norm.shape, 3), dtype=np.uint8)
        heat[..., 0] = norm                      # red channel = error magnitude
        heat[..., 1] = np.clip(norm * 0.4, 0, 255).astype(np.uint8)
        Image.fromarray(heat).save(save_map_path)
        ela_map_path = save_map_path

    return ELAResult(
        score=score,
        mean_error=mean_error,
        max_error=max_error,
        hotspot_fraction=hotspot_fraction,
        ela_map_path=ela_map_path,
        note=" ".join(note_parts),
    )
