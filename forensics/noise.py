"""
Exhibit: Noise Residual Consistency
---------------------------------------
Every imaging pipeline (sensor + denoise + compression) leaves a noise
"texture" in the final image. When two regions of a single photo came
from different sources or different processing histories (a classic
splicing/compositing scenario, and also common in face-swap output where
the inserted face was denoised/upsampled differently than the
surrounding frame), their local noise statistics diverge measurably.

Method: extract a high-frequency noise residual via a denoising filter
subtracted from the original (a standard residual-noise technique used
in real PRNU-style forensics, simplified here to not require a camera
reference fingerprint), then compute local noise variance in a grid of
tiles and flag tiles that are statistical outliers relative to the rest
of the frame.

This is a real, computed statistical test -- no external model required.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import cv2
from PIL import Image


@dataclass
class NoiseResult:
    score: float
    global_noise_std: float
    outlier_tile_fraction: float
    tile_grid: tuple[int, int]
    noise_map_path: str | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "global_noise_std": round(self.global_noise_std, 4),
            "outlier_tile_fraction": round(self.outlier_tile_fraction, 4),
            "tile_grid": list(self.tile_grid),
            "noise_map_path": self.noise_map_path,
            "note": self.note,
        }


def _noise_residual(gray: np.ndarray) -> np.ndarray:
    # Median-filter based denoise is robust and has no learned parameters.
    denoised = cv2.medianBlur(gray, 3)
    return gray.astype(np.float32) - denoised.astype(np.float32)


def analyze(image_path: str, tiles: int = 8, save_map_path: str | None = None) -> NoiseResult:
    pil_img = Image.open(image_path).convert("RGB")
    max_dim = 1024
    if max(pil_img.size) > max_dim:
        ratio = max_dim / max(pil_img.size)
        pil_img = pil_img.resize(
            (max(1, int(pil_img.width * ratio)), max(1, int(pil_img.height * ratio))),
            Image.LANCZOS,
        )
    rgb = np.asarray(pil_img)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    residual = _noise_residual(gray)
    global_std = float(residual.std())

    h, w = residual.shape
    th, tw = max(1, h // tiles), max(1, w // tiles)
    tile_stds = np.zeros((tiles, tiles), dtype=np.float64)
    for i in range(tiles):
        for j in range(tiles):
            y0, y1 = i * th, (h if i == tiles - 1 else (i + 1) * th)
            x0, x1 = j * tw, (w if j == tiles - 1 else (j + 1) * tw)
            patch = residual[y0:y1, x0:x1]
            if patch.size > 0:
                tile_stds[i, j] = patch.std()

    flat = tile_stds.ravel()
    median = float(np.median(flat))
    mad = float(np.median(np.abs(flat - median))) or 1e-6
    # Robust z-score (MAD-based) per tile -- resistant to a few genuinely
    # busy/detailed tiles skewing a plain mean/std outlier test.
    robust_z = np.abs(flat - median) / (1.4826 * mad)
    outlier_fraction = float(np.mean(robust_z > 3.5))

    score = 0.0
    notes = []
    if 0.015 < outlier_fraction < 0.45:
        score = float(np.clip(outlier_fraction * 2.0, 0, 1))
        notes.append(
            f"{outlier_fraction*100:.1f}% of analyzed tiles show noise statistics "
            "that are strong outliers relative to the rest of the frame -- "
            "consistent with a region having a different processing history "
            "than its surroundings (e.g. compositing, localized smoothing/sharpening)."
        )
    elif outlier_fraction >= 0.45:
        notes.append(
            "Noise variance is highly non-uniform across most of the frame, more "
            "consistent with a generally complex/textured scene than a single "
            "localized splice."
        )
        score = 0.1
    else:
        notes.append("Noise texture is statistically consistent across the frame.")

    noise_map_path = None
    if save_map_path:
        norm = tile_stds - tile_stds.min()
        denom = norm.max() or 1.0
        norm = (norm / denom * 255).astype(np.uint8)
        big = cv2.resize(norm, (w, h), interpolation=cv2.INTER_NEAREST)
        heat = np.zeros((*big.shape, 3), dtype=np.uint8)
        heat[..., 1] = 255 - big  # green = consistent
        heat[..., 0] = big        # red = outlier-heavy
        Image.fromarray(heat).save(save_map_path)
        noise_map_path = save_map_path

    return NoiseResult(
        score=score,
        global_noise_std=global_std,
        outlier_tile_fraction=outlier_fraction,
        tile_grid=(tiles, tiles),
        noise_map_path=noise_map_path,
        note=" ".join(notes),
    )
