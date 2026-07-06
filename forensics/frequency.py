"""
Exhibit: Frequency-Domain (FFT) Analysis
-------------------------------------------
Natural camera images have a well-documented statistical property: their
radially-averaged power spectrum falls off roughly as 1/f^2 (power-law
decay with frequency). GAN- and diffusion-decoder-based generators that
rely on transposed convolutions / pixel-shuffle upsampling tend to leave
periodic artifacts -- grid-like peaks at specific frequencies tied to the
upsampling stride -- because that operation is not perfectly shift- and
scale-invariant the way a camera's optical+sensor chain is.

This module computes the 2D FFT magnitude spectrum, the radially-averaged
power spectral density (PSD), fits the expected power-law decay, and
flags deviations (anomalous peaks, flattened high-frequency tail) as a
real, computed signal -- not a model prediction. This is the same family
of technique used in published deepfake-detection literature (e.g.
spectral/Fourier-based GAN-artifact detectors), reimplemented here from
first principles rather than as a trained classifier.

Real limitation, stated honestly: heavy social-media re-compression can
also disturb the high-frequency tail and produce false positives, and
some modern diffusion models leave much weaker periodic signatures than
older GAN architectures. This is one signal among several, not a
standalone verdict.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image


@dataclass
class FrequencyResult:
    score: float
    power_law_exponent: float
    residual_peak_strength: float
    high_freq_energy_ratio: float
    spectrum_map_path: str | None = None
    note: str = ""

    def to_dict(self) -> dict:
        return {
            "score": round(self.score, 4),
            "power_law_exponent": round(self.power_law_exponent, 4),
            "residual_peak_strength": round(self.residual_peak_strength, 4),
            "high_freq_energy_ratio": round(self.high_freq_energy_ratio, 4),
            "spectrum_map_path": self.spectrum_map_path,
            "note": self.note,
        }


def _radial_profile(data: np.ndarray) -> np.ndarray:
    h, w = data.shape
    cy, cx = h // 2, w // 2
    y, x = np.indices((h, w))
    r = np.sqrt((x - cx) ** 2 + (y - cy) ** 2).astype(np.int32)
    r_max = r.max()
    tbin = np.bincount(r.ravel(), data.ravel())
    nr = np.bincount(r.ravel())
    nr[nr == 0] = 1
    radial_mean = tbin / nr
    return radial_mean[: r_max + 1]


def analyze(image_path: str, save_map_path: str | None = None) -> FrequencyResult:
    img = Image.open(image_path).convert("L")  # luminance -- artifacts are not color-specific
    # Cap size for tractable FFT + comparable frequency binning across images.
    max_dim = 768
    if max(img.size) > max_dim:
        ratio = max_dim / max(img.size)
        img = img.resize((max(1, int(img.width * ratio)), max(1, int(img.height * ratio))), Image.LANCZOS)

    arr = np.asarray(img, dtype=np.float64)
    # Window the image (Hann window) to suppress edge leakage that would
    # otherwise dominate the spectrum with a cross-shaped artifact unrelated
    # to the actual image content.
    wy = np.hanning(arr.shape[0])
    wx = np.hanning(arr.shape[1])
    window = np.outer(wy, wx)
    windowed = arr * window

    fft = np.fft.fft2(windowed)
    fft_shifted = np.fft.fftshift(fft)
    magnitude = np.abs(fft_shifted)
    power = magnitude ** 2

    radial_power = _radial_profile(power)
    radial_power = radial_power[1:]  # drop DC term
    freqs = np.arange(1, len(radial_power) + 1)

    # Fit log(power) ~ -alpha * log(freq) over the mid-band (skip very low
    # freq, which is dominated by overall image content/composition, and
    # the extreme tail, which is dominated by sensor/quantization noise).
    n = len(freqs)
    lo, hi = max(2, n // 20), int(n * 0.7)
    log_f = np.log(freqs[lo:hi])
    log_p = np.log(radial_power[lo:hi] + 1e-12)
    if len(log_f) > 4:
        slope, intercept = np.polyfit(log_f, log_p, 1)
    else:
        slope, intercept = -2.0, 0.0
    exponent = float(-slope)  # natural images: roughly 1.5 - 3.0

    # Residual = observed log-power minus the power-law fit, in the
    # high-frequency band. Camera images decay smoothly; periodic
    # upsampling artifacts show up as sharp positive residual spikes
    # (energy *above* the expected smooth falloff at specific frequencies).
    fit_full = slope * np.log(freqs) + intercept
    residual = log_p_full = np.log(radial_power + 1e-12) - fit_full
    hi_band = residual[int(n * 0.45):int(n * 0.95)]
    if len(hi_band) > 0:
        baseline = np.median(hi_band)
        peak_strength = float(np.clip((hi_band.max() - baseline), 0, None))
    else:
        peak_strength = 0.0

    # High-frequency energy ratio: natural photos concentrate most energy
    # at low/mid frequency. An unusually heavy high-frequency tail (after
    # accounting for the power-law fit) is consistent with synthetic
    # upsampling artifacts or sharpening; an unusually *light* tail is
    # consistent with over-smoothing some generative pipelines exhibit.
    total_energy = radial_power.sum() or 1.0
    high_energy = radial_power[int(n * 0.6):].sum()
    high_freq_energy_ratio = float(high_energy / total_energy)

    score = 0.0
    notes = []
    if peak_strength > 1.1:
        score += min(0.55, peak_strength * 0.25)
        notes.append(f"Detected a high-frequency spectral peak {peak_strength:.2f} log-units above the expected power-law falloff -- consistent with periodic upsampling artifacts.")
    if exponent < 1.2:
        score += 0.2
        notes.append(f"Power-law exponent ({exponent:.2f}) is lower than typical for camera images (~1.5-3.0), indicating an unusually flat/noisy spectrum.")
    elif exponent > 3.6:
        score += 0.15
        notes.append(f"Power-law exponent ({exponent:.2f}) is higher than typical, indicating an unusually smooth/over-filtered spectrum (seen in some generative or heavily denoised pipelines).")
    if not notes:
        notes.append(f"Spectral falloff (exponent {exponent:.2f}) and high-frequency content are within the typical range for camera-captured images.")

    score = float(np.clip(score, 0, 1))

    spectrum_map_path = None
    if save_map_path:
        log_mag = np.log1p(magnitude)
        norm = (log_mag - log_mag.min()) / ((log_mag.max() - log_mag.min()) or 1.0)
        img_out = (norm * 255).astype(np.uint8)
        Image.fromarray(img_out).save(save_map_path)
        spectrum_map_path = save_map_path

    return FrequencyResult(
        score=score,
        power_law_exponent=exponent,
        residual_peak_strength=peak_strength,
        high_freq_energy_ratio=high_freq_energy_ratio,
        spectrum_map_path=spectrum_map_path,
        note=" ".join(notes),
    )
