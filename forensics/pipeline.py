"""
Pipeline orchestrator.

Runs each forensic exhibit in a fixed, documented sequence (the sequence
itself is meaningful -- exhibits are ordered roughly from "cheapest /
least invasive" to "most computationally involved", mirroring how a
human examiner would triage a file), aggregates per-exhibit suspicion
scores into a single weighted verdict, and packages everything for the
report layer.

IMPORTANT, stated plainly: this pipeline performs *signal-level forensic
analysis*. It does not run a trained deepfake classifier (see
classifier/README.md for why, and how to train one). Each exhibit below
is a real, independently-documented forensic technique computed directly
from the file -- not a placeholder and not a model prediction. The
combined score is a heuristic aggregate of these signals, presented with
each exhibit's evidence visible, not a black-box verdict.
"""
from __future__ import annotations

import os
import time
from dataclasses import dataclass, field
from typing import Any

from . import metadata, ela, frequency, noise

# (exhibit_id, label, module, weight)
EXHIBIT_SEQUENCE = [
    ("A", "Metadata & Container Analysis", metadata, 0.20),
    ("B", "Error Level Analysis", ela, 0.25),
    ("C", "Frequency-Domain Analysis", frequency, 0.30),
    ("D", "Noise Residual Consistency", noise, 0.25),
]

VERDICT_THRESHOLDS = [
    (0.30, "clean", "No significant indicators detected"),
    (0.55, "caution", "Some indicators present -- inconclusive, warrants closer review"),
    (1.01, "flagged", "Multiple indicators present -- recommend expert review"),
]


@dataclass
class ExhibitOutcome:
    exhibit_id: str
    label: str
    weight: float
    score: float
    detail: dict[str, Any]
    error: str | None = None


@dataclass
class PipelineResult:
    image_path: str
    exhibits: list[ExhibitOutcome] = field(default_factory=list)
    overall_score: float = 0.0
    verdict: str = "clean"
    verdict_label: str = ""
    elapsed_seconds: float = 0.0
    classifier: dict[str, Any] | None = None

    def to_dict(self) -> dict:
        return {
            "image_path": self.image_path,
            "exhibits": [
                {
                    "exhibit_id": e.exhibit_id,
                    "label": e.label,
                    "weight": e.weight,
                    "score": round(e.score, 4),
                    "detail": e.detail,
                    "error": e.error,
                }
                for e in self.exhibits
            ],
            "overall_score": round(self.overall_score, 4),
            "verdict": self.verdict,
            "verdict_label": self.verdict_label,
            "elapsed_seconds": round(self.elapsed_seconds, 3),
            "classifier": self.classifier,
        }


def _verdict_for(score: float) -> tuple[str, str]:
    for ceiling, name, label in VERDICT_THRESHOLDS:
        if score < ceiling:
            return name, label
    return "flagged", "Multiple indicators present -- recommend expert review"


def run_pipeline(image_path: str, artifact_dir: str | None = None, run_classifier: bool = True) -> PipelineResult:
    """
    Run the full forensic exhibit sequence against a single image.

    artifact_dir, if given, is where visualization maps (ELA heatmap,
    FFT spectrum, noise map) get written -- the caller (CLI or web app)
    is responsible for serving/displaying them.
    """
    start = time.time()
    if artifact_dir:
        os.makedirs(artifact_dir, exist_ok=True)

    result = PipelineResult(image_path=image_path)
    weighted_sum = 0.0
    weight_total = 0.0

    for exhibit_id, label, module, weight in EXHIBIT_SEQUENCE:
        try:
            kwargs: dict[str, Any] = {}
            if module is not metadata and artifact_dir:
                fname = f"exhibit_{exhibit_id}_{module.__name__.split('.')[-1]}.png"
                kwargs["save_map_path"] = os.path.join(artifact_dir, fname)
            outcome = module.analyze(image_path, **kwargs)
            detail = outcome.to_dict()
            score = float(detail.get("score", 0.0))
            result.exhibits.append(ExhibitOutcome(exhibit_id, label, weight, score, detail))
            weighted_sum += score * weight
            weight_total += weight
        except Exception as exc:  # surface failures as evidence, don't crash the whole exam
            result.exhibits.append(ExhibitOutcome(exhibit_id, label, weight, 0.0, {}, error=str(exc)))

    result.overall_score = weighted_sum / weight_total if weight_total else 0.0

    # Optional trained classifier exhibit (Exhibit E). Gracefully no-ops
    # if no trained weights are present -- see classifier/infer.py.
    if run_classifier:
        try:
            from classifier import infer as classifier_infer
            cls_result = classifier_infer.predict(image_path)
            result.classifier = cls_result
            if cls_result and cls_result.get("available"):
                # Blend in the classifier's score as an additional weighted exhibit.
                cls_score = float(cls_result.get("fake_probability", 0.0))
                result.exhibits.append(ExhibitOutcome(
                    "E", "Learned Classifier (FaceForensics++/DFDC/Celeb-DF)",
                    0.35, cls_score, cls_result,
                ))
                weighted_sum += cls_score * 0.35
                weight_total += 0.35
                result.overall_score = weighted_sum / weight_total
        except Exception as exc:
            result.classifier = {"available": False, "reason": str(exc)}

    result.verdict, result.verdict_label = _verdict_for(result.overall_score)
    result.elapsed_seconds = time.time() - start
    return result
