"""
Basic test suite.

    cd forensic-lab
    python3 -m pytest tests/ -v
    # or, with no pytest installed:
    python3 tests/test_pipeline.py
"""
import os
import shutil
import sys
import tempfile

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from forensics import metadata, ela, frequency, noise, pipeline  # noqa: E402


def _make_test_image(path: str, seed: int = 0):
    rng = np.random.default_rng(seed)
    h, w = 240, 320
    y, x = np.mgrid[0:h, 0:w]
    base = (120 + 50 * np.sin(x / 30.0) + 30 * np.cos(y / 45.0)).astype(np.float32)
    img = np.stack([base, base * 0.9 + 15, base * 0.8 + 30], axis=-1)
    img += rng.normal(0, 5, img.shape)
    img = np.clip(img, 0, 255).astype(np.uint8)
    Image.fromarray(img).save(path, quality=90)


def test_metadata_no_exif():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        _make_test_image(p)
        result = metadata.analyze(p)
        assert result.exif_present is False
        assert 0.0 <= result.score <= 1.0
        assert any("EXIF" in f.label for f in result.findings)


def test_ela_runs_and_writes_map():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        map_path = os.path.join(d, "ela.png")
        _make_test_image(p)
        result = ela.analyze(p, save_map_path=map_path)
        assert 0.0 <= result.score <= 1.0
        assert os.path.exists(map_path)


def test_frequency_runs_and_writes_map():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        map_path = os.path.join(d, "fft.png")
        _make_test_image(p)
        result = frequency.analyze(p, save_map_path=map_path)
        assert 0.0 <= result.score <= 1.0
        assert os.path.exists(map_path)
        assert np.isfinite(result.power_law_exponent)


def test_noise_runs_and_writes_map():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        map_path = os.path.join(d, "noise.png")
        _make_test_image(p)
        result = noise.analyze(p, save_map_path=map_path)
        assert 0.0 <= result.score <= 1.0
        assert os.path.exists(map_path)


def test_pipeline_end_to_end_no_classifier_weights():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "t.jpg")
        artifacts = os.path.join(d, "artifacts")
        _make_test_image(p)
        result = pipeline.run_pipeline(p, artifact_dir=artifacts, run_classifier=True)
        assert len(result.exhibits) == 4  # A-D always run; E only if weights exist
        assert result.verdict in ("clean", "caution", "flagged")
        assert 0.0 <= result.overall_score <= 1.0
        assert result.classifier is not None
        assert result.classifier.get("available") is False  # no weights shipped


def test_pipeline_handles_corrupt_file_gracefully():
    with tempfile.TemporaryDirectory() as d:
        p = os.path.join(d, "not_an_image.jpg")
        with open(p, "wb") as f:
            f.write(b"this is not image data")
        result = pipeline.run_pipeline(p, run_classifier=False)
        # Every exhibit should report an error rather than raise.
        assert all(ex.error is not None for ex in result.exhibits)


if __name__ == "__main__":
    tests = [v for k, v in list(globals().items()) if k.startswith("test_")]
    passed, failed = 0, 0
    for t in tests:
        try:
            t()
            print(f"PASS  {t.__name__}")
            passed += 1
        except AssertionError as e:
            print(f"FAIL  {t.__name__}: {e}")
            failed += 1
    print(f"\n{passed} passed, {failed} failed")
    sys.exit(1 if failed else 0)
