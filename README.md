# Forensic Analysis Lab

A signal-level image forensics pipeline with an "evidence lab" web UI, a CLI, and a trainable deepfake-classifier scaffold.

## What's real and working

Four independent forensic exhibits, computed directly from the image you give it, no external data required:

- **A — Metadata & Container Analysis**: EXIF parsing, editor/generative-tool signature checks, EXIF-thumbnail-vs-image mismatch detection
- **B — Error Level Analysis**: JPEG recompression diffing to surface localized edit regions
- **C — Frequency-Domain Analysis**: FFT power-spectrum fit, flags periodic upsampling artifacts
- **D — Noise Residual Consistency**: tiled, outlier-based noise-texture analysis for splicing

These feed a weighted verdict engine (clean / caution / flagged), exposed through a Flask web UI, a CLI, and a passing automated test suite. The UI's design ties directly to the underlying math: a header scanline sweeps an actual waveform trace while the FFT exhibit runs.

## What's a scaffold, not a finished product

**Exhibit E**, a learned CNN classifier, ships *untrained*. The architecture, data loaders for FaceForensics++/DFDC/Celeb-DF, training loop, and inference path are all real and tested — there's just no checkpoint, since training one needs datasets gated behind individual license agreements with their owners. See `classifier/README.md` for how to train your own.

## Quick start

```bash
pip install -r requirements.txt
python3 cli.py sample_images/sample_photo.jpg --artifacts out/
python3 app.py   # then open http://127.0.0.1:5000
```

## Honest limitations

Each exhibit is a real, general-purpose signal — not a certainty, and each documents its own known failure modes. The combined score is a documented heuristic weighting, not a calibrated probability. This is not a certified forensic tool; treat its output as a triage aid for learning and experimentation, not as the sole basis for legal, medical, or other high-stakes decisions.

Run `python3 tests/test_pipeline.py` to verify everything still passes — six tests, covering each exhibit individually plus the full pipeline end-to-end.
