# Forensic Analysis Lab

A signal-level image forensics pipeline with an "evidence lab" web UI, a
CLI, and a trainable deepfake-classifier scaffold.

**What's real and working right now, with nothing external required:**
four independent forensic exhibits (metadata/EXIF analysis, error level
analysis, frequency-domain/FFT analysis, noise-residual consistency),
a weighted verdict engine, a Flask web UI, a CLI, and an automated test
suite -- all computed directly from the image you give it.

**What's a scaffold, not a finished product:** a fifth exhibit, a
learned CNN classifier (Exhibit E), ships *untrained*. The architecture,
data loaders for FaceForensics++/DFDC/Celeb-DF, training loop, and
inference path are all real and tested -- there's just no checkpoint,
because training one requires datasets that are individually gated
behind license agreements with their owners, which this sandbox has no
way to obtain on your behalf. See `classifier/README.md` for exactly
what that means and how to train one yourself.

## Quick start

```bash
pip install -r requirements.txt

# CLI
python3 cli.py sample_images/sample_photo.jpg --artifacts out/

# Web UI
python3 app.py
# then open http://127.0.0.1:5000 and drop an image in
```

## What each exhibit actually does

| # | Exhibit | Technique | Needs training data? |
|---|---|---|---|
| A | Metadata & Container Analysis | EXIF parsing, editor/generative-tool software-tag watchlist, EXIF-thumbnail-vs-image mismatch detection | No |
| B | Error Level Analysis | JPEG recompression diffing -- localized high-error regions suggest a different edit history than the rest of the frame | No |
| C | Frequency-Domain Analysis | 2D FFT, radially-averaged power spectrum, power-law fit, peak detection -- flags periodic upsampling artifacts and abnormal spectral falloff | No |
| D | Noise Residual Consistency | Median-filter noise residual, tiled local variance, robust (MAD-based) outlier detection across the frame | No |
| E | Learned Classifier | CNN (from-scratch or ResNet18/EfficientNet-B0 transfer learning) trained on labeled face crops | **Yes** -- ships untrained, see `classifier/README.md` |

Each exhibit returns a 0-1 suspicion score plus the underlying evidence
(numbers, visualizations, plain-language notes) -- not just a verdict.
The pipeline (`forensics/pipeline.py`) combines them with fixed weights
into one overall score and a three-tier verdict: **clean / caution /
flagged**. The weighting is a documented heuristic, not a learned or
calibrated model -- treat the verdict as a triage aid, not a certified
result.

## Project layout

```
forensic-lab/
├── app.py                  Flask web app (evidence-lab UI)
├── cli.py                  Command-line entry point
├── requirements.txt
├── forensics/
│   ├── metadata.py         Exhibit A
│   ├── ela.py               Exhibit B
│   ├── frequency.py         Exhibit C
│   ├── noise.py              Exhibit D
│   ├── pipeline.py            Orchestrator, weighting, verdict
│   └── report.py               Plain-text case-file rendering
├── classifier/
│   ├── model.py             CNN architectures (real, instantiable now)
│   ├── dataset.py            FF++ / DFDC / Celeb-DF manifest builders + frame extraction
│   ├── train.py                Full training loop
│   ├── infer.py                 Inference, graceful no-op without weights
│   ├── face_crop.py              OpenCV Haar-cascade face detector (bundled, no download)
│   ├── weights/                   Empty until you train -- see classifier/README.md
│   └── README.md                   Honest limitations + training walkthrough
├── templates/index.html     Web UI markup
├── static/style.css           Evidence-lab design tokens + layout
├── static/script.js            Upload + render logic
├── tests/test_pipeline.py    Automated tests (all passing)
└── sample_images/              Synthetic test image (no real photos shipped)
```

## Design notes (the web UI)

The visual identity is built around the actual signal-processing
happening underneath rather than generic dashboard styling: a cool
archival-paper surface, monospace instrument readouts for exhibit data,
and a phosphor green/amber/rust verdict system. The header's scanline
sweeps an actual waveform trace while an analysis is running -- a direct
nod to the FFT exhibit rather than a decorative loading spinner.
Exhibit numbering (A-E) is meaningful, not decorative: it's the literal,
fixed sequence the pipeline executes in.

## Honest limitations

- **Exhibits A-D are real, general-purpose forensic signals, not
  certainties.** Each one documents its own known failure modes in its
  module docstring and in the notes it returns at runtime (e.g. ELA is
  unreliable on images that were never JPEG-compressed; FFT analysis can
  be disturbed by heavy social-media recompression; noise-consistency
  checks can false-positive on genuinely complex/textured scenes).
- **The combined score is a heuristic weighted average**, not a
  calibrated probability. Two images with the same overall score can
  have very different underlying evidence -- always read the per-exhibit
  detail, not just the verdict word.
- **Exhibit E ships untrained.** A trained classifier would still only
  generalize as well as its training data covers current manipulation
  techniques -- a known, ongoing limitation in the deepfake-detection
  field broadly, not specific to this implementation.
- **This is not a certified forensic tool.** It's built for learning,
  experimentation, and as a real starting point for more rigorous work
  -- not for legal, medical, or other high-stakes determinations on its
  own.

## Tests

```bash
python3 tests/test_pipeline.py
# or, with pytest installed:
python3 -m pytest tests/ -v
```

All six tests pass as shipped, covering each exhibit independently, the
full pipeline end-to-end, and graceful handling of a corrupt/unreadable
input file.
