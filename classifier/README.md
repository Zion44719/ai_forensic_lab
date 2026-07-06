# Classifier module (Exhibit E)

## What this is, plainly

This is a **trainable scaffold**, not a pretrained deepfake detector. Three
files do real, tested work:

| File | What it does |
|---|---|
| `model.py` | Defines a from-scratch CNN (`SimpleForensicCNN`) and a transfer-learning wrapper around ResNet18/EfficientNet-B0 (`BackboneClassifier`). Both construct and run a forward pass right now -- verified by `python3 classifier/model.py`. |
| `dataset.py` | Understands the **actual published directory layout** of FaceForensics++, DFDC, and Celeb-DF, extracts labeled face crops from their raw videos via OpenCV + a bundled Haar-cascade face detector, and exposes a standard `torch.utils.data.Dataset` over the result. |
| `train.py` | A complete training loop -- train/val split, Adam, cross-entropy, checkpointing on best val accuracy, history logging. Smoke-tested end-to-end on synthetic data (see below). |
| `infer.py` | Loads a checkpoint and predicts on a single image. **If no checkpoint exists, it returns `{"available": False, "reason": ...}` instead of crashing or faking a result** -- this is how `forensics/pipeline.py` decides whether to include Exhibit E at all. |

## Why there's no trained checkpoint included

Three reasons, all structural to this environment, not corners cut for
convenience:

1. **The datasets are gated.** FaceForensics++, DFDC, and Celeb-DF all
   require you to individually register and agree to the dataset
   owners' license terms before you can download them. There's no
   "open mirror" that would be appropriate to pull from automatically,
   and doing so would also bypass the consent/usage terms those
   datasets are released under.
2. **No general internet access in this sandbox.** It can reach PyPI
   (for installing `torch`/`torchvision`, which it did, successfully)
   but not arbitrary hosts -- so even if weights were redistributable,
   this environment can't fetch them. It also means
   `BackboneClassifier(pretrained=True)` will raise an error here
   (ImageNet weights download from `download.pytorch.org`), though it
   will work normally on a machine with regular internet access.
3. **Training takes real compute.** A useful FF++/DFDC-scale run is a
   multi-GPU-hours-to-days job. That's true even with full data and
   internet access -- it's not something to fake with a placeholder
   checkpoint.

So: the pipeline ships with Exhibits A-D fully functional (real
signal-level forensics, no model needed), and Exhibit E wired up and
ready, reporting itself honestly as unavailable until you train it.

## How to actually train it

1. **Get the data**, on your own machine, after agreeing to each
   dataset's terms:
   - FaceForensics++: https://github.com/ondyari/FaceForensics
   - DFDC: https://ai.meta.com/datasets/dfdc/
   - Celeb-DF: https://github.com/yuezunli/celeb-deepfakeforensics

2. **Extract labeled face crops** using the manifest builders in
   `dataset.py`, which already understand each dataset's layout:

   ```python
   from classifier.dataset import build_ffpp_manifest, build_dfdc_manifest, build_celebdf_manifest, extract_frames

   manifest = build_ffpp_manifest("/path/to/FaceForensics++")
   # or build_dfdc_manifest("/path/to/dfdc") / build_celebdf_manifest("/path/to/Celeb-DF")

   extract_frames(manifest, output_dir="/path/to/extracted_faces", frames_per_video=10)
   ```

   This walks every video, samples evenly-spaced frames, runs face
   detection, and writes `extracted_faces/real/*.jpg` and
   `extracted_faces/fake/*.jpg`. You can call this once per dataset
   into the same `output_dir` to combine all three.

3. **Train:**

   ```bash
   python3 -m classifier.train \
     --data-root /path/to/extracted_faces \
     --architecture simple_cnn \
     --epochs 20 \
     --batch-size 64 \
     --out classifier/weights/model.pt
   ```

   Swap `--architecture resnet18` (or `efficientnet_b0`) and add
   `--pretrained` for transfer learning, **on a machine with normal
   internet access**.

4. **Done.** Drop the resulting `model.pt` at `classifier/weights/model.pt`
   (the default path `infer.py` checks) and Exhibit E activates
   automatically the next time the pipeline runs -- no code changes
   needed.

## Honest limitations of this approach, even once trained

- A classifier trained on FF++/DFDC/Celeb-DF learns the artifacts of
  *the manipulation methods present in those datasets at the time they
  were built*. It will generalize imperfectly to newer generation
  techniques it never saw in training -- this is a well-documented,
  ongoing problem in the deepfake-detection literature, not specific to
  this implementation.
- The bundled Haar-cascade face detector (`face_crop.py`) is fast and
  dependency-free but will miss profile angles, small/occluded faces,
  and low-light frames that a modern DNN-based detector would catch.
  Frames where no face is detected fall back to classifying the full
  frame, which `infer.py` flags explicitly in its output rather than
  silently treating it as a normal face-crop prediction.
- A single-image classifier score is one signal, not a verdict. Treat
  it the same way the rest of this pipeline treats every exhibit: as
  evidence to weigh alongside the others, not a certified result.
