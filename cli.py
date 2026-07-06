#!/usr/bin/env python3
"""
Command-line entry point.

    python3 cli.py path/to/image.jpg
    python3 cli.py path/to/image.jpg --json
    python3 cli.py path/to/image.jpg --artifacts out_dir/
"""
from __future__ import annotations

import argparse
import json
import sys

from forensics.pipeline import run_pipeline
from forensics.report import render_text_report


def main():
    p = argparse.ArgumentParser(description="Run the forensic exhibit sequence against an image.")
    p.add_argument("image", help="Path to the image file to analyze.")
    p.add_argument("--json", action="store_true", help="Print machine-readable JSON instead of the text case file.")
    p.add_argument("--artifacts", default=None, help="Directory to write visualization maps (ELA/FFT/noise) into.")
    p.add_argument("--no-classifier", action="store_true", help="Skip the learned-classifier exhibit even if weights are present.")
    args = p.parse_args()

    result = run_pipeline(args.image, artifact_dir=args.artifacts, run_classifier=not args.no_classifier)

    if args.json:
        print(json.dumps(result.to_dict(), indent=2))
    else:
        print(render_text_report(result))

    sys.exit(0 if result.verdict != "flagged" else 1)


if __name__ == "__main__":
    main()
