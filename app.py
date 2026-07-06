"""
Flask app -- the actual working interface to the pipeline.

Routes:
    GET  /                 -> evidence-lab UI
    POST /analyze          -> multipart image upload, runs the real pipeline,
                               returns JSON (matches PipelineResult.to_dict())
    GET  /artifacts/<file> -> serves generated visualization maps (ELA/FFT/noise)

Run with:
    python3 app.py
then open http://127.0.0.1:5000
"""
from __future__ import annotations

import os
import uuid

from flask import Flask, jsonify, render_template, request, send_from_directory
from werkzeug.utils import secure_filename

from forensics.pipeline import run_pipeline

APP_ROOT = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(APP_ROOT, "_runtime", "uploads")
ARTIFACT_DIR = os.path.join(APP_ROOT, "_runtime", "artifacts")
ALLOWED_EXT = {"jpg", "jpeg", "png", "bmp", "webp"}
MAX_CONTENT_LENGTH = 20 * 1024 * 1024  # 20 MB

os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(ARTIFACT_DIR, exist_ok=True)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = MAX_CONTENT_LENGTH


def _allowed(filename: str) -> bool:
    return "." in filename and filename.rsplit(".", 1)[1].lower() in ALLOWED_EXT


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/analyze", methods=["POST"])
def analyze():
    if "file" not in request.files:
        return jsonify({"error": "No file part in request."}), 400
    file = request.files["file"]
    if file.filename == "" or not _allowed(file.filename):
        return jsonify({"error": "Unsupported or missing file. Use JPG, PNG, BMP, or WEBP."}), 400

    case_id = uuid.uuid4().hex[:12]
    safe_name = secure_filename(file.filename)
    saved_path = os.path.join(UPLOAD_DIR, f"{case_id}_{safe_name}")
    file.save(saved_path)

    case_artifact_dir = os.path.join(ARTIFACT_DIR, case_id)
    result = run_pipeline(saved_path, artifact_dir=case_artifact_dir, run_classifier=True)
    payload = result.to_dict()

    # Rewrite absolute map paths -> servable URLs under /artifacts/<case_id>/<file>
    for ex in payload["exhibits"]:
        for key in ("ela_map_path", "spectrum_map_path", "noise_map_path"):
            path = ex["detail"].get(key) if isinstance(ex["detail"], dict) else None
            if path:
                fname = os.path.basename(path)
                ex["detail"][key] = f"/artifacts/{case_id}/{fname}"

    payload["case_id"] = case_id
    return jsonify(payload)


@app.route("/artifacts/<case_id>/<filename>")
def artifacts(case_id: str, filename: str):
    directory = os.path.join(ARTIFACT_DIR, secure_filename(case_id))
    return send_from_directory(directory, secure_filename(filename))


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=5000, debug=False)
