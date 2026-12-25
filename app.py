from __future__ import annotations
import io
import json
import os
import zipfile
from pathlib import Path, PurePosixPath

from flask import Flask, jsonify, render_template, request
from werkzeug.exceptions import RequestEntityTooLarge
from inference import SatellitePredictor, InvalidImage, ModelUnavailable, MODELS, CLASSES, DISPLAY, decode_rgb

ROOT = Path(__file__).resolve().parent
MAX_FILES = 100
MAX_FILE = 15 * 1024 * 1024
MAX_TOTAL = 100 * 1024 * 1024
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff"}
SAMPLES = json.loads((ROOT / "static/samples/manifest.json").read_text(encoding="utf-8"))
SAMPLE_BY_ID = {s["id"]: s for s in SAMPLES}

def label_for(probs):
    j = max(range(len(CLASSES)), key=probs.__getitem__)
    return {"class_index": j, "class_name": CLASSES[j], "label": DISPLAY[j],
            "confidence": probs[j], "probabilities": {c: p for c, p in zip(CLASSES, probs)}}

def sample_bytes(sample_id):
    if sample_id not in SAMPLE_BY_ID:
        raise ValueError("Unknown sample ID.")
    s = SAMPLE_BY_ID[sample_id]
    return s["name"], (ROOT / "static/samples" / s["asset"]).read_bytes()

def read_bounded(stream, limit=MAX_FILE):
    data = stream.read(limit + 1)
    if len(data) > limit:
        raise ValueError("File exceeds the configured size limit.")
    return data

def clean_name(name):
    return PurePosixPath((name or "image").replace("\\", "/")).name[:250]

def expand_batch(files, sample_ids):
    """Read bounded archive members directly, without extracting to disk."""
    candidates = []
    total = 0
    def add(name, data=None, error=None):
        nonlocal total
        if len(candidates) >= MAX_FILES:
            raise ValueError(f"Batch limit: {MAX_FILES} images.")
        if data is not None:
            total += len(data)
            if total > MAX_TOTAL:
                raise ValueError("Total uncompressed batch size exceeds 100 MB.")
        candidates.append((clean_name(name), data, error))
    for sid in sample_ids:
        name, data = sample_bytes(sid)
        add(name, data)
    for upload in files:
        filename = clean_name(upload.filename)
        if filename.lower().endswith(".zip"):
            try:
                raw = read_bounded(upload.stream, MAX_TOTAL)
                with zipfile.ZipFile(io.BytesIO(raw)) as archive:
                    members = [m for m in archive.infolist() if not m.is_dir()
                               and not m.filename.startswith("__MACOSX/")
                               and not PurePosixPath(m.filename).name.startswith(".")
                               and PurePosixPath(m.filename).suffix.lower() in IMAGE_EXTS]
                    if not members:
                        raise ValueError("ZIP contains no supported image files.")
                    if len(members) + len(candidates) > MAX_FILES:
                        raise ValueError(f"Batch limit: {MAX_FILES} images.")
                    if sum(m.file_size for m in members) + total > MAX_TOTAL:
                        raise ValueError("Total uncompressed batch size exceeds 100 MB.")
                    for member in members:
                        if member.file_size > MAX_FILE:
                            add(member.filename, error="Image exceeds 15 MB.")
                            continue
                        try:
                            with archive.open(member) as reader:
                                data = read_bounded(reader)
                            add(member.filename, data)
                        except (RuntimeError, OSError, ValueError, zipfile.BadZipFile, NotImplementedError):
                            add(member.filename, error="Unable to read ZIP member.")
            except (zipfile.BadZipFile, OSError) as exc:
                raise ValueError("Invalid ZIP archive.") from exc
        else:
            try:
                data = read_bounded(upload.stream)
            except ValueError as exc:
                add(filename, error=str(exc))
                continue
            add(filename, data)
    return candidates

def create_app(predictor=None):
    app = Flask(__name__)
    app.config["MAX_CONTENT_LENGTH"] = 110 * 1024 * 1024
    predictor = predictor or SatellitePredictor(Path(os.environ.get("SATELLITELENS_MODEL_DIR", ROOT / "models")))

    def error(message, status=400):
        return jsonify(error=message), status

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        return error("Upload exceeds 110 MB.", 413)

    @app.get("/")
    def index():
        return render_template("index.html")

    @app.get("/api/models")
    def model_status():
        return jsonify(predictor.status())

    @app.get("/api/health")
    def health():
        return jsonify(status="ok", inference="keras", models=predictor.status())

    @app.post("/api/predict")
    def predict():
        name = request.form.get("model")
        if name not in MODELS:
            return error("Choose a valid model.")
        file = request.files.get("image")
        sid = request.form.get("sample_id")
        if bool(file) == bool(sid):
            return error("Provide exactly one image or sample.")
        try:
            filename, data = sample_bytes(sid) if sid else (clean_name(file.filename), read_bounded(file.stream))
            im, (width, height) = decode_rgb(data)
            probs = predictor.predict_many([im], name)[0]
            prediction = label_for(probs)
            payload = dict(filename=filename, width=width, height=height, model=name, **prediction)
            if request.form.get("explain") == "1":
                try:
                    payload["gradcam"] = predictor.explain(im, name, prediction["class_index"])
                except Exception:
                    # A failed explanation must not silently break a valid classification.
                    app.logger.exception("Grad-CAM failed for %s", name)
                    payload["gradcam_error"] = "Grad-CAM unavailable. Check the server log; the prediction remains valid."
            return jsonify(payload)
        except (InvalidImage, ValueError) as exc:
            return error(str(exc))
        except ModelUnavailable as exc:
            return error(str(exc), 503)
        except Exception:
            app.logger.exception("Single prediction failed")
            return error("Unexpected inference error. Check the terminal log.", 500)

    @app.post("/api/batch")
    def batch():
        name = request.form.get("model")
        if name not in MODELS:
            return error("Choose a valid model.")
        try:
            candidates = expand_batch(request.files.getlist("images"), request.form.getlist("sample_ids"))
            if not candidates:
                return error("Add at least one image or ZIP.")
            results, valid_images, valid_rows = [], [], []
            for filename, data, issue in candidates:
                row = {"filename": filename, "model": name}
                if issue:
                    row["error"] = issue
                else:
                    try:
                        im, (w, h) = decode_rgb(data)
                        row.update(width=w, height=h)
                        valid_images.append(im)
                        valid_rows.append(row)
                    except InvalidImage as exc:
                        row["error"] = str(exc)
                results.append(row)
            if valid_images:
                for row, probs in zip(valid_rows, predictor.predict_many(valid_images, name)):
                    row.update(label_for(probs))
            return jsonify(model=name, total=len(results), succeeded=len(valid_rows),
                           failed=len(results)-len(valid_rows), results=results)
        except ValueError as exc:
            return error(str(exc))
        except ModelUnavailable as exc:
            return error(str(exc), 503)
        except Exception:
            app.logger.exception("Batch prediction failed")
            return error("Unexpected inference error. Check the terminal log.", 500)

    return app

app = create_app()

if __name__ == "__main__":
    # Local development. Production: use a WSGI server, not Flask's dev server.
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False, threaded=True)
