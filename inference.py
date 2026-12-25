"""Inference contract for the selected SatelliteLens run (6d27eefb03d71058)."""
from __future__ import annotations
import base64
import hashlib
import io
import json
import threading
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

MODELS = ("MobileNetV2", "EfficientNetB0", "ResNet50")
CLASSES = ("cloudy", "desert", "green_area", "water")
DISPLAY = ("Cloudy", "Desert", "Green area", "Water")
RUN_ID = "6d27eefb03d71058"
SOURCE_SIZE = 64
INPUT_SIZE = 160
MAX_PIXELS = 20_000_000

class ModelUnavailable(RuntimeError):
    """An export is missing or incompatible."""

class InvalidImage(ValueError):
    """The supplied bytes are not a supported image."""

def decode_rgb(data: bytes):
    try:
        with Image.open(io.BytesIO(data)) as im:
            if im.format not in ("JPEG", "PNG", "WEBP", "BMP", "TIFF"):
                raise InvalidImage("Unsupported image format.")
            w, h = im.size
            if w < 1 or h < 1 or w * h > MAX_PIXELS:
                raise InvalidImage("Image exceeds 20 million pixels.")
            im = ImageOps.exif_transpose(im).convert("RGB")
            dimensions = im.size
            return im.resize((SOURCE_SIZE, SOURCE_SIZE), Image.Resampling.LANCZOS), dimensions
    except InvalidImage:
        raise
    except (UnidentifiedImageError, OSError, ValueError, Image.DecompressionBombError) as exc:
        raise InvalidImage("Image cannot be decoded.") from exc

class SatellitePredictor:
    """Lazy-load one verified Keras model at a time to limit RAM."""
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self._lock = threading.RLock()
        self._name = None
        self._model = None
        self._tf = None

    def _metadata(self):
        path = self.model_dir / "model_metadata.json"
        if not path.is_file():
            raise ModelUnavailable("Place model_metadata.json from the training run in the models folder.")
        try:
            meta = json.loads(path.read_text(encoding="utf-8"))
            valid = (tuple(meta["class_names"]) == CLASSES
                     and meta["source_size"] == SOURCE_SIZE
                     and meta["input_size"] == INPUT_SIZE
                     and meta["run_id"] == RUN_ID)
            if not valid:
                raise ValueError("Unexpected training contract.")
            for name in MODELS:
                entry = meta["models"][name]
                if entry["file"] != name + ".keras" or entry.get("stage") != "finetune":
                    raise ValueError("Unexpected export file or stage.")
            return meta
        except (OSError, ValueError, KeyError, TypeError) as exc:
            raise ModelUnavailable("Incompatible metadata. Use the original metadata for the selected run.") from exc

    def status(self):
        try:
            self._metadata()
            meta_ok, message = True, "Metadata verified"
        except ModelUnavailable as exc:
            meta_ok, message = False, str(exc)
        models = {name: {"available": bool(meta_ok and (self.model_dir / (name + ".keras")).is_file()),
                         "file": name + ".keras"} for name in MODELS}
        return {"metadata_ok": meta_ok, "message": message, "models": models,
                "loaded": self._name, "run_id": RUN_ID}

    def _load(self, name):
        if name not in MODELS:
            raise ModelUnavailable("Unknown architecture.")
        meta = self._metadata()
        path = self.model_dir / (name + ".keras")
        if not path.is_file():
            raise ModelUnavailable(f"Missing {path.name}. Copy the exported model into models/.")
        if self._model is not None and self._name == name:
            return self._model
        expected = meta["models"][name].get("sha256")
        if expected:
            with path.open("rb") as f:
                actual = hashlib.file_digest(f, "sha256").hexdigest()
            if actual != expected:
                raise ModelUnavailable(f"Checksum mismatch for {path.name}. Copy the unmodified export.")
        try:
            import tensorflow as tf
        except ImportError as exc:
            raise ModelUnavailable("TensorFlow is not installed. Install requirements.txt.") from exc
        # Clear the previous model before loading the next architecture.
        self._model = None
        self._name = None
        tf.keras.backend.clear_session()
        try:
            model = tf.keras.models.load_model(path, compile=False, safe_mode=True)
            if tuple(model.input_shape[1:]) != (INPUT_SIZE, INPUT_SIZE, 3) or model.output_shape[-1] != 4:
                raise ValueError("Incompatible model shape.")
        except Exception as exc:
            raise ModelUnavailable(f"Unable to load {name}. Verify TensorFlow version and the model export.") from exc
        self._tf, self._model, self._name = tf, model, name
        return model

    def predict_many(self, images: list, name: str) -> list[list[float]]:
        if not images:
            return []
        import numpy as np
        with self._lock:
            model = self._load(name)
            tf = self._tf
            out = []
            for start in range(0, len(images), 16):
                raw = np.stack([np.asarray(im) for im in images[start:start+16]])
                x = self._prepare(raw, name)
                p = np.asarray(model(x, training=False).numpy(), dtype=float)
                if p.shape != (len(raw), len(CLASSES)) or not np.isfinite(p).all():
                    raise ModelUnavailable("Invalid model output.")
                if (p < -1e-6).any() or (p > 1.000001).any() or not np.allclose(p.sum(axis=1), 1.0, atol=1e-3):
                    raise ModelUnavailable("Model output is not a valid four-class probability distribution.")
                out.extend(p.tolist())
            return out


    def _prepare(self, raw, name):
        """The same architecture-specific contract as the exported notebook."""
        tf = self._tf
        x = tf.image.resize(raw, (INPUT_SIZE, INPUT_SIZE), method="bilinear", antialias=True)
        x = tf.cast(x, tf.float32)
        if name == "MobileNetV2":
            return tf.keras.applications.mobilenet_v2.preprocess_input(x)
        if name == "ResNet50":
            return tf.keras.applications.resnet50.preprocess_input(x)
        if name == "EfficientNetB0":
            return x
        raise ModelUnavailable("Unknown architecture.")

    def explain(self, image, name, class_index):
        """Grad-CAM on the final spatial backbone tensor; target is predicted class logit.

        Export topology is backbone(include_top=False) -> classifier GAP/Dropout/Dense softmax.
        The pre-softmax logit avoids vanishing gradients from saturated softmax.
        All rendering is based on the standardized RGB input, not invented masks.
        """
        import numpy as np
        if class_index not in range(len(CLASSES)):
            raise ValueError("Invalid explanation target.")
        with self._lock:
            model = self._load(name)
            tf = self._tf
            raw = np.asarray(image)[None, ...]
            x = self._prepare(raw, name)
            display_rgb = tf.image.resize(raw, (INPUT_SIZE, INPUT_SIZE), method="bilinear", antialias=True)
            display_rgb = np.clip(display_rgb.numpy()[0], 0, 255).astype("uint8")
            base = next(layer for layer in model.layers
                        if isinstance(layer, tf.keras.Model) and layer.name != "classifier")
            head = model.get_layer("classifier")
            last = head.layers[-1]
            if not isinstance(last, tf.keras.layers.Dense):
                raise ValueError("Unexpected classifier layer.")
            with tf.GradientTape() as tape:
                features = tf.cast(base(x, training=False), tf.float32)
                tape.watch(features)
                if len(features.shape) != 4:
                    raise ValueError("Grad-CAM requires spatial feature maps.")
                hidden = features
                for layer in head.layers[:-1]:
                    hidden = layer(hidden, training=False) if isinstance(layer, tf.keras.layers.Dropout) else layer(hidden)
                logits = tf.linalg.matmul(tf.cast(hidden, tf.float32), tf.cast(last.kernel, tf.float32))
                if last.use_bias:
                    logits = logits + tf.cast(last.bias, tf.float32)
                score = logits[0, class_index]
            grads = tape.gradient(score, features)
            if grads is None:
                raise ValueError("Grad-CAM gradient unavailable.")
            weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
            heat = tf.nn.relu(tf.reduce_sum(features * weights, axis=-1))[0]
            heat_np = heat.numpy()
            if not np.isfinite(heat_np).all():
                raise ValueError("Grad-CAM produced non-finite values.")
            peak = float(heat_np.max())
            active = peak > 1e-12
            heat_np = heat_np / peak if active else np.zeros_like(heat_np)
            heat_map = Image.fromarray(np.rint(heat_np * 255).astype("uint8")).resize(
                (INPUT_SIZE, INPUT_SIZE), Image.Resampling.BILINEAR)
            h = np.asarray(heat_map).astype(np.float32) / 255
            # Explicit color scale (dark violet, blue, lime, red).
            stops = np.array([0, .30, .57, .80, 1.0])
            palette = np.array([[28,24,82],[44,80,245],[42,186,195],[206,246,91],[221,48,32]])
            rgb = np.stack([np.interp(h, stops, palette[:, c]) for c in range(3)], axis=-1)
            a = .70 * h[..., None]
            overlay = np.clip(display_rgb * (1-a) + rgb * a, 0, 255).astype("uint8")
            def data_url(pixels):
                buffer = io.BytesIO()
                Image.fromarray(pixels).save(buffer, format="PNG")
                return "data:image/png;base64," + base64.b64encode(buffer.getvalue()).decode("ascii")
            return {"class_name": CLASSES[class_index], "active": active,
                    "original": data_url(display_rgb), "heatmap": data_url(rgb.astype("uint8")),
                    "overlay": data_url(overlay), "feature_width": int(heat_np.shape[1]),
                    "feature_height": int(heat_np.shape[0]),
                    "method": "Grad-CAM (predicted-class logit)"}
