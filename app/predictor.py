"""Loads the trained Keras model and produces predictions + Grad-CAM heatmaps."""
import json
import os
from pathlib import Path

import numpy as np

from .imaging import decode_image, overlay_heatmap, to_png_base64

MODEL_DIR = Path(os.environ.get("MODEL_DIR", Path(__file__).resolve().parent.parent / "models"))
MODEL_PATH = MODEL_DIR / "best_model.keras"
CONFIG_PATH = MODEL_DIR / "model_config.json"

DEFAULT_CONFIG = {
    "model_name": "unknown",
    "class_names": ["NORMAL", "PNEUMONIA"],
    "image_size": [224, 224],
    "preprocessing": "resnet50",
    "threshold": 0.5,
}


class Predictor:
    def __init__(self, model_path: Path = MODEL_PATH, config_path: Path = CONFIG_PATH):
        import tensorflow as tf  # imported lazily: heavy, and not needed for tests

        self.tf = tf
        self.config = dict(DEFAULT_CONFIG)
        if config_path.exists():
            self.config.update(json.loads(config_path.read_text(encoding="utf-8")))
        self.model = tf.keras.models.load_model(model_path, compile=False)
        self.size = tuple(self.config["image_size"])
        self.threshold = float(self.config["threshold"])

    def _load_for_model(self, data: bytes) -> np.ndarray:
        """Decode + resize exactly like tf.keras.utils.image_dataset_from_directory did in training
        (tf.io.decode_image, then bilinear tf.image.resize without antialiasing). PIL's resize
        antialiases, which shifts the input distribution enough to change predictions."""
        tf = self.tf
        img = tf.io.decode_image(data, channels=3, expand_animations=False)
        return tf.image.resize(img, self.size, method="bilinear").numpy()

    def _preprocess(self, rgb: np.ndarray) -> np.ndarray:
        x = rgb[None].astype(np.float32)
        if self.config["preprocessing"] == "resnet50":
            from tensorflow.keras.applications.resnet50 import preprocess_input
            x = preprocess_input(x)
        return x

    def _gradcam(self, x: np.ndarray) -> tuple[float, np.ndarray]:
        """Same algorithm as the notebook. Returns (probability, heatmap in [0, 1])."""
        tf, model = self.tf, self.model
        x = tf.convert_to_tensor(x)
        nested = [l for l in model.layers
                  if isinstance(l, tf.keras.Model) and l.name != "augmentation"]
        with tf.GradientTape() as tape:
            if nested:  # transfer-learning model: use the backbone's output feature map
                base = nested[0]
                feats = base(x, training=False)
                tape.watch(feats)
                y = feats
                for layer in model.layers[model.layers.index(base) + 1:]:
                    y = layer(y, training=False)
            else:       # custom CNN: use the last Conv2D layer
                last_conv = [l for l in model.layers
                             if isinstance(l, tf.keras.layers.Conv2D)][-1]
                grad_model = tf.keras.Model(model.inputs, [last_conv.output, model.output])
                feats, y = grad_model(x, training=False)
            score = y[:, 0]
        grads = tape.gradient(score, feats)
        weights = tf.reduce_mean(grads, axis=(1, 2), keepdims=True)
        cam = tf.nn.relu(tf.reduce_sum(weights * feats, axis=-1))[0]
        cam = cam / (tf.reduce_max(cam) + 1e-8)
        cam = tf.image.resize(cam[..., None], self.size)[..., 0].numpy()
        return float(score[0]), cam

    def predict(self, data: bytes) -> dict:
        rgb = decode_image(data, self.size)  # validates the upload; used for the overlay only
        prob, cam = self._gradcam(self._preprocess(self._load_for_model(data)))
        is_pneumonia = prob >= self.threshold
        return {
            "label": self.config["class_names"][int(is_pneumonia)],
            "probability_pneumonia": round(prob, 4),
            "threshold": self.threshold,
            "model_name": self.config["model_name"],
            "gradcam_png": to_png_base64(overlay_heatmap(rgb, cam)),
        }
