"""Image helpers that do not depend on TensorFlow (so they are cheap to test)."""
import base64
import io

import numpy as np
from PIL import Image, UnidentifiedImageError


class InvalidImageError(ValueError):
    pass


def decode_image(data: bytes, size: tuple[int, int]) -> np.ndarray:
    """Decode uploaded bytes into a float32 RGB array of shape (H, W, 3) with values 0-255."""
    try:
        with Image.open(io.BytesIO(data)) as img:
            img = img.convert("RGB").resize(size, Image.BILINEAR)
            return np.asarray(img, dtype=np.float32)
    except (UnidentifiedImageError, OSError) as exc:
        raise InvalidImageError("ไฟล์นี้ไม่ใช่ภาพที่อ่านได้") from exc


def jet_colormap(values: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB (0-255) with the classic 'jet' colormap."""
    v = np.clip(values, 0.0, 1.0)
    r = np.clip(1.5 - np.abs(4 * v - 3), 0, 1)
    g = np.clip(1.5 - np.abs(4 * v - 2), 0, 1)
    b = np.clip(1.5 - np.abs(4 * v - 1), 0, 1)
    return (np.stack([r, g, b], axis=-1) * 255).astype(np.uint8)


def overlay_heatmap(rgb: np.ndarray, heatmap: np.ndarray, alpha: float = 0.4) -> np.ndarray:
    """Blend a (H, W) heatmap in [0, 1] over an (H, W, 3) RGB image."""
    colored = jet_colormap(heatmap).astype(np.float32)
    blended = (1 - alpha) * rgb.astype(np.float32) + alpha * colored
    return np.clip(blended, 0, 255).astype(np.uint8)


def to_png_base64(rgb: np.ndarray) -> str:
    buf = io.BytesIO()
    Image.fromarray(rgb.astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")
