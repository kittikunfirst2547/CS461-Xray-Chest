"""API tests that run without TensorFlow by swapping in a fake predictor."""
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from app import main
from app.imaging import decode_image, jet_colormap, overlay_heatmap, to_png_base64


class FakePredictor:
    """Uses the real image helpers, replaces only the model call."""

    def predict(self, data: bytes) -> dict:
        rgb = decode_image(data, (224, 224))
        prob = float(rgb.mean() / 255)               # brighter image → higher "probability"
        cam = np.linspace(0, 1, 224 * 224).reshape(224, 224)
        return {
            "label": "PNEUMONIA" if prob >= 0.5 else "NORMAL",
            "probability_pneumonia": round(prob, 4),
            "threshold": 0.5,
            "model_name": "fake",
            "gradcam_png": to_png_base64(overlay_heatmap(rgb, cam)),
        }


@pytest.fixture
def client():
    main.app.dependency_overrides[main.get_predictor] = lambda: FakePredictor()
    yield TestClient(main.app)
    main.app.dependency_overrides.clear()


def png_bytes(value: int, mode="L", size=(300, 260)) -> bytes:
    buf = io.BytesIO()
    Image.new(mode, size, value).save(buf, format="PNG")
    return buf.getvalue()


def test_index_served(client):
    r = client.get("/")
    assert r.status_code == 200
    assert "X-ray" in r.text


def test_health(client):
    r = client.get("/api/health")
    assert r.status_code == 200 and r.json()["status"] == "ok"


@pytest.mark.parametrize("value,label", [(230, "PNEUMONIA"), (20, "NORMAL")])
def test_predict_returns_label_and_heatmap(client, value, label):
    r = client.post("/api/predict", files={"file": ("x.png", png_bytes(value), "image/png")})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["label"] == label
    assert body["filename"] == "x.png"
    heat = Image.open(io.BytesIO(__import__("base64").b64decode(body["gradcam_png"])))
    assert heat.size == (224, 224)


def test_rejects_wrong_content_type(client):
    r = client.post("/api/predict", files={"file": ("a.txt", b"hello", "text/plain")})
    assert r.status_code == 415


def test_rejects_corrupt_image(client):
    r = client.post("/api/predict", files={"file": ("bad.png", b"not an image", "image/png")})
    assert r.status_code == 400


def test_rejects_oversized_upload(client):
    big = b"\x00" * (main.MAX_UPLOAD_BYTES + 1)
    r = client.post("/api/predict", files={"file": ("big.png", big, "image/png")})
    assert r.status_code == 413


def test_missing_model_gives_503(tmp_path, monkeypatch):
    monkeypatch.setattr(main, "MODEL_PATH", tmp_path / "missing.keras")
    r = TestClient(main.app).post(
        "/api/predict", files={"file": ("x.png", png_bytes(100), "image/png")})
    assert r.status_code == 503


def test_decode_grayscale_becomes_rgb():
    arr = decode_image(png_bytes(128, mode="L"), (224, 224))
    assert arr.shape == (224, 224, 3) and arr.dtype == np.float32


def test_jet_colormap_endpoints():
    lo, hi = jet_colormap(np.array([0.0, 1.0]))
    assert lo[2] > lo[0]      # low values are blue
    assert hi[0] > hi[2]      # high values are red
