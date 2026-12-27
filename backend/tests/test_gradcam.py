"""Tests for the /explain endpoint (prediction plus Grad-CAM images)."""

import base64
import io

import pytest
from PIL import Image


@pytest.mark.parametrize("key", ["heatmap_base64", "overlay_base64"])
def test_explain_returns_images_at_original_size(client, png_bytes, key):
    response = client.post("/explain", files={"file": ("ct.png", png_bytes, "image/png")})
    assert response.status_code == 200
    prefix, encoded = response.json()[key].split(",", 1)
    assert prefix == "data:image/png;base64"
    assert Image.open(io.BytesIO(base64.b64decode(encoded))).size == (240, 180)


def test_explain_targets_predicted_class(client, png_bytes):
    data = client.post("/explain", files={"file": ("ct.png", png_bytes, "image/png")}).json()
    assert data["target_class"] == data["predicted_class"]
    assert data["gradcam_note"]


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_explain_rejects_bad_image(client, content):
    response = client.post("/explain", files={"file": ("bad.png", content, "image/png")})
    assert response.status_code == 400
