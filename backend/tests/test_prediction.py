"""Tests for the /predict endpoint."""

import pytest

import main


@pytest.mark.parametrize("field", ["file", "image"])
def test_predict_valid_png(client, png_bytes, field):
    response = client.post("/predict", files={field: ("ct.png", png_bytes, "image/png")})
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "success"
    assert data["predicted_class"] in main.CLASS_DISPLAY.values()


def test_predict_probabilities(client, png_bytes):
    data = client.post("/predict", files={"file": ("ct.png", png_bytes, "image/png")}).json()
    probs = data["probabilities"]
    assert set(probs) == set(main.CLASS_DISPLAY.values())
    assert all(0.0 <= p <= 1.0 for p in probs.values())
    assert sum(probs.values()) == pytest.approx(1.0, abs=0.001)
    assert probs[data["predicted_class"]] == max(probs.values())
    assert data["confidence"] == pytest.approx(max(probs.values()), abs=0.001)


@pytest.mark.parametrize("content", [b"", b"not an image"])
def test_predict_rejects_bad_image(client, content):
    response = client.post("/predict", files={"file": ("bad.png", content, "image/png")})
    assert response.status_code == 400


def test_predict_requires_file(client):
    assert client.post("/predict").status_code == 400
