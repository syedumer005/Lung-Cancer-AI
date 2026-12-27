"""
Pytest configuration and shared fixtures.

The tests swap the 314 MB trained model for a tiny stand-in with the same
layout (backbone first, classifier layers after), so they run without it.
"""

import io
import sys
from pathlib import Path

import keras
import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

backend_root = Path(__file__).resolve().parent.parent
if str(backend_root) not in sys.path:
    sys.path.insert(0, str(backend_root))

import main  # noqa: E402


@pytest.fixture(scope="session")
def tiny_model():
    backbone = keras.Sequential(
        [
            keras.layers.Input((224, 224, 3)),
            keras.layers.Conv2D(4, 3, strides=32, padding="same"),
        ]
    )
    model = keras.Sequential(
        [
            keras.layers.Input((224, 224, 3)),
            backbone,
            keras.layers.GlobalAveragePooling2D(),
            keras.layers.Dense(4, activation="softmax"),
        ]
    )
    return model


@pytest.fixture
def client(tiny_model, monkeypatch):
    monkeypatch.setattr(main, "model", tiny_model)
    monkeypatch.setattr(main, "backbone", tiny_model.layers[0])
    monkeypatch.setattr(main, "top_layers", tiny_model.layers[1:])
    return TestClient(main.app)


@pytest.fixture
def png_bytes():
    pixels = np.random.default_rng(0).integers(0, 255, (180, 240, 3), dtype=np.uint8)
    buf = io.BytesIO()
    Image.fromarray(pixels).save(buf, format="PNG")
    return buf.getvalue()
