"""Tests for the root and health endpoints."""

import main


def test_root(client):
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "online"
    assert set(data["endpoints"]) == {"health", "predict", "explain"}


def test_health_with_model(client):
    data = client.get("/health").json()
    assert data["status"] == "healthy"
    assert data["model_loaded"] is True
    assert data["supported_classes"] == list(main.CLASS_DISPLAY.values())


def test_health_without_model(client, monkeypatch):
    monkeypatch.setattr(main, "model", None)
    data = client.get("/health").json()
    assert data["status"] == "model_loading"
    assert data["model_loaded"] is False


def test_docs_accessible(client):
    assert client.get("/docs").status_code == 200
