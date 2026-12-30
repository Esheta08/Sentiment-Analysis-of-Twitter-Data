from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.api import create_app


@pytest.fixture
def client(baseline_cfg):
    with TestClient(create_app(baseline_cfg)) as client:
        yield client


def test_health_and_model_info(client):
    assert client.get("/health").json() == {"status": "ok", "model_version": "test"}
    assert client.get("/model-info").json()["labels"] == ["negative", "neutral", "positive"]


def test_predict(client):
    response = client.post("/predict", json={"text": "I love this"})
    assert response.status_code == 200
    assert response.json()["label"] == "positive"


def test_batch_keeps_order(client):
    response = client.post("/predict/batch", json={"texts": ["I hate it", "I love this"]})
    assert [r["label"] for r in response.json()["results"]] == ["negative", "positive"]


@pytest.mark.parametrize("text", ["", "   ", "x" * 1001, None])
def test_bad_text_is_rejected(client, text):
    assert client.post("/predict", json={"text": text}).status_code == 422


@pytest.mark.parametrize("texts", [[], ["ok"] * 101, ["ok", ""]])
def test_bad_batch_is_rejected(client, texts):
    assert client.post("/predict/batch", json={"texts": texts}).status_code == 422


def test_missing_model_stops_startup(baseline_cfg, tmp_path):
    with pytest.raises(FileNotFoundError):
        with TestClient(create_app(replace(baseline_cfg, model_dir=tmp_path))):
            pass
