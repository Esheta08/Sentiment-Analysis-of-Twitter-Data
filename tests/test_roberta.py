from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

import pytest
from fastapi.testclient import TestClient

from app.api import create_app
from sentiment.config import load_config
from sentiment.transformer import MODEL_DIR, TransformerModel, prepare

needs_model = pytest.mark.skipif(not (MODEL_DIR / "pytorch_model.bin").exists(),
                                 reason="Twitter-RoBERTa is not downloaded")


@pytest.fixture(scope="module")
def client():
    with TestClient(create_app(replace(load_config(), model="roberta"))) as client:
        yield client


def test_prepare_uses_the_models_placeholders():
    assert prepare(r"@bob don\u2019t https://x.co/a") == "@user don't http"


def test_missing_model_is_explained(tmp_path):
    with pytest.raises(FileNotFoundError, match="README"):
        TransformerModel(tmp_path)


def test_unknown_model_is_rejected(tmp_path):
    path = tmp_path / "config.yaml"
    path.write_text("model: other")
    with pytest.raises(ValueError, match="model must be one of"):
        load_config(path)


@needs_model
@pytest.mark.parametrize("text, label", [
    ("not bad at all", "positive"), ("great, another delay...", "negative"),
    ("The meeting is on Monday", "neutral"),
])
def test_roberta_through_the_api(client, text, label):
    result = client.post("/predict", json={"text": text}).json()
    assert (result["label"], result["model_version"]) == (label, "twitter-roberta")


@needs_model
def test_long_text_is_accepted(client):
    assert client.post("/predict", json={"text": "😀" * 1000}).status_code == 200


@needs_model
def test_simultaneous_requests_give_the_right_answers(client):
    texts = ["I love this", "I hate this and it is far too slow to be of any use"] * 20
    with ThreadPoolExecutor(8) as pool:
        labels = list(pool.map(
            lambda t: client.post("/predict", json={"text": t}).json()["label"], texts))
    assert labels == ["positive", "negative"] * 20
