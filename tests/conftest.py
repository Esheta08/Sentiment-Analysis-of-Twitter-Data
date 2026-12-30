import json
from dataclasses import replace
from types import SimpleNamespace

import joblib
import pytest

from sentiment import LABELS
from sentiment.config import load_config
from sentiment.models import build_model, train_polarity

TEXTS = ["I don't like this", "this is awful :(", "I hate it", "the meeting is on Monday",
         "the train leaves at noon", "report is out today", "I love this", "this is great :)",
         "what a wonderful day"] * 3
TARGETS = [0, 0, 0, 1, 1, 1, 2, 2, 2] * 3


@pytest.fixture(scope="session")
def small_model():
    pairs = [(text, target // 2) for text, target in zip(TEXTS, TARGETS) if target != 1]
    return build_model(load_config(), train_polarity(*zip(*pairs))).fit(TEXTS, TARGETS)


@pytest.fixture(scope="session")
def artifact_dir(small_model, tmp_path_factory):
    """A tiny saved model, so tests need neither the dataset nor a trained model."""
    path = tmp_path_factory.mktemp("models") / "test"
    path.mkdir()
    joblib.dump(small_model, path / "model.joblib")
    (path / "metadata.json").write_text(json.dumps(
        {"version": "test", "labels": LABELS, "uncertain_below": 0.5}))
    return path


@pytest.fixture(scope="session")
def small_cfg(artifact_dir):
    return replace(load_config(), model_dir=artifact_dir.parent, version="test")


@pytest.fixture(autouse=True)
def fixed_minute(monkeypatch):
    """Keep the request limit from resetting if a test happens to cross into a new minute."""
    monkeypatch.setattr("app.limit.time", SimpleNamespace(monotonic=lambda: 0.0))
