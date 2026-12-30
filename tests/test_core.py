import numpy as np
import pandas as pd
import pytest

from sentiment.clean import clean, mark_negation, word_features
from sentiment.data import load_split
from sentiment.evaluate import score
from sentiment.predict import Predictor

from .conftest import TEXTS


@pytest.mark.parametrize("raw, expected", [
    ("I don't like this", "i don't like this"),
    (r"I don\u2019t like this", "i don't like this"),
    ("I don’t like this", "i don't like this"),
    ("&lt;3 this :(", "<3 this :("),
    ("@bob see https://x.co/a", "usertoken see urltoken"),
    ("soooooo good!!!!", "soo good!!"),
    (r"yes \ud83d\ude00", "yes 😀"),
    (r"half \ud83d", "half"),
])
def test_clean(raw, expected):
    assert clean(raw) == expected


def test_negation_reaches_the_model(small_model):
    words = dict(small_model.named_steps["features"].transformer_list)["word"]
    assert "don't like_neg" in words.build_analyzer()("I don't like this")


@pytest.mark.parametrize("tokens, expected", [
    ("not bad at all", "not bad_neg at_neg all_neg"),
    ("never , great", "never , great"),
    ("no one two three four", "no one_neg two_neg three_neg four"),
    ("i note this", "i note this"),
])
def test_mark_negation(tokens, expected):
    assert mark_negation(tokens.split()) == expected.split()


def test_empty_text_has_no_words():
    assert word_features("   ") == []


def test_saved_model_predicts_the_same(small_model, artifact_dir):
    loaded = Predictor(artifact_dir)
    np.testing.assert_allclose(loaded.pipeline.predict_proba(TEXTS), small_model.predict_proba(TEXTS))
    result = loaded.predict(["I love this"])[0]
    assert result["label"] == "positive"
    assert sum(result["scores"].values()) == pytest.approx(1, abs=0.001)


def test_training_split_drops_repeats_and_conflicts(tmp_path):
    pd.DataFrame({"text": ["a", "a", "b", "b", "c"], "label": [0, 0, 0, 2, 1]}).to_parquet(
        tmp_path / "train.parquet")
    assert load_split(tmp_path, "train")["text"].tolist() == ["a", "c"]


def test_score():
    probs = np.array([[0.8, 0.1, 0.1], [0.1, 0.8, 0.1], [0.4, 0.3, 0.3]])
    result = score([0, 1, 2], probs, uncertain_below=0.5)
    assert result["accuracy"] == pytest.approx(2 / 3)
    assert result["macro_recall"] == pytest.approx(2 / 3)
    assert result["accuracy_when_certain"] == 1
    assert result["uncertain_share"] == pytest.approx(1 / 3)
