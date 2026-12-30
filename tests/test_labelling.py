import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from sentiment.config import ROOT
from sentiment.evaluate import score
from sentiment.labelling import LabelStore, accuracy_interval, score_models
from sentiment.predict import Predictor


@pytest.fixture
def store(tmp_path):
    return LabelStore(tmp_path / "labels.db")


def test_add_ignores_blank_repeated_and_long_posts(store):
    assert store.add(["one", " one ", "", "  ", "two", "x" * 1001]) == {"added": 2, "repeated": 1, "too_long": 1}


def test_label_skip_and_undo(store):
    store.add(["one", "two", "three"])
    store.answer(store.next_post()[0], 2)
    store.answer(store.next_post()[0], None)
    assert store.counts() == {"total": 3, "labelled": 1, "skipped": 1, "remaining": 1}
    store.undo()
    assert store.next_post()[1] == "two"
    assert store.labelled().values.tolist() == [["one", 2]]


def test_double_click_does_not_change_an_answer(store):
    store.add(["one"])
    post_id = store.next_post()[0]
    store.answer(post_id, 0)
    store.answer(post_id, 2)
    assert store.labelled()["label"].tolist() == [0]


def test_labels_survive_a_restart(store):
    store.add(["one"])
    store.answer(store.next_post()[0], 1)
    assert LabelStore(store.path).labelled().values.tolist() == [["one", 1]]


def test_unknown_label_is_rejected(store):
    with pytest.raises(ValueError):
        store.answer(1, 3)


def test_accuracy_interval():
    low, high = accuracy_interval(0.7, 100)
    assert (round(low, 3), round(high, 3)) == (0.604, 0.781)


def test_score_keeps_label_names_right_when_one_is_missing():
    result = score([0, 2], np.array([[0.9, 0.05, 0.05], [0.8, 0.1, 0.1]]), 0.5)
    assert result["recall_by_label"] == {"negative": 1, "neutral": 0, "positive": 0}
    assert np.shape(result["confusion_matrix_rows_true_cols_predicted"]) == (3, 3)


def test_score_models(store, artifact_dir):
    store.add(["I hate it", "I love this"])
    store.answer(1, 0)
    store.answer(2, 0)
    results, answers = score_models(store.labelled(), {"baseline": Predictor(artifact_dir)})
    assert results["baseline"]["accuracy"] == 0.5
    assert answers["baseline"].tolist() == ["negative", "positive"]


def test_page_flow(store, monkeypatch):
    monkeypatch.setenv("SENTIMENT_LABELS_DB", str(store.path))
    page = AppTest.from_file(str(ROOT / "app" / "label.py")).run()
    page.text_area(key="pasted").input("# first post\nsecond post").run()
    next(b for b in page.button if b.label == "Add pasted posts").click().run()
    assert "Added 2 posts" in page.success[0].value
    page.session_state["page"] = "Label"
    page.run()
    assert page.text[0].value == "# first post"
    page.button(key="choice_Positive").click().run()
    page.button(key="choice_Skip").click().run()
    assert not page.exception
    assert store.labelled().values.tolist() == [["# first post", 2]]


@pytest.mark.parametrize("name, content, expected", [
    ("posts.csv", 'id,Text\n1,"two\nlines, one post"\n2,NA\n'.encode("utf-8-sig"), ["two\nlines, one post", "NA"]),
    ("posts.txt", "first 😀\n\nsecond\n".encode(), ["first 😀", "second"]),
])
def test_upload(store, monkeypatch, name, content, expected):
    monkeypatch.setenv("SENTIMENT_LABELS_DB", str(store.path))
    page = AppTest.from_file(str(ROOT / "app" / "label.py")).run()
    page.file_uploader[0].upload(name, content, "text/plain").run()
    next(b for b in page.button if b.label.startswith("Add ") and name in b.label).click().run()
    assert not page.exception
    assert [text for (text,) in store._run("SELECT text FROM posts ORDER BY id")] == expected


def test_unreadable_upload_is_explained(store, monkeypatch):
    monkeypatch.setenv("SENTIMENT_LABELS_DB", str(store.path))
    page = AppTest.from_file(str(ROOT / "app" / "label.py")).run()
    page.file_uploader[0].upload("posts.csv", b"text\n\xff\xfe", "text/csv").run()
    assert "Could not read this file" in page.error[0].value
