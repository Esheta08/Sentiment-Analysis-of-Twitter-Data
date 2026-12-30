"""Storage and scoring for hand-labelled recent posts. Everything stays in data/recent/ (not in git)."""
import math
import sqlite3
from contextlib import closing
from pathlib import Path

import pandas as pd

from . import LABELS
from .config import ROOT
from .evaluate import score

DB_PATH = ROOT / "data" / "recent" / "labels.db"
MAX_CHARS = 1000  # same limit as the API


class LabelStore:
    def __init__(self, path: Path = DB_PATH):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._run("""CREATE TABLE IF NOT EXISTS posts (
            id INTEGER PRIMARY KEY, text TEXT UNIQUE NOT NULL,
            label INTEGER,  -- empty means skipped or not reached yet
            step INTEGER    -- order of answers, used by undo; empty means not reached yet
        )""")

    def _run(self, sql: str, args=()) -> list[tuple]:
        with closing(sqlite3.connect(self.path)) as db, db:
            return db.execute(sql, args).fetchall()

    def add(self, texts) -> dict[str, int]:
        result = {"added": 0, "repeated": 0, "too_long": 0}
        with closing(sqlite3.connect(self.path)) as db, db:
            for text in texts:
                text = str(text).strip()
                if not text:
                    continue
                if len(text) > MAX_CHARS:
                    result["too_long"] += 1
                    continue
                new = db.execute("INSERT OR IGNORE INTO posts (text) VALUES (?)", (text,)).rowcount
                result["added" if new else "repeated"] += 1
        return result

    def next_post(self) -> tuple[int, str] | None:
        rows = self._run("SELECT id, text FROM posts WHERE step IS NULL ORDER BY id LIMIT 1")
        return rows[0] if rows else None

    def answer(self, post_id: int, label: int | None) -> None:
        """Save a label, or skip the post when label is None. A second click on the same post is ignored."""
        if label is not None and label not in range(len(LABELS)):
            raise ValueError(f"unknown label {label!r}")
        self._run("""UPDATE posts SET label = ?, step = (SELECT COALESCE(MAX(step), 0) + 1 FROM posts)
                     WHERE id = ? AND step IS NULL""", (label, post_id))

    def undo(self) -> None:
        self._run("""UPDATE posts SET label = NULL, step = NULL
                     WHERE step = (SELECT MAX(step) FROM posts)""")

    def counts(self) -> dict[str, int]:
        total, answered, labelled = self._run("SELECT COUNT(*), COUNT(step), COUNT(label) FROM posts")[0]
        return {"total": total, "labelled": labelled, "skipped": answered - labelled,
                "remaining": total - answered}

    def labelled(self) -> pd.DataFrame:
        rows = self._run("SELECT text, label FROM posts WHERE label IS NOT NULL ORDER BY step")
        return pd.DataFrame(rows, columns=["text", "label"])


def accuracy_interval(accuracy: float, n: int, z: float = 1.96) -> tuple[float, float]:
    """95% Wilson interval: the range the true accuracy plausibly lies in."""
    centre = (accuracy + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(accuracy * (1 - accuracy) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return max(0.0, centre - half), min(1.0, centre + half)


def score_models(df: pd.DataFrame, predictors: dict) -> tuple[dict, pd.DataFrame]:
    """Score each predictor on the labelled posts; also return every post with each model's answer."""
    results, answers = {}, df.assign(label=df["label"].map(dict(enumerate(LABELS))))
    for name, predictor in predictors.items():
        probs = predictor.pipeline.predict_proba(df["text"])
        results[name] = score(df["label"], probs, predictor.metadata["uncertain_below"])
        answers[name] = [LABELS[i] for i in probs.argmax(axis=1)]
    return results, answers
