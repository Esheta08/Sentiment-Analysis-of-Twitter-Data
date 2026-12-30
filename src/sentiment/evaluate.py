"""Score the saved baseline model: python -m sentiment.evaluate --split test"""
import argparse
import json

import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, recall_score

from . import LABELS
from .config import load_config
from .data import load_split


def calibration_error(y, probs, bins: int = 10) -> float:
    """Average gap between stated confidence and actual accuracy (0 is perfect)."""
    conf, correct = probs.max(axis=1), probs.argmax(axis=1) == y
    bucket = np.minimum((conf * bins).astype(int), bins - 1)
    return float(sum((bucket == b).mean() * abs(conf[bucket == b].mean() - correct[bucket == b].mean())
                     for b in np.unique(bucket)))


def score(y, probs, uncertain_below: float) -> dict:
    y, pred = np.asarray(y), probs.argmax(axis=1)
    # Fixed label positions, because a small sample may not contain every label.
    fixed = {"labels": range(len(LABELS))}
    recalls = recall_score(y, pred, average=None, zero_division=0, **fixed)
    sure = probs.max(axis=1) >= uncertain_below
    return {
        "rows": len(y),
        "macro_recall": float(recalls.mean()),
        "macro_f1": float(f1_score(y, pred, average="macro", zero_division=0, **fixed)),
        "accuracy": float(accuracy_score(y, pred)),
        "majority_baseline_accuracy": float(np.bincount(y).max() / len(y)),
        "recall_by_label": dict(zip(LABELS, map(float, recalls))),
        "calibration_error": calibration_error(y, probs),
        "uncertain_share": float((~sure).mean()),
        "accuracy_when_certain": float((pred == y)[sure].mean()) if sure.any() else None,
        "confusion_matrix_rows_true_cols_predicted": confusion_matrix(y, pred, **fixed).tolist(),
    }


def main() -> None:
    from .predict import Predictor

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    cfg = load_config()
    df = load_split(cfg.data_dir, args.split)
    predictor = Predictor(cfg.artifact_dir)
    probs = predictor.pipeline.predict_proba(df["text"])
    result = score(df["label"], probs, predictor.metadata["uncertain_below"])
    (cfg.artifact_dir / f"metrics_{args.split}.json").write_text(json.dumps(result, indent=2))

    # Most confident mistakes: the best place to look for bad labels and model blind spots.
    df["predicted"], df["confidence"] = probs.argmax(axis=1), probs.max(axis=1).round(3)
    wrong = df[df["label"] != df["predicted"]].nlargest(100, "confidence")
    for col in ("label", "predicted"):
        wrong[col] = wrong[col].map(dict(enumerate(LABELS)))
    wrong.to_csv(cfg.artifact_dir / f"errors_{args.split}.csv", index=False)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
