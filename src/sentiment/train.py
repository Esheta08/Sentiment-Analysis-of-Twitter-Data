"""Train on the training split and save the model: python -m sentiment.train"""
import json
from datetime import datetime, timezone

import joblib
import sklearn

from . import LABELS
from .config import load_config
from .data import load_split
from .models import build_model


def main() -> None:
    cfg = load_config()
    train = load_split(cfg.data_dir, "train")
    model = build_model(cfg).fit(train["text"], train["label"])
    cfg.artifact_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, cfg.artifact_dir / "model.joblib", compress=3)
    metadata = {
        "version": cfg.version,
        "model": "TF-IDF + logistic regression",
        "dataset": "TweetEval sentiment",
        "labels": LABELS,
        "training_rows": len(train),
        "trained_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "C": cfg.C,
        "word_max_features": cfg.word_max_features,
        "char_max_features": cfg.char_max_features,
        "uncertain_below": cfg.uncertain_below,
    }
    (cfg.artifact_dir / "metadata.json").write_text(json.dumps(metadata, indent=2))
    print(f"Saved {cfg.artifact_dir} ({len(train)} training rows)")


if __name__ == "__main__":
    main()
