"""Measure what each part adds, with cross-validation on the training split: python -m sentiment.tune

The validation and test splits are never read here.
"""
from dataclasses import replace

import numpy as np
from joblib import Parallel, delayed
from sklearn.model_selection import StratifiedKFold

from .config import load_config
from .data import load_polarity, load_split
from .evaluate import score
from .models import build_model, train_polarity

FOLDS = 3


def _run(name, model, train, fit_rows, check_rows, uncertain_below):
    fit, check = train.iloc[fit_rows], train.iloc[check_rows]
    result = score(check["label"], model.fit(fit["text"], fit["label"]).predict_proba(check["text"]), uncertain_below)
    return name, result["macro_recall"], result["macro_f1"]


def main() -> None:
    cfg = load_config()
    train, extra = load_split(cfg.data_dir, "train"), load_polarity(cfg.polarity_path)
    polarity = train_polarity(extra["text"], extra["label"])
    variants = {
        "words + characters": lambda: build_model(cfg, None, negation=False),
        "+ negation": lambda: build_model(cfg, None),
        "+ negation + polarity": lambda: build_model(cfg, polarity),
        "all, C=0.3": lambda: build_model(replace(cfg, C=0.3), polarity),
        "all, C=3": lambda: build_model(replace(cfg, C=3.0), polarity),
    }
    folds = list(StratifiedKFold(FOLDS, shuffle=True, random_state=0).split(train, train["label"]))
    rows = Parallel(n_jobs=5)(delayed(_run)(name, build(), train, a, b, cfg.uncertain_below)
                              for name, build in variants.items() for a, b in folds)
    print(f"{'':<24}recall  f1")
    for name in variants:
        recall, f1 = np.mean([r[1:] for r in rows if r[0] == name], axis=0)
        print(f"{name:<24}{recall:.4f}  {f1:.4f}")


if __name__ == "__main__":
    main()
