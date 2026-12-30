"""Compare settings on the validation split: python -m sentiment.tune

The test split is never read here.
"""
from dataclasses import replace

from joblib import Parallel, delayed

from .config import load_config
from .data import load_split
from .evaluate import score
from .models import build_classifier, build_features


def _run(cfg, train, val, C_values):
    features = build_features(cfg)
    X, V = features.fit_transform(train["text"]), features.transform(val["text"])
    rows = []
    for C in C_values:
        model = build_classifier(C).fit(X, train["label"])
        s = score(val["label"], model.predict_proba(V), cfg.uncertain_below)
        rows.append((s["macro_recall"], s["macro_f1"], s["accuracy"], s["calibration_error"],
                     cfg.word_max_features, cfg.char_max_features, C))
    return rows


def main() -> None:
    cfg = load_config()
    train, val = load_split(cfg.data_dir, "train"), load_split(cfg.data_dir, "validation")
    jobs = [(replace(cfg, word_max_features=w, char_max_features=c), [C])
            for w, c in ((50000, 50000), (100000, 100000)) for C in (0.3, 1.0, 3.0)]
    results = Parallel(n_jobs=3)(delayed(_run)(j, train, val, Cs) for j, Cs in jobs)
    print("recall  f1      acc     calib   word    char    C")
    for r in sorted((row for rows in results for row in rows), reverse=True):
        print("{:.4f}  {:.4f}  {:.4f}  {:.4f}  {:<7} {:<7} {}".format(*r))


if __name__ == "__main__":
    main()
