"""Compare the baseline with Twitter-RoBERTa: python -m sentiment.compare --split test"""
import argparse
import json
import time

import numpy as np

from . import LABELS
from .config import load_config
from .data import load_split
from .evaluate import score
from .predict import Predictor
from .transformer import TransformerModel

HARD_CASES = [
    ("I don't like this", "negative"), ("I can't recommend it", "negative"),
    ("this isn't good", "negative"), ("not bad at all", "positive"),
    ("I've never been happier", "positive"), ("great, another delay...", "negative"),
    ("Oh wonderful, my flight got cancelled again", "negative"),
    ("I wanted to love it, but it broke in a day", "negative"),
    ("The meeting is on Monday", "neutral"), ("What time does the store open?", "neutral"),
    ("this song slaps", "positive"), ("ngl this update is mid", "negative"),
]


def latency_ms(model, runs: int = 50) -> float:
    model.predict_proba(["warm up"])
    times = []
    for i in range(runs):
        start = time.perf_counter()
        model.predict_proba([HARD_CASES[i % len(HARD_CASES)][0]])
        times.append((time.perf_counter() - start) * 1000)
    return float(np.median(times))


def recall_gain_interval(y, a, b, rounds: int = 1000) -> list[float]:
    """95% bootstrap interval for macro recall of b minus a, on the same resampled tweets."""
    rng, gains = np.random.default_rng(0), []
    ok_a, ok_b = (a == y).astype(float), (b == y).astype(float)
    for _ in range(rounds):
        i = rng.integers(0, len(y), len(y))
        n = np.bincount(y[i], minlength=len(LABELS))
        gains.append(((np.bincount(y[i], ok_b[i]) - np.bincount(y[i], ok_a[i])) / n).mean())
    return [float(v) for v in np.percentile(gains, [2.5, 97.5])]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    cfg = load_config()
    df = load_split(cfg.data_dir, args.split)
    y = df["label"].to_numpy()
    models = {"baseline": Predictor(cfg.artifact_dir).pipeline, "roberta": TransformerModel()}
    report, preds = {}, {}
    for name, model in models.items():
        probs = model.predict_proba(df["text"])
        preds[name] = probs.argmax(axis=1)
        report[name] = score(y, probs, cfg.uncertain_below)
    report["macro_recall_gain_95ci"] = recall_gain_interval(y, preds["baseline"], preds["roberta"])
    report["latency_ms_one_text"] = {
        "baseline": latency_ms(models["baseline"]),
        f"roberta_{models['roberta'].device}": latency_ms(models["roberta"]),
        "roberta_cpu": latency_ms(TransformerModel(device="cpu")),
    }
    texts = [t for t, _ in HARD_CASES]
    hard = {n: [LABELS[i] for i in m.predict_proba(texts).argmax(axis=1)] for n, m in models.items()}
    report["hard_cases"] = [
        {"text": t, "expected": e, "baseline": hard["baseline"][i], "roberta": hard["roberta"][i]}
        for i, (t, e) in enumerate(HARD_CASES)]
    path = cfg.model_dir / f"comparison_{args.split}.json"
    path.write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
