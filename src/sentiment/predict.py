"""Classify text: python -m sentiment.predict "I don't like this" """
import json
import sys
from pathlib import Path

import joblib

from .config import load_config


class Predictor:
    def __init__(self, artifact_dir: Path):
        artifact_dir = Path(artifact_dir)
        if not (artifact_dir / "model.joblib").exists():
            raise FileNotFoundError(f"{artifact_dir} has no model; run: python -m sentiment.train")
        # joblib files can run code when loaded: only load models you trained yourself.
        self.pipeline = joblib.load(artifact_dir / "model.joblib")
        self.metadata = json.loads((artifact_dir / "metadata.json").read_text())
        metrics = artifact_dir / "metrics_test.json"
        self.metrics = json.loads(metrics.read_text()) if metrics.exists() else None

    def predict(self, texts: list[str]) -> list[dict]:
        labels = self.metadata["labels"]
        results = []
        for row in self.pipeline.predict_proba(texts):
            best = int(row.argmax())
            results.append({
                "label": labels[best],
                "confidence": round(float(row[best]), 4),
                "uncertain": bool(row[best] < self.metadata["uncertain_below"]),
                "scores": {name: round(float(p), 4) for name, p in zip(labels, row)},
                "model_version": self.metadata["version"],
            })
        return results


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit('usage: python -m sentiment.predict "some text"')
    for text, result in zip(sys.argv[1:], Predictor(load_config().artifact_dir).predict(sys.argv[1:])):
        print(f"{result['label']:<9} {result['confidence']:.2f}  {text}")


if __name__ == "__main__":
    main()
