"""Twitter-RoBERTa (cardiffnlp/twitter-roberta-base-sentiment-latest, CC BY 4.0)."""
import re
import threading
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from . import LABELS
from .clean import decode
from .config import ROOT

SOURCE = "cardiffnlp/twitter-roberta-base-sentiment-latest"
REVISION = "3216a57f2a0d9c45a2e6c20157c20c49fb4bf9c7"
MODEL_DIR = ROOT / "models" / "pretrained" / "twitter-roberta"


def prepare(text: str) -> str:
    # The placeholders this model was trained with.
    return re.sub(r"https?://\S+", "http", re.sub(r"@\w+", "@user", decode(text)))


class TransformerModel:
    def __init__(self, model_dir: Path = MODEL_DIR, device: str | None = None, prepare=prepare):
        if not (Path(model_dir) / "pytorch_model.bin").exists():
            raise FileNotFoundError(f"{model_dir} has no model; see 'Model files' in README.md")
        self.device = device or ("mps" if torch.backends.mps.is_available() else "cpu")
        self.prepare = prepare
        # The API answers requests on several threads; the tokenizer and GPU handle one at a time.
        self.lock = threading.Lock()
        self.tokenizer = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_dir, local_files_only=True, weights_only=True, dtype=torch.float32
        ).to(self.device).eval()
        names = [self.model.config.id2label[i].lower() for i in range(len(LABELS))]
        if names != LABELS:
            raise ValueError(f"unexpected label order {names}")

    @torch.inference_mode()
    def predict_proba(self, texts, batch_size: int = 64) -> np.ndarray:
        texts = [self.prepare(t) for t in texts]
        order = np.argsort([len(t) for t in texts])  # similar lengths together: less padding
        out = np.empty((len(texts), len(LABELS)))
        for start in range(0, len(texts), batch_size):
            rows = order[start:start + batch_size]
            with self.lock:
                batch = self.tokenizer([texts[i] for i in rows], padding=True, truncation=True,
                                       max_length=512, return_tensors="pt").to(self.device)
                out[rows] = self.model(**batch).logits.float().softmax(-1).cpu().numpy()
        return out
