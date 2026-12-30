from pathlib import Path

import pandas as pd

from . import LABELS

SPLITS = ("train", "validation", "test")


def load_split(data_dir: Path, split: str) -> pd.DataFrame:
    if split not in SPLITS:
        raise ValueError(f"unknown split {split!r}")
    path = Path(data_dir) / f"{split}.parquet"
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; see 'Data' in README.md")
    df = pd.read_parquet(path, columns=["text", "label"])
    if df.isna().any().any() or not df["label"].isin(range(len(LABELS))).all():
        raise ValueError(f"{path} has missing values or unknown labels")
    if split == "train":
        # Remove repeated tweets, and drop tweets whose copies disagree on the label.
        df = df.drop_duplicates()
        df = df[~df["text"].duplicated(keep=False)]
    return df.reset_index(drop=True)
