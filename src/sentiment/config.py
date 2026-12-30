from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]
MODELS = ("roberta", "baseline")


@dataclass(frozen=True)
class Config:
    model: str
    version: str
    data_dir: Path
    model_dir: Path
    word_max_features: int
    char_max_features: int
    C: float
    uncertain_below: float

    @property
    def artifact_dir(self) -> Path:
        return self.model_dir / self.version


def load_config(path: str | Path = ROOT / "configs" / "baseline.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    if raw.get("model") not in MODELS:
        raise ValueError(f"model must be one of {MODELS}, not {raw.get('model')!r}")
    raw["data_dir"] = ROOT / raw["data_dir"]
    raw["model_dir"] = ROOT / raw["model_dir"]
    return Config(**raw)
