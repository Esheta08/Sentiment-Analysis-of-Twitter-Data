from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[2]


@dataclass(frozen=True)
class Config:
    version: str
    data_dir: Path
    polarity_path: Path
    model_dir: Path
    word_max_features: int
    char_max_features: int
    C: float
    uncertain_below: float

    @property
    def artifact_dir(self) -> Path:
        return self.model_dir / self.version


def load_config(path: str | Path = ROOT / "configs" / "model.yaml") -> Config:
    raw = yaml.safe_load(Path(path).read_text())
    raw["data_dir"] = ROOT / raw["data_dir"]
    raw["polarity_path"] = ROOT / raw["polarity_path"]
    raw["model_dir"] = ROOT / raw["model_dir"]
    return Config(**raw)
