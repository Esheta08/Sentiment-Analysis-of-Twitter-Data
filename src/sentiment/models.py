from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline

from .clean import clean
from .config import Config

# Words (with apostrophes, so "don't" survives) or runs of punctuation such as ":(" and "!!".
TOKEN = r"[\w']+|[^\w\s]+"


def build_features(cfg: Config) -> FeatureUnion:
    return FeatureUnion([
        ("word", TfidfVectorizer(preprocessor=clean, token_pattern=TOKEN, ngram_range=(1, 2),
                                 min_df=2, max_features=cfg.word_max_features, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, max_features=cfg.char_max_features, sublinear_tf=True)),
    ])


def build_classifier(C: float) -> LogisticRegression:
    return LogisticRegression(C=C, class_weight="balanced", max_iter=1000)


def build_model(cfg: Config) -> Pipeline:
    return Pipeline([("features", build_features(cfg)), ("classifier", build_classifier(cfg.C))])
