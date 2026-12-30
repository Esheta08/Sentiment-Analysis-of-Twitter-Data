"""The pipeline. Every part is trained from this project's own data; nothing is pre-trained."""
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import StandardScaler

from .clean import clean, plain_word_features, word_features, words
from .config import Config


def train_polarity(texts, labels) -> Pipeline:
    """A positive/negative model trained on dataset.csv. It feeds hints to the main classifier."""
    return Pipeline([
        ("words", TfidfVectorizer(analyzer=word_features, min_df=3, max_features=100_000, sublinear_tf=True)),
        ("classifier", LogisticRegression(C=2, max_iter=300, solver="liblinear")),
    ]).fit(texts, labels)


class PolarityFeatures(TransformerMixin, BaseEstimator):
    """Turn the polarity model's opinion of a text into seven numbers."""

    def __init__(self, polarity: Pipeline):
        self.polarity = polarity

    def fit(self, X, y=None):
        return self  # the polarity model is already trained

    def transform(self, X):
        vocabulary = self.polarity.named_steps["words"].vocabulary_
        weights = self.polarity.named_steps["classifier"].coef_[0]
        rows = []
        for text in X:
            w = [weights[vocabulary[t]] for t in words(text) if t in vocabulary] or [0.0]
            # Total, most positive, most negative and last word, then counts of strong words.
            rows.append([sum(w), max(w), min(w), w[-1], sum(x > 1 for x in w), sum(x < -1 for x in w)])
        return np.column_stack([self.polarity.decision_function(X), rows])


def build_model(cfg: Config, polarity: Pipeline | None, negation: bool = True) -> Pipeline:
    """The final model. `polarity=None` and `negation=False` exist to measure what each part adds."""
    parts = [
        ("word", TfidfVectorizer(analyzer=word_features if negation else plain_word_features,
                                 min_df=2, max_features=cfg.word_max_features, sublinear_tf=True)),
        ("char", TfidfVectorizer(preprocessor=clean, analyzer="char_wb", ngram_range=(3, 5),
                                 min_df=2, max_features=cfg.char_max_features, sublinear_tf=True)),
    ]
    if polarity is not None:
        parts.append(("polarity", Pipeline([("scores", PolarityFeatures(polarity)),
                                            ("scale", StandardScaler())])))
    return Pipeline([
        # The polarity numbers are larger than TF-IDF values, so they are scaled down.
        ("features", FeatureUnion(parts, transformer_weights={"polarity": 0.3} if polarity else None)),
        ("classifier", LogisticRegression(C=cfg.C, class_weight="balanced", max_iter=300, tol=1e-3)),
    ])
