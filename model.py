"""Transaction categorisation: text cleaning, embedding transformer and pipelines.

The cleaning step lives inside the pipeline, so training data and uploaded
statements always go through exactly the same preprocessing.
"""
import re

from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer
from xgboost import XGBClassifier

EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # small BERT-family sentence-transformer

NOISE_WORDS = (
    "POS|CARD|CHECKCARD|AUTH|AUTHORIZED|PURCHASE|ON|PENDING|PAYMENT|DEBIT|CREDIT|ID|"
    "SQ|ACH|PPD|REF|CA|NY|TX|WA|IL"
)
_NOISE_RE = re.compile(rf"\b({NOISE_WORDS})\b")


def clean_text(text) -> str:
    """Uppercase, drop digits/punctuation and common bank-statement noise words."""
    text = re.sub(r"[^A-Z\s]", " ", str(text).upper())
    text = _NOISE_RE.sub(" ", text)
    return " ".join(text.split())


def _clean_series(X):
    return [clean_text(x) for x in X]


class SentenceEmbedder(BaseEstimator, TransformerMixin):
    """scikit-learn wrapper around a sentence-transformers model."""

    def __init__(self, model_name: str = EMBEDDING_MODEL):
        self.model_name = model_name

    def _model(self):
        if not hasattr(self, "model_"):
            from sentence_transformers import SentenceTransformer
            self.model_ = SentenceTransformer(self.model_name)
        return self.model_

    def fit(self, X, y=None):
        self._model()
        return self

    def transform(self, X):
        return self._model().encode(list(X), show_progress_bar=False, normalize_embeddings=True)


def build_embedding_pipeline() -> Pipeline:
    """Model used by the app: sentence embeddings + logistic regression.

    On merchants unseen in training this beat XGBoost on the same embeddings by a
    wide margin (see evaluate.py): with a few hundred rows, trees overfit the
    384 embedding dimensions, while a linear model generalises.
    """
    return Pipeline([
        ("clean", FunctionTransformer(_clean_series)),
        ("embed", SentenceEmbedder()),
        ("logreg", LogisticRegression(C=10, max_iter=3000)),
    ])


def build_embedding_xgboost() -> Pipeline:
    """The original design (embeddings + XGBoost), kept for comparison."""
    return Pipeline([
        ("clean", FunctionTransformer(_clean_series)),
        ("embed", SentenceEmbedder()),
        ("xgb", XGBClassifier(eval_metric="mlogloss", random_state=42,
                              learning_rate=0.1, max_depth=4, n_estimators=200)),
    ])


def build_tfidf_baseline() -> Pipeline:
    """Character n-gram TF-IDF + logistic regression, for comparison."""
    return Pipeline([
        ("clean", FunctionTransformer(_clean_series)),
        ("tfidf", TfidfVectorizer(analyzer="char_wb", ngram_range=(2, 4))),
        ("logreg", LogisticRegression(max_iter=2000)),
    ])


def predict_with_confidence(pipeline, label_encoder, descriptions):
    """Return (labels, confidence) where confidence is the top class probability."""
    proba = pipeline.predict_proba(list(descriptions))
    labels = label_encoder.inverse_transform(proba.argmax(axis=1))
    return labels, proba.max(axis=1).astype(float)


__all__ = [
    "clean_text", "SentenceEmbedder", "build_embedding_pipeline", "build_embedding_xgboost",
    "build_tfidf_baseline", "predict_with_confidence", "EMBEDDING_MODEL",
]
