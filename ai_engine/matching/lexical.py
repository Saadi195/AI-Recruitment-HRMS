"""TF-IDF lexical baseline: how many of a requirement's words and word pairs appear in the CV.

How it works, in plain words:
* every text becomes a vector of its words and word pairs (unigrams and bigrams);
* a term counts more if it is rare in the TRAINING resumes (IDF) and, less than linearly,
  if it repeats (1 + log of the count, so stuffing a word 50 times barely helps);
* the similarity of two texts is the cosine of the angle between their vectors (0 to 1).

IDF is fitted on the training partition only, so validation and test resumes never influence it.
It matches words, not meaning: "built web services" does not match "REST API".
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.preprocessing import normalize

# Keeps C++, C#, F#, .NET, ASP.NET, Node.js and scikit-learn as single terms.
TOKEN_PATTERN = r"(?<![\w+#])(?:[a-z]\+\+|[a-z]#|\.net\b|\w+(?:[.\-]\w+)*)"
# Only grammatical words. scikit-learn's built-in list also removes "system" and "computer",
# which matter in job requirements, so it is not used.
STOP_WORDS = [
    "a", "an", "and", "are", "as", "at", "be", "been", "being", "but", "by", "for", "from", "had",
    "has", "have", "in", "into", "is", "it", "its", "of", "on", "or", "our", "such", "that", "the",
    "their", "them", "then", "there", "these", "they", "this", "those", "to", "was", "we", "were",
    "which", "who", "will", "with", "within", "you", "your",
]
NGRAM_RANGE = (1, 2)
DEFAULT_MODEL_PATH = Path("models/matching/tfidf_idf.json")
DEFAULT_TRAIN_SPLIT = Path("datasets/splits/train.csv")


def _counter(**extra) -> CountVectorizer:
    return CountVectorizer(
        lowercase=True, token_pattern=TOKEN_PATTERN, stop_words=STOP_WORDS, ngram_range=NGRAM_RANGE, **extra
    )


@dataclass(frozen=True)
class TfidfModel:
    """Vocabulary and IDF weights. Stored as plain JSON (no pickle, nothing executable)."""

    vocabulary: dict[str, int]
    idf: np.ndarray
    training_documents: int
    training_fingerprint: str

    def save(self, path: str | Path = DEFAULT_MODEL_PATH) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "format": 1,
            "token_pattern": TOKEN_PATTERN,
            "ngram_range": list(NGRAM_RANGE),
            "training_documents": self.training_documents,
            "training_fingerprint": self.training_fingerprint,
            "terms": sorted(self.vocabulary, key=self.vocabulary.__getitem__),
            "idf": [round(float(value), 6) for value in self.idf],
        }
        path.write_text(json.dumps(payload), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path = DEFAULT_MODEL_PATH) -> "TfidfModel":
        payload = json.loads(Path(path).read_text(encoding="utf-8"))
        if payload["token_pattern"] != TOKEN_PATTERN or payload["ngram_range"] != list(NGRAM_RANGE):
            raise ValueError("TF-IDF file was made with different settings; run the fit step again")
        return cls(
            vocabulary={term: index for index, term in enumerate(payload["terms"])},
            idf=np.asarray(payload["idf"], dtype=float),
            training_documents=payload["training_documents"],
            training_fingerprint=payload["training_fingerprint"],
        )


def fit_tfidf(training_texts: list[str], *, min_df: int = 2, max_features: int = 50_000) -> TfidfModel:
    """Learn the vocabulary and IDF weights from TRAINING texts only."""
    if not training_texts:
        raise ValueError("TF-IDF needs at least one training document")
    vectorizer = _counter(min_df=min_df, max_features=max_features)
    counts = vectorizer.fit_transform(training_texts)
    document_frequency = np.asarray((counts > 0).sum(axis=0)).ravel()
    idf = np.log((1 + len(training_texts)) / (1 + document_frequency)) + 1
    digest = hashlib.sha256("\x00".join(training_texts).encode("utf-8")).hexdigest()[:16]
    vocabulary = {term: int(index) for term, index in vectorizer.vocabulary_.items()}
    return TfidfModel(vocabulary, idf, len(training_texts), digest)


def fit_from_training_split(train_csv: str | Path = DEFAULT_TRAIN_SPLIT) -> TfidfModel:
    """Fit on ``datasets/splits/train.csv`` after checking it shares no resume group with the
    validation and test files next to it."""
    import pandas as pd

    train_csv = Path(train_csv)
    if train_csv.name != "train.csv":
        raise ValueError("IDF may only be fitted on the training split (train.csv)")
    if not train_csv.is_file():
        raise FileNotFoundError("training split not found; run run_training_pipeline.py first")
    train = pd.read_csv(train_csv)
    for other_name in ("validation.csv", "test.csv"):
        other = train_csv.with_name(other_name)
        if other.is_file() and set(train["group_id"]) & set(pd.read_csv(other)["group_id"]):
            raise ValueError(f"leakage: the training split shares resume groups with {other_name}")
    return fit_tfidf(train["text"].astype(str).tolist())


class TfidfScorer:
    def __init__(self, model: TfidfModel) -> None:
        self.model = model
        self._vectorizer = _counter(vocabulary=model.vocabulary)
        self._terms = sorted(model.vocabulary, key=model.vocabulary.__getitem__)

    def transform(self, texts: list[str]):
        counts = self._vectorizer.transform(texts).astype(float)
        counts.data = 1.0 + np.log(counts.data)  # sub-linear term frequency
        return normalize(counts.multiply(self.model.idf).tocsr())

    def compare(self, queries: list[str], documents: list[str]):
        """(similarity matrix, query vectors, document vectors); the vectors explain the scores."""
        query_vectors, document_vectors = self.transform(queries), self.transform(documents)
        return np.clip((query_vectors @ document_vectors.T).toarray(), 0.0, 1.0), query_vectors, document_vectors

    def similarity(self, queries: list[str], documents: list[str]) -> np.ndarray:
        """Cosine similarity of every query with every document (queries x documents)."""
        if not queries or not documents:
            return np.zeros((len(queries), len(documents)))
        return self.compare(queries, documents)[0]

    def top_terms(self, query_vector, document_vector, limit: int = 5) -> tuple[str, ...]:
        """The terms that contribute most to the similarity (the explanation of the score)."""
        product = query_vector.multiply(document_vector).tocoo()
        ranked = sorted(zip(product.data, product.col), key=lambda item: (-item[0], item[1]))
        return tuple(self._terms[column] for value, column in ranked[:limit] if value > 0)

    def shared_terms(self, query: str, document: str, limit: int = 5) -> tuple[str, ...]:
        return self.top_terms(self.transform([query]), self.transform([document]), limit)

    def describe(self) -> str:
        return (
            f"tf-idf 1-2 grams, IDF from {self.model.training_documents} training documents "
            f"(fingerprint {self.model.training_fingerprint})"
        )
