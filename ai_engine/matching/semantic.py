"""Semantic matching: compare the MEANING of a requirement with each piece of CV evidence.

Each requirement and each evidence unit becomes a unit-length vector; their dot product is the
cosine similarity. A high value means "these texts talk about similar things". It does NOT prove
that the candidate has the qualification: "no experience with Java" is also similar to "Java
experience". That is why similarity can only ever produce the status "possible".
"""

from __future__ import annotations

import numpy as np

from ai_engine.matching.embedders import Embedder


class SemanticMatcher:
    def __init__(self, embedder: Embedder) -> None:
        self.embedder = embedder

    def similarity(self, queries: list[str], documents: list[str]) -> np.ndarray:
        """Cosine similarity of every query with every document (queries x documents)."""
        if not queries or not documents:
            return np.zeros((len(queries), len(documents)))
        return self.embedder.encode(queries) @ self.embedder.encode(documents).T

    def describe(self) -> str:
        return f"{self.embedder.name}; {self.embedder.cache_key}"


def top_indices(scores: np.ndarray, limit: int = 3) -> list[int]:
    """Indices of the highest scores, best first; ties keep the original order."""
    return [int(index) for index in np.argsort(-scores, kind="stable")[:limit]]
