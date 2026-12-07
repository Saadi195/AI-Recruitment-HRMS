"""Turn text into vectors.

``SentenceTransformerEmbedder`` is the real semantic model (Sentence-BERT). It runs on the CPU,
loads only from a local folder, never goes online and never runs code shipped with a model.

``HashingEmbedder`` is NOT semantic. It is a dependency-free stand-in that lets the rest of the
engine be tested where PyTorch is not installed.

``CachedEmbedder`` stores vectors on disk so a CV is encoded once. File names are hashes and the
files hold numbers only, but vectors are derived from CV text: treat the cache as personal data.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Protocol

import numpy as np

from ai_engine.matching.evidence import DEFAULT_MAX_TOKENS, approximate_token_count
from ai_engine.matching.lexical import TOKEN_PATTERN

DEFAULT_SBERT_DIR = Path("models/sbert/all-MiniLM-L6-v2")
DEFAULT_CACHE_DIR = Path("datasets/processed/embedding_cache")
PROVENANCE_FILE = "MODEL_PROVENANCE.json"


class Embedder(Protocol):
    name: str
    cache_key: str  # changes whenever the model or its settings change
    max_tokens: int  # longest input (without special tokens) that is not truncated

    def count_tokens(self, text: str) -> int: ...

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        """Return one unit-length row per text."""
        ...


def _unit_rows(matrix: np.ndarray) -> np.ndarray:
    lengths = np.linalg.norm(matrix, axis=1, keepdims=True)
    return (matrix / np.where(lengths == 0, 1.0, lengths)).astype(np.float32)


class HashingEmbedder:
    """Deterministic hashed bag of words. For tests only: it does not understand meaning."""

    name = "hashing-bag-of-words (test stand-in, NOT semantic)"
    max_tokens = DEFAULT_MAX_TOKENS

    def __init__(self, dimension: int = 384) -> None:
        self.dimension = dimension
        self.cache_key = f"hashing-v1-{dimension}"

    def count_tokens(self, text: str) -> int:
        return approximate_token_count(text)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        matrix = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for row, text in enumerate(texts):
            words = re.findall(TOKEN_PATTERN, text.casefold())
            for term in words + [f"{a} {b}" for a, b in zip(words, words[1:])]:
                digest = int(hashlib.sha256(term.encode("utf-8")).hexdigest()[:12], 16)
                matrix[row, digest % self.dimension] += 1.0 if (digest >> 40) & 1 else -1.0
        return _unit_rows(matrix)


class SentenceTransformerEmbedder:
    """Sentence-BERT on the CPU, offline, from a local model folder."""

    name = "sentence-transformers"

    def __init__(self, model_dir: str | Path = DEFAULT_SBERT_DIR, *, batch_size: int = 32) -> None:
        model_dir = Path(model_dir)
        if not (model_dir / "modules.json").is_file():
            raise FileNotFoundError("SBERT model folder not found; see docs/matching_design.md for the one-time download")
        # Inference must work without a network connection and must not report usage.
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
        from sentence_transformers import SentenceTransformer  # imported late: optional dependency

        self._model = SentenceTransformer(
            str(model_dir),
            device="cpu",
            trust_remote_code=False,
            local_files_only=True,
            model_kwargs={"use_safetensors": True},
        )
        self.batch_size = batch_size
        self.model_name = model_dir.name
        provenance = model_dir / PROVENANCE_FILE
        self.revision = json.loads(provenance.read_text(encoding="utf-8"))["revision"] if provenance.is_file() else "unknown"
        tokenizer = self._model.tokenizer
        self.max_tokens = int(self._model.max_seq_length) - int(tokenizer.num_special_tokens_to_add())
        self.cache_key = f"{self.model_name}@{self.revision}-len{self._model.max_seq_length}"

    @property
    def device(self) -> str:
        return str(self._model.device)

    def count_tokens(self, text: str) -> int:
        return len(self._model.tokenizer(text, add_special_tokens=False, truncation=False, verbose=False)["input_ids"])

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        if not texts:
            return np.zeros((0, 384), dtype=np.float32)
        vectors = self._model.encode(
            list(texts),
            batch_size=self.batch_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
        return np.asarray(vectors, dtype=np.float32)


class CachedEmbedder:
    """Wrap an embedder with a vector cache keyed by SHA-256 of (model, text).

    Vectors are kept in memory and, unless ``directory`` is None, also on disk. Use None for
    one-off runs over many real resumes, so that nothing derived from them is left behind.
    """

    def __init__(self, inner: Embedder, directory: str | Path | None = DEFAULT_CACHE_DIR) -> None:
        self.inner = inner
        self.directory = None if directory is None else Path(directory)
        self._memory: dict[str, np.ndarray] = {}
        self.name = inner.name
        self.cache_key = inner.cache_key
        self.max_tokens = inner.max_tokens
        self.hits = 0
        self.misses = 0

    def count_tokens(self, text: str) -> int:
        return self.inner.count_tokens(text)

    def _digest(self, text: str) -> str:
        return hashlib.sha256(f"{self.cache_key}\x00{text}".encode("utf-8")).hexdigest()

    def _lookup(self, digest: str) -> np.ndarray | None:
        if digest not in self._memory and self.directory is not None:
            path = self.directory / digest[:2] / f"{digest}.npy"
            if path.is_file():
                self._memory[digest] = np.load(path, allow_pickle=False)
        return self._memory.get(digest)

    def _store(self, digest: str, vector: np.ndarray) -> None:
        self._memory[digest] = vector
        if self.directory is not None:
            path = self.directory / digest[:2] / f"{digest}.npy"
            path.parent.mkdir(parents=True, exist_ok=True)
            np.save(path, vector, allow_pickle=False)

    def encode(self, texts: Sequence[str]) -> np.ndarray:
        digests = [self._digest(text) for text in texts]
        vectors = [self._lookup(digest) for digest in digests]
        missing = [index for index, vector in enumerate(vectors) if vector is None]
        self.hits += len(texts) - len(missing)
        self.misses += len(missing)
        if missing:
            for index, vector in zip(missing, self.inner.encode([texts[index] for index in missing])):
                self._store(digests[index], vector)
                vectors[index] = vector
        if not vectors:
            return self.inner.encode([])
        return np.vstack(vectors).astype(np.float32)
