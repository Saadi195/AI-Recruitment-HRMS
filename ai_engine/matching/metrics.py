"""Evaluation metrics for ranking, evidence retrieval, requirement status, latency and memory.

Relevance labels are 0 (unrelated), 1 (weak), 2 (moderate), 3 (strong). For precision and recall a
pair counts as relevant from level 2. A metric that cannot be computed returns ``None`` instead of
a made-up number.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Callable, Sequence

from sklearn.metrics import f1_score

RELEVANT_FROM = 2
ANNOTATION_STATUSES = ("met", "partial", "not_evidenced", "contradicted")
# How system statuses compare with annotator statuses. "possible" makes no claim that the
# requirement is met, so it counts as "not_evidenced".
SYSTEM_TO_ANNOTATION = {
    "confirmed": "met", "partial": "partial", "possible": "not_evidenced",
    "not_evidenced": "not_evidenced", "contradicted": "contradicted",
}


def precision_at_k(ranked_relevance: Sequence[int], k: int) -> float | None:
    top = ranked_relevance[:k]
    return None if not top else sum(value >= RELEVANT_FROM for value in top) / len(top)


def recall_at_k(ranked_relevance: Sequence[int], k: int) -> float | None:
    total = sum(value >= RELEVANT_FROM for value in ranked_relevance)
    return None if not total else sum(value >= RELEVANT_FROM for value in ranked_relevance[:k]) / total


def _dcg(values: Sequence[int]) -> float:
    return sum((2**value - 1) / math.log2(position + 2) for position, value in enumerate(values))


def ndcg_at_k(ranked_relevance: Sequence[int], k: int) -> float | None:
    """Graded ranking quality: 1.0 means the most relevant candidates are at the top."""
    ideal = _dcg(sorted(ranked_relevance, reverse=True)[:k])
    return None if ideal == 0 else _dcg(ranked_relevance[:k]) / ideal


def evidence_hit_at_k(retrieved: Sequence[str], supporting: Sequence[str], k: int = 3) -> float | None:
    """1.0 if any of the top-k retrieved blocks is one the annotator marked as support."""
    if not supporting:
        return None
    return float(any(block in set(supporting) for block in retrieved[:k]))


def evidence_precision_at_k(retrieved: Sequence[str], supporting: Sequence[str], k: int = 3) -> float | None:
    if not supporting or not retrieved[:k]:
        return None
    return sum(block in set(supporting) for block in retrieved[:k]) / len(retrieved[:k])


def reciprocal_rank(retrieved: Sequence[str], supporting: Sequence[str]) -> float | None:
    if not supporting:
        return None
    return next((1 / position for position, block in enumerate(retrieved, 1) if block in set(supporting)), 0.0)


def status_macro_f1(annotated: Sequence[str], predicted_system: Sequence[str]) -> float | None:
    if not annotated:
        return None
    predicted = [SYSTEM_TO_ANNOTATION[status] for status in predicted_system]
    labels = sorted(set(annotated) | set(predicted))
    return float(f1_score(list(annotated), predicted, labels=labels, average="macro", zero_division=0))


def false_confirmation_rate(annotated: Sequence[str], predicted_system: Sequence[str]) -> float | None:
    """Of the requirements annotators found NOT met or not evidenced, the share the system
    nevertheless called "confirmed". This is the most harmful kind of error."""
    cases = [p for a, p in zip(annotated, predicted_system) if a in ("not_evidenced", "contradicted")]
    return None if not cases else sum(p == "confirmed" for p in cases) / len(cases)


def mean_of(values: Sequence[float | None]) -> float | None:
    known = [value for value in values if value is not None]
    return None if not known else sum(known) / len(known)


def process_memory_mb() -> tuple[float, float] | None:
    """(current, peak) memory of this process in MB, or None if it cannot be read."""
    try:
        import psutil
    except ImportError:
        return None
    info = psutil.Process(os.getpid()).memory_info()
    peak = getattr(info, "peak_wset", info.rss)
    return info.rss / 1e6, peak / 1e6


def time_call(function: Callable[[], object], repeats: int = 1) -> float:
    """Median wall-clock seconds of ``function`` over ``repeats`` calls."""
    durations = []
    for _ in range(repeats):
        started = time.perf_counter()
        function()
        durations.append(time.perf_counter() - started)
    return sorted(durations)[len(durations) // 2]
