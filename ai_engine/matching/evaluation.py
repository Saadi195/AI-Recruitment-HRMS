"""Evaluation harness: compare system results with HUMAN labels.

It never creates labels. Unlabelled pairs are counted and skipped. Results are reported separately
for each label source, and synthetic or category-proxy labels are never mixed into the human ones.
Only aggregate numbers are produced.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from ai_engine.matching import metrics
from ai_engine.matching.schemas import MatchResult

LabelSource = Literal["team_annotation", "hr_annotation", "category_proxy", "synthetic"]
# Manifests are read with "utf-8-sig": it accepts ordinary UTF-8 and also a leading byte-order mark
# (BOM), which some Windows editors add when an annotator saves the file.
MANIFEST_ENCODING = "utf-8-sig"


class RequirementLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    requirement_id: str
    status: Literal["met", "partial", "not_evidenced", "contradicted"] | None = None
    supporting_block_ids: list[str] = Field(default_factory=list)


class PairLabel(BaseModel):
    model_config = ConfigDict(extra="forbid")
    pair_id: str
    job_id: str
    candidate_file: str = ""
    overall_label: int | None = Field(default=None, ge=0, le=3)
    requirement_labels: list[RequirementLabel] = Field(default_factory=list)
    annotator_id: str | None = None
    annotated_on: str | None = None
    notes: str = ""


def load_labels(path: str | Path) -> list[PairLabel]:
    lines = Path(path).read_text(encoding=MANIFEST_ENCODING).splitlines()
    return [PairLabel.model_validate_json(line) for line in lines if line.strip()]


METHODS = {
    "tfidf": ("tfidf_mean_best_required", "lexical_evidence"),
    "semantic": ("semantic_mean_best_required", "semantic_evidence"),
}


def evaluate(
    labels: list[PairLabel],
    results: dict[str, MatchResult],
    label_source: LabelSource,
    *,
    k_values: tuple[int, ...] = (1, 3),
) -> dict:
    """Aggregate metrics for one label source. ``results`` maps pair_id to the system result."""
    labelled = [label for label in labels if label.overall_label is not None and label.pair_id in results]
    report: dict = {
        "label_source": label_source,
        "pairs_in_manifest": len(labels),
        "pairs_with_a_label": sum(label.overall_label is not None for label in labels),
        "pairs_evaluated": len(labelled),
    }
    if not labelled:
        report["note"] = "no labelled pairs: no metrics are reported"
        return report

    annotated, predicted = [], []
    for label in labelled:
        by_id = {match.requirement_id: match for match in results[label.pair_id].requirement_matches}
        for item in label.requirement_labels:
            if item.status is not None and item.requirement_id in by_id:
                annotated.append(item.status)
                predicted.append(by_id[item.requirement_id].status)
    report["requirement_labels_used"] = len(annotated)
    report["status_macro_f1"] = metrics.status_macro_f1(annotated, predicted)
    report["false_confirmation_rate"] = metrics.false_confirmation_rate(annotated, predicted)

    per_job: dict[str, list[PairLabel]] = defaultdict(list)
    for label in labelled:
        per_job[label.job_id].append(label)
    for method, (score_field, evidence_field) in METHODS.items():
        if any(getattr(results[label.pair_id], score_field) is None for label in labelled):
            continue
        rankings = [
            [item.overall_label for item in sorted(group, key=lambda g: (-getattr(results[g.pair_id], score_field), g.pair_id))]
            for group in per_job.values()
        ]
        block: dict = {"jobs": len(rankings)}
        for k in k_values:
            block[f"precision@{k}"] = metrics.mean_of([metrics.precision_at_k(r, k) for r in rankings])
            block[f"recall@{k}"] = metrics.mean_of([metrics.recall_at_k(r, k) for r in rankings])
            block[f"ndcg@{k}"] = metrics.mean_of([metrics.ndcg_at_k(r, k) for r in rankings])
        hits, precisions, ranks = [], [], []
        for label in labelled:
            by_id = {match.requirement_id: match for match in results[label.pair_id].requirement_matches}
            for item in label.requirement_labels:
                if item.requirement_id not in by_id:
                    continue
                retrieved = [ref.block_id for hit in getattr(by_id[item.requirement_id], evidence_field) for ref in hit.source_blocks]
                retrieved = list(dict.fromkeys(retrieved))
                hits.append(metrics.evidence_hit_at_k(retrieved, item.supporting_block_ids, 3))
                precisions.append(metrics.evidence_precision_at_k(retrieved, item.supporting_block_ids, 3))
                ranks.append(metrics.reciprocal_rank(retrieved, item.supporting_block_ids))
        block["evidence_hit@3"] = metrics.mean_of(hits)
        block["evidence_precision@3"] = metrics.mean_of(precisions)
        block["evidence_mrr"] = metrics.mean_of(ranks)
        report[method] = block
    return report


def write_aggregate(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
