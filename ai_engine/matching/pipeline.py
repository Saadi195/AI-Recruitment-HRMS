"""Compare one trusted candidate with one job and explain the result.

Status of each requirement, in this order:
  1. a rule found an explicit contradiction        -> contradicted
  2. a rule found the qualification                -> confirmed
  3. a rule found part of it                       -> partial
  4. similar text was retrieved (TF-IDF or SBERT)  -> possible (a person must check)
  5. otherwise                                     -> not_evidenced (unknown)
Similarity alone can never produce "confirmed" or "contradicted".
Nothing here ranks for a decision or removes a candidate.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import date

from ai_engine.cv_parser.schemas import CandidateProfile
from ai_engine.matching.deterministic import run_check
from ai_engine.matching.evidence import DEFAULT_MAX_TOKENS, approximate_token_count, build_candidate
from ai_engine.matching.explain import explain
from ai_engine.matching.jobs import job_as_text, requirement_query
from ai_engine.matching.lexical import TfidfScorer
from ai_engine.matching.schemas import (
    Coverage,
    EvidenceHit,
    JobRequirements,
    MatchResult,
    RequirementMatch,
    TrustedCandidate,
)
from ai_engine.matching.semantic import SemanticMatcher, top_indices

SNIPPET_CHARACTERS = 200


@dataclass(frozen=True)
class MatcherSettings:
    """PROVISIONAL cut-offs for the status "possible". They are NOT calibrated on labelled data;
    calibrate them on the annotated development pairs before relying on them."""

    top_k: int = 3
    lexical_possible: float = 0.10
    semantic_possible: float = 0.40
    version: str = "provisional-uncalibrated-1"


def candidate_from_profile(profile: CandidateProfile, semantic: SemanticMatcher | None = None) -> TrustedCandidate:
    """Chunk with the embedding model's own tokenizer when there is one."""
    if semantic is None:
        return build_candidate(profile, count_tokens=approximate_token_count, max_tokens=DEFAULT_MAX_TOKENS)
    return build_candidate(profile, count_tokens=semantic.embedder.count_tokens, max_tokens=semantic.embedder.max_tokens)


def _coverage(matches: list[RequirementMatch], priority: str) -> Coverage:
    statuses = [match.status for match in matches if match.priority == priority]
    names = ("confirmed", "partial", "possible", "not_evidenced", "contradicted")
    return Coverage(total=len(statuses), **{name: statuses.count(name) for name in names})


def match_candidate(
    job: JobRequirements,
    candidate: TrustedCandidate,
    *,
    lexical: TfidfScorer | None = None,
    semantic: SemanticMatcher | None = None,
    settings: MatcherSettings = MatcherSettings(),
    as_of: date | None = None,
) -> MatchResult:
    as_of = as_of or date.today()
    units = candidate.units
    texts = [unit.text for unit in units]
    queries = [requirement_query(item.text, item.keywords) for item in job.requirements]
    lexical_matrix, query_vectors, unit_vectors = lexical.compare(queries, texts) if lexical and texts else (None, None, None)
    semantic_matrix = semantic.similarity(queries, texts) if semantic else None

    matches: list[RequirementMatch] = []
    for row, requirement in enumerate(job.requirements):
        lexical_hits: list[EvidenceHit] = []
        if lexical_matrix is not None and units:
            for index in top_indices(lexical_matrix[row], settings.top_k):
                if lexical_matrix[row][index] > 0:
                    unit = units[index]
                    lexical_hits.append(EvidenceHit(
                        unit_id=unit.unit_id, source_blocks=unit.source_blocks, snippet=unit.text[:SNIPPET_CHARACTERS],
                        lexical_score=round(float(lexical_matrix[row][index]), 4),
                        shared_terms=lexical.top_terms(query_vectors[row], unit_vectors[index]),
                    ))
        semantic_hits: list[EvidenceHit] = []
        if semantic_matrix is not None and units:
            for index in top_indices(semantic_matrix[row], settings.top_k):
                unit = units[index]
                semantic_hits.append(EvidenceHit(
                    unit_id=unit.unit_id, source_blocks=unit.source_blocks, snippet=unit.text[:SNIPPET_CHARACTERS],
                    semantic_score=round(float(semantic_matrix[row][index]), 4),
                ))
        best_lexical = lexical_hits[0].lexical_score if lexical_hits else (0.0 if lexical else None)
        best_semantic = semantic_hits[0].semantic_score if semantic_hits else (0.0 if semantic else None)

        deterministic = run_check(requirement.check, candidate, as_of) if requirement.check else None
        if deterministic and deterministic.outcome == "contradicted":
            status = "contradicted"
        elif deterministic and deterministic.outcome == "met":
            status = "confirmed"
        elif deterministic and deterministic.outcome == "partial":
            status = "partial"
        elif (best_lexical or 0) >= settings.lexical_possible or (best_semantic or 0) >= settings.semantic_possible:
            status = "possible"
        else:
            status = "not_evidenced"

        matches.append(RequirementMatch(
            requirement_id=requirement.requirement_id, priority=requirement.priority, status=status,
            lexical_score=best_lexical, semantic_score=best_semantic,
            lexical_evidence=tuple(lexical_hits), semantic_evidence=tuple(semantic_hits),
            deterministic=deterministic,
            explanation=explain(status, deterministic, tuple(lexical_hits), tuple(semantic_hits)),
        ))

    # Descriptive summaries for comparing the two methods. They are not a hiring score.
    scored = [m for m in matches if m.priority == "required"] or matches
    mean = lambda values: round(sum(values) / len(values), 4)  # noqa: E731
    document = None
    if lexical:
        document = round(float(lexical.similarity([job_as_text(job)], [" ".join(texts)])[0][0]), 4) if texts else 0.0

    info = {"thresholds": settings.version, "as_of": as_of.isoformat()}
    if lexical:
        info["lexical"] = lexical.describe()
    if semantic:
        info["semantic"] = semantic.describe()
    caveats = [
        "Similarity is not proof of a qualification.",
        "'not_evidenced' means unknown, not that the candidate lacks it.",
        "Cut-offs for 'possible' are provisional and not calibrated on labelled data.",
        "A person must review the evidence; no candidate is rejected automatically.",
    ]
    if candidate.excluded:
        caveats.append(f"{len(candidate.excluded)} passage(s) were left out of matching (instruction-like, repetitive or duplicate).")
    return MatchResult(
        job_id=job.job_id,
        candidate_ref=candidate.candidate_ref,
        requirement_matches=tuple(matches),
        required_coverage=_coverage(matches, "required"),
        preferred_coverage=_coverage(matches, "preferred"),
        tfidf_document_similarity=document,
        tfidf_mean_best_required=mean([m.lexical_score for m in scored]) if lexical else None,
        semantic_mean_best_required=mean([m.semantic_score for m in scored]) if semantic else None,
        excluded_evidence_count=len(candidate.excluded),
        model_info=info,
        caveats=tuple(caveats),
    )
