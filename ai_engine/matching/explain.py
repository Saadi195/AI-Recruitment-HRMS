"""Plain-language explanations built from fixed templates (no generative model writes them)."""

from __future__ import annotations

from ai_engine.matching.schemas import DeterministicResult, EvidenceHit, MatchResult, RequirementStatus


def _places(hits: tuple[EvidenceHit, ...]) -> str:
    refs = [f"{ref.block_id} (page {ref.page_number})" for hit in hits[:1] for ref in hit.source_blocks[:3]]
    return ", ".join(refs)


def explain(
    status: RequirementStatus,
    deterministic: DeterministicResult | None,
    lexical: tuple[EvidenceHit, ...],
    semantic: tuple[EvidenceHit, ...],
) -> str:
    if status == "confirmed":
        return f"Confirmed by rule: {deterministic.detail}."
    if status == "partial":
        return f"Partly shown: {deterministic.detail}."
    if status == "contradicted":
        return f"Explicit evidence against: {deterministic.detail}. Please verify."
    if status == "possible":
        parts = []
        if semantic and semantic[0].semantic_score is not None:
            parts.append(f"closest meaning {semantic[0].semantic_score:.2f} at {_places(semantic)}")
        if lexical and lexical[0].lexical_score:
            terms = ", ".join(lexical[0].shared_terms) or "none"
            parts.append(f"word overlap {lexical[0].lexical_score:.2f} (shared terms: {terms}) at {_places(lexical)}")
        rule = f" Rule result: {deterministic.detail}." if deterministic else ""
        return f"Possibly relevant, NOT verified: {'; '.join(parts)}.{rule} A person must check the evidence."
    rule = f" Rule result: {deterministic.detail}." if deterministic else ""
    return f"Not evidenced: nothing relevant was found.{rule} This is unknown, not a failed requirement."


def summary_lines(result: MatchResult) -> list[str]:
    """Counts only (no CV text), safe to print."""
    lines = []
    for label, coverage in (("required", result.required_coverage), ("preferred", result.preferred_coverage)):
        lines.append(
            f"{label:9s}: {coverage.confirmed} confirmed, {coverage.partial} partial, {coverage.possible} possible, "
            f"{coverage.not_evidenced} not evidenced (unknown), {coverage.contradicted} contradicted of {coverage.total}"
        )
    return lines
