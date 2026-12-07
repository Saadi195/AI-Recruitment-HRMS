"""Data models for CV-job matching.

Two sides are kept strictly apart:

* the JOB side is written by recruiters / the team and is frozen: nothing found in a CV can
  change a requirement, a threshold or a weight;
* the CANDIDATE side contains only trusted, scrubbed evidence text with references back to the
  original page and block.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Frozen(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)


# ---- job side -----------------------------------------------------------------------
RequirementKind = Literal[
    "skill", "experience", "education", "certification", "language", "domain", "responsibility"
]
Priority = Literal["required", "preferred"]
DegreeLevel = Literal["high_school", "diploma", "bachelor", "master", "doctorate"]
LanguageLevel = Literal["basic", "intermediate", "fluent", "native"]


class DeterministicCheck(Frozen):
    """A rule that can be verified from explicit text, without any similarity model.

    * ``keywords``   one of the listed terms appears in trusted evidence
    * ``min_degree`` a qualification of at least this level appears; with ``terms`` it must also
                     name one of those subjects, otherwise the result is only "partial"
    * ``min_years``  dated or explicitly stated experience reaches this many years;
                     with ``terms`` only experience entries mentioning one of them count
    * ``language``   the language is listed (optionally with at least ``min_level``)
    """

    type: Literal["keywords", "min_degree", "min_years", "language"]
    terms: tuple[str, ...] = ()
    min_degree: DegreeLevel | None = None
    min_years: float | None = Field(default=None, gt=0, le=50)
    language: str | None = None
    min_level: LanguageLevel | None = None

    @model_validator(mode="after")
    def _has_what_its_type_needs(self) -> "DeterministicCheck":
        missing = {
            "keywords": not self.terms,
            "min_degree": self.min_degree is None,
            "min_years": self.min_years is None,
            "language": not self.language,
        }[self.type]
        if missing:
            raise ValueError(f"a '{self.type}' check is missing its value")
        return self


class Requirement(Frozen):
    requirement_id: str = Field(min_length=1)
    kind: RequirementKind
    priority: Priority
    text: str = Field(min_length=3)
    keywords: tuple[str, ...] = ()
    weight: float = Field(default=1.0, ge=0)  # reserved for the later scoring phase; unused now
    check: DeterministicCheck | None = None


class JobRequirements(Frozen):
    schema_version: Literal["1.0"] = "1.0"
    job_id: str = Field(pattern=r"^[a-z0-9][a-z0-9_-]*$")
    title: str = Field(min_length=3)
    description: str = ""
    source: Literal["team_written", "public_dataset", "synthetic"]
    provenance_note: str = ""
    job_family: str = ""  # used only for sampling and proxy experiments, never for matching
    requirements: tuple[Requirement, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _unique_requirement_ids(self) -> "JobRequirements":
        ids = [item.requirement_id for item in self.requirements]
        if len(ids) != len(set(ids)):
            raise ValueError("requirement_id values must be unique within a job")
        return self


# ---- candidate side -----------------------------------------------------------------
SectionName = Literal["education", "experience", "projects", "certifications"]


class BlockRef(Frozen):
    """Where evidence came from. Deliberately holds no text (a block may contain contact data)."""

    page_number: int = Field(ge=1)
    block_id: str
    bbox: tuple[float, float, float, float] | None = None
    source: Literal["digital", "ocr"]


class EvidenceUnit(Frozen):
    unit_id: str
    text: str  # trusted and scrubbed of names, contact details and labelled personal fields
    section: SectionName | None = None
    source_blocks: tuple[BlockRef, ...] = Field(min_length=1)


class ExcludedUnit(Frozen):
    """Evidence that was left out of matching, with the reason (never its text)."""

    reason: Literal["instruction_like_content", "excessive_repetition", "duplicate"]
    source_blocks: tuple[BlockRef, ...]


class TrustedCandidate(Frozen):
    """The ONLY candidate input the matchers accept."""

    candidate_ref: str  # fingerprint of the scrubbed evidence; contains no name or file name
    units: tuple[EvidenceUnit, ...]
    excluded: tuple[ExcludedUnit, ...] = ()
    listed_languages: tuple[str, ...] = ()  # entries of the CV's trusted "Languages" section


# ---- results -------------------------------------------------------------------------
RequirementStatus = Literal["confirmed", "partial", "possible", "not_evidenced", "contradicted"]
"""
confirmed      an explicit rule found the qualification in the trusted text
partial        the rule is only partly satisfied (for example language listed, level not stated)
possible       similar text was retrieved, but nothing verifies the requirement: a human must check
not_evidenced  nothing relevant found. This means UNKNOWN, not "the candidate lacks it"
contradicted   explicit text shows the requirement is not met
"""


class EvidenceHit(Frozen):
    unit_id: str
    source_blocks: tuple[BlockRef, ...]
    snippet: str
    lexical_score: float | None = None
    semantic_score: float | None = None
    shared_terms: tuple[str, ...] = ()


class DeterministicResult(Frozen):
    outcome: Literal["met", "partial", "contradicted", "unknown"]
    detail: str
    unit_ids: tuple[str, ...] = ()


class RequirementMatch(Frozen):
    requirement_id: str
    priority: Priority
    status: RequirementStatus
    lexical_score: float | None = None  # best TF-IDF cosine over the evidence units
    semantic_score: float | None = None  # best embedding cosine over the evidence units
    lexical_evidence: tuple[EvidenceHit, ...] = ()
    semantic_evidence: tuple[EvidenceHit, ...] = ()
    deterministic: DeterministicResult | None = None
    explanation: str


class Coverage(Frozen):
    total: int
    confirmed: int
    partial: int
    possible: int
    not_evidenced: int
    contradicted: int


class MatchResult(Frozen):
    """Explainable comparison of one candidate with one job. There is no hire/reject field."""

    job_id: str
    candidate_ref: str
    requirement_matches: tuple[RequirementMatch, ...]
    required_coverage: Coverage
    preferred_coverage: Coverage
    tfidf_document_similarity: float | None = None
    tfidf_mean_best_required: float | None = None
    semantic_mean_best_required: float | None = None
    excluded_evidence_count: int = 0
    model_info: dict[str, str]
    caveats: tuple[str, ...]
    requires_human_review: Literal[True] = True
