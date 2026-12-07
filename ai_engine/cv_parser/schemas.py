"""Validated output models for the CV extraction pipeline."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class EvidenceReference(StrictModel):
    page_number: int = Field(ge=1)
    block_id: str
    text: str
    bbox: tuple[float, float, float, float] | None = None
    source: Literal["digital", "ocr"]


class SecurityFlag(StrictModel):
    category: str
    message: str
    evidence: EvidenceReference | None = None


class QuarantinedEvidence(StrictModel):
    """Suspicious text kept ONLY as restricted audit evidence.

    It is never used for skills, cleaned text, classification or scoring.
    ``confirmed_hidden`` text could not realistically be read by a person (for example
    white on white). ``needs_review`` text is hard to read but may be legitimate, so a
    human must decide.
    """

    status: Literal["confirmed_hidden", "needs_review"]
    reason: str
    evidence: EvidenceReference


class CandidateIdentity(StrictModel):
    name: str | None = None
    email: str | None = None
    phone: str | None = None


class Skill(StrictModel):
    name: str
    evidence: list[EvidenceReference] = Field(default_factory=list)


class Education(StrictModel):
    description: str
    institution: str | None = None
    qualification: str | None = None
    dates: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)


class WorkExperience(StrictModel):
    description: str
    organization: str | None = None
    role: str | None = None
    dates: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)


class Project(StrictModel):
    description: str
    name: str | None = None
    evidence: list[EvidenceReference] = Field(default_factory=list)


class Certification(StrictModel):
    description: str
    name: str | None = None
    dates: list[str] = Field(default_factory=list)
    evidence: list[EvidenceReference] = Field(default_factory=list)


class ScreeningFeatures(StrictModel):
    skills: list[Skill] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    experience: list[WorkExperience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)


class CandidateProfile(StrictModel):
    """Structured CV profile.

    TRUSTED inputs for classification and scoring: ``screening_features``, ``identity``,
    ``cleaned_text`` and ``evidence``. They never contain quarantined text.

    AUDIT-ONLY (never use for scoring): ``raw_text`` (everything extracted, including
    suspicious text), ``quarantined_evidence``, ``unverified_skills`` and ``security_flags``.
    """

    source_file: str
    identity: CandidateIdentity = Field(default_factory=CandidateIdentity)
    screening_features: ScreeningFeatures = Field(default_factory=ScreeningFeatures)
    summary: str | None = None
    raw_text: str
    cleaned_text: str
    evidence: list[EvidenceReference] = Field(default_factory=list)
    quarantined_evidence: list[QuarantinedEvidence] = Field(default_factory=list)
    unverified_skills: list[Skill] = Field(default_factory=list)
    security_flags: list[SecurityFlag] = Field(default_factory=list)
    requires_human_review: bool = True
