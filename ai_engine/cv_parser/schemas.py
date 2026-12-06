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
    source_file: str
    identity: CandidateIdentity = Field(default_factory=CandidateIdentity)
    screening_features: ScreeningFeatures = Field(default_factory=ScreeningFeatures)
    summary: str | None = None
    raw_text: str
    cleaned_text: str
    evidence: list[EvidenceReference] = Field(default_factory=list)
    security_flags: list[SecurityFlag] = Field(default_factory=list)
    requires_human_review: bool = True
