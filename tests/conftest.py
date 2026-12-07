"""Shared fixtures for the matching tests. All data is invented."""

import importlib.util
from datetime import date
from pathlib import Path

import pytest

from ai_engine.cv_parser.schemas import (
    CandidateIdentity,
    CandidateProfile,
    Certification,
    Education,
    EvidenceReference,
    ScreeningFeatures,
    WorkExperience,
)

ROOT = Path(__file__).resolve().parents[1]
AS_OF = date(2026, 7, 1)
TRAINING_CORPUS = [
    "python developer django rest api postgresql sql docker git",
    "backend software engineer python flask sql queries",
    "accountant financial statements reconciliations accounts payable excel sap",
    "staff accountant month end closing audit tax excel",
    "teacher lesson planning classroom students assessment feedback",
    "nurse patient care medication hospital ward",
    "chef kitchen cooking food safety menu",
    "sales executive clients negotiation targets crm",
    "network engineer routers switches firewalls vpn ospf",
    "human resources recruitment onboarding payroll employee relations",
]


def make_profile(blocks, *, experience=(), education=(), certifications=(), languages=(), name=None, **extra):
    """Build a parsed-CV object directly. ``experience`` etc. are indices into ``blocks``."""
    references = [
        EvidenceReference(page_number=1, block_id=f"p1-b{i}", text=text, bbox=(0.0, i * 10.0, 100.0, i * 10.0 + 8), source="digital")
        for i, text in enumerate(blocks)
    ]

    def section(kind, indices):
        chosen = [references[i] for i in indices]
        return [kind(description="\n".join(r.text for r in chosen), evidence=chosen)] if chosen else []

    return CandidateProfile(
        source_file="synthetic.pdf",
        identity=CandidateIdentity(name=name),
        screening_features=ScreeningFeatures(
            experience=section(WorkExperience, experience),
            education=section(Education, education),
            certifications=section(Certification, certifications),
            languages=list(languages),
        ),
        raw_text=extra.pop("raw_text", ""),
        cleaned_text="\n".join(blocks),
        evidence=references,
        **extra,
    )


@pytest.fixture(scope="session")
def scorer():
    from ai_engine.matching.lexical import TfidfScorer, fit_tfidf

    return TfidfScorer(fit_tfidf(TRAINING_CORPUS, min_df=1))


@pytest.fixture(scope="session")
def jobs():
    from ai_engine.matching.jobs import load_jobs

    return {job.job_id: job for job in load_jobs(ROOT / "datasets" / "jobs")}


@pytest.fixture(scope="session")
def demo_cvs():
    """The generator module for the fictional demonstration CVs."""
    spec = importlib.util.spec_from_file_location("make_matching_cvs", ROOT / "datasets/samples/matching/make_matching_cvs.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def language_model():
    import spacy

    return spacy.load("en_core_web_sm")


@pytest.fixture(scope="session")
def demo_profiles(demo_cvs, language_model, tmp_path_factory):
    """Every demonstration CV, generated afresh and parsed by the real secure pipeline."""
    from ai_engine.cv_parser.pipeline import process_cv

    folder = tmp_path_factory.mktemp("demo_cvs")
    return {
        name: process_cv(demo_cvs.build(name, folder / f"{name}.pdf"), language_model=language_model)
        for name in demo_cvs.CVS
    }
