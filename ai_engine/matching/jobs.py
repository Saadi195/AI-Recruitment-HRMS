"""Load recruiter-authored job requirement files (JSON).

Job files are the only source of requirements. Nothing here ever reads candidate data.
"""

from __future__ import annotations

from pathlib import Path

from ai_engine.matching.schemas import JobRequirements

MAX_JOB_FILE_BYTES = 200_000


def load_job(path: str | Path) -> JobRequirements:
    """Read and strictly validate one job file."""
    path = Path(path)
    if path.stat().st_size > MAX_JOB_FILE_BYTES:
        raise ValueError("job file is unexpectedly large")
    return JobRequirements.model_validate_json(path.read_text(encoding="utf-8"))


def load_jobs(directory: str | Path) -> list[JobRequirements]:
    """Load every ``*.json`` job file in a directory, sorted by file name."""
    jobs = [load_job(path) for path in sorted(Path(directory).glob("*.json"))]
    ids = [job.job_id for job in jobs]
    if len(ids) != len(set(ids)):
        raise ValueError("job_id values must be unique")
    return jobs


def job_as_text(job: JobRequirements) -> str:
    """The whole job as one text, for document-level similarity."""
    parts = [job.title, job.description]
    for requirement in job.requirements:
        parts.append(requirement.text)
        parts.extend(requirement.keywords)
    return "\n".join(part for part in parts if part)


def requirement_query(text: str, keywords: tuple[str, ...]) -> str:
    """The search text for one requirement: its sentence plus recruiter-provided keywords."""
    return " ".join((text, *keywords))
