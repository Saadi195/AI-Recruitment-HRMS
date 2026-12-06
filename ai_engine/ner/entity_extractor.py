"""Conservative contact, entity, date, and technical-skill extraction."""

from dataclasses import dataclass, field
import re
from typing import Iterable

import spacy
from spacy.language import Language

from ai_engine.cv_parser.pdf_extractor import PDFTextBlock


DEFAULT_TECHNICAL_SKILLS = {
    "Python",
    "Java",
    "JavaScript",
    "TypeScript",
    "C++",
    "C#",
    ".NET",
    "Node.js",
    "React",
    "Flutter",
    "Django",
    "Flask",
    "SQL",
    "PostgreSQL",
    "MySQL",
    "SQLite",
    "Firebase",
    "Pandas",
    "NumPy",
    "scikit-learn",
    "spaCy",
    "PyTorch",
    "TensorFlow",
    "Git",
    "Docker",
    "REST API",
}

EMAIL_PATTERN = re.compile(r"(?<![\w.+-])[\w.+-]+@[\w-]+(?:\.[\w-]+)+", re.IGNORECASE)
PHONE_PATTERN = re.compile(r"(?<!\w)(?:\+?\d[\d ()-]{7,}\d)(?!\w)")
DATE_PATTERN = re.compile(
    r"\b(?:(?:Jan(?:uary)?|Feb(?:ruary)?|Mar(?:ch)?|Apr(?:il)?|May|Jun(?:e)?|"
    r"Jul(?:y)?|Aug(?:ust)?|Sep(?:tember)?|Oct(?:ober)?|Nov(?:ember)?|Dec(?:ember)?)\s+)?"
    r"(?:19|20)\d{2}(?:\s*(?:-|–|—|to)\s*(?:Present|Current|(?:19|20)\d{2}))?\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class EntityMatch:
    text: str
    label: str
    block: PDFTextBlock


@dataclass
class ExtractedEntities:
    email: str | None = None
    phone: str | None = None
    general_entities: list[EntityMatch] = field(default_factory=list)
    skills: list[EntityMatch] = field(default_factory=list)
    dates: list[EntityMatch] = field(default_factory=list)


def load_language_model() -> Language:
    """Load the configured pretrained English model."""
    try:
        return spacy.load("en_core_web_sm")
    except OSError as error:
        raise RuntimeError(
            "spaCy model en_core_web_sm is missing; run: "
            "python -m spacy download en_core_web_sm"
        ) from error


def _skill_pattern(skill: str) -> re.Pattern[str]:
    escaped = re.escape(skill)
    return re.compile(rf"(?<![\w+.#]){escaped}(?![\w+.#])", re.IGNORECASE)


def extract_entities(
    blocks: list[PDFTextBlock],
    *,
    language_model: Language | None = None,
    technical_skills: Iterable[str] = DEFAULT_TECHNICAL_SKILLS,
) -> ExtractedEntities:
    """Extract only entities directly supported by source blocks."""
    model = language_model or load_language_model()
    result = ExtractedEntities()
    seen_skills: set[str] = set()
    seen_dates: set[tuple[str, str]] = set()

    for block in blocks:
        if result.email is None and (email := EMAIL_PATTERN.search(block.text)):
            result.email = email.group(0)
        if result.phone is None and (phone := PHONE_PATTERN.search(block.text)):
            result.phone = phone.group(0).strip()

        document = model(block.text)
        result.general_entities.extend(
            EntityMatch(entity.text, entity.label_, block)
            for entity in document.ents
            if entity.label_ in {"PERSON", "ORG", "GPE", "DATE"}
        )

        for skill in technical_skills:
            if skill.casefold() not in seen_skills and _skill_pattern(skill).search(block.text):
                result.skills.append(EntityMatch(skill, "SKILL", block))
                seen_skills.add(skill.casefold())

        for date_match in DATE_PATTERN.finditer(block.text):
            key = (date_match.group(0).casefold(), block.block_id)
            if key not in seen_dates:
                result.dates.append(EntityMatch(date_match.group(0), "DATE", block))
                seen_dates.add(key)

    return result
