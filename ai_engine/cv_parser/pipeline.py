"""Evidence-preserving CV extraction pipeline."""

from os import PathLike
from pathlib import Path

from spacy.language import Language

from ai_engine.cv_parser.ocr_engine import extract_ocr_blocks
from ai_engine.cv_parser.pdf_extractor import PDFTextBlock, extract_text_blocks, validate_pdf_path
from ai_engine.cv_parser.schemas import (
    CandidateIdentity,
    CandidateProfile,
    Certification,
    Education,
    EvidenceReference,
    Project,
    ScreeningFeatures,
    Skill,
    WorkExperience,
)
from ai_engine.cv_parser.section_parser import ParsedSection, identify_sections
from ai_engine.cv_parser.security_checks import evidence_from_block, run_security_checks
from ai_engine.ner.entity_extractor import DATE_PATTERN, ExtractedEntities, extract_entities
from ai_engine.preprocessing.text_cleaner import clean_text


def _ordered_blocks(pdf_path: Path, use_ocr: bool) -> list[PDFTextBlock]:
    digital_blocks = extract_text_blocks(pdf_path)
    if not use_ocr:
        return digital_blocks

    ocr_blocks = extract_ocr_blocks(pdf_path)
    ocr_pages = {block.page_number for block in ocr_blocks}
    combined = [block for block in digital_blocks if block.page_number not in ocr_pages]
    combined.extend(ocr_blocks)
    return sorted(combined, key=lambda block: (block.page_number, block.bbox[1], block.bbox[0]))


def _section_evidence(section: ParsedSection | None) -> list[EvidenceReference]:
    return [] if section is None else [evidence_from_block(block) for block in section.blocks]


def _dates_for_section(section: ParsedSection | None) -> list[str]:
    if section is None:
        return []
    return list(
        dict.fromkeys(
            match.group(0)
            for block in section.blocks
            for match in DATE_PATTERN.finditer(block.text)
        )
    )


def _first_person_name(entities: ExtractedEntities) -> str | None:
    for entity in entities.general_entities:
        if entity.label == "PERSON" and entity.block.page_number == 1:
            return entity.text
    return None


def _screening_features(
    sections: dict[str, ParsedSection], entities: ExtractedEntities
) -> ScreeningFeatures:
    skill_items = [
        Skill(name=match.text, evidence=[evidence_from_block(match.block)])
        for match in entities.skills
    ]
    education_section = sections.get("education")
    experience_section = sections.get("experience")
    projects_section = sections.get("projects")
    certifications_section = sections.get("certifications")
    languages_section = sections.get("languages")

    return ScreeningFeatures(
        skills=skill_items,
        education=(
            [
                Education(
                    description=education_section.text,
                    dates=_dates_for_section(education_section),
                    evidence=_section_evidence(education_section),
                )
            ]
            if education_section and education_section.text
            else []
        ),
        experience=(
            [
                WorkExperience(
                    description=experience_section.text,
                    dates=_dates_for_section(experience_section),
                    evidence=_section_evidence(experience_section),
                )
            ]
            if experience_section and experience_section.text
            else []
        ),
        projects=(
            [
                Project(
                    description=projects_section.text,
                    evidence=_section_evidence(projects_section),
                )
            ]
            if projects_section and projects_section.text
            else []
        ),
        certifications=(
            [
                Certification(
                    description=certifications_section.text,
                    dates=_dates_for_section(certifications_section),
                    evidence=_section_evidence(certifications_section),
                )
            ]
            if certifications_section and certifications_section.text
            else []
        ),
        languages=(
            [part.strip() for part in languages_section.text.split(",") if part.strip()]
            if languages_section
            else []
        ),
    )


def process_cv(
    pdf_path: str | PathLike[str],
    *,
    use_ocr: bool = True,
    language_model: Language | None = None,
) -> CandidateProfile:
    """Run extraction, OCR fallback, cleaning, parsing, and validation."""
    path = validate_pdf_path(pdf_path)
    blocks = _ordered_blocks(path, use_ocr)
    raw_text = "\n".join(block.text for block in blocks)
    cleaned = clean_text(raw_text)
    cleaned_blocks: list[PDFTextBlock] = []
    for block in blocks:
        cleaned_block_text = clean_text(block.text).cleaned_text
        if cleaned_block_text:
            cleaned_blocks.append(
                PDFTextBlock(
                    page_number=block.page_number,
                    block_id=block.block_id,
                    text=cleaned_block_text,
                    bbox=block.bbox,
                    source=block.source,
                    raw_text=block.text,
                )
            )
    sections = identify_sections(cleaned_blocks)
    entities = extract_entities(
        cleaned_blocks,
        language_model=language_model,
    )
    summary_section = sections.get("summary")

    return CandidateProfile(
        source_file=path.name,
        identity=CandidateIdentity(
            name=_first_person_name(entities),
            email=entities.email,
            phone=entities.phone,
        ),
        screening_features=_screening_features(sections, entities),
        summary=summary_section.text if summary_section else None,
        raw_text=cleaned.raw_text,
        cleaned_text=cleaned.cleaned_text,
        evidence=[evidence_from_block(block) for block in cleaned_blocks],
        security_flags=run_security_checks(blocks),
    )


def save_profile(profile: CandidateProfile, output_path: str | PathLike[str]) -> Path:
    """Validate and save a candidate profile as UTF-8 JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated = CandidateProfile.model_validate(profile.model_dump())
    path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
    return path
