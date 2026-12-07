"""Evidence-preserving CV extraction pipeline."""

from os import PathLike
from pathlib import Path

import spacy
from spacy.language import Language

from ai_engine.cv_parser.ocr_engine import OCRProcessingError, extract_ocr_blocks
from ai_engine.cv_parser.pdf_extractor import (
    PDFLimits,
    PDFTextBlock,
    extract_text_blocks,
    validate_pdf_path,
)
from ai_engine.cv_parser.schemas import (
    CandidateIdentity,
    CandidateProfile,
    Certification,
    Education,
    EvidenceReference,
    Project,
    QuarantinedEvidence,
    ScreeningFeatures,
    SecurityFlag,
    Skill,
    WorkExperience,
)
from ai_engine.cv_parser.section_parser import ParsedSection, identify_sections
from ai_engine.cv_parser.security_checks import (
    CONFIRMED,
    HiddenTextReport,
    analyze_hidden_text,
    evidence_from_block,
    run_security_checks,
    verify_scan_text_layer,
)
from ai_engine.ner.entity_extractor import DATE_PATTERN, ExtractedEntities, extract_entities
from ai_engine.preprocessing.text_cleaner import clean_text


def _collect_blocks(
    pdf_path: Path,
    use_ocr: bool,
    limits: PDFLimits,
    report: HiddenTextReport,
    warnings: list[SecurityFlag],
) -> tuple[list[PDFTextBlock], list[PDFTextBlock]]:
    """Return (all extracted blocks for auditing, trusted blocks for extraction).

    Trusted blocks are: digital text that passed the hidden-text checks (with any
    suspicious spans removed from inside the block), plus OCR text for pages that
    have no usable embedded text and for searchable scans, whose embedded text
    layer is never trusted.
    """
    digital_blocks = extract_text_blocks(pdf_path, limits)
    ocr_blocks: list[PDFTextBlock] = []
    ocr_error: OCRProcessingError | None = None
    if use_ocr:
        try:
            ocr_blocks = extract_ocr_blocks(
                pdf_path, limits=limits, force_pages=report.scan_pages
            )
        except OCRProcessingError as error:
            ocr_error = error
            warnings.append(
                SecurityFlag(
                    category="ocr_unavailable",
                    message=(
                        f"OCR could not run ({error}); pages without trustworthy embedded "
                        "text were skipped. Human review is required."
                    ),
                )
            )
    elif report.scan_pages:
        warnings.append(
            SecurityFlag(
                category="ocr_unavailable",
                message=(
                    "OCR is switched off, so the text layer of scanned pages could not be "
                    "verified and was not used. Human review is required."
                ),
            )
        )
    report.spans.extend(
        verify_scan_text_layer(report, ocr_blocks, ocr_available=use_ocr and ocr_error is None)
    )

    replaced_pages = {block.page_number for block in ocr_blocks} | report.scan_pages
    trusted_digital: list[PDFTextBlock] = []
    for block in digital_blocks:
        if block.page_number in replaced_pages:
            continue
        if block.block_id not in report.trusted_block_text:
            trusted_digital.append(block)
            continue
        remaining = report.trusted_block_text[block.block_id]
        if remaining.strip():
            trusted_digital.append(
                PDFTextBlock(
                    page_number=block.page_number,
                    block_id=block.block_id,
                    text=remaining,
                    bbox=block.bbox,
                    source=block.source,
                )
            )

    if use_ocr:
        trusted_digital.sort(key=lambda block: (block.page_number, block.bbox[1], block.bbox[0]))
    # Pages are either digital or OCR, so a stable sort by page keeps each page's order
    # (top-to-bottom for digital text, Tesseract's reading order for OCR text).
    trusted = sorted([*trusted_digital, *ocr_blocks], key=lambda block: block.page_number)
    all_blocks = sorted([*digital_blocks, *ocr_blocks], key=lambda block: block.page_number)

    if not trusted and ocr_error is not None:
        # A scanned CV cannot be read without OCR, so that is still a clear error.
        raise ocr_error
    return all_blocks, trusted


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


def _quarantined_evidence(report: HiddenTextReport) -> list[QuarantinedEvidence]:
    quarantined: list[QuarantinedEvidence] = []
    seen: set[tuple[str, tuple[float, ...]]] = set()
    for span in report.spans:
        key = (span.block_id, span.bbox)
        if key in seen:  # one span can match several reasons
            continue
        seen.add(key)
        quarantined.append(
            QuarantinedEvidence(
                status="confirmed_hidden" if span.status == CONFIRMED else "needs_review",
                reason=span.reason,
                evidence=EvidenceReference(
                    page_number=span.page_number,
                    block_id=span.block_id,
                    text=span.text,
                    bbox=span.bbox,
                    source="digital",
                ),
            )
        )
    return quarantined


def _unverified_skills(report: HiddenTextReport, trusted_skill_names: set[str]) -> list[Skill]:
    """Skills mentioned ONLY in quarantined text. Shown to the reviewer, never scored."""
    pseudo_blocks = [
        PDFTextBlock(span.page_number, span.block_id, span.text, span.bbox) for span in report.spans
    ]
    found = extract_entities(pseudo_blocks, language_model=spacy.blank("en")).skills
    return [
        Skill(name=match.text, evidence=[evidence_from_block(match.block)])
        for match in found
        if match.text.casefold() not in trusted_skill_names
    ]


def process_cv(
    pdf_path: str | PathLike[str],
    *,
    use_ocr: bool = True,
    language_model: Language | None = None,
    limits: PDFLimits | None = None,
) -> CandidateProfile:
    """Run extraction, OCR fallback, cleaning, parsing, and validation.

    Security flags are advisory: they are attached to the profile and
    ``requires_human_review`` stays True, but the candidate is never rejected.

    Text that is hidden (white on white, invisible, covered, tiny) or whose visibility
    is uncertain is QUARANTINED: it is left out of ``cleaned_text``, skills, sections,
    identity and ``evidence`` (the trusted inputs for scoring) and recorded in
    ``quarantined_evidence`` instead. The text layer of a searchable scan is replaced
    by OCR of the visible page.
    """
    limits = limits or PDFLimits.from_environment()
    path = validate_pdf_path(pdf_path, limits)
    processing_warnings: list[SecurityFlag] = []
    hidden_text = analyze_hidden_text(path, limits)
    blocks, trusted_blocks = _collect_blocks(
        path, use_ocr, limits, hidden_text, processing_warnings
    )
    raw_text = "\n".join(block.text for block in blocks)
    trusted_cleaned = clean_text("\n".join(block.text for block in trusted_blocks))
    cleaned_blocks: list[PDFTextBlock] = []
    for block in trusted_blocks:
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
    screening_features = _screening_features(sections, entities)
    trusted_skill_names = {skill.name.casefold() for skill in screening_features.skills}

    return CandidateProfile(
        source_file=path.name,
        identity=CandidateIdentity(
            name=_first_person_name(entities),
            email=entities.email,
            phone=entities.phone,
        ),
        screening_features=screening_features,
        summary=summary_section.text if summary_section else None,
        raw_text=raw_text,
        cleaned_text=trusted_cleaned.cleaned_text,
        evidence=[evidence_from_block(block) for block in cleaned_blocks],
        quarantined_evidence=_quarantined_evidence(hidden_text),
        unverified_skills=_unverified_skills(hidden_text, trusted_skill_names),
        security_flags=[
            *run_security_checks(blocks),
            *hidden_text.flags,
            *processing_warnings,
        ],
    )


def save_profile(profile: CandidateProfile, output_path: str | PathLike[str]) -> Path:
    """Validate and save a candidate profile as UTF-8 JSON."""
    path = Path(output_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    validated = CandidateProfile.model_validate(profile.model_dump())
    path.write_text(validated.model_dump_json(indent=2), encoding="utf-8")
    return path
