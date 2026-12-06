import spacy

from ai_engine.cv_parser.pdf_extractor import PDFTextBlock
from ai_engine.cv_parser.section_parser import identify_sections
from ai_engine.ner.entity_extractor import extract_entities
from ai_engine.preprocessing.text_cleaner import clean_text


def block(text: str, block_id: str = "p1-b0") -> PDFTextBlock:
    return PDFTextBlock(1, block_id, text, (0, 0, 100, 20))


def test_cleaner_normalizes_unicode_and_preserves_technical_terms() -> None:
    result = clean_text("Proﬁle\r\n  C++  C#  .NET  Node.js  2022–2024\x00")

    assert result.raw_text.endswith("\x00")
    assert result.cleaned_text == "Profile\nC++ C# .NET Node.js 2022–2024"


def test_identifies_alternative_headings_and_preserves_evidence() -> None:
    sections = identify_sections(
        [
            block("PROFESSIONAL SUMMARY\nBackend developer", "p1-b1"),
            block("CORE COMPETENCIES\nPython and SQL", "p1-b2"),
        ]
    )

    assert sections["summary"].text == "Backend developer"
    assert sections["skills"].blocks[0].block_id == "p1-b2-s0"


def test_missing_sections_are_not_fabricated() -> None:
    assert identify_sections([block("Candidate without headings")]) == {}


def test_extracts_contacts_skills_and_dates_without_short_term_false_matches() -> None:
    source = block(
        "Email dev@example.com, +92 300 1234567. "
        "Built C++, C#, .NET and Node.js systems from 2022–2024. Google user."
    )

    result = extract_entities(
        [source],
        language_model=spacy.blank("en"),
        technical_skills={"C", "R", "Go", "C++", "C#", ".NET", "Node.js"},
    )

    assert result.email == "dev@example.com"
    assert result.phone == "+92 300 1234567"
    assert {skill.text for skill in result.skills} == {"C++", "C#", ".NET", "Node.js"}
    assert [date.text for date in result.dates] == ["2022–2024"]
    assert all(skill.block.block_id == "p1-b0" for skill in result.skills)
