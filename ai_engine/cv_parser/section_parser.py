"""Heading-based CV section identification."""

from dataclasses import dataclass, field
import re

from ai_engine.cv_parser.pdf_extractor import PDFTextBlock


SECTION_ALIASES = {
    "summary": {"summary", "professional summary", "profile", "objective", "about me"},
    "skills": {"skills", "technical skills", "core competencies", "technologies"},
    "education": {"education", "academic background", "qualifications"},
    "experience": {"experience", "work experience", "employment history", "professional experience"},
    "projects": {"projects", "selected projects", "personal projects", "academic projects"},
    "certifications": {"certifications", "certificates", "licenses and certifications"},
    "languages": {"languages", "language proficiency"},
}


@dataclass
class ParsedSection:
    name: str
    blocks: list[PDFTextBlock] = field(default_factory=list)

    @property
    def text(self) -> str:
        return "\n".join(block.text for block in self.blocks).strip()


def _heading_name(line: str) -> str | None:
    candidate = re.sub(r"[:\s]+$", "", line).strip().casefold()
    for section_name, aliases in SECTION_ALIASES.items():
        if candidate in aliases:
            return section_name
    return None


def identify_sections(blocks: list[PDFTextBlock]) -> dict[str, ParsedSection]:
    """Split ordered blocks using explicit section headings."""
    sections: dict[str, ParsedSection] = {}
    current_name: str | None = None

    for block in blocks:
        content_lines: list[str] = []
        chunk_index = 0

        def append_content() -> None:
            nonlocal chunk_index
            if current_name and content_lines:
                sections[current_name].blocks.append(
                    PDFTextBlock(
                        page_number=block.page_number,
                        block_id=f"{block.block_id}-s{chunk_index}",
                        text="\n".join(content_lines),
                        bbox=block.bbox,
                        source=block.source,
                        raw_text=block.raw_text,
                    )
                )
                chunk_index += 1
                content_lines.clear()

        for line in block.text.splitlines():
            heading = _heading_name(line)
            if heading:
                append_content()
                current_name = heading
                sections.setdefault(heading, ParsedSection(name=heading))
            elif current_name and line.strip():
                content_lines.append(line.strip())

        append_content()

    return sections
