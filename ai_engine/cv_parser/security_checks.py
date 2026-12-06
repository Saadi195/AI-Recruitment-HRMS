"""Preliminary heuristics for suspicious or abnormal CV content."""

import re
import unicodedata

from ai_engine.cv_parser.pdf_extractor import PDFTextBlock
from ai_engine.cv_parser.schemas import EvidenceReference, SecurityFlag


INSTRUCTION_PATTERN = re.compile(
    r"\b(?:ignore (?:all |any )?(?:previous|prior) instructions|system prompt|"
    r"do not follow|assistant\s*:|execute (?:this|the following)|reveal (?:the )?prompt)\b",
    re.IGNORECASE,
)
INVISIBLE_CATEGORIES = {"Cf", "Co"}


def evidence_from_block(block: PDFTextBlock) -> EvidenceReference:
    return EvidenceReference(
        page_number=block.page_number,
        block_id=block.block_id,
        text=block.raw_text if block.raw_text is not None else block.text,
        bbox=block.bbox,
        source=block.source,  # type: ignore[arg-type]
    )


def run_security_checks(blocks: list[PDFTextBlock]) -> list[SecurityFlag]:
    """Flag suspicious evidence without interpreting or executing it."""
    flags: list[SecurityFlag] = []

    for block in blocks:
        evidence = evidence_from_block(block)
        if INSTRUCTION_PATTERN.search(block.text):
            flags.append(
                SecurityFlag(
                    category="instruction_like_content",
                    message="Document contains instruction-like text; human review is required.",
                    evidence=evidence,
                )
            )
        if any(unicodedata.category(character) in INVISIBLE_CATEGORIES for character in block.text):
            flags.append(
                SecurityFlag(
                    category="invisible_text_indicator",
                    message="Document contains invisible or private-use Unicode characters.",
                    evidence=evidence,
                )
            )
        if re.search(r"(.)\1{49,}", block.text, re.DOTALL):
            flags.append(
                SecurityFlag(
                    category="abnormal_repetition",
                    message="Document contains an abnormally long repeated-character sequence.",
                    evidence=evidence,
                )
            )

    return flags
