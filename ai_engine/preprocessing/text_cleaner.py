"""Conservative cleaning for evidence-bearing CV text."""

from dataclasses import dataclass
import re
import unicodedata


@dataclass(frozen=True)
class CleanedText:
    raw_text: str
    cleaned_text: str


def clean_text(raw_text: str) -> CleanedText:
    """Normalize text without stemming or changing technical terms."""
    normalized = unicodedata.normalize("NFKC", raw_text)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")
    normalized = "".join(
        character
        for character in normalized
        if character in "\n\t" or unicodedata.category(character) != "Cc"
    )
    lines = [re.sub(r"[\t ]+", " ", line).strip() for line in normalized.split("\n")]
    cleaned = re.sub(r"\n{3,}", "\n\n", "\n".join(lines)).strip()
    return CleanedText(raw_text=raw_text, cleaned_text=cleaned)
