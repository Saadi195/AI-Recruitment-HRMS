"""Clean resume text the same way for training and for prediction.

The category model is trained on text that went through ``clean_resume_text``
(HTML, links, e-mail addresses, phone numbers and labelled personal fields removed).
Prediction must apply exactly the same cleaning, otherwise the model sees input that
looks different from what it learned from. Both ``training/prepare_dataset.py`` and
``ai_engine/screening/classifier.py`` import this function; do not copy it.
"""

from __future__ import annotations

import html
import re
import unicodedata

URL_PATTERN = re.compile(r"\b(?:https?://|www\.)\S+", re.IGNORECASE)
EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
PHONE_CANDIDATE_PATTERN = re.compile(r"(?<!\w)\+?\d[\d().\s-]{6,}\d(?!\w)")
HTML_PATTERN = re.compile(r"<[^>]+>")
PRIVATE_LINE_PATTERN = re.compile(
    r"(?im)^\s*(?:name|date\s+of\s+birth|dob|age|gender|sex|marital\s+status|nationality|religion)\s*[:\-].*$"
)


def _remove_phone(match: re.Match[str]) -> str:
    value = match.group(0)
    return " " if sum(character.isdigit() for character in value) >= 9 else value


def clean_resume_text(value: object) -> str:
    """Normalize text and remove reliable personal identifiers from model features."""
    # None and a float NaN (the only float not equal to itself) mean "no text".
    if value is None or (isinstance(value, float) and value != value):
        return ""
    text = unicodedata.normalize("NFKC", html.unescape(str(value)))
    text = HTML_PATTERN.sub(" ", text)
    text = URL_PATTERN.sub(" ", text)
    text = EMAIL_PATTERN.sub(" ", text)
    text = PHONE_CANDIDATE_PATTERN.sub(_remove_phone, text)
    text = PRIVATE_LINE_PATTERN.sub(" ", text)
    return re.sub(r"\s+", " ", text).strip()
