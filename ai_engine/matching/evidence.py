"""Turn a parsed CV into the trusted, scrubbed evidence that matching is allowed to see.

Only these parts of the profile are read: the trusted ``evidence`` blocks (visible text), the
section references and listed languages in ``screening_features``, and the identity name (so that
it can be REMOVED). Nothing else is touched, so hidden or suspicious text cannot reach a score.

Steps for each trusted block:
1. drop section headings and header lines holding the name or contact details;
2. remove links, e-mail addresses, phone numbers, labelled personal fields and the name;
3. leave out sentences that give instructions to the screener, and whole blocks that try to
   manipulate the ranking;
4. pack sentences into units that fit the embedding model's token limit, keeping references to
   the original blocks.

This is best-effort scrubbing: it cannot promise that no personal or demographic cue remains.
"""

from __future__ import annotations

import hashlib
import re
from collections import Counter
from collections.abc import Callable

from ai_engine.cv_parser.schemas import CandidateProfile, EvidenceReference
from ai_engine.cv_parser.section_parser import SECTION_ALIASES
from ai_engine.cv_parser.security_checks import (
    INSTRUCTION_PATTERN,
    RANKING_MANIPULATION_PATTERN,
    normalize_for_matching,
)
from ai_engine.matching.schemas import BlockRef, EvidenceUnit, ExcludedUnit, TrustedCandidate
from ai_engine.preprocessing.resume_cleaner import (
    EMAIL_PATTERN,
    PHONE_CANDIDATE_PATTERN,
    URL_PATTERN,
    clean_resume_text,
)

TokenCounter = Callable[[str], int]
DEFAULT_MAX_TOKENS = 254  # all-MiniLM-L6-v2: 256 word pieces including 2 special tokens
DEFAULT_TARGET_TOKENS = 128
SECTION_NAMES = ("education", "experience", "projects", "certifications")
HEADINGS = {alias for aliases in SECTION_ALIASES.values() for alias in aliases}
PERSONAL_LINE = re.compile(
    r"(?i)^\s*(?:date\s+of\s+birth|d\.?o\.?b\.?|place\s+of\s+birth|gender|marital\s+status|"
    r"nationality|religion|father'?s?\s+name|mother'?s?\s+name|cnic|passport\s+(?:no|number))\b"
)
SHORT_AGE_LINE = re.compile(r"(?i)^\s*(?:age|sex)\b.{0,30}$")
SENTENCE_END = re.compile(r"(?<=[.!?;])\s+(?=[A-Z0-9•\-\*\(])|\s*[•▪●◦]\s*")
NAME_LIKE_LINE = re.compile(r"^[A-Za-z][A-Za-z.'\-]*(?:\s+[A-Za-z][A-Za-z.'\-]*){1,3}$")


def approximate_token_count(text: str) -> int:
    """Used only when no model tokenizer is available (TF-IDF-only runs and tests)."""
    return max(1, round(len(text.split()) * 1.3))


def _base_block_id(block_id: str) -> str:
    """Section references look like ``p1-b3-s0``; the original block is ``p1-b3``."""
    return re.sub(r"-s\d+$", "", block_id)


def _section_of_lines(profile: CandidateProfile) -> dict[tuple[str, str], str]:
    lookup: dict[tuple[str, str], str] = {}
    for section in SECTION_NAMES:
        for item in getattr(profile.screening_features, section):
            for reference in item.evidence:
                for line in reference.text.splitlines():
                    lookup[(_base_block_id(reference.block_id), line.strip())] = section
    return lookup


def _is_heading(line: str) -> bool:
    return re.sub(r"[:\s]+$", "", line).strip().casefold() in HEADINGS


def _name_pattern(name: str | None) -> re.Pattern[str] | None:
    """Only multi-word names are removed: a single word guessed by the NER model is too often a
    job title or a technology, and deleting it would destroy genuine evidence."""
    # The NER model sometimes returns the name together with the next line (an e-mail address).
    first_line = (name or "").strip().splitlines()[0] if (name or "").strip() else ""
    parts = [part for part in first_line.split() if "@" not in part and not any(c.isdigit() for c in part)]
    if len(parts) < 2:
        return None
    return re.compile(r"(?<!\w)" + r"\s+".join(map(re.escape, parts)) + r"(?!\w)", re.IGNORECASE)


def _has_contact(text: str) -> bool:
    if EMAIL_PATTERN.search(text) or URL_PATTERN.search(text):
        return True
    return any(sum(c.isdigit() for c in match.group(0)) >= 9 for match in PHONE_CANDIDATE_PATTERN.finditer(text))


def _scrubbed_lines(block: EvidenceReference, position: int, name: re.Pattern[str] | None) -> list[tuple[str, str]]:
    """(original line, scrubbed line) pairs that may be used as evidence."""
    lines = block.text.splitlines()
    header = block.page_number == 1 and position < 2 and (
        _has_contact(block.text) or bool(name and name.search(block.text))
    )
    kept: list[tuple[str, str]] = []
    for index, line in enumerate(lines):
        stripped = line.strip()
        if not stripped or _is_heading(stripped):
            continue
        if PERSONAL_LINE.search(stripped) or SHORT_AGE_LINE.search(stripped):
            continue
        # In the CV header, a contact line or the name line is removed completely
        # (it usually carries an address or other personal details as well).
        if header and (_has_contact(stripped) or (name and name.search(stripped))):
            continue
        if header and index == 0 and NAME_LIKE_LINE.match(stripped):
            continue
        cleaned = clean_resume_text(stripped)
        if name:
            cleaned = name.sub(" ", cleaned)
        cleaned = re.sub(r"\s+", " ", cleaned).strip(" |,;-")
        if cleaned:
            kept.append((stripped, cleaned))
    return kept


def _is_repetitive(text: str) -> bool:
    words = [word for word in re.findall(r"\w+", text.casefold()) if len(word) > 2]
    if len(words) < 20:
        return False
    return len(set(words)) / len(words) < 0.25 or Counter(words).most_common(1)[0][1] / len(words) > 0.3


def _split_to_limit(text: str, count_tokens: TokenCounter, limit: int) -> list[str]:
    """Split a single over-long sentence on word boundaries so every part fits the model."""
    if count_tokens(text) <= limit:
        return [text]
    words = text.split()
    if len(words) == 1:  # one enormous "word": cut it in half
        middle = len(text) // 2
        return _split_to_limit(text[:middle], count_tokens, limit) + _split_to_limit(text[middle:], count_tokens, limit)
    parts: list[str] = []
    current: list[str] = []
    for word in words:
        if current and count_tokens(" ".join([*current, word])) > limit:
            parts.append(" ".join(current))
            current = []
        current.append(word)
    if current:
        parts.append(" ".join(current))
    return [piece for part in parts for piece in (_split_to_limit(part, count_tokens, limit) if count_tokens(part) > limit else [part])]


def build_candidate(
    profile: CandidateProfile,
    *,
    count_tokens: TokenCounter = approximate_token_count,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    target_tokens: int = DEFAULT_TARGET_TOKENS,
) -> TrustedCandidate:
    """Build the only candidate object the matchers accept."""
    name = _name_pattern(profile.identity.name)
    sections = _section_of_lines(profile)
    target_tokens = min(target_tokens, max_tokens)
    pieces: list[tuple[str, str | None, BlockRef]] = []
    excluded: list[ExcludedUnit] = []

    for position, block in enumerate(profile.evidence):
        reference = BlockRef(page_number=block.page_number, block_id=block.block_id, bbox=block.bbox, source=block.source)
        # A block that tries to steer the ranking is not evidence of any qualification.
        if RANKING_MANIPULATION_PATTERN.search(normalize_for_matching(block.text)):
            excluded.append(ExcludedUnit(reason="instruction_like_content", source_blocks=(reference,)))
            continue
        # Join consecutive lines of the same section, so wrapped sentences stay whole. Line breaks
        # are kept: the experience rule uses them to tell one job entry from the next.
        groups: list[tuple[str | None, list[str]]] = []
        for original, cleaned in _scrubbed_lines(block, position, name):
            section = sections.get((block.block_id, original))
            if not groups or groups[-1][0] != section:
                groups.append((section, []))
            groups[-1][1].append(cleaned)
        for section, lines in groups:
            for sentence in SENTENCE_END.split("\n".join(lines)):
                sentence = (sentence or "").strip()
                if not sentence:
                    continue
                if INSTRUCTION_PATTERN.search(normalize_for_matching(sentence)):
                    excluded.append(ExcludedUnit(reason="instruction_like_content", source_blocks=(reference,)))
                elif _is_repetitive(sentence):
                    excluded.append(ExcludedUnit(reason="excessive_repetition", source_blocks=(reference,)))
                else:
                    pieces.extend((part, section, reference) for part in _split_to_limit(sentence, count_tokens, max_tokens))

    packed: list[tuple[str, str | None, list[BlockRef]]] = []
    for text, section, reference in pieces:
        if packed and packed[-1][1] == section and count_tokens(f"{packed[-1][0]} {text}") <= target_tokens:
            previous_text, _, references = packed[-1]
            if reference not in references:
                references.append(reference)
            packed[-1] = (f"{previous_text}\n{text}", section, references)
        else:
            packed.append((text, section, [reference]))

    units: list[EvidenceUnit] = []
    seen: set[str] = set()
    for text, section, references in packed:
        key = " ".join(text.casefold().split())
        if key in seen:
            excluded.append(ExcludedUnit(reason="duplicate", source_blocks=tuple(references)))
            continue
        seen.add(key)
        units.append(EvidenceUnit(unit_id=f"u{len(units)}", text=text, section=section, source_blocks=tuple(references)))

    # A listed language must also be part of the evidence that survived the filters above;
    # otherwise text from an excluded (manipulative) block could slip in through this list.
    surviving = " ".join(unit.text for unit in units).casefold()
    languages = tuple(
        cleaned
        for entry in profile.screening_features.languages
        for line in entry.splitlines()
        if (cleaned := clean_resume_text(line)) and len(cleaned.split()) <= 5 and cleaned.casefold() in surviving
    )
    fingerprint = hashlib.sha256("\n".join(unit.text for unit in units).encode("utf-8")).hexdigest()[:16]
    return TrustedCandidate(
        candidate_ref=f"cand_{fingerprint}",
        units=tuple(units),
        excluded=tuple(excluded),
        listed_languages=languages,
    )
