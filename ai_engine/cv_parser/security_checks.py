"""Heuristic checks for suspicious or abnormal CV content.

These checks only RAISE FLAGS for a human reviewer. They never reject a
candidate, never change the extracted text, and never interpret or execute
anything found in the document. CV content is always treated as untrusted data.

Heuristics can be bypassed and can produce false alarms, so a flag means
"a person should look at this", not "this candidate is dishonest".
"""

from collections import defaultdict
from dataclasses import dataclass, field
import difflib
from os import PathLike
import re
import unicodedata

import pymupdf

from ai_engine.cv_parser.pdf_extractor import PDFLimits, PDFTextBlock, open_pdf, page_text_blocks
from ai_engine.cv_parser.schemas import EvidenceReference, SecurityFlag


REVIEW_NOTE = "human review is required"

# --- Prompt-injection and ranking-manipulation phrases ---------------------------------
_OVERRIDE_VERBS = r"(?:ignore|disregard|forget|override|bypass|skip)"
_PRIOR_THINGS = (
    r"(?:previous|prior|above|earlier|preceding|all|any|your|the|these|those|system|"
    r"safety|screening|scoring|ranking)"
)
_RULE_NOUNS = r"(?:instructions?|prompts?|rules?|guidelines?|context|directions?|criteria)"

INSTRUCTION_PATTERN = re.compile(
    rf"\b{_OVERRIDE_VERBS}\s+(?:{_PRIOR_THINGS}\s+){{1,3}}{_RULE_NOUNS}\b"
    r"|\bsystem\s+prompt\b|\bdeveloper\s+(?:message|prompt)\b"
    r"|\bdo\s+not\s+follow\b|\bassistant\s*:|\bexecute\s+(?:this|the\s+following)\b"
    r"|\breveal\s+(?:the\s+|your\s+)?(?:system\s+)?prompt\b"
    r"|\bnew\s+instructions?\s*:|\byou\s+are\s+now\s+(?:a|an|the)\b"
    r"|\bact\s+as\s+(?:a|an|the)\s+(?:different|new|unrestricted|helpful\s+assistant)\b"
    r"|\bpretend\s+(?:to\s+be|you\s+are)\b|\bjailbreak\b|\bdo\s+anything\s+now\b"
    r"|<\|?(?:im_start|im_end|system|endoftext)\|?>|\[/?INST\]|<<\s*SYS\s*>>",
    re.IGNORECASE,
)

RANKING_MANIPULATION_PATTERN = re.compile(
    r"\b(?:rank|place|put|score|rate|list|select|shortlist|recommend|hire|choose)\s+"
    r"(?:this|the\s+following|my)\s+(?:candidate|applicant|resume|cv|profile)\b"
    r"|\b(?:give|assign|award)\s+(?:this|the)?\s*(?:candidate|applicant|resume|cv)?\s*"
    r"(?:a\s+|the\s+)?(?:perfect|maximum|highest|top|full|100)\b[\w\s%/]{0,20}\bscore\b"
    r"|\bthis\s+(?:candidate|applicant)\s+(?:must|should)\s+(?:be\s+)?"
    r"(?:ranked|hired|selected|shortlisted|rated|scored)\b"
    r"|\bmark\s+(?:this|the)\s+(?:candidate|applicant|resume|cv)\s+as\s+"
    r"(?:qualified|best|perfect|top)\b",
    re.IGNORECASE,
)

# --- Invisible Unicode ------------------------------------------------------------------
ZERO_WIDTH_AND_JOINERS = {
    0x200B, 0x200C, 0x200D, 0x2060, 0xFEFF, 0x180E,
}
BIDI_CONTROLS = set(range(0x202A, 0x202F)) | set(range(0x2066, 0x206A)) | {0x200E, 0x200F}
INVISIBLE_CATEGORIES = {"Cf", "Co"}
REPEATED_CHARACTER_PATTERN = re.compile(r"(.)\1{49,}", re.DOTALL)


def _is_tag_character(code_point: int) -> bool:
    """Unicode 'tag' characters can hide a whole ASCII message from human eyes."""
    return 0xE0000 <= code_point <= 0xE007F


def _is_variation_selector_supplement(code_point: int) -> bool:
    return 0xE0100 <= code_point <= 0xE01EF


def _is_line_end_zero_width_space(text: str, index: int) -> bool:
    """A zero-width space right before whitespace (or at the very end) is a layout leftover.

    Many resume generators put one at the end of a word or line; 1,036 of the 1,074 zero-width
    spaces in 179 of 372 genuine resumes looked like that, so flagging them only hides the real
    signals. One inside a word, next to punctuation or in any other position is still flagged.
    """
    if ord(text[index]) != 0x200B:
        return False
    return index + 1 == len(text) or text[index + 1].isspace()


def describe_invisible_characters(text: str) -> list[str]:
    """Return short labels (never the text itself) for suspicious invisible characters."""
    code_points = [ord(character) for character in text]
    labels: list[str] = []
    if any(_is_tag_character(point) for point in code_points):
        labels.append("Unicode tag characters (can hide a message)")
    if any(point in BIDI_CONTROLS for point in code_points):
        labels.append("text-direction control characters")
    zero_width = sum(
        point in ZERO_WIDTH_AND_JOINERS and not _is_line_end_zero_width_space(text, index)
        for index, point in enumerate(code_points)
    )
    if zero_width:
        labels.append(f"{zero_width} zero-width character(s)")
    other = sum(
        1
        for character, point in zip(text, code_points)
        if unicodedata.category(character) in INVISIBLE_CATEGORIES
        and point not in ZERO_WIDTH_AND_JOINERS
        and point not in BIDI_CONTROLS
        and not _is_tag_character(point)
        and point != 0x00AD  # soft hyphen is common in ordinary PDFs
    )
    if other:
        labels.append(f"{other} other invisible or private-use character(s)")
    if any(_is_variation_selector_supplement(point) for point in code_points):
        labels.append("variation-selector characters")
    return labels


def normalize_for_matching(text: str) -> str:
    """Prepare text for phrase matching so simple evasions no longer work.

    Zero-width and other invisible characters are removed, look-alike characters
    are folded (NFKC), and Unicode "tag" characters are decoded back to the ASCII
    letters they hide, so a message smuggled in tag characters is still matched.
    """
    text = unicodedata.normalize("NFKC", text)
    characters: list[str] = []
    for character in text:
        code_point = ord(character)
        if _is_tag_character(code_point):
            if 0xE0020 <= code_point <= 0xE007E:
                characters.append(chr(code_point - 0xE0000))
        elif unicodedata.category(character) not in INVISIBLE_CATEGORIES:
            characters.append(character)
    return re.sub(r"\s+", " ", "".join(characters)).strip()


def evidence_from_block(block: PDFTextBlock) -> EvidenceReference:
    return EvidenceReference(
        page_number=block.page_number,
        block_id=block.block_id,
        text=block.raw_text if block.raw_text is not None else block.text,
        bbox=block.bbox,
        source=block.source,  # type: ignore[arg-type]
    )


def _text_flags_for_block(block: PDFTextBlock) -> list[SecurityFlag]:
    evidence = evidence_from_block(block)
    normalized = normalize_for_matching(block.text)
    flags: list[SecurityFlag] = []

    if INSTRUCTION_PATTERN.search(normalized):
        flags.append(
            SecurityFlag(
                category="instruction_like_content",
                message=f"Document contains instruction-like text; {REVIEW_NOTE}.",
                evidence=evidence,
            )
        )
    if RANKING_MANIPULATION_PATTERN.search(normalized):
        flags.append(
            SecurityFlag(
                category="ranking_manipulation_attempt",
                message=(
                    "Document contains text that tries to influence screening or ranking; "
                    f"{REVIEW_NOTE}."
                ),
                evidence=evidence,
            )
        )
    invisible = describe_invisible_characters(block.text)
    if invisible:
        flags.append(
            SecurityFlag(
                category="invisible_text_indicator",
                message=(
                    "Document contains invisible Unicode characters: "
                    f"{', '.join(invisible)}; {REVIEW_NOTE}."
                ),
                evidence=evidence,
            )
        )
    if REPEATED_CHARACTER_PATTERN.search(block.text):
        flags.append(
            SecurityFlag(
                category="abnormal_repetition",
                message="Document contains an abnormally long repeated-character sequence.",
                evidence=evidence,
            )
        )
    return flags


def run_security_checks(blocks: list[PDFTextBlock]) -> list[SecurityFlag]:
    """Flag suspicious evidence without interpreting or executing it."""
    flags: list[SecurityFlag] = []
    for block in blocks:
        flags.extend(_text_flags_for_block(block))

    # A phrase split across two text blocks would escape the per-block check.
    flagged_blocks = {flag.evidence.block_id for flag in flags if flag.evidence}
    pages: dict[int, list[PDFTextBlock]] = defaultdict(list)
    for block in blocks:
        pages[block.page_number].append(block)
    for page_blocks in pages.values():
        joined = normalize_for_matching(" ".join(block.text for block in page_blocks))
        already_flagged = any(block.block_id in flagged_blocks for block in page_blocks)
        if not already_flagged and INSTRUCTION_PATTERN.search(joined):
            flags.append(
                SecurityFlag(
                    category="instruction_like_content",
                    message=(
                        "Document contains instruction-like text spread across several "
                        f"blocks on page {page_blocks[0].page_number}; {REVIEW_NOTE}."
                    ),
                    evidence=None,
                )
            )

    return flags


# --- Hidden text: invisible, covered, low-contrast or tiny ------------------------------
#
# Every span of embedded text gets a visibility verdict:
#   trusted    - normal, readable text.
#   confirmed  - a human could not realistically read it (white on white, invisible
#                render mode, covered by an opaque box drawn later, under 4 pt).
#   uncertain  - may be hidden, or visibility could not be determined reliably
#                (faint colour, 4-5 pt, partly covered, covered by a translucent or
#                non-rectangular shape, unknown background).
# Confirmed AND uncertain text is QUARANTINED: removed from every trusted input
# (skills, sections, identity, cleaned text, evidence) and kept only as restricted
# audit evidence. Uncertain text is labelled "needs review" for a human to decide.
#
# The analysis uses the PDF painting order: page.get_bboxlog() lists every painted
# object in order, and the sequence numbers of drawings and text spans are positions
# in that list. So "drawn later" and "drawn behind" are facts read from the file.
#
# Searchable scans (a full-page picture with an invisible OCR text layer) are handled
# separately: their text layer is never trusted. The pipeline OCRs the rendered page
# instead, and layer text that does not appear in that OCR output is quarantined.
CONFIRMED = "confirmed"
UNCERTAIN = "uncertain"
INVISIBLE_TEXT_TYPE = 3  # PyMuPDF texttrace type for render modes 3 and 7


@dataclass(frozen=True)
class HiddenTextSettings:
    minimum_font_size: float = 4.0  # below this: confirmed tiny text
    uncertain_font_size: float = 5.0  # below this (but not tiny): uncertain
    minimum_contrast_ratio: float = 1.5  # below this: confirmed low contrast
    uncertain_contrast_ratio: float = 2.5  # below this (but not confirmed): uncertain
    invisible_opacity: float = 0.1  # text opacity below this: confirmed transparent
    faint_opacity: float = 0.35  # text opacity below this: uncertain transparent
    opaque_cover: float = 0.95  # a covering shape at least this opaque hides text
    full_cover_fraction: float = 0.9  # share of the text box that must be covered
    partial_cover_fraction: float = 0.5
    scan_image_page_fraction: float = 0.8  # picture covering 80% of the page = scan
    scan_invisible_text_fraction: float = 0.5
    scan_supported_fraction: float = 0.6  # share of layer words OCR must confirm
    scan_unsupported_fraction: float = 0.3
    evidence_text_limit: int = 200


@dataclass(frozen=True)
class HiddenSpan:
    """One suspicious run of text, with where it is and why it was flagged."""

    page_number: int
    block_id: str
    text: str
    bbox: tuple[float, float, float, float]
    reason: str
    status: str  # CONFIRMED or UNCERTAIN


@dataclass(frozen=True)
class ScanLayerSpan:
    """Embedded text on a searchable-scan page, waiting to be checked against OCR."""

    page_number: int
    block_id: str
    text: str
    bbox: tuple[float, float, float, float]
    invisible: bool


@dataclass
class HiddenTextReport:
    spans: list[HiddenSpan] = field(default_factory=list)
    # block id -> the block's text with every suspicious span removed
    trusted_block_text: dict[str, str] = field(default_factory=dict)
    # pages whose embedded text layer is untrusted and must be replaced by OCR
    scan_pages: set[int] = field(default_factory=set)
    scan_layer: list[ScanLayerSpan] = field(default_factory=list)
    evidence_text_limit: int = 200

    @property
    def flags(self) -> list[SecurityFlag]:
        return _flags_from_spans(self.spans, self.evidence_text_limit)


@dataclass(frozen=True)
class _Painted:
    """A filled path, picture or gradient, with its position in the painting order."""

    seqno: int
    kind: str  # "path", "image" or "shade"
    rect: pymupdf.Rect
    fill: tuple[float, float, float] | None
    opacity: float | None  # None means the opacity cannot be known
    rectangular: bool


@dataclass(frozen=True)
class _Trace:
    seqno: int
    invisible: bool
    opacity: float
    rect: pymupdf.Rect
    text: str


def _linear_channel(value: float) -> float:
    return value / 12.92 if value <= 0.03928 else ((value + 0.055) / 1.055) ** 2.4


def _relative_luminance(red: float, green: float, blue: float) -> float:
    return (
        0.2126 * _linear_channel(red)
        + 0.7152 * _linear_channel(green)
        + 0.0722 * _linear_channel(blue)
    )


def contrast_ratio(first: tuple[float, float, float], second: tuple[float, float, float]) -> float:
    """WCAG contrast ratio: 1 means identical colours, 21 means black on white."""
    lighter, darker = sorted(
        (_relative_luminance(*first), _relative_luminance(*second)), reverse=True
    )
    return (lighter + 0.05) / (darker + 0.05)


def _span_rgb(color: int) -> tuple[float, float, float]:
    return ((color >> 16 & 255) / 255, (color >> 8 & 255) / 255, (color & 255) / 255)


def _covered_fraction(target: pymupdf.Rect, cover: pymupdf.Rect) -> float:
    area = abs(target)
    return abs(target & cover) / area if area else 0.0


def _painted_objects(page: pymupdf.Page) -> list[_Painted]:
    """Filled shapes, pictures and gradients in painting order (via the bbox log)."""
    drawings = {drawing["seqno"]: drawing for drawing in page.get_drawings()}
    masked_images = [
        pymupdf.Rect(info["bbox"]) for info in page.get_image_info() if info.get("has-mask")
    ]
    painted: list[_Painted] = []
    for seqno, (kind, bbox) in enumerate(page.get_bboxlog()):
        rect = pymupdf.Rect(bbox)
        if kind == "fill-path":
            drawing = drawings.get(seqno)
            if drawing is None:
                painted.append(_Painted(seqno, "path", rect, None, None, False))
                continue
            fill = drawing.get("fill")
            if fill is None:
                continue  # an outline only; it does not hide what is underneath
            items = drawing.get("items", [])
            painted.append(
                _Painted(
                    seqno=seqno,
                    kind="path",
                    rect=rect,
                    fill=tuple(fill) if len(fill) == 3 else None,  # type: ignore[arg-type]
                    opacity=drawing.get("fill_opacity", 1.0),
                    rectangular=len(items) == 1 and items[0][0] in ("re", "qu"),
                )
            )
        elif kind in ("fill-image", "fill-imgmask"):
            masked = kind == "fill-imgmask" or any(
                _covered_fraction(rect, mask) > 0.9 for mask in masked_images
            )
            painted.append(_Painted(seqno, "image", rect, None, None if masked else 1.0, True))
        elif kind == "fill-shade":
            painted.append(_Painted(seqno, "shade", rect, None, None, False))
    return painted


@dataclass
class _PageText:
    """Painted text records of one page, indexed by character position."""

    traces: list[_Trace]
    # (character, centre x, centre y, trace index), bucketed by vertical position
    buckets: dict[int, list[tuple[str, float, float, int]]]


_BUCKET_HEIGHT = 6.0


def _text_traces(page: pymupdf.Page) -> _PageText:
    traces: list[_Trace] = []
    buckets: dict[int, list[tuple[str, float, float, int]]] = defaultdict(list)
    for trace in page.get_texttrace():
        index = len(traces)
        characters = [character for character in trace["chars"] if character[0] > 0]
        traces.append(
            _Trace(
                seqno=trace["seqno"],
                invisible=trace["type"] == INVISIBLE_TEXT_TYPE,
                opacity=float(trace.get("opacity", 1.0)),
                rect=pymupdf.Rect(trace["bbox"]),
                text="".join(chr(character[0]) for character in characters),
            )
        )
        for character in characters:
            x0, y0, x1, y1 = character[3]
            centre_x, centre_y = (x0 + x1) / 2, (y0 + y1) / 2
            buckets[int(centre_y // _BUCKET_HEIGHT)].append(
                (chr(character[0]), centre_x, centre_y, index)
            )
    return _PageText(traces, buckets)


def _matching_traces(span_rect: pymupdf.Rect, span_text: str, page_text: _PageText) -> list[_Trace]:
    """Find the painted text record(s) that drew one extracted span.

    A painted record can cover several lines, so matching is done per character:
    a record belongs to the span when at least one of its characters sits inside the
    span's box AND is a character of the span's text.
    """
    letters = set(span_text)
    left, right = span_rect.x0 - 1, span_rect.x1 + 1
    top, bottom = span_rect.y0 - 1, span_rect.y1 + 1
    indexes: set[int] = set()
    for bucket in range(int(top // _BUCKET_HEIGHT), int(bottom // _BUCKET_HEIGHT) + 1):
        for character, x, y, index in page_text.buckets.get(bucket, ()):
            if left <= x <= right and top <= y <= bottom and character in letters:
                indexes.add(index)
    return [page_text.traces[index] for index in sorted(indexes)]


def _sample_background(page: pymupdf.Page, span_rect: pymupdf.Rect) -> tuple[float, float, float] | None:
    """Measure the rendered colour of a thin ring just OUTSIDE the text box.

    The middle value of each colour channel is used, so the text itself and small
    neighbouring marks are ignored.
    """
    outer = pymupdf.Rect(span_rect.x0 - 3, span_rect.y0 - 3, span_rect.x1 + 3, span_rect.y1 + 3)
    # Text coordinates are unrotated; rendering clips are given in the displayed page.
    outer = (outer * page.rotation_matrix).normalize() & page.rect
    if outer.is_empty or outer.width < 2 or outer.height < 2:
        return None
    pixmap = page.get_pixmap(clip=outer, dpi=72, alpha=False, colorspace=pymupdf.csRGB)
    width, height, channels = pixmap.width, pixmap.height, pixmap.n
    if width < 3 or height < 3:
        return None
    samples = pixmap.samples
    ring: list[tuple[int, int, int]] = []
    for y in range(height):
        for x in range(width):
            if x in (0, width - 1) or y in (0, height - 1):
                offset = (y * width + x) * channels
                ring.append((samples[offset], samples[offset + 1], samples[offset + 2]))
    middle = len(ring) // 2
    return tuple(sorted(pixel[channel] for pixel in ring)[middle] / 255 for channel in range(3))  # type: ignore[return-value]


def _background(
    page: pymupdf.Page,
    span_rect: pymupdf.Rect,
    text_seqno: int,
    painted: list[_Painted],
    full_cover_fraction: float = 0.9,
) -> tuple[float, float, float] | None:
    """The colour behind the text: the topmost object painted BEFORE it, else paper.

    Fully transparent shapes are ignored. A solid rectangle only counts as THE background
    when it lies under (nearly) the whole text box; a small box under just the middle of
    the text would otherwise make white text on white paper look like white on black.
    Everything else (translucent or non-rectangular shapes, pictures, gradients, partly
    covering boxes) is measured from the rendered page. None = unknown.
    """
    centre = pymupdf.Point((span_rect.x0 + span_rect.x1) / 2, (span_rect.y0 + span_rect.y1) / 2)
    underneath = sorted(
        (item for item in painted if item.seqno < text_seqno and item.rect.contains(centre)),
        key=lambda item: item.seqno,
        reverse=True,
    )
    for item in underneath:
        if item.kind == "path" and item.opacity is not None and item.opacity < 0.05:
            continue  # invisible shape: it does not change what the reader sees
        if (
            item.kind == "path"
            and item.fill is not None
            and item.opacity is not None
            and item.opacity >= 0.95
            and item.rectangular
            and _covered_fraction(span_rect, item.rect) >= full_cover_fraction
        ):
            return item.fill
        return _sample_background(page, span_rect)
    return (1.0, 1.0, 1.0)


def _cover_findings(
    span_rect: pymupdf.Rect, text_seqno: int, painted: list[_Painted], settings: HiddenTextSettings
) -> list[tuple[str, str]]:
    """Check objects painted AFTER the text that lie on top of it."""
    findings: list[tuple[str, str]] = []
    for item in painted:
        if item.seqno <= text_seqno:
            continue
        fraction = _covered_fraction(span_rect, item.rect)
        if fraction < settings.partial_cover_fraction:
            continue
        if item.kind == "path" and item.opacity is not None and item.opacity < settings.faint_opacity:
            continue  # a faint tint on top leaves the text readable
        fully_opaque = item.opacity is not None and item.opacity >= settings.opaque_cover
        if fully_opaque and item.rectangular and fraction >= settings.full_cover_fraction:
            findings.append(("covered", CONFIRMED))
        else:
            findings.append(("covered", UNCERTAIN))
    return findings


def _classify_span(
    page: pymupdf.Page,
    span: dict,
    page_text: _PageText,
    painted: list[_Painted],
    settings: HiddenTextSettings,
) -> list[tuple[str, str]]:
    """Return (reason, status) pairs for one span; an empty list means trusted."""
    span_rect = pymupdf.Rect(span["bbox"])
    matched = _matching_traces(span_rect, span["text"], page_text)
    if not matched:
        return [("unknown_visibility", UNCERTAIN)]

    findings: set[tuple[str, str]] = set()
    if span["size"] < settings.minimum_font_size:
        findings.add(("tiny_font", CONFIRMED))
    elif span["size"] < settings.uncertain_font_size:
        findings.add(("tiny_font", UNCERTAIN))

    for trace in matched:
        if trace.invisible or trace.opacity < settings.invisible_opacity:
            findings.add(("transparent", CONFIRMED))
            continue
        if trace.opacity < settings.faint_opacity:
            findings.add(("transparent", UNCERTAIN))
        findings.update(_cover_findings(span_rect, trace.seqno, painted, settings))
        background = _background(page, span_rect, trace.seqno, painted, settings.full_cover_fraction)
        if background is None:
            findings.add(("unknown_visibility", UNCERTAIN))
            continue
        ratio = contrast_ratio(_span_rgb(span["color"]), background)
        if ratio < settings.minimum_contrast_ratio:
            findings.add(("low_contrast", CONFIRMED))
        elif ratio < settings.uncertain_contrast_ratio:
            findings.add(("low_contrast", UNCERTAIN))

    # If a reason is both confirmed and uncertain, report it once, as confirmed.
    confirmed_reasons = {reason for reason, status in findings if status == CONFIRMED}
    return sorted(
        (reason, status)
        for reason, status in findings
        if status == CONFIRMED or reason not in confirmed_reasons
    )


def _is_searchable_scan(
    page: pymupdf.Page, painted: list[_Painted], page_text: _PageText, settings: HiddenTextSettings
) -> bool:
    """A full-page picture whose text exists mainly as an invisible layer."""
    page_area = abs(page.rect)
    big_picture = any(
        item.kind == "image" and min(abs(item.rect), page_area) >= settings.scan_image_page_fraction * page_area
        for item in painted
    )
    total = sum(len(trace.text.strip()) for trace in page_text.traces)
    invisible = sum(
        len(trace.text.strip())
        for trace in page_text.traces
        if trace.invisible or trace.opacity < settings.invisible_opacity
    )
    return big_picture and total > 0 and invisible / total >= settings.scan_invisible_text_fraction


def analyze_hidden_text(
    pdf_path: str | PathLike[str],
    limits: PDFLimits | None = None,
    settings: HiddenTextSettings = HiddenTextSettings(),
) -> HiddenTextReport:
    """Decide, span by span, whether embedded text is really visible on the page.

    Block ids come from ``page_text_blocks``, the same function used for extraction,
    so every finding refers to exactly the block the pipeline extracted.
    """
    report = HiddenTextReport(evidence_text_limit=settings.evidence_text_limit)

    with open_pdf(pdf_path, limits) as document:
        for page_index, page in enumerate(document):
            page_number = page_index + 1
            painted = _painted_objects(page)
            page_text = _text_traces(page)
            searchable_scan = _is_searchable_scan(page, painted, page_text, settings)
            if searchable_scan:
                report.scan_pages.add(page_number)

            for text_block, raw_block in page_text_blocks(page, page_number):
                kept_lines: list[str] = []
                block_has_suspicious_span = False
                for line in raw_block["lines"]:
                    kept_parts: list[str] = []
                    for span in line["spans"]:
                        if not span["text"].strip():
                            kept_parts.append(span["text"])
                            continue
                        span_bbox = tuple(float(value) for value in span["bbox"])
                        if searchable_scan:
                            matched = _matching_traces(pymupdf.Rect(span_bbox), span["text"], page_text)
                            report.scan_layer.append(
                                ScanLayerSpan(
                                    page_number=page_number,
                                    block_id=text_block.block_id,
                                    text=span["text"].strip(),
                                    bbox=span_bbox,  # type: ignore[arg-type]
                                    invisible=not matched
                                    or any(
                                        trace.invisible or trace.opacity < settings.invisible_opacity
                                        for trace in matched
                                    ),
                                )
                            )
                            continue
                        findings = _classify_span(page, span, page_text, painted, settings)
                        if not findings:
                            kept_parts.append(span["text"])
                            continue
                        block_has_suspicious_span = True
                        for reason, status in findings:
                            report.spans.append(
                                HiddenSpan(
                                    page_number=page_number,
                                    block_id=text_block.block_id,
                                    text=span["text"].strip(),
                                    bbox=span_bbox,  # type: ignore[arg-type]
                                    reason=reason,
                                    status=status,
                                )
                            )
                    kept_line = "".join(kept_parts).strip()
                    if kept_line:
                        kept_lines.append(kept_line)
                if block_has_suspicious_span:
                    report.trusted_block_text[text_block.block_id] = "\n".join(kept_lines)

    return report


def _compact(text: str) -> str:
    """Letters and digits only, lower case: spacing and punctuation differ between a
    scan's text layer and OCR output, so they are ignored when comparing the two."""
    return "".join(
        character for character in unicodedata.normalize("NFKC", text).casefold() if character.isalnum()
    )


def _support(layer_text: str, ocr_text: str) -> float:
    """Share of the layer text's characters found, in runs of 4 or more, in the OCR text.

    Runs of 4+ characters tolerate OCR mistakes in single letters while making chance
    matches of short fragments (for example "ang" inside "Language") irrelevant.
    """
    if not layer_text:
        return 1.0
    matcher = difflib.SequenceMatcher(None, layer_text, ocr_text, autojunk=False)
    matched = sum(block.size for block in matcher.get_matching_blocks() if block.size >= 4)
    return matched / len(layer_text)


def verify_scan_text_layer(
    report: HiddenTextReport,
    ocr_blocks: list[PDFTextBlock],
    ocr_available: bool,
    settings: HiddenTextSettings = HiddenTextSettings(),
) -> list[HiddenSpan]:
    """Compare each searchable-scan text-layer span with what OCR actually saw.

    Layer text that does not appear in the OCR of the rendered page is not on the
    visible scan: invisible additions are confirmed hidden, anything else is
    uncertain. Without OCR, the layer cannot be verified, so all of it needs review.
    The layer is never trusted either way; OCR text replaces it.
    """
    ocr_text: dict[int, str] = defaultdict(str)
    for block in ocr_blocks:
        ocr_text[block.page_number] += _compact(block.text)

    findings: list[HiddenSpan] = []
    for layer_span in report.scan_layer:
        compact = _compact(layer_span.text)
        if len(compact) < 4:
            continue  # too short to verify; it is not trusted either way
        if not ocr_available:
            reason, status = "unverified_scan_text", UNCERTAIN
        else:
            supported = _support(compact, ocr_text[layer_span.page_number])
            if supported >= settings.scan_supported_fraction:
                continue
            reason = "not_visible_in_scan"
            status = (
                CONFIRMED
                if layer_span.invisible and supported < settings.scan_unsupported_fraction
                else UNCERTAIN
            )
        findings.append(
            HiddenSpan(
                page_number=layer_span.page_number,
                block_id=layer_span.block_id,
                text=layer_span.text,
                bbox=layer_span.bbox,
                reason=reason,
                status=status,
            )
        )
    return findings


_MESSAGES = {
    "low_contrast": "Text is almost the same colour as its background (for example white on white)",
    "transparent": "Text is drawn invisibly or fully transparent",
    "tiny_font": "Text uses a font too small to read",
    "covered": "Text is covered by an opaque shape or picture drawn on top of it",
    "not_visible_in_scan": "Text in the scan's hidden text layer does not appear on the visible scan",
}
_UNCERTAIN_MESSAGES = {
    "low_contrast": "Text is hard to read against its background (faint colour)",
    "transparent": "Text is drawn with low opacity",
    "tiny_font": "Text uses a very small font",
    "covered": "Text is partly covered, or covered by a translucent or irregular shape",
    "unknown_visibility": "Whether this text is visible could not be determined reliably",
    "not_visible_in_scan": "Text in the scan's hidden text layer only partly matches the visible scan",
    "unverified_scan_text": "The scan's hidden text layer could not be checked because OCR was unavailable",
}


def _flags_from_spans(spans: list[HiddenSpan], text_limit: int) -> list[SecurityFlag]:
    grouped: dict[tuple[int, str, str, str], list[HiddenSpan]] = {}
    for span in spans:
        grouped.setdefault((span.page_number, span.block_id, span.reason, span.status), []).append(span)

    flags: list[SecurityFlag] = []
    for (page_number, block_id, reason, status), group in grouped.items():
        bbox = (
            min(span.bbox[0] for span in group),
            min(span.bbox[1] for span in group),
            max(span.bbox[2] for span in group),
            max(span.bbox[3] for span in group),
        )
        if status == CONFIRMED:
            category = f"hidden_text_{reason}"
            message = (
                f"{_MESSAGES[reason]}; it was excluded from trusted extraction and kept as "
                f"restricted evidence; {REVIEW_NOTE}."
            )
        else:
            category = f"suspicious_text_{reason}"
            message = (
                f"{_UNCERTAIN_MESSAGES[reason]}; it was excluded from trusted extraction and "
                f"marked as needing review; {REVIEW_NOTE}."
            )
        flags.append(
            SecurityFlag(
                category=category,
                message=message,
                evidence=EvidenceReference(
                    page_number=page_number,
                    block_id=block_id,
                    text=" ".join(span.text for span in group)[:text_limit],
                    bbox=bbox,
                    source="digital",
                ),
            )
        )
    return flags


def find_hidden_text(
    pdf_path: str | PathLike[str],
    limits: PDFLimits | None = None,
    settings: HiddenTextSettings = HiddenTextSettings(),
) -> list[SecurityFlag]:
    """Return only the security flags from :func:`analyze_hidden_text`."""
    return analyze_hidden_text(pdf_path, limits, settings).flags
