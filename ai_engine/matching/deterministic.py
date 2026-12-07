"""Rule-based qualification checks on explicit text.

Principles:
* "met" needs an explicit mention in trusted evidence;
* absence of a mention is "unknown", never a failure;
* "contradicted" is reserved for clear explicit text (for example only a diploma listed when a
  degree is required, or "1 year of experience" stated when 3 are required);
* dated experience is a LOWER bound: overlapping jobs are merged, never added twice.
These are simple pattern rules; they miss unusual wording and a human must confirm.
"""

from __future__ import annotations

import re
from datetime import date

from ai_engine.matching.schemas import DeterministicCheck, DeterministicResult, EvidenceUnit, TrustedCandidate

# ---- keyword requirements (skills, certifications) ----------------------------------
NEGATION = re.compile(r"(?i)\b(?:no|not|without|never|lack(?:s|ing)?|limited|yet to)\b[^.;:]{0,40}$")


def term_pattern(term: str) -> re.Pattern[str]:
    """Whole-term match: "Java" does not match "JavaScript" and "C" does not match "C++"."""
    body = r"\s+".join(map(re.escape, term.split()))
    return re.compile(rf"(?<![\w+#]){body}(?![\w+#])", re.IGNORECASE)


def affirmed_mention(term: str, text: str) -> bool:
    """True if the term appears at least once without a negation just before it."""
    return any(not NEGATION.search(text[max(0, match.start() - 60): match.start()]) for match in term_pattern(term).finditer(text))


def check_keywords(terms: tuple[str, ...], units: tuple[EvidenceUnit, ...]) -> DeterministicResult:
    found = [(term, unit.unit_id) for unit in units for term in terms if affirmed_mention(term, unit.text)]
    if not found:
        return DeterministicResult(outcome="unknown", detail="none of the listed terms is mentioned")
    names = ", ".join(sorted({term for term, _ in found}))
    return DeterministicResult(
        outcome="met", detail=f"mentions: {names}", unit_ids=tuple(dict.fromkeys(unit for _, unit in found))
    )


# ---- education ------------------------------------------------------------------------
DEGREE_ORDER = {"high_school": 1, "diploma": 2, "bachelor": 3, "master": 4, "doctorate": 5}
DEGREE_PATTERNS = {
    "doctorate": r"\bph\.?\s?d\b|\bdoctorate\b|\bdoctoral\b|\bdoctor of\b",
    "master": r"\bmaster'?s\b|\bmaster (?:of|in|degree)\b|\bm\.?sc\b|\bmba\b|\bm\.s\.|\bm\.a\.|\bm\.?tech\b|\bm\.ed\b|\bms in\b",
    "bachelor": r"\bbachelor(?:'?s)?\b|\bb\.?sc\b|\bb\.?tech\b|\bb\.?com\b|\bbba\b|\bbs(?:cs|it|se)\b|\bb\.s\.|\bb\.a\.|\bb\.e\.|\bbs in\b|\bba in\b|\bbs computer\b|\bb\.?ed\b",
    "diploma": r"(?<!school )\bdiploma\b|\bassociate'?s? (?:degree|of|in)\b",
    "high_school": r"\bhigh school\b|\bsecondary school certificate\b|\bmatriculation\b|\bged\b",
}
# Words suggesting there may be a higher qualification written in a form the rules do not know.
UNCLEAR_DEGREE = re.compile(r"(?i)\b(?:degree|university|undergraduate|graduate[d]?|college|b[a-z]{1,3}\s*\(hons?\))\b")
# The same kind of hint ANYWHERE else in the CV also forbids claiming a degree is missing.
HIGHER_EDUCATION_HINT = re.compile(r"(?i)\b(?:university|college|degree|bachelor|undergraduate)\b")


def _levels_in(text: str) -> set[str]:
    return {level for level, pattern in DEGREE_PATTERNS.items() if re.search(pattern, text, re.IGNORECASE)}


def check_degree(minimum: str, units: tuple[EvidenceUnit, ...], subjects: tuple[str, ...] = ()) -> DeterministicResult:
    """Level AND subject: with ``subjects``, "met" needs one of them next to the qualification.

    A degree of the right level in a subject that is not recognised is only "partial": a bachelor
    of commerce must never confirm "a degree in nursing".
    """
    needed = DEGREE_ORDER[minimum]
    education = [unit for unit in units if unit.section == "education"]
    # Outside the education section only unambiguous higher degrees count ("high school" there
    # is usually a workplace, not a qualification).
    right_level: list[str] = []
    for unit in units:
        levels = _levels_in(unit.text)
        if unit.section != "education":
            levels &= {"bachelor", "master", "doctorate"}
        best = max((DEGREE_ORDER[level] for level in levels), default=0)
        if best >= needed:
            if not subjects or any(affirmed_mention(subject, unit.text) for subject in subjects):
                found = " in a listed subject" if subjects else ""
                return DeterministicResult(outcome="met", detail=f"a qualification at {minimum} level or higher{found} is listed", unit_ids=(unit.unit_id,))
            right_level.append(unit.unit_id)
    if right_level:
        return DeterministicResult(
            outcome="partial",
            detail=f"a qualification at {minimum} level or higher is listed, but its subject was not recognised as one asked for",
            unit_ids=tuple(right_level),
        )
    listed = {level for unit in education for level in _levels_in(unit.text)}
    unclear = any(UNCLEAR_DEGREE.search(unit.text) for unit in education) or any(
        HIGHER_EDUCATION_HINT.search(unit.text) for unit in units
    )
    if listed and max(DEGREE_ORDER[level] for level in listed) < needed and not unclear:
        highest = max(listed, key=DEGREE_ORDER.__getitem__)
        return DeterministicResult(
            outcome="contradicted",
            detail=f"the education section lists {highest.replace('_', ' ')} as the highest qualification",
            unit_ids=tuple(unit.unit_id for unit in education),
        )
    return DeterministicResult(outcome="unknown", detail="no recognised qualification of that level is mentioned")


# ---- years of experience ------------------------------------------------------------
MONTHS = {name: index for index, name in enumerate(
    ("jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"), start=1)}
_MONTH = r"(?:(?P<{0}_name>jan|feb|mar|apr|may|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?,?\s*|(?P<{0}_num>0?[1-9]|1[0-2])\s*/\s*)?"
DATE_RANGE = re.compile(
    r"(?i)(?<![\w/])" + _MONTH.format("start") + r"(?P<start_year>(?:19|20)\d{2})\s*(?:-|–|—|to\b|till\b|until\b)\s*"
    r"(?:(?P<open>present|current|now|date|till date)\b|" + _MONTH.format("end") + r"(?P<end_year>(?:19|20)\d{2})\b)"
)
STATED_YEARS = re.compile(
    r"(?i)(?P<years>\d{1,2})\s*\+?\s*(?:years?|yrs?)(?:'|’)?(?:\s+of)?(?P<middle>(?:\s+[A-Za-z+#.\-]+){0,3}?)\s+experience(?P<after>[^.;]{0,60})"
)


def _month_index(match: re.Match[str], prefix: str) -> int:
    name, number = match.group(f"{prefix}_name"), match.group(f"{prefix}_num")
    # A date with only a year is read as the middle of that year.
    month = MONTHS[name.lower()] if name else int(number) if number else 7
    return int(match.group(f"{prefix}_year")) * 12 + month


def date_ranges(text: str, as_of: date) -> list[tuple[int, int, int, int]]:
    """(start month index, end month index, position of match, end of match) for every sane range."""
    today = as_of.year * 12 + as_of.month
    found = []
    for match in DATE_RANGE.finditer(text):
        start = _month_index(match, "start")
        end = today if match.group("open") else _month_index(match, "end")
        end = min(end, today)
        if 0 <= end - start <= 50 * 12 and start <= today:
            found.append((start, end, match.start(), match.end()))
    return found


def merged_months(intervals: list[tuple[int, int]]) -> int:
    """Total months covered; overlapping jobs are counted once."""
    total, current_start, current_end = 0, None, None
    for start, end in sorted(intervals):
        if current_end is None or start > current_end:
            if current_end is not None:
                total += current_end - current_start
            current_start, current_end = start, end
        else:
            current_end = max(current_end, end)
    return total + (current_end - current_start if current_end is not None else 0)


def dated_experience_years(units: tuple[EvidenceUnit, ...], terms: tuple[str, ...], as_of: date) -> tuple[float, tuple[str, ...]]:
    """Years covered by dated entries in the EXPERIENCE section (education dates are ignored).

    With ``terms``, an entry only counts if one of them is mentioned in it. An entry is the line
    with the dates, up to two short title or company lines just above it, and every following
    line until the next entry starts.
    """
    lines: list[tuple[str, str]] = [
        (line, unit.unit_id) for unit in units if unit.section == "experience" for line in unit.text.split("\n")
    ]
    dated = [(number, found) for number, (line, _) in enumerate(lines) for found in date_ranges(line, as_of)]
    starts: list[int] = []
    previous_dated_line = -1
    for number, _ in dated:
        start = number
        while (
            start - 1 > previous_dated_line and number - start < 2
            and len(lines[start - 1][0].split()) <= 8 and not lines[start - 1][0].rstrip().endswith(".")
        ):
            start -= 1
        starts.append(start)
        previous_dated_line = number
    intervals, used = [], []
    for index, (number, (begin, end, _, _)) in enumerate(dated):
        later = [start for start in starts[index + 1:] if start > starts[index]]
        entry = "\n".join(line for line, _ in lines[starts[index]: later[0] if later else len(lines)])
        if terms and not any(affirmed_mention(term, entry) for term in terms):
            continue
        intervals.append((begin, end))
        used.append(lines[number][1])
    return merged_months(intervals) / 12, tuple(dict.fromkeys(used))


def stated_experience(units: tuple[EvidenceUnit, ...], terms: tuple[str, ...]) -> tuple[list[tuple[int, str]], list[tuple[int, str]]]:
    """Return (all stated year counts, those that clearly describe the TOTAL or the asked topic)."""
    stated, decisive = [], []
    for unit in units:
        for match in STATED_YEARS.finditer(unit.text):
            years = int(match.group("years"))
            phrase = match.group(0)
            if terms:
                if not any(affirmed_mention(term, phrase) for term in terms):
                    continue
                stated.append((years, unit.unit_id))
                decisive.append((years, unit.unit_id))
            else:
                stated.append((years, unit.unit_id))
                middle = match.group("middle").strip().lower()
                after = match.group("after").strip().lower()
                if middle in ("", "professional", "work", "total", "overall") and not re.match(r"(in|with|as|using|of)\b", after):
                    decisive.append((years, unit.unit_id))
    return stated, decisive


def check_years(check: DeterministicCheck, units: tuple[EvidenceUnit, ...], as_of: date) -> DeterministicResult:
    needed = float(check.min_years or 0)
    dated, dated_units = dated_experience_years(units, check.terms, as_of)
    stated, decisive = stated_experience(units, check.terms)
    if dated >= needed:
        return DeterministicResult(outcome="met", detail=f"dated experience covers about {dated:.1f} years (overlaps counted once)", unit_ids=dated_units)
    best_stated = max(stated, default=None)
    if best_stated and best_stated[0] >= needed:
        return DeterministicResult(outcome="met", detail=f"the CV states {best_stated[0]} years of experience (self-reported)", unit_ids=(best_stated[1],))
    if decisive and max(decisive)[0] < needed:
        years, unit_id = max(decisive)
        return DeterministicResult(outcome="contradicted", detail=f"the CV states {years} year(s) of experience; {needed:g} required", unit_ids=(unit_id,))
    if dated > 0:
        return DeterministicResult(outcome="partial", detail=f"dated entries show about {dated:.1f} of {needed:g} years (a lower bound, not proof of less)", unit_ids=dated_units)
    return DeterministicResult(outcome="unknown", detail="no dated or stated experience could be read for this requirement")


# ---- languages -----------------------------------------------------------------------
LANGUAGE_ORDER = {"basic": 1, "intermediate": 2, "fluent": 3, "native": 4}
LEVEL_WORDS = {
    "native": "native", "mother tongue": "native", "bilingual": "native",
    "fluent": "fluent", "proficient": "fluent", "advanced": "fluent", "full professional": "fluent",
    "intermediate": "intermediate", "conversational": "intermediate", "working": "intermediate",
    "basic": "basic", "beginner": "basic", "elementary": "basic",
}


def _level_near(language: str, text: str) -> str | None:
    """The level word written next to the language, within the same list item."""
    for item in re.split(r"[,;|/\n]|\band\b", text):
        if term_pattern(language).search(item):
            for word, level in LEVEL_WORDS.items():
                if term_pattern(word).search(item):
                    return level
    return None


def check_language(check: DeterministicCheck, candidate: TrustedCandidate) -> DeterministicResult:
    language = check.language or ""
    listed = [entry for entry in candidate.listed_languages if affirmed_mention(language, entry)]
    level, unit_id = None, None
    for unit in candidate.units:
        found = _level_near(language, unit.text)
        if found:
            level, unit_id = found, unit.unit_id
            break
    if level is None:
        for entry in listed:
            level = _level_near(language, entry) or level
    if unit_id is None:
        unit_id = next((u.unit_id for u in candidate.units if listed and term_pattern(language).search(u.text)), None)
    units = (unit_id,) if unit_id else ()
    if not listed and level is None:
        return DeterministicResult(outcome="unknown", detail=f"{language} is not listed as a spoken language")
    if check.min_level is None:
        return DeterministicResult(outcome="met", detail=f"{language} is listed", unit_ids=units)
    if level is None:
        return DeterministicResult(outcome="partial", detail=f"{language} is listed but no level is stated", unit_ids=units)
    if LANGUAGE_ORDER[level] >= LANGUAGE_ORDER[check.min_level]:
        return DeterministicResult(outcome="met", detail=f"{language} is listed at {level} level", unit_ids=units)
    return DeterministicResult(outcome="contradicted", detail=f"{language} is stated at {level} level; {check.min_level} required", unit_ids=units)


def run_check(check: DeterministicCheck, candidate: TrustedCandidate, as_of: date) -> DeterministicResult:
    if check.type == "keywords":
        return check_keywords(check.terms, candidate.units)
    if check.type == "min_degree":
        return check_degree(str(check.min_degree), candidate.units, check.terms)
    if check.type == "min_years":
        return check_years(check, candidate.units, as_of)
    return check_language(check, candidate)
