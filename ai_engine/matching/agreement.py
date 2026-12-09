"""How much do two human annotators agree on the pilot's labels?

Two levels are compared:
* the OVERALL relevance label of each pair (0-3, ordered, so quadratic weighted kappa), and
* the STATUS of each requirement inside a pair (met / partial / not_evidenced / contradicted,
  four categories without a scale, so plain unweighted kappa).

The command never creates, fills in or "fixes" a label, and it never writes to an annotator's
manifest. Missing or invalid labels are reported and left out; they are NEVER counted as 0 or as
"not_evidenced". The report holds only pair ids, numbers and counts: no CV text, names, notes,
annotator ids or requirement ids.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

from sklearn.metrics import cohen_kappa_score, confusion_matrix

from ai_engine.matching.evaluation import MANIFEST_ENCODING
from ai_engine.matching.metrics import ANNOTATION_STATUSES

KAPPA_TARGET = 0.6  # the aim for the OVERALL-label kappa, written in docs/annotation_guidelines.md
LABELS = (0, 1, 2, 3)  # 0 unrelated, 1 weak, 2 moderate, 3 strong
STATUSES = ANNOTATION_STATUSES  # ("met", "partial", "not_evidenced", "contradicted")
MAJOR_GAP = 2  # labels two or more levels apart (e.g. 1 vs 3) are a major disagreement
SMALL_SAMPLE = 30  # the pilot size; fewer valid pairs makes the estimate even rougher
# Pair ids are printed in reports and messages. ``pilot.py`` generates them as "P" + 3 digits
# (P001...), and only that shape is accepted, so no name or other free text can be echoed.
# Requirement ids and every other manifest value are never printed at all.
PAIR_ID = re.compile(r"^P\d{3,6}$")
REPORT_NOTE = "Team annotations (not HR-professional labels). Aggregate report: pair ids, label numbers and counts only."
REQUIREMENT_NOTE = (
    "Requirement-level kappa is UNWEIGHTED: the four statuses are categories, not a scale. The 0.6 target of the "
    "overall-label kappa is not defined for it. The requirements of one pair come from the same CV, so they are "
    "not independent observations: read the numbers as rough."
)


def read_rows(path: str | Path) -> list[dict]:
    """Read a JSON-lines manifest. Error messages never quote the file's content."""
    try:
        text = Path(path).read_text(encoding=MANIFEST_ENCODING)
    except UnicodeDecodeError:
        raise ValueError("a manifest is not UTF-8 text") from None
    rows = []
    for number, line in enumerate(text.splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            raise ValueError(f"line {number} of a manifest is not valid JSON") from None
        if not isinstance(row, dict):
            raise ValueError(f"line {number} of a manifest is not a JSON object")
        rows.append(row)
    return rows


def _is_blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def classify_label(value: object) -> tuple[str, int | None]:
    """("valid", label), ("incomplete", None) for an empty field, or ("invalid", None)."""
    if _is_blank(value):
        return "incomplete", None
    # bool is a kind of int in Python, so ``true`` must be refused explicitly.
    if isinstance(value, int) and not isinstance(value, bool) and value in LABELS:
        return "valid", value
    return "invalid", None


def classify_status(value: object) -> tuple[str, str | None]:
    """("valid", status), ("incomplete", None) for an empty field, or ("invalid", None). Exact spelling only."""
    if _is_blank(value):
        return "incomplete", None
    if isinstance(value, str) and value in STATUSES:
        return "valid", value
    return "invalid", None


@dataclass(frozen=True)
class KappaResult:
    """``status`` tells how far the number can be trusted:

    valid                 an ordinary kappa
    valid_uninformative   a correct number, but it cannot say how well the annotators agree
    undefined             0 / 0: there is no kappa (``value`` is None)
    insufficient_data     too few pairs to compute one (``value`` is None)
    """

    value: float | None
    status: str
    note: str | None = None


def _kappa(first: list, second: list, categories: tuple, weights: str | None, unit: str) -> KappaResult:
    """Cohen's kappa = (observed agreement - chance agreement) / (1 - chance agreement); with
    ``weights="quadratic"`` it is written with disagreements instead, which is the same idea.

    Chance agreement is 100% (so the formula is 0 / 0) only when BOTH annotators used the same single
    label for everything. If just one annotator used a single label, observed and chance agreement
    are identical, so kappa is exactly 0 however well they agreed: a valid but empty number.
    """
    unit_text = "annotations" if unit == "pair" else f"{unit} annotations"
    if len(first) < 2:
        return KappaResult(None, "insufficient_data", f"kappa needs at least 2 valid paired {unit_text}")
    one_label_a, one_label_b = len(set(first)) == 1, len(set(second)) == 1
    if one_label_a and one_label_b and first[0] == second[0]:
        return KappaResult(None, "undefined", (
            f"both annotators gave every {unit} the same single label: agreement is 100%, but so is the "
            "agreement expected by chance, so kappa is 0/0 (undefined)"
        ))
    # ``labels`` is passed on purpose: without it scikit-learn would only use the labels that
    # appear, and a missing level (say nobody chose 1) would shrink the distance between 0 and 2.
    value = round(float(cohen_kappa_score(first, second, weights=weights, labels=list(categories))), 4)
    if one_label_a and one_label_b:
        return KappaResult(value, "valid_uninformative", (
            f"each annotator used one label for every {unit}, and the two labels differ: kappa is 0 "
            f"(valid) but only says that no {unit} was labelled alike"
        ))
    if one_label_a or one_label_b:
        return KappaResult(value, "valid_uninformative", (
            f"one annotator used a single label for every {unit}: kappa is exactly 0 whatever the other "
            "annotator chose, so it cannot show how well they agree; read the exact agreement and "
            "the disagreements instead"
        ))
    return KappaResult(value, "valid")


def quadratic_weighted_kappa(first: list[int], second: list[int]) -> KappaResult:
    """Kappa for the ordered overall labels 0-3: far-apart labels (0 vs 3) count more than close ones."""
    return _kappa(first, second, LABELS, "quadratic", "pair")


def unweighted_kappa(first: list[str], second: list[str], categories: tuple[str, ...]) -> KappaResult:
    """Kappa for categories without an order: a difference is a difference, whichever two categories."""
    return _kappa(first, second, categories, None, "requirement")


def _requirement_ids(row: dict, side: str) -> tuple[str, ...]:
    """The pair's requirement ids, sorted. Messages name the pair id only, never the content."""
    entries = row.get("requirement_labels")
    entries = [] if entries is None else entries
    if not isinstance(entries, list):
        raise ValueError(f"manifest {side}: pair {row['pair_id']} has a malformed requirement_labels field")
    found = []
    for entry in entries:
        requirement_id = entry.get("requirement_id") if isinstance(entry, dict) else None
        if not isinstance(requirement_id, str) or not requirement_id.strip():
            raise ValueError(f"manifest {side}: pair {row['pair_id']} has a requirement entry without a requirement_id")
        found.append(requirement_id)
    if len(found) != len(set(found)):
        raise ValueError(f"manifest {side}: pair {row['pair_id']} repeats a requirement id")
    return tuple(sorted(found))


def _index(rows: list[dict], side: str) -> dict[str, dict]:
    by_id: dict[str, dict] = {}
    repeated: set[str] = set()
    for number, row in enumerate(rows, 1):
        pair_id = row.get("pair_id")
        if not isinstance(pair_id, str) or not pair_id.strip():
            raise ValueError(f"manifest {side}: record {number} has no pair_id")
        if not PAIR_ID.match(pair_id):
            raise ValueError(f"manifest {side}: record {number} has a pair_id that is not in the generated format (P001, P002, ...)")
        if pair_id in by_id:
            repeated.add(pair_id)
        by_id[pair_id] = row
        _requirement_ids(row, side)  # checks the requirement list is well formed
    if repeated:
        raise ValueError(f"manifest {side} repeats pair ids: {', '.join(sorted(repeated))}")
    return by_id


def _annotator_ids(rows: list[dict]) -> set[str]:
    return {str(row["annotator_id"]).strip().casefold() for row in rows if str(row.get("annotator_id") or "").strip()}


def _status_map(row: dict) -> dict[str, object]:
    return {entry["requirement_id"]: entry.get("status") for entry in row.get("requirement_labels") or []}


def _requirement_level(by_a: dict[str, dict], by_b: dict[str, dict], shared: list[str]) -> dict:
    """Agreement on the status of each requirement, aligned by (pair_id, requirement_id).

    Only pairs present in both manifests are used; the identity check in ``compare_manifests`` has
    already made sure both describe the same requirements. A slot counts only if BOTH annotators gave
    a valid status. An empty status is "missing", an unknown one is "invalid"; neither is ever read as
    "not_evidenced", because that is a real answer ("the CV does not say").
    """
    first: list[str] = []
    second: list[str] = []
    slots = 0
    problems = {kind: {"a": {}, "b": {}} for kind in ("missing", "invalid")}
    for pair in shared:
        statuses = {"a": _status_map(by_a[pair]), "b": _status_map(by_b[pair])}
        for requirement_id in sorted(statuses["a"]):
            slots += 1
            states = {side: classify_status(statuses[side][requirement_id]) for side in ("a", "b")}
            for side, (kind, _) in states.items():
                if kind != "valid":
                    bucket = problems["missing" if kind == "incomplete" else "invalid"][side]
                    bucket[pair] = bucket.get(pair, 0) + 1
            if states["a"][0] == "valid" and states["b"][0] == "valid":
                first.append(states["a"][1])
                second.append(states["b"][1])

    summary = lambda kind: {  # noqa: E731
        side: {"total": sum(problems[kind][side].values()), "by_pair": dict(sorted(problems[kind][side].items()))}
        for side in ("a", "b")
    }
    missing, invalid = summary("missing"), summary("invalid")

    kappa = unweighted_kappa(first, second, STATUSES)
    met_first = ["met" if status == "met" else "other" for status in first]
    met_second = ["met" if status == "met" else "other" for status in second]
    binary_categories = ("met", "other")
    binary_kappa = unweighted_kappa(met_first, met_second, binary_categories)

    warnings: list[str] = []
    if any(missing[side]["total"] for side in missing):
        warnings.append("some requirement statuses are still empty; those slots are left out, not counted as not_evidenced")
    if any(invalid[side]["total"] for side in invalid):
        warnings.append("some requirement statuses are not one of met, partial, not_evidenced, contradicted; those slots are left out")
    for name, result in (("kappa (four statuses)", kappa), ("kappa (met versus other)", binary_kappa)):
        if result.status == "valid_uninformative":
            warnings.append(f"{name} is statistically uninformative: {result.note}")
    if 0 < len(first) < SMALL_SAMPLE:
        warnings.append(f"only {len(first)} valid paired requirement annotations: the estimate is rough")

    return {
        "note": REQUIREMENT_NOTE,
        "requirement_slots_in_both_manifests": slots,
        "valid_paired_requirement_annotations": len(first),
        "complete": bool(slots) and len(first) == slots,
        "missing": missing,
        "invalid": invalid,
        "exact_agreement": round(sum(x == y for x, y in zip(first, second)) / len(first), 4) if first else None,
        "kappa_unweighted": kappa.value,
        "kappa_status": kappa.status,
        "kappa_note": kappa.note,
        "categories": list(STATUSES),
        "confusion_matrix_rows_a_columns_b": confusion_matrix(first, second, labels=list(STATUSES)).tolist() if first else None,
        "status_counts": {"a": {s: first.count(s) for s in STATUSES}, "b": {s: second.count(s) for s in STATUSES}},
        "met_versus_other": {
            "categories": list(binary_categories),
            "exact_agreement": round(sum(x == y for x, y in zip(met_first, met_second)) / len(first), 4) if first else None,
            "kappa": binary_kappa.value,
            "kappa_status": binary_kappa.status,
            "kappa_note": binary_kappa.note,
            "confusion_matrix_rows_a_columns_b": confusion_matrix(met_first, met_second, labels=list(binary_categories)).tolist() if first else None,
        },
        "warnings": warnings,
    }


def compare_manifests(rows_a: list[dict], rows_b: list[dict]) -> dict:
    """Agreement report for two annotators. Records are matched by ``pair_id``, never by position."""
    by_a, by_b = _index(rows_a, "A"), _index(rows_b, "B")
    shared = sorted(set(by_a) & set(by_b))
    # A pair is the same pair only if its pair id, job, candidate file and requirement ids all agree.
    # Only pair ids are named in the message: job and file values are never echoed.
    mismatches = []
    for description, differs in (
        ("a different job", lambda p: by_a[p].get("job_id") != by_b[p].get("job_id")),
        ("a different candidate file", lambda p: by_a[p].get("candidate_file") != by_b[p].get("candidate_file")),
        ("different requirement ids", lambda p: _requirement_ids(by_a[p], "A") != _requirement_ids(by_b[p], "B")),
    ):
        pairs = [p for p in shared if differs(p)]
        if pairs:
            mismatches.append(f"{description} for {', '.join(pairs)}")
    if mismatches:
        raise ValueError("the two manifests do not describe the same annotation pairs: " + "; ".join(mismatches))

    states = {"a": {}, "b": {}}
    for side, by_id in (("a", by_a), ("b", by_b)):
        for pair, row in by_id.items():
            states[side][pair] = classify_label(row.get("overall_label"))
    incomplete = {side: sorted(p for p, (kind, _) in states[side].items() if kind == "incomplete") for side in states}
    invalid = {side: sorted(p for p, (kind, _) in states[side].items() if kind == "invalid") for side in states}

    usable = [p for p in shared if states["a"][p][0] == "valid" and states["b"][p][0] == "valid"]
    first = [states["a"][p][1] for p in usable]
    second = [states["b"][p][1] for p in usable]

    agreements = sum(x == y for x, y in zip(first, second))
    items = [
        {"pair_id": p, "label_a": x, "label_b": y, "gap": abs(x - y), "severity": "major" if abs(x - y) >= MAJOR_GAP else "minor"}
        for p, x, y in zip(usable, first, second)
        if x != y
    ]
    items.sort(key=lambda item: (-item["gap"], item["pair_id"]))
    kappa = quadratic_weighted_kappa(first, second)

    only_a, only_b = sorted(set(by_a) - set(by_b)), sorted(set(by_b) - set(by_a))
    warnings: list[str] = []
    if only_a or only_b:
        warnings.append("the manifests do not contain the same pair ids; only pairs present in both are compared")
    if incomplete["a"] or incomplete["b"]:
        warnings.append("some pairs have no overall_label yet; they are left out, not counted as 0")
    if invalid["a"] or invalid["b"]:
        warnings.append("some overall_label values are not an integer from 0 to 3; they are left out")
    if kappa.status == "valid_uninformative":
        warnings.append(f"kappa is statistically uninformative: {kappa.note}")
    if 0 < len(usable) < SMALL_SAMPLE:
        warnings.append(f"only {len(usable)} valid paired annotations (pilot size is {SMALL_SAMPLE}): the estimate is rough")
    if _annotator_ids(rows_a) & _annotator_ids(rows_b):
        warnings.append("both manifests carry the same annotator_id: they may not be independent annotations")

    counts = lambda values: {str(label): values.count(label) for label in LABELS}  # noqa: E731
    return {
        "label": REPORT_NOTE,
        "pairs_in_manifest_a": len(by_a),
        "pairs_in_manifest_b": len(by_b),
        "pairs_in_both": len(shared),
        "only_in_a": only_a,
        "only_in_b": only_b,
        "incomplete": incomplete,
        "invalid": invalid,
        "valid_paired_annotations": len(usable),
        "complete": not (only_a or only_b or any(incomplete.values()) or any(invalid.values())),
        "exact_agreement": round(agreements / len(usable), 4) if usable else None,
        "kappa_quadratic_weighted": kappa.value,
        "kappa_status": kappa.status,
        "kappa_note": kappa.note,
        "guideline_target": KAPPA_TARGET,
        # The 0.6 target is judged only for an informative kappa.
        "meets_guideline_target": kappa.value >= KAPPA_TARGET if kappa.status == "valid" else None,
        "disagreements": {
            "minor": sum(item["severity"] == "minor" for item in items),
            "major": sum(item["severity"] == "major" for item in items),
            "items": items,
        },
        "label_counts": {"a": counts(first), "b": counts(second)},
        "confusion_matrix_rows_a_columns_b": confusion_matrix(first, second, labels=list(LABELS)).tolist() if usable else None,
        "warnings": warnings,
        "requirement_level": _requirement_level(by_a, by_b, shared),
    }


def write_report(report: dict, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
