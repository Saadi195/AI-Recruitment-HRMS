"""Requirement-level agreement (met / partial / not_evidenced / contradicted). All data is invented.

Names such as "Jordan Fictive" are planted in fields that must never reach a report or a message.
"""

import json

import numpy as np
import pytest
from sklearn.metrics import cohen_kappa_score

import run_match
from ai_engine.matching import agreement

STATUSES = ["met", "partial", "not_evidenced", "contradicted"]
PLANTED = ("Jordan", "Fictive", "reconciliations", "jordan.fictive@example.com", "AB")


def pair(pair_id: str, statuses: list, *, requirement_ids: list | None = None, label=None, **extra) -> dict:
    """One manifest row. ``statuses`` are the requirement statuses in the order of the ids R1, R2, ..."""
    ids = requirement_ids or [f"R{number}" for number in range(1, len(statuses) + 1)]
    row = {
        "pair_id": pair_id, "job_id": "staff_accountant", "candidate_file": "cvs/Jordan_Fictive.pdf", "overall_label": label,
        "annotator_id": "AB", "notes": "Jordan Fictive, reconciliations, jordan.fictive@example.com",
        "requirement_labels": [
            {"requirement_id": requirement, "status": status, "supporting_block_ids": ["p1-b1"]}
            for requirement, status in zip(ids, statuses)
        ],
    }
    return row | extra


def manifest(statuses_by_pair: dict[str, list], **extra) -> list[dict]:
    return [pair(pair_id, statuses, **extra) for pair_id, statuses in statuses_by_pair.items()]


def requirement_level(first: dict, second: dict) -> dict:
    return agreement.compare_manifests(manifest(first), manifest(second))["requirement_level"]


def unweighted_formula(first: list[str], second: list[str]) -> float:
    """(observed - chance) / (1 - chance), written out separately from scikit-learn."""
    n = len(first)
    observed = sum(x == y for x, y in zip(first, second)) / n
    chance = sum((first.count(c) / n) * (second.count(c) / n) for c in STATUSES)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (observed - chance) / (1 - chance) if chance != 1 else float("nan")


# ---- the numbers ------------------------------------------------------------------------------
def test_perfect_agreement_on_all_four_statuses() -> None:
    same = {"P001": ["met", "partial", "not_evidenced", "contradicted"], "P002": ["met", "met", "not_evidenced", "partial"]}

    block = requirement_level(same, same)

    assert block["valid_paired_requirement_annotations"] == 8 and block["exact_agreement"] == 1.0
    assert block["kappa_unweighted"] == 1.0 and block["kappa_status"] == "valid"
    assert block["met_versus_other"]["kappa"] == 1.0 and block["complete"] is True
    assert sum(block["confusion_matrix_rows_a_columns_b"][i][i] for i in range(4)) == 8


def test_partial_agreement_matches_a_hand_calculation() -> None:
    # A: met met partial not_evidenced     B: met partial partial not_evidenced
    # observed agreement 3/4; chance = .5*.25 + .25*.5 + .25*.25 = .3125; kappa = (.75-.3125)/(1-.3125) = 0.6364
    # met versus other: A = 1 1 0 0, B = 1 0 0 0; chance = .5*.25 + .5*.75 = .5; kappa = (.75-.5)/.5 = 0.5
    block = requirement_level({"P001": ["met", "met", "partial", "not_evidenced"]}, {"P001": ["met", "partial", "partial", "not_evidenced"]})

    assert block["exact_agreement"] == 0.75 and block["kappa_unweighted"] == pytest.approx(0.6364, abs=1e-4)
    assert block["met_versus_other"]["exact_agreement"] == 0.75 and block["met_versus_other"]["kappa"] == 0.5
    assert block["confusion_matrix_rows_a_columns_b"] == [[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 0]]
    assert block["met_versus_other"]["confusion_matrix_rows_a_columns_b"] == [[1, 1], [0, 2]]
    assert block["categories"] == STATUSES and block["met_versus_other"]["categories"] == ["met", "other"]


def test_four_category_confusion_matrix_keeps_every_status_in_a_fixed_order() -> None:
    first = {"P001": ["met", "partial", "not_evidenced"], "P002": ["contradicted", "met", "contradicted"]}
    second = {"P001": ["met", "not_evidenced", "not_evidenced"], "P002": ["contradicted", "partial", "contradicted"]}

    block = requirement_level(first, second)

    assert block["confusion_matrix_rows_a_columns_b"] == [[1, 1, 0, 0], [0, 0, 1, 0], [0, 0, 1, 0], [0, 0, 0, 2]]
    assert block["status_counts"]["a"] == {"met": 2, "partial": 1, "not_evidenced": 1, "contradicted": 2}


def test_kappa_equals_the_textbook_formula_and_scikit_learn_on_random_cases() -> None:
    generator = np.random.RandomState(11)
    checked = 0
    for _ in range(150):
        n = int(generator.randint(2, 30))
        first = [STATUSES[i] for i in generator.randint(0, 4, size=n)]
        second = [x if generator.rand() < 0.6 else STATUSES[generator.randint(0, 4)] for x in first]
        result = agreement.unweighted_kappa(first, second, tuple(STATUSES))
        if result.status != "valid":
            continue
        checked += 1
        assert result.value == pytest.approx(round(cohen_kappa_score(first, second, labels=STATUSES), 4), abs=1e-9)
        assert result.value == pytest.approx(unweighted_formula(first, second), abs=1e-4)
    assert checked > 80


def test_statuses_are_categories_not_a_scale() -> None:
    """Swapping the names not_evidenced and contradicted for BOTH annotators must not change kappa."""
    # Chosen so that a weighted (ordered) kappa WOULD change: quadratic 0.3425 before, 0.3333 after the swap.
    first = ["met", "partial", "not_evidenced", "contradicted", "partial", "met", "partial", "contradicted"]
    second = ["met", "contradicted", "not_evidenced", "partial", "partial", "not_evidenced", "partial", "contradicted"]
    swap = {"not_evidenced": "contradicted", "contradicted": "not_evidenced", "met": "met", "partial": "partial"}

    original = requirement_level({"P001": first}, {"P001": second})["kappa_unweighted"]
    swapped = requirement_level({"P001": [swap[x] for x in first]}, {"P001": [swap[x] for x in second]})["kappa_unweighted"]

    assert original == swapped == pytest.approx(0.4894, abs=1e-4)


# ---- alignment by (pair_id, requirement_id) ----------------------------------------------------
def test_requirements_are_matched_by_id_not_by_position() -> None:
    first = [pair("P001", ["met", "partial"], requirement_ids=["R1", "R2"])]
    second = [pair("P001", ["partial", "met"], requirement_ids=["R2", "R1"])]  # same answers, listed in the other order

    block = agreement.compare_manifests(first, second)["requirement_level"]

    assert block["exact_agreement"] == 1.0 and block["valid_paired_requirement_annotations"] == 2


def test_the_same_requirement_id_in_two_pairs_is_two_different_slots() -> None:
    first = {"P001": ["met", "partial"], "P002": ["met", "partial"]}
    second = {"P001": ["met", "partial"], "P002": ["partial", "partial"]}  # only P002/R1 differs

    block = requirement_level(first, second)

    assert block["valid_paired_requirement_annotations"] == 4 and block["exact_agreement"] == 0.75


def test_row_order_does_not_matter() -> None:
    first = manifest({"P001": ["met", "partial"], "P002": ["not_evidenced", "met"], "P003": ["contradicted", "met"]})
    second = manifest({"P001": ["met", "met"], "P002": ["not_evidenced", "partial"], "P003": ["contradicted", "met"]})

    assert agreement.compare_manifests(first, second) == agreement.compare_manifests(list(reversed(first)), list(reversed(second)))


def test_pairs_in_only_one_manifest_are_not_compared() -> None:
    first = manifest({"P001": ["met", "partial"], "P002": ["met", "met"]})
    second = manifest({"P001": ["met", "partial"]})

    report = agreement.compare_manifests(first, second)

    assert report["requirement_level"]["requirement_slots_in_both_manifests"] == 2 and report["only_in_a"] == ["P002"]


# ---- missing and invalid are separate, and never become "not_evidenced" ------------------------
def test_missing_and_invalid_statuses_are_counted_separately_and_left_out() -> None:
    first = manifest({"P001": [None, "", "met", "met"], "P002": ["partial", "met", "met", "met"]})
    second = manifest({"P001": ["met", "met", "Met", "yes"], "P002": [3, True, "partial", None]})
    del first[1]["requirement_labels"][1]["status"]  # an absent key is a missing status too

    block = agreement.compare_manifests(first, second)["requirement_level"]

    assert block["requirement_slots_in_both_manifests"] == 8
    assert block["missing"]["a"] == {"total": 3, "by_pair": {"P001": 2, "P002": 1}}
    assert block["missing"]["b"] == {"total": 1, "by_pair": {"P002": 1}}
    assert block["invalid"]["a"]["total"] == 0 and block["invalid"]["b"] == {"total": 4, "by_pair": {"P001": 2, "P002": 2}}
    assert block["valid_paired_requirement_annotations"] == 1 and block["complete"] is False
    assert any("still empty" in w for w in block["warnings"]) and any("not one of met" in w for w in block["warnings"])


def test_an_empty_status_is_not_treated_as_not_evidenced() -> None:
    first = manifest({"P001": [None, "met", "partial"]})
    second = manifest({"P001": ["not_evidenced", "met", "partial"]})

    block = agreement.compare_manifests(first, second)["requirement_level"]

    assert block["valid_paired_requirement_annotations"] == 2 and block["exact_agreement"] == 1.0
    assert block["status_counts"]["b"]["not_evidenced"] == 0  # the first slot never entered the counts
    assert block["missing"]["a"]["total"] == 1


def test_overall_labels_and_requirement_statuses_are_independent() -> None:
    only_statuses = agreement.compare_manifests(manifest({"P001": ["met", "partial", "met"]}), manifest({"P001": ["met", "partial", "met"]}))
    only_labels = agreement.compare_manifests(
        [pair("P001", [None, None], label=2), pair("P002", [None, None], label=3)],
        [pair("P001", [None, None], label=2), pair("P002", [None, None], label=1)],
    )

    assert only_statuses["valid_paired_annotations"] == 0 and only_statuses["requirement_level"]["valid_paired_requirement_annotations"] == 3
    assert only_labels["valid_paired_annotations"] == 2 and only_labels["exact_agreement"] == 0.5
    assert only_labels["requirement_level"]["valid_paired_requirement_annotations"] == 0
    assert only_labels["requirement_level"]["kappa_unweighted"] is None


# ---- undefined and uninformative kappa ---------------------------------------------------------
@pytest.mark.parametrize("first, second, four, binary", [
    (["met"], ["met"], "insufficient_data", "insufficient_data"),
    (["not_evidenced"] * 4, ["not_evidenced"] * 4, "undefined", "undefined"),
    (["partial", "not_evidenced", "partial"], ["partial", "not_evidenced", "partial"], "valid", "undefined"),
    (["not_evidenced"] * 5, ["met", "partial", "not_evidenced", "contradicted", "met"], "valid_uninformative", "valid_uninformative"),
    (["met"] * 4, ["partial"] * 4, "valid_uninformative", "valid_uninformative"),
    (["met", "partial", "met", "partial"], ["met", "met", "partial", "partial"], "valid", "valid"),
])
def test_degenerate_cases_get_the_right_status(first, second, four, binary) -> None:
    block = requirement_level({"P001": first}, {"P001": second})

    assert block["kappa_status"] == four and block["met_versus_other"]["kappa_status"] == binary


def test_undefined_and_uninformative_kappa_values_and_warnings() -> None:
    undefined = requirement_level({"P001": ["not_evidenced"] * 4}, {"P001": ["not_evidenced"] * 4})
    constant = requirement_level({"P001": ["not_evidenced"] * 5}, {"P001": ["met", "partial", "met", "partial", "met"]})

    assert undefined["kappa_unweighted"] is None and undefined["exact_agreement"] == 1.0 and "0/0" in undefined["kappa_note"]
    assert constant["kappa_unweighted"] == 0.0 and constant["met_versus_other"]["kappa"] == 0.0
    assert any("statistically uninformative" in warning for warning in constant["warnings"])


def test_no_requirement_slots_gives_no_numbers() -> None:
    block = agreement.compare_manifests([pair("P001", [])], [pair("P001", [])])["requirement_level"]

    assert block["requirement_slots_in_both_manifests"] == 0 and block["complete"] is False
    assert block["exact_agreement"] is None and block["kappa_unweighted"] is None
    assert block["confusion_matrix_rows_a_columns_b"] is None and block["met_versus_other"]["confusion_matrix_rows_a_columns_b"] is None
    assert block["kappa_status"] == "insufficient_data"


def test_the_overall_label_target_is_not_applied_to_requirement_kappa() -> None:
    block = requirement_level({"P001": ["met", "partial", "met", "partial"] * 3}, {"P001": ["met", "partial", "met", "partial"] * 3})

    assert block["kappa_unweighted"] == 1.0
    assert not any("target" in key for key in block) and "target" in block["note"]


def test_small_samples_are_flagged() -> None:
    small = requirement_level({"P001": ["met", "partial", "met"]}, {"P001": ["met", "partial", "partial"]})
    large = requirement_level({"P001": ["met", "partial"] * 20}, {"P001": ["met", "partial"] * 20})

    assert any("rough" in warning for warning in small["warnings"]) and not any("rough" in w for w in large["warnings"])


# ---- command line and privacy -----------------------------------------------------------------
def write(path, rows) -> str:
    path.write_text("\n".join(json.dumps(row) for row in rows) + "\n", encoding="utf-8")
    return str(path)


def test_the_command_prints_the_requirement_section_without_ids_or_text(tmp_path, capsys) -> None:
    # Free text is planted even in the requirement ids and block ids: none of it may be echoed.
    odd = ["R1 Jordan Fictive reconciliations", "jordan.fictive@example.com"]
    first = [pair("P001", ["met", None], requirement_ids=odd, label=2), pair("P002", ["met", "partial"], label=1)]
    second = [pair("P001", ["partial", "met"], requirement_ids=odd, label=2), pair("P002", ["met", "partial"], label=3)]
    file_a, file_b = write(tmp_path / "a.jsonl", first), write(tmp_path / "b.jsonl", second)
    report_path = tmp_path / "out.json"
    before = (open(file_a, "rb").read(), open(file_b, "rb").read())

    code = run_match.main(["agreement", "--a", file_a, "--b", file_b, "--report", str(report_path)])
    output = capsys.readouterr()

    assert code == 0
    assert "requirement statuses (met / partial / not_evidenced / contradicted):" in output.out
    assert "valid paired requirement annotations: 3 of 4 slots" in output.out
    assert "missing: manifest A 1, manifest B 0" in output.out and "missing in manifest A, by pair: P001 (1)" in output.out
    assert "unweighted kappa:" in output.out and "met versus all other statuses:" in output.out
    assert "quadratic weighted kappa (overall labels):" in output.out  # the overall section is still there
    assert "NOT met" not in output.out.split("requirement statuses")[1]
    saved = report_path.read_text(encoding="utf-8")
    assert json.loads(saved)["requirement_level"]["valid_paired_requirement_annotations"] == 3
    for private in PLANTED:
        assert private not in output.out + output.err + saved, private
    assert "p1-b1" not in output.out + saved  # supporting block ids are not part of this report
    assert (open(file_a, "rb").read(), open(file_b, "rb").read()) == before


def test_the_command_reports_requirement_mismatches_in_one_safe_line(tmp_path, capsys) -> None:
    file_a = write(tmp_path / "a.jsonl", manifest({"P001": ["met", "partial"]}))
    file_b = write(tmp_path / "b.jsonl", [pair("P001", ["met", "partial"], requirement_ids=["R1", "R9"])])

    assert run_match.main(["agreement", "--a", file_a, "--b", file_b]) == 1

    errors = capsys.readouterr().err
    assert "different requirement ids for P001" in errors and "R9" not in errors and "Traceback" not in errors
