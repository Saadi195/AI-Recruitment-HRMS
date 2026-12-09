"""Annotator agreement: kappa, exact agreement, disagreements and safe handling of bad input.

All manifests here are invented. Names such as "Jordan Fictive" are planted in the private fields
(notes, candidate_file) to prove that the agreement report never repeats them.
"""

import json

import numpy as np
import pytest

import run_match
from ai_engine.matching import agreement

PRIVATE = ("Jordan", "Fictive", "reconciliations", "jordan.fictive@example.com")


def rows(labels: dict, *, job="staff_accountant", annotator="") -> list[dict]:
    """One manifest row per pair id. A label of None means "not annotated yet"."""
    return [
        {"pair_id": pair, "job_id": job, "candidate_file": "cvs/Jordan_Fictive.pdf", "overall_label": label,
         "annotator_id": annotator, "notes": "Jordan Fictive wrote reconciliations, jordan.fictive@example.com",
         "requirement_labels": []}
        for pair, label in labels.items()
    ]


def ids(count: int) -> list[str]:
    return [f"P{number:03d}" for number in range(1, count + 1)]


def write(path, manifest_rows) -> str:
    path.write_text("\n".join(json.dumps(row) for row in manifest_rows) + "\n", encoding="utf-8")
    return str(path)


def independent_kappa(first, second) -> float:
    """Quadratic weighted kappa from its textbook formula, written separately from scikit-learn."""
    n = len(first)
    observed = np.zeros((4, 4))
    for x, y in zip(first, second):
        observed[x, y] += 1
    expected = np.outer(observed.sum(axis=1), observed.sum(axis=0)) / n
    weights = np.array([[(i - j) ** 2 / 9 for j in range(4)] for i in range(4)])
    return 1 - (weights * observed).sum() / (weights * expected).sum()


# ---- the kappa value ------------------------------------------------------------------
def test_perfect_agreement() -> None:
    labels = dict(zip(ids(8), [0, 1, 2, 3, 3, 2, 1, 0]))

    report = agreement.compare_manifests(rows(labels), rows(labels))

    assert report["kappa_quadratic_weighted"] == 1.0 and report["exact_agreement"] == 1.0
    assert report["meets_guideline_target"] is True and report["complete"] is True
    assert report["disagreements"] == {"minor": 0, "major": 0, "items": []}


def test_partial_agreement_matches_a_hand_calculation() -> None:
    # Worked by hand: observed disagreement 1/36, expected 2/9, so kappa = 1 - (1/36) / (2/9) = 0.875.
    first = dict(zip(ids(4), [0, 1, 2, 3]))
    second = dict(zip(ids(4), [0, 1, 2, 2]))

    report = agreement.compare_manifests(rows(first), rows(second))

    assert report["kappa_quadratic_weighted"] == pytest.approx(0.875)
    assert report["exact_agreement"] == 0.75
    assert report["disagreements"]["items"] == [{"pair_id": "P004", "label_a": 3, "label_b": 2, "gap": 1, "severity": "minor"}]
    assert report["meets_guideline_target"] is True


def test_kappa_equals_the_textbook_formula_even_when_a_level_is_never_used() -> None:
    # Nobody used label 1. A naive implementation would treat 0, 2, 3 as neighbours.
    first = [0, 2, 3, 3, 0, 2, 3, 0, 2, 3]
    second = [0, 2, 3, 2, 0, 3, 3, 2, 2, 3]

    result = agreement.quadratic_weighted_kappa(first, second)

    assert result.status == "valid" and result.note is None
    assert result.value == pytest.approx(independent_kappa(first, second), abs=1e-4)


def test_major_and_minor_disagreements_are_separated_and_sorted() -> None:
    first = dict(zip(ids(6), [0, 1, 2, 3, 3, 1]))
    second = dict(zip(ids(6), [3, 2, 2, 0, 2, 3]))

    report = agreement.compare_manifests(rows(first), rows(second))

    assert report["disagreements"]["major"] == 3 and report["disagreements"]["minor"] == 2
    assert [item["pair_id"] for item in report["disagreements"]["items"]] == ["P001", "P004", "P006", "P002", "P005"]
    assert {item["severity"] for item in report["disagreements"]["items"] if item["gap"] >= 2} == {"major"}
    assert report["kappa_quadratic_weighted"] < agreement.KAPPA_TARGET and report["meets_guideline_target"] is False


# ---- matching records by pair id ------------------------------------------------------
def test_row_order_does_not_matter() -> None:
    first = rows(dict(zip(ids(6), [0, 1, 2, 3, 1, 2])))
    second = rows(dict(zip(ids(6), [0, 1, 3, 3, 1, 1])))

    straight = agreement.compare_manifests(first, second)
    shuffled = agreement.compare_manifests(first, list(reversed(second)))

    assert straight == shuffled and straight["exact_agreement"] == pytest.approx(4 / 6, abs=1e-4)


def test_duplicate_pair_ids_are_refused() -> None:
    twice = rows({"P001": 1, "P002": 2}) + rows({"P001": 3})

    with pytest.raises(ValueError, match="repeats pair ids: P001"):
        agreement.compare_manifests(twice, rows({"P001": 1, "P002": 2}))


def test_record_without_pair_id_is_refused() -> None:
    broken = rows({"P001": 1}) + [{"overall_label": 2}]

    with pytest.raises(ValueError, match="no pair_id"):
        agreement.compare_manifests(broken, rows({"P001": 1}))


def test_same_pair_id_with_a_different_job_means_different_pilots() -> None:
    with pytest.raises(ValueError, match="do not describe the same annotation pairs: a different job for P001"):
        agreement.compare_manifests(rows({"P001": 1}, job="staff_accountant"), rows({"P001": 1}, job="chef_de_partie"))


def test_missing_pair_ids_are_reported_and_only_shared_pairs_are_compared() -> None:
    first = rows(dict(zip(ids(5), [0, 1, 2, 3, 3])))
    second = rows(dict(zip(ids(4), [0, 1, 2, 3])))

    report = agreement.compare_manifests(first, second)

    assert report["only_in_a"] == ["P005"] and report["only_in_b"] == []
    assert report["pairs_in_both"] == 4 and report["valid_paired_annotations"] == 4
    assert report["complete"] is False and any("same pair ids" in warning for warning in report["warnings"])


# ---- incomplete, invalid, empty and degenerate input ------------------------------------
def test_unlabelled_pairs_are_left_out_and_never_counted_as_zero() -> None:
    first = rows({"P001": 3, "P002": None, "P003": 0, "P004": 2})
    second = rows({"P001": 3, "P002": 1, "P003": 0, "P004": None})
    del first[3]["overall_label"]  # a missing key is the same as an empty field

    report = agreement.compare_manifests(first, second)

    assert report["valid_paired_annotations"] == 2 and report["exact_agreement"] == 1.0
    assert report["incomplete"] == {"a": ["P002", "P004"], "b": ["P004"]} and report["complete"] is False
    assert report["label_counts"]["a"]["0"] == 1  # the single real 0 only


@pytest.mark.parametrize("bad", [4, -1, "2", 2.0, 2.5, True, [2], {"x": 1}])
def test_invalid_labels_are_reported_and_excluded(bad) -> None:
    first = rows({"P001": 1, "P002": 2, "P003": 3})
    second = rows({"P001": 1, "P002": bad, "P003": 3})

    report = agreement.compare_manifests(first, second)

    assert report["invalid"] == {"a": [], "b": ["P002"]}
    assert report["valid_paired_annotations"] == 2 and report["complete"] is False
    assert any("not an integer from 0 to 3" in warning for warning in report["warnings"])


def test_empty_manifests_give_no_numbers_instead_of_a_misleading_one() -> None:
    report = agreement.compare_manifests([], [])

    assert report["valid_paired_annotations"] == 0 and report["exact_agreement"] is None
    assert report["kappa_quadratic_weighted"] is None and report["meets_guideline_target"] is None
    assert report["confusion_matrix_rows_a_columns_b"] is None and "at least 2" in report["kappa_note"]
    one_empty = agreement.compare_manifests(rows({"P001": 1}), [])
    assert one_empty["only_in_a"] == ["P001"] and one_empty["kappa_quadratic_weighted"] is None


def test_single_pair_has_no_kappa() -> None:
    report = agreement.compare_manifests(rows({"P001": 2}), rows({"P001": 2}))

    assert report["exact_agreement"] == 1.0 and report["kappa_quadratic_weighted"] is None


def test_everyone_choosing_the_same_label_is_not_reported_as_kappa_one_or_nan() -> None:
    same = dict(zip(ids(5), [2] * 5))

    report = agreement.compare_manifests(rows(same), rows(same))

    assert report["exact_agreement"] == 1.0
    assert report["kappa_quadratic_weighted"] is None and report["meets_guideline_target"] is None
    assert report["kappa_status"] == "undefined" and "single label" in report["kappa_note"]


def test_one_annotator_using_a_single_label_gives_a_valid_zero_with_a_warning() -> None:
    varied = dict(zip(ids(5), [0, 1, 2, 3, 2]))
    constant = dict(zip(ids(5), [2] * 5))

    report = agreement.compare_manifests(rows(varied), rows(constant))

    assert report["kappa_quadratic_weighted"] == 0.0 and report["kappa_status"] == "valid_uninformative"
    assert report["exact_agreement"] == pytest.approx(0.4)
    assert report["meets_guideline_target"] is None  # the target is judged only for an informative kappa
    assert any("statistically uninformative" in warning for warning in report["warnings"])


def test_same_annotator_id_in_both_files_raises_a_warning() -> None:
    labels = dict(zip(ids(4), [0, 1, 2, 3]))

    report = agreement.compare_manifests(rows(labels, annotator="AB"), rows(labels, annotator=" ab "))

    assert any("same annotator_id" in warning for warning in report["warnings"])
    assert not any("same annotator_id" in w for w in agreement.compare_manifests(rows(labels, annotator="AB"), rows(labels, annotator="CD"))["warnings"])


def test_manifest_file_reading_is_tolerant_but_safe(tmp_path) -> None:
    bom = tmp_path / "bom.jsonl"
    bom.write_bytes(b"\xef\xbb\xbf" + json.dumps(rows({"P001": 1})[0]).encode() + b"\n\n")
    assert agreement.read_rows(bom)[0]["pair_id"] == "P001"

    bad_json = tmp_path / "bad.jsonl"
    bad_json.write_text('{"pair_id": "P001"}\n{Jordan Fictive reconciliations\n', encoding="utf-8")
    with pytest.raises(ValueError, match="line 2 of a manifest is not valid JSON") as error:
        agreement.read_rows(bad_json)
    assert "Jordan" not in str(error.value)

    not_object = tmp_path / "list.jsonl"
    not_object.write_text("[1, 2]\n", encoding="utf-8")
    with pytest.raises(ValueError, match="not a JSON object"):
        agreement.read_rows(not_object)


# ---- command line, privacy and input safety ------------------------------------------------
def test_command_prints_a_summary_writes_a_private_free_report_and_leaves_inputs_alone(tmp_path, capsys) -> None:
    labels_a = dict(zip(ids(6), [0, 1, 2, 3, 3, 1]))
    labels_b = dict(zip(ids(6), [0, 1, 2, 2, 3, 3]))
    file_a = write(tmp_path / "a.jsonl", rows(labels_a, annotator="AB"))
    file_b = write(tmp_path / "b.jsonl", rows(labels_b, annotator="CD"))
    before = (open(file_a, "rb").read(), open(file_b, "rb").read())
    report_path = tmp_path / "out" / "agreement.json"

    code = run_match.main(["agreement", "--a", file_a, "--b", file_b, "--report", str(report_path)])
    output = capsys.readouterr()

    assert code == 0
    assert "valid paired annotations: 6" in output.out and "quadratic weighted kappa (overall labels):" in output.out
    assert "1 minor" in output.out and "1 major" in output.out and "P006: A=1 B=3 (major)" in output.out
    assert "guideline target 0.6:" in output.out
    saved = report_path.read_text(encoding="utf-8")
    assert json.loads(saved)["valid_paired_annotations"] == 6
    for private in (*PRIVATE, "AB", "CD", "cvs/"):
        assert private not in output.out + output.err + saved, private
    assert (open(file_a, "rb").read(), open(file_b, "rb").read()) == before


def test_command_refuses_to_write_the_report_over_an_input(tmp_path, capsys) -> None:
    file_a = write(tmp_path / "a.jsonl", rows({"P001": 1, "P002": 2}))
    file_b = write(tmp_path / "b.jsonl", rows({"P001": 1, "P002": 2}))
    before = open(file_a, "rb").read()

    code = run_match.main(["agreement", "--a", file_a, "--b", file_b, "--report", file_a])

    assert code == 1 and "must not be one of the annotators' manifests" in capsys.readouterr().err
    assert open(file_a, "rb").read() == before


def test_command_reports_bad_input_in_one_safe_line(tmp_path, capsys) -> None:
    good = write(tmp_path / "good.jsonl", rows({"P001": 1}))
    duplicate = write(tmp_path / "dup.jsonl", rows({"P001": 1}) + rows({"P001": 2}))

    assert run_match.main(["agreement", "--a", good, "--b", duplicate]) == 1
    assert run_match.main(["agreement", "--a", good, "--b", str(tmp_path / "Jordan_Fictive_secret.jsonl")]) == 1

    errors = capsys.readouterr().err
    assert errors.count("matching failed") == 2 and "Traceback" not in errors and "Jordan" not in errors


def test_command_on_empty_and_unfinished_manifests_explains_instead_of_guessing(tmp_path, capsys) -> None:
    empty = write(tmp_path / "empty.jsonl", [])
    unfinished = write(tmp_path / "todo.jsonl", rows(dict.fromkeys(ids(3))))

    assert run_match.main(["agreement", "--a", empty, "--b", empty]) == 0
    assert run_match.main(["agreement", "--a", unfinished, "--b", unfinished]) == 0
    output = capsys.readouterr().out

    assert output.count("quadratic weighted kappa (overall labels): not computed (too few pairs)") == 2
    assert "incomplete in manifest A: P001, P002, P003" in output and "left out, not counted as 0" in output
    assert "MET" not in output and "NOT met" not in output


# ---- kappa edge cases: undefined, valid-but-uninformative, too little data ----------------------
def textbook(first, second):
    """The formula with the 0/0 case left visible (nan) instead of hidden."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return independent_kappa(first, second)


@pytest.mark.parametrize("first, second, status", [
    ([], [], "insufficient_data"),
    ([2], [2], "insufficient_data"),
    ([2], [0], "insufficient_data"),
    ([2] * 6, [2] * 6, "undefined"),                       # identical constants: 0/0
    ([1] * 6, [3] * 6, "valid_uninformative"),             # different constants
    ([2] * 6, [0, 1, 2, 3, 2, 2], "valid_uninformative"),  # one constant, one varied
    ([0, 1, 2, 3, 2, 2], [3] * 6, "valid_uninformative"),  # the same, other way round
    ([2] * 6, [2, 2, 2, 2, 2, 3], "valid_uninformative"),  # one constant, nearly perfect agreement
    ([0, 1, 2, 3], [0, 1, 2, 2], "valid"),
])
def test_every_degenerate_case_has_the_right_status(first, second, status) -> None:
    assert agreement.quadratic_weighted_kappa(first, second).status == status


def test_identical_constant_labels_really_are_zero_over_zero() -> None:
    first = second = [2] * 6

    result = agreement.quadratic_weighted_kappa(first, second)

    assert np.isnan(textbook(first, second))  # the formula itself breaks down: 0 / 0
    assert result.value is None and "0/0" in result.note


@pytest.mark.parametrize("first, second", [
    ([1] * 6, [3] * 6),
    ([2] * 6, [0, 1, 2, 3, 2, 2]),
    ([2] * 6, [2, 2, 2, 2, 2, 3]),
    ([3] * 8, [3, 3, 3, 3, 3, 3, 3, 0]),
])
def test_constant_annotator_gives_exactly_zero_in_the_formula_and_in_scikit_learn(first, second) -> None:
    from sklearn.metrics import cohen_kappa_score

    result = agreement.quadratic_weighted_kappa(first, second)

    assert textbook(first, second) == pytest.approx(0.0, abs=1e-12)
    assert cohen_kappa_score(first, second, weights="quadratic", labels=[0, 1, 2, 3]) == pytest.approx(0.0, abs=1e-12)
    assert result.value == 0.0 and result.status == "valid_uninformative" and result.note


def test_agreement_with_scikit_learn_on_many_random_informative_cases() -> None:
    from sklearn.metrics import cohen_kappa_score

    generator = np.random.RandomState(7)
    checked = 0
    for _ in range(200):
        first = generator.randint(0, 4, size=generator.randint(2, 40)).tolist()
        second = [int(np.clip(x + generator.randint(-1, 2), 0, 3)) for x in first]
        result = agreement.quadratic_weighted_kappa(first, second)
        if result.status != "valid":
            continue
        checked += 1
        expected = cohen_kappa_score(first, second, weights="quadratic", labels=[0, 1, 2, 3])
        assert result.value == pytest.approx(round(expected, 4), abs=1e-9)
        assert result.value == pytest.approx(textbook(first, second), abs=1e-4)
    assert checked > 100


def test_uninformative_and_undefined_results_never_claim_the_target_is_met_or_missed() -> None:
    same = dict(zip(ids(5), [3] * 5))
    one_label = dict(zip(ids(5), [3, 3, 3, 3, 3]))
    varied = dict(zip(ids(5), [3, 3, 3, 3, 2]))

    undefined = agreement.compare_manifests(rows(same), rows(one_label))
    uninformative = agreement.compare_manifests(rows(one_label), rows(varied))

    assert undefined["kappa_status"] == "undefined" and undefined["meets_guideline_target"] is None
    assert uninformative["kappa_status"] == "valid_uninformative" and uninformative["meets_guideline_target"] is None
    assert uninformative["exact_agreement"] == pytest.approx(0.8)


def test_a_blank_string_is_an_unfinished_label_not_an_invalid_one() -> None:
    report = agreement.compare_manifests(rows({"P001": "  ", "P002": 1}), rows({"P001": 2, "P002": 1}))

    assert report["incomplete"]["a"] == ["P001"] and report["invalid"]["a"] == []


# ---- pair identity: pair id, job, candidate file and requirement ids ---------------------------
def pair(pair_id="P001", *, job="staff_accountant", candidate="cvs/P001.pdf", requirements=("R1", "R2"), label=1, status=None):
    return {"pair_id": pair_id, "job_id": job, "candidate_file": candidate, "overall_label": label,
            "requirement_labels": [{"requirement_id": r, "status": status, "supporting_block_ids": []} for r in requirements]}


def test_identical_identities_are_accepted_whatever_the_requirement_order_or_requirement_labels() -> None:
    first = [pair(requirements=("R1", "R2", "R3"), status="met")]
    second = [pair(requirements=("R3", "R1", "R2"), status=None)]  # other order, no statuses filled

    report = agreement.compare_manifests(first, second)

    assert report["valid_paired_annotations"] == 1


def test_a_different_candidate_file_is_refused_without_naming_it() -> None:
    first = [pair("P001"), pair("P002", candidate="cvs/Jordan_Fictive.pdf")]
    second = [pair("P001"), pair("P002", candidate="cvs/Someone_Else.pdf")]

    with pytest.raises(ValueError, match="a different candidate file for P002") as error:
        agreement.compare_manifests(first, second)

    assert "Jordan" not in str(error.value) and "Someone" not in str(error.value)


def test_an_emptied_candidate_file_is_also_a_mismatch() -> None:
    with pytest.raises(ValueError, match="a different candidate file for P001"):
        agreement.compare_manifests([pair(candidate="cvs/P001.pdf")], [pair(candidate="")])


def test_different_requirement_ids_are_refused() -> None:
    with pytest.raises(ValueError, match="different requirement ids for P001"):
        agreement.compare_manifests([pair(requirements=("R1", "R2"))], [pair(requirements=("R1", "R3"))])
    with pytest.raises(ValueError, match="different requirement ids for P001"):
        agreement.compare_manifests([pair(requirements=("R1", "R2"))], [pair(requirements=("R1",))])


def test_a_missing_requirement_list_matches_only_another_empty_one() -> None:
    bare = {"pair_id": "P001", "job_id": "staff_accountant", "candidate_file": "cvs/P001.pdf", "overall_label": 1}

    assert agreement.compare_manifests([bare], [dict(bare, overall_label=2)])["valid_paired_annotations"] == 1
    with pytest.raises(ValueError, match="different requirement ids for P001"):
        agreement.compare_manifests([bare], [pair()])


def test_all_kinds_of_mismatch_are_reported_together() -> None:
    first = [pair("P001", job="staff_accountant"), pair("P002"), pair("P003")]
    second = [pair("P001", job="chef_de_partie"), pair("P002", candidate="cvs/X.pdf"), pair("P003", requirements=("R9",))]

    with pytest.raises(ValueError) as error:
        agreement.compare_manifests(first, second)

    message = str(error.value)
    assert "a different job for P001" in message and "a different candidate file for P002" in message
    assert "different requirement ids for P003" in message and "chef_de_partie" not in message


def test_identity_is_by_value_not_by_row_position() -> None:
    first = [pair("P001", job="staff_accountant", candidate="cvs/P001.pdf"), pair("P002", job="chef_de_partie", candidate="cvs/P002.pdf")]
    swapped = [pair("P002", job="chef_de_partie", candidate="cvs/P002.pdf"), pair("P001", job="staff_accountant", candidate="cvs/P001.pdf")]

    assert agreement.compare_manifests(first, swapped)["valid_paired_annotations"] == 2


@pytest.mark.parametrize("broken, message", [
    ({"requirement_labels": "R1"}, "malformed requirement_labels"),
    ({"requirement_labels": [{"status": "met"}]}, "without a requirement_id"),
    ({"requirement_labels": ["R1"]}, "without a requirement_id"),
    ({"requirement_labels": [{"requirement_id": "R1"}, {"requirement_id": "R1"}]}, "repeats a requirement id"),
])
def test_malformed_requirement_lists_are_refused(broken, message) -> None:
    with pytest.raises(ValueError, match=message) as error:
        agreement.compare_manifests([dict(pair(), **broken)], [pair()])

    assert "P001" in str(error.value)


@pytest.mark.parametrize("bad_id", ["Jordan Fictive", "jordan.fictive@example.com", "P" * 30, "../secret", " P9", "PJordan", "P00A", "p001", "P01", "P12", "P1234567", "Jordan"])
def test_pair_ids_that_could_hold_personal_text_are_refused_and_never_echoed(bad_id) -> None:
    with pytest.raises(ValueError, match="not in the generated format") as error:
        agreement.compare_manifests([pair(bad_id)], [pair("P001")])

    assert bad_id.strip() not in str(error.value)


@pytest.mark.parametrize("good_id", ["P001", "P030", "P999", "P1000", "P123456"])
def test_generated_pair_id_shapes_are_accepted(good_id) -> None:
    report = agreement.compare_manifests([pair(good_id)], [pair(good_id)])

    assert report["pairs_in_both"] == 1


def test_identity_errors_reach_the_user_as_one_safe_line(tmp_path, capsys) -> None:
    file_a = write(tmp_path / "a.jsonl", [pair("P001", candidate="cvs/Jordan_Fictive.pdf")])
    file_b = write(tmp_path / "b.jsonl", [pair("P001", candidate="cvs/Other_Person.pdf")])

    assert run_match.main(["agreement", "--a", file_a, "--b", file_b]) == 1

    output = capsys.readouterr()
    assert "a different candidate file for P001" in output.err and "Traceback" not in output.err
    assert "Jordan" not in output.out + output.err and "Other_Person" not in output.out + output.err


def test_command_flags_an_uninformative_kappa(tmp_path, capsys) -> None:
    file_a = write(tmp_path / "a.jsonl", rows(dict(zip(ids(5), [2] * 5))))
    file_b = write(tmp_path / "b.jsonl", rows(dict(zip(ids(5), [0, 1, 2, 3, 2]))))

    assert run_match.main(["agreement", "--a", file_a, "--b", file_b]) == 0

    output = capsys.readouterr().out
    assert "quadratic weighted kappa (overall labels): 0.0 (uninformative, see warning)" in output
    assert "WARNING: kappa is statistically uninformative" in output and "guideline target" not in output


# ---- byte-order mark (BOM) -----------------------------------------------------------------
def test_agreement_gives_the_same_report_for_files_with_and_without_a_bom(tmp_path) -> None:
    content = "\n".join(json.dumps(row) for row in rows(dict(zip(ids(4), [0, 1, 2, 3])))) + "\n"
    plain, with_bom = tmp_path / "plain.jsonl", tmp_path / "bom.jsonl"
    plain.write_bytes(content.encode("utf-8"))
    with_bom.write_bytes(b"\xef\xbb\xbf" + content.encode("utf-8"))

    first = agreement.compare_manifests(agreement.read_rows(plain), agreement.read_rows(with_bom))

    assert first["valid_paired_annotations"] == 4 and first["kappa_quadratic_weighted"] == 1.0
