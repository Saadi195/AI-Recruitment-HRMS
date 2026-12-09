"""``--manifest``: score or view labels kept in a separate file, so the blank manifest is never overwritten."""

import json

import pytest

import run_match
from ai_engine.matching import pilot
from ai_engine.matching.evaluation import PairLabel, RequirementLabel


@pytest.fixture
def cli(monkeypatch, tmp_path, scorer):
    monkeypatch.setattr(run_match, "load_lexical", lambda *a, **k: scorer)
    monkeypatch.setattr(run_match, "RESULT_DIR", tmp_path / "results")
    monkeypatch.setattr(run_match, "DEFAULT_CACHE_DIR", tmp_path / "cache")
    return lambda *args: run_match.main(list(args))


def blank_pair(jobs) -> PairLabel:
    requirements = [RequirementLabel(requirement_id=item.requirement_id) for item in jobs["staff_accountant"].requirements]
    return PairLabel(pair_id="P001", job_id="staff_accountant", candidate_file="cvs/P001.pdf", requirement_labels=requirements)


@pytest.fixture
def pilot_folder(tmp_path, demo_cvs, jobs):
    """A tiny hand-made pilot: one fictional CV, the BLANK manifest, and the private sampling file."""
    (tmp_path / "cvs").mkdir()
    demo_cvs.build("accountant", tmp_path / "cvs" / "P001.pdf")
    (tmp_path / pilot.MANIFEST).write_text(blank_pair(jobs).model_dump_json() + "\n", encoding="utf-8")
    (tmp_path / pilot.SAMPLING).write_text(json.dumps({"pair_id": "P001", "split": "dev"}) + "\n", encoding="utf-8")
    return tmp_path


def test_evaluate_scores_a_separate_adjudicated_manifest_and_leaves_the_blank_one_alone(cli, pilot_folder, jobs, capsys) -> None:
    adjudicated = pilot_folder / "pilot_manifest_adjudicated.jsonl"
    labelled = blank_pair(jobs).model_copy(update={"overall_label": 3, "annotator_id": "ADJ"})
    adjudicated.write_text(labelled.model_dump_json() + "\n", encoding="utf-8")
    blank_before = (pilot_folder / pilot.MANIFEST).read_bytes()
    report_path = pilot_folder / "dev_report.json"

    code = cli("evaluate", "--pilot", str(pilot_folder), "--manifest", str(adjudicated), "--semantic", "none", "--report", str(report_path))
    output = capsys.readouterr().out

    assert code == 0 and "1 of 1 pairs have a human label" in output
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["dev"]["pairs_evaluated"] == 1 and "test" not in report  # held-out pairs are not scored by default
    assert (pilot_folder / pilot.MANIFEST).read_bytes() == blank_before and adjudicated.read_text(encoding="utf-8").count("\n") == 1


def test_evaluate_without_the_option_still_reads_the_pilot_manifest(cli, pilot_folder, jobs, capsys) -> None:
    adjudicated = pilot_folder / "pilot_manifest_adjudicated.jsonl"
    adjudicated.write_text(blank_pair(jobs).model_copy(update={"overall_label": 3}).model_dump_json() + "\n", encoding="utf-8")

    code = cli("evaluate", "--pilot", str(pilot_folder), "--report", str(pilot_folder / "never_written.json"))

    assert code == 0 and "0 of 1 pairs have a human label" in capsys.readouterr().out  # the blank manifest, not the other file
    assert not (pilot_folder / "never_written.json").exists()


def test_annotate_view_works_from_an_annotators_own_copy_without_the_blank_manifest(cli, pilot_folder, jobs, capsys) -> None:
    copy = pilot_folder / "pilot_manifest_annotator1.jsonl"
    filled = blank_pair(jobs).model_copy(update={"overall_label": 3, "annotator_id": "ZZ", "notes": "my private note"})
    copy.write_text(filled.model_dump_json() + "\n", encoding="utf-8")
    (pilot_folder / pilot.MANIFEST).unlink()  # only the annotator's file exists

    code = cli("annotate-view", "P001", "--pilot", str(pilot_folder), "--manifest", str(copy))
    output = capsys.readouterr()

    assert code == 0 and "P001 |" in output.out and "CV blocks" in output.out
    assert "my private note" not in output.out and "ZZ" not in output.out  # it shows the pair, never the labels in the file
    for hidden in ("proxy_category", "selection_reason", "same_category_proxy", "lexical_look_alike"):
        assert hidden not in output.out, hidden  # no sampling information is shown


def test_annotate_view_without_the_option_uses_the_pilot_manifest(cli, pilot_folder, capsys) -> None:
    assert cli("annotate-view", "P001", "--pilot", str(pilot_folder)) == 0

    assert "P001 |" in capsys.readouterr().out
