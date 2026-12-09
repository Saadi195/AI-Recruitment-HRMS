"""Metrics, the evaluation harness, the annotation pilot and the command line."""

import json
import shutil
import subprocess

import pandas as pd
import pytest

import run_match
from ai_engine.matching import metrics, pilot
from ai_engine.matching.evaluation import PairLabel, RequirementLabel, evaluate, load_labels
from ai_engine.matching.lexical import TfidfScorer, fit_tfidf
from ai_engine.matching.pipeline import candidate_from_profile, match_candidate

from conftest import AS_OF, ROOT, TRAINING_CORPUS, make_profile


# ---- metrics (values checked by hand) ------------------------------------------------
def test_precision_recall_ndcg() -> None:
    ranked = [3, 0, 2, 1]

    assert metrics.precision_at_k(ranked, 2) == 0.5
    assert metrics.recall_at_k(ranked, 1) == 0.5
    assert metrics.ndcg_at_k([3, 2, 1, 0], 4) == pytest.approx(1.0)
    assert metrics.ndcg_at_k([0, 3], 2) == pytest.approx((7 / 1.5849625) / 7)
    assert metrics.recall_at_k([0, 1], 2) is None and metrics.ndcg_at_k([0, 0], 2) is None and metrics.precision_at_k([], 3) is None


def test_evidence_metrics() -> None:
    assert metrics.evidence_hit_at_k(["a", "b", "c"], ["c"]) == 1.0
    assert metrics.evidence_precision_at_k(["a", "b", "c"], ["a", "c"]) == pytest.approx(2 / 3)
    assert metrics.reciprocal_rank(["a", "b"], ["b"]) == 0.5
    assert metrics.evidence_hit_at_k(["a"], []) is None


def test_status_f1_and_false_confirmation() -> None:
    annotated = ["met", "not_evidenced", "not_evidenced", "contradicted"]
    system = ["confirmed", "confirmed", "possible", "contradicted"]

    assert metrics.false_confirmation_rate(annotated, system) == pytest.approx(1 / 3)
    assert metrics.status_macro_f1(annotated, system) == pytest.approx((2 / 3 + 2 / 3 + 1) / 3)
    assert metrics.false_confirmation_rate(["met"], ["confirmed"]) is None


def test_latency_and_memory_probes() -> None:
    assert metrics.time_call(lambda: sum(range(1000)), 3) >= 0
    current, peak = metrics.process_memory_mb()
    assert 0 < current <= peak * 1.01


# ---- evaluation harness ---------------------------------------------------------------
@pytest.fixture
def two_results(jobs, scorer):
    job = jobs["staff_accountant"]
    strong = make_profile(["Prepared financial statements, reconciliations, accounts payable and month-end closing."])
    weak = make_profile(["Cooked dinner for guests."])
    return job, {
        "P1": match_candidate(job, candidate_from_profile(strong), lexical=scorer, as_of=AS_OF),
        "P2": match_candidate(job, candidate_from_profile(weak), lexical=scorer, as_of=AS_OF),
    }


def test_unlabelled_pairs_produce_no_metrics(two_results) -> None:
    job, results = two_results
    labels = [PairLabel(pair_id=p, job_id=job.job_id) for p in results]

    report = evaluate(labels, results, "team_annotation")

    assert report["pairs_with_a_label"] == 0 and "no metrics" in report["note"]
    assert not any(key in report for key in ("tfidf", "status_macro_f1"))


def test_labelled_pairs_are_scored(two_results) -> None:
    job, results = two_results
    labels = [
        PairLabel(pair_id="P1", job_id=job.job_id, overall_label=3,
                  requirement_labels=[RequirementLabel(requirement_id="R2", status="met", supporting_block_ids=["p1-b0"])]),
        PairLabel(pair_id="P2", job_id=job.job_id, overall_label=0,
                  requirement_labels=[RequirementLabel(requirement_id="R2", status="not_evidenced")]),
    ]

    report = evaluate(labels, results, "synthetic")

    assert report["label_source"] == "synthetic" and report["pairs_evaluated"] == 2
    assert report["tfidf"]["precision@1"] == 1.0 and report["tfidf"]["evidence_hit@3"] == 1.0
    assert report["false_confirmation_rate"] == 0.0
    assert "semantic" not in report  # that method was not run


# ---- annotation pilot ------------------------------------------------------------------
def fake_split(prefix, families):
    rows = [
        {"source_id": f"{prefix}{i}", "group_id": f"{prefix}g{i}", "label": family, "text": TRAINING_CORPUS[i % len(TRAINING_CORPUS)]}
        for i, family in enumerate(families * 4)
    ]
    return pd.DataFrame(rows)


@pytest.fixture
def selected(jobs):
    families = sorted({job.job_family for job in jobs.values()})
    splits = {"validation": fake_split("v", families), "test": fake_split("t", families)}
    scorer = TfidfScorer(fit_tfidf(TRAINING_CORPUS, min_df=1))
    return pilot.select_pairs(list(jobs.values()), splits, scorer), pilot.select_pairs(list(jobs.values()), splits, scorer)


def test_pilot_has_30_pairs_with_separate_dev_and_test_groups(selected) -> None:
    pairs, again = selected

    assert pairs == again and len(pairs) == 30 and len({p["pair_id"] for p in pairs}) == 30
    dev = {p["group_id"] for p in pairs if p["split"] == "dev"}
    test = {p["group_id"] for p in pairs if p["split"] == "test"}
    assert dev.isdisjoint(test) and len(dev) == 15 and len(test) == 15
    assert all(p["source_id"].startswith("v" if p["split"] == "dev" else "t") for p in pairs)
    job_sides = {p["job_id"]: p["split"] for p in pairs}
    assert all(job_sides[p["job_id"]] == p["split"] for p in pairs)


def test_pilot_manifest_is_empty_and_hides_the_category(selected, jobs, tmp_path) -> None:
    pairs, _ = selected

    pilot.write_pilot(list(jobs.values()), pairs, tmp_path)

    text = (tmp_path / pilot.MANIFEST).read_text(encoding="utf-8")
    labels = load_labels(tmp_path / pilot.MANIFEST)
    assert len(labels) == 30
    assert all(l.overall_label is None and l.annotator_id is None for l in labels)
    assert all(r.status is None and r.supporting_block_ids == [] for l in labels for r in l.requirement_labels)
    assert not any(word in text for word in ("proxy_category", "selection_reason", "ACCOUNTANT", "split"))


def test_pilot_never_overwrites_human_work(selected, jobs, tmp_path) -> None:
    pairs, _ = selected
    pilot.write_pilot(list(jobs.values()), pairs, tmp_path)
    manifest = tmp_path / pilot.MANIFEST
    rows = manifest.read_text(encoding="utf-8").splitlines()
    rows[0] = json.dumps(json.loads(rows[0]) | {"overall_label": 2})
    manifest.write_text("\n".join(rows), encoding="utf-8")

    with pytest.raises(FileExistsError):
        pilot.write_pilot(list(jobs.values()), pairs, tmp_path)


@pytest.mark.skipif(shutil.which("git") is None, reason="git is not available")
@pytest.mark.parametrize("path, ignored", [
    ("datasets/annotated/matching/pilot_manifest.jsonl", True),
    ("datasets/annotated/matching/cvs/P001.pdf", True),
    ("datasets/processed/matching/result.json", True),
    ("datasets/processed/embedding_cache/ab/x.npy", True),
    ("models/matching/tfidf_idf.json", True),
    ("models/sbert/all-MiniLM-L6-v2/config.json", True),
    (".venv-sbert/pyvenv.cfg", True),
    ("datasets/jobs/staff_accountant.json", False),
    ("datasets/samples/matching/accountant.pdf", False),
    ("ai_engine/matching/pipeline.py", False),
])
def test_private_matching_files_are_ignored_by_git(path, ignored) -> None:
    result = subprocess.run(["git", "check-ignore", "-q", path], cwd=ROOT, capture_output=True)

    assert (result.returncode == 0) is ignored, path


# ---- command line ----------------------------------------------------------------------
@pytest.fixture
def cli(monkeypatch, tmp_path, scorer):
    monkeypatch.setattr(run_match, "load_lexical", lambda *a, **k: scorer)
    monkeypatch.setattr(run_match, "RESULT_DIR", tmp_path / "results")
    monkeypatch.setattr(run_match, "DEFAULT_CACHE_DIR", tmp_path / "cache")  # tests never write into the repository
    return lambda *args: run_match.main(list(args))


def test_match_prints_no_cv_text_or_file_name_by_default(cli, demo_cvs, tmp_path, capsys) -> None:
    pdf = demo_cvs.build("accountant", tmp_path / "Jordan_Fictive_CV.pdf")

    code = cli("match", "--job", str(ROOT / "datasets/jobs/staff_accountant.json"), "--cv", str(pdf), "--semantic", "hashing")
    output = capsys.readouterr()

    assert code == 0 and "confirmed" in output.out and "No candidate is rejected" in output.out
    for private in ("Jordan", "Fictive", "reconciliations", "ledger", "Placeholder Traders", "example.com"):
        assert private not in output.out + output.err, private


def test_evidence_is_shown_only_on_request(cli, demo_cvs, tmp_path, capsys) -> None:
    pdf = demo_cvs.build("accountant", tmp_path / "cv.pdf")

    cli("match", "--job", str(ROOT / "datasets/jobs/staff_accountant.json"), "--cv", str(pdf), "--semantic", "none", "--show-evidence")
    output = capsys.readouterr()

    assert "reconciliations" in output.out and "WARNING" in output.err


def test_bad_cv_gives_one_line_without_the_file_name(cli, tmp_path, capsys) -> None:
    bad = tmp_path / "Jordan_Fictive_CV.pdf"
    bad.write_bytes(b"%PDF-1.7 broken")

    code = cli("match", "--job", str(ROOT / "datasets/jobs/staff_accountant.json"), "--cv", str(bad), "--semantic", "none")
    output = capsys.readouterr()

    assert code == 1 and "could not be processed" in output.err
    assert "Jordan" not in output.out + output.err and "Traceback" not in output.err


def test_missing_job_file_and_invalid_job_file_are_reported_safely(cli, tmp_path, capsys) -> None:
    assert cli("match", "--job", str(tmp_path / "secret_name.json"), "--cv", "x.pdf") == 1
    broken = tmp_path / "broken.json"
    broken.write_text("{}", encoding="utf-8")
    assert cli("match", "--job", str(broken), "--cv", "x.pdf") == 1

    errors = capsys.readouterr().err
    assert "secret_name" not in errors and "Traceback" not in errors and errors.count("matching failed") == 2


def test_evaluate_with_nothing_annotated_reports_no_metrics(cli, selected, jobs, tmp_path, capsys) -> None:
    pairs, _ = selected
    pilot.write_pilot(list(jobs.values()), pairs, tmp_path)

    assert cli("evaluate", "--pilot", str(tmp_path), "--report", str(tmp_path / "report.json")) == 0

    assert "0 of 30" in capsys.readouterr().out and not (tmp_path / "report.json").exists()


def test_annotator_view_shows_blocks_and_requirements_but_no_system_scores(cli, demo_cvs, jobs, tmp_path, capsys) -> None:
    (tmp_path / "cvs").mkdir()
    demo_cvs.build("accountant", tmp_path / "cvs" / "P001.pdf")
    label = PairLabel(pair_id="P001", job_id="staff_accountant", candidate_file="cvs/P001.pdf")
    (tmp_path / pilot.MANIFEST).write_text(label.model_dump_json() + "\n", encoding="utf-8")

    assert cli("annotate-view", "P001", "--pilot", str(tmp_path)) == 0
    output = capsys.readouterr()

    assert "[p1-b" in output.out and "R1 [required]" in output.out and "WARNING" in output.err
    for system_output in ("confirmed", "not_evidenced", "possible", "contradicted", "similarity", "score"):
        assert system_output not in output.out, system_output


# ---- byte-order mark (BOM): files saved by some Windows editors start with it -----------------------
def test_load_labels_reads_manifests_with_and_without_a_bom(tmp_path) -> None:
    label = PairLabel(pair_id="P001", job_id="staff_accountant", candidate_file="cvs/P001.pdf", overall_label=2)
    text = label.model_dump_json() + "\n"
    plain, with_bom = tmp_path / "plain.jsonl", tmp_path / "bom.jsonl"
    plain.write_bytes(text.encode("utf-8"))
    with_bom.write_bytes(b"\xef\xbb\xbf" + text.encode("utf-8"))

    assert load_labels(plain) == load_labels(with_bom) == [label]


def test_pilot_refuses_to_overwrite_labelled_work_even_when_the_file_has_a_bom(selected, jobs, tmp_path) -> None:
    pairs, _ = selected
    pilot.write_pilot(list(jobs.values()), pairs, tmp_path)
    manifest = tmp_path / pilot.MANIFEST
    rows = manifest.read_text(encoding="utf-8").splitlines()
    rows[0] = json.dumps(json.loads(rows[0]) | {"overall_label": 2})
    manifest.write_bytes(b"\xef\xbb\xbf" + "\n".join(rows).encode("utf-8"))
    before = manifest.read_bytes()

    with pytest.raises(FileExistsError, match="human labels"):
        pilot.write_pilot(list(jobs.values()), pairs, tmp_path)

    assert manifest.read_bytes() == before


def test_evaluate_accepts_a_manifest_and_a_sampling_file_saved_with_a_bom(cli, selected, jobs, tmp_path, capsys) -> None:
    pairs, _ = selected
    pilot.write_pilot(list(jobs.values()), pairs, tmp_path)
    for name in (pilot.MANIFEST, pilot.SAMPLING):
        path = tmp_path / name
        path.write_bytes(b"\xef\xbb\xbf" + path.read_bytes())

    assert cli("evaluate", "--pilot", str(tmp_path), "--report", str(tmp_path / "report.json")) == 0

    assert "0 of 30" in capsys.readouterr().out
