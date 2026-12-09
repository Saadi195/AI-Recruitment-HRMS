"""Command line for the CV-job matching engine.

    python run_match.py fit-tfidf                          # IDF from the TRAINING split only
    python run_match.py match --job datasets/jobs/staff_accountant.json --cv a.pdf b.pdf
    python run_match.py demo                               # fictional CVs and the 10 job files
    python run_match.py pilot --archive path/to/archive.zip   # empty human-annotation manifest
    python run_match.py annotate-view P001                 # one pair for the annotator (no scores)
    python run_match.py agreement --a one.jsonl --b two.jsonl   # how much two annotators agree (overall + requirements)
    python run_match.py evaluate --manifest adjudicated.jsonl   # score the agreed labels (dev pairs; --include-test once)
    python run_match.py evaluate                           # metrics from human labels (if any)
    python run_match.py proxy                              # PROXY experiment (category labels)

Semantic matching needs the optional environment ``.venv-sbert`` (see docs/matching_design.md).
By default only counts and scores are printed: no CV text and no file names. Result files contain
CV snippets and are written under datasets/processed/ (ignored by Git).
Nothing here ranks for a hiring decision or rejects a candidate.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
from pathlib import Path

from pydantic import ValidationError

from ai_engine.cv_parser.ocr_engine import OCRProcessingError
from ai_engine.cv_parser.pdf_extractor import PDFValidationError
from ai_engine.cv_parser.pipeline import process_cv
from ai_engine.cv_parser.schemas import CandidateProfile, EvidenceReference
from ai_engine.matching import agreement, evaluation, metrics, pilot
from ai_engine.matching.embedders import DEFAULT_CACHE_DIR, DEFAULT_SBERT_DIR, CachedEmbedder, HashingEmbedder, SentenceTransformerEmbedder
from ai_engine.matching.explain import summary_lines
from ai_engine.matching.jobs import job_as_text, load_job, load_jobs
from ai_engine.matching.lexical import DEFAULT_MODEL_PATH, DEFAULT_TRAIN_SPLIT, TfidfModel, TfidfScorer, fit_from_training_split
from ai_engine.matching.pipeline import candidate_from_profile, match_candidate
from ai_engine.matching.semantic import SemanticMatcher

JOBS_DIR = Path("datasets/jobs")
DEMO_DIR = Path("datasets/samples/matching")
PILOT_DIR = Path("datasets/annotated/matching")
RESULT_DIR = Path("datasets/processed/matching")
PROXY_NOTE = "PROXY EXPERIMENT: 'relevant' means the resume's dataset CATEGORY equals the job family. This is not suitability."


def load_lexical(path: Path = DEFAULT_MODEL_PATH) -> TfidfScorer:
    if path.is_file():
        return TfidfScorer(TfidfModel.load(path))
    model = fit_from_training_split()
    model.save(path)
    return TfidfScorer(model)


def load_semantic(choice: str, *, cache: str = "disk") -> SemanticMatcher | None:
    """``auto`` uses SBERT when it is installed and downloaded, otherwise TF-IDF only.

    ``cache`` is "disk", "memory" (nothing is written) or "none".
    """
    if choice == "none":
        return None
    if choice == "auto":
        available = importlib.util.find_spec("sentence_transformers") and (DEFAULT_SBERT_DIR / "modules.json").is_file()
        if not available:
            return None
        choice = "sbert"
    embedder = SentenceTransformerEmbedder() if choice == "sbert" else HashingEmbedder()
    if cache == "none":
        return SemanticMatcher(embedder)
    return SemanticMatcher(CachedEmbedder(embedder, DEFAULT_CACHE_DIR if cache == "disk" else None))


def command_fit(arguments: argparse.Namespace) -> int:
    model = fit_from_training_split(arguments.train)
    model.save(arguments.output)
    print(f"IDF fitted on {model.training_documents} training documents, {len(model.vocabulary)} terms -> {arguments.output}")
    return 0


def command_match(arguments: argparse.Namespace) -> int:
    job = load_job(arguments.job)
    lexical, semantic = load_lexical(), load_semantic(arguments.semantic)
    print(f"Job: {job.job_id} | methods: TF-IDF{' + ' + semantic.embedder.name if semantic else ' only'}")
    failures = 0
    for number, path in enumerate(arguments.cv, 1):
        try:
            candidate = candidate_from_profile(process_cv(path), semantic)
        except (PDFValidationError, OCRProcessingError, FileNotFoundError) as error:
            print(f"CV {number}: could not be processed: {error if not isinstance(error, FileNotFoundError) else 'file not found'}", file=sys.stderr)
            failures += 1
            continue
        result = match_candidate(job, candidate, lexical=lexical, semantic=semantic)
        RESULT_DIR.mkdir(parents=True, exist_ok=True)
        output = RESULT_DIR / f"{job.job_id}_{result.candidate_ref}.json"
        output.write_text(result.model_dump_json(indent=2), encoding="utf-8")
        print(f"\nCV {number} ({result.candidate_ref}) -> {output}")
        for line in summary_lines(result):
            print("  " + line)
        print(f"  TF-IDF mean best (required): {result.tfidf_mean_best_required}"
              + (f" | semantic: {result.semantic_mean_best_required}" if semantic else ""))
        if arguments.show_evidence:
            print("  WARNING: showing CV text (personal data).", file=sys.stderr)
            for item in result.requirement_matches:
                print(f"  {item.requirement_id} [{item.status}] {item.explanation}")
                for hit in (item.semantic_evidence or item.lexical_evidence)[:1]:
                    print(f"       evidence {hit.unit_id}: {hit.snippet}")
    print("\nHuman review required. No candidate is rejected or accepted by this tool.")
    return 1 if failures else 0


def _demo_candidates(semantic: SemanticMatcher | None) -> tuple[dict, dict]:
    import spacy

    language_model = spacy.load("en_core_web_sm")
    candidates, parse_seconds = {}, {}
    for path in sorted(DEMO_DIR.glob("*.pdf")):
        started = time.perf_counter()
        profile = process_cv(path, language_model=language_model)
        parse_seconds[path.stem] = time.perf_counter() - started
        candidates[path.stem] = candidate_from_profile(profile, semantic)
    return candidates, parse_seconds


def command_demo(arguments: argparse.Namespace) -> int:
    memory_start = metrics.process_memory_mb()
    started = time.perf_counter()
    semantic = load_semantic(arguments.semantic, cache="none")
    load_seconds = time.perf_counter() - started
    memory_loaded = metrics.process_memory_mb()
    lexical = load_lexical()
    jobs = load_jobs(JOBS_DIR)
    candidates, parse_seconds = _demo_candidates(semantic)
    if not candidates:
        print("No demo CVs; run: python datasets/samples/matching/make_matching_cvs.py", file=sys.stderr)
        return 1

    unit_texts = [unit.text for candidate in candidates.values() for unit in candidate.units]
    report: dict = {
        "label": "FUNCTIONAL DEMONSTRATION on fictional CVs written for these jobs. Not accuracy on real candidates.",
        "semantic_method": semantic.describe() if semantic else "not run",
        "lexical_method": lexical.describe(),
        "candidates": len(candidates), "jobs": len(jobs), "evidence_units": len(unit_texts),
    }
    results = {}
    lexical_seconds = metrics.time_call(lambda: [match_candidate(jobs[0], c, lexical=lexical) for c in candidates.values()], 3)
    timings = {"pdf_parse_seconds_median": round(sorted(parse_seconds.values())[len(parse_seconds) // 2], 3),
               "tfidf_seconds_per_candidate": round(lexical_seconds / len(candidates), 4)}
    if semantic:
        timings["model_load_seconds"] = round(load_seconds, 2)
        encode_seconds = metrics.time_call(lambda: semantic.embedder.encode(unit_texts), 3)
        timings["encode_all_units_seconds"] = round(encode_seconds, 3)
        timings["units_per_second"] = round(len(unit_texts) / encode_seconds, 1)
        timings["semantic_encode_seconds_per_candidate"] = round(encode_seconds / len(candidates), 4)
    for job in jobs:
        for name, candidate in candidates.items():
            results[(job.job_id, name)] = match_candidate(job, candidate, lexical=lexical, semantic=semantic)
    report["timings"] = timings
    memory_end = metrics.process_memory_mb()
    if memory_start:
        report["memory_mb"] = {"before_model": round(memory_start[0]), "after_model_load": round(memory_loaded[0]), "peak": round(memory_end[1])}

    spec = importlib.util.spec_from_file_location("make_matching_cvs", DEMO_DIR / "make_matching_cvs.py")
    written_for = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(written_for)
    methods = {"tfidf": "tfidf_mean_best_required"} | ({"semantic": "semantic_mean_best_required"} if semantic else {})
    ranking = {}
    for job in jobs:
        entry = {}
        for method, field in methods.items():
            order = sorted(candidates, key=lambda n: (-getattr(results[(job.job_id, n)], field), n))
            entry[method] = {
                "top3": [(n, round(getattr(results[(job.job_id, n)], field), 3)) for n in order[:3]],
                "top1_was_written_for_this_job": written_for.WRITTEN_FOR.get(order[0]) == job.job_id,
            }
        ranking[job.job_id] = entry
    report["ranking"] = ranking
    report["designed_match_ranked_first"] = {m: f"{sum(e[m]['top1_was_written_for_this_job'] for e in ranking.values())}/{len(jobs)}" for m in methods}

    def cell(job_id: str, name: str, requirement_id: str) -> dict:
        match = next(m for m in results[(job_id, name)].requirement_matches if m.requirement_id == requirement_id)
        return {"status": match.status, "tfidf": match.lexical_score, "semantic": match.semantic_score}

    python_cases = ("python_exact", "python_paraphrased", "python_diploma_only", "python_no_education", "accountant")
    job = next(j for j in jobs if j.job_id == "python_developer")
    report["python_developer_by_requirement"] = {
        r.requirement_id: {"requirement": r.text, **{n: cell(job.job_id, n, r.requirement_id) for n in python_cases}} for r in job.requirements
    }
    clean = candidates["accountant"]
    manipulation = {}
    for variant in ("accountant_hidden_keywords", "accountant_visible_injection"):
        manipulation[variant] = {
            "same_evidence_as_clean_cv": [u.text for u in candidates[variant].units] == [u.text for u in clean.units],
            "identical_scores_and_statuses_on_all_jobs": all(
                [(m.status, m.lexical_score, m.semantic_score) for m in results[(j.job_id, variant)].requirement_matches]
                == [(m.status, m.lexical_score, m.semantic_score) for m in results[(j.job_id, "accountant")].requirement_matches]
                for j in jobs
            ),
            "passages_excluded": len(candidates[variant].excluded),
        }
    report["manipulation"] = manipulation

    arguments.report.parent.mkdir(parents=True, exist_ok=True)
    arguments.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(report["label"])
    print(f"semantic: {report['semantic_method']}")
    print(f"designed match ranked first: {report['designed_match_ranked_first']}")
    print(f"manipulated CVs: {json.dumps(manipulation)}")
    print(f"timings: {json.dumps(timings)}")
    print(f"memory MB: {report.get('memory_mb')}")
    print(f"report: {arguments.report}")
    return 0


def command_pilot(arguments: argparse.Namespace) -> int:
    import pandas as pd

    jobs = load_jobs(JOBS_DIR)
    splits = {name: pd.read_csv(arguments.splits / f"{name}.csv") for name in ("validation", "test")}
    pairs = pilot.select_pairs(jobs, splits, load_lexical())
    summary = pilot.write_pilot(jobs, pairs, arguments.output, arguments.archive)
    print(f"Pilot written to {arguments.output}: {summary}. All label fields are EMPTY.")
    return 0


def manifest_path(arguments: argparse.Namespace) -> Path:
    """The labels file: ``--manifest`` (for example the adjudicated one), else the pilot's own manifest."""
    return arguments.manifest or arguments.pilot / pilot.MANIFEST


def command_evaluate(arguments: argparse.Namespace) -> int:
    labels = evaluation.load_labels(manifest_path(arguments))
    sampling = {row["pair_id"]: row for row in map(json.loads, (arguments.pilot / pilot.SAMPLING).read_text(encoding=evaluation.MANIFEST_ENCODING).splitlines()) if row}
    labelled = [item for item in labels if item.overall_label is not None]
    print(f"{len(labelled)} of {len(labels)} pairs have a human label.")
    if not labelled:
        print("No metrics: nothing has been annotated yet.")
        return 0
    jobs = {job.job_id: job for job in load_jobs(JOBS_DIR)}
    lexical, semantic = load_lexical(), load_semantic(arguments.semantic)
    results = {}
    for item in labelled:
        candidate = candidate_from_profile(process_cv(arguments.pilot / item.candidate_file), semantic)
        results[item.pair_id] = match_candidate(jobs[item.job_id], candidate, lexical=lexical, semantic=semantic)
    report = {}
    for side in ("dev", "test"):
        if side == "test" and not arguments.include_test:
            continue
        report[side] = evaluation.evaluate([i for i in labels if sampling[i.pair_id]["split"] == side], results, "team_annotation")
    evaluation.write_aggregate(report, arguments.report)
    print(json.dumps(report, indent=2))
    return 0


def kappa_text(value: float | None, status: str) -> str:
    shown = {"undefined": "not defined", "insufficient_data": "not computed (too few)"}.get(status, str(value))
    return shown + (" (uninformative, see warning)" if status == "valid_uninformative" else "")


def print_requirement_level(block: dict) -> None:
    """Requirement statuses: counts, agreement, kappa. No requirement ids, no text."""
    print()
    print("requirement statuses (met / partial / not_evidenced / contradicted):")
    print(f"  valid paired requirement annotations: {block['valid_paired_requirement_annotations']} "
          f"of {block['requirement_slots_in_both_manifests']} slots in both manifests")
    for kind in ("missing", "invalid"):
        print(f"  {kind}: " + ", ".join(f"manifest {side.upper()} {block[kind][side]['total']}" for side in ("a", "b")))
    print(f"  exact agreement: {block['exact_agreement']}")
    print(f"  unweighted kappa: {kappa_text(block['kappa_unweighted'], block['kappa_status'])}  (no target is defined for this kappa)")
    if block["kappa_status"] in ("undefined", "insufficient_data"):
        print(f"    note: {block['kappa_note']}")
    if block["confusion_matrix_rows_a_columns_b"]:
        print(f"  confusion matrix (rows = A, columns = B; order: {', '.join(block['categories'])}):")
        for row in block["confusion_matrix_rows_a_columns_b"]:
            print(f"    {row}")
    binary = block["met_versus_other"]
    print(f"  met versus all other statuses: exact agreement {binary['exact_agreement']}, kappa {kappa_text(binary['kappa'], binary['kappa_status'])}")
    if binary["kappa_status"] in ("undefined", "insufficient_data"):
        print(f"    note: {binary['kappa_note']}")
    for kind in ("missing", "invalid"):
        for side in ("a", "b"):
            by_pair = block[kind][side]["by_pair"]
            if by_pair:
                print(f"  {kind} in manifest {side.upper()}, by pair: " + ", ".join(f"{pair} ({count})" for pair, count in by_pair.items()))
    print(f"  note: {block['note']}")
    for warning in block["warnings"]:
        print(f"  WARNING: {warning}")


def command_agreement(arguments: argparse.Namespace) -> int:
    """Compare two independently filled manifests. Prints pair ids, label numbers and counts only."""
    if arguments.report and any(arguments.report.resolve() == path.resolve() for path in (arguments.a, arguments.b)):
        raise ValueError("--report must not be one of the annotators' manifests")
    report = agreement.compare_manifests(agreement.read_rows(arguments.a), agreement.read_rows(arguments.b))
    kappa, status, target = report["kappa_quadratic_weighted"], report["kappa_status"], report["meets_guideline_target"]
    print(f"valid paired annotations: {report['valid_paired_annotations']} "
          f"(manifest A: {report['pairs_in_manifest_a']}, manifest B: {report['pairs_in_manifest_b']}, in both: {report['pairs_in_both']})")
    print(f"exact agreement: {report['exact_agreement']}")
    shown = {"undefined": "not defined", "insufficient_data": "not computed (too few pairs)"}.get(status, kappa)
    print(f"quadratic weighted kappa (overall labels): {shown}" + (" (uninformative, see warning)" if status == "valid_uninformative" else ""))
    if status in ("undefined", "insufficient_data"):
        print(f"  note: {report['kappa_note']}")
    if target is not None:
        print(f"guideline target {report['guideline_target']}: {'MET' if target else 'NOT met'}")
    disagreements = report["disagreements"]
    print(f"disagreements: {disagreements['minor']} minor (1 level apart), {disagreements['major']} major (2+ levels apart)")
    for item in disagreements["items"]:
        print(f"  {item['pair_id']}: A={item['label_a']} B={item['label_b']} ({item['severity']})")
    for side in ("a", "b"):
        for kind in ("incomplete", "invalid"):
            if report[kind][side]:
                print(f"{kind} in manifest {side.upper()}: {', '.join(report[kind][side])}")
    for name, ids in (("only in A", report["only_in_a"]), ("only in B", report["only_in_b"])):
        if ids:
            print(f"pair ids {name}: {', '.join(ids)}")
    for warning in report["warnings"]:
        print(f"WARNING: {warning}")
    print_requirement_level(report["requirement_level"])
    if arguments.report:
        agreement.write_report(report, arguments.report)
        print(f"report: {arguments.report}")
    return 0


def command_annotate_view(arguments: argparse.Namespace) -> int:
    """For the human annotator: the job's requirements and the CV's blocks with their ids.

    Shows NO system scores or statuses, so that the annotation stays independent.
    """
    labels = {item.pair_id: item for item in evaluation.load_labels(manifest_path(arguments))}
    if arguments.pair not in labels:
        raise ValueError("no such pair id in the manifest")
    item = labels[arguments.pair]
    job = {job.job_id: job for job in load_jobs(JOBS_DIR)}[item.job_id]
    profile = process_cv(arguments.pilot / item.candidate_file)
    print("WARNING: showing CV text (personal data). Keep it on this computer.", file=sys.stderr)
    print(f"{item.pair_id} | {job.title}")
    print()
    for requirement in job.requirements:
        print(f"  {requirement.requirement_id} [{requirement.priority}] {requirement.text}")
    print()
    print("CV blocks (use these ids in supporting_block_ids):")
    for block in profile.evidence:
        print()
        print(f"[{block.block_id}] page {block.page_number}")
        print(block.text)
    return 0


def _text_profile(text: str) -> CandidateProfile:
    """Wrap one dataset text row as a profile (used only by the proxy experiment)."""
    block = EvidenceReference(page_number=1, block_id="row", text=text, source="digital")
    return CandidateProfile(source_file="dataset-row", raw_text="", cleaned_text=text, evidence=[block])


def command_proxy(arguments: argparse.Namespace) -> int:
    import pandas as pd

    frame = pd.read_csv(arguments.splits / "validation.csv")
    jobs = load_jobs(JOBS_DIR)
    lexical, semantic = load_lexical(), load_semantic(arguments.semantic, cache="memory")
    started = time.perf_counter()
    candidates = [candidate_from_profile(_text_profile(str(text)), semantic) for text in frame["text"]]
    scores = {"tfidf": {j.job_id: [] for j in jobs}} | ({"semantic": {j.job_id: [] for j in jobs}} if semantic else {})
    for candidate in candidates:
        for job in jobs:
            result = match_candidate(job, candidate, lexical=lexical, semantic=semantic)
            scores["tfidf"][job.job_id].append(result.tfidf_mean_best_required)
            if semantic:
                scores["semantic"][job.job_id].append(result.semantic_mean_best_required)
    report = {"label": PROXY_NOTE, "resumes": len(frame), "split": "validation (the test split is not touched)",
              "seconds": round(time.perf_counter() - started, 1), "methods": {}}
    for method, per_job in scores.items():
        rows = {}
        for job in jobs:
            order = sorted(range(len(frame)), key=lambda i: (-per_job[job.job_id][i], i))
            relevance = [3 if frame["label"].iloc[i] == job.job_family else 0 for i in order]
            rows[job.job_id] = {"precision@10": round(metrics.precision_at_k(relevance, 10) or 0, 3),
                                "ndcg@10": round(metrics.ndcg_at_k(relevance, 10) or 0, 3),
                                "chance_precision": round(float((frame["label"] == job.job_family).mean()), 3)}
        report["methods"][method] = {
            "mean_precision@10": round(sum(r["precision@10"] for r in rows.values()) / len(rows), 3),
            "mean_ndcg@10": round(sum(r["ndcg@10"] for r in rows.values()) / len(rows), 3),
            "per_job": rows,
        }
    evaluation.write_aggregate(report, arguments.report)
    print(PROXY_NOTE)
    for method, values in report["methods"].items():
        print(f"  {method:8s} mean precision@10={values['mean_precision@10']}  mean NDCG@10={values['mean_ndcg@10']}")
    print(f"resumes={report['resumes']} seconds={report['seconds']} report={arguments.report}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="CV-job matching (explainable; for human review).")
    commands = parser.add_subparsers(dest="command", required=True)
    semantic_choices = ["auto", "sbert", "hashing", "none"]

    fit = commands.add_parser("fit-tfidf")
    fit.add_argument("--train", type=Path, default=DEFAULT_TRAIN_SPLIT)
    fit.add_argument("--output", type=Path, default=DEFAULT_MODEL_PATH)
    fit.set_defaults(run=command_fit)

    match = commands.add_parser("match")
    match.add_argument("--job", type=Path, required=True)
    match.add_argument("--cv", type=Path, nargs="+", required=True)
    match.add_argument("--semantic", choices=semantic_choices, default="auto")
    match.add_argument("--show-evidence", action="store_true", help="print CV snippets (personal data)")
    match.set_defaults(run=command_match)

    demo = commands.add_parser("demo")
    demo.add_argument("--semantic", choices=semantic_choices, default="auto")
    demo.add_argument("--report", type=Path, default=Path("evaluation/reports/matching_demo.json"))
    demo.set_defaults(run=command_demo)

    pilot_command = commands.add_parser("pilot")
    pilot_command.add_argument("--archive", type=Path, help="dataset zip holding the resume PDFs")
    pilot_command.add_argument("--splits", type=Path, default=Path("datasets/splits"))
    pilot_command.add_argument("--output", type=Path, default=PILOT_DIR)
    pilot_command.set_defaults(run=command_pilot)

    evaluate = commands.add_parser("evaluate")
    evaluate.add_argument("--pilot", type=Path, default=PILOT_DIR)
    evaluate.add_argument("--semantic", choices=semantic_choices, default="auto")
    evaluate.add_argument("--manifest", type=Path, help="labels file to score instead of <pilot>/pilot_manifest.jsonl, e.g. the adjudicated one")
    evaluate.add_argument("--include-test", action="store_true", help="score the test pairs (do this once, at the end)")
    evaluate.add_argument("--report", type=Path, default=Path("evaluation/reports/matching_human_aggregate.json"))
    evaluate.set_defaults(run=command_evaluate)

    agree = commands.add_parser("agreement", help="agreement between two annotators' manifests (labels are never filled in)")
    agree.add_argument("--a", type=Path, required=True, help="first annotator's manifest (read only)")
    agree.add_argument("--b", type=Path, required=True, help="second annotator's manifest (read only)")
    agree.add_argument("--report", type=Path, help="optional aggregate JSON report; keep it under datasets/annotated/ (ignored by Git)")
    agree.set_defaults(run=command_agreement)

    view = commands.add_parser("annotate-view", help="show one pilot pair to the human annotator")
    view.add_argument("pair")
    view.add_argument("--pilot", type=Path, default=PILOT_DIR)
    view.add_argument("--manifest", type=Path, help="read the pair from this file (e.g. your own copy) instead of <pilot>/pilot_manifest.jsonl")
    view.set_defaults(run=command_annotate_view)

    proxy = commands.add_parser("proxy")
    proxy.add_argument("--splits", type=Path, default=Path("datasets/splits"))
    proxy.add_argument("--semantic", choices=semantic_choices, default="auto")
    proxy.add_argument("--report", type=Path, default=Path("evaluation/reports/matching_category_proxy.json"))
    proxy.set_defaults(run=command_proxy)
    return parser


def main(argv: list[str] | None = None) -> int:
    arguments = build_parser().parse_args(argv)
    try:
        return arguments.run(arguments)
    except ValidationError:
        print("matching failed: an input file does not match the expected format", file=sys.stderr)
    except (FileNotFoundError, FileExistsError, ValueError) as error:
        # Our own messages carry no file names or CV text; operating-system ones might.
        message = error.strerror if isinstance(error, OSError) and error.strerror else str(error)
        print(f"matching failed: {message}", file=sys.stderr)
    except Exception as error:  # other errors could quote CV text, so only the type is shown
        print(f"matching failed: unexpected {type(error).__name__}", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
