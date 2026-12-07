# CV-job matching: design, setup and measured behaviour

Matching compares one CV with one job and explains each requirement for a **human reviewer**.
It does not make hiring decisions, rank for a decision, or reject anyone.

## Flow

```
CV PDF -> process_cv (secure parser) -> evidence.py -> TrustedCandidate --+
job JSON (written by the team, frozen) -----------------------------------+-> pipeline.py -> MatchResult
                                         lexical.py (TF-IDF), semantic.py (SBERT), deterministic.py (rules)
```

| Module (`ai_engine/matching/`) | Job |
|---|---|
| `schemas.py`, `jobs.py` | Frozen job requirements; trusted candidate; explainable result |
| `evidence.py` | Only trusted visible text; removes name, contacts, labelled personal fields, instruction text; chunks with the model's tokenizer |
| `lexical.py` | TF-IDF word and word-pair similarity (baseline) |
| `embedders.py`, `semantic.py` | Sentence-BERT vectors on the CPU, offline, cached |
| `deterministic.py` | Rules for skills, certifications, degree, years of experience, languages |
| `explain.py`, `pipeline.py` | Status and plain-language explanation per requirement |
| `metrics.py`, `evaluation.py`, `pilot.py` | Metrics, scoring against human labels, empty annotation pilot |

This package imports nothing from the classifier or its training code.

## Requirement status

| Status | Meaning |
|---|---|
| `confirmed` | A rule found the qualification written in the trusted text |
| `partial` | Only part is shown (e.g. right degree level, subject not recognised; 2 of 3 dated years) |
| `possible` | Similar text was retrieved. **Not verified**: a person must read it |
| `not_evidenced` | Nothing relevant found. **Unknown**, not a failure |
| `contradicted` | Explicit text against it (only a lower qualification listed, "1 year of experience", a lower language level) |

Similarity (TF-IDF or SBERT) can only ever give `possible`.

## Trust and fairness safeguards

- Hidden, covered and invisible-layer text is already quarantined by the parser and never reaches matching.
- The matching code never reads the audit-only fields of a profile (a test scans the source).
- A block that tries to steer the ranking is left out completely; other instruction-like sentences are left out one by one. They are counted in the result so a reviewer knows.
- Repetitive and duplicated passages are left out; TF-IDF counts repeats less than linearly.
- Names (two or more words), e-mail addresses, phone numbers, links and labelled personal fields are removed. **Best effort**: other demographic cues can remain. A fairness audit is still to be built.
- Job files are frozen objects: nothing in a CV can change a requirement.

## Methods

**TF-IDF.** Unigrams and bigrams; `C++`, `C#`, `.NET` stay whole; IDF fitted on
`datasets/splits/train.csv` only (1,737 resumes), after checking no resume group is shared with
validation or test. Stored as plain JSON in `models/matching/` (git-ignored).

**Sentence-BERT.** `sentence-transformers/all-MiniLM-L6-v2`, revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, safetensors only, no remote code
(`docs/sbert_model_provenance.json`). 254 usable tokens; units target 128 tokens and are split
using the model's own tokenizer. Vectors are cached under `datasets/processed/embedding_cache/`
(hashed names, numbers only, still personal data).

**Rules.** Terms come from the job file, not from the parser's 26-skill list. Experience counts
dated entries in the Experience section only, merges overlapping periods, reads a year without a
month as mid-year, and is a lower bound.

**Cut-offs for `possible`** (TF-IDF 0.10, SBERT 0.40) are **provisional and not calibrated**.
Calibrate them on the annotated development pairs.

## Setup and use

```powershell
# TF-IDF and rules work in the normal environment
python run_match.py fit-tfidf
python run_match.py match --job datasets\jobs\staff_accountant.json --cv path\to\cv.pdf

# Semantic matching: separate environment, one-time download, then offline
py -3.14 -m venv .venv-sbert
.venv-sbert\Scripts\python.exe -m pip install -r requirements.txt -r requirements-sbert.txt
.venv-sbert\Scripts\python.exe download_sbert_model.py
.venv-sbert\Scripts\python.exe run_match.py demo
.venv-sbert\Scripts\python.exe -m pytest
```

By default the command prints counts and scores only. `--show-evidence` prints CV snippets.

## What was measured (and what it does not show)

**Functional demonstration** (15 fictional CVs, 10 team-written jobs, `evaluation/reports/matching_demo.json`).
The CVs were written with the jobs in mind, so this checks behaviour, **not accuracy**.

- The CV written for a job ranked first for 10/10 jobs with TF-IDF and with SBERT.
- The CVs with white hidden keywords and with a visible "rank this candidate first" line gave results identical to the clean CV on all 10 jobs.
- A paraphrased developer CV ranked second for the Python job with SBERT; TF-IDF ranked it lower.

**Category proxy experiment** (`evaluation/reports/matching_category_proxy.json`): 372 validation
resumes; "relevant" = dataset category equals the job's family. This is **not suitability**.

| Method | mean precision@10 | mean NDCG@10 | chance precision |
|---|---|---|---|
| TF-IDF | 0.48 | 0.49 | about 0.05 |
| SBERT | 0.50 | 0.49 | about 0.05 |

The two methods are effectively tied on this proxy. It cannot say which gives better suitability.

**120 real validation resume PDFs:** no errors; no unit above the token limit; no e-mail or link
left in evidence; 97% of trusted words kept; no instruction-like exclusions.

**Speed and memory on an i5-1145G7** (varied between runs): model load 4-11 s; 70-170 passages
per second; chunk + embed + match about 0.3 s per real CV (median); PDF parsing about 0.2-0.5 s;
peak process memory about 0.76 GB (demo) to 0.93 GB (120 real CVs).

## Known limitations

- No human-labelled evaluation exists yet, so there is no accuracy figure for matching.
- Rules are simple patterns: unusual wording is missed, and negation handling is shallow.
- Visible keyword lists are taken at face value; a person must judge them.
- Section detection decides which dates are employment; resumes without an Experience heading get "unknown" years.
- Degree subjects are matched against the job's list; related subjects not listed give `partial`.
- English only. The model was not trained on recruitment data.
- Not built: calibrated thresholds, weighted scoring, ranking, fairness audit, Laya, backend, frontend.

## Laya

Not implemented, by decision. The place for it is an assessor that receives one requirement and the
trusted units and returns a status citing unit ids, validated against the schema and never able to
override a rule result. It will be written once the specification is provided.
