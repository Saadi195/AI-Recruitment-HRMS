# AI-Recruitment-HRMS

Final Year Project: **AI-Powered Recruitment and Employee Management System**.

Two parts are built so far:

1. The **CV parsing engine** in `ai_engine/cv_parser/`. It reads a CV PDF and produces a
   validated, evidence-linked JSON profile for a human recruiter to review.
2. A supervised **resume category classifier** (`training/`, `ai_engine/screening/`). It predicts
   a professional category such as "INFORMATION-TECHNOLOGY" from resume text.

3. **CV-job matching** (`ai_engine/matching/`): compares a CV with a job's requirements using
   rules, TF-IDF and Sentence-BERT, and explains each requirement with page and block references.
   See `docs/matching_design.md`.

None of the parts makes a hiring decision or rejects candidates. Category prediction is **not** a judgement of
whether a person suits a job and must not be used as an automated hiring decision.

## Current status

| Area | Status |
|---|---|
| PDF text extraction (text blocks, page numbers, coordinates, block IDs) | Done |
| PDF safety limits (10 MB, 30 pages), encrypted/corrupted PDF handling | Done |
| OCR for scanned pages (Tesseract) | Done |
| Text cleaning, section detection, entity and skill extraction (spaCy + keyword list) | Done (basic) |
| Validated JSON profile (Pydantic) with evidence for every extracted item | Done |
| Security flags: prompt-injection, hidden/tiny text, invisible Unicode | Done (heuristic) |
| Dataset inspection, cleaning, group-aware split (70/15/15), TF-IDF + majority baseline / Logistic Regression / Linear SVM / Random Forest, metrics and graphs | Done (see `docs/ml_training_report.md`) |
| Category prediction from text or a CV PDF (`predict_resume.py`) | Done (PDFs go through the secure CV pipeline) |
| CV-job matching: rules, TF-IDF baseline, Sentence-BERT, per-requirement evidence and explanations | Done (not yet evaluated on human labels) |
| Weighted scoring and ranking, fairness audit, report documents, Laya | **Not started** |
| Django / PostgreSQL backend, Next.js frontend | **Not started** |

## Working together: read this after you pull

We both work on `main`: **pull before you start, push when you finish.**

```powershell
git pull
```

If Git says local changes would be overwritten, do not delete anything: commit or stash first.

Git holds all the code, tests, job files, fictional CVs, reports and docs. It does **not** hold the
dataset, trained models or environments (this repository is public and the resumes are real
people's). Recreate them once, on your own computer:

```powershell
pip install -r requirements.txt                       # in your .venv
# put Resume.csv at datasets\raw\Resume.csv (datasets\raw\Resume\Resume.csv also works)
python run_training_pipeline.py --dataset datasets/raw/Resume.csv   # classifier model + splits
python run_match.py fit-tfidf                         # word statistics for matching

# optional: semantic matching
py -m venv .venv-sbert
.venv-sbert\Scripts\python.exe -m pip install -r requirements.txt -r requirements-sbert.txt
.venv-sbert\Scripts\python.exe download_sbert_model.py

# optional: the 30 pairs to annotate (needs the dataset zip with the resume PDFs)
python run_match.py pilot --archive path\to\archive.zip
```

Notes: the training run also rewrites the files in `evaluation/` (same numbers, new timings), so do
not commit those changes unless the results really changed. The semantic-matching versions were
verified on Python 3.14.5; on 3.12 they have not been run.

## Setup (Windows)

You need Python 3.14, Git and Tesseract OCR.

```powershell
git clone https://github.com/Saadi195/AI-Recruitment-HRMS
cd AI-Recruitment-HRMS
py -3.14 -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
winget install --id UB-Mannheim.TesseractOCR -e
```

Notes:

- `requirements.txt` is a full `pip freeze` saved as UTF-16. pip reads it correctly. It already
  contains the spaCy English model `en_core_web_sm` (downloaded from GitHub during install).
- Tesseract is found automatically if it is on `PATH` or in `C:\Program Files\Tesseract-OCR`.
  Otherwise set the environment variable `TESSERACT_CMD` to the full path of `tesseract.exe`.
- Sentence-Transformers / PyTorch are **not** part of this environment. Semantic matching uses a
  separate one, `.venv-sbert` (see "CV-job matching" below).

Check the setup:

```powershell
python check_setup.py
python -m pytest -v
python -m pip check
```

## Running

```powershell
# Full pipeline: writes datasets/processed/cv_<fingerprint>_profile.json (ignored by Git)
python run_cv_pipeline.py path\to\cv.pdf
python run_cv_pipeline.py path\to\cv.pdf --output C:\temp\profile.json --max-pages 10

# Plain text extraction: prints counts only (safe default)
python run_extraction.py path\to\cv.pdf
# Deliberately print the raw CV text on your own screen (contains personal data)
python run_extraction.py path\to\cv.pdf --show-text

# Try it on the fictional demo CVs (no real person)
python run_cv_pipeline.py datasets\samples\synthetic_cv.pdf --output C:\temp\demo.json
python run_cv_pipeline.py datasets\samples\synthetic_cv_hidden_text.pdf --output C:\temp\demo_hidden.json
```

## Resume category classifier (training and prediction)

The training data is the Kaggle "Resume" dataset (`Resume.csv`, columns `ID`, `Resume_str`,
`Resume_html`, `Category`). It is **not** in Git; put it at `datasets/raw/Resume.csv` (or
`datasets/raw/Resume/Resume.csv`, which is found automatically). Confirm its license before
publishing anything derived from it.

```powershell
# Full run: inspect, clean, split, train 4 models, pick the best by validation macro F1,
# evaluate once on the test split, write reports and graphs
python run_training_pipeline.py --dataset datasets/raw/Resume.csv
# Fast smoke run that writes to models/smoke and evaluation/smoke instead
python run_training_pipeline.py --dataset datasets/raw/Resume.csv --quick

# Predict a category with the trained model (models/best_model.joblib)
python predict_resume.py --text "Python developer with Django and PostgreSQL experience"
python predict_resume.py --file path\to\resume.txt
python predict_resume.py --pdf path\to\cv.pdf
```

- Cleaning removes empty rows, exact duplicates and conflicting labels, and strips URLs, e-mails,
  phone numbers, labelled names and explicit demographic fields from the features. Near-duplicate
  resumes are grouped and kept in one split. TF-IDF is fitted on the training split only.
  The same cleaning function (`ai_engine/preprocessing/resume_cleaner.py`) is applied again at
  prediction time, so the model sees input that looks like what it was trained on.
- `--pdf` runs the full CV pipeline and classifies only its **trusted** `cleaned_text`, so text
  hidden in the PDF (white text, covered text, invisible scan layers) cannot change the category.
- Results are in `docs/ml_training_report.md`, `evaluation/reports/` (aggregate metrics only) and
  `evaluation/plots/`. Trained `.joblib` files are not in Git; run the training to create them.
- The model was trained on full resumes (median length about 5,900 characters). A one-line input such
  as the example above gets a low-confidence prediction; use full resume text or a CV PDF.
- Reproduced on this project's own machine: training on the same `Resume.csv` gives reports
  identical to the committed ones (test accuracy 0.712, macro F1 0.639), and the same held-out
  resumes run as PDFs through the secure CV pipeline score 0.712 / 0.639 as well.
- Only load model files created locally by this project. `joblib` files from untrusted sources
  can run arbitrary code.

## CV-job matching

```powershell
python run_match.py fit-tfidf      # word statistics from the TRAINING split only
python run_match.py match --job datasets\jobs\staff_accountant.json --cv path\to\cv.pdf
python run_match.py demo           # fictional CVs against the 10 team-written jobs

# Semantic matching needs a separate environment (one-time download, then offline)
py -3.14 -m venv .venv-sbert
.venv-sbert\Scripts\python.exe -m pip install -r requirements.txt -r requirements-sbert.txt
.venv-sbert\Scripts\python.exe download_sbert_model.py
```

Each requirement gets one of `confirmed`, `partial`, `possible` (similar text found, not verified),
`not_evidenced` (unknown) or `contradicted`. Only explicit rules can confirm or contradict.
There is **no accuracy figure yet**: the 30-pair pilot in `datasets/annotated/matching/` still has to
be labelled by people (`docs/annotation_guidelines.md`). Design, safeguards and measurements:
`docs/matching_design.md`.

## Output and privacy of the command-line tools

`run_cv_pipeline.py` prints only the output path and counts. Its default output file is named
after a fingerprint of the file contents (`cv_<12 hex digits>_profile.json`), not after the CV's
file name; if you pass `--output`, the path you chose is shown. `run_extraction.py` prints only
counts unless you pass `--show-text`. Both tools report bad files with a one-line message (no
traceback, no file name, no CV text). The JSON profile itself still records the original file
name in `source_file`, so keep it private. The demo CVs in `datasets/samples/` are entirely
fictional; regenerate them with `python datasets/samples/make_synthetic_cv.py`.

## Safety limits

| Setting | Default | Command line | Environment variable |
|---|---|---|---|
| Maximum PDF size | 10 MB | `--max-size-mb` | `CV_MAX_PDF_SIZE_MB` |
| Maximum PDF pages | 30 | `--max-pages` | `CV_MAX_PDF_PAGES` |

Oversized, over-long, password-protected, corrupted or non-PDF files are rejected with a clear
message that does not contain the file name or any CV text.

## Security flags

CV files are treated as **untrusted input**. The pipeline adds flags to `security_flags` for:
`instruction_like_content`, `ranking_manipulation_attempt`, `invisible_text_indicator`,
`abnormal_repetition`, `hidden_text_*` (confirmed hidden), `suspicious_text_*` (hard to read,
needs review) and `ocr_unavailable`.

`invisible_text_indicator` ignores a zero-width space that sits directly before whitespace or at the
end of the text (a layout leftover that half of all genuine resumes in the training dataset contain);
zero-width characters anywhere else, direction controls and hidden tag characters are still flagged.

Flags are **advisory**. They never reject a candidate and `requires_human_review` is always `True`.
They are heuristics: they can miss clever attacks and can raise false alarms.

### Hidden text is quarantined, not trusted

Each span of embedded text is checked using the PDF's painting order (what was drawn before and
after it), the opacity of shapes and text, and its colour, size and position.

| Kind | Detected examples | What happens |
|---|---|---|
| Confirmed hidden | same colour as the background (for example white on white, including over an invisible shape), invisible render mode or fully transparent text, text covered by an opaque rectangle or picture drawn **after** it, text under 4 pt | Removed from skills, sections, identity, `cleaned_text` and `evidence`. Kept in `raw_text` and `quarantined_evidence` (status `confirmed_hidden`). |
| Uncertain | faint colour (contrast under 2.5:1), 4-5 pt text, low-opacity text, text partly covered or covered by a translucent or irregular shape, background that cannot be determined | Same exclusion, marked `needs_review` for a human to decide. |
| Normal | everything else (including white text on a genuinely dark box or picture) | Trusted. |

**Searchable scans** (a full-page picture with an invisible text layer, as many scanners produce)
are handled differently: the text layer is never trusted. The visible page is read with OCR
instead, and layer text that does not appear in the OCR result (for example keywords added to the
invisible layer only) is quarantined. If OCR is unavailable, a scan-only CV fails with a clear
error; in a mixed document the digital pages are kept and the scan layer is marked `needs_review`.

Skills found only in quarantined text are listed in `unverified_skills` so a reviewer can see
them, but they are never part of `screening_features`. **Future classification and scoring must
use only `screening_features`, `identity`, `cleaned_text` and `evidence`.** `raw_text`,
`quarantined_evidence`, `unverified_skills` and `security_flags` are audit-only.

### What this does not guarantee

These are heuristics, tested against the attacks listed above. They do not make the system secure
against every possible attack. Known gaps include: text hidden with clipping paths, blend modes,
soft masks, patterned or gradient backgrounds (marked uncertain at best), text matching a busy
picture, look-alike letters and other languages in prompt-injection text, and very small OCR
layers that cannot be verified. Hidden-text checks apply to embedded text, not to OCR output.
A human reviewer remains responsible for every decision.

## Project layout

```
ai_engine/
  cv_parser/      pdf_extractor, ocr_engine, section_parser, security_checks, schemas, pipeline
  ner/            entity_extractor (spaCy + technical skill list)
  preprocessing/  text_cleaner, resume_cleaner (shared by training and prediction)
  screening/      classifier (loads the trained model and predicts a category)
  matching/       CV-job matching (rules, TF-IDF, Sentence-BERT, explanations, evaluation)
datasets/jobs/    10 team-written job requirement files
training/         inspect_dataset, prepare_dataset, train_models, evaluate_models
evaluation/       reports/ (aggregate metrics) and plots/ (graphs) from the last full training run
docs/             ml_training_report.md
models/           trained .joblib files (created by training, ignored by Git)
datasets/raw/     put source data here (everything inside is ignored by Git)
datasets/samples/ fictional demo CVs and the script that generates them (safe to track)
tests/            automated tests (python -m pytest)
```

## Data privacy

Never commit real CVs, datasets, credentials or trained model files. `.gitignore` blocks
`datasets/raw/*`, `datasets/processed/`, `datasets/splits/`, `datasets/annotated/`, all `*.csv` /
`*.xlsx` files, `uploads/`, `.env*`, `*.key`, `credentials*.json`, `*.joblib`, `*.pkl` and similar.
Generated profile JSON files contain personal data, so keep them out of Git and logs.

Only **aggregate** model comparison reports may be tracked: put them in `evaluation/reports/` and
name them `model_comparison*.csv` or `*_aggregate.csv` (one row per model or category, never one
row per candidate). Anything named `*predictions*`, `*per_candidate*`, `*candidate_level*` or
`*misclassified*` stays ignored. JSON/Markdown metrics and PNG charts are not blocked.

Never commit a real CV. Use the fictional files in `datasets/samples/` for tests and demos.

See `CLAUDE.md` and `AGENTS.md` for the development rules.
