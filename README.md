# AI-Recruitment-HRMS

This repository includes a supervised machine-learning pipeline that classifies a resume into a professional category. It does not decide whether a person is suitable for a job and must not be used as an automated hiring decision.

## Train and evaluate on Windows PowerShell

```powershell
cd C:\Users\SYS\FYP\AI-Recruitment-HRMS
.\.venv\Scripts\Activate.ps1
python run_training_pipeline.py --dataset datasets/raw/Resume.csv
```

The runner detects the installed dataset at `datasets/raw/Resume/Resume.csv` when the shorter requested path is absent. It inspects and cleans the data, creates reproducible group-aware splits, fits TF-IDF on training data only, compares a majority baseline with three classifiers, selects by validation macro F1, evaluates once on the held-out test split, and creates reports and graphs.

For a separate smoke test that does not overwrite final artifacts:

```powershell
python run_training_pipeline.py --dataset datasets/raw/Resume.csv --quick
```

Run all automated tests:

```powershell
python -m pytest -q
```

Classify plain text after final training:

```powershell
python predict_resume.py --text "Python developer with Django and PostgreSQL experience"
python predict_resume.py --file .\path\resume.txt
python predict_resume.py --pdf .\path\digital-resume.pdf
```

Only load model files created locally by this project. Python `joblib` files are unsafe when obtained from untrusted sources. Do not commit or upload CV data to external services.
