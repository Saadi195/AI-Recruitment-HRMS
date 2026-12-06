# Resume Category Classification — ML Training Report

## Scope

This supervised model predicts a professional resume category. It does not measure candidate–job suitability, hiring success, or fairness. It does not make hiring decisions. Job–CV semantic matching is a separate future task.

## Dataset

The verified local CSV contains `ID`, `Resume_str`, `Resume_html`, and `Category`. The pipeline uses `Resume_str` and `Category`; HTML and IDs are not classifier features. Aggregate properties and the final measured row counts are stored in `evaluation/reports/dataset_inspection.json` and `preprocessing_report.json`.

The local dataset does not include a license file or license metadata. Its license and permitted use must be confirmed from the original download source before publication, redistribution, or production use.

## Preprocessing and leakage control

Text is Unicode-normalized, HTML and whitespace are normalized, and URLs, email addresses, phone numbers, names in explicitly labeled `Name:` fields, and explicit demographic fields are removed from classification features. Technical terms including C++, C#, .NET, Node.js, SQL, qualifications, dates, and experience remain. Missing records, exact duplicates, and identical resumes with conflicting labels are excluded. Near-identical resumes are grouped, and groups are kept in one split.

The split seed is 42 with target proportions 70% train, 15% validation, and 15% test. TF-IDF is fitted only on the training split. Model selection uses validation macro F1; the test split is used only after selection.

## Features and models

The feature extractor is `TfidfVectorizer` with word unigrams and bigrams, at most 20,000 features, sublinear term frequency, lowercase normalization, and a token pattern designed to preserve technical terms. Models are a majority-class dummy baseline, class-weighted Logistic Regression, class-weighted LinearSVC, and a class-weighted 200-tree Random Forest. LinearSVC output is reported as a decision score, never as a probability.

Actual parameters, dependency versions, dataset SHA-256 fingerprint, class labels, validation metrics, selected model, and held-out test metrics are generated under `evaluation/reports`. Graphs are generated under `evaluation/plots`.

## Verified final results

The final run inspected 2,484 rows across 24 categories. Cleaning removed one empty resume and two exact duplicate rows. No conflicting-label duplicate group was found. Six near-duplicate pairs were grouped for split control, leaving 2,481 rows. The group-aware split contains 1,737 training, 372 validation, and 372 test rows, with all 24 categories and zero group overlap in each pair of splits.

| Model | Validation accuracy | Validation macro precision | Validation macro recall | Validation macro F1 |
|---|---:|---:|---:|---:|
| Random Forest | 0.7366 | 0.7374 | 0.6933 | 0.6829 |
| Linear SVM | 0.7124 | 0.7382 | 0.6783 | 0.6706 |
| Logistic Regression | 0.6371 | 0.6054 | 0.6006 | 0.5812 |
| Majority baseline | 0.0484 | 0.0020 | 0.0417 | 0.0038 |

Random Forest was selected because it had the highest validation macro F1. On the untouched test split it achieved 0.7124 accuracy, 0.6927 macro precision, 0.6561 macro recall, 0.6392 macro F1, and 0.6850 weighted F1. These values measure category classification on this dataset, not recruitment screening performance.

## Reproduction

```powershell
cd C:\Users\SYS\FYP\AI-Recruitment-HRMS
.\.venv\Scripts\Activate.ps1
python -m pytest -q
python run_training_pipeline.py --dataset datasets/raw/Resume.csv
python predict_resume.py --text "Python developer with Django and PostgreSQL experience"
```

## Limitations

- Category labels describe broad occupations and are not evidence of job suitability.
- Dataset provenance, license, label quality, representativeness, and demographic fairness require external verification.
- Regex-based privacy cleaning is conservative and cannot guarantee removal of every name or sensitive attribute.
- Near-duplicate detection uses a high similarity threshold and can miss paraphrased copies.
- Accuracy on this dataset must not be described as recruitment screening accuracy.
- Human review is required for every downstream recruitment use.
