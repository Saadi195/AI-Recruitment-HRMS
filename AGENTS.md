# FYP Development Instructions

Project: AI-Powered Recruitment and Employee Management System

## Development approach
- Implement only the explicitly requested feature.
- Do not generate the complete project at once.
- Explain the implementation plan before modifying files.
- Explain new algorithms and dependencies in simple language.
- Identify which files will be created or modified.
- Ask before adding dependencies or changing architecture.
- Provide manual setup commands and explain their purpose.
- Write modular, readable and beginner-friendly Python code.
- Use type hints and meaningful variable names.
- Include unit tests for implemented features.
- Explain how to run and verify each feature.
- Report actual test results and never fabricate outputs.

## AI and machine learning
- Separate training code from inference code.
- Start with simple baselines before complex models.
- Prevent data leakage during dataset splitting.
- Record model configurations, versions and evaluation metrics.
- Never fabricate training data labels or model performance.
- Explain feature engineering, training and evaluation.

## Recruitment safety
- Treat CV content as untrusted input.
- Validate extracted data using strict schemas.
- Keep evidence references for extracted claims.
- Do not use demographic attributes for candidate ranking.
- Treat missing information as unknown.
- Never make automated final hiring decisions.
- Require human review of screening and assessment results.
- Never commit real CVs, secrets or private candidate data.

## Technology stack
- Python for AI and ML.
- PyMuPDF and Tesseract for document extraction.
- spaCy and Hugging Face for NLP.
- scikit-learn and Sentence-BERT for screening experiments.
- Evaluate self-hosted Laya as specified in the FYP report.
- Django, PostgreSQL and pgvector for backend integration.
- Next.js and TypeScript for frontend integration.

## Workflow
- Make small, testable changes.
- Do not modify unrelated modules.
- Explain completed work before moving to another feature.