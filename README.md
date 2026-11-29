# HireLens AI

An explainable resume-to-job suitability prototype for the CampusPe AI/ML internship assignment.

> **Important boundary:** the model is trained on a project-generated benchmark with simulated labels. It does not predict recruiter agreement, hiring outcomes, or a person's job performance. Do not use it to make employment decisions.

## What the application does

Provide resume text or upload a text-based PDF, paste a job description, and receive:

- a 0–100 alignment score and three-level suitability category
- matched skills with resume excerpts
- missing mandatory and preferred requirements
- the distinction between an unmentioned requirement and an explicit denial
- experience and qualification evidence
- related skills, unrecognized terms, model feature signals, confidence information, and reliability warnings
- a JSON-serializable result from predict(resume, job_description)

The score is a prototype comparison scale, not a probability. It combines 55% expected score from the ML class distribution and 45% explicit requirement coverage. An explicit shortfall against a mandatory requirement caps the score at 69. A score of 70+ is Suitable, 40–69 is Partially Suitable, and below 40 is Unsuitable. These cutoffs are initial product choices, not validated hiring thresholds.

## Redacted app output examples

These screenshots show illustrative outputs from example resume/job inputs. Personal resume text, the uploaded file name, education affiliation, and experience/qualification details have been cropped or redacted. The displayed scores are individual examples, not held-out test metrics or evidence of hiring performance.

### Prediction summary

![Redacted prediction summary](screenshots/prediction-summary.png)

### Skill evidence

![Redacted skill evidence](screenshots/skill-evidence.png)

### Alternate prediction

![Redacted alternate prediction](screenshots/alternate-prediction.png)

## Quick start

Python 3.10 or later is recommended.

### One-click start on Windows

Double-click Run_HireLens.bat in this project folder. On the first run it installs the dependencies into a project-local folder, then opens the app in your browser at http://localhost:8501. Keep the terminal window open while using HireLens AI. The first setup needs an internet connection to download the packages.

~~~bash
python -m venv .venv
# Windows PowerShell:
.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python scripts/prepare_data.py
python scripts/train_model.py
python scripts/analyze_errors.py
python -m streamlit run app.py --global.developmentMode false --server.address 127.0.0.1 --server.port 8501
~~~

To run checks:

~~~bash
python -m unittest discover -s tests -v
# If pytest is installed:
pytest -q
~~~

The app runs locally and makes no paid API calls. The generated benchmark, reports, and trained model are small and are kept in the repository for review; only unused raw source downloads are ignored by Git.

## Reproducing the experiment

1. python scripts/prepare_data.py writes data/processed/synthetic_pairs.csv, an EDA report, and a PNG chart.
2. python scripts/train_model.py uses a fixed seed and separate occupation groups for train, validation, and test. The model is selected using validation macro-F1. The test set is used once for the final comparison.
3. python scripts/analyze_errors.py saves held-out mistakes and a case-by-case report.
4. models/hirelens_model.joblib contains the selected fitted pipeline and its metadata.

Default split: 9 occupation groups for training, 3 for validation, and 4 for final test. No occupation group crosses a split. The text vocabulary and numeric scalers are fitted inside each training pipeline, avoiding vectorization leakage.

## Experiment results from this repository run

This is the measured result from 576 generated examples: 324 train, 108 validation, and 144 held-out test pairs. Linear SVM was selected on validation macro-F1. All four reported metrics are on the held-out synthetic test data:

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Majority baseline | 0.333 | 0.333 | 0.111 | 0.333 | 0.167 |
| Logistic Regression | 0.826 | 0.826 | 0.830 | 0.826 | 0.827 |
| Random Forest | 0.778 | 0.778 | 0.782 | 0.778 | 0.779 |
| Linear SVM | 0.812 | 0.812 | 0.809 | 0.812 | 0.810 |

For the selected Linear SVM, the confusion matrix is (rows = actual class, columns = predicted class; order: Unsuitable, Partially Suitable, Suitable):

~~~text
[[36, 11,  1],
 [13, 33,  2],
 [ 0,  0, 48]]
~~~

It distinguishes the top class well in this run, while confusing many low and middle examples. The training macro-F1 was 0.882 versus held-out test macro-F1 of 0.810 for the selected SVM, a generalization gap of about 0.072. This is a small synthetic experiment and does not establish real-world performance. Per-role results and the generated five-plus-case error review are in reports/generated/.

The Random Forest showed higher training macro-F1 (0.975) than its held-out score (0.779), consistent with overfitting on this small templated benchmark. Logistic Regression reached 0.827 test macro-F1, slightly above the SVM in this single test split, despite the SVM's higher grouped validation macro-F1. The held-out set is intentionally not used to change model selection. All detailed metrics and runtime versions are recorded in reports/generated/model_metrics.json and experiment_log.md.

## EDA findings

The generated EDA report computes nine findings from the saved dataset: unique pairs, class counts, role-group balance, total skill coverage by label, document lengths, mandatory-skill coverage, preferred-skill coverage, and two Spearman rank-correlation checks. The eight-panel chart also checks class coverage distributions, correlations, and the resume-length pattern.

Interpret these as checks of the simulator. For example, class balance is imposed by construction and higher skill overlap is used to create the “Suitable” targets. The label–resume-length correlation may reveal a template shortcut. These are not empirical patterns about real applicants.

## Data and label provenance

See DATA_CARD.md for source research, licensing, label generation, quality checks, assumptions, and bias. In short:

- The data generator creates short fictional resume/job pairs from a small role and skill catalog.
- Every target is a simulated skill-overlap scenario; there is no human recruiter ground truth.
- A role-group holdout is used to test transfer to occupations not seen during training.
- O*NET 31.0 was reviewed as a CC BY 4.0 occupational reference, but its data are not copied into the benchmark.
- Two public labeled pair datasets were reviewed and excluded because their licenses/source terms were unclear for reuse.

## Implementation map

- src/catalog.py: role/skill vocabulary, aliases, and related-skill relationships.
- src/data_generation.py: seeded synthetic pair generator and label logic.
- src/preprocessing.py: text cleanup, boundary-aware matching, evidence snippets, requirement priority.
- src/features.py: coverage, word overlap, and document length features.
- src/modeling.py: train-fitted TF-IDF plus scaled engineered features.
- src/training.py: baseline, Logistic Regression, Random Forest, Linear SVM, grouped validation/test, saved artifacts.
- src/predictor.py: hybrid score, evidence, confidence warning, explanations, input validation.
- app.py: Streamlit UI with text input and PDF upload.
- scripts/prepare_data.py, scripts/train_model.py, scripts/analyze_errors.py: reproducible workflow.
- tests/test_core.py: preprocessing, prediction, malformed input, missing evidence, unseen terms, and reproducibility checks.

## Design choices and safety

- **Evidence-aware skills:** skill names are matched at token boundaries and aliases normalize common variants such as JS and sklearn. Supporting resume excerpts are returned.
- **Requirement priority:** sentences marked “required” or “must have” are separated from “preferred” and “nice to have.”
- **Missing versus mismatch:** a skill not found is marked not documented; an explicit denial such as “no experience with Python” is marked confirmed mismatch.
- **Related versus exact:** related skills are shown separately and never silently satisfy a mandatory requirement.
- **Unseen terms and roles:** terms in explicit required/preferred lists that are outside the catalog are reported as unverifiable. New job titles still pass through the text model, with a role coverage warning.
- **Confidence:** the current Linear SVM score is a softmax of decision scores and is not a calibrated probability. It is only a model confidence proxy, never a probability of job success.
- **Explanations:** the output includes observed requirements, resume evidence, experience/qualification status, and top positive model features.
- **Data leakage:** TF-IDF and scaling are fit on training pairs only. Candidate/job pairs derived from an occupation stay together by grouping on occupation.
- **Robustness:** empty/non-string/oversized inputs are rejected. The PDF interface checks file size, page count, encryption, and empty text. Scanned PDFs need OCR outside this project and are not processed.
- **Privacy:** inference is local; resume text is not sent to an external API or persisted by the application.

## Limitations and next steps

1. **No human fit labels.** The strongest improvement would be a consented, de-identified, human-reviewed benchmark with clear license and annotation guidelines. Report inter-rater agreement and evaluate by candidate and job groups.
2. **Narrow skill extraction.** The hand-built catalog misses many domain-specific and emerging skills. Expand it from licensed taxonomies and add human-reviewed alias tests; measure extraction precision/recall on an annotated sample.
3. **Resume evidence is shallow.** Explicit keywords do not establish proficiency, recency, or truthful claims. Add section-aware, negation-aware extraction and evaluate against structured expert annotations before using the score for decisions.

## Critical-thinking prompts

**How would you verify a claimed 98% accuracy?** Check label provenance, class prevalence, duplicates, candidate/job overlap, and the split strategy. Compare against a majority baseline; report per-class precision/recall/F1, confusion matrix, calibration, group-held-out performance, and confidence intervals. This project demonstrates the baseline and group split, but its synthetic labels cannot validate real hiring accuracy.

**How would you find root causes of errors?** Review false positives and false negatives by actual/predicted class, skill coverage, missing mandatory requirements, role group, and text extraction quality. reports/generated/error_analysis.md contains ten actual held-out synthetic errors with measurable follow-up proposals.

**How would you improve without more labeled data?** Fix label leakage, improve requirement parsing and alias coverage, use group-aware validation, tune thresholds on validation only, add controlled paraphrase and hard-negative robustness checks, and calibrate only when the validation data supports it. Human review is needed to check whether such changes improve relevance rather than just simulator performance.

**How are unseen skills, roles, and profiles handled?** The model still accepts their text; known exact/alias skills are reported with evidence, unknown requirements are surfaced as unverifiable, and out-of-catalog roles receive a warning. No retraining is needed for a single prediction, though coverage is limited.

**How would you monitor after deployment?** Log privacy-safe aggregate extraction coverage, unknown-term rates, score distributions, user overrides, group-level outcomes where lawful, and drift. Periodically audit a consented human-labeled sample, compare calibration/error rates to launch baselines, and stop automated use if performance degrades.

**What are the three most significant limitations, and how would you address them?** First, the benchmark has simulated rather than human fit labels; replace it with a consented, licensed, multi-rater dataset and measure annotator agreement. Second, the hand-built skill catalog is narrow; expand it from licensed taxonomies and measure extraction precision/recall on reviewed examples. Third, keyword evidence does not establish skill proficiency or recency; add section-aware evidence extraction and validate it against structured human judgments before any employment use.

## AI-use disclosure

AI assistance was used to plan and implement parts of this prototype and to explain design choices. No paid APIs or external LLM responses are used at inference or training time. Results are generated by the checked local scripts; the synthetic origin and limitations are disclosed above.
