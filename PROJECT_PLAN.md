# HireLens AI: project checklist and implementation plan

## Assignment checklist

- [x] Source a suitable dataset and document provenance, license, labels, assumptions, quality checks, and bias.
- [x] Explore the data with at least five measured findings and visualizations.
- [x] Preprocess resume and job text, including empty, inconsistent, malformed, and unfamiliar inputs.
- [x] Engineer interpretable text, skill, requirement, experience, and qualification features without leakage.
- [x] Establish a baseline and compare Logistic Regression, Random Forest, and Linear SVM.
- [x] Evaluate with precision, recall, F1, confusion matrix, and grouped generalization checks.
- [x] Inspect at least five actual model errors or challenging examples and propose measurable next steps.
- [x] Build a hybrid `predict(resume, job_description)` interface with evidence, uncertainty, and explanations.
- [x] Provide a Streamlit interface for text input and PDF upload.
- [x] Add reproducible data preparation/training instructions, saved model artifacts, and a complete beginner-friendly README.
- [x] Document critical-thinking answers, limitations, AI/tool use, and responsible-use boundaries.
- [x] Run relevant tests and verify actual experiment outputs.

## Current repository inspection

The repository initially contained only `CampusPe_AI_ML_Assignment.pdf` and `HireLens AI - Project Instructions.txt`; no source code, data, or tests were present. The assignment asks for reproducibility, independent evaluation, unseen-input behavior, model comparisons, error analysis, and a functional but simple UI.

## Dataset decision

Research found O*NET 31.0 downloadable occupational information under CC BY 4.0, a resume/job-pair corpus with no explicit license, and a separate corpus marked `other` whose source terms differ. Because no resume/job corpus had unambiguous reusable terms and the environment cannot directly retrieve external files, the training benchmark will be authored and generated locally from an explicit, small role/skill catalog. No O*NET rows or private candidate data are copied into it. O*NET is a documented research reference, not a claimed training-data source. Every generated target is a simulated label from documented matching scenarios, not human recruiter judgment or hiring ground truth.

Public resume/job pair datasets were also researched. One has no explicit license, and another states `other` while inheriting distinct source terms; neither will be redistributed or silently treated as licensed training data. This is why the first benchmark is synthetic and license-transparent.

## Phased implementation

### Phase 1 — project plan and reproducible scaffold (complete)

Created this checklist, established project folders and dependency declarations, and defined clear source-data and generated-artifact boundaries. Verified the scaffold locally.

### Phase 2 — dataset preparation and exploratory analysis (complete)

Created a deterministic synthetic pair generator, data card, quality checks, and EDA report with nine computed findings and an eight-panel chart, including correlation and possible-template-shortcut checks. Recorded the random seed and the fact that targets are simulated.

### Phase 3 — preprocessing, feature engineering, and model comparison (complete)

Implemented normalized text, skill aliases/relationships, requirement priority, evidence versus absence, and numeric/TF-IDF features. Compared a majority baseline and the three required classifiers with disjoint occupation-group train/validation/test sets. Saved metrics, confusion matrices, per-role results, and the selected fitted pipeline.

### Phase 4 — error analysis and robustness (complete)

Exported and inspected ten actual held-out synthetic-label errors, ran malformed/unseen-skill and missing-evidence checks, and documented failure modes. Model selection used validation data only.

### Phase 5 — prediction API and Streamlit UI (complete)

Implemented `predict(resume, job_description)` with JSON-safe output, transparent explanations, confidence warnings, evidence-aware skill matching, and Streamlit text/PDF inputs.

### Phase 6 — documentation and final reproducibility review (complete)

Wrote setup/training/UI instructions, dataset and bias documentation, model/evaluation interpretation, six critical-thinking responses, limitations, and AI-use disclosure. The user confirmed the app loaded a one-page PDF and displayed its prediction in Streamlit. PDF upload behavior is supported by the user's observed app session, rather than claimed as a separately automated browser test.

## Project completion rule

Mark checklist items complete only when the corresponding artifact exists and its relevant checks have actually run. Metrics must be generated from the saved experiment outputs, not estimated or invented.

## Manual submission step

- [ ] Create a GitHub repository, initialize this folder as a Git repository, and push the reviewed source and generated artifacts. No Git repository or remote is currently configured in this workspace.
