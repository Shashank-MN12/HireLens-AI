# HireLens AI: interview guide

## 60-second overview

“I built a local resume-to-job alignment prototype with an ML classifier plus an evidence layer. It extracts catalog skills from both texts, separates mandatory from preferred requirements, identifies missing evidence versus explicit negative evidence, and shows the resume snippets behind exact matches. I compared a majority baseline, Logistic Regression, Random Forest, and Linear SVM with a split grouped by occupation. The benchmark is synthetic and its labels are simulated, so I report the results as a pipeline demonstration, not as hiring accuracy.”

## Explain the phases

### 1. Dataset choice

“I researched public fit-labeled datasets, but one had no explicit license and another used mixed source terms. I avoided redistributing or training on them without clear reuse terms. I made a seeded synthetic benchmark from an inspectable skill catalog instead. That gave me reproducible experiments without exposing real applicant data, but the labels are simulated and the benchmark cannot validate real hiring decisions.”

### 2. EDA

"I measured row counts, class balance, occupation-group balance, document lengths, and required/preferred skill coverage, then checked Spearman correlations. Simulated label order correlates 0.892 with skill coverage because overlap defines the labels; it also correlates 0.813 with resume length, which may expose a template shortcut. Neither relationship is evidence about real applicants."

### 3. Preprocessing and features

“I normalize whitespace, match skill aliases at token boundaries, and keep the text excerpt for every match. My model combines TF-IDF unigrams/bigrams with skill coverage, mandatory/preferred coverage, word overlap, and text length. The TF-IDF vocabulary and numeric scaler are fit on the training fold only.”

### 4. Validation and model selection

“I hold entire occupation groups apart in train, validation, and test. The validation groups select the classifier; the final test groups are used for reporting. Linear SVM was selected on validation macro-F1 and achieved 0.810 on the test groups, while the majority baseline achieved 0.167. Logistic Regression scored 0.827 on this same test split, but I do not switch based on the test set. The model’s training/test gap and role-specific scores are also reported, since a single accuracy figure would hide generalization problems.”

### 5. Error review

“I reviewed ten actual errors on the held-out synthetic pairs. Many were confusions between Unsuitable and Partially Suitable. The benchmark’s intermediate labels are close to the class boundary, and same-domain vocabulary can create false positives. I recommend adding harder same-domain examples and obtaining human judgments for borderline pairs, then measuring false-positive rates on fresh grouped data.”

### 6. Prediction and UI

“At inference, the SVM produces decision scores; I apply a softmax only to make a confidence proxy, not a probability of success. A separate rule layer gives evidence-based skills, experience, and education checks. The score is a transparent display scale that blends the ML signal with requirement coverage and applies a cap only to an explicit mandatory denial or explicit below-requirement experience/degree. The Streamlit screen accepts text or a PDF.”

## Likely follow-up questions

### Why use both rules and machine learning?

The classifier captures learned lexical patterns across paired text, while the rule layer gives verifiable evidence and catches requirements that a class label cannot explain. Keeping them separate makes it possible to inspect both signals and avoid pretending that a keyword alone establishes a candidate's ability.

### Why not use embeddings or a paid language model?

The assignment calls for reproducibility and no paid API. TF-IDF and scikit-learn keep the system local and easy to audit. A semantic model could be compared later, but it would need an appropriate license, deployment cost analysis, and a grouped evaluation that tests whether semantic gains hold beyond this synthetic benchmark.

### Why does the Random Forest perform worse?

In the current run, its training macro-F1 is 0.975 and its held-out macro-F1 is 0.779. It likely fits the narrow templates and feature interactions in the training catalog more tightly than it transfers to held-out roles. The experiment is small, so this is evidence of overfitting in this run, not a universal statement about forests.

### What would make the work credible for real hiring?

A suitably licensed, consented, representative set of resume/job pairs with an explicit human annotation rubric, multiple independent raters, agreement analysis, candidate/job grouped splits, subgroup fairness analysis, and external validation. The current synthetic scores should not be used for automated screening.

### What are the limits of the confidence value?

For the current selected Linear SVM it is the largest value after softmax of the decision scores. Calibration and real-world outcome validity are not established. It is used only to flag close model outputs, never as a job-success probability.

## Reproduction questions

Be prepared to run the commands in README.md and explain these generated artifacts:

- reports/generated/eda_findings.md and eda_overview.png
- reports/generated/model_comparison.csv and model_metrics.json
- reports/generated/group_metrics.csv and test_predictions.csv
- reports/generated/error_analysis.md and error_analysis.csv
- models/hirelens_model.joblib

If any metric changes after a code/data change, regenerate the reports and update the README with the new run rather than retaining old values.
