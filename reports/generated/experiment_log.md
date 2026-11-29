# Experiment log

- Random seed: 2026
- Dataset: 576 generated pairs; labels are simulated and not human ground truth.
- Split sizes: 324 training, 108 validation, 144 test.
- Role groups: 9 train, 3 validation, 4 test; no overlap.
- Feature setup: TF-IDF word unigrams/bigrams (maximum 8,000 terms, minimum document frequency 2), plus eight scaled pair-level features.
- Selection rule: highest validation macro-F1 among Logistic Regression, Random Forest, and Linear SVM; test results did not select the winner.
- Selected model: Linear SVM (validation macro-F1 0.879).
- Runtime: Python 3.10.0, Pandas 2.3.3, NumPy 2.2.6, scikit-learn 1.7.2, SciPy 1.15.3.

## Held-out test comparison

| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 |
|---|---:|---:|---:|---:|---:|
| Logistic Regression | 0.826 | 0.826 | 0.830 | 0.826 | 0.827 |
| Linear SVM | 0.812 | 0.812 | 0.809 | 0.812 | 0.810 |
| Random Forest | 0.778 | 0.778 | 0.782 | 0.778 | 0.779 |
| Majority baseline | 0.333 | 0.333 | 0.111 | 0.333 | 0.167 |

## Final test confusion matrix

Rows are actual classes; columns are predicted classes. Class order: Unsuitable, Partially Suitable, Suitable.

~~~text
[[36, 11, 1], [13, 33, 2], [0, 0, 48]]
~~~

The highest test macro-F1 was Logistic Regression (0.827). The saved model remains the validation-selected Linear SVM, avoiding test-set model selection.

All scores measure agreement with generated simulator targets only. They do not estimate recruiter agreement or employment outcomes.
