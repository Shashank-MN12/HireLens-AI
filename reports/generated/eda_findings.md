# Exploratory data analysis

> These statistics describe generated examples, not a real hiring population.

1. The generated benchmark contains 576 rows with 576 unique pair IDs.
2. Class counts are Unsuitable: 192, Partially Suitable: 192, Suitable: 192; the simulator is balanced by construction.
3. The sample covers 16 role groups; each role contributes 36 to 36 examples.
4. Median required-skill coverage is 0.14 for Unsuitable, 0.33 for Partially Suitable, and 1.00 for Suitable.
5. Median resume/job lengths are 45/31 words; synthetic text is deliberately much shorter than many real documents.
6. Median mandatory-skill coverage by class is Unsuitable: 0.20, Partially Suitable: 0.33, Suitable: 1.00.
7. Median preferred-skill coverage by class is Unsuitable: 0.00, Partially Suitable: 0.50, Suitable: 1.00.
8. Spearman rank correlation between simulated label order and total skill coverage is 0.892; this is expected because the generator uses overlap to define labels, so it is not independent evidence of hiring validity.
9. Spearman rank correlation between simulated label order and resume length is 0.813, while job length correlation is 0.004; the resume-length association is a possible template shortcut, and 0 exact resume/job text pairs are duplicated.

## Interpretation and cautions

The class distribution and skill-coverage separation are expected because the simulator intentionally creates balanced fit scenarios based on visible skills. They are not evidence that real hiring labels can be predicted at the same level. Grouped evaluation holds out entire role families to test transfer across this catalog. Synthetic resumes use a narrow, templated writing style, so performance should not be generalized to authentic resumes without human-labeled validation.
