# Dataset card: HireLens synthetic resume/job pairs

## Purpose and provenance

This dataset is generated locally by src/data_generation.py from the transparent role/skill catalog in src/catalog.py. It is an educational, controllable benchmark for checking the end-to-end pipeline. It does not contain real resumes, real job postings, personal information, or scraped records.

The catalog is authored for this project. O*NET 31.0 was reviewed as an occupational-information source and is available under CC BY 4.0, but no O*NET records are copied into the benchmark. A public resume/posting corpus marked with no clear reuse license and another marked other with inherited source terms were excluded from the training data.

## License

Generated rows are original project examples. No third-party source dataset is redistributed. O*NET is not a training-data source for this project; if later incorporated, it must be attributed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/) and changes must be described. The O*NET 31.0 license is at [onetcenter.org/license_db.html](https://www.onetcenter.org/license_db.html).

## Labels and ground truth

label_id is 0 (Unsuitable), 1 (Partially Suitable), or 2 (Suitable). The label is assigned by the generator from a designed scenario: the resume is generated with low, medium, or high overlap against that job's explicitly required and preferred skills. This is a **simulated target**, not human ground truth, recruiter judgment, an interview outcome, or a validated definition of candidate quality.

skill_coverage is the fraction of all listed job skills present in the generated resume. mandatory_coverage is the fraction of job requirements marked mandatory and present. Experience and education text are included as separate evidence channels, but the synthetic class label is controlled primarily by skill overlap. This makes a useful pipeline demonstration while limiting claims about the target.

## Preparation and reproducibility

- Generator: src/data_generation.py
- Fixed seed: 2026
- Default size: 16 role groups × 3 classes × 12 pairs = 576 rows.
- Output: data/processed/synthetic_pairs.csv (created on demand; small enough to include in the submission)
- EDA: python scripts/prepare_data.py
- Pair, candidate, job, and occupation IDs are emitted. Evaluation groups by occupation_group to hold out complete role families.
- The data generator uses only Python's standard library and the installed Pandas package.

## Quality checks

The preparation command verifies a non-empty table, non-null fields, and unique pair IDs. The model/evaluation phase additionally checks label coverage and group separation. Exact reproducibility is expected for a fixed Python/Pandas stack and seed.

## Known limitations and biases

- Role and skill coverage is intentionally narrow and technology oriented, with only a few non-technical roles.
- All text is English, short, templated, and generated from the same catalog.
- Skills are treated as present when explicitly named; depth, recency, proficiency, and truthful evidence are not modeled.
- The simulator uses skill overlap to create labels, so performance on it cannot establish real-world validity and can reward the same signal used to define the label.
- Employment, education, and experience examples are simplified and U.S.-style; this is not representative across labor markets.
- Grouping by role tests unseen catalog categories, not unseen writing styles or actual employer decisions.
- It contains no protected characteristics and cannot establish fairness. The prototype must not rank or reject real applicants without suitable human-labeled validation, impact review, and human oversight.

## Research references

- [O*NET 31.0 database and license](https://www.onetcenter.org/database.html): clear CC BY 4.0 occupational source, reviewed but not copied into this benchmark.
- [Hugging Face resume-job-description-fit](https://huggingface.co/datasets/cnamuangtoun/resume-job-description-fit): an 8,000-pair candidate, but no explicit license is listed on the repository.
- [Hugging Face resume-posting-pairs](https://huggingface.co/datasets/anatiagent/resume-posting-pairs): 17,187 pairs labeled by an LLM judge; repository says other, with source-specific terms for the main data and research-use wording for held-out scraped data. Excluded from this project data.
