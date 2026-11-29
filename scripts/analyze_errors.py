"""Inspect actual held-out mistakes and emit an example-by-example report."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def reason(row: pd.Series) -> tuple[str, str]:
    actual, predicted = row["label"], row["predicted_label"]
    coverage = float(row["skill_coverage"])
    mandatory = float(row["mandatory_coverage"])
    if actual == "Unsuitable" and predicted != actual:
        return (
            "False positive: generated profile had low mandatory coverage but enough shared role terms to cross the model boundary.",
            "Add hard-negative examples with same-domain vocabulary, then compare precision and false-positive rate on held-out role groups.",
        )
    if actual == "Suitable" and predicted != actual:
        return (
            "False negative: the model did not transfer the training roles' phrasing to this held-out role, despite high simulated overlap.",
            "Add paraphrase variation to the generator and report per-role recall on a new role holdout.",
        )
    if actual == "Partially Suitable" and predicted != actual:
        return (
            "Boundary confusion: partial-fit labels are generated from intermediate overlap, which can look textually close to an adjacent class.",
            "Collect human judgments for borderline pairs and tune decision thresholds on a separate grouped validation set.",
        )
    return (
        f"Class error at total skill coverage {coverage:.2f} and mandatory coverage {mandatory:.2f}.",
        "Inspect the resume evidence and add varied examples from this failure pattern before changing the model.",
    )


def main() -> None:
    generated = ROOT / "reports/generated"
    data = pd.read_csv(ROOT / "data/processed/synthetic_pairs.csv")
    preds = pd.read_csv(generated / "test_predictions.csv")
    examples = preds[preds["is_error"]].merge(
        data[["pair_id", "resume_text", "job_description", "resume_skills", "mandatory_skills"]],
        on="pair_id", how="left",
    )
    examples.to_csv(generated / "error_analysis.csv", index=False)

    if len(examples) == 0:
        review_examples = preds.sort_values(
            ["skill_coverage", "mandatory_coverage", "pair_id"]
        ).head(5).merge(
            data[["pair_id", "resume_text", "job_description", "resume_skills", "mandatory_skills"]],
            on="pair_id", how="left",
        )
    else:
        # Spread the human-readable review across held-out role groups before
        # filling remaining slots, while retaining every actual error in CSV.
        ordered_errors = examples.sort_values(
            ["occupation_group", "label", "predicted_label", "pair_id"]
        )
        rounds = [
            ordered_errors.groupby("occupation_group", sort=True, group_keys=False).nth(i)
            for i in range(3)
        ]
        review_examples = pd.concat(rounds, ignore_index=True).head(10)

    lines = [
        "# Held-out error analysis",
        "",
        "> These are errors against simulated labels in held-out occupation groups, not errors against recruiter decisions.",
        "",
        f"The selected model made {len(examples)} errors among {len(preds)} held-out synthetic pairs.",
        "",
    ]
    if len(examples) == 0:
        lines.append("No held-out errors occurred. The five lowest-skill-coverage boundary cases are listed as challenging examples.")
    for index, (_, row) in enumerate(review_examples.head(10).iterrows(), 1):
        likely_cause, next_step = reason(row)
        lines.extend([
            f"## Case {index}: {row['pair_id']}",
            "",
            f"- Role group: {row['job_title']} ({row['occupation_group']})",
            f"- Simulated label: {row['label']}; model output: {row['predicted_label']}",
            f"- Required-skill coverage: {float(row['skill_coverage']):.2f}; mandatory coverage: {float(row['mandatory_coverage']):.2f}",
            f"- Resume skills: {row['resume_skills']}",
            f"- Required job skills: {row['mandatory_skills']}",
            f"- Likely cause to investigate: {likely_cause}",
            f"- Measurable follow-up: {next_step}",
            "",
        ])
    (generated / "error_analysis.md").write_text("\n".join(lines), encoding="utf-8")
    print(f"Reviewed {min(10, len(review_examples))} examples across {review_examples['occupation_group'].nunique()} role groups; {len(preds[preds.is_error])} actual held-out errors are saved in CSV.")
    print(f"Report: {generated / 'error_analysis.md'}")


if __name__ == "__main__":
    main()
