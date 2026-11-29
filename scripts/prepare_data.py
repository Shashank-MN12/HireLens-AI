"""Generate a deterministic, non-human-labeled benchmark and EDA artifacts."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src.data_generation import LABELS, SEED, generate_pairs

DATA_PATH = ROOT / "data" / "processed" / "synthetic_pairs.csv"
REPORT_DIR = ROOT / "reports" / "generated"


def main() -> None:
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    DATA_PATH.parent.mkdir(parents=True, exist_ok=True)
    df = generate_pairs(seed=SEED)
    if df.empty or df.isna().any().any():
        raise ValueError("Generated data is empty or contains missing values.")
    if df["pair_id"].duplicated().any():
        raise ValueError("Pair IDs must be unique.")
    df.to_csv(DATA_PATH, index=False)

    order = [LABELS[i] for i in sorted(LABELS)]
    counts = df["label"].value_counts().reindex(order)
    coverage = df.groupby("label", sort=False)["skill_coverage"].agg(["median", "mean"]).reindex(order)
    df["preferred_coverage"] = df.apply(
        lambda row: len(set(filter(None, str(row["resume_skills"]).split("|")))
                         & set(filter(None, str(row["preferred_skills"]).split("|"))))
        / max(1, len(list(filter(None, str(row["preferred_skills"]).split("|"))))),
        axis=1,
    )
    group_counts = df.groupby("occupation_group").size()
    mandatory_median = df.groupby("label")["mandatory_coverage"].median().reindex(order)
    preferred_median = df.groupby("label")["preferred_coverage"].median().reindex(order)
    corr_columns = ["label_id", "skill_coverage", "mandatory_coverage", "resume_word_count", "job_word_count"]
    rank_corr = df[corr_columns].corr(method="spearman")
    duplicate_pairs = int(df.duplicated(["resume_text", "job_description"]).sum())
    findings = [
        f"The generated benchmark contains {len(df):,} rows with {df['pair_id'].nunique():,} unique pair IDs.",
        f"Class counts are {', '.join(f'{name}: {int(counts[name])}' for name in order)}; the simulator is balanced by construction.",
        f"The sample covers {df['occupation_group'].nunique()} role groups; each role contributes {int(group_counts.min())} to {int(group_counts.max())} examples.",
        f"Median required-skill coverage is {coverage.loc[order[0], 'median']:.2f} for Unsuitable, {coverage.loc[order[1], 'median']:.2f} for Partially Suitable, and {coverage.loc[order[2], 'median']:.2f} for Suitable.",
        f"Median resume/job lengths are {df['resume_word_count'].median():.0f}/{df['job_word_count'].median():.0f} words; synthetic text is deliberately much shorter than many real documents.",
        f"Median mandatory-skill coverage by class is {', '.join(f'{name}: {mandatory_median[name]:.2f}' for name in order)}.",
        f"Median preferred-skill coverage by class is {', '.join(f'{name}: {preferred_median[name]:.2f}' for name in order)}.",
        f"Spearman rank correlation between simulated label order and total skill coverage is {rank_corr.loc['label_id', 'skill_coverage']:.3f}; this is expected because the generator uses overlap to define labels, so it is not independent evidence of hiring validity.",
        f"Spearman rank correlation between simulated label order and resume length is {rank_corr.loc['label_id', 'resume_word_count']:.3f}, while job length correlation is {rank_corr.loc['label_id', 'job_word_count']:.3f}; the resume-length association is a possible template shortcut, and {duplicate_pairs} exact resume/job text pairs are duplicated.",
    ]
    (REPORT_DIR / "eda_findings.md").write_text(
        "# Exploratory data analysis\n\n"
        "> These statistics describe generated examples, not a real hiring population.\n\n"
        + "\n".join(f"{i}. {finding}" for i, finding in enumerate(findings, 1))
        + "\n\n"
        + "## Interpretation and cautions\n\n"
        + "The class distribution and skill-coverage separation are expected because the simulator intentionally creates balanced fit scenarios based on visible skills. They are not evidence that real hiring labels can be predicted at the same level. Grouped evaluation holds out entire role families to test transfer across this catalog. Synthetic resumes use a narrow, templated writing style, so performance should not be generalized to authentic resumes without human-labeled validation.\n",
        encoding="utf-8",
    )
    (REPORT_DIR / "eda_summary.json").write_text(json.dumps({
        "seed": SEED, "rows": len(df), "role_groups": int(df["occupation_group"].nunique()),
        "class_counts": {k: int(v) for k, v in counts.items()},
        "coverage_median_by_class": {k: float(v) for k, v in coverage["median"].items()},
        "mandatory_coverage_median_by_class": {k: float(v) for k, v in mandatory_median.items()},
        "preferred_coverage_median_by_class": {k: float(v) for k, v in preferred_median.items()},
        "spearman_correlation": rank_corr.to_dict(),
        "duplicate_resume_job_text_pairs": duplicate_pairs,
        "resume_word_count_median": float(df["resume_word_count"].median()),
        "job_word_count_median": float(df["job_word_count"].median()),
        "synthetic_labels": True,
    }, indent=2), encoding="utf-8")

    fig, axes = plt.subplots(2, 4, figsize=(20, 9))
    axes = axes.ravel()
    counts.plot.bar(ax=axes[0], color=["#d97706", "#2563eb", "#15803d"])
    axes[0].set(title="Simulated class counts", ylabel="Pairs", xlabel="")
    axes[0].tick_params(axis="x", rotation=20)
    plot_df = df.copy()
    plot_df["label"] = pd.Categorical(plot_df["label"], categories=order, ordered=True)
    plot_df.boxplot(column="skill_coverage", by="label", ax=axes[1], grid=False, rot=20)
    axes[1].set(title="Total skill coverage by class", xlabel="", ylabel="Coverage (0–1)")
    axes[1].get_figure().suptitle("")
    df.groupby("occupation_group").size().sort_values().plot.barh(ax=axes[2], color="#64748b")
    axes[2].set(title="Examples per role group", xlabel="Pairs", ylabel="")
    axes[3].boxplot([df["resume_word_count"], df["job_word_count"]])
    axes[3].set_xticks([1, 2], labels=["Resume", "Job"])
    axes[3].set(title="Document length", ylabel="Words", xlabel="")
    plot_df.boxplot(column="mandatory_coverage", by="label", ax=axes[4], grid=False, rot=20)
    axes[4].set(title="Mandatory coverage by class", xlabel="", ylabel="Coverage (0–1)")
    axes[4].get_figure().suptitle("")
    plot_df.boxplot(column="preferred_coverage", by="label", ax=axes[5], grid=False, rot=20)
    axes[5].set(title="Preferred coverage by class", xlabel="", ylabel="Coverage (0–1)")
    axes[5].get_figure().suptitle("")
    corr = rank_corr.loc[corr_columns, corr_columns]
    heat = axes[6].imshow(corr, vmin=-1, vmax=1, cmap="coolwarm")
    labels = ["Label", "All skills", "Mandatory", "Resume words", "Job words"]
    axes[6].set_xticks(range(len(labels)), labels=labels, rotation=35, ha="right")
    axes[6].set_yticks(range(len(labels)), labels=labels)
    axes[6].set(title="Spearman rank correlations")
    for row in range(len(labels)):
        for col in range(len(labels)):
            axes[6].text(col, row, f"{corr.iloc[row, col]:.2f}", ha="center", va="center", fontsize=8)
    fig.colorbar(heat, ax=axes[6], fraction=0.046, pad=0.04)
    plot_df.boxplot(column="resume_word_count", by="label", ax=axes[7], grid=False, rot=20)
    axes[7].set(title="Resume length by simulated label", xlabel="", ylabel="Words")
    axes[7].get_figure().suptitle("")
    fig.suptitle("HireLens AI — synthetic benchmark EDA", fontsize=14)
    fig.tight_layout()
    fig.savefig(REPORT_DIR / "eda_overview.png", dpi=160)
    plt.close(fig)
    print(f"Prepared {len(df)} synthetic pairs across {df['occupation_group'].nunique()} role groups.")
    for finding in findings:
        print(f"- {finding}")
    print(f"EDA chart: {REPORT_DIR / 'eda_overview.png'}")


if __name__ == "__main__":
    main()
