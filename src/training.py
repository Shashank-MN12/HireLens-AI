"""Train, compare, and save the required classifiers with role-group holdout."""

from __future__ import annotations

import json
import platform
from pathlib import Path
from importlib.metadata import version

import joblib
import numpy as np
import pandas as pd
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_score, recall_score,
)
from sklearn.model_selection import GroupShuffleSplit
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC

from src.data_generation import LABELS
from src.modeling import PairFeatureTransformer

SEED = 2026
ROOT = Path(__file__).resolve().parents[1]
TARGET_NAMES = [LABELS[i] for i in sorted(LABELS)]


def model_specs() -> dict:
    return {
        "Majority baseline": DummyClassifier(strategy="most_frequent"),
        "Logistic Regression": LogisticRegression(max_iter=2500, class_weight="balanced", random_state=SEED),
        "Random Forest": RandomForestClassifier(
            n_estimators=80, max_depth=14, min_samples_leaf=2,
            class_weight="balanced_subsample", random_state=SEED, n_jobs=1,
        ),
        "Linear SVM": LinearSVC(
            C=0.1, class_weight="balanced", random_state=SEED, max_iter=50000, tol=1e-3,
        ),
    }


def _metric_row(name: str, y_true, y_pred) -> dict:
    return {
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "balanced_accuracy": balanced_accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
    }


def run_experiment(data_path: Path | str | None = None, output_dir: Path | str | None = None) -> dict:
    data_path = Path(data_path or ROOT / "data/processed/synthetic_pairs.csv")
    output_dir = Path(output_dir or ROOT / "reports/generated")
    model_dir = ROOT / "models"
    output_dir.mkdir(parents=True, exist_ok=True)
    model_dir.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(data_path)
    required = {"resume_text", "job_description", "label_id", "occupation_group", "pair_id"}
    if required - set(df.columns):
        raise ValueError(f"Dataset missing columns: {sorted(required - set(df.columns))}")
    if df[list(required)].isna().any().any():
        raise ValueError("Required model fields contain missing values.")
    if set(df.label_id.unique()) != {0, 1, 2}:
        raise ValueError("Training data must contain all three simulated classes.")

    test_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED)
    train_val_ix, test_ix = next(test_splitter.split(df, df["label_id"], groups=df["occupation_group"]))
    train_val, test = df.iloc[train_val_ix].copy(), df.iloc[test_ix].copy()
    val_splitter = GroupShuffleSplit(n_splits=1, test_size=0.25, random_state=SEED + 1)
    train_ix, val_ix = next(val_splitter.split(
        train_val, train_val["label_id"], groups=train_val["occupation_group"]
    ))
    train, val = train_val.iloc[train_ix].copy(), train_val.iloc[val_ix].copy()
    train_groups, val_groups, test_groups = map(
        set, (train.occupation_group, val.occupation_group, test.occupation_group)
    )
    if (train_groups & val_groups) or (train_groups & test_groups) or (val_groups & test_groups):
        raise AssertionError("Occupation groups overlap across train, validation, and test.")

    y_train, y_val, y_test = train.label_id.to_numpy(), val.label_id.to_numpy(), test.label_id.to_numpy()
    X_train = train[["resume_text", "job_description"]]
    X_val = val[["resume_text", "job_description"]]
    X_final = pd.concat([train, val], ignore_index=True)[["resume_text", "job_description"]]
    y_final = np.concatenate([y_train, y_val])
    X_test = test[["resume_text", "job_description"]]
    train_metrics, validation_metrics = [], []
    for name, estimator in model_specs().items():
        pipeline = Pipeline([("features", PairFeatureTransformer()), ("classifier", estimator)])
        pipeline.fit(X_train, y_train)
        train_metrics.append(_metric_row(name, y_train, pipeline.predict(X_train)))
        val_pred = pipeline.predict(X_val)
        validation_metrics.append(_metric_row(name, y_val, val_pred))
    chosen = max(
        (m for m in validation_metrics if m["model"] != "Majority baseline"),
        key=lambda m: (m["macro_f1"], m["balanced_accuracy"]),
    )
    winner_name = chosen["model"]

    metrics, predictions, fitted = [], {}, {}
    for name, estimator in model_specs().items():
        pipeline = Pipeline([("features", PairFeatureTransformer()), ("classifier", estimator)])
        pipeline.fit(X_final, y_final)
        pred = pipeline.predict(X_test)
        metrics.append(_metric_row(name, y_test, pred))
        predictions[name] = pred
        if name != "Majority baseline":
            fitted[name] = pipeline
    winner = fitted[winner_name]
    pred = predictions[winner_name]
    confusion = confusion_matrix(y_test, pred, labels=[0, 1, 2])
    preds = test[["pair_id", "occupation_group", "job_title", "label_id", "label", "skill_coverage", "mandatory_coverage"]].copy()
    preds["predicted_id"] = pred
    preds["predicted_label"] = preds.predicted_id.map(LABELS)
    preds["is_error"] = preds.label_id != preds.predicted_id
    group_rows = []
    for (occupation_group, job_title), group in preds.groupby(["occupation_group", "job_title"]):
        group_rows.append({
            "occupation_group": occupation_group,
            "job_title": job_title,
            "n": len(group),
            "accuracy": accuracy_score(group.label_id, group.predicted_id),
            "macro_f1": f1_score(group.label_id, group.predicted_id, average="macro", zero_division=0),
        })
    group_metrics = pd.DataFrame(group_rows)
    result = {
        "seed": SEED,
        "runtime": {
            "python": platform.python_version(),
            "pandas": version("pandas"),
            "numpy": version("numpy"),
            "scikit_learn": version("scikit-learn"),
            "scipy": version("scipy"),
        },
        "dataset": "synthetic; labels are simulated, not human ground truth",
        "train_rows": len(train),
        "validation_rows": len(val),
        "test_rows": len(test),
        "train_occupation_groups": sorted(train_groups),
        "validation_occupation_groups": sorted(val_groups),
        "test_occupation_groups": sorted(test_groups),
        "groups_overlap": False,
        "selected_model": winner_name,
        "class_order": TARGET_NAMES,
        "confusion_matrix_rows_actual_columns_predicted": confusion.tolist(),
        "train_metrics": train_metrics,
        "validation_metrics": validation_metrics,
        "metrics": metrics,
        "heldout_group_metrics": group_metrics.to_dict(orient="records"),
        "note": "Model selection used grouped validation macro-F1. Test metrics are reported once for held-out occupation groups. All data and labels are synthetic.",
    }
    comparison = pd.DataFrame(metrics).sort_values(["macro_f1", "balanced_accuracy"], ascending=False)
    comparison["selected_by_validation"] = comparison["model"].eq(winner_name)
    comparison.to_csv(output_dir / "model_comparison.csv", index=False)
    (output_dir / "model_metrics.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    selected_validation_f1 = next(
        item["macro_f1"] for item in validation_metrics if item["model"] == winner_name
    )
    test_best = max(metrics, key=lambda item: (item["macro_f1"], item["balanced_accuracy"]))
    lines = [
        "# Experiment log",
        "",
        f"- Random seed: {SEED}",
        "- Dataset: 576 generated pairs; labels are simulated and not human ground truth.",
        f"- Split sizes: {len(train)} training, {len(val)} validation, {len(test)} test.",
        f"- Role groups: {len(train_groups)} train, {len(val_groups)} validation, {len(test_groups)} test; no overlap.",
        "- Feature setup: TF-IDF word unigrams/bigrams (maximum 8,000 terms, minimum document frequency 2), plus eight scaled pair-level features.",
        "- Selection rule: highest validation macro-F1 among Logistic Regression, Random Forest, and Linear SVM; test results did not select the winner.",
        f"- Selected model: {winner_name} (validation macro-F1 {selected_validation_f1:.3f}).",
        f"- Runtime: Python {result['runtime']['python']}, Pandas {result['runtime']['pandas']}, NumPy {result['runtime']['numpy']}, scikit-learn {result['runtime']['scikit_learn']}, SciPy {result['runtime']['scipy']}.",
        "",
        "## Held-out test comparison",
        "",
        "| Model | Accuracy | Balanced accuracy | Macro precision | Macro recall | Macro F1 |",
        "|---|---:|---:|---:|---:|---:|",
    ]
    for item in comparison.to_dict(orient="records"):
        lines.append(
            f"| {item['model']} | {item['accuracy']:.3f} | {item['balanced_accuracy']:.3f} | "
            f"{item['macro_precision']:.3f} | {item['macro_recall']:.3f} | {item['macro_f1']:.3f} |"
        )
    lines.extend([
        "",
        "## Final test confusion matrix",
        "",
        "Rows are actual classes; columns are predicted classes. Class order: Unsuitable, Partially Suitable, Suitable.",
        "",
        "~~~text",
        str(confusion.tolist()),
        "~~~",
        "",
        f"The highest test macro-F1 was {test_best['model']} ({test_best['macro_f1']:.3f}). "
        f"The saved model remains the validation-selected {winner_name}, avoiding test-set model selection.",
        "",
        "All scores measure agreement with generated simulator targets only. They do not estimate recruiter agreement or employment outcomes.",
        "",
    ])
    (output_dir / "experiment_log.md").write_text("\n".join(lines), encoding="utf-8")
    preds.to_csv(output_dir / "test_predictions.csv", index=False)
    group_metrics.to_csv(output_dir / "group_metrics.csv", index=False)
    joblib.dump({
        "model": winner,
        "model_name": winner_name,
        "class_names": TARGET_NAMES,
        "seed": SEED,
        "synthetic_training_labels": True,
    }, model_dir / "hirelens_model.joblib")
    return result


if __name__ == "__main__":
    result = run_experiment()
    print(f"Grouped holdout: {result['train_rows']} train / {result['test_rows']} test rows")
    print(f"Role groups overlap: {result['groups_overlap']}")
    print(f"Selected by macro-F1: {result['selected_model']}")
    print(pd.DataFrame(result["metrics"]).round(3).to_string(index=False))
    print("Saved model to models/hirelens_model.joblib")
