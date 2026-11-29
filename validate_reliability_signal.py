
"""
CardioAgent - Experiment 6A
Reliability signal validation.

Input:
    reliability_results/reliability_dataset.csv

Outputs:
    reliability_validation/
        within_condition_auc.csv
        heldout_auc.csv
        coverage_risk.csv
        selected_directions.csv
        validation_split.csv
        coverage_risk.png
        experiment_summary.txt

Research-only exploratory experiment.

Important:
- Split by ECG ID.
- Use individual label transitions to identify
  noise-induced classification errors.
- Select score orientation on development data.
- Report performance on held-out ECG IDs.
- No clinical claims.
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.metrics import roc_auc_score
from sklearn.model_selection import GroupShuffleSplit


CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

QUALITY_FEATURES = [
    "high_ratio_after",
    "high_ratio_before",
    "baseline_ratio_before",
    "filter_change_rms",
]

COVERAGES = [1.0, 0.9, 0.8, 0.7, 0.5]


def safe_auc(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)

    valid = np.isfinite(scores)

    y = y[valid]
    scores = scores[valid]

    if len(y) < 2 or len(np.unique(y)) < 2:
        return np.nan

    return float(roc_auc_score(y, scores))


def load_and_prepare(path):
    df = pd.read_csv(path)

    required = ["ecg_id", "condition"]

    for name in CLASSES:
        required.extend([
            f"{name}_actual",
            f"{name}_predicted",
            f"{name}_score",
        ])

    required.extend(QUALITY_FEATURES)

    missing = [
        col for col in required
        if col not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required columns: {missing}"
        )

    if df.duplicated(
        ["ecg_id", "condition"]
    ).any():
        raise ValueError(
            "Duplicate ECG-condition rows found."
        )

    clean = df.loc[
        df["condition"] == "clean"
    ].copy()

    if clean["ecg_id"].duplicated().any():
        raise ValueError(
            "Duplicate clean reference ECG IDs."
        )

    if clean.empty:
        raise ValueError(
            "No clean reference recordings found."
        )

    # Construct clean-reference prediction columns.
    reference_columns = ["ecg_id"]

    for name in CLASSES:
        reference_columns.append(
            f"{name}_predicted"
        )

    clean_reference = clean[
        reference_columns
    ].rename(
        columns={
            f"{name}_predicted":
                f"{name}_clean_predicted"
            for name in CLASSES
        }
    )

    df = df.merge(
        clean_reference,
        on="ecg_id",
        how="left",
        validate="many_to_one",
    )

    if df[
        [
            f"{name}_clean_predicted"
            for name in CLASSES
        ]
    ].isna().any().any():
        raise ValueError(
            "Some recordings have no clean reference."
        )

    new_error_arrays = []
    repaired_arrays = []
    current_error_arrays = []

    for name in CLASSES:
        truth = df[
            f"{name}_actual"
        ].to_numpy(dtype=int)

        current = df[
            f"{name}_predicted"
        ].to_numpy(dtype=int)

        reference = df[
            f"{name}_clean_predicted"
        ].to_numpy(dtype=int)

        clean_correct = reference == truth
        current_correct = current == truth

        new_error = (
            clean_correct & ~current_correct
        ).astype(int)

        repaired = (
            ~clean_correct & current_correct
        ).astype(int)

        current_error = (
            ~current_correct
        ).astype(int)

        df[f"{name}_new_error"] = new_error

        new_error_arrays.append(new_error)
        repaired_arrays.append(repaired)
        current_error_arrays.append(current_error)

    df["newly_incorrect_labels"] = (
        np.stack(new_error_arrays, axis=1).sum(axis=1)
    )

    df["repaired_labels"] = (
        np.stack(repaired_arrays, axis=1).sum(axis=1)
    )

    df["current_incorrect_labels"] = (
        np.stack(current_error_arrays, axis=1).sum(axis=1)
    )

    df["any_new_error"] = (
        df["newly_incorrect_labels"] > 0
    ).astype(int)

    df["any_current_error"] = (
        df["current_incorrect_labels"] > 0
    ).astype(int)

    # Confidence-based risk proxy.
    # Distance from each class decision threshold
    # is not available from this CSV alone.
    # Here we use distance from probability 0.5,
    # which is a heuristic and not calibrated risk.
    #
    # Smaller minimum distance means more uncertainty.
    score_matrix = df[
        [f"{name}_score" for name in CLASSES]
    ].to_numpy(dtype=float)

    df["cnn_uncertainty"] = (
        0.5 - np.min(
            np.abs(score_matrix - 0.5),
            axis=1,
        )
    )

    # Note: this is intentionally a simple baseline.
    # A threshold-aware confidence score can be
    # evaluated later using thresholds.json.

    return df


def make_group_split(df, test_size, seed):
    unique_ids = np.array(
        sorted(df["ecg_id"].unique())
    )

    if len(unique_ids) < 5:
        raise ValueError(
            "Need at least five unique ECG IDs."
        )

    splitter = GroupShuffleSplit(
        n_splits=1,
        test_size=test_size,
        random_state=seed,
    )

    # One row per ECG ensures independent grouping.
    id_frame = pd.DataFrame({
        "ecg_id": unique_ids
    })

    train_idx, test_idx = next(
        splitter.split(
            id_frame,
            groups=id_frame["ecg_id"],
        )
    )

    dev_ids = set(
        unique_ids[train_idx]
    )

    holdout_ids = set(
        unique_ids[test_idx]
    )

    dev = df[
        df["ecg_id"].isin(dev_ids)
    ].copy()

    holdout = df[
        df["ecg_id"].isin(holdout_ids)
    ].copy()

    assert not (
        set(dev["ecg_id"])
        & set(holdout["ecg_id"])
    )

    return dev, holdout


def choose_directions(dev):
    """
    Choose feature orientation using development
    data only.

    Positive orientation means larger feature
    values indicate greater risk.
    """

    noisy = dev[
        dev["condition"] != "clean"
    ]

    rows = []
    directions = {}

    for feature in QUALITY_FEATURES:
        auc = safe_auc(
            noisy["any_new_error"],
            noisy[feature],
        )

        if np.isnan(auc):
            direction = 1
        else:
            direction = 1 if auc >= 0.5 else -1

        directions[feature] = direction

        rows.append({
            "feature": feature,
            "development_auc_raw": auc,
            "risk_direction": direction,
        })

    directions["cnn_uncertainty"] = 1

    rows.append({
        "feature": "cnn_uncertainty",
        "development_auc_raw": safe_auc(
            noisy["any_new_error"],
            noisy["cnn_uncertainty"],
        ),
        "risk_direction": 1,
    })

    return directions, pd.DataFrame(rows)


def calculate_auc_table(
    frame,
    directions,
    target,
    split_name,
):
    rows = []

    for feature, direction in directions.items():
        scores = (
            frame[feature].to_numpy(dtype=float)
            * direction
        )

        y = frame[target].to_numpy(dtype=int)

        rows.append({
            "split": split_name,
            "target": target,
            "feature": feature,
            "records": len(frame),
            "positive_cases": int(y.sum()),
            "negative_cases": int(
                len(y) - y.sum()
            ),
            "auc": safe_auc(y, scores),
        })

    return rows


def within_condition_analysis(
    df,
    directions,
):
    rows = []

    for condition, group in df.groupby(
        "condition", sort=True
    ):
        for target in [
            "any_new_error",
            "any_current_error",
        ]:
            rows.extend(
                [
                    {
                        "condition": condition,
                        **result,
                    }
                    for result in calculate_auc_table(
                        group,
                        directions,
                        target,
                        "holdout",
                    )
                ]
            )

    return pd.DataFrame(rows)


def coverage_risk_analysis(
    holdout,
    directions,
):
    """
    Evaluate error risk among accepted recordings.

    Each ECG-condition row is treated as one
    classification decision.

    This evaluates selective error risk, not
    diagnostic sensitivity or clinical safety.
    """

    noisy = holdout[
        holdout["condition"] != "clean"
    ].copy()

    rows = []

    for feature, direction in directions.items():
        data = noisy.copy()

        data["risk_score"] = (
            data[feature] * direction
        )

        # Stable sorting for reproducibility.
        data = data.sort_values(
            ["risk_score", "ecg_id", "condition"],
            ascending=[True, True, True],
            kind="mergesort",
        )

        n = len(data)

        for coverage in COVERAGES:
            accepted_n = max(
                1,
                int(np.floor(n * coverage))
            )

            accepted = data.head(
                accepted_n
            )

            rows.append({
                "feature": feature,
                "target_coverage": coverage,
                "actual_coverage": accepted_n / n,
                "accepted": accepted_n,
                "rejected": n - accepted_n,
                "any_new_error_rate": float(
                    accepted["any_new_error"].mean()
                ),
                "any_current_error_rate": float(
                    accepted["any_current_error"].mean()
                ),
                "mean_newly_incorrect_labels": float(
                    accepted[
                        "newly_incorrect_labels"
                    ].mean()
                ),
            })

    return pd.DataFrame(rows)


def plot_coverage_risk(results, output):
    fig, ax = plt.subplots(figsize=(9, 6))

    for feature, group in results.groupby(
        "feature"
    ):
        group = group.sort_values(
            "actual_coverage"
        )

        ax.plot(
            group["actual_coverage"],
            group["any_new_error_rate"],
            marker="o",
            label=feature,
        )

    ax.set_xlabel(
        "Coverage (fraction of recordings accepted)"
    )

    ax.set_ylabel(
        "Noise-induced error rate among accepted"
    )

    ax.set_title(
        "Held-out coverage-risk comparison"
    )

    ax.set_xlim(0.45, 1.02)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend(fontsize=8)

    fig.tight_layout()

    fig.savefig(
        output / "coverage_risk.png",
        dpi=180,
    )

    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--input",
        default=(
            "reliability_results/"
            "reliability_dataset.csv"
        ),
    )

    parser.add_argument(
        "--output",
        default="reliability_validation",
    )

    parser.add_argument(
        "--test-size",
        type=float,
        default=0.30,
    )

    parser.add_argument(
        "--seed",
        type=int,
        default=42,
    )

    args = parser.parse_args()

    if not 0 < args.test_size < 1:
        raise ValueError(
            "test-size must be between 0 and 1."
        )

    output = Path(args.output)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    df = load_and_prepare(args.input)

    dev, holdout = make_group_split(
        df,
        args.test_size,
        args.seed,
    )

    split_rows = []

    for name, part in [
        ("development", dev),
        ("holdout", holdout),
    ]:
        for ecg_id in sorted(
            part["ecg_id"].unique()
        ):
            split_rows.append({
                "ecg_id": ecg_id,
                "split": name,
            })

    pd.DataFrame(split_rows).to_csv(
        output / "validation_split.csv",
        index=False,
    )

    directions, direction_table = (
        choose_directions(dev)
    )

    direction_table.to_csv(
        output / "selected_directions.csv",
        index=False,
    )

    noisy_holdout = holdout[
        holdout["condition"] != "clean"
    ]

    heldout_rows = []

    for target in [
        "any_new_error",
        "any_current_error",
    ]:
        heldout_rows.extend(
            calculate_auc_table(
                noisy_holdout,
                directions,
                target,
                "holdout",
            )
        )

    heldout_auc = pd.DataFrame(
        heldout_rows
    )

    heldout_auc.to_csv(
        output / "heldout_auc.csv",
        index=False,
    )

    within_condition = (
        within_condition_analysis(
            holdout,
            directions,
        )
    )

    within_condition.to_csv(
        output / "within_condition_auc.csv",
        index=False,
    )

    coverage_risk = (
        coverage_risk_analysis(
            holdout,
            directions,
        )
    )

    coverage_risk.to_csv(
        output / "coverage_risk.csv",
        index=False,
    )

    plot_coverage_risk(
        coverage_risk,
        output,
    )

    summary = [
        "CARDIOAGENT EXPERIMENT 6A",
        "",
        f"Dataset rows: {len(df)}",
        f"Unique ECG IDs: {df['ecg_id'].nunique()}",
        f"Development ECG IDs: {dev['ecg_id'].nunique()}",
        f"Holdout ECG IDs: {holdout['ecg_id'].nunique()}",
        "",
        "Held-out AUROC:",
        heldout_auc.to_string(index=False),
        "",
        "Coverage-risk:",
        coverage_risk.to_string(index=False),
        "",
        "Limitations:",
        "- Small pilot dataset",
        "- Synthetic artifacts",
        "- Repeated conditions per ECG",
        "- Fold 9 previously used for classifier calibration",
        "- Feature orientation selected on development data",
        "- No independent clinical validation",
    ]

    summary_text = "\n".join(summary)

    (output / "experiment_summary.txt").write_text(
        summary_text,
        encoding="utf-8",
    )

    print("\nDATASET SPLIT")
    print(
        f"Development ECGs: "
        f"{dev['ecg_id'].nunique()}"
    )
    print(
        f"Holdout ECGs: "
        f"{holdout['ecg_id'].nunique()}"
    )

    print("\nHELD-OUT AUROC")
    print(
        heldout_auc[
            heldout_auc["target"]
            == "any_new_error"
        ][
            [
                "feature",
                "records",
                "positive_cases",
                "auc",
            ]
        ].to_string(index=False)
    )

    print(
        "\nCOVERAGE-RISK "
        "(80% TARGET COVERAGE)"
    )

    selected = coverage_risk[
        coverage_risk["target_coverage"]
        == 0.8
    ]

    print(
        selected[
            [
                "feature",
                "actual_coverage",
                "any_new_error_rate",
                "any_current_error_rate",
            ]
        ].to_string(index=False)
    )

    print("\nExperiment 6A completed.")
    print(
        "Results saved to:",
        output.resolve(),
    )


if __name__ == "__main__":
    main()
