
"""
CardioAgent - Experiment 6B
Controller V3: Frozen-threshold selective classification.

Uses:
    reliability_results/reliability_dataset.csv
    threshold_calibration/thresholds.json
    validate_reliability_signal.py

Outputs:
    controller_v3_results/
        calibrated_thresholds.json
        controller_v3_predictions.csv
        controller_v3_summary.csv
        controller_v3_by_condition.csv
        controller_v3_coverage_risk.png

Research prototype, not a clinical device.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from sklearn.metrics import f1_score

from validate_reliability_signal import (
    load_and_prepare,
    make_group_split,
)


CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

TARGET_COVERAGES = [0.70, 0.80, 0.90, 1.00]


def read_thresholds(path):
    with open(path, encoding="utf-8") as file:
        obj = json.load(file)

    # Support either direct mapping or nested mapping.
    if isinstance(obj, dict) and "thresholds" in obj:
        obj = obj["thresholds"]

    if isinstance(obj, list):
        if len(obj) != len(CLASSES):
            raise ValueError(
                "Unexpected number of CNN thresholds."
            )
        return np.asarray(obj, dtype=float)

    if isinstance(obj, dict):
        return np.asarray(
            [float(obj[name]) for name in CLASSES],
            dtype=float,
        )

    raise ValueError("Unsupported threshold JSON format.")


def add_risk_scores(df, thresholds):
    result = df.copy()

    # Quality risk: higher residual HF ratio = higher risk.
    result["quality_risk"] = pd.to_numeric(
        result["high_ratio_after"],
        errors="coerce",
    )

    probabilities = result[
        [f"{name}_score" for name in CLASSES]
    ].to_numpy(dtype=float)

    if not np.isfinite(probabilities).all():
        raise ValueError(
            "Non-finite CNN probabilities found."
        )

    if np.any(
        (probabilities < 0) | (probabilities > 1)
    ):
        raise ValueError(
            "CNN scores must be probabilities in [0, 1]."
        )

    # Normalize distance to the actual per-class
    # decision boundary. Smaller margin means
    # greater classification uncertainty.
    #
    # The normalization accounts for the fact
    # that some calibrated thresholds are far
    # from 0.5.
    distances = np.abs(
        probabilities - thresholds[None, :]
    )

    scales = np.maximum(
        thresholds,
        1.0 - thresholds,
    )

    normalized_margins = (
        distances / scales[None, :]
    )

    minimum_margin = np.min(
        normalized_margins,
        axis=1,
    )

    result["confidence_risk"] = (
        -minimum_margin
    )

    return result


def choose_threshold(dev_scores, coverage):
    """
    Calibrate the acceptance threshold using
    development data only.

    Threshold = quantile of development risk.

    This does not guarantee identical coverage
    on held-out data.
    """
    scores = np.asarray(
        dev_scores, dtype=float
    )

    scores = scores[np.isfinite(scores)]

    if len(scores) == 0:
        raise ValueError(
            "No valid development scores."
        )

    if coverage >= 1.0:
        return float("inf")

    return float(
        np.quantile(scores, coverage)
    )


def macro_f1_for_rows(frame):
    if frame.empty:
        return np.nan

    actual = frame[
        [f"{name}_actual" for name in CLASSES]
    ].to_numpy(dtype=int)

    predicted = frame[
        [f"{name}_predicted" for name in CLASSES]
    ].to_numpy(dtype=int)

    return float(
        f1_score(
            actual,
            predicted,
            average="macro",
            zero_division=0,
        )
    )


def evaluate_subset(frame, method, target, scope):
    n = len(frame)
    accepted = frame.loc[
        frame["accepted"]
    ].copy()

    accepted_n = len(accepted)

    return {
        "scope": scope,
        "method": method,
        "target_coverage": target,
        "total_rows": n,
        "accepted_rows": accepted_n,
        "rejected_rows": n - accepted_n,
        "actual_coverage": (
            accepted_n / n if n else np.nan
        ),
        "new_error_rate": (
            accepted["any_new_error"].mean()
            if accepted_n else np.nan
        ),
        "current_error_rate": (
            accepted["any_current_error"].mean()
            if accepted_n else np.nan
        ),
        "mean_newly_incorrect_labels": (
            accepted["newly_incorrect_labels"].mean()
            if accepted_n else np.nan
        ),
        "macro_f1_accepted": (
            macro_f1_for_rows(accepted)
        ),
    }


def evaluate_method(
    dev,
    holdout,
    method,
    risk_column,
    target,
):
    # Only noisy development records are used
    # to calibrate the research abstention rule.
    dev_noisy = dev.loc[
        dev["condition"] != "clean"
    ]

    threshold = choose_threshold(
        dev_noisy[risk_column],
        target,
    )

    evaluated = holdout.copy()

    evaluated["risk_score"] = evaluated[
        risk_column
    ]

    evaluated["accepted"] = (
        evaluated["risk_score"] <= threshold
    )

    evaluated["method"] = method
    evaluated["target_coverage"] = target
    evaluated["risk_threshold"] = threshold

    return threshold, evaluated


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
        "--thresholds",
        default=(
            "threshold_calibration/"
            "thresholds.json"
        ),
    )

    parser.add_argument(
        "--output",
        default="controller_v3_results",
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

    output = Path(args.output)
    output.mkdir(
        parents=True,
        exist_ok=True,
    )

    cnn_thresholds = read_thresholds(
        args.thresholds
    )

    df = load_and_prepare(
        args.input
    )

    df = add_risk_scores(
        df,
        cnn_thresholds,
    )

    if not np.isfinite(
        df[
            ["quality_risk", "confidence_risk"]
        ].to_numpy(dtype=float)
    ).all():
        raise ValueError(
            "Non-finite reliability scores."
        )

    dev, holdout = make_group_split(
        df,
        args.test_size,
        args.seed,
    )

    methods = {
        "Quality V3": "quality_risk",
        "CNN confidence": "confidence_risk",
    }

    all_predictions = []
    summary_rows = []
    condition_rows = []
    calibrated = {}

    # Baseline: accept everything.
    baseline = holdout.copy()
    baseline["accepted"] = True
    baseline["risk_score"] = np.nan
    baseline["risk_threshold"] = np.inf
    baseline["method"] = "Fixed filtering"
    baseline["target_coverage"] = 1.0

    all_predictions.append(baseline)

    baseline_noisy = baseline.loc[
        baseline["condition"] != "clean"
    ]

    summary_rows.append(
        evaluate_subset(
            baseline_noisy,
            "Fixed filtering",
            1.0,
            "all_noisy",
        )
    )

    for method, column in methods.items():
        calibrated[method] = {}

        for target in TARGET_COVERAGES:
            threshold, evaluated = evaluate_method(
                dev,
                holdout,
                method,
                column,
                target,
            )

            calibrated[method][
                str(target)
            ] = (
                threshold
                if np.isfinite(threshold)
                else None
            )

            all_predictions.append(
                evaluated
            )

            noisy = evaluated.loc[
                evaluated["condition"] != "clean"
            ]

            summary_rows.append(
                evaluate_subset(
                    noisy,
                    method,
                    target,
                    "all_noisy",
                )
            )

            for condition, group in (
                evaluated.groupby("condition")
            ):
                condition_rows.append(
                    {
                        "condition": condition,
                        **evaluate_subset(
                            group,
                            method,
                            target,
                            "condition",
                        ),
                    }
                )

    predictions = pd.concat(
        all_predictions,
        ignore_index=True,
    )

    summary = pd.DataFrame(
        summary_rows
    )

    by_condition = pd.DataFrame(
        condition_rows
    )

    predictions.to_csv(
        output / "controller_v3_predictions.csv",
        index=False,
    )

    summary.to_csv(
        output / "controller_v3_summary.csv",
        index=False,
    )

    by_condition.to_csv(
        output / "controller_v3_by_condition.csv",
        index=False,
    )

    with open(
        output / "calibrated_thresholds.json",
        "w",
        encoding="utf-8",
    ) as file:
        json.dump(
            {
                "development_ecg_count":
                    int(dev["ecg_id"].nunique()),
                "holdout_ecg_count":
                    int(holdout["ecg_id"].nunique()),
                "random_seed": args.seed,
                "test_size": args.test_size,
                "calibration_population":
                    "noisy development recordings",
                "thresholds": calibrated,
            },
            file,
            indent=2,
        )

    # Coverage-risk visualization.
    fig, ax = plt.subplots(
        figsize=(9, 6)
    )

    for method in methods:
        subset = summary.loc[
            summary["method"] == method
        ].sort_values(
            "actual_coverage"
        )

        ax.plot(
            subset["actual_coverage"],
            subset["new_error_rate"],
            marker="o",
            label=method,
        )

    baseline_rate = float(
        baseline_noisy["any_new_error"].mean()
    )

    ax.axhline(
        baseline_rate,
        linestyle="--",
        label="Fixed filtering",
    )

    ax.set_xlabel(
        "Actual held-out coverage"
    )

    ax.set_ylabel(
        "Noise-induced error rate among accepted"
    )

    ax.set_title(
        "Controller V3: Frozen-threshold evaluation"
    )

    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1)
    ax.grid(alpha=0.25)
    ax.legend()

    fig.tight_layout()

    fig.savefig(
        output / "controller_v3_coverage_risk.png",
        dpi=200,
    )

    plt.close(fig)

    print("\nCARDIOAGENT CONTROLLER V3")
    print("=" * 60)

    print(
        "Development ECG IDs:",
        dev["ecg_id"].nunique(),
    )

    print(
        "Held-out ECG IDs:",
        holdout["ecg_id"].nunique(),
    )

    print("\nFROZEN THRESHOLDS")

    for method, values in calibrated.items():
        print(f"\n{method}")
        for target, value in values.items():
            print(
                f"  Target coverage {target}: {value}"
            )

    print("\nHELD-OUT RESULTS")

    columns = [
        "method",
        "target_coverage",
        "actual_coverage",
        "accepted_rows",
        "new_error_rate",
        "current_error_rate",
        "macro_f1_accepted",
    ]

    print(
        summary[columns].to_string(
            index=False,
            float_format=lambda x: f"{x:.4f}",
        )
    )

    print(
        "\nResults saved to:",
        output.resolve(),
    )


if __name__ == "__main__":
    main()
