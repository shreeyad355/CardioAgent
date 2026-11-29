
"""
CardioAgent Milestone 3
Experiment 2: Noise robustness of frozen ECG CNN.

Uses PTB-XL fold 10 and validation-calibrated thresholds.
No model training. Does not overwrite existing evaluations.

IMPORTANT:
Noise is injected into already preprocessed ECG arrays.
This is a controlled robustness stress test, not a full
simulation of raw electrode acquisition.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.signal import butter, sosfiltfilt
from sklearn.metrics import (
    roc_auc_score,
    f1_score,
    recall_score,
    precision_score,
)

from ecg_model import CLASSES, load_checkpoint
from train_model import get_metadata, download_record


FS = 100.0


def make_noise(shape, kind, level, rng):
    leads, samples = shape
    t = np.arange(samples) / FS

    if kind == "baseline":
        frequency = rng.uniform(0.15, 0.45)
        phase = rng.uniform(0, 2 * np.pi, size=(leads, 1))
        noise = np.sin(
            2 * np.pi * frequency * t[None, :] + phase
        )

    elif kind == "muscle":
        white = rng.normal(size=shape)
        sos = butter(
            3, [15, 40],
            btype="bandpass",
            fs=FS,
            output="sos"
        )
        noise = sosfiltfilt(sos, white, axis=1)

    elif kind == "high_frequency":
        phase = rng.uniform(0, 2 * np.pi, size=(leads, 1))
        noise = np.sin(
            2 * np.pi * 45 * t[None, :] + phase
        )

    else:
        raise ValueError(f"Unknown noise kind: {kind}")

    # Normalize each lead's synthetic noise to unit RMS.
    rms = np.sqrt(np.mean(noise ** 2, axis=1, keepdims=True))
    return level * noise / np.maximum(rms, 1e-8)


def calculate_metrics(df, thresholds):
    rows = []

    for kind, group in df.groupby("condition"):
        y_true = np.column_stack([
            group[f"{c}_actual"].to_numpy(dtype=int)
            for c in CLASSES
        ])

        y_score = np.column_stack([
            group[f"{c}_score"].to_numpy(dtype=float)
            for c in CLASSES
        ])

        aurocs = []
        f1s = []
        recalls = []
        precisions = []

        for i, name in enumerate(CLASSES):
            truth = y_true[:, i]
            score = y_score[:, i]
            predicted = (
                score >= thresholds[name]
            ).astype(int)

            if len(np.unique(truth)) == 2:
                aurocs.append(
                    roc_auc_score(truth, score)
                )

            f1s.append(
                f1_score(
                    truth, predicted, zero_division=0
                )
            )
            recalls.append(
                recall_score(
                    truth, predicted, zero_division=0
                )
            )
            precisions.append(
                precision_score(
                    truth, predicted, zero_division=0
                )
            )

        rows.append({
            "condition": kind,
            "records": len(group),
            "macro_auroc": float(np.mean(aurocs)),
            "macro_f1": float(np.mean(f1s)),
            "macro_recall": float(np.mean(recalls)),
            "macro_precision": float(np.mean(precisions)),
        })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--model",
        default="models/ecg_classifier_M2_final.pt"
    )
    parser.add_argument(
        "--cache",
        default="ptbxl_cache"
    )
    parser.add_argument(
        "--thresholds",
        default="threshold_calibration/thresholds.json"
    )
    parser.add_argument(
        "--output",
        default="noise_robustness_results"
    )
    parser.add_argument(
        "--max-test",
        type=int,
        default=200
    )
    parser.add_argument(
        "--level",
        type=float,
        default=0.10,
        help="Noise RMS in normalized ECG units"
    )
    args = parser.parse_args()

    if args.level < 0:
        raise ValueError("Noise level must be nonnegative.")

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with open(args.thresholds, encoding="utf-8") as file:
        thresholds = json.load(file)

    if set(thresholds) != set(CLASSES):
        raise ValueError("Threshold class names do not match.")

    model, _ = load_checkpoint(args.model)
    model.eval()

    db = get_metadata(Path(args.cache))
    test = db.loc[db["strat_fold"] == 10].copy()

    if args.max_test > 0:
        test = test.head(args.max_test)

    conditions = [
        "clean",
        "baseline",
        "muscle",
        "high_frequency"
    ]

    results = []
    failures = []

    print(
        f"Testing {len(test)} ECGs under "
        f"{len(conditions)} conditions.",
        flush=True
    )

    for number, (_, row) in enumerate(
        test.iterrows(), start=1
    ):
        ecg_id = int(row["ecg_id"])

        try:
            clean = download_record(
                row, Path(args.cache)
            )
        except Exception as error:
            failures.append({
                "ecg_id": ecg_id,
                "error": str(error)
            })
            continue

        labels = np.asarray(
            row["labels"], dtype=int
        )

        for kind in conditions:
            # Fixed random seed per ECG/condition makes
            # repeated runs reproducible.
            seed = ecg_id * 10 + conditions.index(kind)
            rng = np.random.default_rng(seed)

            if kind == "clean":
                signal = clean
            else:
                noise = make_noise(
                    clean.shape, kind, args.level, rng
                )
                signal = np.clip(
                    clean + noise, -1.0, 1.0
                ).astype(np.float32)

            with torch.no_grad():
                x = torch.from_numpy(
                    np.asarray(signal, dtype=np.float32)
                ).unsqueeze(0)

                scores = torch.sigmoid(
                    model(x)
                ).cpu().numpy()[0]

            record = {
                "ecg_id": ecg_id,
                "condition": kind,
                "noise_level": args.level
            }

            for i, name in enumerate(CLASSES):
                record[f"{name}_actual"] = int(labels[i])
                record[f"{name}_score"] = float(scores[i])

            results.append(record)

        if number % 25 == 0:
            print(
                f"Processed {number}/{len(test)} ECGs",
                flush=True
            )

    if not results:
        raise RuntimeError("No ECGs evaluated.")

    df = pd.DataFrame(results)
    df.to_csv(
        output / "noise_predictions.csv", index=False
    )

    pd.DataFrame(failures).to_csv(
        output / "failed_records.csv", index=False
    )

    summary = calculate_metrics(df, thresholds)
    summary.to_csv(
        output / "noise_summary.csv", index=False
    )

    print("\nNOISE ROBUSTNESS RESULTS")
    print(summary.to_string(index=False))
    print(f"\nFailed ECGs: {len(failures)}")
    print("Experiment complete.")


if __name__ == "__main__":
    main()
