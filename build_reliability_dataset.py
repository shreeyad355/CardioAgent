
"""
CardioAgent Milestone 3 - Experiment 4
Build a prediction-reliability dataset.

Uses:
- PTB-XL validation fold 9
- Frozen ECG CNN
- Validation-selected classification thresholds
- Fixed 0.5-35 Hz filtering
- Controlled synthetic artifacts at several SNR levels

Output:
reliability_results/reliability_dataset.csv
reliability_results/reliability_summary.csv

Research-only prototype, not a medical device.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from scipy.signal import welch
from sklearn.metrics import f1_score, roc_auc_score

from ecg_model import CLASSES, load_checkpoint
from train_model import get_metadata, download_record
from noise_robustness import make_noise
from quality_controller import apply_filter


FS = 100.0
NOISE_TYPES = ["baseline", "muscle", "high_frequency"]
SNR_LEVELS = [20.0, 10.0, 5.0]
CONDITIONS = ["clean"] + [
    f"{kind}_{int(snr)}db"
    for kind in NOISE_TYPES
    for snr in SNR_LEVELS
]


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(
            lambda: f.read(1024 * 1024), b""
        ):
            h.update(chunk)
    return h.hexdigest()


def rms(x):
    return float(
        np.sqrt(np.mean(np.asarray(x, dtype=float) ** 2))
    )


def band_ratio(signal, low, high):
    frequencies, psd = welch(
        signal,
        fs=FS,
        nperseg=500,
        axis=1,
        detrend="constant",
    )

    total_mask = (
        (frequencies >= 0.1)
        & (frequencies < 49.9)
    )
    band_mask = (
        (frequencies >= low)
        & (frequencies < high)
    )

    total = np.sum(psd[:, total_mask], axis=1)
    band = np.sum(psd[:, band_mask], axis=1)

    return float(
        np.median(band / np.maximum(total, 1e-12))
    )


def extract_features(original, filtered):
    original = np.asarray(original, dtype=np.float32)
    filtered = np.asarray(filtered, dtype=np.float32)

    return {
        "baseline_ratio_before":
            band_ratio(original, 0.1, 0.7),
        "high_ratio_before":
            band_ratio(original, 15.0, 49.9),
        "baseline_ratio_after":
            band_ratio(filtered, 0.1, 0.7),
        "high_ratio_after":
            band_ratio(filtered, 15.0, 35.0),
        "filter_change_rms":
            rms(filtered - original),
        "signal_rms":
            rms(original),
        "filtered_rms":
            rms(filtered),
        "flat_leads":
            int(np.sum(
                np.std(original, axis=1) < 1e-4
            )),
    }


def add_noise_at_snr(clean, kind, snr_db, seed):
    rng = np.random.default_rng(seed)

    # Unit-RMS noise generated using the
    # same artifact models as earlier pilots.
    noise = make_noise(
        clean.shape, kind, 1.0, rng
    )

    signal_rms = rms(clean)
    target_noise_rms = (
        signal_rms / (10 ** (snr_db / 20.0))
    )

    scaled_noise = (
        noise * target_noise_rms
    ).astype(np.float32)

    # Keep the input scaling consistent with
    # previous experiments. Clipping may alter
    # the actual achieved SNR, so measure it.
    noisy = np.clip(
        clean + scaled_noise,
        -1.0, 1.0
    ).astype(np.float32)

    effective_noise = noisy - clean

    achieved_snr = (
        20.0 * np.log10(
            max(signal_rms, 1e-12)
            / max(rms(effective_noise), 1e-12)
        )
    )

    return noisy, float(achieved_snr)


def predict(model, signal):
    x = torch.from_numpy(
        np.asarray(signal, dtype=np.float32)
    ).unsqueeze(0)

    with torch.no_grad():
        scores = torch.sigmoid(
            model(x)
        ).cpu().numpy()[0]

    return scores


def classification_errors(scores, labels, thresholds):
    predicted = np.asarray([
        scores[i] >= float(thresholds[name])
        for i, name in enumerate(CLASSES)
    ], dtype=int)

    labels = np.asarray(labels, dtype=int)

    errors = np.abs(predicted - labels)

    return {
        "incorrect_labels": int(errors.sum()),
        "any_error": int(errors.sum() > 0),
        "exact_match": int(np.array_equal(
            predicted, labels
        )),
        "predicted": predicted,
    }


def build_record(
    ecg_id,
    condition,
    snr_target,
    snr_actual,
    signal,
    labels,
    model,
    thresholds,
    clean_reference_errors,
):
    filtered = apply_filter(signal, "combined")

    features = extract_features(
        signal, filtered
    )

    scores = predict(model, filtered)

    errors = classification_errors(
        scores, labels, thresholds
    )

    record = {
        "ecg_id": ecg_id,
        "condition": condition,
        "snr_target_db": snr_target,
        "snr_actual_db": snr_actual,
        **features,
        "incorrect_labels": errors["incorrect_labels"],
        "any_error": errors["any_error"],
        "exact_match": errors["exact_match"],
        "clean_reference_errors": clean_reference_errors,
        "new_errors_vs_clean": int(
            errors["incorrect_labels"]
            > clean_reference_errors
        ),
    }

    for i, name in enumerate(CLASSES):
        record[f"{name}_actual"] = int(labels[i])
        record[f"{name}_score"] = float(scores[i])
        record[f"{name}_predicted"] = int(
            errors["predicted"][i]
        )
        record[f"{name}_error"] = int(
            errors["predicted"][i] != labels[i]
        )

    return record


def summarize(df, thresholds):
    results = []

    for condition, group in df.groupby(
        "condition", sort=True
    ):
        f1s = []
        aucs = []

        for name in CLASSES:
            actual = group[
                f"{name}_actual"
            ].to_numpy(dtype=int)

            score = group[
                f"{name}_score"
            ].to_numpy(dtype=float)

            predicted = (
                score >= float(thresholds[name])
            ).astype(int)

            f1s.append(
                f1_score(
                    actual, predicted, zero_division=0
                )
            )

            if len(np.unique(actual)) == 2:
                aucs.append(
                    roc_auc_score(actual, score)
                )

        results.append({
            "condition": condition,
            "records": len(group),
            "macro_f1": float(np.mean(f1s)),
            "macro_auroc": (
                float(np.mean(aucs))
                if aucs else np.nan
            ),
            "any_error_rate": float(
                group["any_error"].mean()
            ),
            "mean_incorrect_labels": float(
                group["incorrect_labels"].mean()
            ),
            "new_error_rate_vs_clean": float(
                group["new_errors_vs_clean"].mean()
            ),
        })

    return pd.DataFrame(results)


def main():
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--max-validation",
        type=int,
        default=50,
    )
    parser.add_argument(
        "--model",
        default="models/ecg_classifier_M2_final.pt",
    )
    parser.add_argument(
        "--thresholds",
        default="threshold_calibration/thresholds.json",
    )
    parser.add_argument(
        "--cache",
        default="ptbxl_cache",
    )
    parser.add_argument(
        "--output",
        default="reliability_results",
    )

    args = parser.parse_args()

    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)

    with open(
        args.thresholds, encoding="utf-8"
    ) as f:
        thresholds = json.load(f)

    if set(thresholds) != set(CLASSES):
        raise ValueError("Threshold class mismatch.")

    model, _ = load_checkpoint(args.model)
    model.eval()

    metadata = get_metadata(Path(args.cache))
    validation = metadata.loc[
        metadata["strat_fold"] == 9
    ].copy()

    if args.max_validation > 0:
        validation = validation.head(
            args.max_validation
        )

    config = {
        "max_validation": args.max_validation,
        "model_hash": sha256_file(args.model),
        "thresholds": thresholds,
        "conditions": CONDITIONS,
        "noise_hash": sha256_file(
            "noise_robustness.py"
        ),
        "filter_hash": sha256_file(
            "quality_controller.py"
        ),
        "script_hash": sha256_file(__file__),
    }

    config_path = output / "run_config.json"
    predictions_path = (
        output / "reliability_dataset.csv"
    )

    if config_path.exists():
        old = json.loads(
            config_path.read_text(encoding="utf-8")
        )
        if old != config:
            raise RuntimeError(
                "Configuration changed. Use a new "
                "--output folder."
            )
    else:
        if predictions_path.exists():
            raise RuntimeError(
                "Existing predictions have no "
                "configuration file."
            )
        config_path.write_text(
            json.dumps(config, indent=2),
            encoding="utf-8",
        )

    all_rows = []
    completed_ids = set()

    if predictions_path.exists():
        previous = pd.read_csv(predictions_path)

        for ecg_id, group in previous.groupby("ecg_id"):
            if (
                len(group) == len(CONDITIONS)
                and set(group["condition"]) == set(CONDITIONS)
            ):
                completed_ids.add(int(ecg_id))

        previous = previous.loc[
            previous["ecg_id"].isin(completed_ids)
        ]

        all_rows = previous.to_dict(orient="records")

    print(
        f"Selected ECGs: {len(validation)}",
        flush=True
    )
    print(
        f"Completed from previous run: "
        f"{len(completed_ids)}",
        flush=True
    )
    print(
        f"Conditions per ECG: {len(CONDITIONS)}",
        flush=True
    )

    failures = []

    for index, (_, row) in enumerate(
        validation.iterrows(), start=1
    ):
        ecg_id = int(row["ecg_id"])

        if ecg_id in completed_ids:
            continue

        try:
            clean = np.asarray(
                download_record(
                    row, Path(args.cache)
                ),
                dtype=np.float32
            )

            if clean.shape != (12, 1000):
                raise ValueError(
                    f"Unexpected shape: {clean.shape}"
                )

            labels = np.asarray(
                row["labels"], dtype=int
            )

            clean_filtered = apply_filter(
                clean, "combined"
            )

            clean_scores = predict(
                model, clean_filtered
            )

            clean_errors = classification_errors(
                clean_scores, labels, thresholds
            )["incorrect_labels"]

            record_rows = [
                build_record(
                    ecg_id,
                    "clean",
                    np.nan,
                    np.nan,
                    clean,
                    labels,
                    model,
                    thresholds,
                    clean_errors,
                )
            ]

            for kind_index, kind in enumerate(NOISE_TYPES):
                for snr_index, snr_db in enumerate(SNR_LEVELS):
                    seed = (
                        ecg_id * 100
                        + kind_index * 10
                        + snr_index
                    )

                    noisy, achieved_snr = add_noise_at_snr(
                        clean,
                        kind,
                        snr_db,
                        seed,
                    )

                    condition = (
                        f"{kind}_{int(snr_db)}db"
                    )

                    record_rows.append(
                        build_record(
                            ecg_id,
                            condition,
                            snr_db,
                            achieved_snr,
                            noisy,
                            labels,
                            model,
                            thresholds,
                            clean_errors,
                        )
                    )

            all_rows.extend(record_rows)
            completed_ids.add(ecg_id)

            # Persist only fully completed ECGs.
            pd.DataFrame(all_rows).to_csv(
                predictions_path, index=False
            )

            if index % 10 == 0:
                print(
                    f"Completed {index}/{len(validation)}",
                    flush=True
                )

        except KeyboardInterrupt:
            print(
                "\nInterrupted; completed records saved.",
                flush=True
            )
            raise

        except Exception as error:
            failures.append({
                "ecg_id": ecg_id,
                "error": str(error),
            })
            print(
                f"ECG {ecg_id} failed: {error}",
                flush=True
            )

    if not all_rows:
        raise RuntimeError("No records evaluated.")

    df = pd.DataFrame(all_rows)

    summary = summarize(df, thresholds)

    summary.to_csv(
        output / "reliability_summary.csv",
        index=False
    )

    pd.DataFrame(
        failures,
        columns=["ecg_id", "error"]
    ).to_csv(
        output / "failed_records.csv",
        index=False
    )

    print("\nRELIABILITY SUMMARY")
    print(summary.to_string(index=False))

    print(
        f"\nUnique ECGs completed: "
        f"{len(completed_ids)}/{len(validation)}"
    )
    print(
        f"Failures this run: {len(failures)}"
    )
    print("\nReliability dataset completed.")


if __name__ == "__main__":
    main()
