
"""
CardioAgent - Milestone 11
Strict ECG upload validation and report export.

Supported:
- .npy: NumPy array
- .csv: Numeric matrix

Required signal:
- 12 leads x 1000 samples
- 100 Hz
- Lead order: I, II, III, aVR, aVL, aVF,
              V1, V2, V3, V4, V5, V6
- Values already in the numerical representation
  expected by the frozen CardioAgent model.

Research only. No automatic resampling,
normalization, or unit conversion.
"""

import io
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd


LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
]

FS = 100
SAMPLES = 1000


def load_uploaded_ecg(uploaded_file):
    name = uploaded_file.name.lower()
    content = uploaded_file.getvalue()

    if name.endswith(".npy"):
        arr = np.load(
            io.BytesIO(content),
            allow_pickle=False,
        )

    elif name.endswith(".csv"):
        df = pd.read_csv(
            io.BytesIO(content),
            header=None,
        )

        # Accept a 1001-column matrix with
        # a header row containing lead names.
        if df.shape == (1001, 12):
            header = df.iloc[0].astype(str).tolist()

            if header != LEADS:
                raise ValueError(
                    "CSV lead headers must match "
                    "the required lead order."
                )

            df = df.iloc[1:]

        elif df.shape == (12, 1001):
            header = df.iloc[:, 0].astype(str).tolist()

            if header != LEADS:
                raise ValueError(
                    "CSV lead labels must match "
                    "the required lead order."
                )

            df = df.iloc[:, 1:]

        arr = df.apply(
            pd.to_numeric,
            errors="raise",
        ).to_numpy()

    else:
        raise ValueError(
            "Only .npy and .csv are supported."
        )

    arr = np.asarray(arr)

    if arr.shape == (1000, 12):
        arr = arr.T

    if arr.shape != (12, 1000):
        raise ValueError(
            f"Invalid ECG shape {arr.shape}. "
            "Expected (12, 1000) or (1000, 12)."
        )

    if not np.issubdtype(
        arr.dtype, np.number
    ):
        raise ValueError(
            "ECG must contain numeric values."
        )

    if np.iscomplexobj(arr):
        raise ValueError(
            "Complex-valued ECG is not supported."
        )

    if not np.isfinite(arr).all():
        raise ValueError(
            "ECG contains NaN or infinity."
        )

    # Consistent with the model's numerical
    # input representation, but not proof
    # that physical units are correct.
    if np.max(np.abs(arr)) > 1.0:
        raise ValueError(
            "Values exceed the supported [-1, 1] "
            "input range. Do not rescale blindly. "
            "Verify compatibility with the "
            "original PTB-XL preprocessing."
        )

    return arr.astype(np.float32)


def make_report(
    source_name,
    quality_score,
    quality_threshold,
    predictions,
    scores,
    thresholds,
    features,
    confidence_risk,
    accepted,
):
    results = []

    for i, name in enumerate(
        ["NORM", "MI", "STTC", "CD", "HYP"]
    ):
        threshold = (
            float(thresholds[name])
            if isinstance(thresholds, dict)
            else float(thresholds[i])
        )

        results.append({
            "class": name,
            "model_score": float(scores[i]),
            "decision_threshold": threshold,
            "predicted_positive": (
                bool(predictions[name])
                if accepted else None
            ),
        })

    report = {
        "report_type": (
            "CardioAgent Research ECG Analysis"
        ),
        "generated_utc": datetime.now(
            timezone.utc
        ).isoformat(),
        "source": source_name,
        "sampling_frequency_hz": FS,
        "samples_per_lead": SAMPLES,
        "lead_order": LEADS,
        "quality_assessment": {
            "residual_high_frequency_ratio":
                float(quality_score),
            "frozen_quality_threshold":
                float(quality_threshold),
            "decision": (
                "ACCEPT" if accepted
                else "ABSTAIN"
            ),
        },
        "cnn_uncertainty_risk": float(
            confidence_risk
        ),
        "quality_features": {
            k: (
                int(v) if k == "flat_leads"
                else float(v)
            )
            for k, v in features.items()
        },
        "classification_results": results,
        "interpretation": (
            "Experimental classification outputs. "
            "If ABSTAIN, diagnostic decisions "
            "are withheld. Model scores are not "
            "validated clinical probabilities."
        ),
        "limitations": [
            "Research-only prototype.",
            "Not a medical diagnosis.",
            "Input shape and numerical range do "
            "not establish device compatibility.",
            "Quality gate focuses on residual "
            "high-frequency energy.",
            "Not externally clinically validated.",
        ],
    }

    return json.dumps(
        report,
        indent=2,
        allow_nan=False,
    )
