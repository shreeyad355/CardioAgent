
"""
CardioAgent Milestone 3
Signal-quality assessment and adaptive preprocessing.

Research prototype. Input: (12, 1000) normalized ECG.
All thresholds are provisional, not clinically validated.
"""

from dataclasses import dataclass
import numpy as np
from scipy.signal import butter, sosfiltfilt, welch

FS = 100.0


@dataclass
class QualityDecision:
    action: str
    reason: str
    baseline_ratio: float
    high_frequency_ratio: float
    flat_leads: int
    processed_signal: np.ndarray


def bandpower(freq, psd, low, high):
    mask = (freq >= low) & (freq < high)
    if not np.any(mask):
        return 0.0
    return float(np.sum(psd[mask]))


def assess_quality(signal):
    x = np.asarray(signal, dtype=np.float64)

    if x.shape != (12, 1000):
        raise ValueError(
            f"Expected (12,1000), received {x.shape}"
        )

    if not np.isfinite(x).all():
        raise ValueError("ECG contains NaN or infinity.")

    lead_std = np.std(x, axis=1)
    flat_leads = int(np.sum(lead_std < 1e-4))

    # PSD estimates are computed on the input signal.
    frequencies, psd = welch(
        x, fs=FS, nperseg=500, axis=1,
        detrend="constant"
    )

    baseline_ratios = []
    high_ratios = []

    for lead_psd in psd:
        total = bandpower(
            frequencies, lead_psd, 0.1, 49.9
        )
        total = max(total, 1e-12)

        baseline = bandpower(
            frequencies, lead_psd, 0.1, 0.7
        )
        high = bandpower(
            frequencies, lead_psd, 15.0, 49.9
        )

        baseline_ratios.append(baseline / total)
        high_ratios.append(high / total)

    return {
        "baseline_ratio": float(
            np.median(baseline_ratios)
        ),
        "high_frequency_ratio": float(
            np.median(high_ratios)
        ),
        "flat_leads": flat_leads
    }


def apply_filter(signal, filter_type):
    x = np.asarray(signal, dtype=np.float64)

    if filter_type == "baseline":
        sos = butter(
            3, 0.5, btype="highpass",
            fs=FS, output="sos"
        )

    elif filter_type == "high_frequency":
        sos = butter(
            3, 35.0, btype="lowpass",
            fs=FS, output="sos"
        )

    elif filter_type == "combined":
        sos = butter(
            3, [0.5, 35.0], btype="bandpass",
            fs=FS, output="sos"
        )

    else:
        return x.astype(np.float32)

    return sosfiltfilt(
        sos, x, axis=1
    ).astype(np.float32)


def quality_controller(
    signal,
    baseline_threshold=0.30,
    high_threshold=0.35,
    severe_threshold=0.75
):
    metrics = assess_quality(signal)

    baseline = metrics["baseline_ratio"]
    high = metrics["high_frequency_ratio"]
    flat = metrics["flat_leads"]

    original = np.asarray(
        signal, dtype=np.float32
    ).copy()

    if flat >= 3:
        return QualityDecision(
            "ABSTAIN",
            "Three or more nearly flat leads",
            baseline, high, flat, original
        )

    if (
        baseline >= severe_threshold
        or high >= severe_threshold
    ):
        return QualityDecision(
            "ABSTAIN",
            "Severe spectral contamination suspected",
            baseline, high, flat, original
        )

    baseline_detected = (
        baseline >= baseline_threshold
    )
    high_detected = (
        high >= high_threshold
    )

    if baseline_detected and high_detected:
        action = "PROCESS"
        reason = "Combined spectral contamination"
        processed = apply_filter(
            original, "combined"
        )

    elif baseline_detected:
        action = "PROCESS"
        reason = "Low-frequency drift suspected"
        processed = apply_filter(
            original, "baseline"
        )

    elif high_detected:
        action = "PROCESS"
        reason = "High-frequency interference suspected"
        processed = apply_filter(
            original, "high_frequency"
        )

    else:
        action = "ACCEPT"
        reason = "No major spectral contamination detected"
        processed = original

    return QualityDecision(
        action,
        reason,
        baseline,
        high,
        flat,
        processed
    )


if __name__ == "__main__":
    rng = np.random.default_rng(42)
    t = np.arange(1000) / FS

    # Synthetic waveform for software smoke testing only.
    clean = np.tile(
        0.12 * np.sin(2 * np.pi * 1.2 * t),
        (12, 1)
    ).astype(np.float32)

    baseline = clean + (
        0.20 * np.sin(2 * np.pi * 0.3 * t)
    )[None, :]

    muscle = clean + (
        0.20 * rng.normal(size=clean.shape)
    )

    flat = clean.copy()
    flat[:3, :] = 0.0

    examples = {
        "synthetic_clean": clean,
        "synthetic_baseline": baseline,
        "synthetic_muscle": muscle,
        "synthetic_flat_leads": flat
    }

    for name, ecg in examples.items():
        result = quality_controller(ecg)

        print(f"\n{name}")
        print(f"  Action: {result.action}")
        print(f"  Reason: {result.reason}")
        print(
            "  Baseline ratio:",
            round(result.baseline_ratio, 4)
        )
        print(
            "  High-frequency ratio:",
            round(result.high_frequency_ratio, 4)
        )
        print(
            "  Flat leads:",
            result.flat_leads
        )
