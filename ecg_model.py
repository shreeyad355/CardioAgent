
"""
CardioAgent Milestone 2
12-Lead ECG Classification Model

Features:
- Five-label 1D CNN
- PTB-XL 12-lead ECG preprocessing
- Case-insensitive lead-name matching
- 100 Hz sampling-rate standardization
- 10-second ECG input validation
- Model checkpoint loading

Research use only. Not for clinical diagnosis.
"""

import numpy as np
import torch
from torch import nn


# Five PTB-XL diagnostic superclasses
CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]

# Canonical 12-lead ECG order
REQUIRED_LEADS = [
    "I", "II", "III",
    "AVR", "AVL", "AVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

TARGET_FS = 100
TARGET_SAMPLES = 1000


class ECGNet(nn.Module):
    """
    1D Convolutional Neural Network for
    multi-label ECG classification.

    Input shape:
        (batch_size, 12, 1000)

    Output shape:
        (batch_size, 5)

    Output values are logits.
    Apply sigmoid to obtain scores.
    """

    def __init__(self):
        super().__init__()

        layers = []
        in_ch = 12

        for out_ch in (32, 64, 128, 128):

            layers.extend([
                nn.Conv1d(
                    in_channels=in_ch,
                    out_channels=out_ch,
                    kernel_size=7,
                    stride=2,
                    padding=3
                ),
                nn.BatchNorm1d(out_ch),
                nn.ReLU(),
                nn.MaxPool1d(kernel_size=2)
            ])

            in_ch = out_ch

        self.features = nn.Sequential(*layers)

        self.head = nn.Sequential(
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, len(CLASSES))
        )

    def forward(self, x):
        features = self.features(x)
        logits = self.head(features)
        return logits


def prepare_ecg(signal, fs, names):
    """
    Convert a 10-second 12-lead ECG into
    the standard model input format.

    Parameters
    ----------
    signal : numpy.ndarray
        ECG waveform with shape (samples, leads).

    fs : float
        Original sampling frequency.

    names : list
        Original ECG lead names.

    Returns
    -------
    numpy.ndarray
        Processed ECG with shape (12, 1000).
    """

    from scipy.signal import resample_poly
    from fractions import Fraction

    # Validate sampling frequency.
    fs = float(fs)

    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(
            "Sampling frequency must be positive and finite."
        )

    # Normalize lead names.
    normalized_names = [
        str(name).strip().upper()
        for name in names
    ]

    # Detect duplicate names.
    if len(set(normalized_names)) != len(normalized_names):
        raise ValueError(
            "Duplicate ECG lead names detected."
        )

    # Check all required leads.
    missing = [
        lead for lead in REQUIRED_LEADS
        if lead not in normalized_names
    ]

    if missing:
        raise ValueError(
            f"Missing required leads: {missing}"
        )

    # Convert input to numerical array.
    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    if signal.ndim != 2:
        raise ValueError(
            "ECG signal must be a 2D array."
        )

    if signal.shape[1] != len(names):
        raise ValueError(
            "Number of ECG channels does not match lead names."
        )

    # Reorder leads to the canonical sequence.
    indices = [
        normalized_names.index(lead)
        for lead in REQUIRED_LEADS
    ]

    x = signal[:, indices]

    # Check for invalid numerical values.
    if not np.isfinite(x).all():
        raise ValueError(
            "ECG contains NaN or infinite values."
        )

    # Resample to 100 Hz when necessary.
    if abs(fs - TARGET_FS) > 1e-6:

        ratio = Fraction(
            TARGET_FS / fs
        ).limit_denominator(1000)

        x = resample_poly(
            x,
            ratio.numerator,
            ratio.denominator,
            axis=0
        )

    # Require exactly 10 seconds of ECG.
    if x.shape[0] != TARGET_SAMPLES:
        raise ValueError(
            f"Expected {TARGET_SAMPLES} samples "
            f"at {TARGET_FS} Hz, "
            f"but received {x.shape[0]}."
        )

    # Clip ECG amplitudes to +/-5 mV.
    # Preserve the existing training normalization.
    x = np.clip(
        x,
        -5.0,
        5.0
    ) / 5.0

    # PyTorch Conv1d expects:
    # (channels, samples)
    x = x.T.copy()

    return x.astype(np.float32)


def load_checkpoint(path):
    """
    Load a previously trained ECGNet model.

    Returns
    -------
    model : ECGNet
        Neural network in evaluation mode.

    checkpoint : dict
        Saved training metadata.
    """

    from pathlib import Path

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {path}"
        )

    try:
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=True
        )

    except TypeError:
        # Compatibility with older PyTorch versions.
        checkpoint = torch.load(
            path,
            map_location="cpu"
        )

    if checkpoint.get("classes") != CLASSES:
        raise ValueError(
            "Checkpoint diagnostic classes do not match."
        )

    if checkpoint.get("sampling_rate") != TARGET_FS:
        raise ValueError(
            "Checkpoint sampling rate is incompatible."
        )

    model = ECGNet()

    model.load_state_dict(
        checkpoint["state_dict"]
    )

    model.eval()

    return model, checkpoint
