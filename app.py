
"""
CardioAgent - Milestone 11
Quality-Aware Intelligent ECG Analysis Framework

Features:
- PTB-XL ECG selection
- CSV / NPY ECG upload
- 12-lead ECG visualization
- Synthetic artifact simulation
- Frozen CNN classification
- Signal-quality assessment
- Quality-only ACCEPT / ABSTAIN
- CNN uncertainty indicator
- Downloadable JSON research report

Research-only prototype.
Not intended for clinical diagnosis.
"""

from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import torch

from ecg_model import CLASSES, load_checkpoint
from train_model import get_metadata, download_record

from build_reliability_dataset import (
    extract_features,
    add_noise_at_snr,
)

from quality_controller import apply_filter
from evaluate_controller_v3 import read_thresholds

from ecg_upload import (
    load_uploaded_ecg,
    make_report,
)

from ecg_pdf_report import generate_ecg_pdf
# ==================================================
# CONFIGURATION
# ==================================================

MODEL_PATH = "models/ecg_full_best.pt"

THRESHOLDS_PATH = "full_ptbxl/full_model_thresholds.json"

DEVELOPMENT_CSV = "full_reliability/development.csv"

CACHE_PATH = "ptbxl_cache"

FS = 100

LEAD_NAMES = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
]

CLASS_DESCRIPTIONS = {
    "NORM": "Normal ECG superclass",
    "MI": "Myocardial infarction superclass",
    "STTC": "ST/T change superclass",
    "CD": "Conduction disturbance superclass",
    "HYP": "Hypertrophy superclass",
}

NOISE_TYPES = [
    "baseline",
    "muscle",
    "high_frequency",
]

SNR_LEVELS = [20, 10, 5]


# ==================================================
# STREAMLIT PAGE
# ==================================================

st.set_page_config(
    page_title="CardioAgent",
    page_icon="🫀",
    layout="wide",
    initial_sidebar_state="expanded",
)


# ==================================================
# MODEL AND DATA LOADING
# ==================================================

@st.cache_resource
def load_model():
    model, _ = load_checkpoint(MODEL_PATH)
    model.eval()
    return model


def normalize_thresholds(raw):
    """
    Convert threshold arrays or dictionaries
    into a consistent class-name dictionary.
    """

    if isinstance(raw, dict):
        # Handle a possible nested format.
        if "thresholds" in raw:
            raw = raw["thresholds"]

    if isinstance(raw, dict):
        missing = [
            name for name in CLASSES
            if name not in raw
        ]

        if missing:
            raise ValueError(
                f"Missing diagnostic thresholds: {missing}"
            )

        result = {
            name: float(raw[name])
            for name in CLASSES
        }

    else:
        values = np.asarray(
            raw,
            dtype=float,
        ).reshape(-1)

        if len(values) != len(CLASSES):
            raise ValueError(
                f"Expected {len(CLASSES)} thresholds; "
                f"received {len(values)}."
            )

        result = {
            name: float(values[i])
            for i, name in enumerate(CLASSES)
        }

    for name, value in result.items():
        if not np.isfinite(value):
            raise ValueError(
                f"Invalid threshold for {name}"
            )

        if not 0.0 <= value <= 1.0:
            raise ValueError(
                f"Threshold outside [0, 1]: {name}"
            )

    return result


@st.cache_data
def load_thresholds():
    raw = read_thresholds(THRESHOLDS_PATH)
    return normalize_thresholds(raw)


def threshold_value(thresholds, name):
    """
    Retained compatibility helper.

    Supports dictionaries and NumPy arrays.
    """

    if isinstance(thresholds, dict):
        return float(thresholds[name])

    values = np.asarray(
        thresholds,
        dtype=float,
    ).reshape(-1)

    if len(values) != len(CLASSES):
        raise ValueError(
            "Incorrect number of thresholds."
        )

    index = list(CLASSES).index(name)
    return float(values[index])


@st.cache_data
def calibrate_quality_threshold():
    """
    Experiment 9B quality-only calibration.

    Use the 80th percentile of residual
    high-frequency ratios from the original
    noisy development recordings.

    Never recalibrate on evaluation ECGs.
    """

    df = pd.read_csv(DEVELOPMENT_CSV)

    df = df.loc[
        df["condition"] != "clean"
    ].copy()

    values = df[
        "high_ratio_after"
    ].to_numpy(dtype=float)

    if len(values) == 0:
        raise ValueError(
            "Development dataset has no noisy rows."
        )

    if not np.isfinite(values).all():
        raise ValueError(
            "Invalid development quality features."
        )

    return float(
        np.quantile(values, 0.80)
    )


@st.cache_data
def load_metadata():
    return get_metadata(
        Path(CACHE_PATH)
    )


@st.cache_data(show_spinner=False)
def load_ecg(ecg_id):
    metadata = load_metadata()

    selected = metadata.loc[
        metadata["ecg_id"] == ecg_id
    ]

    if selected.empty:
        raise ValueError(
            f"ECG ID {ecg_id} not found."
        )

    row = selected.iloc[0]

    signal = np.asarray(
        download_record(
            row,
            Path(CACHE_PATH),
        ),
        dtype=np.float32,
    )

    if signal.shape != (12, 1000):
        raise ValueError(
            f"Unexpected ECG shape: {signal.shape}"
        )

    return signal


# ==================================================
# CNN INFERENCE
# ==================================================

def predict_scores(model, signal):
    x = torch.from_numpy(
        np.asarray(
            signal,
            dtype=np.float32,
        )
    ).unsqueeze(0)

    with torch.no_grad():
        scores = torch.sigmoid(
            model(x)
        ).cpu().numpy()[0]

    return scores


def compute_confidence_risk(scores, thresholds):
    """
    Experiment 9B confidence-risk heuristic.

    Negative minimum normalized distance
    from a diagnostic decision threshold.

    Higher (less negative) means closer to
    at least one classification boundary.
    """

    margins = []

    for i, name in enumerate(CLASSES):
        t = threshold_value(
            thresholds,
            name,
        )

        margin = (
            abs(float(scores[i]) - t)
            / max(t, 1.0 - t)
        )

        margins.append(margin)

    return -float(min(margins))


def classify(model, signal, thresholds):
    """
    Preserve the validated inference path:
    filter -> features -> CNN -> decisions.
    """

    thresholds = normalize_thresholds(thresholds)

    filtered = apply_filter(
        signal,
        "combined",
    )

    features = extract_features(
        signal,
        filtered,
    )

    scores = predict_scores(
        model,
        filtered,
    )

    predictions = {
        name: int(
            scores[i] >= threshold_value(
                thresholds,
                name,
            )
        )
        for i, name in enumerate(CLASSES)
    }

    confidence_risk = compute_confidence_risk(
        scores,
        thresholds,
    )

    return (
        filtered,
        features,
        scores,
        predictions,
        confidence_risk,
    )


# ==================================================
# ECG VISUALIZATION
# ==================================================

def plot_ecg(signal, title):
    time = np.arange(
        signal.shape[1]
    ) / FS

    fig, axes = plt.subplots(
        12,
        1,
        figsize=(13, 15),
        sharex=True,
    )

    for i, ax in enumerate(axes):
        ax.plot(
            time,
            signal[i],
            linewidth=0.8,
            color="#2563eb",
        )

        ax.set_ylabel(
            LEAD_NAMES[i],
            rotation=0,
            labelpad=20,
            fontsize=10,
        )

        ax.grid(
            alpha=0.2,
        )

    axes[-1].set_xlabel(
        "Time (seconds)"
    )

    fig.suptitle(
        title,
        fontsize=15,
    )

    fig.tight_layout()

    return fig


# ==================================================
# SYNTHETIC ARTIFACT SIMULATION
# ==================================================

def simulate_artifact(
    clean,
    artifact,
    snr,
    ecg_id=None,
):
    if artifact == "clean":
        return clean.copy(), None

    kind_index = NOISE_TYPES.index(
        artifact
    )

    snr_index = SNR_LEVELS.index(
        snr
    )

    # Preserve the original PTB-XL seed rule.
    # Uploaded signals use a separate fixed seed.
    seed = (
        (
            int(ecg_id) * 100
            if ecg_id is not None
            else 12345600
        )
        + kind_index * 10
        + snr_index
    )

    noisy, achieved_snr = add_noise_at_snr(
        clean,
        artifact,
        float(snr),
        seed,
    )

    return noisy, achieved_snr


# ==================================================
# REPORT
# ==================================================

def build_research_report(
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
    return make_report(
        source_name=source_name,
        quality_score=quality_score,
        quality_threshold=quality_threshold,
        predictions=predictions,
        scores=scores,
        thresholds=thresholds,
        features=features,
        confidence_risk=confidence_risk,
        accepted=accepted,
    )


# ==================================================
# MAIN APPLICATION
# ==================================================

def main():

    st.title("🫀 CardioAgent")

    st.caption(
        "Quality-Aware Intelligent ECG Analysis "
        "Framework | Biomedical Engineering "
        "Research Prototype"
    )

    st.warning(
        "Research and educational use only. "
        "This application is not a medical device "
        "and must not be used for clinical diagnosis."
    )

    # ----------------------------------------------
    # INITIALIZATION
    # ----------------------------------------------

    try:
        model = load_model()

        thresholds = load_thresholds()

        quality_threshold = (
            calibrate_quality_threshold()
        )

    except Exception as error:
        st.error(
            f"Initialization failed: {error}"
        )
        st.stop()

    # ----------------------------------------------
    # SIDEBAR - INPUT
    # ----------------------------------------------

    st.sidebar.title("CardioAgent")

    st.sidebar.header("ECG Input")

    input_source = st.sidebar.radio(
        "Input source",
        [
            "PTB-XL dataset",
            "Upload ECG file",
        ],
    )

    ecg_id = None
    uploaded_file = None
    compatible_input = True

    if input_source == "PTB-XL dataset":

        metadata = load_metadata()

        fold = st.sidebar.selectbox(
            "PTB-XL fold",
            [10, 9],
            index=0,
        )

        selected_metadata = metadata.loc[
            metadata["strat_fold"] == fold
        ]

        ecg_ids = (
            selected_metadata["ecg_id"]
            .astype(int)
            .tolist()
        )

        ecg_id = st.sidebar.selectbox(
            "ECG recording ID",
            ecg_ids,
        )

    else:

        uploaded_file = st.sidebar.file_uploader(
            "Upload 12-lead ECG",
            type=["csv", "npy"],
        )

        st.sidebar.info(
            "Required format:\n\n"
            "- 12 ECG leads\n"
            "- 1,000 samples per lead\n"
            "- 100 Hz sampling rate\n"
            "- Standard lead order\n"
            "- Model-compatible signal scaling"
        )

        compatible_input = st.sidebar.checkbox(
            "I confirm that the sampling rate, "
            "lead order, and numerical signal "
            "representation are compatible "
            "with the CardioAgent model."
        )

    # ----------------------------------------------
    # SIDEBAR - ARTIFACTS
    # ----------------------------------------------

    st.sidebar.divider()

    st.sidebar.header(
        "Artifact Simulation"
    )

    artifact = st.sidebar.selectbox(
        "ECG condition",
        [
            "clean",
            "baseline",
            "muscle",
            "high_frequency",
        ],
    )

    snr = st.sidebar.selectbox(
        "Target SNR (dB)",
        SNR_LEVELS,
        index=1,
        disabled=(artifact == "clean"),
    )

    st.sidebar.divider()

    analyze = st.sidebar.button(
        "Analyze ECG",
        type="primary",
        use_container_width=True,
    )

    st.sidebar.caption(
        "Frozen quality threshold: "
        f"{quality_threshold:.6f}"
    )

    # ----------------------------------------------
    # WAIT FOR ANALYSIS
    # ----------------------------------------------

    request_key = (
        input_source, ecg_id, artifact, snr,
        uploaded_file.name if uploaded_file else None,
        uploaded_file.size if uploaded_file else None,
        compatible_input
    )
    if analyze:
        st.session_state["last_analysis_request"] = request_key
    analyze = analyze or (
        st.session_state.get("last_analysis_request") == request_key
    )

    if not analyze:
        st.info(
            "Select a PTB-XL recording or upload "
            "a compatible ECG file, then click "
            "'Analyze ECG'."
        )
        return

    # ----------------------------------------------
    # VALIDATE INPUT
    # ----------------------------------------------

    if input_source == "Upload ECG file":

        if uploaded_file is None:
            st.error(
                "Please upload a CSV or NPY ECG file."
            )
            return

        if not compatible_input:
            st.error(
                "Please confirm the sampling rate, "
                "lead order, and signal scaling."
            )
            return

    # ----------------------------------------------
    # LOAD AND PROCESS
    # ----------------------------------------------

    try:

        analysis_start = time.perf_counter()
        with st.spinner("Processing ECG..."):

            if input_source == "Upload ECG file":

                clean = load_uploaded_ecg(
                    uploaded_file
                )

                source_name = uploaded_file.name

            else:

                clean = load_ecg(
                    int(ecg_id)
                )

                source_name = (
                    f"PTBXL_ECG_{ecg_id}"
                )

            signal, achieved_snr = simulate_artifact(
                clean,
                artifact,
                snr,
                ecg_id=ecg_id,
            )

            (
                filtered,
                features,
                scores,
                predictions,
                confidence_risk,
            ) = classify(
                model,
                signal,
                thresholds,
            )

    except Exception as error:
        st.error(
            f"ECG analysis failed: {error}"
        )
        return

    # ----------------------------------------------
    # QUALITY DECISION
    # ----------------------------------------------

    analysis_elapsed = time.perf_counter() - analysis_start
    quality_score = float(
        features["high_ratio_after"]
    )

    quality_pass = (
        quality_score <= quality_threshold
    )

    decision = (
        "ACCEPT"
        if quality_pass
        else "ABSTAIN"
    )

    st.subheader(
        "Signal Reliability Assessment"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Quality decision",
        decision,
    )

    col2.metric(
        "Residual high-frequency ratio",
        f"{quality_score:.6f}",
    )

    col3.metric(
        "Frozen quality threshold",
        f"{quality_threshold:.6f}",
    )

    if quality_pass:

        st.success(
            "ACCEPT: This ECG satisfies the "
            "development-calibrated quality "
            "criterion. Classification outputs "
            "may be displayed for research use. "
            "Acceptance does not guarantee "
            "prediction correctness."
        )

    else:

        st.error(
            "ABSTAIN: Residual high-frequency "
            "energy exceeds the calibrated "
            "quality threshold. Diagnostic "
            "decisions are withheld."
        )

    st.caption(
        "Quality-only selective prediction. "
        "CNN uncertainty is calculated separately."
    )

    if achieved_snr is not None:

        st.write(
            f"**Simulated artifact:** {artifact} | "
            f"Target SNR: {snr} dB | "
            f"Achieved SNR: {achieved_snr:.2f} dB"
        )

    # ----------------------------------------------
    # DOWNLOAD REPORT
    # ----------------------------------------------

    try:

        report_json = build_research_report(
            source_name=source_name,
            quality_score=quality_score,
            quality_threshold=quality_threshold,
            predictions=predictions,
            scores=scores,
            thresholds=thresholds,
            features=features,
            confidence_risk=confidence_risk,
            accepted=quality_pass,
        )

        st.download_button(
            label="Download ECG Research Report",
            data=report_json,
            file_name="cardioagent_ecg_report.json",
            mime="application/json",
            use_container_width=True,
        )

    except Exception as error:

        st.warning(
            f"Report generation failed: {error}"
        )


    # ----------------------------------------------
    # PDF RESEARCH REPORT
    # ----------------------------------------------

    try:
        pdf_bytes = generate_ecg_pdf(
            source_name=source_name,
            signal=signal,
            quality_score=quality_score,
            quality_threshold=quality_threshold,
            accepted=quality_pass,
            scores=scores,
            predictions=predictions,
            thresholds=thresholds,
            features=features,
            confidence_risk=confidence_risk,
            artifact=artifact,
            achieved_snr=achieved_snr,
        )

        st.download_button(
            label="Download Professional ECG PDF Report",
            data=pdf_bytes,
            file_name="cardioagent_ecg_report.pdf",
            mime="application/pdf",
            use_container_width=True,
        )

    except Exception as error:
        st.warning(
            f"PDF report generation failed: {error}"
        )



    # CARDIOAGENT_FINAL_RELEASE
    from final_intelligence import render_final_dashboard

    render_final_dashboard(
        model=model,
        signal=signal,
        filtered=filtered,
        scores=scores,
        predictions=predictions,
        thresholds=thresholds,
        quality_score=quality_score,
        quality_threshold=quality_threshold,
        quality_pass=quality_pass,
        confidence_risk=confidence_risk,
        model_path=MODEL_PATH,
        elapsed=analysis_elapsed
    )

if __name__ == "__main__":
    main()
