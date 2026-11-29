
import time
import numpy as np
import pandas as pd
import torch
import streamlit as st
import matplotlib.pyplot as plt

from scipy.signal import welch, find_peaks

LEADS = [
    "I", "II", "III", "aVR", "aVL", "aVF",
    "V1", "V2", "V3", "V4", "V5", "V6"
]

CLASSES = ["NORM", "MI", "STTC", "CD", "HYP"]


def explain_ecg(model, signal, index):
    model.eval()
    x = torch.tensor(
        np.asarray(signal, dtype=np.float32)
    ).unsqueeze(0).requires_grad_(True)

    with torch.enable_grad():
        features = model.features(x)
        logits = model.head(features)

        gf, gx = torch.autograd.grad(
            logits[0, index], (features, x)
        )

        weights = gf.mean(dim=2, keepdim=True)
        cam = torch.relu(
            (weights * features).sum(dim=1)
        )

        cam = torch.nn.functional.interpolate(
            cam.unsqueeze(1),
            size=x.shape[-1],
            mode="linear",
            align_corners=False
        ).flatten()

        cam = cam.detach().cpu().numpy()
        cam /= max(float(cam.max()), 1e-12)

        importance = gx.abs().mean(dim=2)
        importance = importance.detach().cpu().numpy()[0]
        importance /= max(float(importance.sum()), 1e-12)

    return cam, importance


def estimate_heart_rate(signal, fs=100):
    y = np.asarray(signal[1], dtype=float)
    y = y - np.median(y)

    if np.std(y) < 1e-4:
        return None, np.array([], dtype=int)

    peaks, _ = find_peaks(
        np.abs(y),
        distance=int(0.30 * fs),
        prominence=max(0.8 * np.std(y), 1e-5)
    )

    if len(peaks) < 4:
        return None, peaks

    rr = np.diff(peaks) / fs
    median_rr = np.median(rr)

    if not 0.30 <= median_rr <= 2.0:
        return None, peaks

    if np.std(rr) / max(np.mean(rr), 1e-8) > 0.25:
        return None, peaks

    return float(60 / median_rr), peaks


def waveform_figure(signal, filtered):
    t = np.arange(signal.shape[1]) / 100
    fig, axes = plt.subplots(
        6, 2, figsize=(14, 11), sharex=True
    )

    for i, ax in enumerate(axes.flat):
        ax.plot(
            t, signal[i],
            color="#94a3b8", lw=0.7,
            label="Original"
        )
        ax.plot(
            t, filtered[i],
            color="#2563eb", lw=0.8,
            label="Filtered"
        )
        ax.set_title(LEADS[i])
        ax.grid(alpha=0.15)

    axes.flat[0].legend(fontsize=8)
    fig.supxlabel("Time (seconds)")
    fig.supylabel("Normalized amplitude")
    fig.tight_layout()
    return fig


def spectrum_figure(signal, filtered):
    f, p1 = welch(
        signal, fs=100, nperseg=500, axis=1
    )
    _, p2 = welch(
        filtered, fs=100, nperseg=500, axis=1
    )

    fig, ax = plt.subplots(figsize=(10, 3.5))

    ax.semilogy(
        f, np.maximum(np.mean(p1, axis=0), 1e-15),
        label="Original"
    )
    ax.semilogy(
        f, np.maximum(np.mean(p2, axis=0), 1e-15),
        label="Filtered"
    )

    ax.axvline(0.5, linestyle="--", color="gray")
    ax.axvline(35, linestyle="--", color="gray")
    ax.set_xlabel("Frequency (Hz)")
    ax.set_ylabel("Mean PSD")
    ax.legend()
    ax.grid(alpha=0.2)
    fig.tight_layout()
    return fig


def attribution_figure(signal, cam, importance, target):
    t = np.arange(1000) / 100
    fig, axes = plt.subplots(2, 1, figsize=(11, 5))

    axes[0].plot(t, signal[1], lw=0.8)

    for i in range(0, 1000, 10):
        axes[0].axvspan(
            i / 100, (i + 10) / 100,
            color="red", alpha=float(cam[i]) * 0.4
        )

    axes[0].set_title(
        target + " - Global temporal Grad-CAM"
    )
    axes[0].set_ylabel("Lead II reference")
    axes[0].set_xlabel("Time (seconds)")

    axes[1].bar(
        LEADS, importance * 100, color="#0d9488"
    )
    axes[1].set_ylabel("Relative sensitivity (%)")
    axes[1].set_title("Input-gradient sensitivity")
    fig.tight_layout()
    return fig


def render_final_dashboard(
    model, signal, filtered, scores,
    predictions, thresholds, quality_score,
    quality_threshold, quality_pass,
    confidence_risk, model_path, elapsed
):
    st.header("CardioAgent Intelligence Dashboard")

    flat = [
        LEADS[i] for i in range(12)
        if np.std(signal[i]) < 1e-4
    ]

    if flat:
        st.warning(
            "Nearly flat leads detected: " +
            ", ".join(flat) +
            ". Additional warning only; the evaluated "
            "quality gate remains unchanged."
        )

    a, b, c = st.columns(3)
    a.metric("ECG leads", 12)
    b.metric("Recording duration", "10 s")
    c.metric("Analysis computation", f"{elapsed:.3f} s")

    st.caption(
        "Model: " + str(model_path) +
        " | Sampling rate: 100 Hz"
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "ECG signals",
        "Spectral analysis",
        "AI classification",
        "Agent reasoning"
    ])

    with tab1:
        fig = waveform_figure(signal, filtered)
        st.pyplot(fig)
        plt.close(fig)

        if quality_pass and not flat:
            hr, peaks = estimate_heart_rate(filtered)

            if hr is not None:
                st.metric(
                    "Experimental heart-rate estimate",
                    f"{hr:.1f} bpm"
                )
                t = np.arange(1000) / 100
                fig, ax = plt.subplots(figsize=(10, 2.5))
                ax.plot(t, filtered[1], lw=0.8)
                ax.scatter(
                    t[peaks], filtered[1, peaks],
                    color="red", s=18
                )
                ax.set_title("Lead II candidate peaks")
                ax.set_xlabel("Time (seconds)")
                st.pyplot(fig)
                plt.close(fig)
            else:
                st.info("Reliable peak estimate unavailable.")

        st.caption(
            "Heart rate is an exploratory peak-detection "
            "estimate, not a validated QRS detector."
        )

    with tab2:
        fig = spectrum_figure(signal, filtered)
        st.pyplot(fig)
        plt.close(fig)
        st.caption(
            "Welch PSD averaged across all 12 leads. "
            "This visualization is separate from the "
            "calibrated quality decision."
        )

    with tab3:
        if quality_pass:
            st.dataframe(pd.DataFrame([
                {
                    "Class": name,
                    "Score": float(scores[i]),
                    "Threshold": float(thresholds[name]),
                    "Positive": bool(predictions[name])
                }
                for i, name in enumerate(CLASSES)
            ]), use_container_width=True)

            st.caption(
                "Sigmoid model scores are not necessarily "
                "calibrated clinical probabilities."
            )

            st.subheader("Explainable AI")

            explanation_tabs = st.tabs(CLASSES)

            for i, tab in enumerate(explanation_tabs):
                with tab:
                    try:
                        cam, importance = explain_ecg(
                            model, filtered, i
                        )
                        fig = attribution_figure(
                            filtered, cam, importance,
                            CLASSES[i]
                        )
                        st.pyplot(fig)
                        plt.close(fig)

                        if not np.any(cam):
                            st.info(
                                "No positive Grad-CAM "
                                "activation for this output."
                            )

                    except Exception as error:
                        st.warning(
                            "Attribution unavailable: " +
                            str(error)
                        )

            st.caption(
                "Grad-CAM is coarse and global across "
                "leads. Lead II is a temporal reference. "
                "Gradient sensitivity is not clinical "
                "importance or proof of pathology."
            )

        else:
            st.warning(
                "Classification and explanations withheld "
                "by the quality controller."
            )

    with tab4:
        st.subheader("Automated decision trace")

        trace = [
            "Compatible ECG input received.",
            "Combined Butterworth filtering applied.",
            "CNN inference and quality features computed.",
            f"Residual HF ratio: {quality_score:.6f}",
            f"Quality threshold: {quality_threshold:.6f}",
            "Decision: " +
            ("ACCEPT" if quality_pass else "ABSTAIN")
        ]

        if quality_pass:
            positives = [
                name for name in CLASSES
                if predictions[name]
            ]

            trace.append(
                "Model-positive categories: " +
                (", ".join(positives) if positives
                 else "None above threshold")
            )

            trace.append(
                "Research findings require professional "
                "interpretation."
            )
        else:
            trace.append(
                "Classification withheld. Consider "
                "reacquiring a better-quality recording."
            )

        for i, item in enumerate(trace, 1):
            st.write(f"{i}. {item}")

        st.caption(
            "Rule-based agent reasoning; not autonomous "
            "clinical diagnosis. Quality acceptance does "
            "not guarantee prediction correctness."
        )
