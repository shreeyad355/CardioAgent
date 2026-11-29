
"""
CardioAgent - Milestone 12
Professional ECG Research PDF Report

Uses existing inference results.
Does not modify or rerun the CNN or quality controller.
"""

from io import BytesIO
from datetime import datetime, timezone
from xml.sax.saxutils import escape

import numpy as np
import matplotlib.pyplot as plt

from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
    Image,
    KeepTogether,
)
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import inch


LEADS = [
    "I", "II", "III",
    "aVR", "aVL", "aVF",
    "V1", "V2", "V3",
    "V4", "V5", "V6",
]

CLASSES = [
    "NORM", "MI", "STTC", "CD", "HYP"
]

DESCRIPTIONS = {
    "NORM": "Normal ECG superclass",
    "MI": "Myocardial infarction",
    "STTC": "ST/T changes",
    "CD": "Conduction disturbance",
    "HYP": "Hypertrophy",
}


def _fmt(value, decimals=5):
    return f"{float(value):.{decimals}f}"


def _threshold(thresholds, name):
    if isinstance(thresholds, dict):
        return float(thresholds[name])

    return float(
        np.asarray(thresholds).reshape(-1)[
            CLASSES.index(name)
        ]
    )


def create_waveform_image(signal, fs=100):
    """
    Render all 12 leads into an in-memory PNG.
    """

    signal = np.asarray(signal, dtype=float)

    if signal.shape != (12, 1000):
        raise ValueError(
            f"Expected (12, 1000), got {signal.shape}"
        )

    if not np.isfinite(signal).all():
        raise ValueError(
            "ECG contains non-finite values."
        )

    time = np.arange(1000) / fs

    fig, axes = plt.subplots(
        12,
        1,
        figsize=(11, 11),
        sharex=True,
    )

    for i, ax in enumerate(axes):
        ax.plot(
            time,
            signal[i],
            color="#1d4ed8",
            linewidth=0.7,
        )

        ax.set_ylabel(
            LEADS[i],
            rotation=0,
            labelpad=18,
            fontsize=8,
        )

        ax.grid(
            alpha=0.18,
            linewidth=0.5,
        )

        ax.tick_params(
            labelsize=7,
        )

    axes[-1].set_xlabel(
        "Time (seconds)",
        fontsize=9,
    )

    fig.tight_layout()

    image_buffer = BytesIO()

    fig.savefig(
        image_buffer,
        format="png",
        dpi=150,
        bbox_inches="tight",
        facecolor="white",
    )

    plt.close(fig)

    image_buffer.seek(0)
    return image_buffer


def generate_ecg_pdf(
    source_name,
    signal,
    quality_score,
    quality_threshold,
    accepted,
    scores,
    predictions,
    thresholds,
    features,
    confidence_risk,
    artifact="clean",
    achieved_snr=None,
):
    """
    Return PDF bytes.

    Classification decisions are withheld
    when the quality gate abstains.
    """

    output = BytesIO()

    doc = SimpleDocTemplate(
        output,
        pagesize=A4,
        rightMargin=38,
        leftMargin=38,
        topMargin=42,
        bottomMargin=42,
        title="CardioAgent ECG Research Report",
        author="CardioAgent Research Prototype",
    )

    styles = getSampleStyleSheet()

    styles.add(
        ParagraphStyle(
            name="CA_Title",
            parent=styles["Title"],
            fontSize=19,
            leading=24,
            textColor=colors.HexColor("#15345B"),
            alignment=TA_CENTER,
            spaceAfter=10,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CA_Section",
            parent=styles["Heading2"],
            fontSize=11,
            leading=15,
            textColor=colors.HexColor("#15345B"),
            spaceBefore=12,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CA_Body",
            parent=styles["BodyText"],
            fontSize=8.5,
            leading=12,
            spaceAfter=7,
        )
    )

    styles.add(
        ParagraphStyle(
            name="CA_Small",
            parent=styles["BodyText"],
            fontSize=7.5,
            leading=10,
        )
    )

    story = []

    def para(text, style="CA_Body"):
        return Paragraph(
            escape(str(text)),
            styles[style],
        )

    def section(title):
        story.append(
            para(title, "CA_Section")
        )

    def add_table(rows, widths=None):
        safe_rows = [
            [
                para(cell, "CA_Small")
                for cell in row
            ]
            for row in rows
        ]

        table = Table(
            safe_rows,
            colWidths=widths,
            repeatRows=1,
            hAlign="LEFT",
        )

        table.setStyle(
            TableStyle([
                (
                    "BACKGROUND",
                    (0, 0),
                    (-1, 0),
                    colors.HexColor("#E8EFF8"),
                ),
                (
                    "GRID",
                    (0, 0),
                    (-1, -1),
                    0.35,
                    colors.HexColor("#D6DEE8"),
                ),
                (
                    "VALIGN",
                    (0, 0),
                    (-1, -1),
                    "TOP",
                ),
                (
                    "LEFTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "RIGHTPADDING",
                    (0, 0),
                    (-1, -1),
                    7,
                ),
                (
                    "TOPPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
                (
                    "BOTTOMPADDING",
                    (0, 0),
                    (-1, -1),
                    6,
                ),
            ])
        )

        story.append(table)

    # -----------------------------------------
    # HEADER
    # -----------------------------------------

    story.append(
        para(
            "CardioAgent",
            "CA_Title",
        )
    )

    story.append(
        para(
            "Quality-Aware Intelligent ECG "
            "Analysis Framework",
        )
    )

    story.append(
        para(
            "Experimental Biomedical Engineering "
            "Research Report",
        )
    )

    story.append(
        Spacer(1, 9)
    )

    generated = datetime.now(
        timezone.utc
    ).strftime("%Y-%m-%d %H:%M:%S UTC")

    section("1. Recording Information")

    add_table([
        ["Parameter", "Value"],
        ["Source", source_name],
        ["Report generated", generated],
        ["Sampling frequency", "100 Hz"],
        ["Recording duration", "10 seconds"],
        ["Number of leads", "12"],
        ["Signal condition", artifact],
        [
            "Achieved simulated SNR",
            (
                f"{float(achieved_snr):.2f} dB"
                if achieved_snr is not None
                else "Not applicable"
            ),
        ],
    ], [180, 335])

    # -----------------------------------------
    # QUALITY ASSESSMENT
    # -----------------------------------------

    section("2. Signal Quality Assessment")

    decision = (
        "ACCEPT" if accepted
        else "ABSTAIN"
    )

    add_table([
        ["Quality metric", "Result"],
        ["Controller decision", decision],
        [
            "Residual high-frequency ratio",
            _fmt(quality_score, 7),
        ],
        [
            "Frozen quality threshold",
            _fmt(quality_threshold, 7),
        ],
        [
            "CNN uncertainty heuristic",
            _fmt(confidence_risk, 7),
        ],
    ], [260, 255])

    story.append(
        Spacer(1, 8)
    )

    if accepted:
        story.append(
            para(
                "The recording satisfies the "
                "development-calibrated quality "
                "criterion. This does not guarantee "
                "classification correctness."
            )
        )
    else:
        story.append(
            para(
                "The quality controller abstained. "
                "Diagnostic classifications are "
                "withheld because the residual "
                "high-frequency ratio exceeds "
                "the frozen threshold."
            )
        )

    # -----------------------------------------
    # CLASSIFICATION
    # -----------------------------------------

    section("3. CNN Classification Results")

    if accepted:

        rows = [[
            "Class",
            "Description",
            "Score",
            "Threshold",
            "Decision",
        ]]

        for i, name in enumerate(CLASSES):
            rows.append([
                name,
                DESCRIPTIONS[name],
                _fmt(scores[i], 4),
                _fmt(
                    _threshold(
                        thresholds, name
                    ),
                    4,
                ),
                (
                    "Positive"
                    if predictions[name]
                    else "Negative"
                ),
            ])

        add_table(
            rows,
            [52, 180, 73, 82, 128],
        )

        story.append(
            Spacer(1, 7)
        )

        story.append(
            para(
                "The CNN uses multi-label "
                "classification. Scores are "
                "experimental sigmoid outputs "
                "and are not validated clinical "
                "probabilities."
            )
        )

    else:
        story.append(
            para(
                "No diagnostic classification "
                "decisions are reported because "
                "the quality controller abstained."
            )
        )

    # -----------------------------------------
    # SIGNAL FEATURES
    # -----------------------------------------

    section("4. Signal Quality Features")

    feature_rows = [[
        "Feature",
        "Measured value",
    ]]

    for key, value in features.items():
        feature_rows.append([
            str(key),
            _fmt(value, 7),
        ])

    add_table(
        feature_rows,
        [290, 225],
    )

    # -----------------------------------------
    # ECG WAVEFORMS
    # -----------------------------------------

    section("5. Twelve-Lead ECG Waveforms")

    image_buffer = create_waveform_image(
        signal,
        fs=100,
    )

    waveform_image = Image(
        image_buffer,
        width=490,
        height=490,
        kind="proportional",
    )

    story.append(waveform_image)

    story.append(
        para(
            "Waveforms are displayed in the "
            "numerical representation provided "
            "to the model. No physical amplitude "
            "unit is asserted.",
            "CA_Small",
        )
    )

    # -----------------------------------------
    # LIMITATIONS
    # -----------------------------------------

    section("6. Interpretation and Limitations")

    limitations = [
        "This is a research-only prototype, "
        "not a clinically approved medical device.",

        "The quality gate evaluates residual "
        "high-frequency energy and does not "
        "detect all possible ECG artifacts.",

        "The CNN was evaluated using PTB-XL "
        "recordings and simulated noise. "
        "External clinical validation has "
        "not been completed.",

        "A quality ACCEPT decision does not "
        "guarantee diagnostic correctness.",

        "Uploaded ECGs require independently "
        "verified sampling rate, lead order, "
        "and compatible signal scaling.",
    ]

    for item in limitations:
        story.append(
            para("- " + item)
        )

    story.append(
        Spacer(1, 10)
    )

    story.append(
        para(
            "CardioAgent | Biomedical Engineering "
            "Research Prototype",
            "CA_Small",
        )
    )

    # -----------------------------------------
    # BUILD PDF
    # -----------------------------------------

    def add_footer(canvas, document):
        canvas.saveState()

        canvas.setFont(
            "Helvetica",
            7,
        )

        canvas.setFillColor(
            colors.grey
        )

        canvas.drawString(
            38,
            25,
            "CardioAgent - Research Use Only",
        )

        canvas.drawRightString(
            A4[0] - 38,
            25,
            f"Page {document.page}",
        )

        canvas.restoreState()

    doc.build(
        story,
        onFirstPage=add_footer,
        onLaterPages=add_footer,
    )

    output.seek(0)

    return output.getvalue()
