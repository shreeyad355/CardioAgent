# CardioAgent

## Quality-Aware Biomedical AI Agent for 12-Lead ECG Analysis

CardioAgent is a biomedical engineering research prototype
for automated cardiovascular abnormality classification,
signal quality assessment and explainable AI.

## Key Features

- 12-lead ECG visualization
- CSV and NPY ECG input
- PTB-XL dataset integration
- Digital ECG filtering
- Multilabel 1D CNN classification
- Class-specific diagnostic thresholds
- Quality-aware ACCEPT and ABSTAIN decisions
- Frequency-domain spectral analysis
- Grad-CAM visualization
- Lead-wise input gradient sensitivity
- Intelligent decision trace
- PDF and JSON report generation

## Diagnostic Categories

- NORM: Normal ECG
- MI: Myocardial infarction
- STTC: ST/T changes
- CD: Conduction disturbance
- HYP: Hypertrophy

## Dataset

PTB-XL v1.0.3, PhysioNet

https://physionet.org/content/ptb-xl/1.0.3/

Training records: 17,418
Validation records: 2,183
Reserved test records: 2,198

## Research Results

- Best validation macro AUROC: 0.9139
- Best validation macro F1: 0.7082
- Clean robustness subset macro AUROC: 0.9122
- Clean robustness subset macro F1: 0.7182
- Severe simulated muscle noise macro AUROC: 0.9022
- Severe simulated muscle noise macro F1: 0.6981
- Computational consistency: 100% decision agreement
  across 3,000 evaluated ECG conditions

Robustness experiments used 300 ECG recordings under
10 clean and simulated artifact conditions.

## Technology Stack

Python, PyTorch, Streamlit, SciPy, NumPy, Pandas,
WFDB, Matplotlib, Scikit-learn and ReportLab.

## Installation

pip install -r requirements.txt

streamlit run app.py

## Limitations

This prototype has not undergone prospective clinical
validation or regulatory approval.

Model scores are not calibrated clinical probabilities.
Signal quality acceptance does not guarantee diagnostic
correctness.

## Disclaimer

For research and educational purposes only.
Not intended for clinical diagnosis or treatment decisions.

## Dataset Attribution

Wagner et al., PTB-XL, a large publicly available
electrocardiography dataset.

Scientific Data, 2020.
https://doi.org/10.1038/s41597-020-0495-6
