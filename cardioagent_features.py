"""Optional PTB-XL browser, reference annotations and exploratory ECG measurements.
Research use only. Not a validated diagnostic or measurement device.
"""
from io import BytesIO
import ast
import numpy as np
import pandas as pd
import streamlit as st
from scipy.signal import find_peaks, butter, sosfiltfilt

BASE = 'https://physionet.org/files/ptb-xl/1.0.3'

@st.cache_data(ttl=86400, show_spinner=False)
def metadata():
    db = pd.read_csv(f'{BASE}/ptbxl_database.csv')
    scp = pd.read_csv(f'{BASE}/scp_statements.csv', index_col=0)
    return db, scp

def superclasses(codes, scp):
    try:
        codes = ast.literal_eval(codes) if isinstance(codes, str) else codes
        if not isinstance(codes, dict): return []
        return sorted({str(scp.loc[k, 'diagnostic_class']) for k in codes
                       if k in scp.index and pd.notna(scp.loc[k, 'diagnostic_class'])})
    except (ValueError, SyntaxError, TypeError, KeyError):
        return []

def browser():
    """Render metadata-driven browsing; returns chosen record ID or None."""
    st.sidebar.divider()
    st.sidebar.subheader('Dataset browser')
    try:
        db, scp = indexed_metadata()
    except Exception as e:
        st.sidebar.warning(f'Metadata unavailable: {e}')
        return None
    st.sidebar.caption(f'{len(db):,} indexed ECG records (not all downloaded)')
    category = st.sidebar.selectbox('Diagnostic superclass', ['All', 'NORM', 'MI', 'STTC', 'CD', 'HYP'])
    search = st.sidebar.text_input('Search ECG ID (optional)', placeholder='e.g. 00001')
    subset = db
    if category != 'All':
        # Cache derived superclass membership for fast reruns.
        subset = db.loc[db['superclasses'].map(lambda x: category in x)]
    if search.strip():
        subset = subset.loc[subset['ecg_id'].astype(str).str.zfill(5).str.contains(search.strip(), regex=False)]
    st.sidebar.caption(f'{len(subset):,} matching ECGs')
    ids = subset['ecg_id'].astype(int).tolist()[:150]
    if not ids:
        st.sidebar.info('No matching IDs. Adjust the filters.')
        return None
    chosen = st.sidebar.selectbox('Select a record (first 150 matches)', ids,
                                  format_func=lambda x: f'{x:05d}')
    return f'{chosen:05d}'

@st.cache_data(ttl=86400, show_spinner=False)
def indexed_metadata():
    db, scp = metadata()
    db = db.copy()
    db['superclasses'] = db['scp_codes'].map(lambda x: superclasses(x, scp))
    return db, scp

def render_reference(record_id):
    st.subheader('Dataset reference annotations')
    try:
        db, scp = indexed_metadata()
        match = db.loc[db['ecg_id'] == int(record_id)]
        if match.empty:
            st.warning('Record ID not found in metadata index.')
            return
        row = match.iloc[0]
        c1, c2, c3 = st.columns(3)
        c1.metric('ECG ID', f'{int(row.ecg_id):05d}')
        c2.metric('Age', str(row['age']) if pd.notna(row.get('age')) else 'Unavailable')
        c3.metric('Reference classes', ', '.join(row['superclasses']) or 'Not mapped')
        codes = ast.literal_eval(row['scp_codes']) if isinstance(row['scp_codes'], str) else row['scp_codes']
        st.write('**SCP codes (dataset labels, NOT model predictions):**', codes)
        if 'report' in row.index and pd.notna(row['report']):
            st.write('**Original report text:**', str(row['report']))
        for field in ('baseline_drift', 'static_noise', 'burst_noise', 'electrodes_problems'):
            if field in row.index and pd.notna(row[field]):
                st.caption(f'{field}: {row[field]}')
    except Exception as e:
        st.warning(f'Could not display reference annotations: {e}')

def render_measurements(signal, fs, names):
    st.subheader('Exploratory ECG measurements')
    st.caption('Experimental R-peak estimation on lead II only. Not validated for abnormal rhythms, inverted complexes or clinical use.')
    if 'II' not in names:
        st.warning('Lead II is unavailable.')
        return
    x = np.asarray(signal[:, names.index('II')], dtype=float)
    if len(x) < fs * 3 or not np.isfinite(x).all():
        st.warning('Insufficient or invalid signal for heart-rate estimation.')
        return
    try:
        sos = butter(2, [5, min(20, fs * .4)], btype='bandpass', fs=fs, output='sos')
        filtered = sosfiltfilt(sos, x)
        # R-wave polarity can vary; absolute peaks provide a simple initial heuristic.
        envelope = np.abs(filtered)
        prominence = max(float(np.std(envelope) * 1.5), 0.03)
        peaks, _ = find_peaks(envelope, distance=int(.3 * fs), prominence=prominence)
        rr = np.diff(peaks) / fs
        rr = rr[(rr >= .3) & (rr <= 2.0)]
        if len(rr) < 2:
            st.warning('Could not confidently estimate beats; no heart rate reported.')
            return
        bpm = 60.0 / np.median(rr)
        if not (30 <= bpm <= 200):
            st.warning('Implausible estimate; measurement withheld.')
            return
        a, b, c = st.columns(3)
        a.metric('Estimated heart rate', f'{bpm:.0f} BPM')
        b.metric('Median RR', f'{np.median(rr)*1000:.0f} ms')
        c.metric('Candidate R-peaks', len(peaks))
        st.caption('Peaks may include artifacts or miss beats. Review against the waveform before interpreting. 10 seconds is insufficient for standard long-term HRV.')
        with st.expander('R-peak timestamps'):
            st.write(np.round(peaks / fs, 3).tolist())
    except Exception as e:
        st.warning(f'Measurement unavailable: {e}')
