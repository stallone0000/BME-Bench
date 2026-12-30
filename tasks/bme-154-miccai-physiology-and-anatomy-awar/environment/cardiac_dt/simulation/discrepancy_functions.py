"""ECG waveform discrepancy and clinical QRS-ST-T phenotype extraction utilities."""

import numpy as np


def calculate_lead_pcc(lead_1, lead_2):
    a = np.asarray(lead_1, dtype=np.float64)
    b = np.asarray(lead_2, dtype=np.float64)
    n = min(a.shape[0], b.shape[0])
    a, b = a[:n], b[:n]
    sa, sb = np.std(a), np.std(b)
    if sa < 1e-12 or sb < 1e-12:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def calculate_ecg_pcc(ecg_1, ecg_2):
    return np.array([calculate_lead_pcc(ecg_1[l], ecg_2[l]) for l in range(ecg_1.shape[0])], dtype=np.float64)


def calculate_ecg_nrmse(ecg_pred, ecg_ref):
    num = float(np.linalg.norm(ecg_pred - ecg_ref))
    den = float(np.linalg.norm(ecg_ref)) + 1e-12
    return num / den


def extract_qrst_phenotypes(ecg, qrs_end_ms=145):
    """Extract per-lead QRS peak, ST amplitude (J+60 ms), T-peak amplitude, and T polarity."""
    n_leads, t_len = ecg.shape
    j_idx = min(int(qrs_end_ms), t_len - 2)
    l_idx = min(j_idx + 60, t_len - 1)
    qrs_max = np.max(ecg[:, :j_idx], axis=1)
    qrs_min = np.min(ecg[:, :j_idx], axis=1)
    st_amp = ecg[:, l_idx]
    st_seg = ecg[:, j_idx:]
    t_idx = np.argmax(np.abs(st_seg), axis=1)
    t_peak = st_seg[np.arange(n_leads), t_idx]
    t_min = np.min(st_seg, axis=1)
    t_max = np.abs(np.max(st_seg, axis=1))
    t_pol = (t_max + t_min) / (np.maximum(np.abs(t_max), np.abs(t_min)) + 1e-12)
    return {
        "qrs_max": qrs_max,
        "qrs_min": qrs_min,
        "st_amp": st_amp,
        "t_peak": t_peak,
        "t_polarity": t_pol,
    }
