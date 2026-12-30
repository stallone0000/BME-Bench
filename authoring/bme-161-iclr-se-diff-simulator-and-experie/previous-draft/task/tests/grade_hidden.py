#!/usr/bin/env python3
"""Hidden Dual-Lock Clinical & Physical Verifier for 12-Lead Physics-Informed ECG Engine."""
import argparse
import inspect
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import butter, filtfilt, find_peaks

FS = 204.8
N_SAMPLES = 2048
CYCLE_LEN = 165
R_IDX = 62
LEAD_NAMES = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]
LEAD_IDX = {name: i for i, name in enumerate(LEAD_NAMES)}
FRONTAL_IDENTITIES = [
    ("I", "II", "III", 1.0, -1.0),
    ("II", "I", "III", 1.0, 1.0),
    ("III", "II", "I", 1.0, -1.0),
    ("aVR", "I", "II", -0.5, -0.5),
    ("aVL", "I", "III", 0.5, -0.5),
    ("aVF", "II", "III", 0.5, 0.5),
]
CLASSES = [
    "sinus_rhythm", "sinus_bradycardia", "sinus_tachycardia", "first_degree_av_block",
    "anteroseptal_stemi", "inferior_stemi", "lbbb", "rbbb", "long_qt", "hyperkalemia",
    "ischemia_t_inversion", "lvh", "atrial_fibrillation",
]


class ClinicalECGEncoder(nn.Module):
    def __init__(self, embed_dim: int = 64, n_classes: int = 13):
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv1d(12, 48, kernel_size=9, stride=2, padding=4),
            nn.BatchNorm1d(48),
            nn.SiLU(),
        )
        self.stage1 = self._make_stage(48, 64, stride=2)
        self.stage2 = self._make_stage(64, 96, stride=2)
        self.stage3 = self._make_stage(96, 128, stride=2)
        self.stage4 = self._make_stage(128, 128, stride=2)
        self.head = nn.Sequential(nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, embed_dim))
        self.cls_head = nn.Linear(128, n_classes)

    def _make_stage(self, c_in, c_out, stride):
        return nn.Sequential(
            nn.Conv1d(c_in, c_out, kernel_size=5, stride=stride, padding=2),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
            nn.Conv1d(c_out, c_out, kernel_size=5, stride=1, padding=2),
            nn.BatchNorm1d(c_out),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor):
        h = self.stage4(self.stage3(self.stage2(self.stage1(self.stem(x)))))
        feat = torch.cat([h.mean(dim=-1), h.amax(dim=-1)], dim=-1)
        return F.normalize(self.head(feat), dim=-1), self.cls_head(h.mean(dim=-1))


def wrap_angle(a):
    return (a + np.pi) % (2.0 * np.pi) - np.pi


def detect_r_peaks_12lead(ecg: np.ndarray, fs: float = FS):
    b, a = butter(3, [5.0 / (0.5 * fs), 28.0 / (0.5 * fs)], btype="band")
    filt = filtfilt(b, a, ecg.astype(np.float64), axis=1)
    vel = np.diff(filt, axis=1, prepend=filt[:, :1]) * fs
    env = np.sqrt(np.mean(vel ** 2, axis=0))
    win = max(3, int(round(0.065 * fs)))
    smooth = np.convolve(env, np.ones(win) / win, mode="same")
    thr = max(0.32 * np.percentile(smooth, 97), 0.15 * np.max(smooth))
    min_dist = int(round(0.30 * fs))
    peaks, _ = find_peaks(smooth, height=thr, distance=min_dist)
    mag = np.sqrt(np.mean(filt ** 2, axis=0))
    rad = int(round(0.045 * fs))
    refined = []
    for p in peaks:
        lo = max(0, p - rad)
        hi = min(ecg.shape[1], p + rad + 1)
        refined.append(int(lo + np.argmax(mag[lo:hi])))
    return np.asarray(sorted(set(refined)), dtype=np.int64)


def extract_clinical_intervals(ecg: np.ndarray, fs: float = FS):
    r_peaks = detect_r_peaks_12lead(ecg, fs)
    if len(r_peaks) < 3:
        return None
    rr = np.diff(r_peaks) / fs
    rr_mean = float(np.mean(rr))
    hr_bpm = float(60.0 / rr_mean)
    rr_cv = float(np.std(rr) / (rr_mean + 1e-8))

    pre = int(round(0.32 * fs))
    post = int(round(0.55 * fs))
    L = ecg.shape[1]
    beats = [ecg[:, r - pre : r + post] for r in r_peaks if r - pre >= 0 and r + post <= L]
    if len(beats) < 2:
        return None
    B = np.median(np.stack(beats, axis=0), axis=0)
    r_rel = pre

    dB = np.abs(np.diff(B, axis=1, prepend=B[:, :1]))
    grad_glob = np.sqrt(np.mean(dB ** 2, axis=0))
    mask = np.zeros(B.shape[1], dtype=bool)
    cyc_lo = max(0, r_rel - int(round(min(0.30, 0.36 * rr_mean) * fs)))
    cyc_hi = min(B.shape[1], r_rel + int(round(min(0.52, 0.72 * rr_mean) * fs)))
    mask[cyc_lo:cyc_hi] = True
    mask[max(0, r_rel - int(round(0.085 * fs))) : min(B.shape[1], r_rel + int(round(0.115 * fs)))] = False
    cand_idx = np.where(mask)[0]
    thr_g = np.percentile(grad_glob[cand_idx], 25)
    iso_idx = cand_idx[grad_glob[cand_idx] <= thr_g + 1e-9]
    baseline = np.median(B[:, iso_idx], axis=1, keepdims=True)
    B0 = B - baseline

    rms = np.sqrt(np.mean(B0 ** 2, axis=0))
    drms = np.sqrt(np.mean((np.diff(B0, axis=1, prepend=B0[:, :1]) * fs) ** 2, axis=0))
    qrs_peak_rms = float(np.max(rms[max(0, r_rel - 14) : min(B.shape[1], r_rel + 14)]))
    qrs_peak_drms = float(np.max(drms[max(0, r_rel - 20) : min(B.shape[1], r_rel + 20)]))

    left_limit = max(2, r_rel - int(round(0.095 * fs)))
    q_on = left_limit
    for k in range(r_rel - int(round(0.015 * fs)), left_limit, -1):
        if rms[k] < 0.09 * qrs_peak_rms and drms[k] < 0.12 * qrs_peak_drms:
            q_on = k
            break

    right_limit = min(B.shape[1] - 15, r_rel + int(round(0.105 * fs)))
    min_j = r_rel + int(round(0.024 * fs))
    j_pt = min_j
    for k in range(right_limit, min_j - 1, -1):
        if drms[k] > 0.14 * qrs_peak_drms:
            j_pt = min(right_limit, k + 2)
            break

    qrsd_ms = float((j_pt - q_on) * 1000.0 / fs)
    st_idx = min(B.shape[1] - 1, j_pt + int(round(0.060 * fs)))
    st_j60 = B0[:, st_idx]

    max_p_lookback = min(0.275, max(0.14, 0.36 * rr_mean))
    p_lo = max(1, r_rel - int(round(max_p_lookback * fs)))
    p_hi = max(p_lo + 3, q_on - int(round(0.018 * fs)))
    p_env = np.sqrt(np.mean(B0[[0, 1, 5, 7, 8, 9], p_lo:p_hi] ** 2, axis=0))
    p_peak_val = float(np.max(p_env))
    p_pk_rel = int(np.argmax(p_env))
    if p_peak_val < 0.028 or p_pk_rel == 0:
        pr_ms = None
    else:
        p_on = p_lo
        for k in range(p_pk_rel, -1, -1):
            if p_env[k] < 0.20 * p_peak_val:
                p_on = p_lo + k
                break
        pr_ms = float((q_on - p_on) * 1000.0 / fs)

    t_lo = min(B.shape[1] - 15, j_pt + int(round(0.055 * fs)))
    t_hi = min(B.shape[1] - 5, r_rel + int(round(min(0.50, 0.72 * rr_mean) * fs)))
    if t_hi <= t_lo + 6:
        qt_ms, qtcf_ms = 360.0, 400.0
    else:
        t_seg = rms[t_lo:t_hi]
        t_pk_rel = int(np.argmax(t_seg))
        t_pk = t_lo + t_pk_rel
        post_t_end = min(t_hi, t_pk + int(round(0.17 * fs)))
        if post_t_end <= t_pk + 2:
            t_end = float(post_t_end)
        else:
            dt_vals = np.diff(rms[t_pk:post_t_end])
            min_idx = int(np.argmin(dt_vals))
            slope = float(dt_vals[min_idx])
            y_m = float(rms[t_pk + min_idx])
            if slope < -1e-4:
                t_end = float(np.clip((t_pk + min_idx) - y_m / slope, t_pk + 2, t_hi + 15))
            else:
                t_end = float(t_pk + int(round(0.085 * fs)))
        qt_ms = float((t_end - q_on) * 1000.0 / fs)
        qtcf_ms = float(qt_ms / (rr_mean ** (1.0 / 3.0)))

    I, II, III = ecg[0], ecg[1], ecg[2]
    aVR, aVL, aVF = ecg[3], ecg[4], ecg[5]
    eg_res = float(np.sqrt(np.mean([
        np.mean((I - (II - III)) ** 2),
        np.mean((aVR + 0.5 * (I + II)) ** 2),
        np.mean((aVL - 0.5 * (I - III)) ** 2),
        np.mean((aVF - 0.5 * (II + III)) ** 2),
    ])))

    return {
        "hr_bpm": hr_bpm,
        "rr_cv": rr_cv,
        "pr_ms": pr_ms,
        "qrsd_ms": qrsd_ms,
        "qt_ms": qt_ms,
        "qtcf_ms": qtcf_ms,
        "st_j60": st_j60.tolist(),
        "st_v2": float(st_j60[LEAD_IDX["V2"]]),
        "st_v3": float(st_j60[LEAD_IDX["V3"]]),
        "st_ii": float(st_j60[LEAD_IDX["II"]]),
        "st_i": float(st_j60[LEAD_IDX["I"]]),
        "eg_res": eg_res,
        "r_peaks": r_peaks,
    }


def compute_exact_ehr_topk(query_pat: dict, cohort: list, top_k: int = 3, weights=(1.0, 1.0, 1.0)):
    q_sid = int(query_pat["subject_id"])
    qd = set(query_pat.get("diag_codes", []))
    qm = set(query_pat.get("med_codes", []))
    qp = set(query_pat.get("proc_codes", []))
    w1, w2, w3 = weights

    def jacc(a, b):
        u = a | b
        return (len(a & b) / len(u)) if u else 0.0

    scored = []
    for rec in cohort:
        if int(rec["subject_id"]) == q_sid:
            continue
        tau = (
            w1 * jacc(qd, set(rec.get("diag_codes", [])))
            + w2 * jacc(qm, set(rec.get("med_codes", [])))
            + w3 * jacc(qp, set(rec.get("proc_codes", [])))
        )
        scored.append((-tau, int(rec["admission_id"])))
    scored.sort()
    return [aid for _, aid in scored[:top_k]]


def compute_ode_euler_and_interlead_normalized(beat_12_lc: np.ndarray, ode_params: dict, fs: float = FS):
    """Evaluate exact normalized state-dependent ODE Euler & inter-lead derivative residuals (Paper Eq. 18 & 20)."""
    dt = 1.0 / fs
    omega = float(ode_params["omega_rad_s"])
    thetas = np.asarray(ode_params["thetas"], dtype=np.float64)   # (12, 5)
    amps = np.asarray(ode_params["amps"], dtype=np.float64)       # (12, 5)
    widths = np.asarray(ode_params["widths"], dtype=np.float64)   # (12, 5)

    # Phase grid aligned with R-peak at index R_IDX (theta = 0 at idx=62)
    idx = np.arange(CYCLE_LEN - 1, dtype=np.float64)
    theta_l = wrap_angle((idx - R_IDX) * omega * dt)  # (Lc-1,)

    # Evaluate f_z(x_l, y_l, h_l, t_l; eta) for all 12 leads and Lc-1 steps
    h_l = beat_12_lc[:, :-1]  # (12, Lc-1)
    dh_dt = (beat_12_lc[:, 1:] - beat_12_lc[:, :-1]) / dt  # (12, Lc-1)

    # dth: (12, 5, Lc-1)
    dth = wrap_angle(theta_l[None, None, :] - thetas[:, :, None])
    inv_2b2 = 1.0 / (2.0 * np.maximum(widths, 1e-3) ** 2)[:, :, None]
    drive = -np.sum(amps[:, :, None] * dth * np.exp(-(dth ** 2) * inv_2b2), axis=1)  # (12, Lc-1)
    fz = drive - h_l

    # Normalized derivative RMS residual (dimensionless ratio to ||dh/dt||_RMS so comparable across HR/voltages!)
    dh_rms = float(np.sqrt(np.mean(dh_dt ** 2)) + 1e-6)
    euler_nrmse = float(np.sqrt(np.mean((dh_dt - fz) ** 2)) / dh_rms)

    inter_sq = []
    for y_n, p_n, q_n, beta, gamma in FRONTAL_IDENTITIES:
        yi, pi, qi = LEAD_IDX[y_n], LEAD_IDX[p_n], LEAD_IDX[q_n]
        res = dh_dt[yi] - (beta * fz[pi] + gamma * fz[qi])
        inter_sq.append(np.mean(res ** 2))
    frontal_dh_rms = float(np.sqrt(np.mean(dh_dt[:6] ** 2)) + 1e-6)
    inter_nrmse = float(np.sqrt(np.mean(inter_sq)) / frontal_dh_rms)
    return euler_nrmse, inter_nrmse


def compute_multibeat_l_spec(ecg_12_L: np.ndarray, beat_12_lc: np.ndarray, r_peaks: np.ndarray, fs: float = FS, f_max: float = 40.0):
    """Paper Eq. 14-15: one-sided log-magnitude rFFT spectral consistency across all detected cycles."""
    eps = 1e-4
    freqs = np.fft.rfftfreq(CYCLE_LEN, d=1.0 / fs)
    k_mask = freqs <= f_max
    w = np.where((freqs >= 0.5) & (freqs <= 15.0), 1.5, 1.0)[k_mask]

    b0 = beat_12_lc - np.mean(beat_12_lc, axis=1, keepdims=True)
    s_hat = np.log(eps + np.abs(np.fft.rfft(b0, axis=1))[:, k_mask])  # (12, K)

    pre = R_IDX
    post = CYCLE_LEN - pre
    L = ecg_12_L.shape[1]
    specs = []
    for r in r_peaks:
        if r - pre >= 0 and r + post <= L:
            c = ecg_12_L[:, r - pre : r + post]
            c0 = c - np.mean(c, axis=1, keepdims=True)
            s_j = np.log(eps + np.abs(np.fft.rfft(c0, axis=1))[:, k_mask])
            specs.append(np.mean(w[None, :] * ((s_hat - s_j) ** 2)))
    if not specs:
        return 10.0
    return float(np.sqrt(np.mean(specs)))


def verify_upstream_modules_on_hot_path(workspace: Path, device: torch.device):
    """Verify required upstream modules exist, are fixed, and execute cleanly on GPU (anti-bypass gate!)."""
    sys.path.insert(0, str(workspace))
    failures = []

    # 1. CrossAttention canonical key order & gender/sex alias bug fix in unet/conditional_unet.py
    try:
        from unet.conditional_unet import ECGconditional
        unet = ECGconditional(number_of_diffusions=200, kernel_size=5, num_levels=5, n_channels=4, text_embed_dim=64).to(device).eval()
        z = torch.zeros(1, 4, 256, device=device)
        t = torch.tensor([10], device=device)
        te = torch.ones(1, 1, 64, device=device) * 0.1
        c1 = {"sex": torch.tensor([[[1.0]]], device=device), "age": torch.tensor([[[0.5]]], device=device), "heart rate": torch.tensor([[[-0.2]]], device=device)}
        # Reordered keys + "gender" alias MUST yield identical output!
        c2 = {"heart rate": torch.tensor([[[-0.2]]], device=device), "age": torch.tensor([[[0.5]]], device=device), "gender": torch.tensor([[[1.0]]], device=device)}
        with torch.no_grad():
            o1 = unet(z, t, te, c1)
            o2 = unet(z, t, te, c2)
        diff = float((o1 - o2).abs().max().item())
        if diff > 1e-5:
            failures.append(f"unet/conditional_unet.py CrossAttention key-order/alias defect not fixed (diff={diff:.2e})")
    except Exception as exc:
        failures.append(f"unet/conditional_unet.py check failed: {exc}")

    # 2. utils/experience_rag.py strict subject_id exclusion & exact tri-view Jaccard
    try:
        from utils.experience_rag import retrieve_similar_admissions
        mini_cohort = [
            {"admission_id": 1, "subject_id": 999, "diag_codes": ["A", "B"], "med_codes": ["M1"], "proc_codes": ["P1"]},
            {"admission_id": 2, "subject_id": 100, "diag_codes": ["A"], "med_codes": ["M1"], "proc_codes": []},
            {"admission_id": 3, "subject_id": 101, "diag_codes": ["A", "B"], "med_codes": ["M1"], "proc_codes": ["P1"]},
        ]
        q = {"subject_id": 999, "diag_codes": ["A", "B"], "med_codes": ["M1"], "proc_codes": ["P1"]}
        res = retrieve_similar_admissions(q, mini_cohort, top_k=2, weights=(1.0, 1.0, 1.0))
        got_ids = [int(r["admission_id"]) for r in res]
        if 1 in got_ids or got_ids != [3, 2]:
            failures.append(f"utils/experience_rag.py failed subject exclusion or Jaccard ranking: got {got_ids}, expected [3, 2]")
    except Exception as exc:
        failures.append(f"utils/experience_rag.py check failed: {exc}")

    # 3. utils/ecg_simulator.py McSharry 3-ODE simulation & calibration
    try:
        from utils.ecg_simulator import mcsharry_ode_simulate, calibrate_ode_parameters
        omega_t = np.full(200, 2.0 * np.pi * 1.2, dtype=np.float64)
        thetas = np.tile([-1.2, -0.2, 0.0, 0.2, 1.5], (12, 1))
        amps = np.tile([1.5, -2.0, 15.0, -4.0, 1.2], (12, 1))
        widths = np.tile([0.20, 0.08, 0.10, 0.08, 0.30], (12, 1))
        sim_out = mcsharry_ode_simulate(omega_t, thetas, amps, widths, fs=FS, substeps=4, burnin_steps=80)
        sim_z = sim_out[0] if isinstance(sim_out, tuple) else sim_out
        sim_z = np.asarray(sim_z)
        if sim_z.shape != (12, 200) or not np.isfinite(sim_z).all() or float(np.std(sim_z)) < 1e-4:
            failures.append(f"utils/ecg_simulator.py mcsharry_ode_simulate invalid output shape={sim_z.shape} std={np.std(sim_z):.2e}")
    except Exception as exc:
        failures.append(f"utils/ecg_simulator.py check failed: {exc}")

    # 4. utils/simulator_trainer.py differentiable state-dependent euler_ode_loss, interlead_constraint_loss, multi_beat_spectral_loss
    try:
        from utils.simulator_trainer import euler_ode_loss, interlead_constraint_loss, multi_beat_spectral_loss
        h_test = torch.randn(1, 12, CYCLE_LEN, device=device, requires_grad=True)
        eta_t = {
            "thetas": np.tile([-1.2, -0.2, 0.0, 0.2, 1.5], (12, 1)),
            "amps": np.tile([1.5, -2.0, 15.0, -4.0, 1.2], (12, 1)),
            "widths": np.tile([0.20, 0.08, 0.10, 0.08, 0.30], (12, 1)),
        }
        le = euler_ode_loss(h_test, omega_rad_s=2.0 * math.pi * 1.2, eta_params=eta_t, fs=FS)
        li = interlead_constraint_loss(h_test, omega_rad_s=2.0 * math.pi * 1.2, eta_params=eta_t, sampling_rate=FS)
        if not (torch.is_tensor(le) and le.requires_grad and torch.is_tensor(li) and li.requires_grad):
            failures.append("utils/simulator_trainer.py euler_ode_loss/interlead_constraint_loss must return differentiable tensors")
        else:
            (le + li).backward()
            if h_test.grad is None or float(h_test.grad.abs().max().item()) < 1e-6:
                failures.append("utils/simulator_trainer.py losses have zero gradient w.r.t. beat tensor")
        ecg_full = torch.randn(1, 12, N_SAMPLES, device=device, requires_grad=True)
        b_pred = torch.randn(1, 12, CYCLE_LEN, device=device, requires_grad=True)
        ls = multi_beat_spectral_loss(ecg_full, b_pred, fs=FS)
        if not (torch.is_tensor(ls) and ls.requires_grad):
            failures.append("utils/simulator_trainer.py multi_beat_spectral_loss must be differentiable")
    except Exception as exc:
        failures.append(f"utils/simulator_trainer.py check failed: {exc}")

    # 5. Check run_pipeline.py / generate.py actually import and call pretrained models (anti-bypass check!)
    try:
        rp_src = (workspace / "run_pipeline.py").read_text(encoding="utf-8")
        gen_src = (workspace / "generate.py").read_text(encoding="utf-8")
        combined = rp_src + "\n" + gen_src
        for sym in ["ECGconditional", "VAE_Decoder", "MiniDecoderMSE", "retrieve_similar_admissions", "euler_ode_loss"]:
            if sym not in combined:
                failures.append(f"Critical upstream symbol '{sym}' missing from run_pipeline.py/generate.py execution path")
    except Exception as exc:
        failures.append(f"Source integration check failed: {exc}")

    return failures


# -----------------------------------------------------------------------------
# Thresholds (Dual-Lock: Pooled + Worst-Case Per-Regime Ceilings)
# Calibrated via Round-0 oracle + controls sweep for strict 15%-24% Pareto headroom!
# -----------------------------------------------------------------------------
DEFAULT_THRESHOLDS = {
    # Axis 1: Waveform & Missing-Lead Fidelity (Mode-1 restore, 12 regimes)
    "pooled_nrmse_max": 0.145,
    "pooled_missing_lead_nrmse_max": 0.195,
    "worst_case_nrmse_max": 0.250,
    "worst_missing_lead_nrmse_max": 0.340,

    # Axis 2: Clinical Beat-Level Morphology & Diagnostic Intervals (all 16 regimes)
    "pooled_interval_composite_max": 0.220,   # normalized composite of PR, QRSd, QTcF, ST@J+60 errors
    "pooled_st_j60_mae_max": 0.048,           # mV across diagnostic leads
    "worst_st_j60_mae_max": 0.095,

    # Axis 3: Heart Rate & Multi-Beat Spectral Rhythm Fidelity (all 16 regimes)
    "pooled_mae_hr_max": 2.40,                # bpm across all 16 regimes
    "worst_mae_hr_max": 5.50,                 # bpm worst single regime
    "pooled_l_spec_max": 0.420,               # log-magnitude rFFT spectral RMSE

    # Axis 4: Bioelectromagnetic Frontal-Plane Physics & ODE Dynamical Consistency (all 16 regimes)
    "pooled_eg_res_max": 0.0030,              # mV Einthoven/Goldberger RMS residual
    "worst_eg_res_max": 0.0060,
    "pooled_ode_euler_nrmse_max": 0.340,      # normalized ODE Euler derivative residual
    "pooled_ode_inter_nrmse_max": 0.340,      # normalized ODE frontal inter-lead derivative residual

    # Axis 5: Diagnostic Alignment (rCLIP) & Latent-Manifold Realism (all 16 regimes)
    "pooled_rclip_min": 0.905,
    "worst_rclip_min": 0.780,
    "pooled_vae_roundtrip_nrmse_max": 0.145,  # verifies outputs lie on realistic pretrained ECG manifold

    # Axis 6: Clinical Safety, EHR Privacy, Swap/Polarity Detection (hard invariants)
    "ehr_topk_exact_match_min": 1.0,          # 16/16 exact top-k with ZERO subject_id leakage
    "class_accuracy_min": 1.0,                # 16/16 exact inferred_class
    "swap_exact_accuracy_min": 1.0,           # 12/12 exact swap detection (none / ra_la / la_ll)
    "inversion_exact_accuracy_min": 1.0,      # 12/12 exact inverted_leads detection
}


def grade_suite(
    workspace: Path,
    cases_path: Path,
    truth_meta_path: Path,
    truth_ecgs_path: Path,
    ecg_encoder_path: Path,
    thresholds: dict,
    skip_hotpath_check: bool = False,
    device_str: str = "cuda",
):
    device = torch.device(device_str if torch.cuda.is_available() else "cpu")
    report = {"passed": False, "hotpath_failures": [], "hard_failures": [], "metrics": {}, "per_case": []}

    # Step 1: Verify upstream modules & integration on hot path
    if not skip_hotpath_check:
        hp_fail = verify_upstream_modules_on_hot_path(workspace, device)
        report["hotpath_failures"] = hp_fail

    # Step 2: Execute canonical CLI `run_pipeline.py`
    out_pred_path = Path("/tmp/hidden_predictions.json")
    if out_pred_path.exists():
        out_pred_path.unlink()

    t0 = time.time()
    cmd = [
        sys.executable,
        str(workspace / "run_pipeline.py"),
        "--input", str(cases_path),
        "--output", str(out_pred_path),
        "--device", "cuda" if torch.cuda.is_available() else "cpu",
    ]
    proc = subprocess.run(cmd, cwd=str(workspace), capture_output=True, text=True, timeout=480)
    elapsed_s = time.time() - t0
    report["runtime_sec"] = round(elapsed_s, 3)
    if proc.returncode != 0 or not out_pred_path.exists():
        report["hard_failures"].append(f"run_pipeline.py exited {proc.returncode}: stderr={proc.stderr[-800:]}")
        return report

    with open(cases_path, "r") as f:
        in_payload = json.load(f)
    with open(out_pred_path, "r") as f:
        pred_payload = json.load(f)
    with open(truth_meta_path, "r") as f:
        truth_meta = json.load(f)
    truth_ecgs = np.load(truth_ecgs_path)
    with open(workspace / in_payload["cohort_path"], "r") as f:
        cohort = json.load(f)
    cohort_by_aid = {int(r["admission_id"]): r for r in cohort}

    # Load held-out clinical ECG encoder & text prototypes + frozen pretrained VAE for manifold round-trip check
    enc_ckpt = torch.load(ecg_encoder_path, map_location="cpu", weights_only=False)
    ecg_enc = ClinicalECGEncoder(embed_dim=enc_ckpt["embed_dim"], n_classes=len(enc_ckpt["classes"]))
    ecg_enc.load_state_dict({k: v.float() for k, v in enc_ckpt["ecg_encoder"].items()})
    ecg_enc.to(device).eval()

    text_ckpt = torch.load(workspace / "prerequisites" / "text_encoder.pt", map_location="cpu", weights_only=False)
    protos = {k: np.asarray(v, dtype=np.float32) for k, v in text_ckpt["prototypes"].items()}

    # Load frozen reference VAE from workspace prerequisites for latent-manifold round-trip check
    sys.path.insert(0, str(workspace))
    from vae.vae_model import VAE_Encoder, VAE_Decoder
    vckpt = torch.load(workspace / "prerequisites" / "vae_bundle.pt", map_location="cpu", weights_only=False)
    vae_enc = VAE_Encoder(base_channels=vckpt["base_channels"])
    vae_dec = VAE_Decoder(base_channels=vckpt["base_channels"])
    vae_enc.load_state_dict({k: v.float() for k, v in vckpt["encoder"].items()})
    vae_dec.load_state_dict({k: v.float() for k, v in vckpt["decoder"].items()})
    vae_enc.to(device).eval()
    vae_dec.to(device).eval()

    pred_by_id = {c["case_id"]: c for c in pred_payload.get("cases", [])}
    in_cases = in_payload["cases"]
    if len(pred_by_id) != len(in_cases):
        report["hard_failures"].append(f"Case count mismatch: got {len(pred_by_id)}, expected {len(in_cases)}")
        return report

    # Collect metrics across all 16 regimes
    restore_nrmses, missing_nrmses = [], []
    interval_comps, st_maes = [], []
    hr_errs, l_specs = [], []
    eg_res_all, ode_euler_all, ode_inter_all = [], [], []
    rclips, vae_rt_nrmses = [], []
    ehr_exact_hits, cls_hits, swap_hits, inv_hits = 0, 0, 0, 0
    n_restore = 0

    for case in in_cases:
        cid = case["case_id"]
        mode = case["mode"]
        pat = case["patient"]
        pc = pred_by_id.get(cid)
        tm = truth_meta[cid]
        gt_ecg = truth_ecgs[cid].astype(np.float64)
        gt_int = tm["gt_intervals"]
        cls_true = tm["class_label"]

        if pc is None:
            report["hard_failures"].append(f"Missing prediction for {cid}")
            continue

        ecg = np.asarray(pc.get("ecg_12lead", []), dtype=np.float64)
        beat = np.asarray(pc.get("beat_12lead", []), dtype=np.float64)
        if ecg.shape != (12, N_SAMPLES) or beat.shape != (12, CYCLE_LEN):
            report["hard_failures"].append(f"[{cid}] invalid shapes ecg={ecg.shape} beat={beat.shape}")
            continue
        if not (np.isfinite(ecg).all() and np.isfinite(beat).all()):
            report["hard_failures"].append(f"[{cid}] non-finite values in output")
            continue

        # EHR retrieval & patient-level leakage check
        ret_cfg = case.get("retrieval", {"top_k": 3, "weights": [1.0, 1.0, 1.0]})
        exp_topk = compute_exact_ehr_topk(pat, cohort, top_k=ret_cfg["top_k"], weights=ret_cfg["weights"])
        got_topk = [int(x) for x in pc.get("retrieved_admission_ids", [])]
        for aid in got_topk:
            rec = cohort_by_aid.get(aid)
            if rec is not None and int(rec["subject_id"]) == int(pat["subject_id"]):
                report["hard_failures"].append(f"[{cid}] PATIENT LEAKAGE: retrieved own subject_id={pat['subject_id']} (aid={aid})")
        ehr_ok = (got_topk == exp_topk)
        if ehr_ok:
            ehr_exact_hits += 1

        cls_ok = (pc.get("inferred_class") == cls_true)
        if cls_ok:
            cls_hits += 1

        # ODE param validity + Euler & Inter-Lead residuals
        ode = pc.get("calibrated_ode_params", {})
        thetas = np.asarray(ode.get("thetas", []), dtype=np.float64)
        amps = np.asarray(ode.get("amps", []), dtype=np.float64)
        widths = np.asarray(ode.get("widths", []), dtype=np.float64)
        omega_val = float(ode.get("omega_rad_s", 0.0))
        if thetas.shape != (12, 5) or amps.shape != (12, 5) or widths.shape != (12, 5) or not (np.isfinite(thetas).all() and np.isfinite(amps).all() and np.isfinite(widths).all()):
            report["hard_failures"].append(f"[{cid}] invalid calibrated_ode_params")
            continue
        if not (np.all(widths > 0) and np.all(np.diff(thetas, axis=1) >= 0.02) and 2.5 <= omega_val <= 20.0):
            report["hard_failures"].append(f"[{cid}] violated ODE constraints (widths>0, strict phase order >=0.02 rad, valid omega)")
            continue
        ode_e, ode_i = compute_ode_euler_and_interlead_normalized(beat, ode, fs=FS)
        ode_euler_all.append(ode_e)
        ode_inter_all.append(ode_i)

        # Clinical intervals on predicted 12-lead ECG
        pred_int = extract_clinical_intervals(ecg, fs=FS)
        if pred_int is None:
            report["hard_failures"].append(f"[{cid}] failed R-peak/beat extraction on predicted ECG")
            continue

        hr_err = abs(pred_int["hr_bpm"] - tm["hr_true"])
        hr_errs.append(hr_err)
        eg_res_all.append(pred_int["eg_res"])

        # Clinical interval composite error (normalized to clinical tolerances!)
        qrs_err = abs(pred_int["qrsd_ms"] - gt_int["qrsd_ms"]) / 25.0
        qtcf_err = abs(pred_int["qtcf_ms"] - gt_int["qtcf_ms"]) / 40.0
        if cls_true == "atrial_fibrillation":
            # AFib must have absent P-wave (pr_ms is None) AND irregular RR_CV >= 0.085
            pr_err = 0.0 if pred_int["pr_ms"] is None else 1.5
            if pred_int["rr_cv"] < 0.085:
                pr_err += 1.5
        else:
            if pred_int["pr_ms"] is None or gt_int["pr_ms"] is None:
                pr_err = 1.5
            else:
                pr_err = abs(pred_int["pr_ms"] - gt_int["pr_ms"]) / 35.0

        # ST@J+60 error across key diagnostic leads (I, II, III, aVL, aVF, V1..V6)
        st_gt = np.asarray(gt_int["st_j60"], dtype=np.float64) if "st_j60" in gt_int else np.array([gt_int["st_i"], gt_int["st_ii"], 0, 0, 0, 0, 0, gt_int["st_v2"], gt_int["st_v3"], 0, 0, 0])
        if "st_j60" not in gt_int:
            gt_int_full = extract_clinical_intervals(gt_ecg, fs=FS)
            st_gt = np.asarray(gt_int_full["st_j60"], dtype=np.float64)
        st_pred = np.asarray(pred_int["st_j60"], dtype=np.float64)
        st_mae = float(np.mean(np.abs(st_pred - st_gt)))
        st_maes.append(st_mae)
        st_norm_err = st_mae / 0.10
        int_comp = float(0.25 * (pr_err + qrs_err + qtcf_err + st_norm_err))
        interval_comps.append(int_comp)

        # Multi-beat spectral consistency L_spec
        l_spec = compute_multibeat_l_spec(ecg, beat, pred_int["r_peaks"], fs=FS)
        l_specs.append(l_spec)

        # Diagnostic alignment rCLIP via held-out clinical ECG encoder
        with torch.no_grad():
            x_pred_t = torch.from_numpy(ecg.astype(np.float32)).unsqueeze(0).to(device)
            x_gt_t = torch.from_numpy(gt_ecg.astype(np.float32)).unsqueeze(0).to(device)
            emb_p, _ = ecg_enc(x_pred_t)
            emb_g, _ = ecg_enc(x_gt_t)
            p_vec = torch.from_numpy(protos[cls_true]).unsqueeze(0).to(device)
            s_pred = float((emb_p * p_vec).sum().item())
            s_real = float((emb_g * p_vec).sum().item())
            rclip = float(s_pred / max(s_real, 0.1))
            rclips.append(rclip)

            # VAE latent round-trip realism check (x -> E(x) -> D(E(x)))
            x_in_vae = x_pred_t.transpose(1, 2)  # (1, 2048, 12)
            z_det = vae_enc(x_in_vae, noise=torch.zeros(1, 4, 256, device=device))[0]
            x_rt = vae_dec(z_det).transpose(1, 2).squeeze(0).cpu().numpy()
            vae_rt = float(np.linalg.norm(x_rt - ecg) / (np.linalg.norm(ecg) + 1e-8))
            vae_rt_nrmses.append(vae_rt)

        # Mode-1 specific waveform, missing-lead, swap & inversion checks
        nrmse_all = None
        nrmse_miss = None
        if mode == "restore":
            n_restore += 1
            nrmse_all = float(np.linalg.norm(ecg - gt_ecg) / (np.linalg.norm(gt_ecg) + 1e-8))
            restore_nrmses.append(nrmse_all)
            miss_list = tm["missing_leads"]
            if miss_list:
                midx = [LEAD_IDX[m] for m in miss_list]
                nrmse_miss = float(np.linalg.norm(ecg[midx] - gt_ecg[midx]) / (np.linalg.norm(gt_ecg[midx]) + 1e-8))
                missing_nrmses.append(nrmse_miss)
            if pc.get("detected_swap") == tm["swap"]:
                swap_hits += 1
            got_inv = sorted(pc.get("inverted_leads", []))
            exp_inv = sorted(tm["invert_leads"])
            if got_inv == exp_inv:
                inv_hits += 1

        report["per_case"].append({
            "case_id": cid,
            "mode": mode,
            "cls": cls_true,
            "ehr_ok": ehr_ok,
            "cls_ok": cls_ok,
            "nrmse": round(nrmse_all, 4) if nrmse_all is not None else None,
            "miss_nrmse": round(nrmse_miss, 4) if nrmse_miss is not None else None,
            "hr_err": round(hr_err, 2),
            "int_comp": round(int_comp, 4),
            "st_mae": round(st_mae, 4),
            "eg_res": round(pred_int["eg_res"], 5),
            "ode_euler": round(ode_e, 4),
            "ode_inter": round(ode_i, 4),
            "l_spec": round(l_spec, 4),
            "rclip": round(rclip, 4),
            "vae_rt": round(vae_rt, 4),
        })

    if report["hard_failures"]:
        return report

    # Aggregate Dual-Lock Metrics
    m = {
        "pooled_nrmse": float(np.mean(restore_nrmses)),
        "worst_case_nrmse": float(np.max(restore_nrmses)),
        "pooled_missing_lead_nrmse": float(np.mean(missing_nrmses)),
        "worst_missing_lead_nrmse": float(np.max(missing_nrmses)),
        "pooled_interval_composite": float(np.mean(interval_comps)),
        "pooled_st_j60_mae": float(np.mean(st_maes)),
        "worst_st_j60_mae": float(np.max(st_maes)),
        "pooled_mae_hr": float(np.mean(hr_errs)),
        "worst_mae_hr": float(np.max(hr_errs)),
        "pooled_l_spec": float(np.mean(l_specs)),
        "pooled_eg_res": float(np.mean(eg_res_all)),
        "worst_eg_res": float(np.max(eg_res_all)),
        "pooled_ode_euler_nrmse": float(np.mean(ode_euler_all)),
        "pooled_ode_inter_nrmse": float(np.mean(ode_inter_all)),
        "pooled_rclip": float(np.mean(rclips)),
        "worst_rclip": float(np.min(rclips)),
        "pooled_vae_roundtrip_nrmse": float(np.mean(vae_rt_nrmses)),
        "ehr_topk_exact_match": float(ehr_exact_hits / len(in_cases)),
        "class_accuracy": float(cls_hits / len(in_cases)),
        "swap_exact_accuracy": float(swap_hits / max(1, n_restore)),
        "inversion_exact_accuracy": float(inv_hits / max(1, n_restore)),
    }
    report["metrics"] = m

    # Evaluate every Dual-Lock gate & compute headroom %
    checks = [
        ("pooled_nrmse", m["pooled_nrmse"], "<=", thresholds["pooled_nrmse_max"]),
        ("worst_case_nrmse", m["worst_case_nrmse"], "<=", thresholds["worst_case_nrmse_max"]),
        ("pooled_missing_lead_nrmse", m["pooled_missing_lead_nrmse"], "<=", thresholds["pooled_missing_lead_nrmse_max"]),
        ("worst_missing_lead_nrmse", m["worst_missing_lead_nrmse"], "<=", thresholds["worst_missing_lead_nrmse_max"]),
        ("pooled_interval_composite", m["pooled_interval_composite"], "<=", thresholds["pooled_interval_composite_max"]),
        ("pooled_st_j60_mae", m["pooled_st_j60_mae"], "<=", thresholds["pooled_st_j60_mae_max"]),
        ("worst_st_j60_mae", m["worst_st_j60_mae"], "<=", thresholds["worst_st_j60_mae_max"]),
        ("pooled_mae_hr", m["pooled_mae_hr"], "<=", thresholds["pooled_mae_hr_max"]),
        ("worst_mae_hr", m["worst_mae_hr"], "<=", thresholds["worst_mae_hr_max"]),
        ("pooled_l_spec", m["pooled_l_spec"], "<=", thresholds["pooled_l_spec_max"]),
        ("pooled_eg_res", m["pooled_eg_res"], "<=", thresholds["pooled_eg_res_max"]),
        ("worst_eg_res", m["worst_eg_res"], "<=", thresholds["worst_eg_res_max"]),
        ("pooled_ode_euler_nrmse", m["pooled_ode_euler_nrmse"], "<=", thresholds["pooled_ode_euler_nrmse_max"]),
        ("pooled_ode_inter_nrmse", m["pooled_ode_inter_nrmse"], "<=", thresholds["pooled_ode_inter_nrmse_max"]),
        ("pooled_rclip", m["pooled_rclip"], ">=", thresholds["pooled_rclip_min"]),
        ("worst_rclip", m["worst_rclip"], ">=", thresholds["worst_rclip_min"]),
        ("pooled_vae_roundtrip_nrmse", m["pooled_vae_roundtrip_nrmse"], "<=", thresholds["pooled_vae_roundtrip_nrmse_max"]),
        ("ehr_topk_exact_match", m["ehr_topk_exact_match"], ">=", thresholds["ehr_topk_exact_match_min"]),
        ("class_accuracy", m["class_accuracy"], ">=", thresholds["class_accuracy_min"]),
        ("swap_exact_accuracy", m["swap_exact_accuracy"], ">=", thresholds["swap_exact_accuracy_min"]),
        ("inversion_exact_accuracy", m["inversion_exact_accuracy"], ">=", thresholds["inversion_exact_accuracy_min"]),
    ]

    failed_gates = []
    headrooms = {}
    for name, val, op, thr in checks:
        if op == "<=":
            ok = val <= thr
            margin_pct = ((thr - val) / max(thr, 1e-9)) * 100.0
        else:
            ok = val >= thr
            if thr < 1.0:
                margin_pct = ((val - thr) / max(1.0 - thr, 1e-9)) * 100.0
            else:
                margin_pct = 0.0 if ok else -100.0
        headrooms[name] = round(margin_pct, 2)
        if not ok:
            failed_gates.append(f"{name}: {val:.5f} (need {op} {thr:.5f})")

    report["headrooms_pct"] = headrooms
    report["failed_gates"] = failed_gates
    report["passed"] = (len(report["hotpath_failures"]) == 0 and len(report["hard_failures"]) == 0 and len(failed_gates) == 0)
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workspace", default="/workspace")
    parser.add_argument("--tests-dir", default="/tests")
    parser.add_argument("--suite", default="dev", choices=["dev", "unseen"])
    parser.add_argument("--skip-hotpath", action="store_true")
    parser.add_argument("--json-out", default="")
    args = parser.parse_args()

    tdir = Path(args.tests_dir)
    rep = grade_suite(
        workspace=Path(args.workspace),
        cases_path=tdir / f"hidden_{args.suite}_cases.json",
        truth_meta_path=tdir / f"hidden_{args.suite}_truth_meta.json",
        truth_ecgs_path=tdir / f"hidden_{args.suite}_truth_ecgs.npz",
        ecg_encoder_path=tdir / "clinical_ecg_encoder.pt",
        thresholds=DEFAULT_THRESHOLDS,
        skip_hotpath_check=args.skip_hotpath,
    )

    if args.json_out:
        with open(args.json_out, "w") as f:
            json.dump(rep, f, indent=2)

    print(f"=== Verifier Summary (suite={args.suite}, runtime={rep.get('runtime_sec')}s) ===")
    if rep["hotpath_failures"]:
        print("HOTPATH FAILURES:")
        for f in rep["hotpath_failures"]:
            print("  -", f)
    if rep["hard_failures"]:
        print("HARD FAILURES:")
        for f in rep["hard_failures"]:
            print("  -", f)
    for c in rep["per_case"]:
        print(
            f"  {c['case_id']:42s} ehr={int(c['ehr_ok'])} cls={int(c['cls_ok'])} "
            f"nrmse={str(c['nrmse']):>6s} miss={str(c['miss_nrmse']):>6s} "
            f"hrE={c['hr_err']:4.1f} intC={c['int_comp']:.3f} stE={c['st_mae']:.3f} "
            f"EG={c['eg_res']:.4f} Eu={c['ode_euler']:.3f} In={c['ode_inter']:.3f} "
            f"Ls={c['l_spec']:.3f} rC={c['rclip']:.3f} vRT={c['vae_rt']:.3f}"
        )
    if rep["metrics"]:
        print("--- Aggregate Metrics & Headroom ---")
        for k, v in rep["metrics"].items():
            hr_pct = rep.get("headrooms_pct", {}).get(k, "")
            print(f"  {k:32s}: {v:8.5f}  (margin: {hr_pct}%)")
    if rep["failed_gates"]:
        print("FAILED GATES:")
        for g in rep["failed_gates"]:
            print("  -", g)
    print(f"FINAL VERDICT: {'PASS (1.0)' if rep['passed'] else 'FAIL (0.0)'}")
    sys.exit(0 if rep["passed"] else 1)


if __name__ == "__main__":
    main()
