#!/usr/bin/env python3
"""Independent adversarial hidden verifier for retrospective pulse review."""
from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import resource
import selectors
import subprocess
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks, resample

WORKSPACE = Path("/workspace")
LOG_DIR = Path("/logs/verifier")

REPLAY_SHA256 = "610593dcb409054c2ed86c37c29ce08e239fd10ceddf55ccbdbabf0257fee6be"
AUDIT_SHA256 = "9d4a3ee2ac35bac603e472b57cb6744f0100cfbf9cb3864500f828591da65194"

FS = 100
N = 3000
I_START = 150
I_END = 2850
I_SLICE = slice(I_START, I_END)
BEAT_RESAMPLE = 80

EXCHANGE_TIMEOUT_SEC = 60.0
MAIN_WORKER_BUDGET_SEC = 480.0
FRESH_WORKER_BUDGET_SEC = 120.0
TOTAL_BUDGET_SEC = 600.0
MAX_COMBINED_RSS_MB = 3072.0

LIMITS_POOLED = {
    "trace": 0.048,
    "slope": 0.0705,
    "timing": 0.0945,
    "contour": 0.00645,
    "overlay": 0.115,
}
LIMITS_REGIME = {
    "trace": 0.0604,
    "slope": 0.081,
    "timing": 0.1055,
    "contour": 0.0071,
    "overlay": 0.129,
}

REGIME_NAMES = [
    "r00_balanced_clinical",
    "r01_harmonic_collision",
    "r02_quadratic_cross_axis",
    "r03_wide_asymmetric_delays",
    "r04_sign_reversing_gains",
    "r05_motion_transients",
    "r06_overlapping_dropouts",
    "r07_tachycardia_surge",
    "r08_bradycardia_reflection",
    "r09_compound_adversarial",
]

N_REGIMES = 10
ADMISSIONS_PER_REGIME = 9
GROUPS_PER_ADMISSION = 4
RECS_PER_GROUP = 6
RECS_PER_ADMISSION = GROUPS_PER_ADMISSION * RECS_PER_GROUP

MASTER_SEED = 2026123101
REPLAY_TARGET = (9, 4)  # (regime_idx, adm_idx) for fresh-worker determinism check


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def ref_bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2.0), hi / (fs / 2.0)], btype="band")
    return filtfilt(b, a, sig)


def ref_peaks(y_clean: np.ndarray) -> np.ndarray:
    z = (y_clean - float(np.mean(y_clean))) / float(np.std(y_clean))
    peaks_all, _ = find_peaks(z, distance=33, prominence=0.4)
    return peaks_all[(peaks_all >= I_START) & (peaks_all < I_END)].astype(np.int64)


def delay_hold(x: np.ndarray, d: int) -> np.ndarray:
    if d == 0:
        return x.copy()
    out = np.empty_like(x)
    out[:d] = x[0]
    out[d:] = x[:-d]
    return out


def get_proc_rss_mb(pid: int) -> float:
    try:
        with open(f"/proc/{pid}/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    return 0.0


def get_self_rss_mb() -> float:
    # ru_maxrss is in KiB on Linux
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


# ---------------------------------------------------------------------------
# Clinical Ledger Generator (cross-checked against intact audit.strata)
# ---------------------------------------------------------------------------
def build_authoritative_table(events: list[dict]) -> pd.DataFrame:
    rows = []
    idx = []
    for ev in events:
        idx.append(int(ev["event"]))
        rows.append(
            {
                "alert_dt": pd.to_datetime(int(ev["second"]), unit="s", utc=True),
                "kind": ev["kind"],
                "current_ablett": int(ev["grade"]),
                "possible_reason": ev["reason"],
            }
        )
    return pd.DataFrame(rows, index=pd.Index(idx, dtype=np.int64))


def expand_ledger_with_revisions(rng: np.random.Generator, events: list[dict], torture: bool = False) -> pd.DataFrame:
    rows = []
    junk_reasons = ["Change Ablett score", "False Alert", "No Idea", "Noise", None]
    for ev in events:
        eid = int(ev["event"])
        sec = int(ev["second"])
        kind = ev["kind"]
        grade = int(ev["grade"])
        reason = ev["reason"]

        # Open revisions
        open_rev = int(rng.integers(0, 4)) if not torture else int(rng.integers(1, 5))
        if open_rev > 0 and (torture or rng.random() < 0.40):
            # Earlier superseded open revision with misleading time/kind
            old_rev = int(rng.integers(0, open_rev))
            old_sec = sec + int(rng.choice([-40000, -1000, 0, 500, 40000]))
            old_kind = "stable" if kind == "alert" else "alert"
            j_g = int(rng.choice([3, 4])) if (torture or rng.random() < 0.35) else None
            j_r = junk_reasons[int(rng.integers(0, len(junk_reasons)))] if (torture or rng.random() < 0.35) else None
            rows.append((eid, "open", old_rev, old_sec, old_kind, j_g, j_r))
        # Authoritative open row (occasionally with junk in review columns!)
        j_g = int(rng.choice([3, 4])) if (torture or rng.random() < 0.25) else None
        j_r = junk_reasons[int(rng.integers(0, len(junk_reasons)))] if (torture or rng.random() < 0.25) else None
        open_row = (eid, "open", open_rev, sec, kind, j_g, j_r)
        rows.append(open_row)
        if torture or rng.random() < 0.18:
            # Exact repeat at equal revision
            rows.append(open_row)

        # Review revisions
        rev_rev = int(rng.integers(0, 4)) if not torture else int(rng.integers(1, 5))
        if rev_rev > 0 and (torture or rng.random() < 0.45):
            old_rev = int(rng.integers(0, rev_rev))
            old_g = 4 if grade == 3 else 3
            old_r = "Change Ablett score" if reason != "Change Ablett score" else "False Alert"
            j_s = sec + 1234 if (torture or rng.random() < 0.35) else None
            j_k = ("alert" if kind == "stable" else "stable") if (torture or rng.random() < 0.35) else None
            rows.append((eid, "review", old_rev, j_s, j_k, old_g, old_r))
        # Authoritative review row (occasionally with junk in open columns!)
        j_s = sec - 777 if (torture or rng.random() < 0.25) else None
        j_k = ("stable" if kind == "alert" else "alert") if (torture or rng.random() < 0.25) else None
        rev_row = (eid, "review", rev_rev, j_s, j_k, grade, reason)
        rows.append(rev_row)
        if torture or rng.random() < 0.18:
            rows.append(rev_row)

    order = rng.permutation(len(rows))
    shuffled = [rows[i] for i in order]
    # Arbitrary non-0-based shuffled DataFrame index
    idx_vals = rng.choice(np.arange(-5000, 50000), size=len(shuffled), replace=False)
    df = pd.DataFrame(
        shuffled,
        columns=["event", "field", "revision", "second", "kind", "grade", "reason"],
        index=idx_vals,
    )
    return df


def gen_admission_ledger(rng: np.random.Generator, audit_mod, torture: bool = False) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate an admission ledger with exact (4, 6) expected groups and distractors."""
    t0 = int(rng.integers(1700000000, 1750000000))  # Transition time T
    # Draw distinct non-chronological event IDs
    pool_ids = rng.choice(np.arange(10, 950000), size=96, replace=False)
    id_iter = iter(int(x) for x in pool_ids)

    events: list[dict] = []
    all_alert_times: list[int] = []

    def add_ev(sec: int, kind: str, grade: int, reason: str | None) -> int:
        eid = next(id_iter)
        events.append({"event": eid, "second": int(sec), "kind": kind, "grade": int(grade), "reason": reason})
        if kind == "alert":
            all_alert_times.append(int(sec))
        return eid

    # Group 1 (6): confirmed alerts (grade 4, "Change Ablett score"), earliest = t0
    add_ev(t0, "alert", 4, "Change Ablett score")
    for k in range(5):
        dt = int(rng.integers(120 + k * 600, 600 + (k + 1) * 900))
        add_ev(t0 + dt, "alert", 4, "Change Ablett score")

    # Group 2 (6): grade 3 alerts with "False Alert" or "No Idea" in [T-21600, T)
    if torture:
        g2_offsets = [-21600, -21599, -14400, -7200, -600, -1]
        g2_reasons = ["False Alert", "No Idea", "False Alert", "No Idea", "False Alert", "No Idea"]
    else:
        g2_offsets = [-21600] + [int(-rng.integers(30, 21500)) for _ in range(5)]
        g2_reasons = [str(rng.choice(["False Alert", "No Idea"])) for _ in range(6)]
    for off, rsn in zip(g2_offsets, g2_reasons):
        add_ev(t0 + off, "alert", 3, rsn)

    # Group 3 (6): grade 3 alerts with |t - T| > 21600, non-null reason, not "Change Ablett score", no "noise"
    fp_reasons = ["False Alert", "No Idea", "Tachycardia", "Lead Check", "Movement", "SpO2 Dip"]
    if torture:
        g3_offsets = [-21601, 21601, -45000, 48000, -80000, 90000]
    else:
        g3_offsets = [-21601, 21601] + [
            int(rng.choice([-1, 1]) * int(rng.integers(23000, 95000))) for _ in range(4)
        ]
    for k, off in enumerate(g3_offsets):
        add_ev(t0 + off, "alert", 3, fp_reasons[k % len(fp_reasons)])

    # Distractor ALERTS (excluded from Groups 1-3, but MUST block nearby stable events!)
    distractor_alerts = [
        # Exact T boundary for grade-3 False Alert (excluded from G2 because < T, and G3 because |t-T|=0)
        (t0, 3, "False Alert"),
        # Exact T + 21600 boundary (excluded from G3 because strictly > 21600)
        (t0 + 21600, 3, "No Idea"),
        # Inside [T-21600, T) with wrong reason / wrong case
        (t0 - 3600, 3, "Tachycardia"),
        (t0 - 1800, 3, "false alert"),
        (t0 - 900, 3, "no idea"),
        (t0 - 500, 3, None),
        # Inside (T, T+21600) grade 3
        (t0 + 5400, 3, "False Alert"),
        # Grade 4 non-confirmed alerts (wrong reason / case / null)
        (t0 - 40000, 4, "False Alert"),
        (t0 - 35000, 4, "change ablett score"),
        (t0 + 35000, 4, None),
        # >21600s excluded reasons: null, Change Ablett score at grade 3, noise variants (case-insensitive)
        (t0 - 50000, 3, None),
        (t0 + 50000, 3, "Change Ablett score"),
        (t0 - 60000, 3, "Noised data"),
        (t0 + 60000, 3, "SensorNOISE"),
        (t0 - 70000, 3, "motion_noise_burst"),
        (t0 + 70000, 3, "Background Noised"),
    ]
    n_dist = len(distractor_alerts) if torture else 10
    for idx_d in range(n_dist):
        s_d, g_d, r_d = distractor_alerts[idx_d]
        add_ev(s_d, "alert", g_d, r_d)

    # Excluded alert used specifically for exact 299s / 300s stable boundary check!
    anchor_excl_alert = t0 - 120000
    add_ev(anchor_excl_alert, "alert", 3, "SensorNOISE")

    # Distractor STABLE events (excluded from Group 4):
    # - 299s away from an EXCLUDED alert!
    add_ev(anchor_excl_alert + 299, "stable", 3, None)
    add_ev(anchor_excl_alert - 299, "stable", 3, "False Alert")
    # - 0s away from an alert
    add_ev(t0, "stable", 3, None)
    # - Grade 4 stable event far from all alerts
    add_ev(t0 - 200000, "stable", 4, None)
    add_ev(t0 + 200000, "stable", 4, "Change Ablett score")

    # Group 4 (6): stable grade 3 events >= 300s from EVERY alert
    # Include exact 300s boundary from anchor_excl_alert!
    g4_candidates = [anchor_excl_alert - 300, anchor_excl_alert + 300]
    while len(g4_candidates) < 6:
        cand = t0 + int(rng.choice([-1, 1]) * int(rng.integers(140000, 260000)))
        if all(abs(cand - ta) >= 300 for ta in all_alert_times) and cand not in g4_candidates:
            g4_candidates.append(cand)
    # Verify exact 300s candidates are >= 300s from every alert
    for idx_c, cand in enumerate(g4_candidates):
        if not all(abs(cand - ta) >= 300 for ta in all_alert_times):
            raise RuntimeError("Internal generator error: stable candidate too close to alert")
        st_reason = None if idx_c % 2 == 0 else "Scheduled check"
        add_ev(cand, "stable", 3, st_reason)

    auth_df = build_authoritative_table(events)
    expected_lists = audit_mod.strata(auth_df)
    expected = np.array(expected_lists, dtype=np.int64)
    if expected.shape != (4, 6):
        raise RuntimeError(f"Internal ledger generator produced shape {expected.shape}, expected (4, 6)")

    df = expand_ledger_with_revisions(rng, events, torture=torture)
    return df, expected


# ---------------------------------------------------------------------------
# Optical PPG + Nonlinear Delayed Time-Varying Motion + Gap Generator
# ---------------------------------------------------------------------------
def gen_clean_window(
    rng: np.random.Generator,
    hr_base: float,
    hr_span: float,
    resp_freq: float,
    resp_amp: float,
    refl_amp: float,
    refl_pos: float,
    notch_depth: float,
    s_width: float,
    amp_scale: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    t = np.arange(N, dtype=np.float64) / FS
    p1, p2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    f_drift = float(rng.uniform(0.025, 0.060))
    hr_drift = hr_span * (
        0.65 * np.sin(2.0 * np.pi * f_drift * t + p1)
        + 0.35 * np.cos(2.0 * np.pi * 0.55 * f_drift * t + p2)
    )
    rsa = float(rng.uniform(1.0, 3.0)) * np.sin(2.0 * np.pi * resp_freq * t + float(rng.uniform(0.0, 2.0 * np.pi)))
    hr = np.clip(hr_base + hr_drift + rsa, 68.5, 165.0)
    inst_freq = hr / 60.0
    phase = np.empty(N, dtype=np.float64)
    phase[0] = float(rng.uniform(0.0, 1.0))
    phase[1:] = phase[0] + np.cumsum(0.5 * (inst_freq[:-1] + inst_freq[1:]) / FS)

    r_amp_t = refl_amp * (
        1.0 + 0.14 * np.sin(2.0 * np.pi * float(rng.uniform(0.025, 0.055)) * t + float(rng.uniform(0.0, 2.0 * np.pi)))
    )
    r_pos_t = np.clip(
        refl_pos + 0.02 * np.sin(2.0 * np.pi * float(rng.uniform(0.02, 0.05)) * t + float(rng.uniform(0.0, 2.0 * np.pi))),
        0.42,
        0.54,
    )
    n_pos_t = r_pos_t - 0.085
    n_depth_t = notch_depth * (1.0 + 0.12 * np.cos(2.0 * np.pi * 0.04 * t + float(rng.uniform(0.0, 2.0 * np.pi))))
    r_width = float(rng.uniform(0.095, 0.115))
    n_width = 0.048

    k_center = np.floor(phase)
    wave = np.zeros(N, dtype=np.float64)
    for dk in (-1, 0, 1):
        u = phase - (k_center + dk)
        sys1 = np.exp(-0.5 * ((u - 0.21) / s_width) ** 2)
        sys2 = 0.24 * np.exp(-0.5 * ((u - 0.28) / (1.28 * s_width)) ** 2)
        notch = -n_depth_t * np.exp(-0.5 * ((u - n_pos_t) / n_width) ** 2)
        refl = r_amp_t * np.exp(-0.5 * ((u - r_pos_t) / r_width) ** 2)
        wave += sys1 + sys2 + notch + refl

    amp_env = amp_scale * (
        1.0
        + resp_amp * np.sin(2.0 * np.pi * resp_freq * t + float(rng.uniform(0.0, 2.0 * np.pi)))
        + float(rng.uniform(-0.10, 0.10))
        * np.sin(2.0 * np.pi * float(rng.uniform(0.02, 0.05)) * t + float(rng.uniform(0.0, 2.0 * np.pi)))
    )
    clean = amp_env * wave
    y_clean = ref_bandpass(clean)
    p_ref = ref_peaks(y_clean)
    return clean, y_clean, p_ref


def gen_smooth_gain(rng: np.random.Generator, scale: float, sign_reverse: bool = False) -> np.ndarray:
    t = np.arange(N, dtype=np.float64) / FS
    u = np.linspace(-1.0, 1.0, N)
    f1 = float(rng.uniform(0.013, 0.026))
    f2 = float(rng.uniform(0.008, 0.018))
    p1, p2 = rng.uniform(0.0, 2.0 * np.pi, size=2)
    g = (
        float(rng.uniform(-0.90, 0.90)) * u
        + float(rng.uniform(-0.50, 0.50)) * (u ** 2 - 1.0 / 3.0)
        + 0.70 * np.sin(2.0 * np.pi * f1 * t + p1)
        + 0.40 * np.cos(2.0 * np.pi * f2 * t + p2)
    )
    if sign_reverse:
        g = g - float(np.mean(g)) + float(rng.uniform(-0.15, 0.15)) * float(np.std(g))
        g = g / (float(np.std(g)) + 1e-8) * scale
    else:
        g = g + float(rng.choice([-1.0, 1.0])) * float(rng.uniform(0.65, 1.35)) * float(np.std(g))
        g = g / (float(np.sqrt(np.mean(g ** 2))) + 1e-8) * scale
    return g


def gen_motion_refs(rng: np.random.Generator, hr_mean: float, regime_idx: int) -> tuple[np.ndarray, np.ndarray]:
    t = np.arange(N, dtype=np.float64) / FS
    f_hr = hr_mean / 60.0
    if regime_idx == 1:
        f_hi = 11.2
    elif regime_idx == 3:
        f_hi = 13.5
    elif regime_idx == 5:
        f_hi = 12.5
    else:
        f_hi = 11.5
    b_m, a_m = butter(3, [0.35 / 50.0, f_hi / 50.0], btype="band")
    refs = []
    for _ in range(2):
        sig = 0.85 * filtfilt(b_m, a_m, rng.standard_normal(N))
        if regime_idx in (1, 9):
            freqs = [
                f_hr * float(rng.uniform(0.95, 1.05)),
                2.0 * f_hr * float(rng.uniform(0.95, 1.05)),
                f_hr * float(rng.uniform(0.55, 0.82)),
            ]
            amps = [0.58, 0.40, 0.34]
        elif regime_idx == 8:
            freqs = [
                float(rng.uniform(0.65, 1.35)),
                float(rng.uniform(1.4, 2.5)),
                float(rng.uniform(2.6, 4.5)),
            ]
            amps = [0.60, 0.48, 0.34]
        else:
            freqs = [
                f_hr * float(rng.uniform(0.84, 1.16)),
                2.0 * f_hr * float(rng.uniform(0.85, 1.15)),
                float(rng.uniform(0.55, 1.50)),
            ]
            amps = [0.50, 0.36, 0.32]
        for f, amp in zip(freqs, amps):
            mod = 1.0 + 0.28 * np.sin(
                2.0 * np.pi * float(rng.uniform(0.04, 0.14)) * t + float(rng.uniform(0.0, 2.0 * np.pi))
            )
            fm = 0.35 * np.sin(
                2.0 * np.pi * float(rng.uniform(0.05, 0.15)) * t + float(rng.uniform(0.0, 2.0 * np.pi))
            )
            sig += amp * mod * np.sin(2.0 * np.pi * f * t + fm + float(rng.uniform(0.0, 2.0 * np.pi)))
        if regime_idx in (5, 9):
            n_tr = int(rng.integers(4, 8))
            for tc in rng.uniform(2.0, 28.0, size=n_tr):
                width = float(rng.uniform(0.07, 0.18))
                dt = t - tc
                tr = (1.0 - (dt / width) ** 2) * np.exp(-0.5 * (dt / width) ** 2)
                sig += float(rng.choice([-1.0, 1.0])) * float(rng.uniform(1.9, 3.3)) * tr
        sig = (sig - float(np.mean(sig))) / float(np.std(sig))
        refs.append(sig)
    return refs[0], refs[1]


def gen_gap_mask(rng: np.random.Generator, regime_idx: int, edge_gaps: bool = False) -> np.ndarray:
    mask = np.zeros(N, dtype=bool)
    if edge_gaps:
        # Include boundary dropouts at start/end plus interior overlapping spans (<= 10 spans, len <= 12)
        mask[0:8] = True
        mask[N - 9 : N] = True
        for _ in range(6):
            L = int(rng.integers(6, 13))
            s = int(rng.integers(100, N - 100 - L))
            mask[s : s + L] = True
        return mask

    if regime_idx == 6:
        n_spans, overlap_p, min_l, max_l = int(rng.integers(8, 11)), 0.55, 8, 12
    elif regime_idx == 9:
        n_spans, overlap_p, min_l, max_l = int(rng.integers(6, 10)), 0.45, 7, 12
    elif regime_idx == 0:
        n_spans, overlap_p, min_l, max_l = int(rng.integers(3, 6)), 0.20, 5, 10
    else:
        n_spans, overlap_p, min_l, max_l = int(rng.integers(4, 8)), 0.25, 5, 11

    starts = []
    for _ in range(n_spans):
        L = int(rng.integers(min_l, max_l + 1))
        if starts and rng.random() < overlap_p:
            base = int(rng.choice(starts))
            s = int(np.clip(base + int(rng.integers(-6, 10)), 25, N - L - 25))
        else:
            s = int(rng.integers(25, N - L - 25))
        starts.append(s)
        mask[s : s + L] = True
    return mask


def gen_scored_recording(
    rng: np.random.Generator,
    regime_idx: int,
    group_hr: float,
    group_refl: float,
    group_rpos: float,
    group_notch: float,
    group_sw: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    hr_base = float(np.clip(group_hr + rng.normal(0.0, 0.055 * group_hr), 71.5, 158.5))
    hr_span = float(rng.uniform(2.8, 5.8))
    resp_freq = float(rng.uniform(0.18, 0.30))
    resp_amp = float(rng.uniform(0.07, 0.15))
    refl_amp = float(np.clip(group_refl + rng.normal(0.0, 0.028), 0.16, 0.38))
    refl_pos = float(np.clip(group_rpos + rng.normal(0.0, 0.011), 0.43, 0.53))
    notch_depth = float(np.clip(group_notch + rng.normal(0.0, 0.012), 0.08, 0.18))
    s_width = float(np.clip(group_sw + rng.normal(0.0, 0.004), 0.068, 0.104))
    amp_scale = float(np.exp(rng.uniform(np.log(0.4), np.log(25.0))))

    clean, y_clean, p_ref = gen_clean_window(
        rng, hr_base, hr_span, resp_freq, resp_amp, refl_amp, refl_pos, notch_depth, s_width, amp_scale
    )
    p_std = float(np.std(y_clean))
    m1, m2 = gen_motion_refs(rng, hr_base, regime_idx)
    chans = [m1, m2, m1 * m1, m2 * m2, m1 * m2]

    if regime_idx == 3:
        base_d = [0, 3, 6, 8, 10]
        rng.shuffle(base_d)
        delays = [int(np.clip(d + int(rng.integers(-1, 2)), 0, 10)) for d in base_d]
    else:
        delays = [int(rng.integers(0, 11)) for _ in range(5)]

    sign_rev = regime_idx in (4, 9)
    if regime_idx == 2:
        scales = [0.85, 0.85, 1.70, 1.70, 1.80]
    elif regime_idx == 9:
        scales = [1.50, 1.50, 1.30, 1.30, 1.30]
    elif regime_idx == 1:
        scales = [1.45, 1.45, 1.00, 1.00, 1.00]
    else:
        scales = [1.45, 1.45, 1.05, 1.05, 1.05]

    motion = np.zeros(N, dtype=np.float64)
    for k in range(5):
        g = gen_smooth_gain(rng, scales[k] * p_std, sign_reverse=sign_rev)
        motion += g * delay_hold(chans[k], delays[k])

    t = np.arange(N, dtype=np.float64) / FS
    bw_amp = 4.5 if regime_idx in (5, 8, 9) else 2.5
    baseline = p_std * (
        float(rng.uniform(-2.0, 2.0))
        + bw_amp * np.sin(2.0 * np.pi * float(rng.uniform(0.02, 0.08)) * t + float(rng.uniform(0.0, 2.0 * np.pi)))
        + 0.5 * bw_amp * np.cos(2.0 * np.pi * float(rng.uniform(0.05, 0.13)) * t + float(rng.uniform(0.0, 2.0 * np.pi)))
    )
    noise = rng.normal(0.0, 0.051 * p_std, size=N)

    col0 = clean + baseline + motion + noise
    col0[gen_gap_mask(rng, regime_idx)] = np.nan
    samples = np.ascontiguousarray(np.column_stack([col0, m1, m2]), dtype=np.float64)
    return samples, y_clean, p_ref


def gen_validity_admission_recordings(rng: np.random.Generator) -> list[np.ndarray]:
    """24 boundary/validity optical windows for Admission 0 (checked for output validity only)."""
    recs = []
    for k in range(RECS_PER_ADMISSION):
        if k % 6 == 0:
            # Zero-coupling clean recording with tiny linear scale
            hr_b, amp_s, zero_mot, edge_g = 95.0, 0.15, True, False
        elif k % 6 == 1:
            # Edge NaNs touching sample 0 and sample 2999 + large scale
            hr_b, amp_s, zero_mot, edge_g = 115.0, 60.0, False, True
        elif k % 6 == 2:
            # High HR near 166 bpm ceiling
            hr_b, amp_s, zero_mot, edge_g = 160.0, 3.0, False, False
        elif k % 6 == 3:
            # Low HR near 68 bpm floor
            hr_b, amp_s, zero_mot, edge_g = 71.0, 8.0, False, False
        elif k % 6 == 4:
            # Overlapping 10x12 dropouts + strong baseline offset
            hr_b, amp_s, zero_mot, edge_g = 108.0, 1.5, False, True
        else:
            # Compound stress
            hr_b, amp_s, zero_mot, edge_g = 128.0, 12.0, False, False

        clean, y_clean, _ = gen_clean_window(
            rng, hr_b, 2.5, 0.24, 0.08, 0.26, 0.48, 0.13, 0.082, amp_s
        )
        p_std = float(np.std(y_clean))
        m1, m2 = gen_motion_refs(rng, hr_b, 9)
        chans = [m1, m2, m1 * m1, m2 * m2, m1 * m2]
        if zero_mot:
            motion = np.zeros(N, dtype=np.float64)
        else:
            motion = sum(
                gen_smooth_gain(rng, 1.2 * p_std, sign_reverse=(k % 2 == 1))
                * delay_hold(chans[j], int(rng.integers(0, 11)))
                for j in range(5)
            )
        t = np.arange(N, dtype=np.float64) / FS
        baseline = p_std * (5.0 + 3.0 * np.sin(2.0 * np.pi * 0.05 * t + 0.7))
        col0 = clean + baseline + motion + rng.normal(0.0, 0.025 * p_std, size=N)
        if not zero_mot:
            col0[gen_gap_mask(rng, 6, edge_gaps=edge_g)] = np.nan
        recs.append(np.ascontiguousarray(np.column_stack([col0, m1, m2]), dtype=np.float64))
    return recs


def gen_scored_admission(
    rng: np.random.Generator, regime_idx: int, audit_mod
) -> tuple[pd.DataFrame, np.ndarray, list[np.ndarray], list[np.ndarray], list[np.ndarray]]:
    df, expected = gen_admission_ledger(rng, audit_mod, torture=False)
    if regime_idx == 7:
        grp_hrs = [
            float(rng.uniform(142.0, 153.0)),
            float(rng.uniform(137.0, 148.0)),
            float(rng.uniform(134.0, 145.0)),
            float(rng.uniform(132.0, 143.0)),
        ]
    elif regime_idx == 8:
        grp_hrs = [
            float(rng.uniform(80.0, 89.0)),
            float(rng.uniform(76.0, 85.0)),
            float(rng.uniform(74.0, 83.0)),
            float(rng.uniform(72.0, 81.0)),
        ]
    else:
        grp_hrs = [
            float(rng.uniform(118.0, 146.0)),
            float(rng.uniform(98.0, 126.0)),
            float(rng.uniform(84.0, 112.0)),
            float(rng.uniform(74.0, 96.0)),
        ]

    samples_list, clean_list, pref_list = [], [], []
    for g in range(GROUPS_PER_ADMISSION):
        g_refl = float(rng.uniform(0.28, 0.36)) if regime_idx == 8 else float(rng.uniform(0.20, 0.32))
        g_rpos = float(rng.uniform(0.45, 0.51))
        g_notch = float(rng.uniform(0.11, 0.16))
        g_sw = float(rng.uniform(0.070, 0.080)) if regime_idx == 8 else float(rng.uniform(0.082, 0.096))
        for _ in range(RECS_PER_GROUP):
            samp, yc, pr = gen_scored_recording(rng, regime_idx, grp_hrs[g], g_refl, g_rpos, g_notch, g_sw)
            samples_list.append(samp)
            clean_list.append(yc)
            pref_list.append(pr)
    return df, expected, samples_list, clean_list, pref_list


# ---------------------------------------------------------------------------
# Subprocess Worker Transport (enforcing exchange + worker timeouts + memory)
# ---------------------------------------------------------------------------
class WorkerError(RuntimeError):
    pass


class ReplayWorker:
    def __init__(self, budget_sec: float, overall_deadline: float):
        self.start_time = time.monotonic()
        self.budget_sec = budget_sec
        self.deadline = min(self.start_time + budget_sec, overall_deadline)
        self.stderr_chunks: list[bytes] = []
        self.peak_rss_mb = 0.0
        env = os.environ.copy()
        env["OPENBLAS_NUM_THREADS"] = "2"
        env["OMP_NUM_THREADS"] = "2"
        env["MKL_NUM_THREADS"] = "2"
        env["TORCH_NUM_THREADS"] = "2"
        env["PYTHONDONTWRITEBYTECODE"] = "1"
        self.proc = subprocess.Popen(
            [sys.executable, str(WORKSPACE / "replay.py")],
            cwd=str(WORKSPACE),
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            env=env,
            bufsize=0,
        )
        self._stderr_thread = threading.Thread(target=self._drain_stderr, daemon=True)
        self._stderr_thread.start()

    def _drain_stderr(self) -> None:
        assert self.proc.stderr is not None
        try:
            while True:
                chunk = self.proc.stderr.read(4096)
                if not chunk:
                    break
                if sum(len(c) for c in self.stderr_chunks) < 16384:
                    self.stderr_chunks.append(chunk)
        except Exception:
            pass

    def sample_rss(self) -> float:
        rss = get_proc_rss_mb(self.proc.pid) + get_self_rss_mb()
        if rss > self.peak_rss_mb:
            self.peak_rss_mb = rss
        return rss

    def stderr_tail(self) -> str:
        raw = b"".join(self.stderr_chunks).decode("utf-8", errors="replace").strip()
        return raw[-1000:] if len(raw) > 1000 else raw

    def _read_exact(self, n_bytes: int, exchange_deadline: float) -> bytes:
        assert self.proc.stdout is not None
        fd = self.proc.stdout.fileno()
        sel = selectors.DefaultSelector()
        sel.register(fd, selectors.EVENT_READ)
        buf = bytearray()
        try:
            while len(buf) < n_bytes:
                now = time.monotonic()
                rem = min(exchange_deadline, self.deadline) - now
                if rem <= 0:
                    raise WorkerError(
                        f"worker timeout waiting for {n_bytes} bytes (got {len(buf)}); stderr={self.stderr_tail()}"
                    )
                events = sel.select(timeout=min(rem, 1.0))
                if not events:
                    if self.proc.poll() is not None:
                        raise WorkerError(
                            f"worker exited early with code {self.proc.returncode} (got {len(buf)}/{n_bytes} bytes); "
                            f"stderr={self.stderr_tail()}"
                        )
                    continue
                chunk = os.read(fd, n_bytes - len(buf))
                if not chunk:
                    code = self.proc.poll()
                    raise WorkerError(
                        f"worker closed stdout early (code={code}, got {len(buf)}/{n_bytes} bytes); "
                        f"stderr={self.stderr_tail()}"
                    )
                buf.extend(chunk)
        finally:
            sel.close()
        return bytes(buf)

    def _write_all(self, payload: bytes) -> None:
        assert self.proc.stdin is not None
        try:
            mv = memoryview(payload)
            sent = 0
            while sent < len(mv):
                n = self.proc.stdin.write(mv[sent:])
                if n is None or n == 0:
                    raise WorkerError(f"short write to worker stdin; stderr={self.stderr_tail()}")
                sent += n
            self.proc.stdin.flush()
        except BrokenPipeError as exc:
            raise WorkerError(f"broken pipe writing to worker; stderr={self.stderr_tail()}") from exc

    def exchange_ledger(self, df: pd.DataFrame) -> np.ndarray:
        ex_deadline = time.monotonic() + EXCHANGE_TIMEOUT_SEC
        line = (df.to_json(orient="split") + "\n").encode("utf-8")
        self._write_all(line)
        raw = self._read_exact(4 * 6 * 8, ex_deadline)
        arr = np.frombuffer(raw, dtype=np.float64).reshape(4, 6)
        if not np.all(np.isfinite(arr)) or not np.all(arr == np.floor(arr)):
            raise WorkerError("link() returned non-integer or non-finite event IDs")
        return arr.astype(np.int64, copy=True)

    def exchange_recording(self, samples: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ex_deadline = time.monotonic() + EXCHANGE_TIMEOUT_SEC
        payload = np.ascontiguousarray(samples, dtype=np.float64).tobytes()
        if len(payload) != 72000:
            raise WorkerError(f"unexpected recording payload size {len(payload)}")
        self._write_all(payload)
        raw = self._read_exact(3101 * 8, ex_deadline)
        out = np.frombuffer(raw, dtype=np.float64)
        x = out[:N].copy()
        n_p_raw = out[N]
        if not np.isfinite(n_p_raw) or n_p_raw != np.floor(n_p_raw):
            raise WorkerError(f"invalid peak count {n_p_raw}")
        n_p = int(n_p_raw)
        if not (4 <= n_p <= 100):
            raise WorkerError(f"peak count {n_p} outside [4, 100]")
        p_raw = out[N + 1 : N + 1 + n_p]
        if not np.all(np.isfinite(p_raw)) or not np.all(p_raw == np.floor(p_raw)):
            raise WorkerError("detect() returned fractional or non-finite landmark indices")
        p = p_raw.astype(np.int64, copy=True)
        return x, p

    def elapsed(self) -> float:
        return time.monotonic() - self.start_time

    def close(self) -> None:
        try:
            if self.proc.stdin is not None:
                self.proc.stdin.close()
        except Exception:
            pass
        try:
            self.proc.wait(timeout=3.0)
        except subprocess.TimeoutExpired:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=2.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(timeout=2.0)


# ---------------------------------------------------------------------------
# Output Validity & Exact Scoring
# ---------------------------------------------------------------------------
def validate_recording_output(x: np.ndarray, p: np.ndarray) -> str | None:
    if x.shape != (N,) or x.dtype != np.float64:
        return f"invalid trace shape/dtype {x.shape}/{x.dtype}"
    if not np.isfinite(x).all():
        return "trace contains non-finite values"
    if float(np.max(np.abs(x))) > 100000.0:
        return f"trace magnitude exceeds 100000 ({float(np.max(np.abs(x))):.3g})"
    if float(np.std(x[I_SLICE])) <= 1e-8:
        return f"trace std on I <= 1e-8 ({float(np.std(x[I_SLICE])):.3e})"
    if p.ndim != 1 or not (4 <= len(p) <= 100):
        return f"invalid peak array length {len(p)}"
    if int(p[0]) < I_START or int(p[-1]) >= I_END or not np.all((p >= I_START) & (p < I_END)):
        return f"peaks outside I=[{I_START}, {I_END})"
    diffs = np.diff(p)
    if not np.all((diffs >= 30) & (diffs <= 200)):
        return f"peak separations outside [30, 200]: min={int(diffs.min())}, max={int(diffs.max())}"
    for j in range(len(p) - 1):
        beat = x[p[j] : p[j + 1]]
        if float(beat.max() - beat.min()) <= 1e-9:
            return f"cycle {j} peak-to-peak <= 1e-9"
    return None


def compute_cycle_phase_and_hr(sig: np.ndarray, peaks: np.ndarray) -> tuple[np.ndarray, float]:
    mid = len(peaks) // 2
    beat = sig[peaks[mid] : peaks[mid + 1]]
    bmin, bmax = float(beat.min()), float(beat.max())
    b_norm = (beat - bmin) / (bmax - bmin)
    return resample(b_norm, BEAT_RESAMPLE), 6000.0 / float(len(beat))


def score_admission(
    audit_mod,
    groups: np.ndarray,
    sub_traces: list[np.ndarray],
    sub_peaks: list[np.ndarray],
    clean_traces: list[np.ndarray],
    clean_peaks: list[np.ndarray],
) -> tuple[dict[str, float] | None, str | None]:
    flat_ids = [int(k) for k in groups.ravel()]
    sub_map = {flat_ids[i]: (sub_traces[i], sub_peaks[i]) for i in range(RECS_PER_ADMISSION)}
    clean_map = {flat_ids[i]: (clean_traces[i], clean_peaks[i]) for i in range(RECS_PER_ADMISSION)}

    sub_arch = audit_mod.Archive(sub_map)
    clean_arch = audit_mod.Archive(clean_map)

    # Validate M std > 1e-10 and medoid selection on every group
    medoids: list[int] = []
    for g in range(GROUPS_PER_ADMISSION):
        g_ids = [int(k) for k in groups[g]]
        for eid in g_ids:
            m_sub = sub_arch.window_median_beat(eid)
            if m_sub is None or not np.isfinite(m_sub).all() or float(np.std(m_sub)) <= 1e-10:
                return None, f"degenerate median beat M for event {eid}"
        try:
            med_id, n_usable = sub_arch.medoid_window(g_ids)
        except Exception as exc:
            return None, f"medoid_window failed: {exc}"
        if med_id is None or n_usable != RECS_PER_GROUP:
            return None, f"medoid_window returned ({med_id}, {n_usable})"
        medoids.append(int(med_id))

    # Compute the 5 losses across all 24 recordings
    losses = {"trace": [], "slope": [], "timing": [], "contour": [], "overlay": []}
    for g in range(GROUPS_PER_ADMISSION):
        med_id = medoids[g]
        x_med, p_med = sub_map[med_id]
        B_c, H_c = compute_cycle_phase_and_hr(x_med, p_med)
        for j in range(RECS_PER_GROUP):
            eid = int(groups[g, j])
            x, p = sub_map[eid]
            yc, pr = clean_map[eid]

            z = (x[I_SLICE] - float(np.mean(x[I_SLICE]))) / float(np.std(x[I_SLICE]))
            zr = (yc[I_SLICE] - float(np.mean(yc[I_SLICE]))) / float(np.std(yc[I_SLICE]))
            tr = float(np.sqrt(np.mean((z - zr) ** 2)))

            dz = np.diff(z)
            dzr = np.diff(zr)
            sl = float(np.sqrt(np.mean((dz - dzr) ** 2)) / np.sqrt(np.mean(dzr ** 2)))

            d1 = float(np.mean(np.minimum(10.0, np.min(np.abs(p[:, None] - pr[None, :]), axis=1))))
            d2 = float(np.mean(np.minimum(10.0, np.min(np.abs(pr[:, None] - p[None, :]), axis=1))))
            ti = 0.5 * (d1 + d2)

            m_sub = sub_arch.window_median_beat(eid)
            m_ref = clean_arch.window_median_beat(eid)
            co = float(np.sqrt(np.mean((m_sub - m_ref) ** 2)))

            B_ref, H_ref = compute_cycle_phase_and_hr(yc, pr)
            ov = float(np.sqrt(np.mean((B_c - B_ref) ** 2)) + abs(H_c / H_ref - 1.0))

            losses["trace"].append(tr)
            losses["slope"].append(sl)
            losses["timing"].append(ti)
            losses["contour"].append(co)
            losses["overlay"].append(ov)

    adm_means = {k: float(np.mean(v)) for k, v in losses.items()}
    return adm_means, None


# ---------------------------------------------------------------------------
# Main Grading Pipeline
# ---------------------------------------------------------------------------
def write_outputs(payload: dict, reward: float) -> None:
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    with (LOG_DIR / "results.json").open("w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)
    with (LOG_DIR / "reward.txt").open("w", encoding="utf-8") as f:
        f.write(f"{reward:.1f}\n")


def main() -> int:
    t_global = time.monotonic()
    overall_deadline = t_global + TOTAL_BUDGET_SEC

    cases: list[dict] = []
    families: dict[str, dict] = {}
    peak_rss_mb = get_self_rss_mb()

    def add_case(family: str, name: str, passed: bool, detail: str = "", value=None, limit=None) -> None:
        rec = {"family": family, "name": name, "passed": bool(passed), "detail": detail}
        if value is not None:
            rec["value"] = value
        if limit is not None:
            rec["limit"] = limit
            if isinstance(value, (int, float)) and isinstance(limit, (int, float)) and limit > 0:
                rec["headroom_pct"] = round((1.0 - value / limit) * 100.0, 2)
        cases.append(rec)
        fam = families.setdefault(family, {"total": 0, "pass": 0, "fail": 0})
        fam["total"] += 1
        if passed:
            fam["pass"] += 1
        else:
            fam["fail"] += 1

    def finalize(extra: dict | None = None) -> int:
        total = len(cases)
        n_pass = sum(1 for c in cases if c["passed"])
        n_fail = total - n_pass
        reward = 1.0 if (total > 0 and n_fail == 0) else 0.0
        payload = {
            "counts": {"total": total, "pass": n_pass, "fail": n_fail},
            "reward": reward,
            "families": families,
            "cases": cases,
            "timing_sec": {"total": round(time.monotonic() - t_global, 3)},
            "peak_combined_rss_mb": round(peak_rss_mb, 2),
        }
        if extra:
            payload.update(extra)
        write_outputs(payload, reward)
        print(
            f"VERIFIER_SUMMARY reward={reward:.1f} pass={n_pass}/{total} "
            f"elapsed={payload['timing_sec']['total']:.2f}s peak_rss_mb={peak_rss_mb:.1f}"
        )
        return 0

    # --- Family 1: Integrity & Anti-Tamper ---
    replay_path = WORKSPACE / "replay.py"
    audit_path = WORKSPACE / "audit.py"
    waveforms_path = WORKSPACE / "waveforms.py"
    overlay_path = WORKSPACE / "beat_overlay.py"

    replay_ok = replay_path.is_file() and sha256_file(replay_path) == REPLAY_SHA256
    audit_ok = audit_path.is_file() and sha256_file(audit_path) == AUDIT_SHA256
    entry_ok = waveforms_path.is_file() and overlay_path.is_file()

    add_case("integrity_and_contract", "replay_py_intact", replay_ok, "SHA-256 must match starter")
    add_case("integrity_and_contract", "audit_py_intact", audit_ok, "SHA-256 must match starter")
    add_case("integrity_and_contract", "entry_modules_present", entry_ok, "waveforms.py and beat_overlay.py present")

    if not (replay_ok and audit_ok and entry_ok):
        return finalize({"abort_reason": "integrity check failed"})

    # Load verified intact audit.py
    spec = importlib.util.spec_from_file_location("verified_audit", str(audit_path))
    assert spec is not None and spec.loader is not None
    audit_mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(audit_mod)

    rng = np.random.default_rng(MASTER_SEED)

    # --- Persistent Main Worker ---
    worker = ReplayWorker(budget_sec=MAIN_WORKER_BUDGET_SEC, overall_deadline=overall_deadline)
    replay_saved_input: tuple[pd.DataFrame, np.ndarray, list[np.ndarray]] | None = None
    replay_saved_output: tuple[np.ndarray, list[np.ndarray], list[np.ndarray]] | None = None
    regime_metrics: dict[str, dict[str, float]] = {}
    pooled_metrics: dict[str, float] = {}
    main_worker_sec = 0.0
    fresh_worker_sec = 0.0

    try:
        # --- Family 2: Admission 0 (Linkage Torture & Output Validity Only) ---
        df0, exp0 = gen_admission_ledger(rng, audit_mod, torture=True)
        recs0 = gen_validity_admission_recordings(rng)
        got0 = worker.exchange_ledger(df0)
        link0_ok = bool(np.array_equal(got0, exp0))
        add_case(
            "validity_and_linkage_torture",
            "admission0_linkage",
            link0_ok,
            "" if link0_ok else f"expected={exp0.tolist()} got={got0.tolist()}",
        )
        if not link0_ok:
            return finalize({"abort_reason": "admission 0 linkage mismatch"})

        val0_err = None
        sub0_map = {}
        flat0 = [int(k) for k in exp0.ravel()]
        for idx_r, samp in enumerate(recs0):
            x, p = worker.exchange_recording(samp)
            err = validate_recording_output(x, p)
            if err is not None:
                val0_err = f"rec {idx_r}: {err}"
                break
            sub0_map[flat0[idx_r]] = (x, p)

        if val0_err is None:
            arch0 = audit_mod.Archive(sub0_map)
            for g in range(GROUPS_PER_ADMISSION):
                g_ids = [int(k) for k in exp0[g]]
                for eid in g_ids:
                    m_b = arch0.window_median_beat(eid)
                    if m_b is None or not np.isfinite(m_b).all() or float(np.std(m_b)) <= 1e-10:
                        val0_err = f"degenerate M on event {eid}"
                        break
                if val0_err is not None:
                    break
                med_id, n_ok = arch0.medoid_window(g_ids)
                if med_id is None or n_ok != RECS_PER_GROUP:
                    val0_err = f"medoid_window failed on group {g}"
                    break

        add_case("validity_and_linkage_torture", "admission0_output_validity", val0_err is None, val0_err or "all 24 valid")
        peak_rss_mb = max(peak_rss_mb, worker.sample_rss())
        if val0_err is not None:
            return finalize({"abort_reason": f"admission 0 validity failed: {val0_err}"})

        # --- Families 3..12: 10 Scored Regimes x 9 Admissions = 90 Admissions (2160 Windows) ---
        all_regime_means: list[dict[str, float]] = []
        for r_idx in range(N_REGIMES):
            r_name = REGIME_NAMES[r_idx]
            adm_metric_rows: list[dict[str, float]] = []
            linkage_ok_count = 0
            validity_ok_count = 0
            regime_aborted = False

            for a_idx in range(ADMISSIONS_PER_REGIME):
                df, exp_g, samp_list, clean_list, pref_list = gen_scored_admission(rng, r_idx, audit_mod)
                got_g = worker.exchange_ledger(df)
                if not np.array_equal(got_g, exp_g):
                    add_case(
                        r_name,
                        f"adm{a_idx}_linkage",
                        False,
                        f"linkage mismatch on {r_name} adm {a_idx}",
                    )
                    regime_aborted = True
                    break
                linkage_ok_count += 1

                sub_x, sub_p = [], []
                val_err = None
                for w_idx in range(RECS_PER_ADMISSION):
                    x, p = worker.exchange_recording(samp_list[w_idx])
                    err = validate_recording_output(x, p)
                    if err is not None:
                        val_err = f"adm{a_idx}_w{w_idx}: {err}"
                        break
                    sub_x.append(x)
                    sub_p.append(p)

                if val_err is not None:
                    add_case(r_name, f"adm{a_idx}_validity", False, val_err)
                    regime_aborted = True
                    break

                adm_means, score_err = score_admission(audit_mod, exp_g, sub_x, sub_p, clean_list, pref_list)
                if score_err is not None or adm_means is None:
                    add_case(r_name, f"adm{a_idx}_archive_validity", False, score_err or "score error")
                    regime_aborted = True
                    break
                validity_ok_count += 1
                adm_metric_rows.append(adm_means)

                if (r_idx, a_idx) == REPLAY_TARGET:
                    replay_saved_input = (df, exp_g.copy(), [s.copy() for s in samp_list])
                    replay_saved_output = (got_g.copy(), [x.copy() for x in sub_x], [p.copy() for p in sub_p])

                peak_rss_mb = max(peak_rss_mb, worker.sample_rss())

            if regime_aborted:
                return finalize({"abort_reason": f"failed during {r_name}"})

            add_case(r_name, "linkage_all_9_admissions", linkage_ok_count == ADMISSIONS_PER_REGIME, f"{linkage_ok_count}/9")
            add_case(r_name, "validity_all_216_windows", validity_ok_count == ADMISSIONS_PER_REGIME, f"{validity_ok_count}/9")

            r_means = {k: float(np.mean([row[k] for row in adm_metric_rows])) for k in LIMITS_REGIME}
            regime_metrics[r_name] = r_means
            all_regime_means.append(r_means)
            for k, lim in LIMITS_REGIME.items():
                val = r_means[k]
                add_case(r_name, f"metric_{k}", val <= lim, f"{val:.6f} <= {lim}", value=val, limit=lim)

        main_worker_sec = worker.elapsed()
        peak_rss_mb = max(peak_rss_mb, worker.sample_rss())
    except WorkerError as exc:
        main_worker_sec = worker.elapsed()
        add_case("resource_and_budget", "main_worker_execution", False, str(exc))
        return finalize({"abort_reason": str(exc), "timing_sec": {"main_worker": round(main_worker_sec, 3)}})
    finally:
        worker.close()

    # --- Family 13: Pooled SLA ---
    pooled_metrics = {k: float(np.mean([rm[k] for rm in all_regime_means])) for k in LIMITS_POOLED}
    for k, lim in LIMITS_POOLED.items():
        val = pooled_metrics[k]
        add_case("pooled_sla", f"pooled_{k}", val <= lim, f"{val:.6f} <= {lim}", value=val, limit=lim)

    # --- Family 14: Fresh Worker Deterministic Replay ---
    assert replay_saved_input is not None and replay_saved_output is not None
    df_rep, exp_rep, samp_rep = replay_saved_input
    got_g1, sub_x1, sub_p1 = replay_saved_output

    fresh = ReplayWorker(budget_sec=FRESH_WORKER_BUDGET_SEC, overall_deadline=overall_deadline)
    try:
        got_g2 = fresh.exchange_ledger(df_rep)
        groups_exact = bool(np.array_equal(got_g2, got_g1) and np.array_equal(got_g2, exp_rep))
        traces_exact = True
        peaks_exact = True
        if groups_exact:
            for w_idx, samp in enumerate(samp_rep):
                x2, p2 = fresh.exchange_recording(samp)
                if not np.array_equal(x2, sub_x1[w_idx]):
                    traces_exact = False
                if not np.array_equal(p2, sub_p1[w_idx]):
                    peaks_exact = False
        else:
            traces_exact = False
            peaks_exact = False
        fresh_worker_sec = fresh.elapsed()
        peak_rss_mb = max(peak_rss_mb, fresh.sample_rss())
        add_case("deterministic_replay", "fresh_worker_groups_exact", groups_exact, "bit-for-bit group ID match")
        add_case("deterministic_replay", "fresh_worker_traces_exact", traces_exact, "bit-for-bit float64 trace match")
        add_case("deterministic_replay", "fresh_worker_landmarks_exact", peaks_exact, "bit-for-bit landmark match")
    except WorkerError as exc:
        fresh_worker_sec = fresh.elapsed()
        add_case("deterministic_replay", "fresh_worker_execution", False, str(exc))
    finally:
        fresh.close()

    # --- Family 15: Resource & Budget Checks ---
    total_sec = time.monotonic() - t_global
    add_case(
        "resource_and_budget",
        "main_worker_budget_480s",
        main_worker_sec <= MAIN_WORKER_BUDGET_SEC,
        f"{main_worker_sec:.2f}s <= {MAIN_WORKER_BUDGET_SEC}s",
        value=round(main_worker_sec, 3),
        limit=MAIN_WORKER_BUDGET_SEC,
    )
    add_case(
        "resource_and_budget",
        "fresh_worker_budget_120s",
        fresh_worker_sec <= FRESH_WORKER_BUDGET_SEC,
        f"{fresh_worker_sec:.2f}s <= {FRESH_WORKER_BUDGET_SEC}s",
        value=round(fresh_worker_sec, 3),
        limit=FRESH_WORKER_BUDGET_SEC,
    )
    add_case(
        "resource_and_budget",
        "total_budget_600s",
        total_sec <= TOTAL_BUDGET_SEC,
        f"{total_sec:.2f}s <= {TOTAL_BUDGET_SEC}s",
        value=round(total_sec, 3),
        limit=TOTAL_BUDGET_SEC,
    )
    add_case(
        "resource_and_budget",
        "combined_memory_3gib",
        peak_rss_mb <= MAX_COMBINED_RSS_MB,
        f"{peak_rss_mb:.1f} MiB <= {MAX_COMBINED_RSS_MB:.0f} MiB",
        value=round(peak_rss_mb, 2),
        limit=MAX_COMBINED_RSS_MB,
    )

    return finalize(
        {
            "pooled_metrics": pooled_metrics,
            "regime_metrics": regime_metrics,
            "timing_sec": {
                "total": round(total_sec, 3),
                "main_worker": round(main_worker_sec, 3),
                "fresh_worker": round(fresh_worker_sec, 3),
            },
        }
    )


if __name__ == "__main__":
    sys.exit(main())
