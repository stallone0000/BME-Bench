"""Independent hidden workload generator for retrospective PPG audit verification."""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.signal import butter, filtfilt, find_peaks

FS = 100
N = 3000
I_START = 150
I_END = 2850
I_SLICE = slice(I_START, I_END)
MASTER_SEED = 749182635

REGIME_NAMES = [
    "R0_baseline_multidelay",
    "R1_harmonic_overlap",
    "R2_strong_quadratic_cross",
    "R3_gain_reversal_drift",
    "R4_max_delay_dispersion",
    "R5_overlapping_gaps",
    "R6_motion_transients",
    "R7_tachycardia_high_rate",
    "R8_bradycardia_deep_reflection",
    "R9_combined_stress_shift",
]


def bandpass(sig: np.ndarray, lo: float = 0.5, hi: float = 8.0, fs: int = FS, order: int = 3) -> np.ndarray:
    b, a = butter(order, [lo / (fs / 2), hi / (fs / 2)], btype="band")
    return filtfilt(b, a, sig)


def shift_hold(x: np.ndarray, d: int) -> np.ndarray:
    if d <= 0:
        return x.copy()
    out = np.empty_like(x)
    out[:d] = x[0]
    out[d:] = x[:-d]
    return out


def _wdiff(u: np.ndarray, c: np.ndarray | float) -> np.ndarray:
    return ((u - c + 0.5) % 1.0) - 0.5


def reference_peaks(y_clean: np.ndarray) -> np.ndarray:
    z = (y_clean - y_clean.mean()) / y_clean.std(ddof=0)
    peaks, _ = find_peaks(z, distance=33, prominence=0.4)
    return peaks[(peaks >= I_START) & (peaks < I_END)]


def _max_run(mask: np.ndarray) -> int:
    if not mask.any():
        return 0
    padded = np.concatenate([[False], mask, [False]])
    d = np.diff(padded.astype(np.int8))
    return int((np.where(d == -1)[0] - np.where(d == 1)[0]).max())


def _smooth_gain(
    rng: np.random.Generator, t_norm: np.ndarray, scale: float, force_reversal: bool = False
) -> np.ndarray:
    p1 = t_norm
    p2 = 0.5 * (3.0 * t_norm**2 - 1.0)
    p3 = 0.5 * (5.0 * t_norm**3 - 3.0 * t_norm)
    if force_reversal:
        sign = float(rng.choice([-1.0, 1.0]))
        g = sign * (
            rng.uniform(0.9, 1.3) * p1
            + rng.uniform(-0.32, 0.32) * p2
            + rng.uniform(-0.20, 0.20) * p3
            + rng.uniform(-0.12, 0.12)
        )
    else:
        g = (
            rng.normal(0.0, 1.0)
            + rng.normal(0.0, 0.58) * p1
            + rng.normal(0.0, 0.34) * p2
            + rng.normal(0.0, 0.16) * p3
        )
    g_rms = float(np.sqrt(np.mean(g**2))) + 1e-12
    return g * (scale / g_rms)


def build_admission_ledger(
    rng: np.random.Generator,
    edge_stress: bool = False,
) -> tuple[pd.DataFrame, pd.DataFrame, np.ndarray]:
    """Generate an adversarial event-sourced ledger for one admission.

    Returns (ledger_df, canonical_df, expected_groups_4x6).
    """
    t0 = int(rng.integers(1_700_000_000, 1_760_000_000))
    n_events = 38
    if edge_stress:
        # Include 0 and very large IDs (still exact in float64 < 2^53)
        pool = [0, 1, 999_999_991, 999_999_997]
        extra = rng.choice(np.arange(10, 500_000, dtype=np.int64), size=n_events - len(pool), replace=False)
        ids = np.array(pool + extra.tolist(), dtype=np.int64)
        rng.shuffle(ids)
    else:
        ids = rng.choice(np.arange(0, 600_000, dtype=np.int64), size=n_events, replace=False)

    ptr = 0

    def take(k: int) -> list[int]:
        nonlocal ptr
        out = [int(x) for x in ids[ptr : ptr + k]]
        ptr += k
        return out

    g1_ids = take(6)
    g2_ids = take(6)
    g3_ids = take(6)
    g4_ids = take(6)
    dist_ids = take(14)

    # Authoritative records: eid -> (second, kind, grade, reason)
    auth: dict[int, tuple[int, str, int, str | None]] = {}

    # Group 1: confirmed alerts (grade 4, exact "Change Ablett score"); min second = t0
    g1_times = [t0] + [t0 + int(rng.integers(120, 64_800)) for _ in range(5)]
    rng.shuffle(g1_times)
    for eid, sec in zip(g1_ids, g1_times):
        auth[eid] = (sec, "alert", 4, "Change Ablett score")

    # Group 2: dismissed alerts (grade 3, "False Alert" or "No Idea", in [t0 - 21600, t0))
    g2_times = [t0 - 21600, t0 - 1] + [t0 - int(rng.integers(30, 21500)) for _ in range(4)]
    rng.shuffle(g2_times)
    for idx_i, (eid, sec) in enumerate(zip(g2_ids, g2_times)):
        reason = "False Alert" if (idx_i % 2 == 0) else "No Idea"
        auth[eid] = (sec, "alert", 3, reason)

    # Group 3: false positive alerts (grade 3, |sec - t0| > 21600, non-null, != Change Ablett score, no 'noise')
    g3_times = [
        t0 - 21601,
        t0 + 21601,
        t0 - int(rng.integers(25_000, 90_000)),
        t0 + int(rng.integers(25_000, 90_000)),
        t0 - int(rng.integers(22_000, 70_000)),
        t0 + int(rng.integers(22_000, 70_000)),
    ]
    g3_reasons = [
        "False Alert",
        "No Idea",
        "Artifact",
        "change ablett score",  # wrong case -> NOT excluded!
        "false alert",  # wrong case -> valid in group 3 (>21600s)
        "Motion spike",
    ]
    rng.shuffle(g3_times)
    for eid, sec, rsn in zip(g3_ids, g3_times, g3_reasons):
        auth[eid] = (sec, "alert", 3, rsn)

    # Distractor alerts (all excluded from groups 1-3, but all count for 300s stable distance!)
    d_alert_specs = [
        (t0, "alert", 3, "False Alert"),  # exact T: excluded from G2 (open upper) & G3
        (t0 + 21600, "alert", 3, "No Idea"),  # exact T+21600: excluded from G3 (strict >)
        (t0 - 21600, "alert", 3, "Artifact"),  # exact T-21600 with non-dismissed reason
        (t0 + 35_000, "alert", 3, "Change Ablett score"),  # grade 3 Change Ablett -> excluded from G1 & G3
        (t0 - 42_000, "alert", 3, None),  # null reason -> excluded from G3
        (t0 + 48_000, "alert", 3, "Noised data"),  # noise substring -> excluded
        (t0 - 51_000, "alert", 3, "Background NOISE"),  # case-insensitive noise -> excluded
        (t0 + 55_000, "alert", 3, "sensor_noised_clip"),  # noise substring -> excluded
        (t0 - 4_500, "alert", 4, "change ablett score"),  # wrong case -> MUST NOT shift T!
        (t0 - 1_200, "alert", 4, "False Alert"),  # grade 4 non-change -> still blocks stable within 300s!
        (t0 - 120_000, "alert", 3, "Noised data"),  # far excluded alert for 299s/300s stable boundary trap
    ]
    for eid, spec in zip(dist_ids[:11], d_alert_specs):
        auth[eid] = spec

    all_alert_times = np.array([sec for sec, knd, _, _ in auth.values() if knd == "alert"], dtype=np.int64)

    # Distractor stable events:
    # 1) stable grade 3 at EXACT 299s from an excluded alert (t0 - 120000) -> MUST be excluded!
    auth[dist_ids[11]] = (t0 - 120_000 + 299, "stable", 3, None)
    # 2) stable grade 3 at EXACT 299s from another excluded alert (t0 - 42000 null reason)
    auth[dist_ids[12]] = (t0 - 42_000 - 299, "stable", 3, "Routine")
    # 3) stable grade 4 far from all alerts -> MUST be excluded (grade != 3)
    auth[dist_ids[13]] = (t0 - 200_000, "stable", 4, None)

    # Group 4: stable grade 3 events >= 300s from EVERY alert
    g4_times = [t0 - 120_000 - 300]  # exact 300s boundary from an excluded alert!
    # Verify exact 300s point isn't < 300s from any other alert
    while np.any(np.abs(all_alert_times - g4_times[0]) < 300):
        g4_times[0] -= 1000
    while len(g4_times) < 6:
        cand = t0 + int(rng.integers(-180_000, 180_000))
        if np.all(np.abs(all_alert_times - cand) >= 300) and cand not in g4_times:
            g4_times.append(cand)
    for idx_i, (eid, sec) in enumerate(zip(g4_ids, g4_times)):
        # Stable events can have null or non-null reason
        rsn = None if idx_i % 2 == 0 else "Scheduled check"
        auth[eid] = (sec, "stable", 3, rsn)

    # Build event-sourced fragment rows with revisions, duplicates, cross-field pollution, null overrides
    rows = []
    for eid, (sec, kind, grade, reason) in auth.items():
        # Open revisions
        n_open_rev = int(rng.integers(1, 4))
        open_revs = sorted(rng.choice(np.arange(0, 10), size=n_open_rev, replace=False).tolist())
        for r_pos, rev in enumerate(open_revs):
            is_final = (r_pos == len(open_revs) - 1)
            r_sec = float(sec) if is_final else float(sec + int(rng.choice([-40_000, -500, 500, 40_000])))
            r_kind = kind if is_final else ("stable" if kind == "alert" else "alert")
            # Inject cross-field garbage on open rows (must be ignored per CONTRACT.md)
            if rng.random() < 0.35:
                garb_g = float(rng.choice([3, 4]))
                garb_r = str(rng.choice(["Change Ablett score", "Noised data", "False Alert"]))
            else:
                garb_g = np.nan
                garb_r = None
            row = (eid, "open", int(rev), r_sec, r_kind, garb_g, garb_r)
            rows.append(row)
            if rng.random() < 0.25:
                rows.append(row)  # exact duplicate repeat

        # Review revisions
        n_rev = int(rng.integers(2, 4)) if (reason is None or eid in dist_ids[:5]) else int(rng.integers(1, 4))
        rev_nums = sorted(rng.choice(np.arange(0, 10), size=n_rev, replace=False).tolist())
        for r_pos, rev in enumerate(rev_nums):
            is_final = (r_pos == len(rev_nums) - 1)
            if is_final:
                r_grade = float(grade)
                r_reason = reason
            else:
                # Earlier misleading revision (e.g. non-null overwritten later by null, or fake Change Ablett score!)
                r_grade = float(4 if grade == 3 else 3)
                r_reason = str(rng.choice(["Change Ablett score", "False Alert", "No Idea", "Noised data"]))
            # Inject cross-field garbage on review rows (must be ignored per CONTRACT.md)
            if rng.random() < 0.35:
                garb_s = float(t0 - 99_999)
                garb_k = str(rng.choice(["alert", "stable"]))
            else:
                garb_s = np.nan
                garb_k = None
            row = (eid, "review", int(rev), garb_s, garb_k, r_grade, r_reason)
            rows.append(row)
            if rng.random() < 0.25:
                rows.append(row)  # exact duplicate repeat

    rng.shuffle(rows)
    ledger_df = pd.DataFrame(
        rows,
        columns=["event", "field", "revision", "second", "kind", "grade", "reason"],
    )
    # Assign non-trivial shuffled index (tests "The DataFrame index has no meaning")
    rand_idx = rng.choice(np.arange(-5000, 50000), size=len(ledger_df), replace=False)
    ledger_df.index = rand_idx

    # Build canonical DataFrame for cross-checking against audit.strata
    canon_rows = []
    for eid, (sec, kind, grade, reason) in sorted(auth.items()):
        canon_rows.append(
            {
                "event": eid,
                "alert_dt": pd.Timestamp(sec, unit="s", tz="UTC"),
                "kind": kind,
                "current_ablett": grade,
                "possible_reason": reason,
            }
        )
    canon_df = pd.DataFrame(canon_rows).set_index("event")
    expected = np.array(
        [sorted(g1_ids), sorted(g2_ids), sorted(g3_ids), sorted(g4_ids)],
        dtype=np.int64,
    )
    return ledger_df, canon_df, expected


def sample_group_params(rng: np.random.Generator, regime_idx: int, group_idx: int) -> dict:
    if regime_idx == 7:  # tachycardia
        hr_g = float(rng.uniform(132.0, 154.0))
    elif regime_idx == 8:  # bradycardia + deep reflection
        hr_g = float(rng.uniform(74.0, 86.0))
    else:
        # Clinical progression trend across groups (stable lower, confirmed higher)
        base_map = {0: 112.0, 1: 102.0, 2: 96.0, 3: 84.0}
        hr_g = float(np.clip(base_map[group_idx] + rng.uniform(-12.0, 16.0), 76.0, 144.0))
    return {
        "hr": hr_g,
        "w_up": float(rng.uniform(0.054, 0.068)),
        "w_dn": float(rng.uniform(0.090, 0.115)),
        "a_refl": float(rng.uniform(0.32, 0.44)) if regime_idx == 8 else float(rng.uniform(0.22, 0.38)),
        "u_n_off": float(rng.uniform(0.17, 0.22)),
        "u_r_gap": float(rng.uniform(0.10, 0.135)),
        "a_dip": float(rng.uniform(0.10, 0.16)) if regime_idx == 8 else float(rng.uniform(0.06, 0.12)),
    }


def generate_window(
    rng: np.random.Generator,
    regime_idx: int,
    group_params: dict,
    is_outlier: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Generate one (3000, 3) float64 input recording and its clean bandpassed target trace."""
    t = np.arange(N, dtype=np.float64) / FS
    t_norm = 2.0 * (t / 30.0) - 1.0

    # --- Clean physiological PPG ---
    hr_base = group_params["hr"]
    if is_outlier:
        hr_base = float(np.clip(hr_base * (1.0 + rng.choice([-1.0, 1.0]) * rng.uniform(0.09, 0.12)), 72.0, 160.0))
    else:
        hr_base = float(np.clip(hr_base * (1.0 + rng.normal(0.0, 0.032)), 71.0, 161.0))

    f_resp = float(rng.uniform(0.18, 0.34))
    rsa_amp = float(rng.uniform(1.5, 4.5))
    ramp_amp = float(rng.uniform(-5.0, 5.0)) if regime_idx != 7 else float(rng.uniform(-10.0, 10.0))
    f_slow = float(rng.uniform(0.03, 0.08))
    slow_hr = float(rng.uniform(-3.0, 3.0))
    hr_t = np.clip(
        hr_base
        + ramp_amp * (t / 30.0 - 0.5)
        + rsa_amp * np.sin(2.0 * np.pi * f_resp * t + rng.uniform(0.0, 2.0 * np.pi))
        + slow_hr * np.sin(2.0 * np.pi * f_slow * t + rng.uniform(0.0, 2.0 * np.pi)),
        70.0,
        164.0,
    )
    inst_f = hr_t / 60.0
    phase = float(rng.uniform(0.0, 1.0)) + np.cumsum(inst_f) / FS
    u = phase % 1.0

    w_up = float(np.clip(group_params["w_up"] + rng.normal(0.0, 0.004), 0.048, 0.075))
    w_dn = float(np.clip(group_params["w_dn"] + rng.normal(0.0, 0.006), 0.080, 0.125))
    a_refl_0 = group_params["a_refl"] + (float(rng.choice([-0.15, 0.15])) if is_outlier else float(rng.normal(0.0, 0.024)))
    a_refl_0 = float(np.clip(a_refl_0, 0.15, 0.48))
    u_n_off = float(
        np.clip(group_params["u_n_off"] + (rng.uniform(-0.04, 0.04) if is_outlier else rng.normal(0.0, 0.009)), 0.15, 0.25)
    )
    u_r_gap = float(np.clip(group_params["u_r_gap"] + rng.normal(0.0, 0.009), 0.09, 0.15))
    a_dip_0 = float(np.clip(group_params["a_dip"] + rng.normal(0.0, 0.015), 0.04, 0.18))

    mod_slow = np.sin(2.0 * np.pi * rng.uniform(0.03, 0.07) * t + rng.uniform(0.0, 2.0 * np.pi))
    a_refl_t = np.clip(a_refl_0 * (1.0 + 0.15 * mod_slow), 0.12, 0.52)
    u_n_t = 0.22 + u_n_off + 0.012 * np.cos(2.0 * np.pi * 0.045 * t + rng.uniform(0.0, 2.0 * np.pi))
    u_r_t = u_n_t + u_r_gap

    d_s = _wdiff(u, 0.22)
    sig_s = np.where(d_s < 0.0, w_up, w_dn)
    pulse = np.exp(-0.5 * (d_s / sig_s) ** 2)
    pulse -= a_dip_0 * np.exp(-0.5 * (_wdiff(u, u_n_t) / 0.045) ** 2)
    pulse += a_refl_t * np.exp(-0.5 * (_wdiff(u, u_r_t) / 0.095) ** 2)

    m_resp = float(rng.uniform(0.24, 0.35)) if regime_idx == 8 else float(rng.uniform(0.08, 0.22))
    env = 1.0 + m_resp * np.sin(2.0 * np.pi * f_resp * t + rng.uniform(0.0, 2.0 * np.pi)) + rng.uniform(-0.12, 0.12) * t_norm
    env = np.clip(env, 0.45, 1.7)

    sensor_scale = float(10.0 ** rng.uniform(-0.5, 1.7)) if regime_idx == 9 else float(10.0 ** rng.uniform(-0.2, 1.1))
    clean_raw = sensor_scale * env * pulse
    y_clean = bandpass(clean_raw)
    sig_p = float(y_clean[I_SLICE].std(ddof=0))

    # --- Calibrated contact-motion references m1, m2 ---
    b_bb, a_bb = butter(2, [0.30 / 50.0, 12.5 / 50.0], btype="band")
    w1 = filtfilt(b_bb, a_bb, rng.normal(size=N))
    w2 = filtfilt(b_bb, a_bb, rng.normal(size=N))
    w1 /= w1.std(ddof=0)
    w2 /= w2.std(ddof=0)

    f_mean = float(inst_f.mean())
    osc1 = np.zeros(N, dtype=np.float64)
    osc2 = np.zeros(N, dtype=np.float64)
    if regime_idx == 1:  # harmonic overlap
        for mult, amp in [(1.0, 1.0), (2.0, 0.65), (3.0, 0.35)]:
            fm = float(np.clip(mult * f_mean + rng.uniform(-0.14, 0.14), 0.65, 7.6))
            ph1 = 2.0 * np.pi * (fm * t + 0.35 * np.sin(2.0 * np.pi * rng.uniform(0.11, 0.22) * t + rng.uniform(0.0, 2.0 * np.pi))) + rng.uniform(0.0, 2.0 * np.pi)
            ph2 = 2.0 * np.pi * (fm * t + 0.35 * np.cos(2.0 * np.pi * rng.uniform(0.11, 0.22) * t + rng.uniform(0.0, 2.0 * np.pi))) + rng.uniform(0.0, 2.0 * np.pi)
            osc1 += amp * np.sin(ph1)
            osc2 += amp * np.cos(ph2)
        m1_raw = 0.80 * w1 + 1.10 * osc1 / (osc1.std(ddof=0) + 1e-9)
        m2_raw = 0.80 * w2 + 1.10 * osc2 / (osc2.std(ddof=0) + 1e-9)
    else:
        for _ in range(3):
            fm1 = float(rng.uniform(0.65, 6.2))
            fm2 = float(rng.uniform(0.65, 6.2))
            osc1 += rng.uniform(0.4, 1.0) * np.sin(2.0 * np.pi * (fm1 * t + 0.2 * np.sin(2.0 * np.pi * 0.13 * t)) + rng.uniform(0.0, 2.0 * np.pi))
            osc2 += rng.uniform(0.4, 1.0) * np.sin(2.0 * np.pi * (fm2 * t + 0.2 * np.cos(2.0 * np.pi * 0.15 * t)) + rng.uniform(0.0, 2.0 * np.pi))
        m1_raw = 0.90 * w1 + 0.68 * osc1 / (osc1.std(ddof=0) + 1e-9)
        m2_raw = 0.90 * w2 + 0.68 * osc2 / (osc2.std(ddof=0) + 1e-9)

    if regime_idx in (6, 9):  # brief motion transients
        n_tr = int(rng.integers(3, 6)) if regime_idx == 6 else int(rng.integers(2, 4))
        for _ in range(n_tr):
            tc = float(rng.uniform(2.5, 27.5))
            tw = float(rng.uniform(0.08, 0.22))
            ft = float(rng.uniform(2.0, 8.5))
            burst = np.exp(-0.5 * ((t - tc) / tw) ** 2) * np.sin(2.0 * np.pi * ft * (t - tc) + rng.uniform(0.0, 2.0 * np.pi))
            amp = float(rng.uniform(3.2, 5.2)) if regime_idx == 6 else float(rng.uniform(2.5, 4.0))
            if rng.random() < 0.75:
                m1_raw += amp * burst
            if rng.random() < 0.75:
                m2_raw += amp * rng.uniform(-1.0, 1.0) * burst

    rho = float(rng.uniform(-0.45, 0.45))
    m2_raw = rho * m1_raw + np.sqrt(1.0 - rho**2) * m2_raw
    m1 = (m1_raw - m1_raw.mean()) / m1_raw.std(ddof=0)
    m2 = (m2_raw - m2_raw.mean()) / m2_raw.std(ddof=0)

    # --- Sensor coupling: linear + 2nd-order + cross-axis, fixed integral delays 0..10, smooth signed gains ---
    basis_raw = [m1, m2, m1**2, m2**2, m1 * m2]
    if regime_idx == 4:
        delays = [
            int(rng.choice([0, 1])),
            int(rng.choice([9, 10])),
            int(rng.choice([8, 9, 10])),
            int(rng.choice([0, 1, 2])),
            int(rng.choice([4, 5, 6, 9, 10])),
        ]
        rng.shuffle(delays)
    else:
        delays = [int(rng.integers(0, 11)) for _ in range(5)]

    force_rev = (regime_idx == 3)
    if regime_idx == 2:
        scales = [
            float(rng.uniform(0.6, 1.2)),
            float(rng.uniform(0.6, 1.2)),
            float(rng.uniform(1.8, 3.0)),
            float(rng.uniform(1.8, 3.0)),
            float(rng.uniform(1.6, 2.8)),
        ]
    elif regime_idx == 1:
        scales = [
            float(rng.uniform(1.8, 3.2)),
            float(rng.uniform(1.6, 3.0)),
            float(rng.uniform(0.9, 1.6)),
            float(rng.uniform(0.9, 1.6)),
            float(rng.uniform(0.8, 1.5)),
        ]
    else:
        scales = [
            float(rng.uniform(1.2, 2.4)),
            float(rng.uniform(1.2, 2.4)),
            float(rng.uniform(0.8, 1.8)),
            float(rng.uniform(0.8, 1.8)),
            float(rng.uniform(0.8, 1.6)),
        ]

    artifact = np.zeros(N, dtype=np.float64)
    for k in range(5):
        rk = shift_hold(basis_raw[k], delays[k])
        gk = _smooth_gain(rng, t_norm, scales[k] * sig_p, force_reversal=(force_rev or (regime_idx == 9 and k < 3)))
        artifact += gk * rk

    # --- Baseline wander & electronic noise ---
    dc = sensor_scale * float(rng.uniform(5.0, 25.0))
    bw = sig_p * (
        rng.uniform(1.5, 4.5) * np.sin(2.0 * np.pi * rng.uniform(0.03, 0.14) * t + rng.uniform(0.0, 2.0 * np.pi))
        + rng.uniform(0.8, 2.5) * (t_norm**2 - 0.33)
        + rng.uniform(-2.0, 2.0) * t_norm
    )
    if regime_idx == 8:
        noise_level = float(rng.uniform(0.052, 0.072))
    elif regime_idx in (4, 9):
        noise_level = float(rng.uniform(0.078, 0.102))
    else:
        noise_level = float(rng.uniform(0.065, 0.090))

    b_en, a_en = butter(2, 12.0 / 50.0, btype="low")
    colored = filtfilt(b_en, a_en, rng.normal(size=N))
    colored /= colored.std(ddof=0)
    white = rng.normal(size=N)
    elec_noise = noise_level * sig_p * (0.55 * white + 0.45 * colored)

    col0 = clean_raw + artifact + dc + bw + elec_noise

    # --- Lost optical spans (<= 10 spans of <= 12 samples each, may overlap) ---
    nan_mask = np.zeros(N, dtype=bool)
    if regime_idx == 5:
        n_spans = int(rng.integers(7, 11))
        starts: list[int] = []
        for s_idx in range(n_spans):
            span_len = int(rng.integers(6, 13))
            if s_idx in (1, 4) and starts:
                st = int(np.clip(starts[-1] + rng.integers(4, 9), 165, 2820))
            else:
                st = int(rng.integers(165, 2820))
            trial = nan_mask.copy()
            trial[st : st + span_len] = True
            if _max_run(trial) <= 16:
                nan_mask = trial
                starts.append(st)
    else:
        n_spans = int(rng.integers(2, 7))
        for _ in range(n_spans):
            span_len = int(rng.integers(3, 11))
            st = int(rng.integers(165, 2820))
            trial = nan_mask.copy()
            trial[st : st + span_len] = True
            if _max_run(trial) <= 12:
                nan_mask = trial

    col0[nan_mask] = np.nan
    samples = np.ascontiguousarray(np.column_stack([col0, m1, m2]), dtype=np.float64)
    return samples, y_clean


def generate_admission_bundle(regime_idx: int, adm_idx: int, edge_stress: bool = False):
    seed = MASTER_SEED + regime_idx * 10_000 + adm_idx * 101 + (9_999_999 if edge_stress else 0)
    rng = np.random.default_rng(seed)
    ledger_df, canon_df, expected_groups = build_admission_ledger(rng, edge_stress=edge_stress)
    windows: dict[int, tuple[np.ndarray, np.ndarray]] = {}
    for g_idx in range(4):
        gp = sample_group_params(rng, regime_idx, g_idx)
        outlier_pos = int(rng.integers(0, 6))
        for k, eid in enumerate(expected_groups[g_idx]):
            samples, y_clean = generate_window(rng, regime_idx, gp, is_outlier=(k == outlier_pos))
            windows[int(eid)] = (samples, y_clean)
    return ledger_df, canon_df, expected_groups, windows
