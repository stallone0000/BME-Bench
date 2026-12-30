"""Independent hidden workload generator and reference simulator for LabModel verification."""

from __future__ import annotations

import numpy as np
import torch


POOLED_LIMITS = {
    "diff_u": 0.0352,
    "log_p_edit": 0.0240,
    "log_p_other": 0.00216,
    "contrast": 0.0114,
    "calib": 0.00755,
}

COHORT_LIMITS = {
    "diff_u": 0.0398,
    "log_p_edit": 0.0272,
    "log_p_other": 0.00255,
    "contrast": 0.01295,
    "calib": 0.00965,
}

BATCH_KEYS = (
    "history",
    "calendar",
    "condition",
    "keep",
    "factor",
    "mix",
    "channel",
    "bias",
    "sigma",
    "log_reading",
)

COHORT_N = 64


def reference_simulate(model, history, calendar, condition, edits):
    """Independent causal replay through model.inference_edit per CONTRACT.md."""
    N, T, _ = edits.shape
    hist_t = torch.as_tensor(history, dtype=torch.float64, device=torch.device("cpu"))
    cal_t = torch.as_tensor(calendar, dtype=torch.int64, device=torch.device("cpu"))
    cond_t = torch.as_tensor(condition, dtype=torch.float64, device=torch.device("cpu"))
    edits_t = torch.as_tensor(edits, dtype=torch.float64, device=torch.device("cpu"))

    seq = hist_t.clone()
    outs = []
    nan_edit = torch.full((N, 8), float("nan"), dtype=torch.float64, device=torch.device("cpu"))
    with torch.no_grad():
        for t in range(T):
            win = seq[:, t : t + 6, :]
            x_mask = torch.isnan(win)
            x = torch.where(x_mask, torch.zeros_like(win), win)
            d_win = cal_t[:, t : t + 6, :]
            dates = {
                "year": d_win[:, :, 0],
                "month": d_win[:, :, 1],
                "day": d_win[:, :, 2],
                "time": d_win[:, :, 3],
            }
            nd = cal_t[:, t + 6 : t + 7, :]
            next_date = {
                "year": nd[:, :, 0],
                "month": nd[:, :, 1],
                "day": nd[:, :, 2],
                "time": nd[:, :, 3],
            }
            y_base, _ = model.inference_edit(
                nan_edit,
                x,
                x_mask,
                dates,
                next_date,
                cond_t[:, t, :],
                True,
                device=torch.device("cpu"),
            )
            y_new = y_base.clone()
            y_new[:, :3] = y_base[:, :3] * torch.exp(edits_t[:, t, :])
            outs.append(y_new)
            seq = torch.cat([seq, y_new.unsqueeze(1)], dim=1)
    return torch.stack(outs, dim=1).cpu().numpy().astype(np.float64, copy=False)


def _make_calendar(rng, N, T, step_choices, start_year=2025):
    cal = np.zeros((N, 6 + T, 4), dtype=np.int64)
    days_in_m = [31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
    for i in range(N):
        y = int(start_year + rng.integers(0, 2))
        m = int(rng.integers(1, 13))
        d = int(rng.integers(1, days_in_m[m - 1] + 1))
        h = int(rng.integers(0, 24))
        for j in range(6 + T):
            cal[i, j] = [y, m, d, h]
            dh = int(rng.choice(step_choices))
            h += dh
            while h >= 24:
                h -= 24
                d += 1
                is_leap = y % 4 == 0 and (y % 100 != 0 or y % 400 == 0)
                mdays = 29 if (m == 2 and is_leap) else days_in_m[m - 1]
                if d > mdays:
                    d = 1
                    m += 1
                    if m > 12:
                        m = 1
                        y += 1
    return cal


def get_12_cohort_specs(N=COHORT_N):
    """Twelve equally sized cohorts spanning six distinct adversarial clinical/assay regimes."""
    return [
        # Family 1: pooled_aliquot_deconvolution (heavy multi-visit concentration-space pooling)
        dict(
            name="pooled_aliquot_1",
            family="pooled_aliquot_deconvolution",
            seed=418701,
            N=N, T=14, M=82, K=50,
            hist_std=0.175, nan_rate=0.24, step_choices=[3, 6, 8, 12], cond_std=0.65,
            keep_mode="random", prior_type="ar1", rho_range=(0.785, 0.855), u_std_range=(0.135, 0.172),
            edit_assay_frac=0.73, direct_frac=0.22, extra_pool_probs=[0.08, 0.45, 0.47],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        dict(
            name="pooled_aliquot_2",
            family="pooled_aliquot_deconvolution",
            seed=418702,
            N=N, T=16, M=92, K=56,
            hist_std=0.175, nan_rate=0.26, step_choices=[4, 6, 12], cond_std=0.68,
            keep_mode="late_withhold", prior_type="ar1", rho_range=(0.795, 0.865), u_std_range=(0.135, 0.172),
            edit_assay_frac=0.73, direct_frac=0.20, extra_pool_probs=[0.08, 0.45, 0.47],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        # Family 2: overlapping_calibration_web (high K overlapping multi-source calibration web)
        dict(
            name="calib_web_1",
            family="overlapping_calibration_web",
            seed=418703,
            N=N, T=12, M=88, K=68,
            hist_std=0.16, nan_rate=0.24, step_choices=[2, 6, 12], cond_std=0.65,
            keep_mode="random", prior_type="ar1", rho_range=(0.78, 0.85), u_std_range=(0.130, 0.168),
            edit_assay_frac=0.65, direct_frac=0.42, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="structured_web", bias_n_other=1,
            bias_amp_range=(0.0185, 0.0270), heteroscedastic=False, sigma_range=(0.0086, 0.0118),
        ),
        dict(
            name="calib_web_2",
            family="overlapping_calibration_web",
            seed=418704,
            N=N, T=14, M=96, K=76,
            hist_std=0.16, nan_rate=0.26, step_choices=[4, 8, 12, 24], cond_std=0.72,
            keep_mode="alternating", prior_type="ar1", rho_range=(0.79, 0.86), u_std_range=(0.130, 0.168),
            edit_assay_frac=0.65, direct_frac=0.42, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="structured_web", bias_n_other=1,
            bias_amp_range=(0.0185, 0.0270), heteroscedastic=False, sigma_range=(0.0084, 0.0115),
        ),
        # Family 3: long_horizon_propagation (T=16..18, high missing history, wide calendar gaps)
        dict(
            name="long_horizon_1",
            family="long_horizon_propagation",
            seed=418705,
            N=N, T=16, M=92, K=56,
            hist_std=0.165, nan_rate=0.40, step_choices=[1, 4, 8, 16, 36], cond_std=0.88,
            keep_mode="block", prior_type="ar1", rho_range=(0.79, 0.86), u_std_range=(0.130, 0.168),
            edit_assay_frac=0.73, direct_frac=0.40, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        dict(
            name="long_horizon_2",
            family="long_horizon_propagation",
            seed=418706,
            N=N, T=18, M=96, K=60,
            hist_std=0.165, nan_rate=0.44, step_choices=[1, 3, 6, 18, 48], cond_std=0.92,
            keep_mode="late_withhold", prior_type="ar1", rho_range=(0.80, 0.87), u_std_range=(0.130, 0.168),
            edit_assay_frac=0.74, direct_frac=0.42, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0083, 0.0114),
        ),
        # Family 4: correlated_multichannel_stress (strong asymmetric +/- cross-channel prior)
        dict(
            name="corr_multich_1",
            family="correlated_multichannel_stress",
            seed=418707,
            N=N, T=14, M=82, K=52,
            hist_std=0.165, nan_rate=0.26, step_choices=[4, 6, 10], cond_std=0.68,
            keep_mode="channel_withhold", prior_type="strong_cross", rho_range=(0.785, 0.855), u_std_range=(0.138, 0.174),
            edit_assay_frac=0.73, direct_frac=0.36, extra_pool_probs=[0.18, 0.50, 0.32],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        dict(
            name="corr_multich_2",
            family="correlated_multichannel_stress",
            seed=418708,
            N=N, T=15, M=86, K=56,
            hist_std=0.165, nan_rate=0.28, step_choices=[2, 6, 12], cond_std=0.72,
            keep_mode="channel_withhold", prior_type="strong_cross", rho_range=(0.785, 0.855), u_std_range=(0.138, 0.174),
            edit_assay_frac=0.73, direct_frac=0.34, extra_pool_probs=[0.18, 0.50, 0.32],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        # Family 5: heteroscedastic_mixed_precision (wide sigma ratio + wide baseline dispersion)
        dict(
            name="hetero_mixed_1",
            family="heteroscedastic_mixed_precision",
            seed=418709,
            N=N, T=12, M=78, K=48,
            hist_std=0.215, nan_rate=0.26, step_choices=[3, 6, 12, 24], cond_std=0.72,
            keep_mode="random", prior_type="ar1", rho_range=(0.78, 0.855), u_std_range=(0.132, 0.170),
            edit_assay_frac=0.72, direct_frac=0.42, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0185, 0.0275), heteroscedastic=True, sigma_range=(0.0056, 0.0185),
        ),
        dict(
            name="hetero_mixed_2",
            family="heteroscedastic_mixed_precision",
            seed=418710,
            N=N, T=14, M=88, K=54,
            hist_std=0.220, nan_rate=0.30, step_choices=[2, 8, 16], cond_std=0.76,
            keep_mode="alternating", prior_type="ar1", rho_range=(0.785, 0.86), u_std_range=(0.132, 0.170),
            edit_assay_frac=0.72, direct_frac=0.42, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="cross_channel", bias_n_other=1,
            bias_amp_range=(0.0185, 0.0275), heteroscedastic=True, sigma_range=(0.0056, 0.0185),
        ),
        # Family 6: confounded_block_calibration (overlapping temporal blocks + cross-channel anchors)
        dict(
            name="confounded_blk_1",
            family="confounded_block_calibration",
            seed=418711,
            N=N, T=12, M=78, K=50,
            hist_std=0.165, nan_rate=0.26, step_choices=[4, 6, 8, 12], cond_std=0.65,
            keep_mode="block", prior_type="ar1", rho_range=(0.78, 0.855), u_std_range=(0.132, 0.170),
            edit_assay_frac=0.72, direct_frac=0.40, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="block_overlap", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
        dict(
            name="confounded_blk_2",
            family="confounded_block_calibration",
            seed=418712,
            N=N, T=14, M=86, K=56,
            hist_std=0.165, nan_rate=0.28, step_choices=[3, 6, 12], cond_std=0.68,
            keep_mode="random", prior_type="ar1", rho_range=(0.785, 0.86), u_std_range=(0.132, 0.170),
            edit_assay_frac=0.72, direct_frac=0.38, extra_pool_probs=[0.22, 0.50, 0.28],
            bias_deg_range=(3, 5), bias_mode="block_overlap", bias_n_other=1,
            bias_amp_range=(0.0175, 0.0255), heteroscedastic=False, sigma_range=(0.0085, 0.0117),
        ),
    ]


def generate_cohort(model, spec):
    """Generate a single cohort strictly obeying CONTRACT.md."""
    rng = np.random.default_rng(spec["seed"])
    N, T, M, K = spec["N"], spec["T"], spec["M"], spec["K"]

    history = np.exp(rng.normal(0.0, spec["hist_std"], (N, 6, 8)))
    history = np.clip(history, 0.42, 2.35)
    mask_nan = rng.random((N, 5, 8)) < spec["nan_rate"]
    history[:, :5, :][mask_nan] = np.nan

    cal = _make_calendar(rng, N, T, spec["step_choices"])
    condition = rng.normal(0.0, spec["cond_std"], (N, T, 4))

    keep = np.zeros((N, T, 3), dtype=np.float64)
    kmode = spec["keep_mode"]
    for i in range(N):
        if kmode == "random":
            keep[i] = rng.integers(0, 2, size=(T, 3)).astype(np.float64)
        elif kmode == "late_withhold":
            cut = int(rng.integers(max(1, T // 3), max(2, (2 * T) // 3)))
            keep[i, :cut, :] = 1.0
        elif kmode == "channel_withhold":
            keep[i] = 1.0
            c_drop = int(rng.integers(0, 3))
            keep[i, :, c_drop] = 0.0
            keep[i, T // 2 :, (c_drop + 1) % 3] = rng.integers(0, 2, size=T - T // 2)
        elif kmode == "alternating":
            keep[i] = (np.arange(T)[:, None] % 2 == (i % 2)).astype(np.float64)
            flip = rng.random((T, 3)) < 0.2
            keep[i] = np.where(flip, 1.0 - keep[i], keep[i])
        elif kmode == "block":
            b0 = int(rng.integers(1, max(2, T - 4)))
            b1 = min(T, b0 + max(2, T // 2))
            keep[i] = 1.0
            keep[i, b0:b1, :] = 0.0

    d = 3 * T
    factor = np.zeros((N, d, d), dtype=np.float64)
    U = np.zeros((N, T, 3), dtype=np.float64)
    idx = np.arange(T)
    for i in range(N):
        rho = rng.uniform(*spec["rho_range"])
        std_u = rng.uniform(*spec["u_std_range"])
        if spec["prior_type"] == "ar1":
            Kt = rho ** np.abs(idx[:, None] - idx[None, :])
            Kc = np.array([[1.0, 0.35, 0.50], [0.35, 1.0, 0.30], [0.50, 0.30, 1.0]])
        elif spec["prior_type"] == "strong_cross":
            Kt = rho ** np.abs(idx[:, None] - idx[None, :])
            Kc = np.array([[1.0, -0.45, 0.72], [-0.45, 1.0, -0.35], [0.72, -0.35, 1.0]])
        else:
            raise ValueError(f"Unknown prior_type: {spec['prior_type']}")
        Sig = (std_u ** 2) * np.kron(Kt, Kc)
        L = np.linalg.cholesky(Sig + 1e-10 * np.eye(d))
        factor[i] = L
        for _ in range(100):
            u_cand = (L @ rng.normal(size=d)).reshape(T, 3)
            if np.max(np.abs(u_cand)) <= 0.48:
                U[i] = u_cand
                break

    Y = reference_simulate(model, history, cal, condition, U)
    A = reference_simulate(model, history, cal, condition, keep * U)
    for i in range(N):
        tries = 0
        while (Y[i].min() < 0.25 or Y[i].max() > 3.60 or A[i].min() < 0.25 or A[i].max() > 3.60) and tries < 30:
            u_cand = (factor[i] @ rng.normal(size=d)).reshape(T, 3)
            if np.max(np.abs(u_cand)) <= 0.48:
                U[i] = u_cand
                Y[i : i + 1] = reference_simulate(
                    model, history[i : i + 1], cal[i : i + 1], condition[i : i + 1], U[i : i + 1]
                )
                A[i : i + 1] = reference_simulate(
                    model, history[i : i + 1], cal[i : i + 1], condition[i : i + 1], (keep[i] * U[i])[None]
                )
            tries += 1

    mix = np.zeros((N, M, T), dtype=np.float64)
    channel = np.zeros((N, M), dtype=np.int64)
    bias = np.zeros((N, M, K), dtype=np.float64)
    sigma = np.zeros((N, M), dtype=np.float64)
    S = rng.choice([-1.0, 1.0], size=(N, K)).astype(np.float64)

    for i in range(N):
        n_edit = int(round(M * spec["edit_assay_frac"]))
        ch = np.empty(M, dtype=np.int64)
        ch[:n_edit] = np.arange(n_edit) % 3
        ch[n_edit:] = 3 + (np.arange(M - n_edit) % 5)

        for m in range(M):
            if m < n_edit and m < 3 * T:
                t0 = (m // 3) % T
                r = rng.random()
                if r < spec["direct_frac"]:
                    mix[i, m, t0] = 1.0
                elif r < spec["direct_frac"] + 0.55 * (1.0 - spec["direct_frac"]):
                    t1 = (t0 + int(rng.choice([1, 2]))) % T
                    w = rng.uniform(0.30, 0.70)
                    mix[i, m, t0] = w
                    mix[i, m, t1] = 1.0 - w
                else:
                    k_p = int(rng.choice([2, 3, 4], p=[0.35, 0.45, 0.20]))
                    ts = np.unique(np.clip(t0 + rng.integers(-2, 3, size=k_p), 0, T - 1))
                    w = rng.dirichlet(np.ones(len(ts)) * 2.0)
                    mix[i, m, ts] = w
            else:
                k_p = int(rng.choice([1, 2, 3], p=spec["extra_pool_probs"]))
                ts = rng.choice(T, size=min(k_p, T), replace=False)
                w = rng.dirichlet(np.ones(len(ts)) * 2.0)
                mix[i, m, ts] = w

        mix[i] = mix[i] / np.sum(mix[i], axis=1, keepdims=True)

        deg_lo, deg_hi = spec["bias_deg_range"]
        n_other = M - n_edit
        n_o_base = spec["bias_n_other"]
        used_cols = []
        for k in range(K):
            deg = int(rng.integers(deg_lo, deg_hi + 1))
            n_o = min(n_other, n_o_base + (1 if (k % 4 == 0 and n_o_base < 2) else 0))
            rows = None
            for _attempt in range(25):
                if spec["bias_mode"] == "structured_web":
                    base_o = (k * 2) % n_other
                    pool_o = n_edit + (np.arange(base_o, base_o + min(n_other, n_o + 5)) % n_other)
                    rows_o = rng.choice(pool_o, size=n_o, replace=False)
                    base_e = (k * 3) % n_edit
                    pool_e = np.arange(base_e, base_e + min(n_edit, (deg - n_o) + 10)) % n_edit
                    rows_e = rng.choice(pool_e, size=deg - n_o, replace=False)
                    rows = np.concatenate([rows_e, rows_o])
                elif spec["bias_mode"] == "cross_channel":
                    rows_o = rng.choice(np.arange(n_edit, M), size=n_o, replace=False)
                    rows_e = rng.choice(np.arange(0, n_edit), size=deg - n_o, replace=False)
                    rows = np.concatenate([rows_e, rows_o])
                elif spec["bias_mode"] == "block_overlap":
                    rows_o = rng.choice(np.arange(n_edit, M), size=n_o, replace=False)
                    center = (k * n_edit) // K
                    pool = np.arange(center, center + min(n_edit, (deg - n_o) + 7)) % n_edit
                    rows_e = rng.choice(pool, size=deg - n_o, replace=False)
                    rows = np.concatenate([rows_e, rows_o])
                else:
                    raise ValueError(f"Unknown bias_mode: {spec['bias_mode']}")
                rset = frozenset(rows.tolist())
                if all(len(rset & prev) <= deg - 2 for prev in used_cols):
                    used_cols.append(rset)
                    break
            else:
                used_cols.append(frozenset(rows.tolist()))
            amp = rng.uniform(*spec["bias_amp_range"])
            signs = rng.choice([-1.0, 1.0], size=deg)
            bias[i, rows, k] = amp * signs

        if spec["heteroscedastic"]:
            lo, hi = spec["sigma_range"]
            hi_mask = rng.random(M) < 0.30
            sigma[i] = np.where(hi_mask, rng.uniform(0.55 * hi, hi, size=M), rng.uniform(lo, 0.45 * hi, size=M))
        else:
            sigma[i] = rng.uniform(*spec["sigma_range"], size=M)

        perm = rng.permutation(M)
        mix[i] = mix[i, perm]
        channel[i] = ch[perm]
        bias[i] = bias[i, perm]
        sigma[i] = sigma[i, perm]

    O = np.einsum("nmk,nk->nm", bias, S)
    n_idx = np.arange(N)[:, None, None]
    t_idx = np.arange(T)[None, None, :]
    Y_ch = Y[n_idx, t_idx, channel[:, :, None]]
    conc = np.sum(mix * Y_ch, axis=2)
    log_reading = np.log(conc) + O + rng.normal(0.0, sigma)

    batch = {
        "history": history.astype(np.float64, copy=False),
        "calendar": cal.astype(np.int64, copy=False),
        "condition": condition.astype(np.float64, copy=False),
        "keep": keep.astype(np.float64, copy=False),
        "factor": factor.astype(np.float64, copy=False),
        "mix": mix.astype(np.float64, copy=False),
        "channel": channel.astype(np.int64, copy=False),
        "bias": bias.astype(np.float64, copy=False),
        "sigma": sigma.astype(np.float64, copy=False),
        "log_reading": log_reading.astype(np.float64, copy=False),
    }
    truth = {"U": U, "S": S, "Y": Y, "A": A, "O": O}
    return batch, truth


def generate_boundary_t2_probe(model):
    """Minimal T=2 boundary cohort per CONTRACT.md ('T is at least two')."""
    spec = dict(
        name="boundary_t2_probe",
        family="boundary_and_invariance",
        seed=418790,
        N=4, T=2, M=10, K=4,
        hist_std=0.14, nan_rate=0.30, step_choices=[1, 6, 12], cond_std=0.5,
        keep_mode="random", prior_type="ar1", rho_range=(0.75, 0.85), u_std_range=(0.10, 0.14),
        edit_assay_frac=0.70, direct_frac=0.50, extra_pool_probs=[0.50, 0.50, 0.0],
        bias_deg_range=(2, 3), bias_mode="cross_channel", bias_n_other=1,
        bias_amp_range=(0.020, 0.030), heteroscedastic=False, sigma_range=(0.0085, 0.0115),
    )
    return generate_cohort(model, spec)


def generate_determinism_probe(model):
    """Small deterministic probe for fresh-process repeatability check."""
    spec = dict(
        name="determinism_probe",
        family="boundary_and_invariance",
        seed=418791,
        N=4, T=4, M=20, K=10,
        hist_std=0.15, nan_rate=0.25, step_choices=[4, 8, 12], cond_std=0.6,
        keep_mode="random", prior_type="ar1", rho_range=(0.78, 0.86), u_std_range=(0.11, 0.15),
        edit_assay_frac=0.70, direct_frac=0.45, extra_pool_probs=[0.30, 0.50, 0.20],
        bias_deg_range=(3, 4), bias_mode="cross_channel", bias_n_other=1,
        bias_amp_range=(0.020, 0.030), heteroscedastic=False, sigma_range=(0.0085, 0.0115),
    )
    return generate_cohort(model, spec)
