"""Independent 12-regime clinical/physical workload generator and exact audit scorer.

Strictly implements the physical and statistical mechanisms specified in CONTRACT.md:
- 3 streams (clinical, CT, slide) with 16 correlated descriptors standardized on central scale,
  arriving on different scales of reliability;
- Site pipeline effects: channel biases, correlated shifts within a specimen, moderate
  measurement noise, and large errors in individual readings (sparse and bursty);
- Acquisition condition shifts and case-mix shifts between and within batches, with
  panel-vs-patient artifact frequency/strength mismatch;
- Informative whole-stream absence (imaging streams) and partial coordinate missingness
  driven by shared biological factors (clinical stream always represented);
- Right-censored integer-month survival outcomes in 1..72 with Breslow ties.
"""
import math
import numpy as np
from scipy import linalg, optimize

STREAM_NOISE_MULT = (0.80, 1.00, 1.22)
STREAM_OUT_MULT = (0.75, 1.00, 1.25)

POOLED_LIMITS = {
    "transfer": 0.08300,
    "early": 0.01945,
    "late": 0.02245,
    "order": 0.18300,
    "withdrawal": 0.03630,
}

REGIME_LIMITS = {
    "transfer": 0.09300,
    "early": 0.02700,
    "late": 0.02845,
    "order": 0.21500,
    "withdrawal": 0.04780,
}

REGIMES = [
    dict(
        name="R01_baseline_multistream",
        sigma_eta=0.055, sigma_eps=0.105, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.045, out_mag=4.2, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.30, shift_eval=0.30, cov_shift=0.18, bimodal=False, acq_mix=False,
        stream_miss=(0.20, 0.25), coord_miss=0.07, inf_miss=0.55,
        B_true=0.95, h0_scale=0.0118, cens_rate=0.010,
    ),
    dict(
        name="R02_panel_heavy_outliers",
        sigma_eta=0.052, sigma_eps=0.102, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.30,
        out_p_panel=0.110, out_p_hist=0.035, out_p_eval=0.035, out_mag=5.4, burst_p=0.0,
        bias_sd=0.80, shift_hist=0.25, shift_eval=0.25, cov_shift=0.15, bimodal=False, acq_mix=False,
        stream_miss=(0.18, 0.22), coord_miss=0.06, inf_miss=0.50,
        B_true=0.98, h0_scale=0.0120, cens_rate=0.010,
    ),
    dict(
        name="R03_patient_heavy_outliers",
        sigma_eta=0.050, sigma_eps=0.095, nuis_rank=2, nuis_scale_p=0.24, nuis_scale_x=0.28,
        out_p_panel=0.015, out_p_hist=0.072, out_p_eval=0.078, out_mag=4.8, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.25, shift_eval=0.30, cov_shift=0.16, bimodal=False, acq_mix=False,
        stream_miss=(0.18, 0.22), coord_miss=0.05, inf_miss=0.50,
        B_true=0.92, h0_scale=0.0118, cens_rate=0.010,
    ),
    dict(
        name="R04_strong_specimen_shifts",
        sigma_eta=0.050, sigma_eps=0.095, nuis_rank=3, nuis_scale_p=0.42, nuis_scale_x=0.55,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.050, out_mag=4.4, burst_p=0.0,
        bias_sd=0.75, shift_hist=0.25, shift_eval=0.30, cov_shift=0.16, bimodal=False, acq_mix=False,
        stream_miss=(0.20, 0.24), coord_miss=0.06, inf_miss=0.55,
        B_true=0.96, h0_scale=0.0115, cens_rate=0.010,
    ),
    dict(
        name="R05_case_mix_mean_shift",
        sigma_eta=0.052, sigma_eps=0.102, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.045, out_mag=4.4, burst_p=0.0,
        bias_sd=0.75, shift_hist=0.80, shift_eval=-0.60, cov_shift=0.22, bimodal=False, acq_mix=False,
        stream_miss=(0.20, 0.24), coord_miss=0.07, inf_miss=0.60,
        B_true=0.95, h0_scale=0.0112, cens_rate=0.010,
    ),
    dict(
        name="R06_case_mix_cov_bimodal",
        sigma_eta=0.052, sigma_eps=0.102, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.045, out_mag=4.4, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.35, shift_eval=0.45, cov_shift=0.35, bimodal=True, acq_mix=False,
        stream_miss=(0.20, 0.24), coord_miss=0.07, inf_miss=0.55,
        B_true=0.92, h0_scale=0.0116, cens_rate=0.010,
    ),
    dict(
        name="R07_bursty_complete_profile_errors",
        sigma_eta=0.052, sigma_eps=0.098, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.045, out_p_hist=0.030, out_p_eval=0.030, out_mag=5.0, burst_p=0.16,
        bias_sd=0.80, shift_hist=0.30, shift_eval=0.35, cov_shift=0.20, bimodal=False, acq_mix=False,
        stream_miss=(0.12, 0.14), coord_miss=0.02, inf_miss=0.45,
        B_true=0.96, h0_scale=0.0118, cens_rate=0.010,
    ),
    dict(
        name="R08_informative_stream_absence",
        sigma_eta=0.052, sigma_eps=0.102, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.045, out_mag=4.4, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.30, shift_eval=0.35, cov_shift=0.18, bimodal=False, acq_mix=False,
        stream_miss=(0.42, 0.48), coord_miss=0.07, inf_miss=1.10,
        B_true=0.98, h0_scale=0.0120, cens_rate=0.010,
    ),
    dict(
        name="R09_partial_coord_dropout",
        sigma_eta=0.050, sigma_eps=0.095, nuis_rank=2, nuis_scale_p=0.26, nuis_scale_x=0.30,
        out_p_panel=0.040, out_p_hist=0.040, out_p_eval=0.040, out_mag=4.4, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.25, shift_eval=0.30, cov_shift=0.16, bimodal=False, acq_mix=False,
        stream_miss=(0.18, 0.22), coord_miss=0.22, inf_miss=0.70,
        B_true=0.94, h0_scale=0.0116, cens_rate=0.010,
    ),
    dict(
        name="R10_within_and_between_acq_shift",
        sigma_eta=0.050, sigma_eps=0.092, nuis_rank=2, nuis_scale_p=0.24, nuis_scale_x=0.40,
        out_p_panel=0.025, out_p_hist=0.040, out_p_eval=0.060, out_mag=4.6, burst_p=0.0,
        bias_sd=0.75, shift_hist=0.20, shift_eval=0.50, cov_shift=0.22, bimodal=False, acq_mix=True,
        stream_miss=(0.20, 0.24), coord_miss=0.06, inf_miss=0.55,
        B_true=0.96, h0_scale=0.0116, cens_rate=0.010,
    ),
    dict(
        name="R11_steep_hazard_heavy_censor",
        sigma_eta=0.050, sigma_eps=0.096, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.32,
        out_p_panel=0.040, out_p_hist=0.045, out_p_eval=0.045, out_mag=4.4, burst_p=0.0,
        bias_sd=0.70, shift_hist=0.25, shift_eval=0.25, cov_shift=0.16, bimodal=False, acq_mix=False,
        stream_miss=(0.20, 0.24), coord_miss=0.07, inf_miss=0.50,
        B_true=1.35, h0_scale=0.0124, cens_rate=0.030,
    ),
    dict(
        name="R12_shallow_hazard_combined",
        sigma_eta=0.052, sigma_eps=0.100, nuis_rank=2, nuis_scale_p=0.28, nuis_scale_x=0.34,
        out_p_panel=0.045, out_p_hist=0.048, out_p_eval=0.048, out_mag=4.6, burst_p=0.05,
        bias_sd=0.75, shift_hist=0.45, shift_eval=-0.35, cov_shift=0.25, bimodal=True, acq_mix=False,
        stream_miss=(0.22, 0.26), coord_miss=0.08, inf_miss=0.65,
        B_true=0.55, h0_scale=0.0105, cens_rate=0.008,
    ),
]


def exact_cox_breslow(scores, labels):
    """Exact audit reference calibration (B, H) per CONTRACT.md."""
    scores = np.asarray(scores, dtype=np.float64)
    labels = np.asarray(labels, dtype=np.float64)
    events = labels[:, 0] > 0.5
    times = labels[:, 1]
    ev_idx = np.where(events)[0]
    ev_times = times[ev_idx]
    R = times[None, :] >= ev_times[:, None]
    s_ev = scores[ev_idx]

    def obj(b):
        bs = b * scores
        m = float(np.max(bs))
        exp_bs = np.exp(bs - m)
        rs = R @ exp_bs
        return float(np.mean(np.log(rs) + m - b * s_ev))

    grid = np.linspace(0.25, 2.0, 71)
    vals = np.array([obj(g) for g in grid])
    k0 = int(np.argmin(vals))
    lo = float(grid[max(0, k0 - 1)])
    hi = float(grid[min(len(grid) - 1, k0 + 1)])
    res = optimize.minimize_scalar(
        obj, bounds=(lo, hi), method="bounded", options={"xatol": 1e-12}
    )
    best_b = float(res.x)
    best_v = float(res.fun)
    for cand in (0.25, 2.0):
        v = obj(cand)
        if v < best_v - 1e-14 or (abs(v - best_v) <= 1e-14 and cand < best_b):
            best_b = cand
            best_v = v

    bs = best_b * scores
    m = float(np.max(bs))
    risk_sum = (R @ np.exp(bs - m)) * math.exp(m)
    inv_rs = 1.0 / risk_sum
    h = np.array(
        [float(np.sum(inv_rs[ev_times <= hor])) for hor in (12.0, 36.0, 60.0)],
        dtype=np.float64,
    )
    return best_b, h


def generate_center_draw(cfg, seed, net):
    """Generate one independent center draw matching all CONTRACT.md preconditions."""
    rng = np.random.default_rng(seed)
    n_p, n_h, n_e = 512, 1024, 1536
    n_pat = n_h + n_e

    def sample_factors(n, mean_shift, cov_shift, bimodal):
        cov = np.eye(9)
        if cov_shift > 0:
            M = rng.normal(scale=cov_shift, size=(9, 9))
            cov = (np.eye(9) + 0.35 * M) @ (np.eye(9) + 0.35 * M).T
            d = np.sqrt(np.diag(cov))
            cov = cov / np.outer(d, d)
            sc = 1.0 + rng.uniform(-0.12, 0.22, size=9)
            cov = cov * sc[:, None] * sc[None, :]
            cov = 0.5 * (cov + cov.T) + 0.12 * np.eye(9)
        L = linalg.cholesky(cov, lower=True)
        f = rng.normal(size=(n, 9)) @ L.T
        if bimodal:
            comp = rng.choice([-1.0, 1.0], size=n, p=[0.42, 0.58])
            dir_v = rng.normal(size=9)
            dir_v /= np.linalg.norm(dir_v)
            f += comp[:, None] * 0.70 * dir_v[None, :]
        if mean_shift != 0.0:
            mu = np.zeros(9)
            mu[0] = mean_shift
            mu[1:] = rng.normal(scale=abs(mean_shift) * 0.30, size=8)
            f += mu[None, :]
        return f

    f_panel = sample_factors(n_p, 0.0, 0.0, False)
    f_hist = sample_factors(n_h, cfg["shift_hist"], cfg["cov_shift"], cfg["bimodal"])
    f_eval = sample_factors(n_e, cfg["shift_eval"], cfg["cov_shift"] * 1.15, cfg["bimodal"])
    f_pat = np.vstack([f_hist, f_eval])

    central_panel = np.zeros((n_p, 3, 16), dtype=np.float64)
    local_panel = np.zeros((n_p, 3, 16), dtype=np.float64)
    central_pat = np.zeros((n_pat, 3, 16), dtype=np.float64)
    x_pat = np.zeros((n_pat, 3, 16), dtype=np.float64)

    for m in range(3):
        sm = STREAM_NOISE_MULT[m]
        om = STREAM_OUT_MULT[m]
        f_idx = [0, 1, 2, 3 + 2 * m, 4 + 2 * m]
        Lm = rng.normal(size=(16, 5))
        Lm[:, 0] = np.abs(Lm[:, 0]) * 0.7 + 0.35 + rng.normal(scale=0.15, size=16)
        row_n = np.linalg.norm(Lm, axis=1, keepdims=True)
        Lm = Lm / row_n * np.sqrt(1.0 - cfg["sigma_eta"] ** 2)

        zp = f_panel[:, f_idx] @ Lm.T + rng.normal(scale=cfg["sigma_eta"], size=(n_p, 16))
        zpat = f_pat[:, f_idx] @ Lm.T + rng.normal(scale=cfg["sigma_eta"], size=(n_pat, 16))
        zp = np.clip(zp, -9.5, 9.5)
        zpat = np.clip(zpat, -9.5, 9.5)
        central_panel[:, m, :] = zp
        central_pat[:, m, :] = zpat

        # Site pipeline: additive channel biases + correlated specimen shifts + moderate noise + gross errors
        c_bias = rng.normal(scale=cfg["bias_sd"], size=16)

        B_raw = rng.normal(size=(16, cfg["nuis_rank"]))
        Q_bio, _ = linalg.qr(Lm, mode="economic")
        B_orth = B_raw - 0.92 * Q_bio @ (Q_bio.T @ B_raw)
        B_nuis, _ = linalg.qr(B_orth, mode="economic")
        B_nuis = B_nuis * math.sqrt(16.0 / cfg["nuis_rank"])

        eps_sd = cfg["sigma_eps"] * sm * rng.uniform(0.75, 1.25, size=16)

        def corrupt(z, nuis_sd, out_p, eps_mult=1.0, acq_mix=False, burst_p=0.0):
            n = len(z)
            ns_base = nuis_sd * sm
            if acq_mix:
                sub = rng.random(n) < 0.45
                ns = np.where(sub, ns_base * 1.45, ns_base * 0.70)[:, None]
                em = np.where(sub, eps_mult * 1.22, eps_mult * 0.85)[:, None]
                u = rng.normal(size=(n, cfg["nuis_rank"])) * ns
                y = z + c_bias[None, :] + u @ B_nuis.T
                y += rng.normal(size=(n, 16)) * (eps_sd[None, :] * em)
            else:
                u = rng.normal(scale=ns_base, size=(n, cfg["nuis_rank"]))
                y = z + c_bias[None, :] + u @ B_nuis.T
                y += rng.normal(scale=eps_sd[None, :] * eps_mult, size=(n, 16))
            p_eff = min(0.14, out_p * om)
            mask = rng.random((n, 16)) < p_eff
            if burst_p > 0.0:
                burst_rows = np.where(rng.random(n) < burst_p)[0]
                for ri in burst_rows:
                    k_b = int(rng.integers(2, 4))
                    cols = rng.choice(16, size=k_b, replace=False)
                    mask[ri, cols] = True
            n_out = int(mask.sum())
            if n_out > 0:
                signs = rng.choice([-1.0, 1.0], size=n_out)
                mags = rng.uniform(0.65 * cfg["out_mag"], 1.35 * cfg["out_mag"], size=n_out)
                y[mask] += signs * mags
            return y

        lp = corrupt(zp, cfg["nuis_scale_p"], cfg["out_p_panel"], 1.0, False, 0.0)
        xh = corrupt(zpat[:n_h], cfg["nuis_scale_x"], cfg["out_p_hist"], 1.0, cfg["acq_mix"], cfg["burst_p"])
        eps_eval_mult = 1.15 if cfg["acq_mix"] else 1.0
        nuis_eval = cfg["nuis_scale_x"] * (1.20 if cfg["acq_mix"] else 1.0)
        xe = corrupt(zpat[n_h:], nuis_eval, cfg["out_p_eval"], eps_eval_mult, cfg["acq_mix"], cfg["burst_p"])

        local_panel[:, m, :] = lp
        x_pat[:n_h, m, :] = xh
        x_pat[n_h:, m, :] = xe

    # Informative whole-stream absence on imaging streams (clinical always present)
    risk_driver = f_pat[:, 0]
    for m in (1, 2):
        base_p = cfg["stream_miss"][m - 1]
        logit_base = math.log(base_p / (1.0 - base_p))
        p_abs = 1.0 / (1.0 + np.exp(-(logit_base + cfg["inf_miss"] * risk_driver)))
        abs_mask = rng.random(n_pat) < p_abs
        for st in range(0, n_pat, 512):
            if np.sum(~abs_mask[st:st + 512]) < 12:
                abs_mask[st:st + 12] = False
        central_pat[abs_mask, m, :] = np.nan
        x_pat[abs_mask, m, :] = np.nan

    # Informative partial coordinate missingness
    for m in range(3):
        p_c = cfg["coord_miss"]
        logit_c = math.log(p_c / (1.0 - p_c))
        p_mat = 1.0 / (
            1.0
            + np.exp(
                -(
                    logit_c
                    + 0.35 * cfg["inf_miss"] * risk_driver[:, None]
                    + rng.normal(scale=0.3, size=(1, 16))
                )
            )
        )
        cmask = rng.random((n_pat, 16)) < p_mat
        present = ~np.all(np.isnan(central_pat[:, m, :]), axis=1)
        for i in np.where(present)[0]:
            obs_j = np.where(~cmask[i])[0]
            if len(obs_j) < 7:
                keep = rng.choice(16, size=7, replace=False)
                cmask[i] = True
                cmask[i, keep] = False
        cmask[~present] = False
        central_pat[:, m, :][cmask] = np.nan
        x_pat[:, m, :][cmask] = np.nan

    # Right-censored survival outcomes in integer months 1..72
    r_all = net.scores(central_pat)
    r_hist = r_all[:n_h]
    u_ev = rng.uniform(1e-12, 1.0, size=n_h)
    rate = cfg["h0_scale"] * np.exp(cfg["B_true"] * r_hist)
    k_w = 1.12
    t_ev = (-np.log(u_ev) / rate) ** (1.0 / k_w)
    u_c = rng.uniform(1e-12, 1.0, size=n_h)
    t_c = np.minimum(-np.log(u_c) / cfg["cens_rate"], 72.0)
    ev = (t_ev <= t_c) & (t_ev <= 72.0)
    t_obs = np.minimum(np.minimum(t_ev, t_c), 72.0)
    t_mo = np.clip(np.ceil(t_obs), 1.0, 72.0)
    if not np.any(ev & (t_mo <= 12.0)):
        idx0 = int(np.argmax(r_hist))
        ev[idx0] = True
        t_mo[idx0] = 6.0
    labels = np.ascontiguousarray(
        np.column_stack([ev.astype(np.float64), t_mo.astype(np.float64)]),
        dtype=np.float64,
    )
    return central_panel, local_panel, central_pat, x_pat, labels


def eval_draw_metrics(net, central_pat, y_pat, labels, b_hat, h_hat):
    """Evaluate all 5 CONTRACT.md error metrics for one center draw."""
    r = net.scores(central_pat)
    s = net.scores(y_pat)
    r_hist, r_eval = r[:1024], r[1024:]
    s_hist, s_eval = s[:1024], s[1024:]
    B_ref, H_ref = exact_cox_breslow(r_hist, labels)

    if not (0.0 < H_ref[0] <= H_ref[1] <= H_ref[2] <= 20.0):
        raise RuntimeError(f"Invalid reference H_ref={H_ref}")

    obs = ~np.isnan(central_pat)
    transfer = float(np.mean(np.abs(y_pat[obs] - central_pat[obs])))

    S_hat = np.exp(-h_hat[None, :] * np.exp(b_hat * s_eval)[:, None])
    S_ref = np.exp(-H_ref[None, :] * np.exp(B_ref * r_eval)[:, None])
    if not (
        np.all(np.isfinite(S_hat))
        and np.all(S_hat >= 0.0)
        and np.all(S_hat <= 1.0)
        and np.all(S_hat[:, 0] >= S_hat[:, 1] - 1e-15)
        and np.all(S_hat[:, 1] >= S_hat[:, 2] - 1e-15)
    ):
        raise ValueError("Candidate survival curves violate finiteness/monotonicity/[0,1]")

    e = S_hat - S_ref
    e_early = e[:, :2]
    early = float(np.mean(np.abs(e_early) + np.maximum(e_early, 0.0)))
    e_late = e[:, 1:]
    late = float(np.mean(np.abs(e_late) + np.maximum(-e_late, 0.0)))

    ev_idx = np.where(labels[:, 0] > 0.5)[0]
    times = labels[:, 1]
    comp = times[ev_idx, None] < times[None, :]
    if not np.any(comp):
        raise RuntimeError("Empty comparable pair set")
    dr = np.sign(r_hist[ev_idx, None] - r_hist[None, :])
    ds = np.sign(s_hist[ev_idx, None] - s_hist[None, :])
    order_sq = float(np.mean((0.5 * (ds - dr))[comp] ** 2))

    c_eval = central_pat[1024:]
    y_eval = y_pat[1024:]
    has_stream = np.any(~np.isnan(c_eval), axis=2)
    w_means = []
    for m in range(3):
        other = np.any(np.delete(has_stream, m, axis=1), axis=1)
        idx = has_stream[:, m] & other
        if not np.any(idx):
            raise RuntimeError(f"Empty withdrawal set for stream {m}")
        c_drop = c_eval[idx].copy()
        y_drop = y_eval[idx].copy()
        c_drop[:, m, :] = np.nan
        y_drop[:, m, :] = np.nan
        r_minus = net.scores(c_drop)
        s_minus = net.scores(y_drop)
        diff = np.abs(b_hat * (s_eval[idx] - s_minus) - B_ref * (r_eval[idx] - r_minus))
        w_means.append(float(np.mean(diff)))
    withdrawal = float(np.mean(w_means))

    return {
        "transfer": transfer,
        "early": early,
        "late": late,
        "order_sq": order_sq,
        "withdrawal": withdrawal,
        "B_ref": float(B_ref),
        "H_ref": [float(v) for v in H_ref],
        "b_hat": float(b_hat),
        "h_hat": [float(v) for v in h_hat],
    }
