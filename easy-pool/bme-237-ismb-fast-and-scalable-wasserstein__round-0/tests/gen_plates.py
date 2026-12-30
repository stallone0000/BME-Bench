"""Independent deterministic 12-regime plate generator for hidden evaluation."""
import numpy as np
import torch
from scipy.special import ndtr

LOG_DOSE_ALL = np.linspace(-2.0, 2.0, 9, dtype=np.float64)
DOSE_ALL = np.exp(LOG_DOSE_ALL)
N_GATES = 160
N_CELLS = 40
N_MARKERS = 48
PLATES_PER_REGIME = 3

MIX_SEP = np.array([
    [0.62, 0.30, 0.08, 0.00, 0.00],
    [0.06, 0.24, 0.40, 0.24, 0.06],
    [0.00, 0.00, 0.08, 0.30, 0.62],
], dtype=np.float64)

MIX_MED = np.array([
    [0.50, 0.32, 0.14, 0.04, 0.00],
    [0.08, 0.24, 0.36, 0.24, 0.08],
    [0.00, 0.04, 0.14, 0.32, 0.50],
], dtype=np.float64)

MIX_OVERLAP = np.array([
    [0.36, 0.29, 0.19, 0.11, 0.05],
    [0.12, 0.23, 0.30, 0.23, 0.12],
    [0.05, 0.11, 0.19, 0.29, 0.36],
], dtype=np.float64)

MIX_SKEW = np.array([
    [0.56, 0.32, 0.10, 0.02, 0.00],
    [0.14, 0.30, 0.32, 0.18, 0.06],
    [0.00, 0.06, 0.16, 0.32, 0.46],
], dtype=np.float64)

REGIMES = [
    ("R01_reference_balanced", dict(
        dir_het=0.70, score_span=1.30, orth_spread=0.55,
        mu0=[0.08, 0.00, 0.15], sd0=[0.20, 0.28, 0.16],
        tex_scale=[0.13, 0.24, 0.19], tex_decay=1.45,
        rep_align=[0.30, 0.70],
        sigma0=[0.14, 0.20], sigma1=[0.14, 0.20],
        mix=MIX_MED, yield_range=[16000, 23000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R02_high_texture_rich", dict(
        dir_het=0.85, score_span=1.85, orth_spread=0.60,
        mu0=[0.14, 0.00, 0.15], sd0=[0.18, 0.25, 0.15],
        tex_scale=[0.21, 0.29, 0.23], tex_decay=1.20,
        rep_align=[0.35, 0.75],
        sigma0=[0.12, 0.17], sigma1=[0.12, 0.17],
        mix=MIX_SEP, yield_range=[25000, 36000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.008,
    )),
    ("R03_flat_low_texture", dict(
        dir_het=0.50, score_span=1.08, orth_spread=0.50,
        mu0=[0.02, -0.05, 0.10], sd0=[0.08, 0.10, 0.08],
        tex_scale=[0.015, 0.020, 0.015], tex_decay=2.00,
        rep_align=[0.25, 0.65],
        sigma0=[0.18, 0.25], sigma1=[0.18, 0.25],
        mix=MIX_MED, yield_range=[11500, 16500], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R04_heavy_exposure_overlap", dict(
        dir_het=0.70, score_span=1.32, orth_spread=0.55,
        mu0=[0.08, 0.00, 0.18], sd0=[0.16, 0.22, 0.14],
        tex_scale=[0.12, 0.22, 0.19], tex_decay=1.45,
        rep_align=[0.35, 0.70],
        sigma0=[0.14, 0.20], sigma1=[0.14, 0.20],
        mix=MIX_OVERLAP, yield_range=[23000, 33000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R05_high_detector_noise", dict(
        dir_het=0.75, score_span=1.42, orth_spread=0.60,
        mu0=[0.08, 0.00, 0.12], sd0=[0.16, 0.22, 0.14],
        tex_scale=[0.09, 0.16, 0.13], tex_decay=1.55,
        rep_align=[0.40, 0.75],
        sigma0=[0.30, 0.40], sigma1=[0.30, 0.40],
        mix=MIX_SEP, yield_range=[21000, 30000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R06_asym_noisy_det0_sharp_det1", dict(
        dir_het=0.85, score_span=1.42, orth_spread=0.60,
        mu0=[0.08, 0.00, 0.15], sd0=[0.18, 0.24, 0.15],
        tex_scale=[0.12, 0.20, 0.16], tex_decay=1.45,
        rep_align=[0.55, 0.85],
        sigma0=[0.42, 0.56], sigma1=[0.11, 0.16],
        mix=MIX_MED, yield_range=[17000, 24000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R07_asym_sharp_det0_noisy_det1", dict(
        dir_het=0.60, score_span=1.38, orth_spread=0.55,
        mu0=[0.08, 0.00, 0.15], sd0=[0.18, 0.24, 0.15],
        tex_scale=[0.13, 0.22, 0.18], tex_decay=1.45,
        rep_align=[0.10, 0.45],
        sigma0=[0.11, 0.16], sigma1=[0.42, 0.56],
        mix=MIX_MED, yield_range=[17000, 24000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R08_low_yield_sparse", dict(
        dir_het=0.65, score_span=1.22, orth_spread=0.55,
        mu0=[-0.08, 0.00, 0.10], sd0=[0.14, 0.20, 0.12],
        tex_scale=[0.08, 0.14, 0.11], tex_decay=1.65,
        rep_align=[0.30, 0.70],
        sigma0=[0.13, 0.19], sigma1=[0.13, 0.19],
        mix=MIX_SEP, yield_range=[11000, 15500], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R09_high_dir_heterogeneity", dict(
        dir_het=1.60, score_span=1.50, orth_spread=0.85,
        mu0=[0.10, 0.05, 0.18], sd0=[0.18, 0.26, 0.16],
        tex_scale=[0.15, 0.24, 0.19], tex_decay=1.40,
        rep_align=[-0.45, 0.80],
        sigma0=[0.14, 0.20], sigma1=[0.14, 0.20],
        mix=MIX_SKEW, yield_range=[18000, 26000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R10_steep_shifted_ec50", dict(
        dir_het=0.70, score_span=1.48, orth_spread=0.55,
        mu0=[0.12, 0.25, 0.45], sd0=[0.16, 0.34, 0.15],
        tex_scale=[0.14, 0.25, 0.21], tex_decay=1.40,
        rep_align=[0.35, 0.70],
        sigma0=[0.14, 0.20], sigma1=[0.14, 0.20],
        mix=MIX_MED, yield_range=[19000, 27000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R11_ch_texture_asym", dict(
        dir_het=0.65, score_span=1.38, orth_spread=0.55,
        mu0=[-0.10, -0.10, -0.10], sd0=[0.18, 0.26, 0.15],
        tex_scale=[0.04, 0.32, 0.28], tex_decay=1.25,
        rep_align=[0.30, 0.70],
        sigma0=[0.13, 0.19], sigma1=[0.13, 0.19],
        mix=MIX_SKEW, yield_range=[17000, 24000], x_floor=2.2, min_y_floor=0.35, min_rank_gap=0.006,
    )),
    ("R12_boundary_tight_constraints", dict(
        dir_het=0.95, score_span=1.65, orth_spread=0.65,
        mu0=[0.30, -0.10, 0.20], sd0=[0.24, 0.28, 0.16],
        tex_scale=[0.15, 0.24, 0.19], tex_decay=1.45,
        rep_align=[0.35, 0.75],
        sigma0=[0.14, 0.20], sigma1=[0.14, 0.20],
        mix=MIX_SEP, yield_range=[23000, 33000], x_floor=1.1, min_y_floor=0.08, min_rank_gap=0.004,
    )),
]


def _make_lbnn_params(rng, direction_het, x_center_ref, cayley_fn):
    W0 = rng.normal(size=(N_MARKERS, N_MARKERS)).astype(np.float64)
    a0 = np.array(float(np.linalg.norm(W0)), dtype=np.float64)
    with torch.no_grad():
        Q0 = cayley_fn(torch.tensor(W0, dtype=torch.float64)).numpy()
    proj = Q0 @ x_center_ref
    pair_mean = 0.5 * (proj[0::2] + proj[1::2])
    b0 = np.empty(N_MARKERS, dtype=np.float64)
    b0[0::2] = -pair_mean + rng.normal(scale=0.12, size=N_MARKERS // 2)
    b0[1::2] = -pair_mean + rng.normal(scale=0.12, size=N_MARKERS // 2)

    raw = rng.normal(size=(N_MARKERS // 2, 2))
    mean_pair = raw.mean(axis=1, keepdims=True)
    half_diff = np.abs(raw[:, 1:2] - raw[:, 0:1]) * 0.5 * direction_het
    q1 = np.empty(N_MARKERS, dtype=np.float64)
    q1[0::2] = (mean_pair - half_diff)[:, 0]
    q1[1::2] = (mean_pair + half_diff)[:, 0]
    q1 /= np.linalg.norm(q1)
    if q1[0] < -0.5:
        q1_flip = np.empty_like(q1)
        q1_flip[0::2] = -q1[1::2]
        q1_flip[1::2] = -q1[0::2]
        q1 = q1_flip
    v = -q1[1:] / (1.0 + q1[0])
    W1 = np.zeros((1, N_MARKERS), dtype=np.float64)
    W1[0, 1:] = v
    a1 = np.array(float(np.linalg.norm(W1)), dtype=np.float64)
    b1 = np.zeros((1,), dtype=np.float64)
    return {
        "layers.0.weight": W0,
        "layers.0.bias": b0,
        "layers.0.alpha": a0,
        "layers.1.weight": W1,
        "layers.1.bias": b1,
        "layers.1.alpha": a1,
    }, Q0


def forward_probs_from_mu(mu0_obs, mu1_obs, mix, edge, sigma):
    """Exact multinomial bin probabilities P(g, w, p, b) given noiseless detector means."""
    G, _, N = mu0_obs.shape
    P = np.empty((G, 3, 2, 24), dtype=np.float64)
    for p, mu in enumerate((mu0_obs, mu1_obs)):
        z = (edge[:, p, None, None, :] - mu[:, :, :, None]) / sigma[:, p, None, None, None]
        cdf = ndtr(z)
        bp = np.empty((G, 5, N, 24), dtype=np.float64)
        bp[..., 0] = cdf[..., 0]
        bp[..., 1:-1] = cdf[..., 1:] - cdf[..., :-1]
        bp[..., -1] = 1.0 - cdf[..., -1]
        p_dose = bp.mean(axis=2)
        P[:, :, p, :] = np.einsum("wj,gjb->gwb", mix, p_dose)
    P = np.clip(P, 0.0, 1.0)
    P /= P.sum(axis=-1, keepdims=True)
    return P


def generate_plate(seed, cfg, geometry_cls, cayley_fn):
    """Generate one contract-valid hidden plate and its ground truth."""
    rng = np.random.default_rng(seed)
    G, N = N_GATES, N_CELLS
    x_ref = np.full(N_MARKERS, 3.8, dtype=np.float64)
    params, Q0 = _make_lbnn_params(rng, cfg["dir_het"], x_ref, cayley_fn)

    gate_centers = rng.uniform(3.2, 4.4, size=(G, 1, N_MARKERS))
    orth_noise = rng.normal(scale=cfg["orth_spread"], size=(G, N, N_MARKERS))
    x_raw = gate_centers + orth_noise
    min_x = np.min(x_raw, axis=(1, 2))
    x_raw = x_raw + np.maximum(0.0, cfg["x_floor"] - min_x)[:, None, None]

    # Ensure zero activation ties at controls by nudging any near-tie pair
    b0 = params["layers.0.bias"]
    pre = x_raw @ Q0.T + b0[None, None, :]
    pair_diff = pre[..., 0::2] - pre[..., 1::2]
    if np.min(np.abs(pair_diff)) < 1e-4:
        # Perturb b0 slightly along random directions until clear of ties
        for _ in range(20):
            b0 = b0 + rng.normal(scale=1e-3, size=N_MARKERS)
            params["layers.0.bias"] = b0
            pre = x_raw @ Q0.T + b0[None, None, :]
            if np.min(np.abs(pre[..., 0::2] - pre[..., 1::2])) >= 1e-4:
                break

    geom0 = geometry_cls(dict(params, x=x_raw))
    sc0, dir0 = geom0.score, geom0.direction
    ord0 = np.argsort(sc0, axis=1, kind="stable")
    inv0 = np.argsort(ord0, axis=1)
    sc0_s = np.take_along_axis(sc0, ord0, axis=1)

    span = cfg["score_span"]
    t_grid = np.linspace(0.0, span, N)[None, :] + rng.uniform(-0.15, 0.15, size=(G, N)) * (span / N)
    t_grid = np.sort(t_grid, axis=1)
    shift_sc = np.max(sc0_s - t_grid, axis=1, keepdims=True) + 0.05
    target_s = t_grid + shift_sc
    delta = np.take_along_axis(target_s - sc0_s, inv0, axis=1)
    x = x_raw + delta[:, :, None] * dir0
    # Ensure nonnegative untreated markers
    if np.min(x) < 0.05:
        x = x - np.min(x) + 0.15
    for g in range(G):
        x[g] = x[g, rng.permutation(N)]

    geom = geometry_cls(dict(params, x=x))
    score, direction = geom.score, geom.direction
    order = np.argsort(score, axis=1, kind="stable")
    inv_order = np.argsort(order, axis=1)
    score_s = np.take_along_axis(score, order, axis=1)

    # Verify exact ray linearity & zero activation ties
    pre_final = x @ Q0.T + params["layers.0.bias"][None, None, :]
    assert float(np.min(np.abs(pre_final[..., 0::2] - pre_final[..., 1::2]))) > 1e-5
    y6 = geom.transport(np.full((G, 9, N), 6.0, dtype=np.float64))
    sc6, _ = geom.field(y6[:, 0])
    assert float(np.max(np.abs((sc6 - score) - 6.0))) < 1e-9

    u_sorted = (np.arange(N, dtype=np.float64) + 0.5) / N
    B = np.cos(np.outer(np.arange(7, dtype=np.float64), np.pi * u_sorted))
    mu0 = np.array(cfg["mu0"], dtype=np.float64)
    sd0 = np.array(cfg["sd0"], dtype=np.float64)
    tex_scale = np.array(cfg["tex_scale"], dtype=np.float64)
    decay = float(cfg["tex_decay"])

    theta = np.zeros((G, 3, 7), dtype=np.float64)
    for g in range(G):
        for _att in range(400):
            th = np.zeros((3, 7), dtype=np.float64)
            th[:, 0] = rng.normal(loc=mu0, scale=sd0)
            for k in range(1, 7):
                th[:, k] = rng.normal(loc=0.0, scale=tex_scale * (k ** (-decay)))
            logA = th[0] @ B
            logC = th[1] @ B
            logh = th[2] @ B
            s_s = np.exp(logA)[None, :] / (
                1.0 + np.exp(np.exp(logh)[None, :] * (logC[None, :] - LOG_DOSE_ALL[:, None]))
            )
            if np.max(s_s) > 5.75:
                continue
            if np.min(np.diff(score_s[g][None, :] + s_s, axis=1)) < cfg["min_rank_gap"]:
                continue
            s_in = np.take_along_axis(s_s, inv_order[g][None, :], axis=1)
            y_g = x[g][None, :, :] + s_in[:, :, None] * direction[g][None, :, :]
            if np.min(y_g) < cfg["min_y_floor"]:
                continue
            theta[g] = th
            break
        else:
            raise RuntimeError(f"Failed to sample valid gate {g} for seed {seed}")

    logA_s = np.einsum("gk,kn->gn", theta[:, 0, :], B)
    logC_s = np.einsum("gk,kn->gn", theta[:, 1, :], B)
    logh_s = np.einsum("gk,kn->gn", theta[:, 2, :], B)
    s_true_s = np.exp(logA_s)[:, None, :] / (
        1.0 + np.exp(np.exp(logh_s)[:, None, :] * (logC_s[:, None, :] - LOG_DOSE_ALL[None, :, None]))
    )
    s_true = np.take_along_axis(s_true_s, inv_order[:, None, :], axis=2)

    mean_dir = direction.mean(axis=1)
    mean_dir /= np.linalg.norm(mean_dir, axis=1, keepdims=True)
    orth = rng.normal(size=(G, N_MARKERS))
    orth -= np.sum(orth * mean_dir, axis=1, keepdims=True) * mean_dir
    orth /= np.linalg.norm(orth, axis=1, keepdims=True)
    align = rng.uniform(cfg["rep_align"][0], cfg["rep_align"][1], size=(G, 1))
    reporter = align * mean_dir + np.sqrt(1.0 - align ** 2) * orth
    reporter /= np.linalg.norm(reporter, axis=1, keepdims=True)
    bias = rng.uniform(-1.0, 1.0, size=(G,)).astype(np.float64)

    y_obs = geom.transport(s_true)[:, 0::2, :, :]
    mu0_obs = score[:, None, :] + s_true[:, 0::2, :]
    mu1_obs = np.einsum("gm,gdnm->gdn", reporter, y_obs) + bias[:, None, None]

    sigma = np.empty((G, 2), dtype=np.float64)
    sigma[:, 0] = rng.uniform(cfg["sigma0"][0], cfg["sigma0"][1], size=G)
    sigma[:, 1] = rng.uniform(cfg["sigma1"][0], cfg["sigma1"][1], size=G)
    mix = np.array(cfg["mix"], dtype=np.float64)

    edge = np.empty((G, 2, 23), dtype=np.float64)
    for p, mu in enumerate((mu0_obs, mu1_obs)):
        lo = mu.min(axis=(1, 2)) - 2.0 * sigma[:, p]
        hi = mu.max(axis=(1, 2)) + 2.0 * sigma[:, p]
        t = np.linspace(0.0, 1.0, 23, dtype=np.float64)[None, :]
        edge[:, p, :] = lo[:, None] + (hi - lo)[:, None] * t

    P_true = forward_probs_from_mu(mu0_obs, mu1_obs, mix, edge, sigma)
    counts = np.empty((G, 3, 2, 24), dtype=np.int64)
    ylo, yhi = cfg["yield_range"]
    for g in range(G):
        for w in range(3):
            for p in range(2):
                M = int(rng.integers(ylo, yhi + 1))
                counts[g, w, p] = rng.multinomial(M, P_true[g, w, p])

    plate = dict(
        x=x.astype(np.float64),
        dose=DOSE_ALL.copy(),
        mix=mix,
        reporter=reporter.astype(np.float64),
        bias=bias,
        sigma=sigma,
        edge=edge,
        counts=counts,
        **params,
    )
    return plate, s_true.astype(np.float64), P_true
