"""Calibrate all 12 hidden regimes against CONTRACT.md ceilings: blind exact-MLE vs strong competent baseline."""
import sys
import time
import numpy as np
from scipy.optimize import minimize

sys.path.insert(0, "/workspace")
from models.engine import Section


# ---------- Tissue Layout Generators (strictly in [-1, 1]^2) ----------

def _fit_box(pts, rng, half_lo=0.45, half_hi=0.53, offset_max=0.35):
    pts = pts - pts.mean(0, keepdims=True)
    m = np.abs(pts).max()
    if m > 0:
        pts = pts / m
    theta = rng.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    pts = pts @ R.T
    m = np.abs(pts).max()
    target = rng.uniform(half_lo, half_hi)
    pts = pts * (target / max(m, 1e-9))
    lo = np.maximum(-offset_max, -0.94 - pts.min(0))
    hi = np.minimum(offset_max, 0.94 - pts.max(0))
    shift = rng.uniform(np.minimum(lo, hi), np.maximum(lo, hi))
    pts = pts + shift
    return np.clip(pts, -0.98, 0.98)


def _deform_smooth(pts, rng, strength=0.11):
    a1, a2 = rng.uniform(-strength, strength, 2)
    f1, f2 = rng.uniform(1.2, 2.2, 2)
    p1, p2 = rng.uniform(0.0, 2.0 * np.pi, 2)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    return np.column_stack([x + a1 * np.sin(f1 * y + p1),
                            y + a2 * np.sin(f2 * x + p2)])


def sample_layout(kind_name, n, rng, half_lo=0.45, half_hi=0.53, offset_max=0.35):
    if kind_name == "dense_disk":
        r = rng.uniform(0.0, 1.0, n) ** 0.58
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.12)
    elif kind_name == "cortical_fold":
        t = rng.uniform(-1.0, 1.0, n)
        depth = rng.beta(1.5, 2.0, n) * 2.0 - 1.0
        pts = np.column_stack([t, 0.28 * np.sin(1.9 * t) + 0.56 * depth])
        pts = _deform_smooth(pts, rng, 0.08)
    elif kind_name == "annulus_lumen":
        r = np.sqrt(rng.uniform(0.32 ** 2, 1.0, n))
        ang = rng.uniform(0.0, 2.0 * np.pi, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.10)
    elif kind_name == "bilateral_lobes":
        n1 = int(0.43 * n)
        n2 = int(0.43 * n)
        n3 = n - n1 - n2
        p1 = rng.normal([-0.48, 0.0], [0.25, 0.36], (n1, 2))
        p2 = rng.normal([0.48, 0.0], [0.25, 0.36], (n2, 2))
        p3 = np.column_stack([rng.uniform(-0.36, 0.36, n3), rng.normal(0.0, 0.18, n3)])
        pts = _deform_smooth(np.vstack([p1, p2, p3]), rng, 0.09)
    elif kind_name == "follicles":
        centers = np.array([[-0.44, -0.40], [0.42, -0.34], [-0.22, 0.44], [0.44, 0.40]])
        n_s = int(0.34 * n)
        n_c = n - n_s
        cid = rng.integers(0, len(centers), n_c)
        pc = centers[cid] + rng.normal(0.0, 0.22, (n_c, 2))
        ps = rng.uniform(-0.85, 0.85, (n_s, 2))
        pts = _deform_smooth(np.vstack([pc, ps]), rng, 0.08)
    elif kind_name == "horseshoe":
        ang = rng.uniform(-0.62 * np.pi, 0.62 * np.pi, n)
        r = rng.uniform(0.42, 0.98, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.08)
    elif kind_name == "gradient_sheet":
        x = rng.beta(1.3, 2.1, n) * 2.0 - 1.0
        y = rng.uniform(-0.80, 0.80, n)
        pts = _deform_smooth(np.column_stack([x, y]), rng, 0.14)
    else:
        raise ValueError(kind_name)
    return _fit_box(pts, rng, half_lo=half_lo, half_hi=half_hi, offset_max=offset_max)


def select_anchors(pts, m, mode, rng):
    n = len(pts)
    if mode == "uniform":
        w = np.ones(n)
    elif mode == "unilateral":
        ang = rng.uniform(0.0, 2.0 * np.pi)
        proj = pts[:, 0] * np.cos(ang) + pts[:, 1] * np.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-9)
        w = np.exp(3.2 * (proj - 0.5))
    elif mode == "central_hole":
        d = np.linalg.norm(pts - pts.mean(0), axis=1)
        med = np.median(d)
        w = np.where(d < 0.78 * med, 0.04, 1.0)
    elif mode == "interior_only":
        d = np.linalg.norm(pts - pts.mean(0), axis=1)
        q68 = np.quantile(d, 0.68)
        w = np.where(d > q68, 0.12, 1.0)
    elif mode == "striped_loss":
        ang = rng.uniform(0.0, np.pi)
        proj = pts[:, 0] * np.cos(ang) + pts[:, 1] * np.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-9)
        band = np.sin(3.5 * np.pi * proj)
        w = np.where(band < -0.2, 0.06, 1.0)
    elif mode == "patchy":
        c1 = pts[rng.integers(0, n)]
        c2 = pts[rng.integers(0, n)]
        rad = 0.24 * (pts.max(0) - pts.min(0)).mean()
        d1 = np.linalg.norm(pts - c1, axis=1)
        d2 = np.linalg.norm(pts - c2, axis=1)
        w = np.where((d1 < rad) | (d2 < rad), 0.05, 1.0)
    else:
        raise ValueError(mode)
    p = w / w.sum()
    idx_a = rng.choice(n, size=m, replace=False, p=p)
    mask = np.zeros(n, dtype=bool)
    mask[idx_a] = True
    idx_q = np.where(~mask)[0]
    rng.shuffle(idx_a)
    rng.shuffle(idx_q)
    return idx_a, idx_q


def make_warp(cond, rng, force_reflect=False):
    t1, t2 = rng.uniform(0.0, 2.0 * np.pi, 2)
    U = np.array([[np.cos(t1), -np.sin(t1)], [np.sin(t1), np.cos(t1)]])
    V = np.array([[np.cos(t2), -np.sin(t2)], [np.sin(t2), np.cos(t2)]])
    if force_reflect or rng.random() < 0.5:
        V[:, 1] *= -1.0
    s = np.sqrt(cond)
    return (U @ np.diag([s, 1.0 / s]) @ V.T).astype(np.float64)


def generate_section(cfg, rng):
    m, q, g = int(cfg["m"]), int(cfg["q"]), int(cfg["g"])
    n = m + q
    pts_all = sample_layout(
        cfg["layout"], n, rng,
        half_lo=cfg.get("half_lo", 0.44),
        half_hi=cfg.get("half_hi", 0.52),
        offset_max=cfg.get("offset_max", 0.36),
    )
    idx_a, idx_q = select_anchors(pts_all, m, cfg["retention"], rng)
    r_anchor = pts_all[idx_a].astype(np.float64)
    r_query = pts_all[idx_q].astype(np.float64)
    r_all = np.vstack([r_anchor, r_query])

    n_kinds, n_lanes = cfg["n_kinds"], cfg["n_lanes"]
    kind_pool = rng.choice(np.arange(11, 99), size=n_kinds, replace=False)
    lane_pool = rng.choice(np.arange(101, 199), size=n_lanes, replace=False)
    if cfg.get("absent_anchor_labels", False):
        n_abs_k = min(2, max(1, n_kinds - 2))
        kind_a = rng.choice(kind_pool[:-n_abs_k], size=m)
        kind_q = rng.choice(kind_pool, size=q)
        lane_a = rng.choice(lane_pool[:-1], size=m)
        lane_q = rng.choice(lane_pool, size=q)
        kind = np.concatenate([kind_a, kind_q]).astype(np.int64)
        lane = np.concatenate([lane_a, lane_q]).astype(np.int64)
    else:
        kind = rng.choice(kind_pool, size=n).astype(np.int64)
        lane = rng.choice(lane_pool, size=n).astype(np.int64)

    amp = np.array(cfg["amp"], dtype=np.float64)
    scales = np.array(cfg["scales"], dtype=np.float64)
    warp = make_warp(cfg["warp_cond"], rng, force_reflect=cfg.get("force_reflect", False))

    n_lo, n_hi = cfg["noise_range"]
    noise = np.exp(rng.uniform(np.log(n_lo), np.log(n_hi), n)).astype(np.float64)

    u = r_all @ warp
    du = u[:, None, :] - u[None, :, :]
    h2 = np.sum(du * du, axis=-1)
    Sigma = (
        (amp[0] ** 2) * np.exp(-h2 / (2.0 * scales[0] ** 2))
        + (amp[1] ** 2) * np.exp(-h2 / (2.0 * scales[1] ** 2))
        + (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(noise ** 2)
    )
    L = np.linalg.cholesky(Sigma)
    x = (L @ rng.standard_normal((n, g))).astype(np.float64)

    dq = r_query[:, None, :] - r_query[None, :, :]
    d2q = np.sum(dq * dq, axis=-1)
    captures = []
    for cap_cfg in (cfg["broad"], cfg["narrow"]):
        e_lo, e_hi = cap_cfg["eff_range"]
        eff = np.exp(rng.uniform(np.log(e_lo), np.log(e_hi), q)).astype(np.float64)
        eff = eff / np.exp(np.mean(np.log(eff)))
        rad = float(cap_cfg["radius"])
        rate = float(cap_cfg["rate"])
        amb = float(cap_cfg["ambient"])
        lam = amb + rate * np.outer(eff, eff) * np.exp(-d2q / (2.0 * rad ** 2))
        iu, ju = np.triu_indices(q, k=1)
        cu = rng.poisson(lam[iu, ju]).astype(np.int64)
        C = np.zeros((q, q), dtype=np.int64)
        C[iu, ju] = cu
        C[ju, iu] = cu
        captures.append(dict(
            count=C, efficiency=eff,
            ambient=np.array(amb, dtype=np.float64),
            rate=np.array(rate, dtype=np.float64),
            radius=np.array(rad, dtype=np.float64),
        ))

    section = dict(
        anchor=r_anchor, x=x, kind=kind, lane=lane, noise=noise,
        amp=amp, scales=scales, warp=warp,
        seed=np.array(int(rng.integers(1, 10 ** 8)), dtype=np.int64),
    )
    return section, captures[0], captures[1], r_query


def get_regimes():
    return [
        dict(name="R01_cortical_aniso", layout="cortical_fold", retention="uniform",
             m=64, q=165, g=96, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.05, 0.62, 1.4, 1.0], scales=[0.38, 0.095], warp_cond=2.3,
             noise_range=(0.66, 0.84), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=7.4, ambient=0.06, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.09, rate=4.8, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R02_central_dropout", layout="dense_disk", retention="central_hole",
             m=56, q=175, g=104, n_kinds=6, n_lanes=3, absent_anchor_labels=True,
             amp=[1.05, 0.62, 1.5, 1.1], scales=[0.35, 0.09], warp_cond=1.8,
             noise_range=(0.70, 0.88), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=7.4, ambient=0.07, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.09, rate=4.6, ambient=0.03, eff_range=(0.55, 1.80))),

        dict(name="R03_unilateral_loss", layout="gradient_sheet", retention="unilateral",
             m=52, q=170, g=112, n_kinds=5, n_lanes=4, absent_anchor_labels=True,
             amp=[1.10, 0.62, 1.4, 1.2], scales=[0.38, 0.095], warp_cond=1.8,
             noise_range=(0.68, 0.84), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.32, rate=7.2, ambient=0.06, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.09, rate=4.4, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R04_sparse_anchors", layout="bilateral_lobes", retention="uniform",
             m=28, q=175, g=112, n_kinds=4, n_lanes=3, absent_anchor_labels=True,
             amp=[1.08, 0.64, 1.4, 1.1], scales=[0.36, 0.09], warp_cond=1.8,
             noise_range=(0.66, 0.82), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=6.8, ambient=0.06, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.09, rate=4.5, ambient=0.03, eff_range=(0.55, 1.80))),

        dict(name="R05_heavy_confounders", layout="follicles", retention="patchy",
             m=72, q=175, g=104, n_kinds=8, n_lanes=5, absent_anchor_labels=True,
             amp=[1.05, 0.62, 2.5, 2.1], scales=[0.35, 0.09], warp_cond=2.0,
             noise_range=(0.68, 0.84), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.30, rate=7.0, ambient=0.08, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.085, rate=4.4, ambient=0.035, eff_range=(0.55, 1.80))),

        dict(name="R06_annulus_lumen", layout="annulus_lumen", retention="striped_loss",
             m=64, q=175, g=104, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.08, 0.64, 1.4, 1.0], scales=[0.38, 0.095], warp_cond=2.0,
             noise_range=(0.66, 0.82), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.32, rate=9.2, ambient=0.07, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.09, rate=5.4, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R07_extreme_efficiency", layout="dense_disk", retention="uniform",
             m=64, q=170, g=104, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.05, 0.62, 1.4, 1.0], scales=[0.35, 0.09], warp_cond=1.8,
             noise_range=(0.72, 0.90), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=9.2, ambient=0.09, eff_range=(0.35, 2.85)),
             narrow=dict(radius=0.09, rate=5.4, ambient=0.04, eff_range=(0.35, 2.85))),

        dict(name="R08_high_ambient", layout="horseshoe", retention="patchy",
             m=64, q=170, g=104, n_kinds=6, n_lanes=3, absent_anchor_labels=True,
             amp=[1.08, 0.64, 1.5, 1.1], scales=[0.38, 0.095], warp_cond=1.8,
             noise_range=(0.66, 0.82), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.32, rate=10.5, ambient=0.42, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.09, rate=6.8, ambient=0.18, eff_range=(0.60, 1.65))),

        dict(name="R09_low_gene_panel", layout="cortical_fold", retention="interior_only",
             m=84, q=155, g=52, n_kinds=4, n_lanes=2, absent_anchor_labels=False,
             amp=[1.10, 0.68, 1.3, 1.0], scales=[0.38, 0.095], warp_cond=1.7,
             noise_range=(0.50, 0.64), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=7.8, ambient=0.06, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.09, rate=5.4, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R10_heteroscedastic_noise", layout="bilateral_lobes", retention="striped_loss",
             m=64, q=170, g=112, n_kinds=5, n_lanes=4, absent_anchor_labels=True,
             amp=[1.05, 0.65, 1.5, 1.2], scales=[0.36, 0.09], warp_cond=1.9,
             noise_range=(0.35, 1.55), half_lo=0.45, half_hi=0.52,
             broad=dict(radius=0.31, rate=6.8, ambient=0.07, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.09, rate=4.6, ambient=0.03, eff_range=(0.55, 1.80))),

        dict(name="R11_large_dense", layout="follicles", retention="uniform",
             m=96, q=236, g=120, n_kinds=6, n_lanes=4, absent_anchor_labels=True,
             amp=[1.05, 0.62, 1.5, 1.2], scales=[0.34, 0.09], warp_cond=2.0,
             noise_range=(0.76, 0.96), half_lo=0.46, half_hi=0.54,
             broad=dict(radius=0.30, rate=5.4, ambient=0.06, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.08, rate=4.5, ambient=0.025, eff_range=(0.60, 1.65))),

        dict(name="R12_extreme_warp_offcenter", layout="horseshoe", retention="interior_only",
             m=64, q=165, g=112, n_kinds=5, n_lanes=3, absent_anchor_labels=True,
             amp=[1.10, 0.65, 1.4, 1.1], scales=[0.42, 0.095], warp_cond=2.5,
             force_reflect=True, offset_max=0.42,
             noise_range=(0.64, 0.80), half_lo=0.44, half_hi=0.50,
             broad=dict(radius=0.31, rate=7.8, ambient=0.07, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.09, rate=5.0, ambient=0.03, eff_range=(0.55, 1.80))),
    ]


def top8_neighbors(Y):
    d = Y[:, None, :] - Y[None, :, :]
    D = np.sum(d * d, axis=-1)
    np.fill_diagonal(D, np.inf)
    idx = np.argsort(D, axis=1, kind="mergesort")[:, :8]
    return D, idx


def score_section(R, P8, P5, F):
    mol = float(np.mean(np.linalg.norm(P8 - R, axis=1)))
    dR = R[:, None, :] - R[None, :, :]
    DR = np.sum(dR * dR, axis=-1)
    d5 = P5[:, None, :] - P5[None, :, :]
    DP5 = np.sum(d5 * d5, axis=-1)
    broad = float(np.mean(np.abs(DP5 - DR)))
    loc = float(np.mean(np.linalg.norm(F - R, axis=1)))
    _, BR = top8_neighbors(R)
    DF, BF = top8_neighbors(F)
    Q = len(R)
    inter = sum(len(set(BF[i].tolist()) & set(BR[i].tolist())) for i in range(Q))
    contact = 1.0 - inter / (8.0 * Q)
    rows = np.repeat(np.arange(Q), 8)
    cols = BR.ravel()
    local_len = float(np.mean(np.abs(np.sqrt(DF[rows, cols]) - np.sqrt(DR[rows, cols]))))
    return dict(molecular=mol, broad=broad, localization=loc, contact=contact, local_len=local_len)


# ---------- Blind Exact-MLE Solver ----------

def build_mol_static(sec):
    M = len(sec["anchor"])
    N, G = sec["x"].shape
    Q = N - M
    S = (sec["x"] @ sec["x"].T) / G
    kind, lane, amp = sec["kind"], sec["lane"], sec["amp"]
    C_nuis = (
        (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(sec["noise"] ** 2)
    )
    return dict(M=M, Q=Q, N=N, G=G, X=sec["x"], S=S, C_nuis=C_nuis,
                kind=kind, lane=lane, noise=sec["noise"],
                anchor=sec["anchor"], amp=amp, scales=sec["scales"], warp=sec["warp"])


def deconfounded_init(st):
    M, Q, N, G = st["M"], st["Q"], st["N"], st["G"]
    X, amp, scales, warp = st["X"], st["amp"], st["scales"], st["warp"]

    uk = np.unique(st["kind"])
    ul = np.unique(st["lane"])
    Z = np.hstack([(st["kind"][:, None] == uk[None, :]).astype(np.float64),
                   (st["lane"][:, None] == ul[None, :]).astype(np.float64)])
    prior_inv = np.concatenate([
        np.full(len(uk), 1.0 / max(amp[2] ** 2, 1e-8)),
        np.full(len(ul), 1.0 / max(amp[3] ** 2, 1e-8)),
    ])
    w = 1.0 / (amp[0] ** 2 + amp[1] ** 2 + st["noise"] ** 2)
    Zw = Z * w[:, None]
    B_hat = np.linalg.solve(Z.T @ Zw + np.diag(prior_inv), Zw.T @ X)
    X_clean = X - Z @ B_hat

    K_hat = (X_clean @ X_clean.T) / G - np.diag(st["noise"] ** 2)
    h2_grid = np.linspace(0.0, 12.0, 2401)
    k_grid = (amp[0] ** 2) * np.exp(-h2_grid / (2 * scales[0] ** 2)) + (amp[1] ** 2) * np.exp(-h2_grid / (2 * scales[1] ** 2))
    H2 = np.interp(np.clip(K_hat, k_grid[-1] + 1e-9, k_grid[0]), k_grid[::-1], h2_grid[::-1])
    H2 = 0.5 * (H2 + H2.T)
    np.fill_diagonal(H2, 0.0)

    rm, cm = H2.mean(axis=1, keepdims=True), H2.mean(axis=0, keepdims=True)
    B = -0.5 * (H2 - rm - cm + H2.mean())
    ev, evec = np.linalg.eigh(B)
    idx = np.argsort(ev)[::-1][:2]
    U_mds = evec[:, idx] * np.sqrt(np.maximum(ev[idx], 1e-6))[None, :]

    U_a_true = st["anchor"] @ warp
    U_a_mds = U_mds[:M]
    mt, mm = U_a_true.mean(0), U_a_mds.mean(0)
    Xt, Xm = U_a_true - mt, U_a_mds - mm
    Us, _, Vts = np.linalg.svd(Xm.T @ Xt)
    R_orth = Us @ Vts
    sc = np.sum((Xm @ R_orth) * Xt) / max(np.sum(Xm * Xm), 1e-9)
    r_mds = np.clip(((U_mds - mm) @ R_orth * sc + mt)[M:] @ np.linalg.inv(warp), -0.98, 0.98)

    W_pow = np.exp(4.0 * K_hat[M:, :M] / max(amp[0] ** 2 + amp[1] ** 2, 1e-6))
    r_reg = np.clip((W_pow @ st["anchor"]) / np.maximum(W_pow.sum(axis=1, keepdims=True), 1e-9), -0.98, 0.98)

    f_mds, _ = exact_nll_and_grad(r_mds.ravel(), st, [])
    f_reg, _ = exact_nll_and_grad(r_reg.ravel(), st, [])
    return r_mds if f_mds <= f_reg else r_reg


def exact_nll_and_grad(rq_flat, st, caps):
    M, Q, N, G = st["M"], st["Q"], st["N"], st["G"]
    rq = rq_flat.reshape(Q, 2)
    r_all = np.vstack([st["anchor"], rq])
    warp = st["warp"]
    u = r_all @ warp
    du = u[:, None, :] - u[None, :, :]
    h2 = np.sum(du * du, axis=-1)

    a02, a12 = st["amp"][0] ** 2, st["amp"][1] ** 2
    s02, s12 = st["scales"][0] ** 2, st["scales"][1] ** 2
    e0 = a02 * np.exp(-h2 / (2.0 * s02))
    e1 = a12 * np.exp(-h2 / (2.0 * s12))
    Sigma = e0 + e1 + st["C_nuis"]

    L = np.linalg.cholesky(Sigma)
    logdet = 2.0 * np.sum(np.log(np.diag(L)))
    Linv = np.linalg.solve(L, np.eye(N))
    S_inv = Linv.T @ Linv
    SiS = S_inv @ st["S"]
    nll = 0.5 * G * (logdet + np.trace(SiS))

    Gamma = 0.5 * G * (S_inv - SiS @ S_inv)
    H = e0 / (2.0 * s02) + e1 / (2.0 * s12)
    W_mol = -4.0 * Gamma[M:, :] * H[M:, :]
    g_u = W_mol.sum(axis=1, keepdims=True) * u[M:] - W_mol @ u
    grad_rq = g_u @ warp.T

    if caps:
        dr = rq[:, None, :] - rq[None, :, :]
        d2 = np.sum(dr * dr, axis=-1)
        for cap in caps:
            C = cap["count"]
            eff = cap["efficiency"]
            amb = float(cap["ambient"])
            rate = float(cap["rate"])
            rad2 = float(cap["radius"]) ** 2
            sig = rate * np.outer(eff, eff) * np.exp(-d2 / (2.0 * rad2))
            lam = amb + sig
            np.fill_diagonal(lam, 1.0)
            np.fill_diagonal(sig, 0.0)
            term = lam - C * np.log(lam)
            np.fill_diagonal(term, 0.0)
            nll += 0.5 * np.sum(term)
            coeff = -(1.0 - C / lam) * sig / rad2
            np.fill_diagonal(coeff, 0.0)
            grad_rq += coeff.sum(axis=1, keepdims=True) * rq - coeff @ rq

    return float(nll), grad_rq.ravel()


def cap_only_nll_and_grad(rq_flat, Q, caps, anchor_prior=None, prior_w=0.0):
    rq = rq_flat.reshape(Q, 2)
    nll = 0.0
    grad_rq = np.zeros_like(rq)
    dr = rq[:, None, :] - rq[None, :, :]
    d2 = np.sum(dr * dr, axis=-1)
    for cap in caps:
        C = cap["count"]
        eff = cap["efficiency"]
        amb = float(cap["ambient"])
        rate = float(cap["rate"])
        rad2 = float(cap["radius"]) ** 2
        sig = rate * np.outer(eff, eff) * np.exp(-d2 / (2.0 * rad2))
        lam = amb + sig
        np.fill_diagonal(lam, 1.0)
        np.fill_diagonal(sig, 0.0)
        term = lam - C * np.log(lam)
        np.fill_diagonal(term, 0.0)
        nll += 0.5 * np.sum(term)
        coeff = -(1.0 - C / lam) * sig / rad2
        np.fill_diagonal(coeff, 0.0)
        grad_rq += coeff.sum(axis=1, keepdims=True) * rq - coeff @ rq
    if anchor_prior is not None and prior_w > 0.0:
        diff = rq - anchor_prior
        nll += 0.5 * prior_w * np.sum(diff * diff)
        grad_rq += prior_w * diff
    return float(nll), grad_rq.ravel()


def solve_blind_mle(sec, broad, narrow):
    st = build_mol_static(sec)
    Q = st["Q"]
    bounds = [(-1.0, 1.0)] * (2 * Q)
    r0 = deconfounded_init(st)
    r8 = minimize(exact_nll_and_grad, r0.ravel(), args=(st, []),
                  method="L-BFGS-B", jac=True, bounds=bounds,
                  options={"maxiter": 80, "ftol": 1e-9}).x.reshape(Q, 2)
    r5 = minimize(exact_nll_and_grad, r8.ravel(), args=(st, [broad]),
                  method="L-BFGS-B", jac=True, bounds=bounds,
                  options={"maxiter": 80, "ftol": 1e-9}).x.reshape(Q, 2)
    r1 = minimize(exact_nll_and_grad, r5.ravel(), args=(st, [broad, narrow]),
                  method="L-BFGS-B", jac=True, bounds=bounds,
                  options={"maxiter": 100, "ftol": 1e-9}).x.reshape(Q, 2)
    def predict(t, state):
        return r8 if t == 8 else (r5 if t >= 5 else r1)
    trace, F = Section(sec, predict).run()
    return trace[0], trace[3], F


def solve_strong_competent_baseline(sec, broad, narrow):
    """Strong competent decoupled baseline (the caliber a good model builds in 30-50 turns):
    - t=8: Deconfounded exact anchor-only conditional GP/MLE (ignores query-query covariance K_QQ!)
    - t=7..5: Exact Poisson MLE on broad capture + Procrustes alignment to P8 (decoupled from molecular!)
    - t=4..1: Exact Poisson MLE on broad+narrow + quadratic tether to P8 (decoupled from molecular!)
    """
    st = build_mol_static(sec)
    M, Q, N, G = st["M"], st["Q"], st["N"], st["G"]
    amp, scales, warp = st["amp"], st["scales"], st["warp"]

    # Anchor-only exact conditional Gaussian log-likelihood per query (decoupled across queries!)
    # First deconfound kind/lane via mixed-model ridge
    uk, ul = np.unique(st["kind"]), np.unique(st["lane"])
    Z = np.hstack([(st["kind"][:, None] == uk[None, :]).astype(np.float64),
                   (st["lane"][:, None] == ul[None, :]).astype(np.float64)])
    prior_inv = np.concatenate([np.full(len(uk), 1.0 / max(amp[2] ** 2, 1e-8)),
                                np.full(len(ul), 1.0 / max(amp[3] ** 2, 1e-8))])
    w = 1.0 / (amp[0] ** 2 + amp[1] ** 2 + st["noise"] ** 2)
    Zw = Z * w[:, None]
    B_hat = np.linalg.solve(Z.T @ Zw + np.diag(prior_inv), Zw.T @ st["X"])
    Xc = st["X"] - Z @ B_hat

    # Anchor covariance K_AA + diag(noise_A^2)
    ua = st["anchor"] @ warp
    dua = ua[:, None, :] - ua[None, :, :]
    h2a = np.sum(dua * dua, axis=-1)
    a02, a12 = amp[0] ** 2, amp[1] ** 2
    s02, s12 = scales[0] ** 2, scales[1] ** 2
    Kaa = a02 * np.exp(-h2a / (2 * s02)) + a12 * np.exp(-h2a / (2 * s12)) + np.diag(st["noise"][:M] ** 2)
    Kaa_inv = np.linalg.inv(Kaa)
    alpha_A = Kaa_inv @ Xc[:M]  # (M, G)

    # For each query i independently, minimize anchor-GP conditional NLL over r_i
    r8 = deconfounded_init(st)
    for i in range(Q):
        xi = Xc[M + i]
        ni2 = st["noise"][M + i] ** 2
        v0 = a02 + a12 + ni2
        def q_nll(r):
            u = r @ warp
            du = u[None, :] - ua
            h2 = np.sum(du * du, axis=-1)
            e0 = a02 * np.exp(-h2 / (2 * s02))
            e1 = a12 * np.exp(-h2 / (2 * s12))
            k = e0 + e1
            mu = k @ alpha_A
            var = max(v0 - float(k @ (Kaa_inv @ k)), 1e-4)
            res = xi - mu
            err2 = float(np.sum(res * res)) / G
            val = 0.5 * (np.log(var) + err2 / var)
            # gradient wrt k
            dk_mu = -(2.0 / G) * (alpha_A @ res) / var
            dk_var = -(1.0 / var - err2 / (var * var)) * (Kaa_inv @ k)
            dk = 0.5 * (dk_mu + 2.0 * dk_var)
            # dk/dh2 = -(e0/(2 s02) + e1/(2 s12)), dh2/du = 2(u - ua)
            dh = -(e0 / s02 + e1 / s12) * dk
            gu = dh @ du
            return val, (gu @ warp.T)
        res = minimize(q_nll, r8[i], method="L-BFGS-B", jac=True, bounds=[(-1.0, 1.0), (-1.0, 1.0)],
                       options={"maxiter": 40})
        r8[i] = res.x

    # t=5: Decoupled Poisson MLE on broad capture, then rigid Procrustes alignment to r8!
    bounds = [(-1.0, 1.0)] * (2 * Q)
    r5_raw = minimize(cap_only_nll_and_grad, r8.ravel(), args=(Q, [broad], None, 0.0),
                      method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 80}).x.reshape(Q, 2)
    # Rigid Procrustes alignment of r5_raw to r8
    m_raw, m_ref = r5_raw.mean(0), r8.mean(0)
    U, _, Vt = np.linalg.svd((r5_raw - m_raw).T @ (r8 - m_ref))
    r5 = np.clip((r5_raw - m_raw) @ (U @ Vt) + m_ref, -1.0, 1.0)

    # t=1: Decoupled Poisson MLE on broad + narrow with weak quadratic tether to r8 (no joint molecular likelihood!)
    r1 = minimize(cap_only_nll_and_grad, r5.ravel(), args=(Q, [broad, narrow], r8, 120.0),
                  method="L-BFGS-B", jac=True, bounds=bounds, options={"maxiter": 100}).x.reshape(Q, 2)
    def predict(t, state):
        return r8 if t == 8 else (r5 if t >= 5 else r1)
    trace, F = Section(sec, predict).run()
    return trace[0], trace[3], F


if __name__ == "__main__":
    t0 = time.time()
    n_sec = int(sys.argv[1]) if len(sys.argv) > 1 else 10
    run_base = "--base" in sys.argv
    mle_means, base_means = [], []
    for r_i, cfg in enumerate(get_regimes()):
        rrng = np.random.default_rng(202600 + r_i * 1000)
        ms_m, ms_b = [], []
        for s_i in range(n_sec):
            sec, br, nr, rq = generate_section(cfg, rrng)
            P8, P5, F = solve_blind_mle(sec, br, nr)
            ms_m.append(score_section(rq, P8, P5, F))
            if run_base:
                P8b, P5b, Fb = solve_strong_competent_baseline(sec, br, nr)
                ms_b.append(score_section(rq, P8b, P5b, Fb))
        am = {k: float(np.mean([d[k] for d in ms_m])) for k in ms_m[0]}
        mle_means.append(am)
        print(f"{cfg['name']:26s} MLE:  mol={am['molecular']:.4f} brd={am['broad']:.4f} loc={am['localization']:.4f} cnt={am['contact']:.4f} len={am['local_len']:.4f}", flush=True)
        if run_base:
            ab = {k: float(np.mean([d[k] for d in ms_b])) for k in ms_b[0]}
            base_means.append(ab)
            print(f"{'':26s} BASE: mol={ab['molecular']:.4f} brd={ab['broad']:.4f} loc={ab['localization']:.4f} cnt={ab['contact']:.4f} len={ab['local_len']:.4f}", flush=True)

    ceil_p = dict(molecular=0.032, broad=0.011, localization=0.0142, contact=0.137, local_len=0.0108)
    ceil_r = dict(molecular=0.056, broad=0.0131, localization=0.01625, contact=0.153, local_len=0.0127)
    keys = ["molecular", "broad", "localization", "contact", "local_len"]
    runs = [("MLE ", mle_means)] + ([("BASE", base_means)] if run_base else [])
    for label, arr in runs:
        pooled = {k: float(np.mean([d[k] for d in arr])) for k in keys}
        rmax = {k: float(np.max([d[k] for d in arr])) for k in keys}
        print("=" * 92)
        print(f"{label} POOLED:   " + " ".join(f"{k[:3]}={pooled[k]:.4f}" for k in keys))
        print(f"{label} POOL HDR: " + " ".join(f"{k[:3]}={(1 - pooled[k]/ceil_p[k])*100:5.1f}%" for k in keys))
        print(f"{label} MAX-REG:  " + " ".join(f"{k[:3]}={rmax[k]:.4f}" for k in keys))
        print(f"{label} REG  HDR: " + " ".join(f"{k[:3]}={(1 - rmax[k]/ceil_r[k])*100:5.1f}%" for k in keys))
    print(f"Elapsed: {time.time() - t0:.1f}s")
