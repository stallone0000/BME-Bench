"""Blind calibration of 12 adversarial tissue regimes strictly from CONTRACT.md."""
import time
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import cho_factor, cho_solve


# ---------- Tissue Geometry Generators (all strictly in [-1, 1]^2) ----------

def _fit_box(pts, rng, scale_lo=0.72, scale_hi=0.90):
    pts = pts - pts.mean(0, keepdims=True)
    m = np.abs(pts).max()
    if m > 0:
        pts = pts / m
    # Random orientation (rotation)
    theta = rng.uniform(0, 2 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    R = np.array([[c, -s], [s, c]])
    pts = pts @ R.T
    # Fit cleanly inside [-s, s]^2 with margin so anchors & queries stay inside [-1, 1]^2
    m = np.abs(pts).max()
    target = rng.uniform(scale_lo, scale_hi)
    pts = pts * (target / max(m, 1e-9))
    # Small random translation staying inside [-0.96, 0.96]^2
    lo = -0.95 - pts.min(0)
    hi = 0.95 - pts.max(0)
    shift = rng.uniform(np.minimum(lo, hi), np.maximum(lo, hi))
    pts = pts + shift
    return np.clip(pts, -0.98, 0.98)


def _deform_smooth(pts, rng, strength=0.12):
    a1, a2 = rng.uniform(-strength, strength, 2)
    f1, f2 = rng.uniform(1.2, 2.4, 2)
    p1, p2 = rng.uniform(0, 2 * np.pi, 2)
    x, y = pts[:, 0].copy(), pts[:, 1].copy()
    nx = x + a1 * np.sin(f1 * y + p1)
    ny = y + a2 * np.sin(f2 * x + p2)
    return np.column_stack([nx, ny])


def sample_layout(kind_name, n, rng):
    if kind_name == "dense_disk":
        # Non-uniform radial density disk + smooth warp
        u = rng.uniform(0, 1, n)
        r = u ** 0.62
        ang = rng.uniform(0, 2 * np.pi, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.14)
        return _fit_box(pts, rng, 0.78, 0.90)

    elif kind_name == "cortical_fold":
        # Curved folded tissue ribbon (gyrus-like)
        t = rng.uniform(-1.0, 1.0, n)
        depth = rng.beta(1.5, 2.2, n) * 2 - 1  # variable laminar density
        x = t
        y = 0.45 * np.sin(2.4 * t) + 0.34 * depth
        pts = np.column_stack([x, y])
        pts = _deform_smooth(pts, rng, 0.08)
        return _fit_box(pts, rng, 0.80, 0.92)

    elif kind_name == "annulus_lumen":
        # Tissue with central vascular/ductal void
        r = np.sqrt(rng.uniform(0.36**2, 1.0, n))
        ang = rng.uniform(0, 2 * np.pi, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.12)
        return _fit_box(pts, rng, 0.80, 0.92)

    elif kind_name == "bilateral_lobes":
        # Two dense lobes connected by an isthmus
        n1 = int(0.45 * n)
        n2 = int(0.45 * n)
        n3 = n - n1 - n2
        p1 = rng.normal([-0.55, 0.0], [0.24, 0.36], (n1, 2))
        p2 = rng.normal([0.55, 0.0], [0.24, 0.36], (n2, 2))
        p3 = np.column_stack([rng.uniform(-0.4, 0.4, n3), rng.normal(0.0, 0.14, n3)])
        pts = np.vstack([p1, p2, p3])
        pts = _deform_smooth(pts, rng, 0.10)
        return _fit_box(pts, rng, 0.78, 0.90)

    elif kind_name == "follicles":
        # Lymphoid germinal-center clusters + sparse stroma
        centers = np.array([[-0.5, -0.45], [0.45, -0.35], [-0.2, 0.5], [0.5, 0.45]])
        n_stroma = int(0.28 * n)
        n_clust = n - n_stroma
        cid = rng.integers(0, len(centers), n_clust)
        pc = centers[cid] + rng.normal(0, 0.18, (n_clust, 2))
        ps = rng.uniform(-0.9, 0.9, (n_stroma, 2))
        pts = np.vstack([pc, ps])
        pts = _deform_smooth(pts, rng, 0.08)
        return _fit_box(pts, rng, 0.78, 0.90)

    elif kind_name == "horseshoe":
        # C-shaped tissue section
        ang = rng.uniform(-0.78 * np.pi, 0.78 * np.pi, n)
        r = rng.uniform(0.48, 0.98, n)
        pts = np.column_stack([r * np.cos(ang), r * np.sin(ang)])
        pts = _deform_smooth(pts, rng, 0.09)
        return _fit_box(pts, rng, 0.80, 0.92)

    elif kind_name == "gradient_sheet":
        # Smooth density gradient across deformed rectangle
        x = rng.beta(1.3, 2.4, n) * 2 - 1
        y = rng.uniform(-0.75, 0.75, n)
        pts = np.column_stack([x, y])
        pts = _deform_smooth(pts, rng, 0.16)
        return _fit_box(pts, rng, 0.78, 0.90)

    else:
        raise ValueError(kind_name)


def select_anchors(pts, m, mode, rng):
    n = len(pts)
    if mode == "uniform":
        w = np.ones(n)
    elif mode == "unilateral":
        # Strong tag retention gradient along a random direction
        ang = rng.uniform(0, 2 * np.pi)
        proj = pts[:, 0] * np.cos(ang) + pts[:, 1] * np.sin(ang)
        proj = (proj - proj.min()) / max(proj.max() - proj.min(), 1e-9)
        w = np.exp(3.2 * (proj - 0.5))
    elif mode == "central_hole":
        # Barcode dropout in the center
        center = pts.mean(0)
        d = np.linalg.norm(pts - center, axis=1)
        med = np.median(d)
        w = np.where(d < 0.75 * med, 0.04, 1.0)
    elif mode == "interior_only":
        # Peripheral barcode loss
        center = pts.mean(0)
        d = np.linalg.norm(pts - center, axis=1)
        q65 = np.quantile(d, 0.65)
        w = np.where(d > q65, 0.06, 1.0)
    elif mode == "striped_loss":
        # Periodic barcode dropout bands
        ang = rng.uniform(0, np.pi)
        proj = pts[:, 0] * np.cos(ang) + pts[:, 1] * np.sin(ang)
        band = np.sin(4.5 * proj)
        w = np.where(band < -0.25, 0.05, 1.0)
    elif mode == "patchy":
        # Two spatial tag-loss lesions
        c1 = pts[rng.integers(0, n)]
        c2 = pts[rng.integers(0, n)]
        d1 = np.linalg.norm(pts - c1, axis=1)
        d2 = np.linalg.norm(pts - c2, axis=1)
        w = np.where((d1 < 0.38) | (d2 < 0.38), 0.04, 1.0)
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


def make_warp(cond, rng):
    # Random orthogonal U, V and singular values [sqrt(cond), 1/sqrt(cond)] * scale
    t1, t2 = rng.uniform(0, 2 * np.pi, 2)
    U = np.array([[np.cos(t1), -np.sin(t1)], [np.sin(t1), np.cos(t1)]])
    V = np.array([[np.cos(t2), -np.sin(t2)], [np.sin(t2), np.cos(t2)]])
    if rng.random() < 0.5:
        V[:, 1] *= -1
    s = np.sqrt(cond)
    S = np.diag([s, 1.0 / s])
    return (U @ S @ V.T).astype(np.float64)


def generate_section(cfg, rng):
    m = int(cfg["m"])
    q = int(cfg["q"])
    g = int(cfg["g"])
    n = m + q

    pts_all = sample_layout(cfg["layout"], n, rng)
    idx_a, idx_q = select_anchors(pts_all, m, cfg["retention"], rng)
    r_anchor = pts_all[idx_a].astype(np.float64)
    r_query = pts_all[idx_q].astype(np.float64)
    r_all = np.vstack([r_anchor, r_query])

    # Cell classes (kind) and processing lanes (lane)
    # Non-sequential arbitrary integer IDs so magnitude has no meaning
    n_kinds = cfg["n_kinds"]
    n_lanes = cfg["n_lanes"]
    kind_pool = rng.choice(np.arange(10, 95), size=n_kinds, replace=False)
    lane_pool = rng.choice(np.arange(100, 195), size=n_lanes, replace=False)

    if cfg.get("absent_anchor_labels", False):
        # At least 1-2 kinds and 1 lane are absent from anchors, present only in queries
        kind_a = rng.choice(kind_pool[:-2], size=m)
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
    warp = make_warp(cfg["warp_cond"], rng)

    noise_lo, noise_hi = cfg["noise_range"]
    noise = np.exp(rng.uniform(np.log(noise_lo), np.log(noise_hi), n)).astype(np.float64)

    # Exact forward covariance for molecular residuals x
    u = r_all @ warp
    diff = u[:, None, :] - u[None, :, :]
    h2 = np.sum(diff * diff, axis=-1)
    Sigma = (
        (amp[0] ** 2) * np.exp(-h2 / (2.0 * scales[0] ** 2))
        + (amp[1] ** 2) * np.exp(-h2 / (2.0 * scales[1] ** 2))
        + (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(noise ** 2)
    )
    L = np.linalg.cholesky(Sigma)
    x = (L @ rng.standard_normal((n, g))).astype(np.float64)

    # Captures (broad and narrow) on query pairs only, unwarped Euclidean
    dq = r_query[:, None, :] - r_query[None, :, :]
    d2q = np.sum(dq * dq, axis=-1)

    captures = []
    for cap_cfg in (cfg["broad"], cfg["narrow"]):
        eff_lo, eff_hi = cap_cfg["eff_range"]
        eff = np.exp(rng.uniform(np.log(eff_lo), np.log(eff_hi), q)).astype(np.float64)
        # Normalize geometric mean to 1 so rate is directly interpretable
        eff = eff / np.exp(np.mean(np.log(eff)))
        radius = float(cap_cfg["radius"])
        rate = float(cap_cfg["rate"])
        ambient = float(cap_cfg["ambient"])
        lam = ambient + rate * np.outer(eff, eff) * np.exp(-d2q / (2.0 * radius ** 2))
        iu, ju = np.triu_indices(q, k=1)
        counts_upper = rng.poisson(lam[iu, ju]).astype(np.int64)
        C = np.zeros((q, q), dtype=np.int64)
        C[iu, ju] = counts_upper
        C[ju, iu] = counts_upper
        captures.append(dict(
            count=C,
            efficiency=eff,
            ambient=np.array(ambient, dtype=np.float64),
            rate=np.array(rate, dtype=np.float64),
            radius=np.array(radius, dtype=np.float64),
        ))

    section = dict(
        anchor=r_anchor,
        x=x,
        kind=kind,
        lane=lane,
        noise=noise,
        amp=amp,
        scales=scales,
        warp=warp,
        seed=np.array(int(rng.integers(1, 10**8)), dtype=np.int64),
    )
    return section, captures[0], captures[1], r_query


# ---------- Scoring (exact CONTRACT.md definitions) ----------

def top8_neighbors(Y):
    diff = Y[:, None, :] - Y[None, :, :]
    D = np.sum(diff * diff, axis=-1)
    np.fill_diagonal(D, np.inf)
    # Stable sort breaks ties by smaller query index
    idx = np.argsort(D, axis=1, kind="mergesort")[:, :8]
    return D, idx


def score_section(R, P8, P5, F):
    mol = float(np.mean(np.linalg.norm(P8 - R, axis=1)))

    def sq_dist(Y):
        d = Y[:, None, :] - Y[None, :, :]
        return np.sum(d * d, axis=-1)

    DR = sq_dist(R)
    DP5 = sq_dist(P5)
    broad_geom = float(np.mean(np.abs(DP5 - DR)))

    loc = float(np.mean(np.linalg.norm(F - R, axis=1)))

    _, BR = top8_neighbors(R)
    DF, BF = top8_neighbors(F)
    Q = len(R)
    inter = 0
    for i in range(Q):
        inter += len(set(BF[i].tolist()) & set(BR[i].tolist()))
    contact_loss = 1.0 - inter / (8.0 * Q)

    rows = np.repeat(np.arange(Q), 8)
    cols = BR.ravel()
    local_len = float(np.mean(np.abs(np.sqrt(DF[rows, cols]) - np.sqrt(DR[rows, cols]))))
    return dict(molecular=mol, broad=broad_geom, localization=loc,
                contact=contact_loss, local_len=local_len)


# ---------- Independent Exact-MLE Solver Prototype (Blind!) ----------

def build_mol_static(sec):
    M = len(sec["anchor"])
    N, G = sec["x"].shape
    Q = N - M
    S = (sec["x"] @ sec["x"].T) / G
    kind = sec["kind"]
    lane = sec["lane"]
    amp = sec["amp"]
    C_nuis = (
        (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(sec["noise"] ** 2)
    )
    return dict(M=M, Q=Q, N=N, G=G, S=S, C_nuis=C_nuis,
                anchor=sec["anchor"], amp=amp, scales=sec["scales"], warp=sec["warp"])


def init_molecular_positions(st):
    """Initialize query positions by inverting deconfounded covariance + anchor GP/MDS."""
    M, Q, N = st["M"], st["Q"], st["N"]
    S = st["S"]
    amp, scales, warp = st["amp"], st["scales"], st["warp"]
    # Estimate spatial covariance by subtracting nuisance diagonal/block?
    # Better: GLS/empirical Bayes projection for kind & lane random effects!
    # Wait: S is noisy; use anchor-to-query covariance AFTER deconfounding kind/lane via exact BLUP or block-mean removal!
    # Actually: let's compute exact posterior mean of spatial component from X given kind, lane, noise!
    # Even simpler for init: subtract C_nuis from S -> noisy K_hat!
    K_hat = S - st["C_nuis"]
    k0 = amp[0] ** 2 + amp[1] ** 2
    # Invert k(h2) = a0^2 exp(-h2/(2 s0^2)) + a1^2 exp(-h2/(2 s1^2)) on a grid
    h2_grid = np.linspace(0.0, 18.0, 3601)
    k_grid = (amp[0] ** 2) * np.exp(-h2_grid / (2 * scales[0] ** 2)) + (amp[1] ** 2) * np.exp(-h2_grid / (2 * scales[1] ** 2))
    # k_grid is strictly decreasing
    k_rev = k_grid[::-1]
    h2_rev = h2_grid[::-1]

    K_clip = np.clip(K_hat, k_rev[0] + 1e-9, k_rev[-1])
    H2 = np.interp(K_clip, k_rev, h2_rev)
    np.fill_diagonal(H2, 0.0)
    # Classical MDS on H2 -> 2D warped coordinates, then Procrustes to anchor @ warp
    H2 = 0.5 * (H2 + H2.T)
    row_m = H2.mean(axis=1, keepdims=True)
    col_m = H2.mean(axis=0, keepdims=True)
    B = -0.5 * (H2 - row_m - col_m + H2.mean())
    eigvals, eigvecs = np.linalg.eigh(B)
    idx = np.argsort(eigvals)[::-1][:2]
    vals = np.maximum(eigvals[idx], 1e-6)
    U_mds = eigvecs[:, idx] * np.sqrt(vals)[None, :]

    # Align U_mds[:M] to U_anchor = anchor @ warp via Procrustes (with reflection allowed)
    U_a_true = st["anchor"] @ warp
    U_a_mds = U_mds[:M]
    mu_t = U_a_true.mean(0)
    mu_m = U_a_mds.mean(0)
    Xt = U_a_true - mu_t
    Xm = U_a_mds - mu_m
    U_svd, _, Vt_svd = np.linalg.svd(Xm.T @ Xt)
    R_orth = U_svd @ Vt_svd
    scale = np.sum((Xm @ R_orth) * Xt) / max(np.sum(Xm * Xm), 1e-9)
    U_aligned = (U_mds - mu_m) @ R_orth * scale + mu_t
    R_init = U_aligned[M:] @ np.linalg.inv(warp)
    return np.clip(R_init, -0.99, 0.99)


def joint_nll_and_grad(rq_flat, st, caps):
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

    c_fac = cho_factor(Sigma, lower=True, check_finite=False)
    logdet = 2.0 * np.sum(np.log(np.diag(c_fac[0])))
    SiS = cho_solve(c_fac, st["S"], check_finite=False)
    tr_term = np.trace(SiS)
    nll = 0.5 * G * (logdet + tr_term)

    # Sigma^{-1} - Sigma^{-1} S Sigma^{-1}
    S_inv = cho_solve(c_fac, np.eye(N), check_finite=False)
    Gamma = 0.5 * G * (S_inv - SiS @ S_inv)
    H = e0 / (2.0 * s02) + e1 / (2.0 * s12)
    W_mol = -4.0 * Gamma[M:, :] * H[M:, :]
    # grad wrt u_q: sum_j W_mol[i, j] * (u_q[i] - u_all[j])
    g_u = W_mol.sum(axis=1, keepdims=True) * u[M:] - W_mol @ u
    grad_rq = g_u @ warp.T

    # Add Poisson capture terms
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
            # Exclude diagonal
            np.fill_diagonal(lam, 1.0)
            np.fill_diagonal(sig, 0.0)
            # NLL = 0.5 * sum_{i != j} (lam - C * log(lam))
            term = lam - C * np.log(lam)
            np.fill_diagonal(term, 0.0)
            nll += 0.5 * np.sum(term)

            coeff = -(1.0 - C / lam) * sig / rad2
            np.fill_diagonal(coeff, 0.0)
            grad_rq += coeff.sum(axis=1, keepdims=True) * rq - coeff @ rq

    return float(nll), grad_rq.ravel()


def solve_mle(sec, broad, narrow):
    st = build_mol_static(sec)
    Q = st["Q"]
    bounds = [(-1.0, 1.0)] * (2 * Q)

    r0 = init_molecular_positions(st)
    res8 = minimize(joint_nll_and_grad, r0.ravel(), args=(st, []),
                    method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"maxiter": 120, "ftol": 1e-10, "gtol": 1e-6})
    P8 = res8.x.reshape(Q, 2)

    res5 = minimize(joint_nll_and_grad, P8.ravel(), args=(st, [broad]),
                    method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"maxiter": 120, "ftol": 1e-10, "gtol": 1e-6})
    P5 = res5.x.reshape(Q, 2)

    res1 = minimize(joint_nll_and_grad, P5.ravel(), args=(st, [broad, narrow]),
                    method="L-BFGS-B", jac=True, bounds=bounds,
                    options={"maxiter": 150, "ftol": 1e-10, "gtol": 1e-6})
    F = res1.x.reshape(Q, 2)
    return P8, P5, F


# ---------- Candidate 12 Regimes ----------

def get_regimes():
    # Base tuned parameters; let's inspect and calibrate!
    return [
        dict(name="R01_cortical_aniso", layout="cortical_fold", retention="uniform",
             m=64, q=140, g=112, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.0, 0.85, 1.2, 0.9], scales=[0.48, 0.14], warp_cond=2.4,
             noise_range=(0.24, 0.34),
             broad=dict(radius=0.52, rate=14.0, ambient=0.06, eff_range=(0.65, 1.55)),
             narrow=dict(radius=0.17, rate=22.0, ambient=0.03, eff_range=(0.65, 1.55))),

        dict(name="R02_central_dropout", layout="dense_disk", retention="central_hole",
             m=56, q=160, g=120, n_kinds=6, n_lanes=3, absent_anchor_labels=True,
             amp=[1.1, 0.80, 1.5, 1.0], scales=[0.55, 0.15], warp_cond=1.7,
             noise_range=(0.24, 0.34),
             broad=dict(radius=0.55, rate=15.0, ambient=0.08, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.17, rate=22.0, ambient=0.04, eff_range=(0.60, 1.65))),

        dict(name="R03_unilateral_loss", layout="gradient_sheet", retention="unilateral",
             m=48, q=150, g=128, n_kinds=5, n_lanes=4, absent_anchor_labels=True,
             amp=[1.15, 0.85, 1.4, 1.2], scales=[0.60, 0.16], warp_cond=1.9,
             noise_range=(0.22, 0.32),
             broad=dict(radius=0.58, rate=16.0, ambient=0.07, eff_range=(0.65, 1.55)),
             narrow=dict(radius=0.18, rate=24.0, ambient=0.03, eff_range=(0.65, 1.55))),

        dict(name="R04_sparse_anchors", layout="bilateral_lobes", retention="uniform",
             m=28, q=160, g=128, n_kinds=4, n_lanes=3, absent_anchor_labels=True,
             amp=[1.1, 0.85, 1.3, 1.1], scales=[0.55, 0.15], warp_cond=1.8,
             noise_range=(0.22, 0.32),
             broad=dict(radius=0.55, rate=15.0, ambient=0.06, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.17, rate=22.0, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R05_heavy_confounders", layout="follicles", retention="patchy",
             m=72, q=150, g=112, n_kinds=8, n_lanes=5, absent_anchor_labels=True,
             amp=[1.0, 0.85, 2.4, 2.0], scales=[0.48, 0.14], warp_cond=2.0,
             noise_range=(0.24, 0.36),
             broad=dict(radius=0.52, rate=15.0, ambient=0.10, eff_range=(0.55, 1.80)),
             narrow=dict(radius=0.16, rate=24.0, ambient=0.05, eff_range=(0.55, 1.80))),

        dict(name="R06_annulus_lumen", layout="annulus_lumen", retention="striped_loss",
             m=64, q=160, g=112, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.05, 0.85, 1.3, 0.9], scales=[0.52, 0.14], warp_cond=2.1,
             noise_range=(0.24, 0.35),
             broad=dict(radius=0.56, rate=15.0, ambient=0.08, eff_range=(0.65, 1.55)),
             narrow=dict(radius=0.17, rate=22.0, ambient=0.04, eff_range=(0.65, 1.55))),

        dict(name="R07_extreme_efficiency", layout="dense_disk", retention="uniform",
             m=64, q=150, g=112, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
             amp=[1.0, 0.85, 1.2, 1.0], scales=[0.50, 0.14], warp_cond=1.8,
             noise_range=(0.24, 0.34),
             broad=dict(radius=0.54, rate=18.0, ambient=0.12, eff_range=(0.35, 2.60)),
             narrow=dict(radius=0.17, rate=28.0, ambient=0.06, eff_range=(0.35, 2.60))),

        dict(name="R08_high_ambient", layout="horseshoe", retention="patchy",
             m=64, q=150, g=120, n_kinds=6, n_lanes=3, absent_anchor_labels=True,
             amp=[1.05, 0.85, 1.4, 1.0], scales=[0.52, 0.15], warp_cond=1.9,
             noise_range=(0.24, 0.34),
             broad=dict(radius=0.54, rate=20.0, ambient=0.65, eff_range=(0.65, 1.55)),
             narrow=dict(radius=0.17, rate=30.0, ambient=0.35, eff_range=(0.65, 1.55))),

        dict(name="R09_low_gene_panel", layout="cortical_fold", retention="interior_only",
             m=80, q=130, g=56, n_kinds=4, n_lanes=2, absent_anchor_labels=False,
             amp=[1.1, 0.90, 1.2, 0.9], scales=[0.52, 0.14], warp_cond=1.8,
             noise_range=(0.20, 0.28),
             broad=dict(radius=0.54, rate=16.0, ambient=0.07, eff_range=(0.65, 1.55)),
             narrow=dict(radius=0.17, rate=24.0, ambient=0.03, eff_range=(0.65, 1.55))),

        dict(name="R10_heteroscedastic_noise", layout="bilateral_lobes", retention="striped_loss",
             m=64, q=150, g=120, n_kinds=5, n_lanes=4, absent_anchor_labels=True,
             amp=[1.05, 0.90, 1.4, 1.2], scales=[0.52, 0.14], warp_cond=2.0,
             noise_range=(0.14, 0.65),
             broad=dict(radius=0.55, rate=16.0, ambient=0.08, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.17, rate=24.0, ambient=0.04, eff_range=(0.60, 1.65))),

        dict(name="R11_large_section", layout="follicles", retention="uniform",
             m=96, q=220, g=112, n_kinds=6, n_lanes=4, absent_anchor_labels=True,
             amp=[1.0, 0.85, 1.5, 1.2], scales=[0.50, 0.14], warp_cond=2.0,
             noise_range=(0.26, 0.38),
             broad=dict(radius=0.52, rate=12.0, ambient=0.07, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.15, rate=18.0, ambient=0.03, eff_range=(0.60, 1.65))),

        dict(name="R12_strong_warp_narrow_gap", layout="horseshoe", retention="interior_only",
             m=64, q=140, g=128, n_kinds=5, n_lanes=3, absent_anchor_labels=True,
             amp=[1.0, 0.85, 1.3, 1.1], scales=[0.54, 0.14], warp_cond=3.0,
             noise_range=(0.22, 0.32),
             broad=dict(radius=0.56, rate=16.0, ambient=0.08, eff_range=(0.60, 1.65)),
             narrow=dict(radius=0.16, rate=24.0, ambient=0.04, eff_range=(0.60, 1.65))),
    ]


if __name__ == "__main__":
    # First check gradient accuracy via finite difference on one small section
    rng = np.random.default_rng(1234)
    sec, br, nr, rq = generate_section(get_regimes()[0], rng)
    st = build_mol_static(sec)
    x0 = rq.ravel() + rng.normal(0, 0.05, rq.size)
    f0, g0 = joint_nll_and_grad(x0, st, [br, nr])
    eps = 1e-6
    max_err = 0.0
    for idx in range(0, min(12, len(x0))):
        xp = x0.copy(); xp[idx] += eps
        xm = x0.copy(); xm[idx] -= eps
        fp, _ = joint_nll_and_grad(xp, st, [br, nr])
        fm, _ = joint_nll_and_grad(xm, st, [br, nr])
        fd = (fp - fm) / (2 * eps)
        max_err = max(max_err, abs(fd - g0[idx]) / max(1.0, abs(fd)))
    print(f"Gradient finite-diff max rel error: {max_err:.3e}")

    # Test 2 sections per regime to inspect ballpark metrics quickly
    t0 = time.time()
    all_means = []
    for r_i, cfg in enumerate(get_regimes()):
        rrng = np.random.default_rng(10000 + r_i * 100)
        ms = []
        for s_i in range(2):
            sec, br, nr, rq = generate_section(cfg, rrng)
            P8, P5, F = solve_mle(sec, br, nr)
            ms.append(score_section(rq, P8, P5, F))
        avg = {k: np.mean([d[k] for d in ms]) for k in ms[0]}
        all_means.append(avg)
        print(f"{cfg['name']:28s} mol={avg['molecular']:.4f} brd={avg['broad']:.4f} "
              f"loc={avg['localization']:.4f} cnt={avg['contact']:.4f} len={avg['local_len']:.4f}")
    pooled = {k: np.mean([d[k] for d in all_means]) for k in all_means[0]}
    print("-" * 85)
    print(f"{'POOLED':28s} mol={pooled['molecular']:.4f} brd={pooled['broad']:.4f} "
          f"loc={pooled['localization']:.4f} cnt={pooled['contact']:.4f} len={pooled['local_len']:.4f}")
    print(f"{'CEILINGS (pooled)':28s} mol=0.0320 brd=0.0110 loc=0.0142 cnt=0.1370 len=0.0108")
    print(f"Elapsed: {time.time() - t0:.1f}s")
