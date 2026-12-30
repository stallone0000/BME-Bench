"""Deterministic procedural generator for hidden tissue reconstruction regimes."""
import numpy as np


def make_readonly(obj):
    if isinstance(obj, np.ndarray):
        obj.setflags(write=False)
    elif isinstance(obj, dict):
        for v in obj.values():
            make_readonly(v)
    elif isinstance(obj, (list, tuple)):
        for v in obj:
            make_readonly(v)
    return obj


def _fit_box(pts, rng, half_lo=0.45, half_hi=0.52, offset_max=0.36):
    pts = pts - pts.mean(0, keepdims=True)
    m = np.abs(pts).max()
    if m > 0.0:
        pts = pts / m
    theta = rng.uniform(0.0, 2.0 * np.pi)
    c, s = np.cos(theta), np.sin(theta)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    pts = pts @ rot.T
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
    return np.column_stack([
        x + a1 * np.sin(f1 * y + p1),
        y + a2 * np.sin(f2 * x + p2),
    ])


def sample_layout(kind_name, n, rng, half_lo=0.45, half_hi=0.52, offset_max=0.36):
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
        raise ValueError(f"Unknown layout: {kind_name}")
    return _fit_box(pts, rng, half_lo=half_lo, half_hi=half_hi, offset_max=offset_max)


def select_anchors(pts, m, mode, rng):
    n = len(pts)
    if mode == "uniform":
        w = np.ones(n, dtype=np.float64)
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
        raise ValueError(f"Unknown retention mode: {mode}")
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
    u = np.array([[np.cos(t1), -np.sin(t1)], [np.sin(t1), np.cos(t1)]], dtype=np.float64)
    v = np.array([[np.cos(t2), -np.sin(t2)], [np.sin(t2), np.cos(t2)]], dtype=np.float64)
    if force_reflect or rng.random() < 0.5:
        v[:, 1] *= -1.0
    s = np.sqrt(cond)
    return (u @ np.diag([s, 1.0 / s]) @ v.T).astype(np.float64)


def sample_capture(r_query, cap_cfg, rng):
    q = len(r_query)
    dq = r_query[:, None, :] - r_query[None, :, :]
    d2q = np.sum(dq * dq, axis=-1)
    e_lo, e_hi = cap_cfg["eff_range"]
    eff = np.exp(rng.uniform(np.log(e_lo), np.log(e_hi), q)).astype(np.float64)
    eff = eff / np.exp(np.mean(np.log(eff)))
    rad = float(cap_cfg["radius"])
    rate = float(cap_cfg["rate"])
    amb = float(cap_cfg["ambient"])
    lam = amb + rate * np.outer(eff, eff) * np.exp(-d2q / (2.0 * rad ** 2))
    iu, ju = np.triu_indices(q, k=1)
    cu = rng.poisson(lam[iu, ju]).astype(np.int64)
    counts = np.zeros((q, q), dtype=np.int64)
    counts[iu, ju] = cu
    counts[ju, iu] = cu
    return dict(
        count=counts,
        efficiency=eff,
        ambient=np.array(amb, dtype=np.float64),
        rate=np.array(rate, dtype=np.float64),
        radius=np.array(rad, dtype=np.float64),
    )


def generate_section(cfg, rng, readonly=True):
    m, q, g = int(cfg["m"]), int(cfg["q"]), int(cfg["g"])
    n = m + q
    pts_all = sample_layout(
        cfg["layout"], n, rng,
        half_lo=cfg.get("half_lo", 0.45),
        half_hi=cfg.get("half_hi", 0.52),
        offset_max=cfg.get("offset_max", 0.36),
    )
    if cfg.get("edge_stretch", False):
        # Push points very close to [-0.995, 0.995]^2 to test boundary stability
        pts_all = pts_all - pts_all.mean(0, keepdims=True)
        pts_all = pts_all / max(np.abs(pts_all).max(), 1e-9) * 0.992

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
    sigma = (
        (amp[0] ** 2) * np.exp(-h2 / (2.0 * scales[0] ** 2))
        + (amp[1] ** 2) * np.exp(-h2 / (2.0 * scales[1] ** 2))
        + (amp[2] ** 2) * (kind[:, None] == kind[None, :]).astype(np.float64)
        + (amp[3] ** 2) * (lane[:, None] == lane[None, :]).astype(np.float64)
        + np.diag(noise ** 2)
    )
    chol = np.linalg.cholesky(sigma)
    x = (chol @ rng.standard_normal((n, g))).astype(np.float64)

    broad = sample_capture(r_query, cfg["broad"], rng)
    narrow = sample_capture(r_query, cfg["narrow"], rng)

    section = dict(
        anchor=r_anchor,
        x=x,
        kind=kind,
        lane=lane,
        noise=noise,
        amp=amp,
        scales=scales,
        warp=warp,
        seed=np.array(int(rng.integers(1, 10 ** 8)), dtype=np.int64),
    )
    if readonly:
        make_readonly(section)
        make_readonly(broad)
        make_readonly(narrow)
    return section, broad, narrow, r_query


def get_scoring_regimes():
    """12 independent adversarial biomedical/statistical regimes inside CONTRACT.md."""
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


def get_probe_configs():
    """Fast structural/boundary/causal/symmetry probes covering CONTRACT.md envelope."""
    return dict(
        standard=dict(
            name="probe_standard", layout="dense_disk", retention="uniform",
            m=40, q=104, g=64, n_kinds=5, n_lanes=3, absent_anchor_labels=True,
            amp=[1.05, 0.62, 1.4, 1.1], scales=[0.35, 0.09], warp_cond=1.9,
            noise_range=(0.55, 0.75), half_lo=0.46, half_hi=0.52,
            broad=dict(radius=0.31, rate=8.0, ambient=0.06, eff_range=(0.60, 1.65)),
            narrow=dict(radius=0.09, rate=5.5, ambient=0.03, eff_range=(0.60, 1.65)),
        ),
        min_envelope=dict(
            name="probe_min_envelope", layout="bilateral_lobes", retention="uniform",
            m=24, q=100, g=48, n_kinds=4, n_lanes=2, absent_anchor_labels=True,
            amp=[1.05, 0.65, 1.3, 1.0], scales=[0.36, 0.095], warp_cond=1.8,
            noise_range=(0.50, 0.65), half_lo=0.46, half_hi=0.52,
            broad=dict(radius=0.31, rate=8.0, ambient=0.05, eff_range=(0.60, 1.65)),
            narrow=dict(radius=0.095, rate=6.0, ambient=0.025, eff_range=(0.60, 1.65)),
        ),
        max_envelope=dict(
            name="probe_max_envelope", layout="follicles", retention="patchy",
            m=128, q=256, g=160, n_kinds=7, n_lanes=4, absent_anchor_labels=True,
            amp=[1.05, 0.62, 1.5, 1.2], scales=[0.35, 0.09], warp_cond=2.1,
            noise_range=(0.65, 0.85), half_lo=0.48, half_hi=0.54,
            broad=dict(radius=0.31, rate=6.5, ambient=0.07, eff_range=(0.55, 1.80)),
            narrow=dict(radius=0.085, rate=5.0, ambient=0.03, eff_range=(0.55, 1.80)),
        ),
        edge_coords=dict(
            name="probe_edge_coords", layout="annulus_lumen", retention="uniform",
            m=40, q=104, g=64, n_kinds=5, n_lanes=3, absent_anchor_labels=False,
            amp=[1.10, 0.65, 1.3, 1.0], scales=[0.45, 0.12], warp_cond=1.6,
            noise_range=(0.50, 0.65), edge_stretch=True,
            broad=dict(radius=0.42, rate=9.0, ambient=0.06, eff_range=(0.65, 1.55)),
            narrow=dict(radius=0.14, rate=7.0, ambient=0.03, eff_range=(0.65, 1.55)),
        ),
    )
