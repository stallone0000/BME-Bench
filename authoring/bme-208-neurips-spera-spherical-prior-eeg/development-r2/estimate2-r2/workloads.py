"""Independent deterministic hidden workload generator for a single recording, advancing only on request."""
from __future__ import annotations

import math
import numpy as np
import torch

from ref_eeg.config import EEGModelConfig
from ref_eeg.spatial import PairwiseLegendreBias


MASTER_SEED = 135593271

CEILINGS = {
    "mobile":   {"voltage": 0.515, "latent": 0.337, "relation": 0.191, "power": 0.882, "clock": 0.429, "contact": 0.704},
    "frontal":  {"voltage": 0.649, "latent": 0.415, "relation": 0.201, "power": 1.003, "clock": 0.497, "contact": 0.763},
    "sparse":   {"voltage": 0.559, "latent": 0.371, "relation": 0.222, "power": 0.929, "clock": 0.456, "contact": 0.628},
    "traction": {"voltage": 0.529, "latent": 0.343, "relation": 0.192, "power": 0.900, "clock": 0.392, "contact": 0.737},
    "pooled":   {"voltage": 0.539, "latent": 0.354, "relation": 0.195, "power": 0.898, "clock": 0.440, "contact": 0.691},
}

POPULATION_COUNTS = dict.fromkeys(("mobile", "frontal", "sparse", "traction"), 48)

REGIME_CFGS = {
    "mobile": dict(
        C=(12, 18), K=(4, 5), M=(5, 5), g=(7, 7),
        f_lo=2.0, f_hi=28.0, dec_n=(0.90, 0.965),
        amp_n=(0.30, 0.44), amp_e=(0.45, 0.78),
        cap_deg=15.0, cap_jit=0.04, drive=0.45, drv_freq=(0.06, 0.22),
        alpha=(0.81, 0.92), eta=(0.80, 0.94), h=(0.68, 0.86), k=(0.66, 0.84),
        p=(0.42, 0.65), s=(0.44, 0.78), r=(0.60, 0.88),
        rewire=0.40, sigma=(0.052, 0.095), burst_mult=(4.2, 6.2),
        target_mode="mixed",
    ),
    "frontal": dict(
        C=(12, 18), K=(4, 5), M=(5, 5), g=(7, 7),
        f_lo=2.0, f_hi=28.0, dec_n=(0.90, 0.965),
        amp_n=(0.28, 0.42), amp_e=(0.98, 1.58),
        cap_deg=17.0, cap_jit=0.05, drive=0.52, drv_freq=(0.06, 0.22),
        alpha=(0.79, 0.91), eta=(0.80, 0.93), h=(0.62, 0.80), k=(0.60, 0.78),
        p=(0.46, 0.70), s=(0.54, 0.90), r=(0.60, 0.88),
        rewire=0.42, sigma=(0.072, 0.122), burst_mult=(4.2, 6.2),
        target_mode="frontal",
    ),
    "sparse": dict(
        C=(16, 24), K=(4, 5), M=(5, 5), g=(7, 7),
        f_lo=2.0, f_hi=28.0, dec_n=(0.90, 0.965),
        amp_n=(0.32, 0.46), amp_e=(0.42, 0.72),
        cap_deg=14.0, cap_jit=0.04, drive=0.40, drv_freq=(0.06, 0.22),
        alpha=(0.81, 0.92), eta=(0.80, 0.93), h=(0.70, 0.86), k=(0.64, 0.82),
        p=(0.36, 0.58), s=(0.48, 0.82), r=(0.60, 0.88),
        rewire=0.50, sigma=(0.050, 0.088), burst_mult=(4.9, 7.4),
        target_mode="sparse",
    ),
    "traction": dict(
        C=(12, 18), K=(4, 5), M=(5, 5), g=(7, 7),
        f_lo=2.0, f_hi=28.0, dec_n=(0.90, 0.965),
        amp_n=(0.30, 0.44), amp_e=(0.38, 0.65),
        cap_deg=20.0, cap_jit=0.06, drive=1.05, drv_freq=(0.08, 0.28),
        alpha=(0.79, 0.91), eta=(0.86, 0.96), h=(0.66, 0.84), k=(0.76, 0.90),
        p=(0.48, 0.72), s=(0.44, 0.78), r=(0.58, 0.86),
        rewire=0.42, sigma=(0.058, 0.102), burst_mult=(4.2, 6.2),
        target_mode="mixed",
    ),
}


@torch.no_grad()
def reference_lead_field(coeff: np.ndarray, U: np.ndarray, poles: np.ndarray) -> np.ndarray:
    """Reference F(U) per CONTRACT.md using clean ref_eeg PairwiseLegendreBias."""
    kernel = PairwiseLegendreBias(EEGModelConfig()).requires_grad_(False)
    kernel.coeff.copy_(torch.tensor(coeff, dtype=torch.float32))
    joint = np.concatenate([U, poles], axis=0)
    coords = torch.as_tensor(joint, dtype=torch.float32).unsqueeze(0)
    bias = kernel(coords)
    C = U.shape[0]
    block = bias[0, :C, C:].detach().cpu().numpy().astype(np.float64)
    block = block - block.mean(axis=0, keepdims=True)
    std = block.std(axis=0, keepdims=True)
    if np.any(std <= 1e-12):
        raise RuntimeError("Degenerate zero-std column in reference_lead_field")
    return block / std


def _sample_unit_sphere(rng: np.random.Generator, n: int, z_min: float = -0.2) -> np.ndarray:
    pts = []
    while len(pts) < n:
        v = rng.normal(size=(n * 2, 3))
        v /= np.linalg.norm(v, axis=1, keepdims=True)
        v = v[v[:, 2] >= z_min]
        for row in v:
            pts.append(row)
            if len(pts) == n:
                break
    return np.asarray(pts, dtype=np.float64)


def _rotation_matrix(rng: np.random.Generator, angle_rad: float) -> np.ndarray:
    axis = rng.normal(size=3)
    axis /= np.linalg.norm(axis)
    Kmat = np.array([
        [0.0, -axis[2], axis[1]],
        [axis[2], 0.0, -axis[0]],
        [-axis[1], axis[0], 0.0],
    ], dtype=np.float64)
    return np.eye(3) + math.sin(angle_rad) * Kmat + (1.0 - math.cos(angle_rad)) * (Kmat @ Kmat)


def _build_tree_leads(rng: np.random.Generator, C: int, M: int) -> np.ndarray:
    used = rng.choice(C, size=M + 1, replace=False)
    perm = rng.permutation(used)
    D = np.zeros((M, C), dtype=np.float64)
    for r in range(M):
        u = perm[r + 1]
        v = perm[int(rng.integers(0, r + 1))]
        if rng.random() < 0.5:
            D[r, u] = 1.0
            D[r, v] = -1.0
        else:
            D[r, u] = -1.0
            D[r, v] = 1.0
    return D


def _routes(rng, C, M):
    # The uninterrupted bank shares an electrode subtree across profiles.
    # Each fallback program selects a fresh set of distal inputs.
    primary = _build_tree_leads(rng, C, M)
    fixed = np.flatnonzero(primary[:M//2].any(0))
    available = np.setdiff1d(np.arange(C), fixed)
    trees = [primary]
    for _ in range(2):
        tree = primary.copy()
        pool = list(fixed)
        for row, u in enumerate(rng.choice(available, M-M//2, replace=False), M//2):
            v = rng.choice(pool)
            pool.append(u)
            tree[row] = 0
            tree[row, u], tree[row, v] = rng.permutation([1., -1.])
        trees.append(tree)
    return np.stack(trees)


def _make_lead_field_safe(rng: np.random.Generator, coeff: np.ndarray, U: np.ndarray, poles: np.ndarray) -> np.ndarray:
    return reference_lead_field(coeff, U, poles)


def _stream(rng: np.random.Generator, regime: str, overrides: dict | None = None) -> dict:
    """Yield metadata and then advance one gate at a time."""
    cfg = dict(REGIME_CFGS[regime])
    if overrides:
        cfg.update(overrides)

    L, B, P = 10, 40, 2
    T = B * L
    C = int(cfg["C_fixed"]) if "C_fixed" in cfg else int(rng.integers(cfg["C"][0], cfg["C"][1] + 1))
    K = int(cfg["K_fixed"]) if "K_fixed" in cfg else int(rng.integers(cfg["K"][0], cfg["K"][1] + 1))
    M = int(cfg["M_fixed"]) if "M_fixed" in cfg else int(rng.integers(cfg["M"][0], cfg["M"][1] + 1))
    M = min(M, C - 1)
    g = int(cfg["g_fixed"]) if "g_fixed" in cfg else int(rng.integers(cfg["g"][0], cfg["g"][1] + 1))
    N = K + 2

    xyz = _sample_unit_sphere(rng, C, z_min=-0.2)
    poles = _sample_unit_sphere(rng, K, z_min=-0.2)
    coeff = np.array([
        0.0,
        rng.uniform(0.7, 1.1),
        rng.uniform(0.35, 0.65),
        rng.uniform(0.15, 0.35),
        rng.uniform(0.05, 0.20),
        rng.uniform(-0.08, 0.12),
        rng.uniform(-0.08, 0.08),
        rng.uniform(-0.06, 0.06),
        rng.uniform(-0.05, 0.08),
    ], dtype=np.float64)
    G = _make_lead_field_safe(rng, coeff, xyz, poles)

    neural_freqs = np.sort(rng.uniform(cfg["f_lo"], cfg["f_hi"], size=K))
    ocular_freqs = rng.uniform(0.6, 3.5, size=2)
    freq = np.concatenate([neural_freqs, ocular_freqs]).astype(np.float64)
    decay = np.concatenate([
        rng.uniform(cfg["dec_n"][0], cfg["dec_n"][1], size=K),
        rng.uniform(0.93, 0.98, size=2),
    ]).astype(np.float64)

    target = np.zeros((C, P), dtype=bool)
    if cfg.get("min_target"):
        target[0, 0] = True
        target[min(1, C - 1), 1] = True
    elif cfg["target_mode"] == "frontal":
        order = np.argsort(-xyz[:, 1])
        target[order[:max(4, C // 2)], :] = True
    elif cfg["target_mode"] == "sparse":
        target[:, :] = rng.random((C, P)) < 0.65
    else:
        target[:, :] = rng.random((C, P)) < 0.75
    if int(target.sum()) < 2:
        target[0, 0] = True
        target[1, 1] = True

    base_oc = np.stack([
        np.exp(1.8 * xyz[:, 1]) * (0.6 + 0.4 * xyz[:, 2]),
        np.exp(1.4 * xyz[:, 1]) * xyz[:, 0],
    ], axis=1)
    base_oc -= base_oc.mean(axis=0, keepdims=True)
    base_oc /= (base_oc.std(axis=0, keepdims=True) + 1e-8)

    z = rng.normal(size=(N, 2))
    H = np.zeros(C, dtype=np.float64)
    w = None
    prev_e, prev_d = C, 0
    X = np.zeros((C, T), dtype=np.float64)
    true_d = np.zeros(B, dtype=np.int64)
    true_e = np.zeros(B, dtype=np.int64)

    cur_R = np.eye(3)
    trees = _routes(rng, C, M)
    base_amp_n = rng.uniform(cfg["amp_n"][0], cfg["amp_n"][1], size=K)
    base_amp_e = rng.uniform(cfg["amp_e"][0], cfg["amp_e"][1], size=2)
    t_local = np.linspace(0.0, 1.0, L)
    M1 = M // 2

    mains = float(rng.choice([50., 60.]))
    phase = 2 * math.pi * mains / 200
    quadrature = np.array([[math.cos(phase), -math.sin(phase)],
                           [math.sin(phase), math.cos(phase)]])
    line = rng.normal(size=2)
    coupling = rng.normal(size=(1, C)) + .025*rng.normal(size=(3, C))
    coupling -= coupling.mean(axis=1, keepdims=True)
    coupling *= rng.uniform(.3, .66) / coupling.std(axis=1, keepdims=True)
    route = int(rng.integers(3))
    rails = rng.uniform(2.25, 3.25, M)
    yield dict(regime=regime, C=C, K=K, M=M, g=g, X=X, G=G, true_d=true_d,
               true_e=true_e, xyz=xyz, target=target)
    for b in range(B):
        if b > 0:
            ang = math.radians(cfg["cap_deg"] * (0.25 if rng.random() < 0.65 else 1.0))
            cur_R = _rotation_matrix(rng, ang) @ cur_R
        cap = (xyz @ cur_R.T) + rng.normal(0.0, cfg["cap_jit"], size=(C, 3))
        cap /= np.linalg.norm(cap, axis=1, keepdims=True)
        F_cap = _make_lead_field_safe(rng, coeff, cap, poles)

        oc = base_oc + rng.normal(0.0, 0.12, size=(C, 2))
        oc -= oc.mean(axis=0, keepdims=True)
        oc /= (oc.std(axis=0, keepdims=True) + 1e-8)

        amp_n = base_amp_n * rng.uniform(0.85, 1.15, size=K)
        amp_e = base_amp_e * rng.uniform(0.75, 1.35, size=2)
        amp = np.concatenate([amp_n, amp_e])[None, :].astype(np.float64)

        sp_drv = rng.normal(0.0, cfg["drive"], size=(C, 2))
        sp_drv -= sp_drv.mean(axis=0, keepdims=True)
        phase0 = rng.uniform(0.0, 2.0 * math.pi, size=2)
        freq_drv = rng.uniform(cfg["drv_freq"][0], cfg["drv_freq"][1], size=2)
        prof = np.stack([
            np.cos(2.0 * math.pi * freq_drv[0] * t_local + phase0[0]),
            np.sin(2.0 * math.pi * freq_drv[1] * t_local + phase0[1]),
        ], axis=1)
        drive = sp_drv[:, None, :] * prof[None, :, :]

        alpha = rng.uniform(*cfg["alpha"])
        eta = rng.uniform(*cfg["eta"])
        h = rng.uniform(*cfg["h"])
        k = rng.uniform(*cfg["k"])
        dynamics = np.array([alpha, eta, h, k], dtype=np.float64)

        p_f = rng.uniform(*cfg["p"])
        s_f = 2.0*rng.uniform(*cfg["s"])
        r_f = rng.uniform(*cfg["r"])
        fault = np.array([p_f, s_f, r_f], dtype=np.float64)

        if b > 0 and rng.random() < cfg["rewire"]:
            trees = _routes(rng, C, M)
        changed = b > 0 and rng.random() < (.52 if prev_e != C else .18)
        if changed:
            route = (route + int(rng.integers(1, 3))) % 3
        hint = (route + rng.choice(3, p=[.60, .20, .20])) % 3
        D = trees[route]
        retentions = np.array([alpha, alpha**1.18, alpha**.84])
        alpha = retentions[route]
        used_sites = np.where(np.any(D != 0, axis=0))[0]

        sig_full = rng.uniform(cfg["sigma"][0], cfg["sigma"][1], size=M1)
        mult = rng.uniform(cfg["burst_mult"][0], cfg["burst_mult"][1], size=M - M1)
        sig_burst = rng.uniform(cfg["sigma"][0], cfg["sigma"][1], size=M - M1) * mult
        sigma = np.concatenate([sig_full, sig_burst])[None, :].astype(np.float64)

        if b == 0:
            w = rng.normal(size=2)
        else:
            w = eta * w + math.sqrt(1.0 - eta * eta) * rng.normal(size=2)

        if b == 0 or changed:
            retain = False
        else:
            can_retain = (prev_e == C) or (prev_e in used_sites)
            retain = can_retain and (rng.random() < h)

        if not retain:
            e = int(rng.choice(used_sites)) if rng.random() < p_f else C
            d = int(rng.integers(0, g + 1))
        else:
            e = prev_e
            d = prev_d if rng.random() < k else int(rng.integers(0, g + 1))
        prev_e, prev_d = e, d
        true_e[b], true_d[b] = e, d

        if e < C:
            idx_l = np.arange(L)
            cov_a = (s_f ** 2) * (r_f ** np.abs(idx_l[:, None] - idx_l[None, :]))
            a_vec = rng.multivariate_normal(np.zeros(L), cov_a)
        else:
            a_vec = np.zeros(L, dtype=np.float64)

        Z = np.zeros((M, L), dtype=np.float64)
        for i in range(L):
            t_abs = b * L + i
            if t_abs > 0:
                th = 2.0 * math.pi * freq / 200.0
                c_th, s_th = np.cos(th), np.sin(th)
                z0 = decay * (c_th * z[:, 0] - s_th * z[:, 1])
                z1 = decay * (s_th * z[:, 0] + c_th * z[:, 1])
                std_in = np.sqrt(1.0 - decay * decay)
                z[:, 0] = z0 + std_in * rng.normal(size=N)
                z[:, 1] = z1 + std_in * rng.normal(size=N)
            u = amp[0] * z[:, 0]
            uN, uE = u[:K], u[K:]
            X[:, t_abs] = G @ uN
            if t_abs:
                line = .995 * (quadrature @ line) + math.sqrt(1-.995**2)*rng.normal(size=2)
            V = F_cap @ uN + oc @ uE + drive[:, i, :] @ w + coupling[route]*line[0]
            if e < C:
                V[e] += a_vec[i]
            Z[:, i] = D @ (V - H) + sigma[0] * rng.normal(size=M)
            H = alpha * H + (1.0 - alpha) * V

        Z = np.clip(Z, -rails[:, None], rails[:, None])
        y = np.zeros((1, M, L), dtype=np.float64)
        y[0, :M1, :] = Z[:M1, :]
        y[0, M1:, :L - g] = Z[M1:, d:d + L - g]

        pkt = dict(
            index=np.array([b], dtype=np.int64),
            xyz=xyz.copy(),
            cap=cap.copy(),
            poles=poles.copy(),
            coeff=coeff.copy(),
            ocular=oc.copy(),
            freq=freq.copy(),
            decay=decay.copy(),
            amp=amp.copy(),
            drive=drive.copy(),
            dynamics=dynamics.copy(),
            leads=trees[:1].copy(), reserve=trees[1:].copy(),
            hint=np.array([hint], dtype=np.int64), rails=rails.copy(),
            mains=np.array([mains]), coupling=coupling.copy(),
            sigma=sigma.copy(),
            fault=fault.copy(),
            gap=np.array([g], dtype=np.int64),
            y=y.copy(),
            target=target.copy(),
        )
        yield pkt


def generate_recording(rng, regime, overrides=None):
    # Save the initial RNG state, so replay can regenerate a prefix lazily.
    import copy
    start = copy.deepcopy(rng)
    stream = _stream(rng, regime, overrides)
    meta = next(stream)
    # Boundary fixtures share an RNG. Reserve disjoint streams at the caller.
    meta['packets'] = stream
    meta['replay'] = lambda: generate_recording(copy.deepcopy(start), regime, overrides)
    return meta


def build_calibration_cases(seed: int = MASTER_SEED + 1) -> list[dict]:
    """Build 12 diverse lead_field calibration cases including pure degree-8."""
    rng = np.random.default_rng(seed)
    cases = []
    # Pure degree-8 cases (mandatory in CONTRACT.md)
    deg8 = np.array([0., 0., 0., 0., 0., 0., 0., 0., 1.], dtype=np.float64)
    for idx, (C, K) in enumerate([(10, 4), (16, 6), (24, 8)]):
        xyz = _sample_unit_sphere(rng, C, z_min=-0.3)
        poles = _sample_unit_sphere(rng, K, z_min=-0.3)
        cases.append(dict(name=f"pure_deg8_C{C}_K{K}", coeff=deg8.copy(), xyz=xyz, poles=poles))

    # Pure degree-1, degree-4, degree-7
    for deg in (1, 4, 7):
        cvec = np.zeros(9, dtype=np.float64)
        cvec[deg] = 1.0 if deg != 4 else -1.5
        xyz = _sample_unit_sphere(rng, 14, z_min=-0.2)
        poles = _sample_unit_sphere(rng, 5, z_min=-0.2)
        cases.append(dict(name=f"pure_deg{deg}", coeff=cvec, xyz=xyz, poles=poles))

    # Mixed realistic, alternating signs, non-unit norms, clustered cap
    for idx in range(4):
        C = int(rng.integers(10, 25))
        K = int(rng.integers(4, 9))
        xyz = _sample_unit_sphere(rng, C, z_min=-0.25)
        poles = _sample_unit_sphere(rng, K, z_min=-0.25)
        if idx == 1:
            # Non-unit scaling (tests unit-sphere normalization in PairwiseLegendreBias)
            xyz = xyz * rng.uniform(0.5, 3.0, size=(C, 1))
            poles = poles * rng.uniform(0.5, 3.0, size=(K, 1))
        coeff = rng.normal(0.0, 0.5, size=9).astype(np.float64)
        coeff[1] = abs(coeff[1]) + 0.4
        coeff[8] = rng.choice([-0.3, 0.3])
        cases.append(dict(name=f"mixed_{idx}_C{C}_K{K}", coeff=coeff, xyz=xyz, poles=poles))

    # Hemispheric-asymmetric & high-degree dominated
    for idx in range(2):
        xyz = _sample_unit_sphere(rng, 20, z_min=0.1)
        poles = _sample_unit_sphere(rng, 7, z_min=-0.4)
        coeff = np.array([0.2, 0.05, -0.1, 0.05, -0.2, 0.3, -0.4, 0.5, -0.8], dtype=np.float64)
        if idx == 1:
            coeff = -coeff
        cases.append(dict(name=f"high_deg_asym_{idx}", coeff=coeff, xyz=xyz, poles=poles))

    return cases


def build_boundary_recordings(seed: int = MASTER_SEED + 2) -> list[tuple[str, dict]]:
    """Boundary stress cases strictly within CONTRACT.md bounds."""
    rng = np.random.default_rng(seed)
    return [
        ("min_dims_C10_K4_M4_g1", generate_recording(np.random.default_rng(rng.integers(2**62)), "mobile", dict(C_fixed=10, K_fixed=4, M_fixed=4, g_fixed=1))),
        ("max_dims_C24_K8_M8_g9", generate_recording(np.random.default_rng(rng.integers(2**62)), "mobile", dict(C_fixed=24, K_fixed=8, M_fixed=8, g_fixed=9))),
        ("min_target_2tokens", generate_recording(np.random.default_rng(rng.integers(2**62)), "sparse", dict(C_fixed=16, K_fixed=4, M_fixed=5, g_fixed=3, min_target=True))),
        ("extreme_dynamics_hi", generate_recording(np.random.default_rng(rng.integers(2**62)), "traction", dict(alpha=(0.97, 0.99), eta=(0.97, 0.99), h=(0.94, 0.98), k=(0.94, 0.98)))),
        ("extreme_dynamics_lo", generate_recording(np.random.default_rng(rng.integers(2**62)), "frontal", dict(alpha=(0.04, 0.08), eta=(0.04, 0.08), h=(0.04, 0.08), k=(0.04, 0.08)))),
    ]
