"""Hidden adversarial physics generator and reference scorer for mobile scalp telemetry."""
from __future__ import annotations

import math
import numpy as np
import torch
import torch.nn.functional as F

from ref_eeg.config import EEGModelConfig
from ref_eeg.spatial import PairwiseLegendreBias
from ref_eeg.views import compute_logspec_view, encode_teacher_targets, instrument as ref_instrument


_REF_KERNEL_CACHE: dict[float, PairwiseLegendreBias] = {}


def compute_ref_field(
    xyz: np.ndarray,
    poles: np.ndarray,
    coeff: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Reference F(U) computed strictly via the immutable reference PairwiseLegendreBias."""
    key = float(scale)
    kernel = _REF_KERNEL_CACHE.get(key)
    if kernel is None:
        cfg = EEGModelConfig(spatial_bias_scale=scale)
        kernel = PairwiseLegendreBias(cfg).requires_grad_(False)
        _REF_KERNEL_CACHE[key] = kernel
    with torch.no_grad():
        kernel.coeff.copy_(torch.tensor(coeff, dtype=kernel.coeff.dtype))
        joint = np.concatenate([xyz, poles], axis=0)
        joint_t = torch.tensor(joint, dtype=torch.float32)[None, :, :]
        bias = kernel(joint_t)[0, : len(xyz), len(xyz) :].cpu().numpy().astype(np.float64)
    bias = bias - bias.mean(axis=0, keepdims=True)
    std = bias.std(axis=0, ddof=0, keepdims=True)
    return bias / std


def compute_ref_field_batch(
    xyz_batch: np.ndarray,
    poles: np.ndarray,
    coeff: np.ndarray,
    scale: float = 1.0,
) -> np.ndarray:
    """Batched reference F(U_b) for B site arrays [B, C, 3], exact same float32 forward as single-call."""
    key = float(scale)
    kernel = _REF_KERNEL_CACHE.get(key)
    if kernel is None:
        cfg = EEGModelConfig(spatial_bias_scale=scale)
        kernel = PairwiseLegendreBias(cfg).requires_grad_(False)
        _REF_KERNEL_CACHE[key] = kernel
    B, C, _ = xyz_batch.shape
    poles_b = np.broadcast_to(poles[None, :, :], (B, poles.shape[0], 3))
    joint = np.concatenate([xyz_batch, poles_b], axis=1)
    with torch.no_grad():
        kernel.coeff.copy_(torch.tensor(coeff, dtype=kernel.coeff.dtype))
        joint_t = torch.tensor(joint, dtype=torch.float32)
        bias = kernel(joint_t)[:, :C, C:].cpu().numpy().astype(np.float64)
    bias = bias - bias.mean(axis=1, keepdims=True)
    std = bias.std(axis=1, ddof=0, keepdims=True)
    return bias / std


def _sphere_points(rng: np.random.Generator, n: int, upper_hemisphere: bool = True) -> np.ndarray:
    pts = []
    golden = math.pi * (3.0 - math.sqrt(5.0))
    for i in range(n):
        z = (0.05 + 0.92 * (i + 0.5) / n) if upper_hemisphere else (-0.25 + 1.22 * (i + 0.5) / n)
        r = math.sqrt(max(1e-6, 1.0 - z * z))
        theta = golden * i + rng.uniform(-0.22, 0.22)
        v = np.array([r * math.cos(theta), r * math.sin(theta), z], dtype=np.float64)
        v += rng.normal(0.0, 0.07, size=3)
        v /= np.linalg.norm(v)
        pts.append(v)
    arr = np.asarray(pts, dtype=np.float64)
    return arr[rng.permutation(n)]


def _rot3(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    c, s = math.cos(angle), math.sin(angle)
    x, y, z = axis
    K = np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]], dtype=np.float64)
    return np.eye(3) + s * K + (1.0 - c) * (K @ K)


def build_route_trees(
    rng: np.random.Generator,
    C: int,
    M: int,
    prev_trees=None,
    rewire_prob: float = 0.35,
):
    """Build 3 tree incidence matrices (M, C) sharing a connected M//2-edge subtree."""
    if prev_trees is not None and rng.random() > rewire_prob:
        D0, D_res = prev_trees
        return D0.copy(), D_res.copy(), (D0, D_res)

    m_top = M // 2
    m_bot = M - m_top
    shared_nodes = list(rng.choice(C, size=m_top + 1, replace=False))
    shared_edges = []
    for idx in range(1, m_top + 1):
        parent = shared_nodes[int(rng.integers(0, idx))]
        child = shared_nodes[idx]
        shared_edges.append((parent, child) if rng.random() < 0.5 else (child, parent))

    remaining_pool = [c for c in range(C) if c not in shared_nodes]
    Ds = []
    for _ in range(3):
        D = np.zeros((M, C), dtype=np.float64)
        for row, (u, v) in enumerate(shared_edges):
            D[row, u] = 1.0
            D[row, v] = -1.0
        used = list(shared_nodes)
        chosen = list(rng.choice(remaining_pool, size=m_bot, replace=False))
        for k_idx, node in enumerate(chosen):
            parent = used[int(rng.integers(0, len(used)))]
            row = m_top + k_idx
            if rng.random() < 0.5:
                D[row, parent] = 1.0
                D[row, node] = -1.0
            else:
                D[row, node] = 1.0
                D[row, parent] = -1.0
            used.append(node)
        Ds.append(D)
    D0 = Ds[0]
    D_res = np.stack([Ds[1], Ds[2]], axis=0)
    return D0, D_res, (D0, D_res)


def _simulate_from_spec(rng: np.random.Generator, spec: dict, regime: str) -> dict:
    """Exact generative acquisition law simulator from CONTRACT.md."""
    L = 10
    B = 40
    T = 400
    P = 2

    C = int(spec["C"])
    K = int(spec["K"])
    M = int(spec["M"])
    g = int(spec["g"])
    N = K + 2

    xyz = _sphere_points(rng, C, upper_hemisphere=True)
    poles = _sphere_points(rng, K, upper_hemisphere=True)
    base_c = np.array([0.05, 1.0, 0.78, 0.52, 0.30, 0.16, 0.08, 0.04, 0.02], dtype=np.float64)
    coeff = base_c * rng.uniform(0.75, 1.25, size=9) + rng.normal(0.0, 0.03, size=9)
    G = compute_ref_field(xyz, poles, coeff)

    edges = np.linspace(1.5, 19.0, K + 1)
    neural_freqs = np.array([rng.uniform(edges[i], edges[i + 1]) for i in range(K)], dtype=np.float64)
    ocular_freqs = rng.uniform(0.7, 3.2, size=2)
    freq = np.concatenate([neural_freqs, ocular_freqs]).astype(np.float64)
    neural_decays = rng.uniform(0.92, 0.982, size=K)
    ocular_decays = rng.uniform(0.95, 0.99, size=2)
    decay = np.concatenate([neural_decays, ocular_decays]).astype(np.float64)

    mains_val = float(spec.get("mains_val", rng.choice([50.0, 60.0])))
    mains = np.array([mains_val], dtype=np.float64)
    coupling = rng.normal(0.0, spec["coupling_scale"], size=(3, C)).astype(np.float64)
    coupling -= coupling.mean(axis=1, keepdims=True)

    target = np.zeros((C, P), dtype=bool)
    if spec.get("two_token_mask", False):
        target[0, 0] = True
        target[C - 1, 1] = True
    elif regime == "frontal":
        order = np.argsort(-xyz[:, 1])
        n_front = max(3, int(round(C * 0.35)))
        for c in order[:n_front]:
            target[c, :] = True
    else:
        n_sel = max(4, int(round(C * rng.uniform(0.45, 0.75))))
        chosen = rng.choice(C, size=n_sel, replace=False)
        for c in chosen:
            if rng.random() < 0.8:
                target[c, :] = True
            else:
                target[c, int(rng.integers(0, P))] = True
    if target.sum() < 2:
        target[0, 0] = True
        target[1, 0] = True

    v_eye = np.clip(xyz[:, 1] + 0.1, 0.0, 1.1) ** 1.5 + 0.15 * np.clip(xyz[:, 2], 0.0, 1.0)
    h_eye = xyz[:, 0] * np.clip(xyz[:, 1] + 0.35, 0.0, 1.35)
    v_eye = (v_eye - v_eye.mean()) / (v_eye.std() + 1e-6)
    h_eye = (h_eye - h_eye.mean()) / (h_eye.std() + 1e-6)
    ocular_base = np.stack([v_eye, h_eye], axis=1)

    freq_wt = (neural_freqs / np.mean(neural_freqs)) ** (-0.30)
    base_neural_amp = rng.uniform(spec["amp_range"][0], spec["amp_range"][1], size=K) * freq_wt
    rails = rng.uniform(spec["rail_range"][0], spec["rail_range"][1], size=M).astype(np.float64)

    z_rhythm = rng.standard_normal((N, 2))
    z_mains = rng.standard_normal(2)
    H = np.zeros(C, dtype=np.float64)
    w = np.zeros(2, dtype=np.float64)

    thetas = 2.0 * math.pi * freq / 200.0
    cos_t, sin_t = np.cos(thetas), np.sin(thetas)
    innov_std = np.sqrt(1.0 - decay**2)

    theta_m = 2.0 * math.pi * mains_val / 200.0
    cos_m, sin_m = math.cos(theta_m), math.sin(theta_m)
    decay_m = 0.995
    innov_m = math.sqrt(1.0 - decay_m**2)

    cap_cur = xyz.copy()
    cap_axis = rng.standard_normal(3)
    cap_axis /= np.linalg.norm(cap_axis)
    caps_all = np.empty((B, C, 3), dtype=np.float64)
    for b in range(B):
        if b > 0:
            cap_axis = 0.85 * cap_axis + 0.15 * rng.standard_normal(3)
            cap_axis /= np.linalg.norm(cap_axis)
            ang = math.radians(spec["cap_step_deg"] * rng.normal(0.0, 1.0))
            R3 = _rot3(cap_axis, ang)
            cap_cur = cap_cur @ R3.T
            cap_cur /= np.linalg.norm(cap_cur, axis=1, keepdims=True)
        caps_all[b] = cap_cur
    F_caps_all = compute_ref_field_batch(caps_all, poles, coeff)

    X_clean = np.zeros((C, T), dtype=np.float64)
    true_q = np.zeros(B, dtype=np.int64)
    true_e = np.zeros(B, dtype=np.int64)
    true_d = np.zeros(B, dtype=np.int64)
    packets = []

    prev_trees = None
    prev_q = -1
    prev_e = C
    prev_d = 0

    alpha_base = float(spec["alpha_base"])
    eta_base = float(spec["eta_base"])
    h_base = float(spec["h_base"])
    k_base = float(spec["k_base"])
    dyn_jitter = float(spec.get("dyn_jitter", 1.0))

    for b in range(B):
        cap_cur = caps_all[b]
        F_cap = F_caps_all[b]

        ocular = ocular_base + rng.normal(0.0, 0.06, size=(C, 2))
        amp_neural = base_neural_amp * rng.uniform(0.84, 1.20, size=K)
        amp_ocular = np.full(2, spec["ocular_scale"]) * rng.uniform(0.80, 1.20, size=2)
        amp = np.concatenate([amp_neural, amp_ocular])[None, :]

        t_local = np.linspace(0.0, 1.0, L)
        d0 = rng.normal(0.0, spec["drive_scale"], size=(C, 2))
        d1 = rng.normal(0.0, spec["drive_scale"] * 0.5, size=(C, 2))
        drive = d0[:, None, :] + d1[:, None, :] * (t_local[None, :, None] - 0.5)

        alpha = float(np.clip(alpha_base + dyn_jitter * rng.normal(0.0, 0.02), 0.02, 0.99))
        eta = float(np.clip(eta_base + dyn_jitter * rng.normal(0.0, 0.03), 0.02, 0.99))
        h_ret = float(np.clip(h_base + dyn_jitter * rng.normal(0.0, 0.03), 0.02, 0.98))
        k_ret = float(np.clip(k_base + dyn_jitter * rng.normal(0.0, 0.03), 0.02, 0.98))
        dynamics = np.array([alpha, eta, h_ret, k_ret], dtype=np.float64)

        D0, D_res, prev_trees = build_route_trees(
            rng, C, M, prev_trees=prev_trees, rewire_prob=spec["rewire_prob"]
        )
        Ds = [D0, D_res[0], D_res[1]]

        if b == 0:
            w = rng.standard_normal(2)
        else:
            w = eta * w + math.sqrt(1.0 - eta**2) * rng.standard_normal(2)

        if b == 0:
            q = int(rng.integers(0, 3))
        else:
            p_sw = 0.52 if prev_e < C else 0.18
            if rng.random() < p_sw:
                alts = [x for x in (0, 1, 2) if x != prev_q]
                q = alts[int(rng.integers(0, 2))]
            else:
                q = prev_q

        if rng.random() < 0.60:
            hint_val = q
        else:
            alts = [x for x in (0, 1, 2) if x != q]
            hint_val = alts[int(rng.integers(0, 2))]

        D_act = Ds[q]
        used_sites = np.where(np.any(D_act != 0.0, axis=0))[0]
        beta = alpha if q == 0 else (alpha**1.18 if q == 1 else alpha**0.84)

        p_fault = float(rng.uniform(*spec["p_range"]))
        s_fault = float(rng.uniform(*spec["s_range"]))
        r_fault = float(rng.uniform(0.55, 0.90))
        fault = np.array([p_fault, s_fault, r_fault], dtype=np.float64)

        if b == 0 or q != prev_q:
            renew = True
        else:
            if prev_e == C or (prev_e in used_sites):
                renew = not (rng.random() < h_ret)
            else:
                renew = True

        if renew:
            if rng.random() < p_fault:
                e = int(rng.choice(used_sites))
            else:
                e = C
            d = int(rng.integers(0, g + 1))
        else:
            e = prev_e
            if rng.random() < k_ret:
                d = prev_d
            else:
                d = int(rng.integers(0, g + 1))

        a = np.zeros(L, dtype=np.float64)
        if e < C:
            a[0] = s_fault * rng.standard_normal()
            sr = s_fault * math.sqrt(1.0 - r_fault**2)
            for i in range(1, L):
                a[i] = r_fault * a[i - 1] + sr * rng.standard_normal()

        sigma = rng.uniform(spec["sigma_range"][0], spec["sigma_range"][1], size=(1, M)).astype(np.float64)
        Z = np.zeros((M, L), dtype=np.float64)

        for i in range(L):
            t_glob = b * L + i
            if t_glob > 0:
                z0_new = decay * (cos_t * z_rhythm[:, 0] - sin_t * z_rhythm[:, 1]) + innov_std * rng.standard_normal(N)
                z1_new = decay * (sin_t * z_rhythm[:, 0] + cos_t * z_rhythm[:, 1]) + innov_std * rng.standard_normal(N)
                z_rhythm[:, 0] = z0_new
                z_rhythm[:, 1] = z1_new

                zm0 = decay_m * (cos_m * z_mains[0] - sin_m * z_mains[1]) + innov_m * rng.standard_normal()
                zm1 = decay_m * (sin_m * z_mains[0] + cos_m * z_mains[1]) + innov_m * rng.standard_normal()
                z_mains[0], z_mains[1] = zm0, zm1

            u = amp[0] * z_rhythm[:, 0]
            uN = u[:K]
            uE = u[K:]
            l_val = z_mains[0]

            X_clean[:, t_glob] = G @ uN
            V = F_cap @ uN + ocular @ uE + drive[:, i, :] @ w + coupling[q] * l_val
            if e < C:
                V[e] += a[i]

            Z[:, i] = D_act @ (V - H) + sigma[0] * rng.standard_normal(M)
            H = beta * H + (1.0 - beta) * V

        Z_clip = np.clip(Z, -rails[:, None], rails[:, None])
        y = np.zeros((1, M, L), dtype=np.float64)
        m_top = M // 2
        y[0, :m_top, :] = Z_clip[:m_top, :]
        y[0, m_top:, : L - g] = Z_clip[m_top:, d : d + L - g]

        pkt = dict(
            index=np.array([b], dtype=np.int64),
            xyz=xyz.copy(),
            cap=cap_cur.copy(),
            poles=poles.copy(),
            coeff=coeff.copy(),
            ocular=ocular.copy(),
            freq=freq.copy(),
            decay=decay.copy(),
            amp=amp.copy(),
            drive=drive.copy(),
            dynamics=dynamics.copy(),
            leads=D0[None, :, :].copy(),
            reserve=D_res.copy(),
            hint=np.array([hint_val], dtype=np.int64),
            coupling=coupling.copy(),
            mains=mains.copy(),
            rails=rails.copy(),
            sigma=sigma.copy(),
            fault=fault.copy(),
            gap=np.array([g], dtype=np.int64),
            y=y.copy(),
            target=target.copy(),
        )
        packets.append(pkt)
        true_q[b] = q
        true_e[b] = e
        true_d[b] = d
        prev_q, prev_e, prev_d = q, e, d

    return dict(
        regime=regime,
        packets=packets,
        G=G,
        X=X_clean,
        xyz=xyz,
        target=target,
        true_q=true_q,
        true_e=true_e,
        true_d=true_d,
    )


def generate_regime_recording(rng: np.random.Generator, regime: str) -> dict:
    """Generate one scored recording belonging to one of the four contract populations."""
    if regime == "mobile":
        spec = dict(
            C=int(rng.integers(11, 17)),
            K=int(rng.integers(4, 7)),
            M=int(rng.integers(4, 7)),
            g=int(rng.integers(2, 5)),
            cap_step_deg=float(rng.uniform(11.0, 18.0)),
            amp_range=(0.35, 0.52),
            ocular_scale=float(rng.uniform(0.32, 0.58)),
            drive_scale=float(rng.uniform(0.25, 0.50)),
            coupling_scale=float(rng.uniform(0.16, 0.28)),
            rewire_prob=0.25,
            sigma_range=(0.25, 0.37),
            rail_range=(1.85, 2.55),
            p_range=(0.35, 0.55),
            s_range=(0.82, 1.25),
            alpha_base=float(rng.uniform(0.62, 0.90)),
            eta_base=float(rng.uniform(0.55, 0.85)),
            h_base=float(rng.uniform(0.55, 0.82)),
            k_base=float(rng.uniform(0.45, 0.72)),
        )
    elif regime == "frontal":
        spec = dict(
            C=int(rng.integers(11, 17)),
            K=int(rng.integers(4, 7)),
            M=int(rng.integers(4, 7)),
            g=int(rng.integers(3, 6)),
            cap_step_deg=float(rng.uniform(2.5, 5.5)),
            amp_range=(0.25, 0.37),
            ocular_scale=float(rng.uniform(0.65, 1.05)),
            drive_scale=float(rng.uniform(0.18, 0.34)),
            coupling_scale=float(rng.uniform(0.10, 0.19)),
            rewire_prob=0.25,
            sigma_range=(0.15, 0.23),
            rail_range=(1.60, 2.20),
            p_range=(0.40, 0.60),
            s_range=(0.60, 0.92),
            alpha_base=float(rng.uniform(0.62, 0.90)),
            eta_base=float(rng.uniform(0.55, 0.85)),
            h_base=float(rng.uniform(0.55, 0.82)),
            k_base=float(rng.uniform(0.45, 0.72)),
        )
    elif regime == "sparse":
        spec = dict(
            C=int(rng.integers(17, 24)),
            K=int(rng.integers(4, 7)),
            M=int(rng.integers(5, 8)),
            g=int(rng.integers(2, 5)),
            cap_step_deg=float(rng.uniform(2.5, 5.5)),
            amp_range=(0.34, 0.50),
            ocular_scale=float(rng.uniform(0.30, 0.55)),
            drive_scale=float(rng.uniform(0.25, 0.48)),
            coupling_scale=float(rng.uniform(0.16, 0.28)),
            rewire_prob=0.80,
            sigma_range=(0.27, 0.40),
            rail_range=(1.85, 2.60),
            p_range=(0.32, 0.50),
            s_range=(0.85, 1.30),
            alpha_base=float(rng.uniform(0.62, 0.90)),
            eta_base=float(rng.uniform(0.55, 0.85)),
            h_base=float(rng.uniform(0.55, 0.82)),
            k_base=float(rng.uniform(0.45, 0.72)),
        )
    elif regime == "traction":
        spec = dict(
            C=int(rng.integers(11, 17)),
            K=int(rng.integers(4, 7)),
            M=int(rng.integers(5, 7)),
            g=int(rng.integers(2, 5)),
            cap_step_deg=float(rng.uniform(3.5, 7.5)),
            amp_range=(0.25, 0.37),
            ocular_scale=float(rng.uniform(0.20, 0.38)),
            drive_scale=float(rng.uniform(0.65, 1.05)),
            coupling_scale=float(rng.uniform(0.11, 0.20)),
            rewire_prob=0.30,
            sigma_range=(0.14, 0.21),
            rail_range=(1.60, 2.20),
            p_range=(0.38, 0.56),
            s_range=(0.64, 0.98),
            alpha_base=float(rng.uniform(0.62, 0.90)),
            eta_base=float(rng.uniform(0.80, 0.95)),
            h_base=float(rng.uniform(0.55, 0.82)),
            k_base=float(rng.uniform(0.45, 0.72)),
        )
    else:
        raise ValueError(f"Unknown regime: {regime}")
    return _simulate_from_spec(rng, spec, regime)


def generate_boundary_probes(rng: np.random.Generator) -> list[tuple[str, dict]]:
    """Unscored boundary recordings covering extreme valid dimensions, gaps, retentions, rails, and 2-token masks."""
    probes = [
        (
            "extreme_min_dims_two_token",
            dict(
                C=10, K=4, M=4, g=1, cap_step_deg=6.0,
                amp_range=(0.30, 0.45), ocular_scale=0.5, drive_scale=0.4,
                coupling_scale=0.25, rewire_prob=0.4, sigma_range=(0.25, 0.35),
                rail_range=(1.8, 2.4), p_range=(0.4, 0.5), s_range=(0.8, 1.1),
                alpha_base=0.80, eta_base=0.70, h_base=0.60, k_base=0.60,
                mains_val=50.0, two_token_mask=True,
            ),
        ),
        (
            "extreme_max_dims_gap9",
            dict(
                C=24, K=8, M=8, g=9, cap_step_deg=8.0,
                amp_range=(0.28, 0.42), ocular_scale=0.6, drive_scale=0.5,
                coupling_scale=0.25, rewire_prob=0.90, sigma_range=(0.25, 0.40),
                rail_range=(2.0, 2.8), p_range=(0.45, 0.55), s_range=(0.9, 1.3),
                alpha_base=0.85, eta_base=0.85, h_base=0.75, k_base=0.75,
                mains_val=60.0,
            ),
        ),
        (
            "extreme_high_retention",
            dict(
                C=14, K=5, M=6, g=4, cap_step_deg=5.0,
                amp_range=(0.32, 0.46), ocular_scale=0.5, drive_scale=0.5,
                coupling_scale=0.25, rewire_prob=0.20, sigma_range=(0.25, 0.38),
                rail_range=(1.9, 2.5), p_range=(0.4, 0.5), s_range=(0.9, 1.2),
                alpha_base=0.985, eta_base=0.985, h_base=0.97, k_base=0.97,
                dyn_jitter=0.0, mains_val=60.0,
            ),
        ),
        (
            "extreme_low_retention_heavy_fault",
            dict(
                C=16, K=6, M=5, g=5, cap_step_deg=12.0,
                amp_range=(0.32, 0.46), ocular_scale=0.8, drive_scale=0.7,
                coupling_scale=0.30, rewire_prob=0.95, sigma_range=(0.28, 0.42),
                rail_range=(1.6, 2.2), p_range=(0.90, 0.96), s_range=(1.1, 1.6),
                alpha_base=0.05, eta_base=0.05, h_base=0.03, k_base=0.03,
                dyn_jitter=0.0, mains_val=50.0,
            ),
        ),
        (
            "severe_rail_saturation",
            dict(
                C=12, K=5, M=6, g=3, cap_step_deg=7.0,
                amp_range=(0.40, 0.55), ocular_scale=1.2, drive_scale=1.4,
                coupling_scale=0.35, rewire_prob=0.40, sigma_range=(0.25, 0.38),
                rail_range=(0.85, 1.15), p_range=(0.45, 0.60), s_range=(1.0, 1.5),
                alpha_base=0.75, eta_base=0.85, h_base=0.65, k_base=0.65,
                mains_val=50.0,
            ),
        ),
    ]
    return [(name, _simulate_from_spec(rng, spec, "boundary")) for name, spec in probes]


def make_prefix_pair(rng: np.random.Generator, split_gate: int = 15) -> tuple[dict, dict]:
    """Generate two 40-gate recordings sharing identical gates 0..split_gate-1 and diverging after."""
    rec_a = generate_regime_recording(rng, "mobile")
    rec_b = generate_regime_recording(rng, "mobile")
    # Build rec_c that starts identically to rec_a for 0..split_gate-1, then uses heavily altered y/hint/cap/drive
    pkts_c = []
    for b, pkt in enumerate(rec_a["packets"]):
        p_copy = {k: v.copy() for k, v in pkt.items()}
        if b >= split_gate:
            p_copy["y"] = -p_copy["y"] + rng.normal(0.0, 0.5, size=p_copy["y"].shape)
            m_top = p_copy["leads"].shape[1] // 2
            g = int(p_copy["gap"][0])
            p_copy["y"][0, m_top:, 10 - g :] = 0.0
            rails = p_copy["rails"]
            p_copy["y"][0] = np.clip(p_copy["y"][0], -rails[:, None], rails[:, None])
            p_copy["hint"] = np.array([(int(p_copy["hint"][0]) + 1) % 3], dtype=np.int64)
            p_copy["drive"] = p_copy["drive"] * -1.5
        pkts_c.append(p_copy)
    rec_c = dict(rec_a)
    rec_c["packets"] = pkts_c
    return rec_a, rec_c


def score_recording(ref_net, rec: dict, wave_full: np.ndarray, clocks: list[np.ndarray], contacts: list[np.ndarray]):
    """Exact CONTRACT.md 6-axis scoring using the immutable reference network."""
    X = rec["X"]
    xyz = rec["xyz"]
    target = rec["target"]
    S, C, T = wave_full.shape

    mean_wave = wave_full.astype(np.float64).mean(axis=0)
    voltage = float(np.linalg.norm(mean_wave - X, ord="fro") / np.linalg.norm(X, ord="fro"))

    c_np, t_np = np.nonzero(target)
    B_all = S + 1
    x_all = np.concatenate([X[None, :, :], wave_full], axis=0).astype(np.float32)
    x_t = torch.from_numpy(x_all)
    coords_t = torch.tensor(xyz, dtype=torch.float32)[None, :, :].expand(B_all, -1, -1)
    c_idx = torch.tensor(c_np, dtype=torch.long)[None, :].expand(B_all, -1)
    t_idx = torch.tensor(t_np, dtype=torch.long)[None, :].expand(B_all, -1)
    pad = torch.zeros_like(c_idx, dtype=torch.bool)
    L_sel = len(c_np)
    win = torch.hann_window(200, periodic=True, dtype=torch.float32)

    prev_threads = torch.get_num_threads()
    if prev_threads != 2:
        torch.set_num_threads(2)
    try:
        with torch.no_grad():
            z_all, patches_all = encode_teacher_targets(ref_net, x_t, coords_t, c_idx, t_idx, pad)
            z_np = z_all.double().numpy()
            z_clean = z_np[0]
            z_mem = z_np[1:]

            p_mem = np.empty((S, L_sel, L_sel), dtype=np.float64)
            u_mem = np.empty((S, L_sel, 45), dtype=np.float64)
            q_clean = None
            v_clean = None
            for idx_b in range(B_all):
                patches = patches_all[idx_b]
                v = compute_logspec_view(patches, fs=200)
                v_n = v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)
                logits = (v_n @ v_n.T) / 0.1
                logits.fill_diagonal_(float("-inf"))
                probs = F.softmax(logits, dim=-1).double().numpy()

                px = patches - patches.mean(dim=-1, keepdim=True)
                Xf = torch.fft.rfft(px * win[None, :], dim=-1)
                P_pow = (Xf.real**2 + Xf.imag**2).clamp_min(1e-6)
                logp = torch.log(P_pow[:, 1:46]).double().numpy()

                if idx_b == 0:
                    q_clean = probs
                    v_clean = logp
                else:
                    p_mem[idx_b - 1] = probs
                    u_mem[idx_b - 1] = logp
    finally:
        if torch.get_num_threads() != prev_threads:
            torch.set_num_threads(prev_threads)

    latent = float(np.mean(np.abs(z_mem.mean(axis=0) - z_clean)))
    p_mean = p_mem.mean(axis=0)
    hell = np.sqrt(0.5 * np.sum((np.sqrt(q_clean) - np.sqrt(p_mean)) ** 2, axis=-1))
    relation = float(np.mean(hell))

    term1 = np.mean(np.abs(u_mem - v_clean[None, :, :]), axis=0)
    term2 = 0.5 * np.mean(np.abs(u_mem[:, None, :, :] - u_mem[None, :, :, :]), axis=(0, 1))
    power = float(np.mean(term1 - term2))

    clock_sq = []
    contact_sq = []
    for b in range(40):
        ck = clocks[b].astype(np.float64).reshape(-1)
        oh_d = np.zeros_like(ck)
        oh_d[rec["true_d"][b]] = 1.0
        clock_sq.append(float(np.sum((ck - oh_d) ** 2)))

        ct = contacts[b].astype(np.float64).reshape(-1)
        oh_e = np.zeros_like(ct)
        oh_e[rec["true_e"][b]] = 1.0
        contact_sq.append(float(np.sum((ct - oh_e) ** 2)))

    return voltage, latent, relation, power, clock_sq, contact_sq
