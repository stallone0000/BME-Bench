"""Independent synthetic pulse-wash-rechallenge imaging assay generator.

Strictly follows CONTRACT.md measurement laws, LBNN neural transport geometry,
mechanistic Hill-relaxation-conversion kinetics, unobserved switching AR(1)/reset
instrument states, carryover residue, and pairwise barcode bleed.
"""
import numpy as np
from scipy.special import ndtr
import torch

G = 112
N = 40
D_DIM = 48
N_DOSE = 9
N_EPOCHS = 5
DOSE = np.exp(np.linspace(-2.0, 2.0, N_DOSE))
EVEN_IDX = np.array([0, 2, 4, 6, 8], dtype=np.int64)

REGIMES = ("capture_shift", "optical_jump", "crowded_wells", "sparse_reference")

# Interleaved schedule of 20 scored plates (5 per regime) with fixed hidden seeds
SCORED_SCHEDULE = [
    ("capture_shift", 910101),
    ("optical_jump", 910201),
    ("crowded_wells", 910301),
    ("sparse_reference", 910401),
    ("crowded_wells", 910302),
    ("capture_shift", 910102),
    ("sparse_reference", 910402),
    ("optical_jump", 910202),
    ("optical_jump", 910203),
    ("sparse_reference", 910403),
    ("capture_shift", 910103),
    ("crowded_wells", 910303),
    ("sparse_reference", 910404),
    ("crowded_wells", 910304),
    ("optical_jump", 910204),
    ("capture_shift", 910104),
    ("capture_shift", 910105),
    ("sparse_reference", 910405),
    ("crowded_wells", 910305),
    ("optical_jump", 910205),
]

PROBE_SEEDS = {
    "construction": ("capture_shift", 920001),
    "plate_A": ("capture_shift", 920101),
    "plate_B": ("optical_jump", 920201),
}

REGIME_SPECS = {
    "capture_shift": {
        "state_std": np.array([0.09, 0.08, 0.58, 0.37, 0.22], dtype=np.float64),
        "p_reset": 0.50,
        "rho": 0.90,
        "carry_range": (0.12, 0.17),
        "sigma_range": (0.15, 0.20),
        "ref_total_range": (500, 800),
        "mix_base": np.array([
            [0.58, 0.27, 0.09, 0.04, 0.02],
            [0.07, 0.23, 0.40, 0.23, 0.07],
            [0.02, 0.04, 0.09, 0.27, 0.58],
        ], dtype=np.float64),
    },
    "optical_jump": {
        "state_std": np.array([0.16, 0.14, 0.34, 0.22, 0.13], dtype=np.float64),
        "p_reset": 0.80,
        "rho": 0.90,
        "carry_range": (0.12, 0.17),
        "sigma_range": (0.15, 0.20),
        "ref_total_range": (500, 800),
        "mix_base": np.array([
            [0.58, 0.27, 0.09, 0.04, 0.02],
            [0.07, 0.23, 0.40, 0.23, 0.07],
            [0.02, 0.04, 0.09, 0.27, 0.58],
        ], dtype=np.float64),
    },
    "crowded_wells": {
        "state_std": np.array([0.09, 0.08, 0.34, 0.22, 0.13], dtype=np.float64),
        "p_reset": 0.50,
        "rho": 0.90,
        "carry_range": (0.25, 0.32),
        "sigma_range": (0.15, 0.20),
        "ref_total_range": (500, 800),
        "mix_base": np.array([
            [0.42, 0.26, 0.16, 0.10, 0.06],
            [0.14, 0.22, 0.28, 0.22, 0.14],
            [0.06, 0.10, 0.16, 0.26, 0.42],
        ], dtype=np.float64),
    },
    "sparse_reference": {
        "state_std": np.array([0.09, 0.08, 0.34, 0.22, 0.13], dtype=np.float64),
        "p_reset": 0.50,
        "rho": 0.90,
        "carry_range": (0.12, 0.17),
        "sigma_range": (0.19, 0.24),
        "ref_total_range": (130, 270),
        "mix_base": np.array([
            [0.58, 0.27, 0.09, 0.04, 0.02],
            [0.07, 0.23, 0.40, 0.23, 0.07],
            [0.02, 0.04, 0.09, 0.27, 0.58],
        ], dtype=np.float64),
    },
}


def step_dynamics(k, C, h, tau, D, a0, I0, u):
    """Exact analytical solution of the interval perturbation ODE."""
    ratio = C[:, None, :] / D[None, :, None]
    F = 1.0 / (1.0 + np.power(ratio, h[:, None, :]))
    exp_u = np.exp(-u / tau[:, None, :])
    a_u = F + (a0 - F) * exp_u
    I_u = I0 + u * F + (a0 - F) * tau[:, None, :] * (1.0 - exp_u)
    s_u = 3.0 * (1.0 - np.exp(-k[:, None, :] * I_u))
    return a_u, I_u, s_u


def _gaussian_bin_probs(mu, edge, sigma):
    """Compute exact Gaussian bin probabilities across 24 bins (23 finite cuts)."""
    z = (edge - mu[..., None]) / sigma
    cdf = ndtr(z)
    probs = np.empty(mu.shape + (24,), dtype=np.float64)
    probs[..., 0] = cdf[..., 0]
    probs[..., 1:23] = cdf[..., 1:] - cdf[..., :-1]
    probs[..., 23] = 1.0 - cdf[..., 22]
    return np.clip(probs, 0.0, 1.0)


def generate_plate(seed, regime, GeometryClass, n_epochs=N_EPOCHS):
    """Generate one synthetic plate and its ground-truth endpoint distances.

    Returns dict with keys:
      - regime: str
      - seed: int
      - geom: GeometryClass instance built from fixed plate fields
      - rank_order: (G, N) int64 indices sorting untreated scores ascending (tie-broken by index)
      - packets: list of length n_epochs of packet dicts matching CONTRACT.md exactly
      - truth: (n_epochs, G, 9, N) float64 true endpoint distances in input cell order
    """
    rng = np.random.default_rng(seed)
    spec = REGIME_SPECS[regime]

    # 1. Sample LBNN weights with nontrivial pair-sum projection norm
    while True:
        layers = {
            "layers.0.weight": rng.normal(0.0, 1.0, size=(D_DIM, D_DIM)),
            "layers.0.bias": rng.uniform(-0.4, 0.4, size=(D_DIM,)),
            "layers.0.alpha": np.array(rng.uniform(0.8, 1.4), dtype=np.float64),
            "layers.1.weight": rng.normal(0.0, 1.0, size=(1, D_DIM)),
            "layers.1.bias": np.array([rng.uniform(-0.4, 0.4)], dtype=np.float64),
            "layers.1.alpha": np.array(rng.uniform(0.8, 1.4), dtype=np.float64),
        }
        dummy = dict(layers)
        dummy["x"] = np.zeros((1, 1, D_DIM), dtype=np.float64)
        geom0 = GeometryClass(dummy)
        with torch.no_grad():
            geom0.phi(torch.zeros((1, D_DIM), dtype=torch.float64))
            Q0 = geom0.phi.layers[0].Q.detach().numpy().copy()
            b0 = geom0.phi.layers[0].bias.detach().numpy().copy()
            Q1 = geom0.phi.layers[1].Q.detach().numpy().reshape(-1).copy()
        q1_even = Q1[0::2]
        q1_odd = Q1[1::2]
        a_pair = -(q1_even + q1_odd)
        a_norm = float(np.linalg.norm(a_pair))
        if a_norm > 0.45:
            break

    min_gap = 3.0 * np.maximum(0.0, q1_even - q1_odd) + 0.32
    a_unit = a_pair / a_norm

    basis_mat = np.zeros((24, 24), dtype=np.float64)
    basis_mat[:, 0] = a_unit
    basis_mat[:, 1:] = rng.normal(size=(24, 23))
    Q_sub, _ = np.linalg.qr(basis_mat)
    if np.dot(Q_sub[:, 0], a_unit) < 0:
        Q_sub[:, 0] *= -1.0
    orth_sub = Q_sub[:, 1:]  # (24, 23)

    r_grid = (np.arange(N, dtype=np.float64) + 0.5) / N
    cos_basis = np.array([np.cos(m * np.pi * r_grid) for m in range(1, 7)], dtype=np.float64)

    x_rank = np.zeros((G, N, D_DIM), dtype=np.float64)
    reporter = np.zeros((G, D_DIM), dtype=np.float64)
    bias = np.zeros((G,), dtype=np.float64)

    for g in range(G):
        for _retry in range(25):
            mu_x = rng.uniform(4.0, 5.6, size=(D_DIM,))
            u_base = Q0 @ mu_x + b0
            s_base = 0.5 * (u_base[0::2] + u_base[1::2])
            d_base = 0.5 * (u_base[0::2] - u_base[1::2])

            # Preserve large natural pair differences from mu_x so x stays near mu_x > 0,
            # while guaranteeing every pair gap strictly exceeds min_gap on [0, 3].
            sign_g = np.where(d_base >= 0.0, 1.0, -1.0)
            mag_g = np.maximum(np.abs(d_base), 0.5 * min_gap + rng.uniform(0.15, 0.35, size=(24,)))

            # Flip the 2 smallest-gap pairs for a subset of cells so v varies within each gate too
            signs_gn = np.broadcast_to(sign_g, (N, 24)).copy()
            small_pairs = np.argsort(mag_g)[:2]
            split_idx = int(rng.integers(12, 29))
            signs_gn[split_idx:, small_pairs] *= -1.0
            half_diff = signs_gn * mag_g[None, :]

            span_q = rng.uniform(2.75, 3.25)
            q_rel = np.linspace(-0.5 * span_q, 0.5 * span_q, N)
            q_rel += rng.uniform(-0.15, 0.15, size=N) * (span_q / (N - 1))
            q_rel = np.sort(q_rel)
            for i in range(1, N):
                if q_rel[i] - q_rel[i - 1] < 0.04:
                    q_rel[i] = q_rel[i - 1] + 0.04
            q_rel -= q_rel.mean()
            alpha_q = q_rel / a_norm

            c_orth = rng.normal(size=(3, 23))
            c_orth /= np.linalg.norm(c_orth, axis=1, keepdims=True)
            orth_disp = (
                np.outer(cos_basis[0], c_orth[0]) * rng.uniform(0.65, 1.05)
                + np.outer(cos_basis[1], c_orth[1]) * rng.uniform(0.45, 0.85)
                + np.outer(cos_basis[2], c_orth[2]) * rng.uniform(0.22, 0.50)
                + rng.normal(0.0, 0.10, size=(N, 23))
            )
            s_cells = s_base[None, :] + np.outer(alpha_q, a_unit) + orth_disp @ orth_sub.T
            u_cells = np.zeros((N, D_DIM), dtype=np.float64)
            u_cells[:, 0::2] = s_cells + half_diff
            u_cells[:, 1::2] = s_cells - half_diff
            xg = (u_cells - b0[None, :]) @ Q0

            pos_mask = signs_gn > 0
            u_v = np.zeros((N, D_DIM), dtype=np.float64)
            u_v[:, 0::2] = np.where(pos_mask, -q1_even[None, :], -q1_odd[None, :])
            u_v[:, 1::2] = np.where(pos_mask, -q1_odd[None, :], -q1_even[None, :])
            v_gn = u_v @ Q0

            if xg.min() >= 0.25 and (xg + 3.0 * v_gn).min() >= 0.25:
                break
        else:
            raise RuntimeError("Failed to generate positive markers for gate")

        x_rank[g] = xg
        v_bar = v_gn.mean(axis=0)
        v_bar /= np.linalg.norm(v_bar)

        xc = xg - xg.mean(axis=0, keepdims=True)
        xc_orth = xc - np.outer(xc @ v_bar, v_bar)
        _, _, vt = np.linalg.svd(xc_orth, full_matrices=False)
        # Choose a reporter combining v_bar and top orthogonal PCs with clean spread
        best_rep = None
        for _ in range(12):
            w_pc = rng.normal(size=3)
            w_pc /= np.linalg.norm(w_pc)
            d_orth = w_pc @ vt[:3]
            d_orth /= np.linalg.norm(d_orth)
            rho_v = rng.uniform(0.25, 0.65) * rng.choice([-1.0, 1.0])
            cand = rho_v * v_bar + np.sqrt(1.0 - rho_v ** 2) * d_orth
            cand /= np.linalg.norm(cand)
            proj = xg @ cand
            spread = float(proj.max() - proj.min())
            best_rep = cand
            if 1.8 <= spread <= 3.6:
                break
        reporter[g] = best_rep
        bias[g] = -float(np.mean(xg @ best_rep)) + rng.uniform(-0.6, 0.6)

    # 2. Protocol for 5 epochs: loading pulse, near washout, stronger rechallenge, reduced exposure, final pulse
    pulses = np.array([
        rng.uniform(0.90, 1.20),
        rng.uniform(0.00, 0.03),
        rng.uniform(1.45, 1.95),
        rng.uniform(0.00, 0.12),
        rng.uniform(1.15, 1.65),
    ], dtype=np.float64)
    retains = np.array([
        0.0,
        rng.uniform(0.08, 0.16),
        rng.uniform(0.12, 0.25),
        rng.uniform(0.25, 0.42),
        rng.uniform(0.15, 0.30),
    ], dtype=np.float64)
    dts = rng.uniform(0.75, 1.15, size=N_EPOCHS)
    fractions = rng.uniform(0.76, 1.00, size=N_EPOCHS)
    carries = np.zeros(N_EPOCHS, dtype=np.float64)
    carries[1:] = rng.uniform(spec["carry_range"][0], spec["carry_range"][1], size=N_EPOCHS - 1)

    D_seq = np.zeros((N_EPOCHS, N_DOSE), dtype=np.float64)
    D_prev = np.zeros(N_DOSE, dtype=np.float64)
    for t in range(N_EPOCHS):
        D_prev = retains[t] * D_prev + pulses[t] * DOSE
        D_seq[t] = D_prev

    # 3. Sample smooth kinetic profiles over rank with exact order preservation across all 5 epochs
    with torch.no_grad():
        q_rank = (-geom0.phi(torch.from_numpy(np.ascontiguousarray(x_rank.reshape(-1, D_DIM))))).numpy().reshape((G, N))
    if np.min(np.diff(q_rank, axis=1)) <= 0.01:
        raise RuntimeError("Unexpected untreated score tie or ordering failure")

    k_rank = np.zeros((G, N), dtype=np.float64)
    C_rank = np.zeros((G, N), dtype=np.float64)
    h_rank = np.zeros((G, N), dtype=np.float64)
    tau_rank = np.zeros((G, N), dtype=np.float64)

    mode_stds_k = np.array([0.18, 0.095, 0.050, 0.026, 0.013, 0.005])
    mode_stds_C = np.array([0.20, 0.105, 0.055, 0.028, 0.014, 0.005])
    mode_stds_h = np.array([0.14, 0.075, 0.040, 0.020, 0.010, 0.004])
    mode_stds_tau = np.array([0.16, 0.085, 0.045, 0.022, 0.011, 0.004])

    for g in range(G):
        ok = False
        for _attempt in range(50):
            lk0 = np.log(0.5) + rng.normal(0.0, 0.16)
            lC0 = np.log(1.0) + rng.normal(0.0, 0.20)
            lh0 = np.log(1.5) + rng.normal(0.0, 0.13)
            lt0 = np.log(0.55) + rng.normal(0.0, 0.16)
            ck = rng.normal(0.0, mode_stds_k)
            cC = rng.normal(0.0, mode_stds_C)
            ch = rng.normal(0.0, mode_stds_h)
            ct = rng.normal(0.0, mode_stds_tau)
            scale = 1.0
            for _damp in range(10):
                kg = np.exp(lk0 + scale * (ck @ cos_basis))
                Cg = np.exp(lC0 + scale * (cC @ cos_basis))
                hg = np.exp(lh0 + scale * (ch @ cos_basis))
                tg = np.exp(lt0 + scale * (ct @ cos_basis))
                a0 = np.zeros((1, N_DOSE, N), dtype=np.float64)
                I0 = np.zeros((1, N_DOSE, N), dtype=np.float64)
                order_ok = True
                for t in range(N_EPOCHS):
                    _, _, s_r = step_dynamics(kg[None], Cg[None], hg[None], tg[None], D_seq[t], a0, I0, fractions[t] * dts[t])
                    a0, I0, s_e = step_dynamics(kg[None], Cg[None], hg[None], tg[None], D_seq[t], a0, I0, dts[t])
                    if (
                        np.min(np.diff(q_rank[g][None, :] + s_r[0], axis=1)) < 1e-4
                        or np.min(np.diff(q_rank[g][None, :] + s_e[0], axis=1)) < 1e-4
                    ):
                        order_ok = False
                        break
                if order_ok:
                    k_rank[g], C_rank[g], h_rank[g], tau_rank[g] = kg, Cg, hg, tg
                    ok = True
                    break
                scale *= 0.7
            if ok:
                break
        if not ok:
            raise RuntimeError("Failed to generate order-preserving kinetic profile")

    # 4. Shuffle cell indices within each gate once per plate
    perms = np.array([rng.permutation(N) for _ in range(G)], dtype=np.int64)
    x = np.take_along_axis(x_rank, perms[:, :, None], axis=1)
    k = np.take_along_axis(k_rank, perms, axis=1)
    C = np.take_along_axis(C_rank, perms, axis=1)
    h = np.take_along_axis(h_rank, perms, axis=1)
    tau = np.take_along_axis(tau_rank, perms, axis=1)

    pkt_fixed = dict(layers)
    pkt_fixed["x"] = x
    geom = GeometryClass(pkt_fixed)
    q = geom.score
    v = geom.direction

    # Verify exact LBNN linearity on [0, 3] and marker nonnegativity (no autograd needed)
    with torch.no_grad():
        q_end3 = (-geom.phi(torch.from_numpy(np.ascontiguousarray((x + 3.0 * v).reshape(-1, D_DIM))))).numpy().reshape((G, N))
    if np.max(np.abs(q_end3 - (q + 3.0))) > 1e-11:
        raise RuntimeError("LBNN linearity check failed on generated plate")
    if x.min() < 0.0 or (x + 3.0 * v).min() < 0.0:
        raise RuntimeError("Marker nonnegativity check failed on generated plate")

    # Exact rank order by ascending q, tie-breaking by smaller input index
    rank_order = np.zeros((G, N), dtype=np.int64)
    cell_ranks = np.zeros((G, N), dtype=np.int64)
    idx_arange = np.arange(N, dtype=np.int64)
    for g in range(G):
        ord_g = np.lexsort((idx_arange, q[g]))
        rank_order[g] = ord_g
        cell_ranks[g, ord_g] = idx_arange
    r_cell = (cell_ranks + 0.5) / N

    p0 = np.einsum("gnd,gd->gn", x, reporter) + bias[:, None]
    rv = np.einsum("gnd,gd->gn", v, reporter)

    # 5. Simulate exact perturbation trajectories for all epochs
    a0 = np.zeros((G, N_DOSE, N), dtype=np.float64)
    I0 = np.zeros((G, N_DOSE, N), dtype=np.float64)
    s_reads = np.zeros((n_epochs, G, N_DOSE, N), dtype=np.float64)
    s_ends = np.zeros((n_epochs, G, N_DOSE, N), dtype=np.float64)
    for t in range(n_epochs):
        _, _, s_reads[t] = step_dynamics(k, C, h, tau, D_seq[t], a0, I0, fractions[t] * dts[t])
        a0, I0, s_ends[t] = step_dynamics(k, C, h, tau, D_seq[t], a0, I0, dts[t])

    # 6. Detector edges (~0.25 spacing, 23 strictly increasing cuts), sigma, bleed
    edge = np.zeros((G, 2, 23), dtype=np.float64)
    for g in range(G):
        mid0 = 0.5 * (q[g].min() + q[g].max() + 2.7)
        d0 = rng.uniform(0.23, 0.27, size=22)
        e0 = np.concatenate([[0.0], np.cumsum(d0)])
        edge[g, 0] = e0 - 0.5 * e0[-1] + mid0

        p_lo = np.minimum(p0[g], p0[g] + 2.7 * rv[g]).min()
        p_hi = np.maximum(p0[g], p0[g] + 2.7 * rv[g]).max()
        mid1 = 0.5 * (p_lo + p_hi)
        d1 = rng.uniform(0.23, 0.27, size=22)
        e1 = np.concatenate([[0.0], np.cumsum(d1)])
        edge[g, 1] = e1 - 0.5 * e1[-1] + mid1

    sigma = rng.uniform(spec["sigma_range"][0], spec["sigma_range"][1], size=(G, 2))
    bleed = rng.uniform(0.04, 0.28, size=(G,))

    # 7. Unobserved instrument state trajectory (switching AR(1)/reset)
    state_std = spec["state_std"]
    rho = spec["rho"]
    p_reset = spec["p_reset"]
    theta = np.zeros((n_epochs, G, 5), dtype=np.float64)
    theta[0] = rng.normal(0.0, 1.0, size=(G, 5)) * state_std[None, :]
    for t in range(1, n_epochs):
        resets = rng.random(size=G) < p_reset
        fresh = rng.normal(0.0, 1.0, size=(G, 5)) * state_std[None, :]
        theta[t] = np.where(resets[:, None], fresh, rho * theta[t - 1] + np.sqrt(1.0 - rho ** 2) * fresh)

    # 8. Build exact per-epoch packets with multinomial counts and references
    cos_w = np.stack([np.cos(m * np.pi * r_cell) for m in (1, 2, 3)], axis=-1)
    H_prev = np.zeros((G, 3, 2, 24), dtype=np.float64)
    partner = np.arange(G) ^ 1
    packets = []

    for t in range(n_epochs):
        mix = spec["mix_base"] + rng.uniform(-0.02, 0.02, size=(3, 5))
        mix = np.clip(mix, 0.01, None)
        mix /= mix.sum(axis=1, keepdims=True)

        o0 = theta[t, :, 0]
        o1 = theta[t, :, 1]
        b_coef = theta[t, :, 2:5]
        z_w = np.einsum("gnm,gm->gn", cos_w, b_coef)
        z_w -= z_w.max(axis=1, keepdims=True)
        w = np.exp(z_w)
        w /= w.sum(axis=1, keepdims=True)

        s_even = s_reads[t][:, EVEN_IDX, :]
        mu0 = q[:, None, :] + s_even + o0[:, None, None]
        mu1 = p0[:, None, :] + s_even * rv[:, None, :] + o1[:, None, None]

        b0_p = _gaussian_bin_probs(mu0, edge[:, 0, None, None, :], sigma[:, 0, None, None, None])
        b1_p = _gaussian_bin_probs(mu1, edge[:, 1, None, None, :], sigma[:, 1, None, None, None])

        h_dose0 = np.einsum("gn,gjnb->gjb", w, b0_p)
        h_dose1 = np.einsum("gn,gjnb->gjb", w, b1_p)

        H_t = np.zeros((G, 3, 2, 24), dtype=np.float64)
        H_t[:, :, 0, :] = np.einsum("wj,gjb->gwb", mix, h_dose0)
        H_t[:, :, 1, :] = np.einsum("wj,gjb->gwb", mix, h_dose1)

        L_t = (1.0 - carries[t]) * H_t + carries[t] * H_prev
        Q_t = (1.0 - bleed[:, None, None, None]) * L_t + bleed[:, None, None, None] * L_t[partner]
        Q_t = np.clip(Q_t, 0.0, 1.0)
        Q_t /= Q_t.sum(axis=-1, keepdims=True)
        H_prev = H_t

        br0 = _gaussian_bin_probs(q + o0[:, None], edge[:, 0, None, :], sigma[:, 0, None, None])
        br1 = _gaussian_bin_probs(p0 + o1[:, None], edge[:, 1, None, :], sigma[:, 1, None, None])
        R_t = np.zeros((G, 2, 24), dtype=np.float64)
        R_t[:, 0, :] = np.einsum("gn,gnb->gb", w, br0)
        R_t[:, 1, :] = np.einsum("gn,gnb->gb", w, br1)
        R_t = np.clip(R_t, 0.0, 1.0)
        R_t /= R_t.sum(axis=-1, keepdims=True)

        n_treat = rng.integers(18000, 22001, size=(G, 3, 2))
        n_ref = rng.integers(spec["ref_total_range"][0], spec["ref_total_range"][1] + 1, size=(G, 2))
        counts = rng.multinomial(n_treat, Q_t).astype(np.int64)
        reference = rng.multinomial(n_ref, R_t).astype(np.int64)

        pkt = {
            "x": x.astype(np.float64, copy=False),
            "layers.0.weight": layers["layers.0.weight"].astype(np.float64, copy=False),
            "layers.0.bias": layers["layers.0.bias"].astype(np.float64, copy=False),
            "layers.0.alpha": np.array(layers["layers.0.alpha"], dtype=np.float64),
            "layers.1.weight": layers["layers.1.weight"].astype(np.float64, copy=False),
            "layers.1.bias": layers["layers.1.bias"].astype(np.float64, copy=False),
            "layers.1.alpha": np.array(layers["layers.1.alpha"], dtype=np.float64),
            "dose": DOSE.astype(np.float64, copy=True),
            "reporter": reporter.astype(np.float64, copy=False),
            "bias": bias.astype(np.float64, copy=False),
            "sigma": sigma.astype(np.float64, copy=False),
            "edge": edge.astype(np.float64, copy=False),
            "epoch": np.array(t, dtype=np.int64),
            "pulse": np.array(pulses[t], dtype=np.float64),
            "retain": np.array(retains[t], dtype=np.float64),
            "dt": np.array(dts[t], dtype=np.float64),
            "fraction": np.array(fractions[t], dtype=np.float64),
            "mix": mix.astype(np.float64, copy=False),
            "carry": np.array(carries[t], dtype=np.float64),
            "bleed": bleed.astype(np.float64, copy=False),
            "counts": counts,
            "reference": reference,
        }
        packets.append(pkt)

    return {
        "regime": regime,
        "seed": seed,
        "geom": geom,
        "rank_order": rank_order,
        "packets": packets,
        "truth": s_ends,
    }
