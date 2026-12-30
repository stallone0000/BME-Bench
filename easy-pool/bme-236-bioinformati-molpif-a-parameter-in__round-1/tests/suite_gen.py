"""Deterministic hidden molecular trajectory suite generator."""
import math
import numpy as np

REGIME_NAMES = (
    "F3_regime0_early_burst",
    "F4_regime1_balanced_drift",
    "F5_regime2_late_gated",
    "F6_regime3_bimodal_switching",
)

TYPE_PROBS = np.array(
    [0.08, 0.22, 0.22, 0.11, 0.10, 0.11, 0.03, 0.05, 0.015, 0.005, 0.03, 0.01, 0.02],
    dtype=np.float64,
)
TYPE_PROBS /= TYPE_PROBS.sum()


def sample_dirichlet_safe(rng: np.random.Generator, alpha: np.ndarray) -> np.ndarray:
    """Log-space Dirichlet draw ensuring strictly positive float64 entries summing to 1."""
    alpha = np.asarray(alpha, dtype=np.float64)
    g1 = rng.gamma(alpha + 1.0, 1.0)
    u = rng.uniform(1e-16, 1.0, size=alpha.shape)
    log_x = np.log(np.maximum(g1, 1e-300)) + np.log(u) / alpha
    log_x -= np.max(log_x)
    log_x = np.maximum(log_x, -680.0)
    x = np.exp(log_x)
    x /= np.sum(x)
    return x


def random_rotation(rng: np.random.Generator) -> np.ndarray:
    m = rng.normal(size=(3, 3))
    q, r = np.linalg.qr(m)
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] = -q[:, 0]
    return q


def rodrigues_rotate(pts: np.ndarray, origin: np.ndarray, axis: np.ndarray, angle: float) -> np.ndarray:
    axis = axis / (np.linalg.norm(axis) + 1e-15)
    v = pts - origin
    ca = math.cos(angle)
    sa = math.sin(angle)
    cross = np.cross(axis, v)
    dot = np.sum(v * axis, axis=-1, keepdims=True)
    return origin + v * ca + cross * sa + axis * dot * (1.0 - ca)


def build_ring(center: np.ndarray, axis_u: np.ndarray, axis_v: np.ndarray, n_verts: int, radius: float) -> np.ndarray:
    pts = np.zeros((n_verts, 3), dtype=np.float64)
    for k in range(n_verts):
        ang = 2.0 * math.pi * k / n_verts
        pts[k] = center + radius * (math.cos(ang) * axis_u + math.sin(ang) * axis_v)
    return pts


def compute_contacts_and_J(x_all: np.ndarray, pocket: np.ndarray, dwell: np.ndarray):
    diff = x_all[:, :, :, None, :] - pocket[None, None, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    C = np.exp(-0.5 * (dist - 3.5) ** 2)
    lam = np.sum(C, axis=-1)
    H, _, L, _ = C.shape
    S = np.ones((H, 5, L), dtype=np.float64)
    for e in range(4):
        S[:, e + 1, :] = S[:, e, :] * np.exp(-dwell[e] * lam[:, e, :])
    dS = S[:, :4, :] - S[:, 1:5, :]
    nz = lam > 0.0
    ratio = np.zeros_like(lam)
    ratio[nz] = dS[nz] / lam[nz]
    J = C * ratio[:, :, :, None]
    q_lat = np.empty((H, L, 5), dtype=np.float64)
    q_lat[:, :, :4] = np.transpose(dS, (0, 2, 1))
    q_lat[:, :, 4] = S[:, 4, :]
    return C, J, q_lat


def sample_observations(
    rng: np.random.Generator,
    x_all: np.ndarray,
    kinds: np.ndarray,
    graph: np.ndarray,
    pocket: np.ndarray,
    prior: np.ndarray,
    dwell: np.ndarray,
    t: float,
    scale: float,
    sd: np.ndarray,
    N: int,
    h_star: int = None,
    A_star: np.ndarray = None,
    z_override: np.ndarray = None,
    simplex_override: np.ndarray = None,
):
    H = x_all.shape[0]
    v = 0.009 ** t
    if h_star is None:
        h_star = int(rng.choice(H, p=prior))
    if A_star is None:
        A_star = rng.permutation(N)

    obs = (1.0 - v) * x_all[h_star, 3, A_star, :] / scale + math.sqrt(v) * rng.normal(size=(N, 3))

    if simplex_override is not None:
        simplex = simplex_override.copy()
    else:
        simplex = np.zeros((N, 13), dtype=np.float64)
        for i in range(N):
            alpha = np.full(13, v / 13.0, dtype=np.float64)
            alpha[kinds[A_star[i]]] += (1.0 - v)
            simplex[i] = sample_dirichlet_safe(rng, alpha)

    x_free = x_all[:, :, :N, :]
    d_pair = np.linalg.norm(x_free[:, :, :, None, :] - x_free[:, :, None, :, :], axis=-1)
    d_safe = np.where(np.eye(N, dtype=bool)[None, None, :, :], 1.0, d_pair)
    d_eff = np.sum(dwell[None, :, None, None] * (d_safe ** -6), axis=1) ** (-1.0 / 6.0)

    restraint = np.zeros(N - 1, dtype=np.float64)
    for i in range(N - 1):
        true_d = d_eff[h_star, A_star[i], A_star[i + 1]]
        if z_override is not None:
            restraint[i] = true_d + sd[i] * float(z_override[i])
        else:
            for _ in range(100):
                z = float(rng.normal())
                if abs(z) <= 2.495:
                    cand_r = true_d + sd[i] * z
                    zs = np.abs((cand_r - d_eff) / sd[i])
                    if not np.any(np.abs(zs - 2.5) < 1e-5):
                        restraint[i] = cand_r
                        break
            else:
                restraint[i] = true_d

    _, _, q_lat_free = compute_contacts_and_J(x_free, pocket, dwell)
    readout = np.zeros(N, dtype=np.int64)
    for i in range(N):
        p_code = 0.70 * q_lat_free[h_star, A_star[i]] + 0.06
        p_code /= p_code.sum()
        readout[i] = int(rng.choice(5, p=p_code))

    return dict(
        xyz=x_all[:, 3, :, :].astype(np.float64).copy(),
        history=x_all[:, :3, :, :].astype(np.float64).copy(),
        kinds=kinds.astype(np.int64).copy(),
        graph=graph.astype(np.int64).copy(),
        pocket=pocket.astype(np.float64).copy(),
        prior=prior.astype(np.float64).copy(),
        dwell=dwell.astype(np.float64).copy(),
        time=np.array(t, dtype=np.float64),
        scale=np.array(scale, dtype=np.float64),
        obs=obs.astype(np.float64),
        simplex=simplex.astype(np.float64),
        restraint=restraint.astype(np.float64),
        sd=sd.astype(np.float64),
        readout=readout.astype(np.int64),
    )


def _build_scaffold(rng: np.random.Generator, N: int, L: int, disconnected_zero_bonds: bool = False):
    pos_base = np.zeros((L, 3), dtype=np.float64)
    graph = np.zeros((L, L), dtype=np.int64)
    kinds = np.zeros(L, dtype=np.int64)
    n_core = L - N

    core_pos = np.zeros((n_core, 3), dtype=np.float64)
    for k in range(1, n_core):
        parent = k - 1 if (k < 6 or rng.random() < 0.7) else int(rng.integers(0, k))
        for _ in range(50):
            dv = rng.normal(size=3)
            dv /= np.linalg.norm(dv) + 1e-12
            cand = core_pos[parent] + dv * rng.uniform(1.36, 1.54)
            if np.all(np.linalg.norm(core_pos[:k] - cand, axis=1) > 1.15):
                core_pos[k] = cand
                graph[N + parent, N + k] = graph[N + k, N + parent] = 1
                break
        else:
            core_pos[k] = core_pos[parent] + np.array([1.45, 0.0, 0.0]) + rng.normal(0, 0.2, 3)
            graph[N + parent, N + k] = graph[N + k, N + parent] = 1
    pos_base[N:] = core_pos
    kinds[N:] = rng.choice(13, size=n_core, p=TYPE_PROBS)

    sites = []
    site_anchors = []
    site_axes = []

    if disconnected_zero_bonds:
        for a in range(N):
            anc = N + (a % n_core)
            dv = rng.normal(size=3)
            dv /= np.linalg.norm(dv) + 1e-12
            for _ in range(50):
                dv = rng.normal(size=3)
                dv /= np.linalg.norm(dv) + 1e-12
                cand = pos_base[anc] + dv * rng.uniform(1.32, 1.52)
                existing = np.vstack([pos_base[N:], pos_base[:a]]) if a > 0 else pos_base[N:]
                if np.all(np.linalg.norm(existing - cand, axis=1) > 1.05):
                    pos_base[a] = cand
                    break
            else:
                pos_base[a] = pos_base[anc] + np.array([0.0, 1.45, 0.0]) + rng.normal(0, 0.25, 3)
            graph[anc, a] = graph[a, anc] = 1
            sites.append([a])
            site_anchors.append(anc)
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax) + 1e-12
            site_axes.append(ax)
        return pos_base, graph, kinds, sites, site_anchors, site_axes

    anchor_core = N
    anchor_pt = pos_base[anchor_core]
    d0 = np.array([1.0, 0.0, 0.0])
    u0 = np.array([0.0, 1.0, 0.0])
    topo = rng.random()

    if N >= 5 and topo < 0.45:
        rn = 5 if (N == 5 or rng.random() < 0.50) else 6
        rad = 1.40 if rn == 6 else 1.19
        center = anchor_pt + d0 * (1.46 + rad)
        pts = build_ring(center, -d0, u0, rn, rad)
        for k in range(rn):
            pos_base[k] = pts[k]
            graph[k, (k + 1) % rn] = graph[(k + 1) % rn, k] = 1
        graph[anchor_core, 0] = graph[0, anchor_core] = 1
        site0 = list(range(rn))
        rem = N - rn
        if rem > 0 and rng.random() < 0.70:
            for ex in range(rem):
                a = rn + ex
                host = 1 + (ex * 2) % (rn - 1)
                out_dir = pos_base[host] - center
                out_dir /= np.linalg.norm(out_dir) + 1e-12
                pos_base[a] = pos_base[host] + out_dir * rng.uniform(1.30, 1.50)
                graph[host, a] = graph[a, host] = 1
                site0.append(a)
            sites.append(site0)
            site_anchors.append(anchor_core)
            site_axes.append(d0)
        else:
            sites.append(site0)
            site_anchors.append(anchor_core)
            site_axes.append(d0)
            if rem > 0:
                anc2 = N + min(n_core - 1, max(3, n_core // 2))
                d2 = rng.normal(size=3)
                d2 /= np.linalg.norm(d2) + 1e-12
                site2 = list(range(rn, N))
                for k, a in enumerate(site2):
                    parent = anc2 if k == 0 else site2[k - 1]
                    pos_base[a] = pos_base[parent] + d2 * rng.uniform(1.32, 1.50) + rng.normal(0, 0.2, 3)
                    graph[parent, a] = graph[a, parent] = 1
                sites.append(site2)
                site_anchors.append(anc2)
                site_axes.append(d2)
    else:
        n_sites = 2 if (N >= 6 and rng.random() < 0.28) else 1
        cut = N if n_sites == 1 else int(rng.integers(2, N))
        parts = [list(range(0, cut))] + ([list(range(cut, N))] if n_sites == 2 else [])
        for si, site in enumerate(parts):
            anc = N + (0 if si == 0 else min(n_core - 1, max(3, n_core // 2)))
            ax = rng.normal(size=3)
            ax /= np.linalg.norm(ax) + 1e-12
            for k, a in enumerate(site):
                parent = anc if k == 0 else site[k - 1 if rng.random() < 0.45 else int(rng.integers(0, k))]
                for _ in range(40):
                    dv = rng.normal(size=3)
                    dv /= np.linalg.norm(dv) + 1e-12
                    cand = pos_base[parent] + dv * rng.uniform(1.30, 1.52)
                    existing = np.vstack([pos_base[N:], pos_base[:a]]) if a > 0 else pos_base[N:]
                    if np.all(np.linalg.norm(existing - cand, axis=1) > 1.05):
                        pos_base[a] = cand
                        break
                else:
                    pos_base[a] = pos_base[parent] + ax * 1.44 + rng.normal(0, 0.2, 3)
                graph[parent, a] = graph[a, parent] = 1
            sites.append(site)
            site_anchors.append(anc)
            site_axes.append(ax)

    return pos_base, graph, kinds, sites, site_anchors, site_axes


def generate_regime_case(rng: np.random.Generator, regime: int):
    # Mix of sizes N in 4..11 (including N=10,11 for bitmask DP complexity)
    N = int(rng.choice([4, 5, 6, 7, 8, 9, 10, 11], p=[0.07, 0.17, 0.24, 0.23, 0.15, 0.08, 0.04, 0.02]))
    L = int(rng.integers(max(N + 8, 18), 62))
    # Weighted toward H=4,5 (rich multi-conformation ensembles with smooth endpoint interpolation)
    H = int(rng.choice([2, 3, 4, 5], p=[0.04, 0.16, 0.42, 0.38]))
    P = int(rng.integers(8, 21))

    pos_base, graph, kinds, sites, site_anchors, site_axes = _build_scaffold(rng, N, L)
    palette = rng.choice(13, size=min(N, int(rng.integers(5, 10))), replace=False, p=TYPE_PROBS)
    kinds[:N] = rng.choice(palette, size=N)

    # Pure rigid-bond dihedral torsion across H trajectories & 4 epochs:
    # Coherent 1D endpoint torsional pathway (low-rank X & R) + distinct early-epoch kinetics (strong F)
    x_all = np.broadcast_to(pos_base[None, None, :, :], (H, 4, L, 3)).copy()
    hi_res = rng.random() < 0.49
    base_ends = np.linspace(-0.22, 0.22, H) if (H > 1 and hi_res) else (np.linspace(-0.40, 0.40, H) if H > 1 else np.array([0.0]))
    for h in range(H):
        for s_idx, site in enumerate(sites):
            anc = pos_base[site_anchors[s_idx]]
            ax = site_axes[s_idx]
            th_end = base_ends[h] + rng.normal(0.0, 0.02)
            sign = 1.0 if (h % 2 == 0) else -1.0
            th_0 = th_end + sign * rng.uniform(1.05, 2.15)
            th_1 = 0.65 * th_0 + 0.35 * th_end + rng.normal(0.0, 0.20)
            th_2 = 0.25 * th_0 + 0.75 * th_end + rng.normal(0.0, 0.13)
            for e, ang in enumerate([th_0, th_1, th_2, th_end]):
                x_all[h, e, site, :] = rodrigues_rotate(x_all[h, e, site, :], anc, ax, ang)

    free_pts = x_all[:, :, :N, :].reshape(-1, 3)
    pocket = np.zeros((P, 3), dtype=np.float64)
    for p in range(P):
        ref = free_pts[int(rng.integers(0, len(free_pts)))]
        dv = rng.normal(size=3)
        dv /= np.linalg.norm(dv) + 1e-12
        pocket[p] = ref + dv * rng.uniform(2.8, 4.4)

    Rmat = random_rotation(rng)
    shift = rng.uniform(-24.0, 24.0, size=3)
    x_all = x_all @ Rmat.T + shift
    pocket = pocket @ Rmat.T + shift

    perm_idx = rng.permutation(N)
    x_all[:, :, :N, :] = x_all[:, :, perm_idx, :]
    kinds[:N] = kinds[perm_idx]
    G_new = graph.copy()
    G_new[:N, :N] = graph[np.ix_(perm_idx, perm_idx)]
    G_new[:N, N:] = graph[perm_idx, N:]
    G_new[N:, :N] = graph[N:, perm_idx]
    graph = G_new

    if np.max(np.abs(x_all)) >= 95.0 or np.max(np.abs(pocket)) >= 95.0:
        return None
    for h in range(H):
        for e in range(4):
            d = np.linalg.norm(x_all[h, e, :, None, :] - x_all[h, e, None, :, :], axis=-1)
            np.fill_diagonal(d, 10.0)
            if np.min(d) < 0.35:
                return None

    # Four distinct kinetic timing regimes
    if regime == 0:
        dwell = rng.dirichlet([20.0, 7.0, 3.0, 2.0])
    elif regime == 1:
        dwell = rng.dirichlet([10.0, 10.0, 10.0, 10.0])
    elif regime == 2:
        dwell = rng.dirichlet([2.0, 3.0, 7.0, 20.0])
    else:
        dwell = (
            rng.dirichlet([16.0, 2.0, 2.0, 16.0])
            if rng.random() < 0.5
            else rng.dirichlet([2.0, 16.0, 16.0, 2.0])
        )

    prior = rng.dirichlet(np.full(H, 8.0))
    # Natural two-component experimental resolution mixture spanning full CONTRACT [0.04, 0.32] & [1.5, 4.0]
    if hi_res:
        t = float(rng.uniform(0.24, 0.318))
        scale = float(rng.uniform(1.50, 1.82))
        sd = rng.uniform(0.18, 0.42, size=(N - 1,))
    else:
        t = float(rng.uniform(0.042, 0.155))
        scale = float(rng.uniform(1.55, 2.45)) if rng.random() < 0.88 else float(rng.uniform(2.45, 3.85))
        sd = rng.uniform(0.45, 0.95, size=(N - 1,))

    return sample_observations(rng, x_all, kinds, graph, pocket, prior, dwell, t, scale, sd, N)


def generate_boundary_suite(seed: int = 99123456):
    """20 adversarial boundary, edge-dimension, and numerical-stability cases."""
    rng = np.random.default_rng(seed)
    cases = []

    def make_custom(
        name, N, L, H, P, t, scale, sd_range, dwell=None, prior=None,
        disconnected_zero_bonds=False, dup_traj=False, distant_pocket=False,
        tiny_simplex=False, negative_restraint=False, tight_single=False,
        large_shift=None, all_13_types=False, chiral_pair=False,
    ):
        for _ in range(200):
            pos_base, graph, kinds, sites, site_anchors, site_axes = _build_scaffold(
                rng, N, L, disconnected_zero_bonds=disconnected_zero_bonds
            )
            if all_13_types:
                kinds[:min(N, 13)] = np.arange(min(N, 13), dtype=np.int64)
                if L > N:
                    for k in range(L - N):
                        kinds[N + k] = (N + k) % 13
            else:
                kinds[:N] = rng.choice(13, size=N, p=TYPE_PROBS)

            x_all = np.broadcast_to(pos_base[None, None, :, :], (H, 4, L, 3)).copy()
            for h in range(H):
                if dup_traj and h == 1:
                    x_all[1] = x_all[0].copy()
                    continue
                for s_idx, site in enumerate(sites):
                    anc = pos_base[site_anchors[s_idx]]
                    ax = site_axes[s_idx]
                    th_end = (-0.35 if (chiral_pair and h == 0) else (0.35 if (chiral_pair and h == 1) else rng.uniform(-0.3, 0.3)))
                    th_0 = th_end + (1.4 if h % 2 == 0 else -1.4)
                    th_1 = 0.65 * th_0 + 0.35 * th_end
                    th_2 = 0.25 * th_0 + 0.75 * th_end
                    for e, ang in enumerate([th_0, th_1, th_2, th_end]):
                        x_all[h, e, site, :] = rodrigues_rotate(x_all[h, e, site, :], anc, ax, ang)

            free_pts = x_all[:, :, :N, :].reshape(-1, 3)
            if distant_pocket:
                pocket = np.array([[55.0 + 1.5 * p, -55.0, 50.0] for p in range(P)], dtype=np.float64)
            else:
                pocket = np.zeros((P, 3), dtype=np.float64)
                for p in range(P):
                    ref = free_pts[int(rng.integers(0, len(free_pts)))]
                    dv = rng.normal(size=3)
                    dv /= np.linalg.norm(dv) + 1e-12
                    pocket[p] = ref + dv * rng.uniform(2.8, 4.5)

            if large_shift is not None:
                shift = np.array(large_shift, dtype=np.float64)
                # Center x_all first so shifted coords stay < 95 Å
                ctr = np.mean(x_all[0, 3], axis=0)
                x_all = x_all - ctr + shift
                pocket = pocket - ctr + shift
            else:
                Rmat = random_rotation(rng)
                shift = rng.uniform(-18.0, 18.0, size=3)
                x_all = x_all @ Rmat.T + shift
                pocket = pocket @ Rmat.T + shift

            if np.max(np.abs(x_all)) >= 98.0 or np.max(np.abs(pocket)) >= 98.0:
                continue
            ok_sep = True
            for h in range(H):
                for e in range(4):
                    d = np.linalg.norm(x_all[h, e, :, None, :] - x_all[h, e, None, :, :], axis=-1)
                    np.fill_diagonal(d, 10.0)
                    if np.min(d) < 0.30:
                        ok_sep = False
                        break
                if not ok_sep:
                    break
            if not ok_sep:
                continue

            pr = np.asarray(prior, dtype=np.float64) if prior is not None else rng.dirichlet(np.full(H, 5.0))
            pr = pr / pr.sum()
            dw = np.asarray(dwell, dtype=np.float64) if dwell is not None else rng.dirichlet([8.0, 8.0, 8.0, 8.0])
            dw = dw / dw.sum()
            sd_arr = rng.uniform(sd_range[0], sd_range[1], size=(N - 1,))

            z_ov = None
            simp_ov = None
            h_s = 0
            A_s = rng.permutation(N)
            if negative_restraint:
                sd_arr = np.full(N - 1, 3.5, dtype=np.float64)
                z_ov = np.full(N - 1, -2.35, dtype=np.float64)
            elif tight_single:
                sd_arr = np.full(N - 1, 0.04, dtype=np.float64)
                z_ov = np.full(N - 1, 2.42, dtype=np.float64)
            if tiny_simplex:
                simp_ov = np.full((N, 13), 1e-220, dtype=np.float64)
                for i in range(N):
                    k_true = int(kinds[A_s[i]])
                    k_alt = (k_true + 1) % 13
                    simp_ov[i, k_true] = 0.85
                    simp_ov[i, k_alt] = 0.15 - 11 * 1e-220
                    simp_ov[i] /= simp_ov[i].sum()

            case = sample_observations(
                rng, x_all, kinds, graph, pocket, pr, dw, t, scale, sd_arr, N,
                h_star=h_s, A_star=A_s, z_override=z_ov, simplex_override=simp_ov,
            )
            return name, case
        raise RuntimeError(f"Failed to construct boundary case {name}")

    cases.append(make_custom("B01_min_dims_N2_L3_H1_P1", 2, 3, 1, 1, 0.15, 2.0, (0.3, 0.5)))
    cases.append(make_custom("B02_N2_maxH5_maxP24", 2, 10, 5, 24, 0.18, 2.2, (0.3, 0.6)))
    cases.append(make_custom("B03_max_all_N14_L80_H5_P24", 14, 80, 5, 24, 0.22, 1.8, (0.14, 0.24)))
    cases.append(make_custom("B04_N14_L22_H2_P8", 14, 22, 2, 8, 0.20, 2.0, (0.18, 0.30)))
    cases.append(make_custom("B05_N13_L45_H3_P14", 13, 45, 3, 14, 0.19, 2.1, (0.20, 0.35)))
    cases.append(make_custom("B06_zero_free_bonds_disconnected", 7, 24, 3, 8, 0.14, 2.2, (0.35, 0.60), disconnected_zero_bonds=True))
    cases.append(make_custom("B07_duplicate_trajectories_distinct_prior", 6, 20, 3, 10, 0.16, 2.3, (0.35, 0.55), prior=[0.20, 0.65, 0.15], dup_traj=True))
    cases.append(make_custom("B08_tiny_positive_simplex_1e-220", 6, 22, 3, 8, 0.12, 2.1, (0.35, 0.55), tiny_simplex=True))
    cases.append(make_custom("B09_distant_pocket_zero_lambda", 6, 20, 3, 8, 0.15, 2.0, (0.35, 0.55), distant_pocket=True))
    cases.append(make_custom("B10_time_lower_bound_0.04_scale_1.5", 7, 24, 3, 10, 0.04, 1.5, (0.30, 0.55)))
    cases.append(make_custom("B11_time_upper_bound_0.32_scale_4.0", 7, 24, 3, 10, 0.32, 4.0, (0.35, 0.65)))
    cases.append(make_custom("B12_tight_restraint_boundary_z2.42", 7, 22, 3, 10, 0.18, 2.2, (0.04, 0.04), tight_single=True))
    cases.append(make_custom("B13_negative_signed_restraint", 5, 18, 2, 8, 0.15, 2.2, (3.5, 3.5), negative_restraint=True))
    cases.append(make_custom("B14_extreme_early_dwell_0.97", 6, 20, 4, 10, 0.14, 2.0, (0.30, 0.55), dwell=[0.97, 0.01, 0.01, 0.01]))
    cases.append(make_custom("B15_extreme_late_dwell_0.97", 6, 20, 4, 10, 0.14, 2.0, (0.30, 0.55), dwell=[0.01, 0.01, 0.01, 0.97]))
    cases.append(make_custom("B16_large_frame_offset_80A", 6, 22, 3, 10, 0.15, 2.1, (0.32, 0.55), large_shift=[78.0, -76.0, 74.0]))
    cases.append(make_custom("B17_chiral_enantiomer_trajectories", 7, 24, 2, 12, 0.14, 2.2, (0.35, 0.55), chiral_pair=True))
    cases.append(make_custom("B18_extreme_prior_skew", 6, 20, 4, 10, 0.16, 2.2, (0.35, 0.55), prior=[0.997, 0.001, 0.001, 0.001]))
    cases.append(make_custom("B19_all_13_atom_types_N13", 13, 30, 2, 10, 0.22, 2.0, (0.18, 0.28), all_13_types=True))
    cases.append(make_custom("B20_N12_H4_P20_dense", 12, 50, 4, 20, 0.20, 2.0, (0.20, 0.32)))

    return cases


def generate_full_suite(seed: int = 2026123001, per_regime: int = 768):
    """Build 4 x per_regime shuffled cases + metadata + 20 boundary cases."""
    rng = np.random.default_rng(seed)
    all_items = []
    for reg in range(4):
        done = 0
        while done < per_regime:
            case = generate_regime_case(rng, reg)
            if case is None:
                continue
            all_items.append((f"R{reg}_{done:04d}", reg, case))
            done += 1

    # Shuffle deterministically across all 4 regimes
    order = rng.permutation(len(all_items))
    shuffled_items = [all_items[i] for i in order]

    # Pick 24 replay indices (6 per regime, spanning varied N) in reverse relative order
    replay_indices = []
    for reg in range(4):
        reg_positions = [idx for idx, (_, r, _) in enumerate(shuffled_items) if r == reg]
        # Pick 6 evenly spaced positions across the shuffled stream
        chosen = [reg_positions[(k * len(reg_positions)) // 6 + 17] for k in range(6)]
        replay_indices.extend(chosen)
    # Sort ascending by main stream index, then reverse for replay!
    replay_indices = sorted(replay_indices)[::-1]

    boundary_items = generate_boundary_suite(seed=seed + 777)
    return boundary_items, shuffled_items, replay_indices
