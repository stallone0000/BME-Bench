import ctypes
import math
import numpy as np
from scipy.special import gammaln, digamma

CEILINGS = {
    "X": {"Pooled": 0.1415, "Early": 0.1285, "Balanced": 0.1450, "Late": 0.1455, "Split": 0.1530},
    "Y": {"Pooled": 0.1630, "Early": 0.1560, "Balanced": 0.1660, "Late": 0.1660, "Split": 0.1710},
    "B": {"Pooled": 0.1710, "Early": 0.1660, "Balanced": 0.1730, "Late": 0.1730, "Split": 0.1790},
    "R": {"Pooled": 0.1545, "Early": 0.1450, "Balanced": 0.1580, "Late": 0.1570, "Split": 0.1650},
    "F": {"Pooled": 0.0845, "Early": 0.0855, "Balanced": 0.0850, "Late": 0.0725, "Split": 0.0975},
}

REGIMES = ("Early", "Balanced", "Late", "Split")


def load_dp_lib(so_path):
    lib = ctypes.CDLL(so_path)
    lib.exact_dp_traj.argtypes = [
        ctypes.c_int,
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_uint8),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
        ctypes.POINTER(ctypes.c_double),
    ]
    lib.exact_dp_traj.restype = ctypes.c_int
    return lib


def compute_contacts_and_J(xyz, history, pocket, dwell):
    H, L, _ = xyz.shape
    Xall = np.concatenate([history, xyz[:, None, :, :]], axis=1)
    diff = Xall[:, :, :, None, :] - pocket[None, None, None, :, :]
    dist = np.linalg.norm(diff, axis=-1)
    C = np.exp(-0.5 * (dist - 3.5) ** 2)
    lam = C.sum(axis=-1)
    S = np.ones((H, 5, L), dtype=np.float64)
    for e in range(4):
        S[:, e + 1, :] = S[:, e, :] * np.exp(-dwell[e] * lam[:, e, :])
    dS = S[:, :4, :] - S[:, 1:, :]
    ratio = np.zeros_like(lam)
    nz = lam > 0.0
    ratio[nz] = dS[nz] / lam[nz]
    J = C * ratio[..., None]
    P_lat = np.empty((H, L, 5), dtype=np.float64)
    P_lat[:, :, :4] = np.transpose(dS, (0, 2, 1))
    P_lat[:, :, 4] = S[:, 4, :]
    return Xall, C, J, S[:, 4, :], P_lat


def compute_deff(Xall, N, dwell):
    H = Xall.shape[0]
    Xf = Xall[:, :, :N, :]
    diff = Xf[:, :, :, None, :] - Xf[:, :, None, :, :]
    dist2 = np.sum(diff * diff, axis=-1)
    eye = np.eye(N, dtype=bool)[None, None, :, :]
    dist2 = np.where(eye, 1.0, np.maximum(dist2, 1e-18))
    inv6 = dist2 ** (-3.0)
    wsum = np.einsum("e,heab->hab", dwell, inv6)
    deff = wsum ** (-1.0 / 6.0)
    for h in range(H):
        np.fill_diagonal(deff[h], 0.0)
    return deff


def solve_exact_calibrated(lib, case, O, Q):
    xyz = case["xyz"]
    history = case["history"]
    kinds = case["kinds"]
    graph = case["graph"]
    pocket = case["pocket"]
    prior = case["prior"]
    dwell = case["dwell"]
    t = float(case["time"])
    scale = float(case["scale"])
    restraint = case["restraint"]
    sd = case["sd"]
    readout = case["readout"]

    H = xyz.shape[0]
    N = O.shape[0]
    v = 0.009 ** t

    Xall, C, J, _, P_lat = compute_contacts_and_J(xyz, history, pocket, dwell)
    deff = compute_deff(Xall, N, dwell)

    P_ro = 0.70 * P_lat[:, :N, :] + 0.06
    log_ro = np.log(P_ro)
    pos_mean = (1.0 - v) * xyz[:, :N, :] / scale
    logQ = np.log(np.maximum(Q, 1e-300))
    kf = kinds[:N]
    type_ll = (1.0 - v) * logQ[:, kf]
    G = np.ascontiguousarray(graph[:N, :N], dtype=np.uint8)

    logZ_h = np.full(H, -1e300, dtype=np.float64)
    mass_h = np.zeros((H, N, N), dtype=np.float64)
    bonds_h = np.zeros((H, N, N), dtype=np.float64)

    for h in range(H):
        diff_pos = O[:, None, :] - pos_mean[h][None, :, :]
        pos_ll = -0.5 / v * np.sum(diff_pos * diff_pos, axis=-1)
        ro_ll = log_ro[h][:, readout].T
        unary = np.ascontiguousarray(pos_ll + type_ll + ro_ll, dtype=np.float64)

        res = (restraint[:, None, None] - deff[h][None, :, :]) / sd[:, None, None]
        pok = (np.abs(res) <= 2.5).astype(np.uint8)
        for i in range(N - 1):
            np.fill_diagonal(pok[i], 0)
        pll = -0.5 * res * res
        pok = np.ascontiguousarray(pok, dtype=np.uint8)
        pll = np.ascontiguousarray(pll, dtype=np.float64)

        lz = ctypes.c_double(0.0)
        mh = np.zeros((N, N), dtype=np.float64)
        bh = np.zeros((N, N), dtype=np.float64)
        ok = lib.exact_dp_traj(
            N,
            unary.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            G.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            ctypes.byref(lz),
            mh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        )
        if ok:
            logZ_h[h] = math.log(prior[h]) + lz.value
            mass_h[h] = mh
            bonds_h[h] = bh

    mmax = float(np.max(logZ_h))
    w = np.exp(logZ_h - mmax)
    w /= np.sum(w)
    M = mass_h * w[:, None, None]
    muB = np.einsum("h,hij->ij", w, bonds_h)
    return M, muB, C, J, deff


def dirichlet_kl(a1, a2):
    s1 = a1.sum(axis=-1)
    s2 = a2.sum(axis=-1)
    t1 = gammaln(s1) - gammaln(s2)
    t2 = gammaln(a2).sum(axis=-1) - gammaln(a1).sum(axis=-1)
    t3 = np.sum((a1 - a2) * (digamma(a1) - digamma(s1)[..., None]), axis=-1)
    return t1 + t2 + t3


def score_drifted_case(case, M, muB, C, J, mass, bonds, poses, labels):
    N = mass.shape[1]
    P = case["pocket"].shape[0]
    kf = case["kinds"][:N]
    G = case["graph"][:N, :N].astype(np.float64)
    xf = case["xyz"][:, :N, :]
    Cf = C[:, 3, :N, :]
    Jf = J[:, :, :N, :]

    Y_atom = np.zeros((N, 13), dtype=np.float64)
    Y_atom[np.arange(N), kf] = 1.0

    # Coordinate X
    muX = np.einsum("hia,hac->ic", M, xf)
    dX = np.einsum("hia,hac->ic", mass, xf)
    pX = np.mean(xf[poses[:, None], labels], axis=0)
    LX_p = float(np.sum((pX - muX) ** 2))
    LX_d = float(np.sum((dX - muX) ** 2))
    EX2 = float(np.einsum("hia,hac,hac->", M, xf, xf))
    VX = max(1e-8, EX2 - float(np.sum(muX ** 2)))

    # Type Y (Dirichlet KL without renormalization)
    muY = M.sum(axis=0) @ Y_atom
    dY = mass.sum(axis=0) @ Y_atom
    pY = np.mean(Y_atom[labels], axis=0)
    a_mu = 0.64 * muY + 0.36 / 13.0
    a_d = 0.64 * dY + 0.36 / 13.0
    a_p = 0.64 * pY + 0.36 / 13.0
    LY_p = float(np.sum(dirichlet_kl(a_p, a_mu)))
    LY_d = float(np.sum(dirichlet_kl(a_d, a_mu)))
    a_ek = 0.64 * np.eye(13, dtype=np.float64) + 0.36 / 13.0
    VY = max(1e-8, float(np.sum(muY * dirichlet_kl(a_ek[None, :, :], a_mu[:, None, :]))))

    # Bond B
    pB = np.mean(G[labels[:, :, None], labels[:, None, :]], axis=0)
    LB_p = float(np.sum((pB - muB) ** 2))
    LB_d = float(np.sum((bonds - muB) ** 2))
    VB = max(1e-8, float(np.sum(muB * (1.0 - muB))))

    # Contact R
    muR = np.einsum("hia,hap->ip", M, Cf)
    dR = np.einsum("hia,hap->ip", mass, Cf)
    pR = np.mean(Cf[poses[:, None], labels], axis=0)
    LR_p = float(np.sum((pR - muR) ** 2))
    LR_d = float(np.sum((dR - muR) ** 2))
    ER2 = float(np.einsum("hia,hap,hap->", M, Cf, Cf))
    VR = max(1e-8, ER2 - float(np.sum(muR ** 2)))

    # First contact F + identity term U, W
    muF = np.zeros((N, 13, 4, P), dtype=np.float64)
    dF = np.zeros((N, 13, 4, P), dtype=np.float64)
    pF = np.zeros((N, 13, 4, P), dtype=np.float64)
    EF2 = 0.0
    for k in range(13):
        idx = np.where(kf == k)[0]
        if idx.size == 0:
            continue
        Mk = M[:, :, idx]
        mk = mass[:, :, idx]
        Jk = Jf[:, :, idx, :]
        muF[:, k, :, :] = np.einsum("hia,heap->iep", Mk, Jk)
        dF[:, k, :, :] = np.einsum("hia,heap->iep", mk, Jk)
        EF2 += float(np.einsum("hia,heap,heap->", Mk, Jk, Jk))
    for s in range(8):
        hs = int(poses[s])
        ls = labels[s]
        ks = kf[ls]
        for i in range(N):
            pF[i, ks[i], :, :] += Jf[hs, :, ls[i], :] / 8.0
    LF_p = float(np.sum((pF - muF) ** 2))
    LF_d = float(np.sum((dF - muF) ** 2))
    VF = max(1e-8, EF2 - float(np.sum(muF ** 2)))
    U_F = 0.15 * float(np.sum((mass - M) ** 2))
    W_F = 0.05 * float(np.sum(M * (1.0 - M)))

    return {
        "X": math.sqrt(max(0.0, LX_p + 3.0 * LX_d) / max(N * 0.04, VX)),
        "Y": math.sqrt(max(0.0, LY_p + 3.0 * LY_d) / max(N * 0.1, VY)),
        "B": math.sqrt(max(0.0, LB_p + 3.0 * LB_d) / max(N * 0.025, VB)),
        "R": math.sqrt(max(0.0, LR_p + 3.0 * LR_d) / max(N * 0.015, VR)),
        "F": math.sqrt(max(0.0, LF_p + 3.0 * LF_d + U_F) / max(N * 0.003, VF + W_F)),
    }


def _sample_trunc_normal(rng, n, limit=2.495):
    out = np.empty(n, dtype=np.float64)
    for i in range(n):
        while True:
            z = float(rng.normal())
            if abs(z) <= limit:
                out[i] = z
                break
    return out


def _sample_dirichlet_positive(rng, alpha):
    for _ in range(25):
        q = rng.dirichlet(alpha)
        if np.all(q > 1e-300):
            return q
    q = np.maximum(rng.dirichlet(alpha), 1e-250)
    return q / q.sum()


def _make_ligand(rng, N, L, H, P, n_sites=None, no_free_bonds=False, pocket_range=(5.0, 8.8), shift_range=(-55.0, 55.0)):
    G = np.zeros((L, L), dtype=np.int64)
    coords = np.zeros((L, 3), dtype=np.float64)
    core_idx = list(range(N, L))
    for idx_i, a in enumerate(core_idx):
        if idx_i == 0:
            coords[a] = np.zeros(3)
        else:
            parent = core_idx[int(rng.integers(max(0, idx_i - 4), idx_i))]
            G[parent, a] = G[a, parent] = 1
            for _ in range(30):
                d = rng.normal(size=3)
                d /= np.linalg.norm(d) + 1e-12
                cand = coords[parent] + d * rng.uniform(1.38, 1.54)
                if idx_i == 1 or np.min(np.linalg.norm(coords[core_idx[:idx_i]] - cand, axis=-1)) > 1.25:
                    coords[a] = cand
                    break
            else:
                coords[a] = coords[parent] + d * 1.48
            if idx_i >= 4 and rng.random() < 0.25:
                dists = np.linalg.norm(coords[core_idx[:idx_i]] - coords[a], axis=-1)
                cands = np.where((dists > 1.2) & (dists < 2.2))[0]
                if cands.size > 0 and core_idx[int(cands[0])] != parent:
                    nb = core_idx[int(cands[0])]
                    G[nb, a] = G[a, nb] = 1

    if n_sites is None:
        n_sites = 1 if rng.random() < 0.65 else 2
    site_anchors = [core_idx[int(rng.integers(0, len(core_idx)))] for _ in range(n_sites)]
    site_of = np.zeros(N, dtype=np.int64)
    for a in range(N):
        if no_free_bonds:
            s_id = a % n_sites
            site_of[a] = s_id
            parent = core_idx[a % len(core_idx)]
        else:
            s_id = int(a * n_sites // N)
            site_of[a] = s_id
            prev_in_site = [u for u in range(a) if site_of[u] == s_id]
            parent = site_anchors[s_id] if not prev_in_site else prev_in_site[int(rng.integers(max(0, len(prev_in_site) - 3), len(prev_in_site)))]
        G[parent, a] = G[a, parent] = 1
        existing = core_idx + list(range(a))
        for _ in range(40):
            d = rng.normal(size=3)
            d /= np.linalg.norm(d) + 1e-12
            cand = coords[parent] + d * rng.uniform(1.38, 1.56)
            if np.min(np.linalg.norm(coords[existing] - cand, axis=-1)) > 1.22:
                coords[a] = cand
                break
        else:
            coords[a] = coords[parent] + d * 1.48
        if (not no_free_bonds) and len(prev_in_site) >= 3 and rng.random() < 0.30:
            dists = np.linalg.norm(coords[prev_in_site] - coords[a], axis=-1)
            cands = np.where((dists > 1.2) & (dists < 2.4))[0]
            if cands.size > 0 and prev_in_site[int(cands[0])] != parent:
                nb = prev_in_site[int(cands[0])]
                G[nb, a] = G[a, nb] = 1

    coords += rng.uniform(shift_range[0], shift_range[1], size=3)
    Xall = np.repeat(np.repeat(coords[None, None, :, :], H, axis=0), 4, axis=1)

    for h in range(H):
        for s_id in range(n_sites):
            members = np.where(site_of == s_id)[0]
            if members.size == 0:
                continue
            anchor = coords[site_anchors[s_id]]
            axis = rng.normal(size=3)
            axis /= np.linalg.norm(axis) + 1e-12
            base_ang = rng.uniform(-0.85, 0.85) if h > 0 else 0.0
            ep_ang = rng.uniform(-0.45, 0.45)
            ep_trans = rng.normal(0.0, 0.45, size=3)
            conf_trans = rng.normal(0.0, 0.70, size=3) if h > 0 else np.zeros(3)
            for e in range(4):
                theta = base_ang + (e - 1.5) * ep_ang
                c, s_val = math.cos(theta), math.sin(theta)
                K_mat = np.array([[0.0, -axis[2], axis[1]], [axis[2], 0.0, -axis[0]], [-axis[1], axis[0], 0.0]])
                R = np.eye(3) + s_val * K_mat + (1.0 - c) * (K_mat @ K_mat)
                rel = coords[members] - anchor
                Xall[h, e, members] = anchor + rel @ R.T + conf_trans + (e / 3.0) * ep_trans + rng.normal(0.0, 0.08, size=rel.shape)

    # Ensure strictly positive separation and coordinates strictly within (-99, 99) A
    Xall = np.clip(Xall, -98.0, 98.0)
    for h in range(H):
        for e in range(4):
            fr = Xall[h, e]
            d = np.linalg.norm(fr[:, None, :] - fr[None, :, :], axis=-1)
            np.fill_diagonal(d, 10.0)
            if np.min(d) < 0.25:
                Xall[h, e, :N] += rng.normal(0.0, 0.25, size=(N, 3))
            Xall[h, e] = np.clip(Xall[h, e], -98.5, 98.5)

    perm_free = rng.permutation(N)
    Xall[:, :, :N, :] = Xall[:, :, perm_free, :]
    full_perm = np.concatenate([perm_free, np.arange(N, L)])
    G = G[np.ix_(full_perm, full_perm)]

    probs = np.array([0.04, 0.24, 0.20, 0.10, 0.08, 0.14, 0.03, 0.05, 0.02, 0.01, 0.04, 0.01, 0.04])
    probs /= probs.sum()
    kinds = rng.choice(13, size=L, p=probs).astype(np.int64)

    center = np.mean(Xall[:, :, :N, :], axis=(0, 1, 2))
    pocket = np.zeros((P, 3), dtype=np.float64)
    for p in range(P):
        for _ in range(30):
            a_ref = int(rng.integers(0, N))
            h_ref = int(rng.integers(0, H))
            e_ref = int(rng.integers(0, 4))
            outward = Xall[h_ref, e_ref, a_ref] - center + rng.normal(0.0, 2.0, size=3)
            outward /= np.linalg.norm(outward) + 1e-12
            cand = Xall[h_ref, e_ref, a_ref] + outward * rng.uniform(pocket_range[0], pocket_range[1])
            if p == 0 or np.min(np.linalg.norm(pocket[:p] - cand, axis=-1)) > 2.6:
                pocket[p] = cand
                break
        else:
            pocket[p] = cand
    pocket = np.clip(pocket, -98.5, 98.5)
    return Xall, kinds, G, pocket


def _build_calibrated_obs(rng, Xall, kinds, G, pocket, prior, dwell, t, scale, sd_rest,
                          h_true=None, A_true=None, restraint_override=None, readout_override=None):
    H = Xall.shape[0]
    N = sd_rest.shape[0] + 1
    if h_true is None:
        h_true = int(rng.choice(H, p=prior))
    if A_true is None:
        A_true = rng.permutation(N)

    v = 0.009 ** t
    O = (1.0 - v) * Xall[h_true, 3, A_true] / scale + rng.normal(0.0, math.sqrt(v), size=(N, 3))
    Q = np.zeros((N, 13), dtype=np.float64)
    for i in range(N):
        alpha = np.full(13, v / 13.0, dtype=np.float64)
        alpha[kinds[A_true[i]]] += 1.0 - v
        Q[i] = _sample_dirichlet_positive(rng, alpha)

    if restraint_override is not None:
        restraint = restraint_override.astype(np.float64)
    else:
        deff = compute_deff(Xall, N, dwell)
        true_d = np.array([deff[h_true, A_true[i], A_true[i + 1]] for i in range(N - 1)], dtype=np.float64)
        restraint = true_d + sd_rest * _sample_trunc_normal(rng, N - 1)

    if readout_override is not None:
        readout = readout_override.astype(np.int64)
    else:
        _, _, _, _, P_lat = compute_contacts_and_J(Xall[:, 3], Xall[:, :3], pocket, dwell)
        readout = np.zeros(N, dtype=np.int64)
        for i in range(N):
            p_r = 0.70 * P_lat[h_true, A_true[i]] + 0.06
            p_r /= p_r.sum()
            readout[i] = int(rng.choice(5, p=p_r))

    case = dict(
        xyz=np.ascontiguousarray(Xall[:, 3], dtype=np.float64),
        history=np.ascontiguousarray(Xall[:, :3], dtype=np.float64),
        kinds=np.ascontiguousarray(kinds, dtype=np.int64),
        graph=np.ascontiguousarray(G, dtype=np.int64),
        pocket=np.ascontiguousarray(pocket, dtype=np.float64),
        prior=np.ascontiguousarray(prior, dtype=np.float64),
        dwell=np.ascontiguousarray(dwell, dtype=np.float64),
        time=np.array(t, dtype=np.float64),
        scale=np.array(scale, dtype=np.float64),
        obs=np.ascontiguousarray(O, dtype=np.float64),
        simplex=np.ascontiguousarray(Q, dtype=np.float64),
        restraint=np.ascontiguousarray(restraint, dtype=np.float64),
        sd=np.ascontiguousarray(sd_rest, dtype=np.float64),
        readout=np.ascontiguousarray(readout, dtype=np.int64),
        load=np.empty((N, 0), dtype=np.float64),
        standard=np.empty((N, 0, 16), dtype=np.float64),
        noise=np.empty((N, 0, 16), dtype=np.float64),
    )
    return case, O, Q


def generate_reference_checks(seed=236001):
    """Generate 20 adversarial calibrated reference checks spanning 6 physical/math families."""
    rng = np.random.default_rng(seed)
    checks = []

    # --- Family 1: ref_dim_bounds (3 cases) ---
    # 1a: Minimal boundary N=2, L=3, H=1, P=1, t=0.04, scale=1.5
    Xall, kinds, G, pocket = _make_ligand(rng, 2, 3, 1, 1, pocket_range=(3.2, 4.5))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.ones(1), np.array([0.25, 0.25, 0.25, 0.25]), 0.04, 1.5, np.array([0.4]))
    checks.append(("ref_dim_bounds", "dim_min_N2_L3_H1_P1", c, O, Q))

    # 1b: Maximal boundary N=14, L=80, H=5, P=24
    Xall, kinds, G, pocket = _make_ligand(rng, 14, 80, 5, 24, pocket_range=(3.5, 7.0))
    prior = np.array([0.10, 0.15, 0.20, 0.25, 0.30])
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, prior, np.array([0.15, 0.25, 0.30, 0.30]), 0.18, 2.8, rng.uniform(0.25, 0.50, size=13))
    checks.append(("ref_dim_bounds", "dim_max_N14_L80_H5_P24", c, O, Q))

    # 1c: Large high-entropy N=12, L=64, H=4, P=18
    Xall, kinds, G, pocket = _make_ligand(rng, 12, 64, 4, 18, pocket_range=(3.5, 6.5))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.25, 0.25, 0.25, 0.25]), np.array([0.40, 0.20, 0.20, 0.20]), 0.08, 3.2, rng.uniform(0.35, 0.70, size=11))
    checks.append(("ref_dim_bounds", "dim_large_N12_H4_entropy", c, O, Q))

    # --- Family 2: ref_graph_topology (3 cases) ---
    # 2a: Zero free-free bonds (all free atoms bonded only to clamped core)
    Xall, kinds, G, pocket = _make_ligand(rng, 7, 20, 3, 8, n_sites=3, no_free_bonds=True, pocket_range=(3.2, 5.5))
    assert G[:7, :7].sum() == 0
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.3, 0.5, 0.2]), np.array([0.2, 0.3, 0.3, 0.2]), 0.14, 2.4, rng.uniform(0.25, 0.50, size=6))
    checks.append(("ref_graph_topology", "topo_zero_free_bonds", c, O, Q))

    # 2b: Three disconnected free fragments
    Xall, kinds, G, pocket = _make_ligand(rng, 9, 28, 3, 10, n_sites=3, pocket_range=(3.3, 6.0))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.2, 0.3, 0.5]), np.array([0.1, 0.4, 0.4, 0.1]), 0.16, 2.6, rng.uniform(0.25, 0.50, size=8))
    checks.append(("ref_graph_topology", "topo_three_disconnected_sites", c, O, Q))

    # 2c: Dense bicyclic free graph
    Xall, kinds, G, pocket = _make_ligand(rng, 8, 22, 2, 6, n_sites=1, pocket_range=(3.4, 5.5))
    for a in range(8):
        for b in range(a + 1, min(8, a + 4)):
            G[a, b] = G[b, a] = 1
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.45, 0.55]), np.array([0.3, 0.2, 0.2, 0.3]), 0.12, 2.2, rng.uniform(0.25, 0.50, size=7))
    checks.append(("ref_graph_topology", "topo_dense_bicyclic", c, O, Q))

    # --- Family 3: ref_restraint_support (3 cases) ---
    # 3a: Knife-edge |r| = 2.495 (admissible) vs decoy at |r| = 2.505 (forbidden)
    N = 5
    Xall, kinds, G, pocket = _make_ligand(rng, N, 14, 1, 4, pocket_range=(3.5, 5.5))
    # Place atoms 0,1,2,3,4 on a line with controlled spacing
    base = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [4.502, 0.0, 0.0], [8.0, 0.0, 0.0], [12.0, 0.0, 0.0]])
    for e in range(4):
        Xall[0, e, :N] = base
    sd_k = np.array([1.0, 1.0, 1.0, 1.0])
    # For link 0: d(0,1) = 2.0, d(0,2) = 4.502. Set restraint[0] = 4.495 -> r(0,1)=2.495 (OK), r(1,2)=1.993 (OK),
    # whereas if restraint[0] = 2.000 and sd=0.2 -> d(0,1)=2.0 (r=0 OK), d(1,2)=2.502 -> r=2.51 (OUTSIDE!)
    sd_k = np.array([0.2, 0.2, 0.4, 0.4])
    rest_k = np.array([2.000, 2.502 - 0.2 * 2.495, 3.498, 4.000])
    # Link 1: d(1,2) = 2.502, rest[1] = 2.003 -> r = -2.495 (IN!), while d(0,2) = 4.502 -> r = -12.495 (OUT)
    # Better: make d(0,1)=2.0, d(1,2)=2.502, d(0,2)=4.502; set rest[0]=2.0 + 0.2*2.495 = 2.499 -> r(0,1)=+2.495 (IN!),
    # and make d(0,3)=3.001 so r(0,3) = (2.499 - 3.001)/0.2 = -2.510 (OUT!)
    base = np.array([[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [2.0, 3.001, 0.0], [0.0, 3.001, 0.0], [5.5, 3.001, 0.0]])
    for e in range(4):
        Xall[0, e, :N] = base
    sd_k = np.array([0.2, 0.2, 0.2, 0.2])
    rest_k = np.array([2.499, 3.001, 2.000, 5.500])  # A_true=[0,1,2,3,4]: link0 r=+2.495 (IN), decoy (0,3) d=3.001 -> r=-2.510 (OUT!)
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.ones(1), np.array([0.25, 0.25, 0.25, 0.25]), 0.15, 2.5, sd_k, h_true=0, A_true=np.arange(N), restraint_override=rest_k)
    checks.append(("ref_restraint_support", "support_knife_edge_2p5", c, O, Q))

    # 3b: Trajectory pruning (H=4, 2 trajectories completely infeasible under |r| <= 2.5 despite huge prior!)
    N = 6
    Xall, kinds, G, pocket = _make_ligand(rng, N, 16, 4, 5, pocket_range=(3.5, 6.0))
    # Stretch free atoms in h=0 and h=1 by 4x so NO permutation satisfies restraint
    for h_bad in (0, 1):
        Xall[h_bad, :, :N] = Xall[h_bad, :, :N] * 4.0 - 3.0 * np.mean(Xall[h_bad, :, :N], axis=(0, 1), keepdims=True)
    Xall = np.clip(Xall, -95.0, 95.0)
    prior_p = np.array([0.45, 0.40, 0.10, 0.05])
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, prior_p, np.array([0.25, 0.25, 0.25, 0.25]), 0.16, 2.5, np.full(N - 1, 0.18), h_true=2)
    checks.append(("ref_restraint_support", "support_infeasible_traj_pruned", c, O, Q))

    # 3c: Identical endpoint xyz (epoch 3), differing ONLY in epochs 0..2 r^(-6) effective distance d_eff!
    N = 6
    Xall, kinds, G, pocket = _make_ligand(rng, N, 16, 3, 5, pocket_range=(4.0, 6.5))
    # Force identical epoch 3 across all 3 trajectories
    Xall[1, 3] = Xall[0, 3].copy()
    Xall[2, 3] = Xall[0, 3].copy()
    # Scale early epochs differently across h=0,1,2 so d_eff differs strongly under early dwell!
    ctr = np.mean(Xall[0, 3, :N], axis=0)
    for e in range(3):
        Xall[0, e, :N] = ctr + 0.70 * (Xall[0, 3, :N] - ctr)
        Xall[1, e, :N] = ctr + 1.00 * (Xall[0, 3, :N] - ctr)
        Xall[2, e, :N] = ctr + 1.45 * (Xall[0, 3, :N] - ctr)
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.33, 0.34, 0.33]), np.array([0.70, 0.15, 0.10, 0.05]), 0.15, 2.5, np.full(N - 1, 0.22), h_true=0)
    checks.append(("ref_restraint_support", "support_r6_history_vs_endpoint", c, O, Q))

    # --- Family 4: ref_traj_multiplicity (2 cases) ---
    # 4a: Two IDENTICAL trajectories with unequal priors [0.2, 0.8] (must count separately!)
    Xall, kinds, G, pocket = _make_ligand(rng, 6, 16, 2, 5, pocket_range=(3.5, 6.0))
    Xall[1] = Xall[0].copy()
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.20, 0.80]), np.array([0.25, 0.25, 0.25, 0.25]), 0.15, 2.5, rng.uniform(0.25, 0.45, size=5))
    checks.append(("ref_traj_multiplicity", "mult_identical_pair_prior_ratio", c, O, Q))

    # 4b: H=5 with 2 identical + 3 distinct conformers and skewed prior
    Xall, kinds, G, pocket = _make_ligand(rng, 7, 20, 5, 7, pocket_range=(3.5, 6.0))
    Xall[4] = Xall[3].copy()
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.02, 0.03, 0.05, 0.40, 0.50]), np.array([0.2, 0.2, 0.3, 0.3]), 0.14, 2.6, rng.uniform(0.25, 0.45, size=6))
    checks.append(("ref_traj_multiplicity", "mult_H5_duplicate_and_skewed", c, O, Q))

    # --- Family 5: ref_contact_kinetics (3 cases) ---
    # 5a: Distant pocket (~55 A away -> C == 0, lambda == 0 exact underflow guard!)
    Xall, kinds, G, pocket = _make_ligand(rng, 6, 16, 2, 5, shift_range=(-10.0, 10.0))
    pocket = np.mean(Xall[:, 3, :6], axis=(0, 1)) + np.array([[55.0, 0.0, 0.0], [0.0, 55.0, 0.0], [-55.0, 0.0, 0.0], [0.0, -55.0, 0.0], [45.0, 45.0, 0.0]])
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.4, 0.6]), np.array([0.25, 0.25, 0.25, 0.25]), 0.18, 2.5, rng.uniform(0.25, 0.45, size=5), readout_override=np.array([0, 1, 2, 3, 4, 4]))
    checks.append(("ref_contact_kinetics", "kinetics_zero_lambda_guard", c, O, Q))

    # 5b: Identical xyz AND identical pairwise distances across h=0,1 (rigid translation in early epochs only -> distinguished ONLY by pocket contact readout!)
    N = 6
    Xall, kinds, G, pocket = _make_ligand(rng, N, 16, 2, 8, shift_range=(-15.0, 15.0), pocket_range=(3.2, 4.2))
    Xall[1] = Xall[0].copy()
    # Rigidly translate free atoms in epochs 0,1,2 of h=1 by +12 A (preserves ALL pairwise free-free distances d_eff identically, changes ONLY pocket contacts!)
    Xall[1, :3, :N] += np.array([12.0, 0.0, 0.0])
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.5, 0.5]), np.array([0.60, 0.20, 0.15, 0.05]), 0.16, 2.5, rng.uniform(0.25, 0.45, size=5), h_true=0)
    checks.append(("ref_contact_kinetics", "kinetics_readout_only_discrim", c, O, Q))

    # 5c: Competing pocket centers + extreme skewed dwell + noisy readout floor
    Xall, kinds, G, pocket = _make_ligand(rng, 7, 20, 3, 14, pocket_range=(3.0, 4.2))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.2, 0.5, 0.3]), np.array([0.02, 0.03, 0.05, 0.90]), 0.16, 2.4, rng.uniform(0.25, 0.45, size=6))
    checks.append(("ref_contact_kinetics", "kinetics_competing_centers_skew", c, O, Q))

    # --- Family 6: ref_bfn_extremes (6 cases) ---
    # 6a: t=0.04 (minimum t, high v=0.828)
    Xall, kinds, G, pocket = _make_ligand(rng, 8, 22, 3, 8, pocket_range=(3.5, 6.5))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.3, 0.4, 0.3]), np.array([0.25, 0.25, 0.25, 0.25]), 0.04, 2.0, rng.uniform(0.25, 0.45, size=7))
    checks.append(("ref_bfn_extremes", "bfn_min_time_0p04", c, O, Q))

    # 6b: t=0.32 (maximum t, sharp v=0.222, tiny positive Q entries)
    Xall, kinds, G, pocket = _make_ligand(rng, 8, 22, 3, 8, pocket_range=(3.5, 6.5))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.25, 0.50, 0.25]), np.array([0.35, 0.25, 0.20, 0.20]), 0.32, 3.8, rng.uniform(0.25, 0.45, size=7))
    checks.append(("ref_bfn_extremes", "bfn_max_time_0p32", c, O, Q))

    # 6c: Extreme coordinate offset near (+82, -84, +86) A and scale=4.0 (anti-recentering check!)
    Xall, kinds, G, pocket = _make_ligand(rng, 7, 18, 2, 6, shift_range=(78.0, 84.0), pocket_range=(3.5, 5.5))
    Xall[..., 1] -= 164.0
    pocket[..., 1] -= 164.0
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.4, 0.6]), np.array([0.25, 0.25, 0.25, 0.25]), 0.20, 4.0, rng.uniform(0.25, 0.45, size=6))
    checks.append(("ref_bfn_extremes", "bfn_large_origin_offset_scale4", c, O, Q))

    # 6d: All 13 atom types from typeset.py exercised in free atoms (N=13)
    Xall, kinds, G, pocket = _make_ligand(rng, 13, 28, 2, 8, pocket_range=(3.8, 6.5))
    kinds[:13] = rng.permutation(13)
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.5, 0.5]), np.array([0.25, 0.25, 0.25, 0.25]), 0.14, 2.5, rng.uniform(0.25, 0.50, size=12))
    checks.append(("ref_bfn_extremes", "bfn_all_13_types_N13", c, O, Q))

    # 6e: Symmetric two-branch ligand with repeated atom types (high permutation ambiguity)
    Xall, kinds, G, pocket = _make_ligand(rng, 8, 20, 2, 6, pocket_range=(3.8, 6.5))
    kinds[:8] = np.array([1, 1, 2, 2, 3, 3, 5, 5])
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.5, 0.5]), np.array([0.45, 0.05, 0.05, 0.45]), 0.07, 3.0, rng.uniform(0.35, 0.65, size=7))
    checks.append(("ref_bfn_extremes", "bfn_high_ambiguity_repeated_types", c, O, Q))

    # 6f: Scale=1.5 minimal scale with N=10, H=4
    Xall, kinds, G, pocket = _make_ligand(rng, 10, 30, 4, 10, pocket_range=(3.5, 6.5))
    c, O, Q = _build_calibrated_obs(rng, Xall, kinds, G, pocket, np.array([0.1, 0.2, 0.3, 0.4]), np.array([0.1, 0.2, 0.3, 0.4]), 0.24, 1.5, rng.uniform(0.20, 0.45, size=9))
    checks.append(("ref_bfn_extremes", "bfn_min_scale_1p5_N10_H4", c, O, Q))

    assert len(checks) == 20
    return checks


def generate_drifted_case(rng, regime_name):
    N = int(rng.choice([7, 8, 9, 10, 11, 12, 13, 14], p=[0.12, 0.20, 0.22, 0.20, 0.14, 0.08, 0.03, 0.01]))
    L = int(rng.integers(N + 4, min(48, N + 26)))
    H = int(rng.choice([1, 2, 3, 4, 5], p=[0.13, 0.26, 0.28, 0.22, 0.11]))
    P = int(rng.integers(6, 16))

    Xall, kinds, G, pocket = _make_ligand(rng, N, L, H, P, pocket_range=(5.0, 8.8))
    prior = rng.dirichlet(np.full(H, 1.8)) if H > 1 else np.ones(1, dtype=np.float64)
    t = float(rng.uniform(0.06, 0.21))
    scale = float(rng.uniform(1.85, 3.10))

    if regime_name == "Early":
        dwell = rng.dirichlet([15.0, 4.0, 1.2, 0.8])
        n_seg = 1 if rng.random() < 0.84 else 2
        sd_trd = float(rng.uniform(0.06, 0.08))
        sd_sns = float(rng.uniform(0.48, 0.52))
        p_miss = float(rng.uniform(0.08, 0.10))
        p_ind = float(rng.uniform(0.03, 0.042))
        p_whl = float(rng.uniform(0.025, 0.034))
        n_mult = 0.78
    elif regime_name == "Balanced":
        dwell = rng.dirichlet([5.0, 5.0, 5.0, 5.0])
        n_seg = int(rng.choice([1, 2, 3], p=[0.05, 0.82, 0.13])) if N >= 9 else int(rng.choice([1, 2], p=[0.08, 0.92]))
        sd_trd = float(rng.uniform(0.085, 0.11))
        sd_sns = float(rng.uniform(0.52, 0.58))
        p_miss = float(rng.uniform(0.105, 0.135))
        p_ind = float(rng.uniform(0.042, 0.056))
        p_whl = float(rng.uniform(0.034, 0.043))
        n_mult = 0.80
    elif regime_name == "Late":
        dwell = rng.dirichlet([0.4, 0.7, 2.0, 24.0])
        n_seg = int(rng.choice([1, 2, 3], p=[0.54, 0.41, 0.05])) if N >= 9 else int(rng.choice([1, 2], p=[0.58, 0.42]))
        sd_trd = float(rng.uniform(0.12, 0.14))
        sd_sns = float(rng.uniform(0.60, 0.65))
        p_miss = float(rng.uniform(0.095, 0.125))
        p_ind = float(rng.uniform(0.042, 0.056))
        p_whl = float(rng.uniform(0.034, 0.043))
        n_mult = 0.72
    else:  # Split
        dwell = rng.dirichlet([10.0, 0.8, 0.8, 10.0])
        n_seg = int(rng.choice([1, 2, 3], p=[0.04, 0.56, 0.40])) if N >= 9 else int(rng.choice([1, 2], p=[0.08, 0.92]))
        sd_trd = float(rng.uniform(0.095, 0.125))
        sd_sns = float(rng.uniform(0.55, 0.62))
        p_miss = float(rng.uniform(0.155, 0.18))
        p_ind = float(rng.uniform(0.058, 0.070))
        p_whl = float(rng.uniform(0.043, 0.050))
        n_mult = 0.84

    h_true = int(rng.choice(H, p=prior))
    A_true = rng.permutation(N)

    v = 0.009 ** t
    O = (1.0 - v) * Xall[h_true, 3, A_true] / scale + rng.normal(0.0, math.sqrt(v), size=(N, 3))
    Q = np.zeros((N, 13), dtype=np.float64)
    for i in range(N):
        alpha = np.full(13, v / 13.0, dtype=np.float64)
        alpha[kinds[A_true[i]]] += 1.0 - v
        Q[i] = _sample_dirichlet_positive(rng, alpha)

    deff = compute_deff(Xall, N, dwell)
    sd_rest = rng.uniform(0.16, 0.40, size=N - 1)
    true_d = np.array([deff[h_true, A_true[i], A_true[i + 1]] for i in range(N - 1)], dtype=np.float64)
    restraint = true_d + sd_rest * _sample_trunc_normal(rng, N - 1)

    _, _, _, _, P_lat = compute_contacts_and_J(Xall[:, 3], Xall[:, :3], pocket, dwell)
    readout = np.zeros(N, dtype=np.int64)
    for i in range(N):
        p_r = 0.70 * P_lat[h_true, A_true[i]] + 0.06
        p_r /= p_r.sum()
        readout[i] = int(rng.choice(5, p=p_r))

    if n_seg == 1:
        segs = [(0, N)]
    elif n_seg == 2:
        b1 = int(rng.integers(3, N - 2))
        segs = [(0, b1), (b1, N)]
    else:
        cands = [(b1, b2) for b1 in range(3, N - 5) for b2 in range(b1 + 3, N - 2)]
        b1, b2 = cands[int(rng.integers(0, len(cands)))]
        segs = [(0, b1), (b1, b2), (b2, N)]

    load = np.empty((N, 9), dtype=np.float64)
    load[:, :8] = rng.uniform(-0.78, 0.78, size=(N, 8))
    load[:, 8] = rng.uniform(-1.0, 1.0, size=N)

    mult = np.array([1.0] * 3 + [3.5] * 13, dtype=np.float64)
    D_spec = np.zeros((N, 16), dtype=np.float64)
    standard = np.zeros((N, 8, 16), dtype=np.float64)
    noise = np.zeros((N, 8, 16), dtype=np.float64)

    pos_n = float(rng.uniform(0.058, 0.110)) * n_mult
    gain_n = float(rng.uniform(2.10, 3.10)) * n_mult
    chan_noise = np.array([pos_n] * 3 + [gain_n] * 13, dtype=np.float64)

    for (a, b) in segs:
        mid = 0.5 * (a + b - 1)
        level = rng.normal(0.0, 0.78 * mult)
        trend = rng.normal(0.0, sd_trd * mult)
        sens = rng.normal(0.0, sd_sns * mult)
        for i in range(a, b):
            D_spec[i] = level + (i - mid) * trend + load[i, 8] * sens
            for j in range(8):
                mean_ij = level + (i - mid) * trend + load[i, j] * sens
                whole_bad = rng.random() < p_whl
                slot_scale = float(rng.uniform(0.45, 2.00))
                for k in range(16):
                    if rng.random() < p_miss:
                        noise[i, j, k] = 0.0
                        standard[i, j, k] = 0.0
                    else:
                        sig = chan_noise[k] * slot_scale * float(rng.uniform(0.85, 1.18))
                        ind_bad = rng.random() < p_ind
                        eff_sig = sig * (12.0 if (whole_bad or ind_bad) else 1.0)
                        noise[i, j, k] = sig
                        standard[i, j, k] = mean_ij[k] + rng.normal(0.0, eff_sig)

    obs = O + D_spec[:, :3]
    log_q_drifted = np.log(Q) + D_spec[:, 3:]
    log_q_drifted -= np.max(log_q_drifted, axis=1, keepdims=True)
    simplex = np.exp(log_q_drifted)
    simplex = np.maximum(simplex, 1e-300)
    simplex /= simplex.sum(axis=1, keepdims=True)

    case = dict(
        xyz=np.ascontiguousarray(Xall[:, 3], dtype=np.float64),
        history=np.ascontiguousarray(Xall[:, :3], dtype=np.float64),
        kinds=np.ascontiguousarray(kinds, dtype=np.int64),
        graph=np.ascontiguousarray(G, dtype=np.int64),
        pocket=np.ascontiguousarray(pocket, dtype=np.float64),
        prior=np.ascontiguousarray(prior, dtype=np.float64),
        dwell=np.ascontiguousarray(dwell, dtype=np.float64),
        time=np.array(t, dtype=np.float64),
        scale=np.array(scale, dtype=np.float64),
        obs=np.ascontiguousarray(obs, dtype=np.float64),
        simplex=np.ascontiguousarray(simplex, dtype=np.float64),
        restraint=np.ascontiguousarray(restraint, dtype=np.float64),
        sd=np.ascontiguousarray(sd_rest, dtype=np.float64),
        readout=np.ascontiguousarray(readout, dtype=np.int64),
        load=np.ascontiguousarray(load, dtype=np.float64),
        standard=np.ascontiguousarray(standard, dtype=np.float64),
        noise=np.ascontiguousarray(noise, dtype=np.float64),
    )
    return case, O, Q
