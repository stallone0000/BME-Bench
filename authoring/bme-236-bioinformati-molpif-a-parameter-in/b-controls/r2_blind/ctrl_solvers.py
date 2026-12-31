import ctypes
import math
import os
import numpy as np
from scipy.special import gammaln, digamma

_LIB = ctypes.CDLL(os.path.join(os.path.dirname(os.path.abspath(__file__)), "libctrl_dp.so"))
_LIB.exact_dp_traj_ctrl.argtypes = [
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_uint8),
    ctypes.c_int,
    ctypes.c_uint64,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_int),
]
_LIB.exact_dp_traj_ctrl.restype = ctypes.c_int


def _dir_kl(a1, a2):
    s1 = a1.sum(axis=-1)
    s2 = a2.sum(axis=-1)
    return (gammaln(s1) - gammaln(s2)) + (gammaln(a2).sum(axis=-1) - gammaln(a1).sum(axis=-1)) + np.sum(
        (a1 - a2) * (digamma(a1) - digamma(s1)[..., None]), axis=-1
    )


def _compute_contacts_J_deff(case):
    xyz = case["xyz"]
    history = case["history"]
    pocket = case["pocket"]
    dwell = case["dwell"]
    H, L, _ = xyz.shape
    N = case["obs"].shape[0]
    Xall = np.concatenate([history, xyz[:, None, :, :]], axis=1)
    diff = Xall[:, :, :N, None, :] - pocket[None, None, None, :, :]
    C = np.exp(-0.5 * (np.linalg.norm(diff, axis=-1) - 3.5) ** 2)
    lam = C.sum(axis=-1)
    S = np.ones((H, 5, N), dtype=np.float64)
    for e in range(4):
        S[:, e + 1, :] = S[:, e, :] * np.exp(-dwell[e] * lam[:, e, :])
    dS = S[:, :4, :] - S[:, 1:, :]
    ratio = np.zeros_like(lam)
    nz = lam > 0.0
    ratio[nz] = dS[nz] / lam[nz]
    J = C * ratio[..., None]
    P_lat = np.empty((H, N, 5), dtype=np.float64)
    P_lat[:, :, :4] = np.transpose(dS, (0, 2, 1))
    P_lat[:, :, 4] = S[:, 4, :]

    Xf = Xall[:, :, :N, :]
    d2 = np.sum((Xf[:, :, :, None, :] - Xf[:, :, None, :, :]) ** 2, axis=-1)
    eye = np.eye(N, dtype=bool)[None, None, :, :]
    d2 = np.where(eye, 1.0, np.maximum(d2, 1e-18))
    deff = np.einsum("e,heab->hab", dwell, d2 ** (-3.0)) ** (-1.0 / 6.0)
    for h in range(H):
        np.fill_diagonal(deff[h], 0.0)
    return C, J, P_lat, deff


def _get_partitions(N):
    parts = [[(0, N)]]
    if N >= 6:
        for b1 in range(3, N - 2):
            parts.append([(0, b1), (b1, N)])
    if N >= 9:
        for b1 in range(3, N - 5):
            for b2 in range(b1 + 3, N - 2):
                parts.append([(0, b1), (b1, b2), (b2, N)])
    return parts


def _fit_seg_em(std_seg, noise_seg, load_seg, a, b):
    m = b - a
    mid = 0.5 * (a + b - 1)
    X = np.empty((m, 8, 3), dtype=np.float64)
    X[:, :, 0] = 1.0
    X[:, :, 1] = (np.arange(a, b, dtype=np.float64) - mid)[:, None]
    X[:, :, 2] = load_seg
    Xf = X.reshape(-1, 3)
    M_obs = m * 8
    Y = std_seg.reshape(M_obs, 16)
    S = noise_seg.reshape(M_obs, 16)
    obs_m = S > 0.0
    inv_var = np.where(obs_m, 1.0 / np.maximum(S, 1e-12) ** 2, 0.0)
    log_n0 = np.where(obs_m, -0.5 * np.log(2.0 * math.pi * np.maximum(S, 1e-12) ** 2), 0.0)
    log_n1 = np.where(obs_m, log_n0 - math.log(12.0), 0.0)

    mult = np.array([1.0] * 3 + [3.5] * 13, dtype=np.float64)
    p0_base = np.array([1.0 / (0.78 ** 2), 1.0 / (0.10 ** 2), 1.0 / (0.56 ** 2)], dtype=np.float64)
    P0 = p0_base[None, :] / (mult[:, None] ** 2)
    logdet_P0 = np.sum(np.log(P0), axis=1)
    P0_diag = np.zeros((16, 3, 3), dtype=np.float64)
    P0_diag[:, 0, 0] = P0[:, 0]
    P0_diag[:, 1, 1] = P0[:, 1]
    P0_diag[:, 2, 2] = P0[:, 2]

    w = inv_var.copy()
    for _ in range(4):
        H_all = np.einsum("mk,mp,mq->kpq", w, Xf, Xf) + P0_diag
        rhs_all = np.einsum("mk,mp,mk->kp", w, Xf, Y)
        theta = np.linalg.solve(H_all, rhs_all[..., None])[..., 0]
        res = Y - Xf @ theta.T
        z = np.where(obs_m, np.abs(res) / np.maximum(S, 1e-12), 0.0)
        w = inv_var * np.where(z <= 1.5, 1.0, 1.5 / np.maximum(z, 1e-12))

    p_w, p_e = 0.036, 0.050
    for _ in range(6):
        res = Y - Xf @ theta.T
        z2 = np.where(obs_m, (res * res) * inv_var, 0.0)
        ll0 = np.where(obs_m, log_n0 - 0.5 * z2, 0.0)
        ll1 = np.where(obs_m, log_n1 - 0.5 * (z2 / 144.0), 0.0)
        a0 = ll0 + math.log(1.0 - p_e)
        a1 = ll1 + math.log(p_e)
        am = np.maximum(a0, a1)
        lmix = np.where(obs_m, am + np.log(np.exp(a0 - am) + np.exp(a1 - am)), 0.0)
        qe = np.where(obs_m, 1.0 / (1.0 + np.exp(np.clip(a0 - a1, -60.0, 60.0))), 0.0)
        L0 = np.sum(lmix, axis=1)
        L1 = np.sum(ll1, axis=1)
        b0 = L0 + math.log(1.0 - p_w)
        b1 = L1 + math.log(p_w)
        bm = np.maximum(b0, b1)
        log_lik = float(np.sum(bm + np.log(np.exp(b0 - bm) + np.exp(b1 - bm))))
        qw = 1.0 / (1.0 + np.exp(np.clip(b0 - b1, -60.0, 60.0)))
        qbad = qw[:, None] + (1.0 - qw[:, None]) * qe
        eff = np.where(obs_m, ((1.0 - qbad) + qbad / 144.0) * inv_var, 0.0)
        H_all = np.einsum("mk,mp,mq->kpq", eff, Xf, Xf) + P0_diag
        rhs_all = np.einsum("mk,mp,mk->kp", eff, Xf, Y)
        theta = np.linalg.solve(H_all, rhs_all[..., None])[..., 0]

    _, logdet_H = np.linalg.slogdet(H_all)
    quad = np.sum(P0 * (theta ** 2), axis=1)
    log_ev = log_lik + float(np.sum(-0.5 * quad + 0.5 * logdet_P0 - 0.5 * logdet_H))
    return theta, log_ev


def _estimate_drift(case, mode):
    N = case["obs"].shape[0]
    load = case["load"]
    if load.shape[1] == 0:
        return np.zeros((N, 16), dtype=np.float64)
    std = case["standard"]
    noise = case["noise"]

    if mode == "decoupled_static_drift":
        th, _ = _fit_seg_em(std, noise, load[:, :8], 0, N)
        mid = 0.5 * (N - 1)
        X = np.column_stack([np.ones(N), np.arange(N) - mid, load[:, 8]])
        return X @ th.T

    if mode == "strong_rowwise_robust":
        # Per-row robust heteroscedastic regression on the 8 standards (level + sensitivity per row, no cross-row pooling)
        D = np.zeros((N, 16), dtype=np.float64)
        mult = np.array([1.0] * 3 + [3.5] * 13, dtype=np.float64)
        P0 = np.array([1.0 / (0.78 ** 2), 1.0 / (0.56 ** 2)])[None, :] / (mult[:, None] ** 2)
        P0_d = np.zeros((16, 2, 2), dtype=np.float64)
        P0_d[:, 0, 0] = P0[:, 0]
        P0_d[:, 1, 1] = P0[:, 1]
        for i in range(N):
            Xi = np.column_stack([np.ones(8), load[i, :8]])
            Yi = std[i]
            Si = noise[i]
            om = Si > 0.0
            iv = np.where(om, 1.0 / np.maximum(Si, 1e-12) ** 2, 0.0)
            w = iv.copy()
            for it in range(7):
                H_a = np.einsum("jk,jp,jq->kpq", w, Xi, Xi) + P0_d
                r_a = np.einsum("jk,jp,jk->kp", w, Xi, Yi)
                th = np.linalg.solve(H_a, r_a[..., None])[..., 0]
                res = Yi - Xi @ th.T
                r2 = np.where(om, (res * res) * iv, 0.0)
                w = iv / (1.0 + (r2 / 10.0 if it < 3 else r2 * r2 / 65.0))
            D[i] = th @ np.array([1.0, load[i, 8]])
        return D

    if mode == "strong_segmented_wls":
        # Exact 1..3-segment DP with missing-aware WLS + Gaussian prior (no 12x contamination downweighting)
        mult = np.array([1.0] * 3 + [3.5] * 13, dtype=np.float64)
        P0 = np.array([1.0 / (0.78 ** 2), 1.0 / (0.10 ** 2), 1.0 / (0.56 ** 2)])[None, :] / (mult[:, None] ** 2)
        P0_d = np.zeros((16, 3, 3), dtype=np.float64)
        P0_d[:, 0, 0] = P0[:, 0]; P0_d[:, 1, 1] = P0[:, 1]; P0_d[:, 2, 2] = P0[:, 2]
        seg_fits = {}
        for a in range(N):
            for b in range(a + 3, N + 1):
                m = b - a; mid = 0.5 * (a + b - 1)
                X = np.empty((m, 8, 3))
                X[:, :, 0] = 1.0; X[:, :, 1] = (np.arange(a, b) - mid)[:, None]; X[:, :, 2] = load[a:b, :8]
                Xf = X.reshape(-1, 3)
                Y = std[a:b].reshape(-1, 16)
                S = noise[a:b].reshape(-1, 16)
                om = S > 0.0
                w = np.where(om, 1.0 / np.maximum(S, 1e-12) ** 2, 0.0)
                H_a = np.einsum("mk,mp,mq->kpq", w, Xf, Xf) + P0_d
                r_a = np.einsum("mk,mp,mk->kp", w, Xf, Y)
                th = np.linalg.solve(H_a, r_a[..., None])[..., 0]
                res = Y - Xf @ th.T
                chi2 = float(np.sum(np.where(om, (res * res) * w, 0.0)))
                sc = -0.5 * chi2 - 0.5 * 48.0 * math.log(max(2.0, m * 8))
                seg_fits[(a, b)] = (th, sc)
        best_p = max(_get_partitions(N), key=lambda p: sum(seg_fits[s][1] for s in p))
        D = np.zeros((N, 16), dtype=np.float64)
        for (a, b) in best_p:
            mid = 0.5 * (a + b - 1)
            xs = np.column_stack([np.ones(b - a), np.arange(a, b) - mid, load[a:b, 8]])
            D[a:b] = xs @ seg_fits[(a, b)][0].T
        return D

    if mode == "strong_em_iid_sample":
        seg_fits = {}
        for a in range(N):
            for b in range(a + 3, N + 1):
                seg_fits[(a, b)] = _fit_seg_em(std[a:b], noise[a:b], load[a:b, :8], a, b)
        parts = _get_partitions(N)
        cnts = {}
        for p in parts:
            cnts[len(p)] = cnts.get(len(p), 0) + 1
        best_p = max(parts, key=lambda p: sum(seg_fits[s][1] for s in p) - math.log(cnts[len(p)]))
        D = np.zeros((N, 16), dtype=np.float64)
        for (a, b) in best_p:
            mid = 0.5 * (a + b - 1)
            xs = np.column_stack([np.ones(b - a), np.arange(a, b) - mid, load[a:b, 8]])
            D[a:b] = xs @ seg_fits[(a, b)][0].T
        return D

    raise ValueError(mode)


def solve_interdep(case, mode):
    N = case["obs"].shape[0]
    H = case["xyz"].shape[0]
    D = _estimate_drift(case, mode)
    O = case["obs"] - D[:, :3]
    lq = np.log(np.maximum(case["simplex"], 1e-300)) - D[:, 3:]
    lq -= np.max(lq, axis=1, keepdims=True)
    Q = np.maximum(np.exp(lq), 1e-300)
    Q /= Q.sum(axis=1, keepdims=True)

    C, J, P_lat, deff = _compute_contacts_J_deff(case)
    v = 0.009 ** float(case["time"])
    scale = float(case["scale"])
    pos_mean = (1.0 - v) * case["xyz"][:, :N, :] / scale
    kf = case["kinds"][:N]
    type_ll = (1.0 - v) * np.log(np.maximum(Q, 1e-300))[:, kf]
    log_ro = np.log(0.70 * P_lat + 0.06)
    G = np.ascontiguousarray(case["graph"][:N, :N], dtype=np.uint8)
    readout = case["readout"]
    restraint = case["restraint"]
    sd = case["sd"]

    n_smp = 24 if mode != "strong_em_iid_sample" else 9
    logZ_h = np.full(H, -1e300, dtype=np.float64)
    mass_h = np.zeros((H, N, N), dtype=np.float64)
    bonds_h = np.zeros((H, N, N), dtype=np.float64)
    samples_h = []

    for h in range(H):
        diff_p = O[:, None, :] - pos_mean[h][None, :, :]
        unary = np.ascontiguousarray(-0.5 / v * np.sum(diff_p * diff_p, axis=-1) + type_ll + log_ro[h][:, readout].T, dtype=np.float64)
        res = (restraint[:, None, None] - deff[h][None, :, :]) / sd[:, None, None]
        pok = (np.abs(res) <= 2.5).astype(np.uint8)
        for i in range(N - 1):
            np.fill_diagonal(pok[i], 0)
        pll = np.ascontiguousarray(-0.5 * res * res, dtype=np.float64)
        pok = np.ascontiguousarray(pok, dtype=np.uint8)
        lz = ctypes.c_double(0.0)
        mh = np.zeros((N, N), dtype=np.float64)
        bh = np.zeros((N, N), dtype=np.float64)
        smp = np.zeros((n_smp, N), dtype=np.int32)
        ok = _LIB.exact_dp_traj_ctrl(
            N,
            unary.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            pok.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            pll.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            G.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
            n_smp,
            ctypes.c_uint64(12345 + 101 * h),
            ctypes.byref(lz),
            mh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            bh.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
            smp.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        )
        if ok:
            logZ_h[h] = math.log(case["prior"][h]) + lz.value
            mass_h[h] = mh
            bonds_h[h] = bh
            samples_h.append((h, smp))
        else:
            samples_h.append((h, None))

    mmax = float(np.max(logZ_h))
    w = np.exp(logZ_h - mmax)
    w /= np.sum(w)
    mass = mass_h * w[:, None, None]
    bonds = np.einsum("h,hij->ij", w, bonds_h)
    cache = (C, J, w, samples_h)
    return mass, bonds, cache


def solve_sample(case, contacts, mass, bonds, cache, mode):
    C, J, w_h, samples_h = cache
    N = mass.shape[1]
    H = mass.shape[0]
    P = case["pocket"].shape[0]
    kf = case["kinds"][:N]

    if mode == "strong_em_iid_sample":
        rng = np.random.default_rng(7777)
        poses = np.zeros(8, dtype=np.int64)
        labels = np.zeros((8, N), dtype=np.int64)
        cnt = [1] * H
        for s in range(8):
            h = int(rng.choice(H, p=w_h))
            arr = samples_h[h][1]
            idx = min(cnt[h], arr.shape[0] - 1)
            cnt[h] += 1
            poses[s] = h
            labels[s] = arr[idx]
        return poses, labels

    # Deterministic 5-axis herding + 1-swap over admissible candidates
    seen = set()
    cands = []
    for h, arr in samples_h:
        if arr is None:
            continue
        for row in arr:
            key = (int(h), tuple(int(x) for x in row))
            if key not in seen:
                seen.add(key)
                cands.append((int(h), np.array(row, dtype=np.int64)))
    if len(cands) == 1:
        return np.full(8, cands[0][0], dtype=np.int64), np.tile(cands[0][1], (8, 1))

    G = case["graph"][:N, :N].astype(np.float64)
    xf = case["xyz"][:, :N, :]
    Cf = contacts[:, :N, :]
    Y_atom = np.zeros((N, 13), dtype=np.float64)
    Y_atom[np.arange(N), kf] = 1.0

    tX = np.einsum("hia,hac->ic", mass, xf)
    tY = mass.sum(axis=0) @ Y_atom
    tB = bonds
    tR = np.einsum("hia,hap->ip", mass, Cf)
    tF = np.zeros((N, 13, 4, P), dtype=np.float64)
    EF2 = 0.0
    for k in range(13):
        idx = np.where(kf == k)[0]
        if idx.size == 0: continue
        tF[:, k] = np.einsum("hia,heap->iep", mass[:, :, idx], J[:, :, idx])
        EF2 += float(np.einsum("hia,heap,heap->", mass[:, :, idx], J[:, :, idx], J[:, :, idx]))

    VX = max(N * 0.04, max(1e-8, float(np.einsum("hia,hac,hac->", mass, xf, xf)) - float(np.sum(tX ** 2))))
    VR = max(N * 0.015, max(1e-8, float(np.einsum("hia,hap,hap->", mass, Cf, Cf)) - float(np.sum(tR ** 2))))
    VB = max(N * 0.025, max(1e-8, float(np.sum(np.clip(tB, 0, 1) * (1.0 - np.clip(tB, 0, 1))))))
    VF = max(N * 0.003, max(1e-8, EF2 - float(np.sum(tF ** 2))) + 0.05 * float(np.sum(np.clip(mass, 0, 1) * (1.0 - np.clip(mass, 0, 1)))))
    a_mu = 0.64 * np.clip(tY, 0, 1) + 0.36 / 13.0
    a_ek = 0.64 * np.eye(13) + 0.36 / 13.0
    VY = max(N * 0.1, max(1e-8, float(np.sum(np.clip(tY, 0, 1) * _dir_kl(a_ek[None], a_mu[:, None])))))

    wX, wY, wB, wR, wF = 1.0 / 0.1415**2, 1.0 / 0.1630**2, 1.0 / 0.1710**2, 1.0 / 0.1545**2, 1.0 / 0.0845**2
    K = len(cands)
    fX = np.empty((K, N * 3))
    fY = np.empty((K, N, 13))
    fB = np.empty((K, N * N))
    fR = np.empty((K, N * P))
    fF = np.empty((K, N * 13 * 4 * P))
    for ci, (h, perm) in enumerate(cands):
        fX[ci] = xf[h, perm].ravel()
        fY[ci] = Y_atom[perm]
        fB[ci] = G[np.ix_(perm, perm)].ravel()
        fR[ci] = Cf[h, perm].ravel()
        fc = np.zeros((N, 13, 4, P))
        ks = kf[perm]
        for i in range(N):
            fc[i, ks[i]] = J[h, :, perm[i]]
        fF[ci] = fc.ravel()

    Fl2 = np.concatenate([fX * math.sqrt(wX / VX), fB * math.sqrt(wB / VB), fR * math.sqrt(wR / VR), fF * math.sqrt(wF / VF)], axis=-1)
    Tl2 = np.concatenate([tX.ravel() * math.sqrt(wX / VX), tB.ravel() * math.sqrt(wB / VB), tR.ravel() * math.sqrt(wR / VR), tF.ravel() * math.sqrt(wF / VF)])
    dl2 = Fl2 - Tl2[None, :]

    chosen = []
    cs_l2 = np.zeros_like(Tl2)
    cs_Y = np.zeros((N, 13))
    for s in range(8):
        cl2 = cs_l2[None, :] + dl2
        e_l2 = np.sum(cl2 * cl2, axis=1) / ((s + 1) ** 2)
        pY = (cs_Y[None] + fY) / (s + 1)
        e_Y = np.sum(_dir_kl(0.64 * pY + 0.36 / 13.0, a_mu[None]), axis=1) * (wY / VY)
        bc = int(np.argmin(e_l2 + e_Y))
        chosen.append(bc); cs_l2 += dl2[bc]; cs_Y += fY[bc]

    for _ in range(3):
        imp = False
        for slot in range(8):
            oc = chosen[slot]
            bl2 = cs_l2 - dl2[oc]; bY = cs_Y - fY[oc]
            cl2 = bl2[None, :] + dl2
            e_l2 = np.sum(cl2 * cl2, axis=1) / 64.0
            pY = (bY[None] + fY) / 8.0
            e_Y = np.sum(_dir_kl(0.64 * pY + 0.36 / 13.0, a_mu[None]), axis=1) * (wY / VY)
            tot = e_l2 + e_Y
            bc = int(np.argmin(tot))
            if bc != oc and tot[bc] + 1e-12 < tot[oc]:
                chosen[slot] = bc; cs_l2 = bl2 + dl2[bc]; cs_Y = bY + fY[bc]; imp = True
        if not imp:
            break

    return np.array([cands[c][0] for c in chosen], dtype=np.int64), np.array([cands[c][1] for c in chosen], dtype=np.int64)
