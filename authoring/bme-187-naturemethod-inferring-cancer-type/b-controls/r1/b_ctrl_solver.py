"""Strong-competent & decoupled baseline solvers for Role B wrong-control verification."""
import ctypes
import math
import os
import numpy as np
from scipy.optimize import minimize

_LIB = None
POOLED_MAX = np.array([0.142, 0.0915, 0.135, 0.113, 0.0915], dtype=np.float64)


def _get_lib():
    global _LIB
    if _LIB is None:
        so = os.path.join(os.path.dirname(os.path.abspath(__file__)), "libb_ctrl_engine.so")
        lib = ctypes.CDLL(so)
        lib.enumerate_pareto.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_double),
            ctypes.POINTER(ctypes.c_int), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8), ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_double), ctypes.POINTER(ctypes.c_uint32),
        ]
        lib.enumerate_pareto.restype = ctypes.c_int
        lib.select_markers.argtypes = [
            ctypes.c_int, ctypes.c_int, ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int),
        ]
        _LIB = lib
    return _LIB


def _build_L():
    tab = {0: {0: 0.04, 1: 0.95}, 1: {0: 0.12, 1: 0.54}}
    L = np.zeros((15, 8), dtype=np.float64)
    for sig in range(8):
        bits = [(sig >> 2) & 1, (sig >> 1) & 1, sig & 1]
        L[0, sig] = 1.0
        for y1 in (0, 1):
            pq1 = [tab[q][bits[0]] if y1 else (1.0 - tab[q][bits[0]]) for q in (0, 1)]
            L[1 + y1, sig] = 0.72 * pq1[0] + 0.28 * pq1[1]
            m2, m3 = (1, 2) if y1 == 0 else (2, 1)
            dep1 = 0.74 ** y1
            for y2 in (0, 1):
                pq2 = [pq1[q] * (dep1 * tab[q][bits[m2]] if y2 else (1.0 - dep1 * tab[q][bits[m2]])) for q in (0, 1)]
                L[3 + 2 * y1 + y2, sig] = 0.72 * pq2[0] + 0.28 * pq2[1]
                dep2 = 0.74 ** (y1 + y2)
                for y3 in (0, 1):
                    pq3 = [pq2[q] * (dep2 * tab[q][bits[m3]] if y3 else (1.0 - dep2 * tab[q][bits[m3]])) for q in (0, 1)]
                    L[7 + 4 * y1 + 2 * y2 + y3, sig] = 0.72 * pq3[0] + 0.28 * pq3[1]
    return L


L_MAT = _build_L()
PREF_W = np.array([0.25] + [0.125] * 2 + [0.0625] * 4 + [0.03125] * 8, dtype=np.float64)


def _softmax_neg(f):
    m = np.min(f)
    e = np.exp(-(f - m))
    return e / np.sum(e)


def _solve_theta(patients_data):
    P = len(patients_data)
    EX = np.mean([R @ X for X, R in patients_data], axis=0)

    def obj_and_grad(t2):
        th = np.array([t2[0], t2[1], 1.0 - t2[0] - t2[1]], dtype=np.float64)
        val = 0.04 * float(np.dot(th, th)) + float(np.dot(th, EX))
        grad3 = 0.08 * th + EX
        for X, _ in patients_data:
            s = -(X @ th)
            ms = np.max(s)
            e = np.exp(s - ms)
            Z = np.sum(e)
            val += (ms + math.log(Z)) / P
            grad3 -= ((e / Z) @ X) / P
        return val, np.array([grad3[0] - grad3[2], grad3[1] - grad3[2]], dtype=np.float64)

    cons = (
        {"type": "ineq", "fun": lambda t: t[0], "jac": lambda t: np.array([1.0, 0.0])},
        {"type": "ineq", "fun": lambda t: t[1], "jac": lambda t: np.array([0.0, 1.0])},
        {"type": "ineq", "fun": lambda t: 1.0 - t[0] - t[1], "jac": lambda t: np.array([-1.0, -1.0])},
    )
    res = minimize(obj_and_grad, np.array([1 / 3, 1 / 3]), method="SLSQP", jac=True,
                   constraints=cons, options={"ftol": 1e-14, "maxiter": 300})
    th = np.clip(np.array([res.x[0], res.x[1], 1.0 - res.x[0] - res.x[1]]), 0.0, 1.0)
    return th / th.sum()


def _extract_patient(A_t, G_t, L_t, O_t):
    lib = _get_lib()
    A = A_t.detach().cpu().numpy()
    G = G_t.detach().cpu().numpy()
    L = L_t.detach().cpu().numpy()
    O = O_t.detach().cpu().numpy().astype(np.float64)
    K, W = L.shape
    D = A.shape[0]
    N = D - W
    parent = [-1] * N
    branch_g = [0.0] * N
    for j in range(1, N):
        p = int(np.argmax(A[:N, j]))
        parent[j] = p
        branch_g[j] = float(G[p, j])
    wits = []
    for w_idx in range(W):
        col = N + w_idx
        u = int(np.argmax(A[:N, col]))
        s = int(np.argmax(L[:, w_idx]))
        wits.append((u, s))
    max_h = 12000
    p_arr = (ctypes.c_int * N)(*parent)
    bg_arr = (ctypes.c_double * N)(*branch_g)
    wc_arr = (ctypes.c_int * W)(*[u for u, _ in wits])
    ws_arr = (ctypes.c_int * W)(*[s for _, s in wits])
    o_arr = (ctypes.c_double * K)(*O)
    out_z = np.empty((max_h, N), dtype=np.uint8)
    out_mcs = np.empty((max_h, 3), dtype=np.int32)
    out_go = np.empty((max_h, 2), dtype=np.float64)
    out_sm = np.empty(max_h, dtype=np.uint32)
    nH = lib.enumerate_pareto(
        N, K, W, p_arr, bg_arr, wc_arr, ws_arr, o_arr, max_h, 0,
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_mcs.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_go.ctypes.data_as(ctypes.POINTER(ctypes.c_double)),
        out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)),
    )
    out_z = out_z[:nH].copy()
    out_mcs = out_mcs[:nH].copy()
    out_go = out_go[:nH].copy()
    out_sm = out_sm[:nH].copy()
    markers = (ctypes.c_int * 3)()
    lib.select_markers(N, nH, out_sm.ctypes.data_as(ctypes.POINTER(ctypes.c_uint32)), markers)
    m_list = list(markers)
    sigs = (((out_sm >> m_list[0]) & 1) << 2) | (((out_sm >> m_list[1]) & 1) << 1) | ((out_sm >> m_list[2]) & 1)
    return {
        "N": N, "K": K, "W": W, "parent": parent, "wits": wits, "O": O,
        "nH": nH, "z": out_z, "mcs": out_mcs, "go": out_go, "sm": out_sm,
        "markers": m_list, "sigs": sigs,
    }


def _build_kkt_features(info):
    N, K, nH = info["N"], info["K"], info["nH"]
    parent, wits = info["parent"], info["wits"]
    Z = info["z"].astype(np.int64)
    scales = [0.10, 0.065, 0.10, 0.085, 0.045]
    d0, d1, d2, d3, d4 = N * K, N, K * K, N * K, N * N
    s_bits = np.zeros((nH, N), dtype=np.float64)
    orig = np.zeros((nH, d0), dtype=np.float64)
    rows_idx = np.arange(nH)
    for u in range(N):
        orig[rows_idx, u * K + Z[:, u]] = 1.0
    route = np.zeros((nH, d2), dtype=np.float64)
    carr = np.zeros((nH, d3), dtype=np.float64)
    for u in range(1, N):
        p = parent[u]
        mig = Z[:, p] != Z[:, u]
        if np.any(mig):
            idx = np.where(mig)[0]
            s_bits[idx, p] = 1.0
            np.add.at(route, (idx, Z[idx, p] * K + Z[idx, u]), 1.0)
            np.add.at(carr, (idx, p * K + Z[idx, u]), 1.0)
    for u, sw in wits:
        mig = Z[:, u] != sw
        if np.any(mig):
            idx = np.where(mig)[0]
            s_bits[idx, u] = 1.0
            np.add.at(route, (idx, Z[idx, u] * K + sw), 1.0)
            np.add.at(carr, (idx, u * K + sw), 1.0)
    joint = (s_bits[:, :, None] * s_bits[:, None, :]).reshape(nH, d4)
    pieces = []
    for arr, d, sc in zip([orig, s_bits, route, carr, joint], [N, N, K, N, N * N], scales):
        keep = arr.max(0) != arr.min(0)
        if np.any(keep):
            pieces.append(arr[:, keep] / (sc * math.sqrt(d)))
    return np.hstack(pieces) if pieces else np.zeros((nH, 1))


def _solve_kkt_menu(info, Q, m_mode, max_k, n_swaps=3):
    nH = info["nH"]
    F = _build_kkt_features(info)
    sigs = info["sigs"]
    cells, group = np.unique(sigs, return_inverse=True)
    m = len(cells)
    mass = np.bincount(group, Q)

    if m_mode == "full":
        R = L_MAT[:, cells]
        R = R / (R @ mass)[:, None]
        C = R.T @ (PREF_W[:, None] * R)
    elif m_mode == "t0_only":
        C = np.ones((m, m), dtype=np.float64)
    elif m_mode == "indep_q2":
        C = np.eye(m, dtype=np.float64)
    else:
        raise ValueError(m_mode)

    diag = np.sqrt(np.maximum(C.diagonal(), 1e-18))
    C = C / np.outer(diag, diag)
    rows = [np.flatnonzero(group == a) for a in range(m)]
    F = F.copy()
    for a, r in enumerate(rows):
        F[r] = (F[r] - (Q[r] / mass[a]) @ F[r]) * (mass[a] * diag[a])
    F = np.ascontiguousarray(F)
    sq = np.einsum("ij,ij->i", F, F)

    def fit(idx):
        while True:
            g = group[idx]
            S = np.eye(m)[g]
            A = F[idx]
            B = (A @ A.T) * C[g[:, None], g]
            B.flat[::len(g) + 1] += 1e-12
            KKT = np.block([[B, S], [S.T, np.zeros((m, m))]])
            v = np.linalg.solve(KKT, np.r_[np.zeros(len(g)), np.ones(m)])[:len(g)]
            if v.min() > 1e-10:
                return idx, v
            idx = np.delete(idx, v.argmin())

    def residual(ids, w):
        return (C[:, group[ids]] * w) @ F[ids]

    menu = {}
    ids = np.array([r[sq[r].argmin()] for r in rows])
    w = np.ones(m)
    for size in range(m, min(max_k, nH) + 1):
        if size > m:
            H = residual(ids, w)
            center = (np.eye(m)[:, group[ids]] * w) @ F[ids]
            gains = np.zeros(nH)
            for a, r in enumerate(rows):
                U = F[r]
                v = center[a]
                slope = (v @ H[a]) - U @ H[a]
                curve = np.maximum(sq[r] - 2 * (U @ v) + v @ v, 1e-15)
                t = np.clip(slope / curve, 0, 1)
                gains[r] = t * (2 * slope - t * curve)
            gains[ids] = -1
            j = int(gains.argmax())
            if gains[j] < 1e-14:
                break
            ids, w = fit(np.append(ids, j))
        for _ in range(n_swaps):
            H = residual(ids, w)
            changed = False
            for i in np.argsort(-w):
                j = ids[i]
                a = group[j]
                r = rows[a]
                score = w[i] * sq[r] + 2 * (F[r] @ (H[a] - w[i] * F[j]))
                b = int(r[score.argmin()])
                if b != j and b not in ids:
                    H += C[:, a, None] * (w[i] * (F[b] - F[j]))
                    ids[i] = b
                    changed = True
            if not changed:
                break
            ids, w = fit(ids)
        err = math.sqrt(max(0.0, float(w @ np.einsum("ij,ij->i", F[ids], residual(ids, w)[group[ids]]))))
        w_real = w * mass[group[ids]]
        if len(ids) not in menu or menu[len(ids)][0] > err:
            menu[len(ids)] = (err, ids.copy(), w_real.copy())
    return menu


def _alloc_dp(menus, cap):
    states = {0: (0.0, [])}
    for menu in menus:
        new = {}
        for used, (cost, path) in states.items():
            for size, (err, ids, w) in menu.items():
                nu = used + size
                if nu <= cap and (nu not in new or new[nu][0] > cost + err):
                    new[nu] = (cost + err, path + [(ids, w)])
        states = new
    return min(states.values(), key=lambda z: z[0])[1]


def infer_impl(trees, organs, mode):
    P = len(trees)
    infos = [_extract_patient(A, G, L, O) for (A, G, L), O in zip(trees, organs)]
    pdata = []
    for info in infos:
        R = 0.5 * (_softmax_neg(7.0 * info["go"][:, 0]) + _softmax_neg(4.0 * info["go"][:, 1]))
        pdata.append((info["mcs"].astype(np.float64), R))
    th = _solve_theta(pdata)
    Qs = [_softmax_neg(3.0 * (info["mcs"] @ th) + 2.0 * info["go"][:, 0] + info["go"][:, 1]) for info in infos]

    if mode == "kkt_eq12":
        menus = [_solve_kkt_menu(info, Q, "full", max_k=12, n_swaps=3) for info, Q in zip(infos, Qs)]
        chosen = [(m[max(m.keys())][1], m[max(m.keys())][2]) for m in menus]
    elif mode == "kkt_t0":
        menus = [_solve_kkt_menu(info, Q, "t0_only", max_k=20, n_swaps=3) for info, Q in zip(infos, Qs)]
        chosen = _alloc_dp(menus, 12 * P)
    elif mode == "kkt_indep":
        menus = [_solve_kkt_menu(info, Q, "indep_q2", max_k=20, n_swaps=3) for info, Q in zip(infos, Qs)]
        chosen = _alloc_dp(menus, 12 * P)
    elif mode == "topk_q":
        # Strong classical baseline: top-k by Q per signature + entropy-proportional cohort allocation
        chosen = []
        # Allocate budget proportional to entropy
        ents = [float(-np.sum(Q * np.log(np.maximum(Q, 1e-30)))) for Q in Qs]
        ks = [len(np.unique(info["sigs"])) for info in infos]
        rem = 12 * P - sum(ks)
        for _ in range(max(0, rem)):
            cands = [i for i in range(P) if ks[i] < min(20, infos[i]["nH"])]
            if not cands:
                break
            bi = max(cands, key=lambda i: ents[i] / ks[i])
            ks[bi] += 1
        for info, Q, k_tot in zip(infos, Qs, ks):
            sigs = info["sigs"]
            cells = sorted(np.unique(sigs).tolist())
            q_sig = {c: float(np.sum(Q[sigs == c])) for c in cells}
            cnt = {c: 1 for c in cells}
            for _ in range(k_tot - len(cells)):
                cands = [c for c in cells if cnt[c] < int(np.sum(sigs == c))]
                if not cands:
                    break
                cb = max(cands, key=lambda c: q_sig[c] / cnt[c])
                cnt[cb] += 1
            h_all, w_all = [], []
            for c in cells:
                idxs = np.where(sigs == c)[0]
                top = idxs[np.argsort(-Q[idxs])[:cnt[c]]]
                ws = Q[top]
                ws = ws / ws.sum() * q_sig[c]
                h_all.extend(top.tolist())
                w_all.extend(ws.tolist())
            chosen.append((np.array(h_all, dtype=np.int32), np.array(w_all, dtype=np.float64)))
    else:
        raise ValueError(mode)

    panels = []
    for info, (h_out, w_out) in zip(infos, chosen):
        w_out = w_out / float(np.sum(w_out))
        panel = [([int(x) for x in info["z"][h]], float(w)) for h, w in zip(h_out, w_out)]
        panels.append(panel)
    return [float(x) for x in th], panels
