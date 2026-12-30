"""
Independent Strong Competent Baseline & Decoupled Control solver for Role B Round 2.
Implements exact Pareto-front enumeration H, exact cohort simplex theta*, exact Q,
exact marker selection, and:
  - "decoupled_topq": top-12 histories by Q ignoring 8+4 marginal constraints
  - "strong_mode": exact 8+4 marginal matching (LP BFS + top-Q cells up to 12 + KL weights, mode rep)
  - "strong_centroid": exact 8+4 marginal matching (LP BFS + top-Q cells up to 12 + KL weights, centroid rep)
"""
import ctypes
import os
import numpy as np
from scipy.optimize import linprog, minimize

_HERE = os.path.dirname(os.path.abspath(__file__))
_LIB = None

POOLED_MAX = np.array([0.218, 0.146, 0.265, 0.178, 0.485, 0.532], dtype=np.float64)
M_MARG_32 = np.zeros((12, 32), dtype=np.float64)
for _r in range(8):
    M_MARG_32[_r, 4 * _r:4 * _r + 4] = 1.0
for _c in range(4):
    M_MARG_32[8 + _c, _c::4] = 1.0

def _get_lib():
    global _LIB
    if _LIB is None:
        lib = ctypes.CDLL(os.path.join(_HERE, "pareto_enum.so"))
        lib.enumerate_pareto_histories.argtypes = [
            ctypes.c_int, ctypes.c_int,
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.c_int, ctypes.c_uint64,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
            ctypes.POINTER(ctypes.c_int),
        ]
        lib.enumerate_pareto_histories.restype = ctypes.c_int
        _LIB = lib
    return _LIB

def _parse_tree(A_t, G_t, L_t, O_t):
    A = A_t.detach().cpu().numpy()
    G = G_t.detach().cpu().numpy()
    L = L_t.detach().cpu().numpy()
    O = O_t.detach().cpu().numpy().astype(np.float64)
    K, W = L.shape
    D = A.shape[0]
    N = D - W
    parent = np.full(N, -1, dtype=np.int32)
    branch_len = np.zeros(D - 1, dtype=np.float64)
    for v in range(1, N):
        u = int(np.argmax(A[:N, v]))
        parent[v] = u
        branch_len[v - 1] = float(G[u, v])
    wits = []
    wit_counts = np.zeros((N, K), dtype=np.int32)
    for wi in range(W):
        u = int(np.argmax(A[:N, N + wi]))
        kw = int(np.argmax(L[:, wi]))
        wits.append((u, kw))
        wit_counts[u, kw] += 1
        branch_len[N - 1 + wi] = float(G[u, N + wi])
    return N, K, parent, wits, wit_counts, branch_len, O

def _enum_and_score(N, K, parent, wits, wit_counts, branch_len, O):
    lib = _get_lib()
    max_sol = 60000
    out_z = np.empty((max_sol, N), dtype=np.uint8)
    out_m = np.empty(max_sol, dtype=np.int32)
    out_c = np.empty(max_sol, dtype=np.int32)
    out_s = np.empty(max_sol, dtype=np.int32)
    cnt = lib.enumerate_pareto_histories(
        N, K,
        parent.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        wit_counts.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        max_sol, ctypes.c_uint64(10_000_000),
        out_z.ctypes.data_as(ctypes.POINTER(ctypes.c_uint8)),
        out_m.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_c.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
        out_s.ctypes.data_as(ctypes.POINTER(ctypes.c_int)),
    )
    z = out_z[:cnt].astype(np.int64)
    m = out_m[:cnt].astype(np.float64)
    c = out_c[:cnt].astype(np.float64)
    s = out_s[:cnt].astype(np.float64)

    W = len(wits)
    D = N + W
    z_full = np.empty((cnt, D), dtype=np.int64)
    z_full[:, :N] = z
    for wi, (_, kw) in enumerate(wits):
        z_full[:, N + wi] = kw
    edges_u = np.empty(D - 1, dtype=np.int64)
    edges_v = np.arange(1, D, dtype=np.int64)
    edges_u[:N - 1] = parent[1:]
    for wi, (ci, _) in enumerate(wits):
        edges_u[N - 1 + wi] = ci
    zu = z_full[:, edges_u]
    zv = z_full[:, edges_v]
    is_mig = (zu != zv)
    neg_log_g = -np.log(0.01 + branch_len)
    neg_log_o = -np.log(0.01 + O)
    g = np.sum(is_mig * neg_log_g[None, :], axis=1) / m
    is_prim = is_mig & (zu == 0)
    o = np.sum(is_prim * neg_log_o[zv], axis=1) / np.sum(is_prim, axis=1)

    S = np.zeros((cnt, N), dtype=np.int8)
    for v in range(1, N):
        u = int(parent[v])
        S[:, u] |= (z[:, u] != z[:, v]).astype(np.int8)
    for ci, kw in wits:
        S[:, ci] |= (z[:, ci] != kw).astype(np.int8)

    return {"N": N, "K": K, "parent": parent, "wits": wits, "z": z, "m": m, "c": c, "s": s, "g": g, "o": o, "S": S}

def _solve_theta(items):
    P = len(items)
    comp = []
    for H in items:
        lg = -7.0 * H["g"]; lg -= np.max(lg); pg = np.exp(lg); pg /= np.sum(pg)
        lo = -4.0 * H["o"]; lo -= np.max(lo); po = np.exp(lo); po /= np.sum(po)
        R = 0.5 * (pg + po)
        X = np.stack([H["m"], H["c"], H["s"]], axis=1)
        uniq_X, inv, counts = np.unique(X, axis=0, return_inverse=True, return_counts=True)
        R_sum = np.bincount(inv, weights=R, minlength=len(uniq_X))
        comp.append((uniq_X, np.log(counts.astype(np.float64)), R_sum @ uniq_X))

    def obj_grad(th):
        val = 0.04 * float(np.dot(th, th))
        grad = 0.08 * th
        inv_P = 1.0 / P
        for uniq_X, log_cnt, mean_Rx in comp:
            logits = log_cnt - uniq_X @ th
            mx = float(np.max(logits))
            ex = np.exp(logits - mx)
            Z = float(np.sum(ex))
            w = ex / Z
            val += inv_P * (float(np.dot(th, mean_Rx)) + mx + np.log(Z))
            grad += inv_P * (mean_Rx - w @ uniq_X)
        return val, grad

    best_th, best_v = None, float("inf")
    cons = {"type": "eq", "fun": lambda t: np.sum(t) - 1.0, "jac": lambda t: np.ones(3)}
    for s0 in ([1/3, 1/3, 1/3], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]):
        res = minimize(obj_grad, np.array(s0), jac=True, method="SLSQP",
                       bounds=[(0.0, 1.0)] * 3, constraints=cons, options={"ftol": 1e-14, "maxiter": 300})
        th = np.clip(res.x, 0.0, 1.0); th /= np.sum(th)
        v, _ = obj_grad(th)
        if v < best_v:
            best_v, best_th = v, th
    return best_th

def _select_markers(H):
    z, S, N, K = H["z"], H["S"], H["N"], H["K"]
    M = z.shape[0]
    buckets = np.zeros(M, dtype=np.int64)
    n_b = 1
    for _ in range(3):
        best_s, best_i = -1, 0
        for i in range(N):
            c1 = np.bincount(buckets, weights=S[:, i], minlength=n_b).astype(np.int64)
            ct = np.bincount(buckets, minlength=n_b).astype(np.int64)
            sc = int(np.sum((ct - c1) * c1))
            if sc > best_s:
                best_s, best_i = sc, i
        buckets = buckets * 2 + S[:, best_i].astype(np.int64)
        n_b *= 2
    for _ in range(2):
        best_s, best_ik = -1, (0, 0)
        for i in range(N):
            zi = z[:, i]
            for k in range(K):
                bits = (zi == k).astype(np.int8)
                c1 = np.bincount(buckets, weights=bits, minlength=n_b).astype(np.int64)
                ct = np.bincount(buckets, minlength=n_b).astype(np.int64)
                sc = int(np.sum((ct - c1) * c1))
                if sc > best_s:
                    best_s, best_ik = sc, (i, k)
        bi, bk = best_ik
        buckets = buckets * 2 + (z[:, bi] == bk).astype(np.int64)
        n_b *= 2
    return buckets

def _solve_kl_weights(sel_cells, row_Q, col_Q, mass_Q):
    m = len(sel_cells)
    A_eq = M_MARG_32[:, sel_cells]
    b_eq = np.concatenate([row_Q, col_Q])
    nz = [i for i in range(12) if b_eq[i] > 0 or np.any(A_eq[i] > 0)]
    A_eq = A_eq[nz]; b_eq = b_eq[nz]
    c_lp = np.zeros(m + 1); c_lp[m] = -1.0
    A_ub = np.zeros((m, m + 1)); A_ub[:, :m] = -np.eye(m); A_ub[:, m] = 1.0
    res = linprog(c_lp, A_ub=A_ub, b_ub=np.zeros(m),
                  A_eq=np.hstack([A_eq, np.zeros((len(nz), 1))]), b_eq=b_eq,
                  bounds=[(0.0, 1.0)] * m + [(0.0, 1.0)], method="highs")
    if not res.success or res.x[m] <= 0.0:
        res_f = linprog(np.zeros(m), A_eq=A_eq, b_eq=b_eq, bounds=[(1e-12, 1.0)] * m, method="highs")
        w0 = res_f.x; t_max = float(np.min(w0))
    else:
        w0 = res.x[:m]; t_max = float(res.x[m])
    _, S_sv, Vt = np.linalg.svd(A_eq, full_matrices=True)
    rank = int(np.sum(S_sv > 1e-12))
    if rank >= m:
        return w0
    N_null = Vt[rank:].T
    eps = min(1e-8, 0.05 * max(t_max, 1e-12))
    q_sub = mass_Q[sel_cells]
    def obj(alpha):
        w = w0 + N_null @ alpha
        if np.any(w <= eps):
            return 1e12 + 1e9 * float(np.sum(np.maximum(eps - w, 0.0) ** 2)), np.zeros_like(alpha)
        val = float(-np.sum(q_sub * np.log(w)) + 0.02 * np.dot(w - q_sub, w - q_sub))
        grad_w = -q_sub / w + 0.04 * (w - q_sub)
        return val, N_null.T @ grad_w
    res2 = minimize(obj, np.zeros(N_null.shape[1]), jac=True, method="BFGS", options={"gtol": 1e-9, "maxiter": 100})
    w_opt = w0 + N_null @ res2.x
    if np.all(w_opt > 1e-12) and np.max(np.abs(A_eq @ w_opt - b_eq)) < 1e-7:
        return w_opt
    return w0

def _pick_centroid(H, Q, idxs):
    if len(idxs) == 1:
        return int(idxs[0])
    N, K = H["N"], H["K"]
    z = H["z"][idxs]
    S = H["S"][idxs].astype(np.float64)
    B = len(idxs)
    qs = Q[idxs]; qs = qs / np.sum(qs)
    origin = np.zeros((B, N, K), dtype=np.float64)
    origin[np.arange(B)[:, None], np.arange(N)[None, :], z] = 1.0
    origin = origin.reshape(B, N * K)
    route = np.zeros((B, K, K), dtype=np.float64)
    carrier = np.zeros((B, N, K), dtype=np.float64)
    parent = H["parent"]
    for v in range(1, N):
        u = int(parent[v])
        zu, zv = z[:, u], z[:, v]
        mig = zu != zv
        if np.any(mig):
            bi = np.where(mig)[0]
            np.add.at(route, (bi, zu[bi], zv[bi]), 1.0)
            np.add.at(carrier, (bi, np.full(len(bi), u), zv[bi]), 1.0)
    for ci, kw in H["wits"]:
        zu = z[:, ci]
        mig = zu != kw
        if np.any(mig):
            bi = np.where(mig)[0]
            np.add.at(route, (bi, zu[bi], np.full(len(bi), kw)), 1.0)
            np.add.at(carrier, (bi, np.full(len(bi), ci), np.full(len(bi), kw)), 1.0)
    route = route.reshape(B, K * K)
    carrier = carrier.reshape(B, N * K)
    d2 = np.zeros(B, dtype=np.float64)
    for arr, sc in [
        (origin, N * POOLED_MAX[0] ** 2),
        (S, N * POOLED_MAX[1] ** 2),
        (route, K * POOLED_MAX[2] ** 2),
        (carrier, N * POOLED_MAX[3] ** 2),
    ]:
        mu = qs @ arr
        d2 += np.sum((arr - mu[None, :]) ** 2, axis=1) / sc
    return int(idxs[int(np.argmin(d2))])

def infer_cohort(trees, organs, mode="strong_mode"):
    items = []
    for (A_t, G_t, L_t), O_t in zip(trees, organs):
        parsed = _parse_tree(A_t, G_t, L_t, O_t)
        items.append(_enum_and_score(*parsed))
    theta = _solve_theta(items)

    # Precompute Q, markers, active cells, and BFS minimal sizes for all patients
    P = len(items)
    pinfo = []
    for H in items:
        X = np.stack([H["m"], H["c"], H["s"]], axis=1)
        lq = -(3.0 * (X @ theta) + 2.0 * H["g"] + H["o"])
        lq -= np.max(lq)
        Q = np.exp(lq); Q /= np.sum(Q)
        if mode == "decoupled_topq":
            pinfo.append({"H": H, "Q": Q})
            continue
        jsig = _select_markers(H)
        mass_Q = np.bincount(jsig, weights=Q, minlength=32).astype(np.float64)
        row_Q = mass_Q.reshape(8, 4).sum(axis=1)
        col_Q = mass_Q.reshape(8, 4).sum(axis=0)
        active = [s for s in range(32) if mass_Q[s] > 0.0]
        if len(active) <= 11:
            bfs_sel = list(active)
        else:
            m_act = len(active)
            A_eq = M_MARG_32[:, active]
            b_eq = np.concatenate([row_Q, col_Q])
            nz = [i for i in range(12) if b_eq[i] > 0 or np.any(A_eq[i] > 0)]
            c_lp = -np.log(mass_Q[active] + 1e-15)
            res = linprog(c_lp, A_eq=A_eq[nz], b_eq=b_eq[nz], bounds=[(0.0, 1.0)] * m_act, method="highs")
            bfs_sel = [active[i] for i in range(m_act) if res.x[i] > 1e-9]
        pinfo.append({
            "H": H, "Q": Q, "jsig": jsig, "mass_Q": mass_Q,
            "row_Q": row_Q, "col_Q": col_Q, "active": active, "bfs_sel": bfs_sel,
        })

    # Budget per patient
    if mode == "strong_cohort_alloc_kl":
        # Allocate cohort budget 12*P across patients greedily by largest omitted cell mass_Q!
        budgets = [len(d["bfs_sel"]) for d in pinfo]
        rem_lists = []
        for d in pinfo:
            rem = [s for s in d["active"] if s not in d["bfs_sel"]]
            rem.sort(key=lambda s: -d["mass_Q"][s])
            rem_lists.append(rem)
        rem_ptr = [0] * P
        total_b = sum(budgets)
        cap = 12 * P
        while total_b < cap:
            best_p = -1
            best_gain = -1.0
            for pi in range(P):
                if budgets[pi] < 20 and rem_ptr[pi] < len(rem_lists[pi]):
                    s_next = rem_lists[pi][rem_ptr[pi]]
                    gain = float(pinfo[pi]["mass_Q"][s_next])
                    if gain > best_gain:
                        best_gain = gain
                        best_p = pi
            if best_p < 0:
                break
            budgets[best_p] += 1
            rem_ptr[best_p] += 1
            total_b += 1
    else:
        budgets = [12] * P

    panels = []
    for pi, d in enumerate(pinfo):
        H, Q = d["H"], d["Q"]
        if mode == "decoupled_topq":
            order = np.argsort(-Q)[:min(12, len(Q))]
            w = Q[order]; w /= np.sum(w)
            panels.append([([int(v) for v in H["z"][i].tolist()], float(wi)) for i, wi in zip(order, w)])
            continue

        jsig, mass_Q, row_Q, col_Q, active = d["jsig"], d["mass_Q"], d["row_Q"], d["col_Q"], d["active"]
        k_lim = budgets[pi]
        rep = {}
        for s in active:
            idxs = np.where(jsig == s)[0]
            if mode in ("strong_centroid", "strong_cohort_alloc_kl"):
                rep[s] = _pick_centroid(H, Q, idxs)
            else:
                rep[s] = int(idxs[int(np.argmax(Q[idxs]))])

        if len(active) <= k_lim:
            sel = active
            w = mass_Q[sel].copy()
        else:
            sel = list(d["bfs_sel"])
            rem = [s for s in active if s not in sel]
            rem.sort(key=lambda s: -mass_Q[s])
            sel = sel + rem[:max(0, k_lim - len(sel))]
            w = _solve_kl_weights(sel, row_Q, col_Q, mass_Q)

        w = np.maximum(w, 1e-15)
        w /= np.sum(w)
        panels.append([([int(v) for v in H["z"][rep[s]].tolist()], float(wi)) for s, wi in zip(sel, w)])

    return [float(x) for x in theta.tolist()], panels
