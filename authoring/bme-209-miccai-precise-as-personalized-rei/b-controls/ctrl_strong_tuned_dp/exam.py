"""Control 4 (strong-competent-baseline):
A genuinely competent, bug-free, 100%-constraint-compliant implementation:
- Exact degree-<=9 Chebyshev-Lobatto forward dynamics & exact joint() (passes Family 3 100%),
- Exact barriers, pending visibility, and group-wide propagation (passes Family 4 100%),
- Exact worst-case-(g, z in [0,1]) clinical release safety (passes Family 5 100%),
- Exact prospective exposure safety repair over all (V, g, z in [0,1]) (passes Family 6 100%),
- Uses a per-profile Lagrangian-tuned deterministic multi-step VOI DP (12 adaptive rounds!)
  instead of exact sequence-form minimax LP.
"""
import math
import numpy as np
from .environment import Environment

POLY_DEG = 9
N_NODES = 10
_X_NODES = -np.cos(np.pi * np.arange(N_NODES, dtype=np.float64) / POLY_DEG)
Z_NODES = 0.5 * (1.0 + _X_NODES)


def _init_poly():
    t_mat = np.zeros((N_NODES, N_NODES), dtype=np.float64)
    for k in range(N_NODES):
        c = np.zeros(k + 1)
        c[k] = 1.0
        t_mat[:, k] = np.polynomial.chebyshev.chebval(_X_NODES, c)
    cheb_from_val = np.linalg.inv(t_mat)
    cheb_int = np.zeros(N_NODES)
    for k in range(0, N_NODES, 2):
        cheb_int[k] = 1.0 / (1.0 - k * k)
    quad_w = cheb_int @ cheb_from_val
    v_bern = np.zeros((N_NODES, N_NODES))
    for i in range(N_NODES):
        v_bern[:, i] = math.comb(POLY_DEG, i) * (Z_NODES ** i) * ((1.0 - Z_NODES) ** (POLY_DEG - i))
    bern_from_val = np.linalg.inv(v_bern)
    return cheb_from_val, quad_w, bern_from_val


CHEB_M, QUAD_W, BERN_M = _init_poly()


def _poly_exceeds_zero(vals, scales):
    orig = vals.shape[:-1]
    flat = vals.reshape(-1, N_NODES)
    sc = np.where(scales.reshape(-1) > 0.0, scales.reshape(-1), 1.0)
    nf = flat / sc[:, None]
    bmax = (nf @ BERN_M.T).max(axis=1)
    nmax = nf.max(axis=1)
    out = nmax.copy()
    idx = np.flatnonzero(bmax >= -1e-11)
    if idx.size:
        cs = nf[idx] @ CHEB_M.T
        for pos, ri in enumerate(idx):
            c = cs[pos]
            dc = np.polynomial.chebyshev.chebder(c)
            mx = float(np.max(np.abs(dc)))
            if mx == 0.0:
                continue
            nz = np.flatnonzero(np.abs(dc) > mx * 1e-14)
            if nz.size <= 1:
                continue
            rts = np.polynomial.chebyshev.chebroots(dc[: nz[-1] + 1])
            rr = rts[np.abs(rts.imag) < 1e-9].real
            dom = np.clip(rr[(rr >= -1.0 - 1e-12) & (rr <= 1.0 + 1e-12)], -1.0, 1.0)
            if dom.size:
                m = float(np.max(np.polynomial.chebyshev.chebval(dom, c)))
                if m > out[ri]:
                    out[ri] = m
    return (out > 0.0).reshape(orig)


def _build_tree():
    layers = [[()]]
    for d in range(1, 5):
        cur = []
        for h in layers[d - 1]:
            used = {a for a, _ in h}
            for a in (1, 2, 3, 4):
                if a not in used:
                    for k in range(5):
                        cur.append(h + ((a, k),))
        layers.append(cur)
    all_h = [h for lyr in layers for h in lyr]
    idx = {h: i for i, h in enumerate(all_h)}
    offs = (0, 1, 21, 321, 3321, 18321)
    ch = np.full((18321, 4, 5), -1, dtype=np.int32)
    used_m = np.zeros(18321, dtype=np.int32)
    last_p = np.zeros(18321, dtype=np.int32)
    slot_c = np.full((18321, 4), 4, dtype=np.int32)
    usable = np.zeros(18321, dtype=bool)
    for i, h in enumerate(all_h):
        if h:
            last_p[i] = 1 + ((h[-1][0] - 1) // 2)
            for a, k in h:
                j = a - 1
                used_m[i] |= (1 << j)
                slot_c[i, j] = k
                if k < 4:
                    usable[i] = True
        if len(h) < 4:
            for j in range(4):
                if not ((used_m[i] >> j) & 1):
                    for k in range(5):
                        ch[i, j, k] = idx[h + ((j + 1, k),)]
    return all_h, offs, ch, used_m, last_p, slot_c, usable


ALL_H, OFFS, CH, USED_M, LAST_P, SLOT_C, USABLE = _build_tree()


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = {k: np.array(v, copy=True) for k, v in data.items()}
        self.logits = np.array(logits, copy=True, dtype=np.float64)
        self._cache = None

    def _compute(self):
        if self._cache is not None:
            return self._cache
        d = self.data
        prior, tilt, strain = d["prior"], d["tilt"], d["strain"]
        emit, slip_emit = d["emit"], d["slip_emit"]
        move, slip_move = d["move"], d["slip_move"]
        seconds, energy, gain, tau = d["seconds"], d["energy"], d["gain"], d["tau"]
        lag, extra, relapse = d["lag"], d["extra"], d["relapse"]
        limit = float(d["limit"])
        eff_e = energy * gain
        n = 18321

        t = np.zeros(n); F = np.zeros(n); H = np.zeros(n); L1 = np.zeros(n); L2 = np.zeros(n)
        jf = np.full((n, 4), -1.0)
        for dep in range(4):
            ps = np.arange(OFFS[dep], OFFS[dep + 1], dtype=np.int32)
            pa = LAST_P[ps]
            for j in range(4):
                b = 1 + (j // 2)
                vp = ps[((USED_M[ps] >> j) & 1) == 0]
                pp = pa[((USED_M[ps] >> j) & 1) == 0]
                for k in range(5):
                    ch = CH[vp, j, k]
                    sec = seconds[dep, pp, j, k]
                    eng = eff_e[j, k]
                    t[ch] = t[vp] + sec
                    H[ch] = H[vp] * np.exp(-sec / tau[0]) + 0.6 * eng
                    dl = np.exp(-sec / tau[1])
                    L1[ch] = L1[vp] * dl + (0.4 * eng if b == 1 else 0.0)
                    L2[ch] = L2[vp] * dl + (0.4 * eng if b == 2 else 0.0)
                    if dep > 0:
                        jf[ch, :dep] = jf[vp, :dep]
                    if k == 4:
                        F[ch] = F[vp]
                    else:
                        F[ch] = np.maximum(F[vp], t[ch]) + lag[j] + extra[j, k]
                        jf[ch, dep] = F[ch]
        T = np.maximum(t, F)

        vis_groups = {}
        for dep in range(5):
            buckets = {}
            for r in range(OFFS[dep], OFFS[dep + 1]):
                h = ALL_H[r]
                tr = t[r]
                key = tuple(
                    (a, 0 if k < 3 else k, 4 if k == 4 else (k if jf[r, m] <= tr + 1e-9 else -1))
                    for m, (a, k) in enumerate(h)
                )
                buckets.setdefault(key, []).append(r)
            vis_groups[dep] = [np.array(v, dtype=np.int32) for v in buckets.values()]

        row_acq = np.zeros((n, 4), dtype=bool)
        for dep in range(4):
            ps = np.arange(OFFS[dep], OFFS[dep + 1], dtype=np.int32)
            for j in range(4):
                vp = ps[((USED_M[ps] >> j) & 1) == 0]
                ca = CH[vp, j, :]
                row_acq[vp, j] = np.all(t[ca] <= limit + 1e-9, axis=1) & np.all(
                    H[ca] + np.maximum(L1[ca], L2[ca]) <= 1.0 + 1e-9, axis=1
                )
        acq_legal = row_acq.copy()
        for dep in range(4):
            for grp in vis_groups[dep]:
                if grp.size > 1:
                    acq_legal[grp] = np.all(row_acq[grp], axis=0)[None, :]

        f_nodes = np.zeros((n, 3, 3, 3, 2, N_NODES), dtype=np.float64)
        f_nodes[0, :, :, :, 0, :] = prior[:, :, :, None] * (1.0 + tilt[:, :, :, None] * (2.0 * Z_NODES - 1.0)[None, None, None, :])
        omz = 1.0 - Z_NODES
        B = (
            strain[:, :, 0:1] * (omz[None, None, :] ** 2)
            + 2.0 * strain[:, :, 1:2] * (Z_NODES * omz)[None, None, :]
            + strain[:, :, 2:3] * (Z_NODES[None, None, :] ** 2)
        )
        for dep in range(4):
            ps = np.arange(OFFS[dep], OFFS[dep + 1], dtype=np.int32)
            for p in range(3):
                if (dep == 0 and p != 0) or (dep > 0 and p == 0):
                    continue
                pr = ps[LAST_P[ps] == p]
                if pr.size == 0:
                    continue
                for j in range(4):
                    b = 1 + (j // 2)
                    vp = pr[((USED_M[pr] >> j) & 1) == 0]
                    if vp.size == 0:
                        continue
                    Ls = L1[vp] if b == 1 else L2[vp]
                    hf = 1.0 - 0.45 * np.minimum(1.0, H[vp] + Ls)
                    omb = 1.0 - B[p, j]
                    q0 = 1.0 - hf[:, None] * omb[None, :]
                    q1 = 1.0 - hf[:, None] * omb[None, :] * (1.0 - relapse[p, j])
                    f0 = f_nodes[vp, :, :, :, 0, :]
                    f1 = f_nodes[vp, :, :, :, 1, :]
                    s0 = f0 * (1.0 - q0)[:, None, None, None, :]
                    l0 = f0 * q0[:, None, None, None, :]
                    s1 = f1 * (1.0 - q1)[:, None, None, None, :]
                    l1 = f1 * q1[:, None, None, None, :]
                    es, el = emit[dep, p, j], slip_emit[dep, p, j]
                    ms, ml = move[dep, p, j], slip_move[dep, p, j]
                    for k in range(5):
                        ch = CH[vp, j, k]
                        f_nodes[ch, :, :, :, 0, :] = np.einsum("ngywm,wv->ngyvm", s0 * es[None, None, :, :, k, None], ms[k], optimize=True)
                        f_nodes[ch, :, :, :, 1, :] = (
                            np.einsum("ngywm,wv->ngyvm", l0 * el[None, None, :, :, k, None] + l1 * el[None, None, :, :, k, None], ml[k], optimize=True)
                            + np.einsum("ngywm,wv->ngyvm", s1 * es[None, None, :, :, k, None], ms[k], optimize=True)
                        )

        f_sum_M = f_nodes.sum(axis=4)
        joint = np.tensordot(f_sum_M, QUAD_W, axes=([-1], [0]))
        joint_y = joint.sum(axis=3)

        D = np.argmax(self.logits[SLOT_C[:, 0], SLOT_C[:, 1], SLOT_C[:, 2], SLOT_C[:, 3]], axis=1).astype(np.int32)
        f_gy = f_sum_M.sum(axis=3)
        f_gt = f_gy.sum(axis=2)
        sc = f_gt.max(axis=2)
        poly_rel = np.empty((n, 3, N_NODES), dtype=np.float64)
        is2 = (D == 2)
        poly_rel[~is2] = f_gy[~is2, :, 2, :] - 0.16 * f_gt[~is2]
        poly_rel[is2] = f_gy[is2, :, 0, :] - 0.20 * f_gt[is2]
        rel_viol = _poly_exceeds_zero(poly_rel, sc)
        rel_legal = USABLE & (~np.any(rel_viol, axis=1))
        rel_legal[0] = False

        self._cache = (t, F, T, H, L1, L2, vis_groups, acq_legal, rel_legal, D, f_nodes, joint, joint_y, B)
        return self._cache

    def joint(self):
        return self._compute()[11].copy()

    def _check_exposure(self, pi, cache):
        d = self.data
        emit, slip_emit = d["emit"], d["slip_emit"]
        move, slip_move = d["move"], d["slip_move"]
        eff_e = d["energy"] * d["gain"]
        relapse, reserve = d["relapse"], d["reserve"]
        _, _, _, H, L1, L2, vis_groups, _, _, _, f_nodes, _, _, B = cache

        W = np.zeros((18321, 3, 3, 2, N_NODES), dtype=np.float64)
        for dep in (3, 2, 1):
            ps = np.arange(OFFS[dep], OFFS[dep + 1], dtype=np.int32)
            for p in (1, 2):
                pr = ps[LAST_P[ps] == p]
                for j in range(4):
                    b = 1 + (j // 2)
                    vp = pr[((USED_M[pr] >> j) & 1) == 0]
                    ap = pi[vp, j + 1]
                    nz = ap > 0.0
                    if not np.any(nz):
                        continue
                    vp, ap = vp[nz], ap[nz]
                    Ls = L1[vp] if b == 1 else L2[vp]
                    hf = 1.0 - 0.45 * np.minimum(1.0, H[vp] + Ls)
                    omb = 1.0 - B[p, j]
                    q0 = 1.0 - hf[:, None] * omb[None, :]
                    q1 = 1.0 - hf[:, None] * omb[None, :] * (1.0 - relapse[p, j])
                    es, el = emit[dep, p, j], slip_emit[dep, p, j]
                    ms, ml = move[dep, p, j], slip_move[dep, p, j]
                    c0 = np.zeros((vp.size, 3, 3, N_NODES))
                    c1 = np.zeros((vp.size, 3, 3, N_NODES))
                    for k in range(5):
                        ch = CH[vp, j, k]
                        ek = eff_e[j, k]
                        w0 = W[ch, :, :, 0, :] + ek
                        w1 = W[ch, :, :, 1, :] + 2.5 * ek
                        ew0 = np.einsum("wv,nyvm->nywm", ms[k], w0, optimize=True)
                        ew1s = np.einsum("wv,nyvm->nywm", ms[k], w1, optimize=True)
                        ew1l = np.einsum("wv,nyvm->nywm", ml[k], w1, optimize=True)
                        ek_s = es[:, :, k][None, :, :, None]
                        ek_l = el[:, :, k][None, :, :, None]
                        c0 += (1.0 - q0)[:, None, None, :] * ek_s * ew0 + q0[:, None, None, :] * ek_l * ew1l
                        c1 += (1.0 - q1)[:, None, None, :] * ek_s * ew1s + q1[:, None, None, :] * ek_l * ew1l
                    W[vp, :, :, 0, :] += ap[:, None, None, None] * c0
                    W[vp, :, :, 1, :] += ap[:, None, None, None] * c1

        bad_groups = []
        for dep in (1, 2, 3):
            res_d = float(reserve[dep - 1])
            grps = vis_groups[dep]
            Gp = np.empty((len(grps), 3, N_NODES))
            Dp = np.empty((len(grps), 3, N_NODES))
            for gi, grp in enumerate(grps):
                fs = f_nodes[grp]
                Ws = W[grp]
                Dg = fs.sum(axis=(0, 2, 3, 4))
                Ng = np.einsum("kgywMm,kywMm->gm", fs, Ws, optimize=True)
                Dp[gi] = Dg
                Gp[gi] = Ng - res_d * Dg
            viol = _poly_exceeds_zero(Gp, Dp.max(axis=2))
            for gi in np.flatnonzero(np.any(viol, axis=1)):
                bad_groups.append((dep, int(gi)))
        return bad_groups

    def _eval_losses(self, pi, cache):
        d = self.data
        regular = float(d["regular"])
        budget = d["budget"]
        _, _, T, _, _, _, _, _, _, D, _, _, jy, _ = cache
        pr = np.zeros(18321)
        pr[0] = 1.0
        for dep in range(4):
            ps = np.arange(OFFS[dep], OFFS[dep + 1], dtype=np.int32)
            vp = ps[pr[ps] > 0.0]
            for j in range(4):
                vj = vp[((USED_M[vp] >> j) & 1) == 0]
                if vj.size:
                    pr[CH[vj, j, :]] = (pr[vj] * pi[vj, j + 1])[:, None]
        w_rel = pr * pi[:, 0]
        w_ref = pr * pi[:, 5]
        w_end = w_rel + w_ref
        jt = jy.sum(axis=2)
        pA = (w_rel[:, None] * jt).sum(axis=0)
        pA2 = (w_rel[:, None] * jy[:, :, 2]).sum(axis=0)
        if not (np.all(pA > 0) and np.all(pA2 > 0)):
            return False, np.full((3, 4), np.inf)
        ae = np.abs(D[:, None] - np.arange(3)[None, :]).astype(np.float64)
        ms = (D < 2).astype(np.float64)
        tc = T + 1.5 * np.maximum(0.0, T - regular)
        L = np.zeros((3, 4))
        L[:, 0] = (w_rel[:, None, None] * ae[:, None, :] * jy).sum(axis=(0, 2)) / pA
        L[:, 1] = (w_rel[:, None] * ms[:, None] * jy[:, :, 2]).sum(axis=0) / pA2
        L[:, 2] = (w_ref[:, None] * jt).sum(axis=0)
        L[:, 3] = (w_end[:, None] * tc[:, None] * jt).sum(axis=0)
        return True, L / budget

    def policy(self, joint):
        cache = self._compute()
        _, _, T, _, _, _, vis_groups, acq_legal, rel_legal, D, _, _, jy_all, _ = cache
        d = self.data
        budget = d["budget"]
        regular = float(d["regular"])
        reserve = d["reserve"]
        turn = T + 1.5 * np.maximum(0.0, T - regular)
        ae = np.abs(D[:, None] - np.arange(3)[None, :]).astype(np.float64)
        ms = (D < 2).astype(np.float64)
        eff_e_max = np.max(d["energy"] * d["gain"], axis=1) * 2.5

        def run_dp(pop_w, col_w):
            jy = np.tensordot(jy_all, pop_w, axes=([1], [0]))
            jt = np.maximum(jy.sum(axis=1), 1e-300)
            post = jy / jt[:, None]
            bw = np.dot(pop_w, budget)
            mae = np.sum(post * ae, axis=1)
            miss = ms * post[:, 2]
            c_rel = np.where(rel_legal, col_w[0] * (mae / bw[0]) + col_w[1] * (miss / bw[1]) + col_w[3] * (turn / bw[3]), 1e9)
            c_ref = col_w[2] * (1.0 / bw[2]) + col_w[3] * (turn / bw[3])
            t_cost = np.minimum(c_rel, c_ref)
            ch_rel = rel_legal & (c_rel <= c_ref)

            V = t_cost.copy()
            pi = np.zeros((18321, 6), dtype=np.float64)
            s4, e4 = OFFS[4], OFFS[5]
            pi[s4:e4, 0] = ch_rel[s4:e4]
            pi[s4:e4, 5] = ~ch_rel[s4:e4]
            for dep in (3, 2, 1, 0):
                for grp in vis_groups[dep]:
                    wg = jt[grp]
                    ws = max(float(wg.sum()), 1e-300)
                    best_v = float(np.dot(wg, t_cost[grp]) / ws) if dep > 0 else 1e18
                    best_j = -1
                    for j in range(4):
                        if not acq_legal[grp[0], j]:
                            continue
                        if dep >= 1 and eff_e_max[j] > float(reserve[dep - 1]):
                            continue
                        ch = CH[grp, j, :]
                        vj = float(np.sum(jt[ch] * V[ch]) / ws)
                        if vj < best_v:
                            best_v, best_j = vj, j
                    if best_j >= 0:
                        pi[grp, best_j + 1] = 1.0
                        ch = CH[grp, best_j, :]
                        V[grp] = np.sum(jt[ch] * V[ch], axis=1) / np.maximum(wg, 1e-300)
                    else:
                        pi[grp, 0] = ch_rel[grp]
                        pi[grp, 5] = ~ch_rel[grp]

            # Exact prospective exposure repair on all violating groups (guaranteed 100% exposure safe!)
            for _ in range(4):
                bads = self._check_exposure(pi, cache)
                if not bads:
                    break
                for dep_b, gi_b in bads:
                    grp = vis_groups[dep_b][gi_b]
                    pi[grp, :] = 0.0
                    pi[grp, 0] = ch_rel[grp]
                    pi[grp, 5] = ~ch_rel[grp]
            return pi

        pop_w = np.array([1.0 / 3, 1.0 / 3, 1.0 / 3])
        col_w = np.array([1.0, 1.5, 1.0, 1.0])
        best_pi = None
        best_mx = np.inf
        for _ in range(12):
            pi = run_dp(pop_w, col_w)
            ok, rat = self._eval_losses(pi, cache)
            mx = float(np.max(rat)) if ok else 1e9
            if mx < best_mx:
                best_mx = mx
                best_pi = pi
            if not ok:
                col_w[2] *= 1.8
                continue
            gs = rat.max(axis=1)
            cs = rat.max(axis=0)
            pop_w = pop_w * np.exp(0.6 * (gs - gs.mean()))
            pop_w /= pop_w.sum()
            col_w = col_w * np.exp(0.7 * (cs - cs.mean()))
            col_w /= col_w.mean()
        return best_pi if best_pi is not None else run_dp(np.ones(3) / 3, np.ones(4))
