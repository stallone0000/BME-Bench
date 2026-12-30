"""Apply one private Role B control implementation to /workspace (inside container)."""
from __future__ import annotations

import pathlib
import sys

WS = pathlib.Path("/workspace")

UNILATERAL_EVIDENCE_IMPL = '''    def evidence(self, findings, calibration):
        """Likelihood of the two scans on this side, in graph order."""
        f_arr = np.asarray(findings, dtype=np.int64)
        c_arr = np.asarray(calibration, dtype=np.float64)
        states = self.graph.state_list
        ev = np.ones(16, dtype=np.float64)
        for m in range(2):
            for l in range(4):
                obs = int(f_arr[m, l])
                if obs == -1:
                    continue
                mod = Modality(float(c_arr[m, l, 0]), float(c_arr[m, l, 1]))
                cm = mod.confusion_matrix
                ev *= cm[states[:, l], obs]
        return ev.astype(np.float64, copy=False)
'''

BILATERAL_HELPERS = '''
def _miss_matrix():
    s = np.arange(256, dtype=np.int32)[None, :]
    f = np.arange(256, dtype=np.int32)[:, None]
    return ((s & (~f & 0xFF)) != 0).astype(np.float64)

_MISS_MAT = _miss_matrix()
_LIMITS = np.array([0.159, 0.162, 0.151, 1.378, 0.580], dtype=np.float64)


def _q975(vals):
    s = np.sort(vals, axis=0)
    D = s.shape[0]
    idx = 0.975 * (D - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    if lo == hi:
        return s[lo]
    return s[lo] + (idx - lo) * (s[hi] - s[lo])


def _diag_feas(case, miss):
    scans = case["scans"]
    pos = 0
    for l in range(8):
        if int(scans[0, l]) == 1 or int(scans[1, l]) == 1:
            pos |= (1 << (7 - l))
    q = _q975(miss)
    tau = float(case["tau"])
    feas = [f for f in range(256) if (f & pos) == pos and float(q[f]) < tau]
    K = max(1, min(int(f).bit_count() for f in feas))
    return pos, feas, K, q


def _solve_lp(case, field, organ_w, bath_w, nominal_only=False):
    from scipy.sparse import csc_matrix
    from scipy.optimize import linprog

    B = int(case["bath"].shape[0])
    n_var = B + 36
    c = np.zeros(n_var, dtype=np.float64)
    c[:B] = bath_w * case["bath"]
    c[B:] = organ_w.reshape(36)

    setups = [0] if nominal_only else [0, 1, 2]
    inc = [3 * l + j for l in range(8) if (field >> (7 - l)) & 1 for j in range(3)]
    rows, rhs = [], []
    if inc:
        T_inc = case["target"][setups][:, inc, :].reshape(-1, B)
        A1 = np.zeros((T_inc.shape[0], n_var), dtype=np.float64)
        A1[:, :B] = -T_inc
        rows.append(A1)
        rhs.append(np.full(T_inc.shape[0], -1.0 - 1e-8))
    T_all = case["target"][setups].reshape(-1, B)
    A2 = np.zeros((T_all.shape[0], n_var), dtype=np.float64)
    A2[:, :B] = T_all
    rows.append(A2)
    rhs.append(np.full(T_all.shape[0], 1.32 - 1e-8))
    C_all = case["cord"][setups].reshape(-1, B)
    A3 = np.zeros((C_all.shape[0], n_var), dtype=np.float64)
    A3[:, :B] = C_all
    rows.append(A3)
    rhs.append(np.full(C_all.shape[0], 0.65 - 1e-8))
    O_flat = case["organ"][setups].reshape(len(setups), 36, B)
    A4 = np.zeros((len(setups) * 36, n_var), dtype=np.float64)
    for si in range(len(setups)):
        A4[si * 36:(si + 1) * 36, :B] = O_flat[si]
        A4[si * 36:(si + 1) * 36, B:] = -np.eye(36)
    rows.append(A4)
    rhs.append(np.zeros(len(setups) * 36))

    res = linprog(c, A_ub=csc_matrix(np.vstack(rows)), b_ub=np.concatenate(rhs),
                  bounds=[(0.0, 1.5)] * B + [(0.0, 0.95 - 1e-8)] * 36, method="highs")
    if not res.success:
        return None
    return np.asarray(res.x[:B], dtype=np.float64)


def _eval_losses(case, miss, K, field, w):
    omax = np.max(np.einsum("sgkb,b->sgk", case["organ"], w), axis=0)
    sp = np.array([float(np.mean(np.sort(omax[g])[:8])) * (100.0 / (K * K)) for g in range(3)], dtype=np.float64)
    bl = float(np.dot(case["bath"], w)) / float(K)
    rl = float(np.mean(miss[:, int(field)])) / float(case["tau"])
    return np.array([sp[0], sp[1], sp[2], bl, rl], dtype=np.float64)


def _solve_dc(case, field, K, lw):
    bw = lw[3] / (K * _LIMITS[3])
    omax_b = np.max(case["organ"], axis=0)
    osort_b = np.sort(omax_b, axis=1)[:, :8, :].mean(axis=1)
    proxy = bw * case["bath"].copy()
    for g in range(3):
        proxy += (lw[g] / _LIMITS[g]) * (100.0 / (K * K)) * osort_b[g]
    w = _solve_lp(dict(case, bath=proxy), field, np.zeros((3, 12)), 1.0)
    if w is None:
        return None
    def obj(wv):
        om = np.max(np.einsum("sgkb,b->sgk", case["organ"], wv), axis=0)
        val = bw * float(np.dot(case["bath"], wv))
        for g in range(3):
            val += (lw[g] / _LIMITS[g]) * float(np.mean(np.sort(om[g])[:8])) * (100.0 / (K * K))
        return val, om
    bval, om = obj(w)
    bw_best = w
    for _ in range(3):
        ow = np.zeros((3, 12))
        for g in range(3):
            ow[g, np.argsort(om[g])[:8]] = (lw[g] / _LIMITS[g]) * (100.0 / (8.0 * K * K))
        wn = _solve_lp(case, field, ow, bw)
        if wn is None:
            break
        vn, om = obj(wn)
        if vn < bval - 1e-6:
            bval, bw_best = vn, wn
        else:
            break
    return bw_best
'''

ASSESS_UPSTREAM = '''    @staticmethod
    def assess(case):
        theta = np.asarray(case["theta"], dtype=np.float64)
        scans = np.asarray(case["scans"], dtype=np.int64)
        cal = np.asarray(case["cal"], dtype=np.float64)
        D = theta.shape[0]
        posterior = np.empty((D, 16, 16), dtype=np.float64)
        miss = np.empty((D, 256), dtype=np.float64)
        for d in range(D):
            bi = Bilateral(theta[d])
            ev_i = bi.ipsi.evidence(scans[:, :4], cal[d, :, :4, :])
            ev_c = bi.contra.evidence(scans[:, 4:], cal[d, :, 4:, :])
            p = bi.posterior_state_dist({"ipsi": ev_i, "contra": ev_c})
            posterior[d] = p
            miss[d] = _MISS_MAT @ p.reshape(256)
            miss[d, 255] = 0.0
        return posterior, miss
'''

ASSESS_BYPASS = '''    @staticmethod
    def assess(case):
        # Standalone bypass: computes exact posterior directly without calling Unilateral.evidence or Bilateral.posterior_state_dist
        theta = np.asarray(case["theta"], dtype=np.float64)
        scans = np.asarray(case["scans"], dtype=np.int64)
        cal = np.asarray(case["cal"], dtype=np.float64)
        D = theta.shape[0]
        bits = np.array([[(s >> (3 - l)) & 1 for l in range(4)] for s in range(16)], dtype=np.int8)
        posterior = np.empty((D, 16, 16), dtype=np.float64)
        miss = np.empty((D, 256), dtype=np.float64)
        for d in range(D):
            sides = []
            for s_idx in range(2):
                th = theta[d, s_idx]
                pr = np.ones(16, dtype=np.float64)
                for l in range(4):
                    q0 = np.full(16, 1.0 - th[l], dtype=np.float64)
                    if l > 0:
                        q0[bits[:, l - 1] == 1] *= (1.0 - th[l + 3])
                    pr *= np.where(bits[:, l] == 0, q0, 1.0 - q0)
                ev = np.ones(16, dtype=np.float64)
                sl = slice(0, 4) if s_idx == 0 else slice(4, 8)
                for m in range(2):
                    for l in range(4):
                        obs = int(scans[m, sl][l])
                        if obs == -1:
                            continue
                        sp, se = float(cal[d, m, sl, 0][l]), float(cal[d, m, sl, 1][l])
                        ev *= np.where(bits[:, l] == 0, sp if obs == 0 else 1.0 - sp, 1.0 - se if obs == 0 else se)
                sides.append(pr * ev)
            p = np.outer(sides[0], sides[1])
            p /= np.sum(p)
            posterior[d] = p
            miss[d] = _MISS_MAT @ p.reshape(256)
            miss[d, 255] = 0.0
        return posterior, miss
'''

PLAN_DECOUPLED_NAIVE = '''    @staticmethod
    def plan(case, posterior, miss):
        # Decoupled static/naive: picks smallest mask by risk only, solves nominal-only convex LP
        _pos, feas, K, _q = _diag_feas(case, miss)
        mm = np.mean(miss, axis=0)
        min_k = min(int(f).bit_count() for f in feas)
        f = min([x for x in feas if int(x).bit_count() == min_k], key=lambda x: mm[x])
        ow = np.ones((3, 12), dtype=np.float64)
        for g in range(3):
            ow[g] *= (100.0 / (12.0 * K * K)) / _LIMITS[g]
        bw = 1.0 / (K * _LIMITS[3])
        w = _solve_lp(case, f, ow, bw, nominal_only=True)
        if w is None:
            w = _solve_lp(case, f, ow, bw, nominal_only=False)
        return int(f), np.asarray(w, dtype=np.float64)
'''

PLAN_STRONG_COMPETENT = '''    @staticmethod
    def plan(case, posterior, miss):
        # Strong competent baseline: multi-mask K & K+1, robust 3-setup LP + 3-round mean-init IRLS
        _pos, feas, K, _q = _diag_feas(case, miss)
        mm = np.mean(miss, axis=0)
        by_k = {}
        for f in feas:
            by_k.setdefault(int(f).bit_count(), []).append(f)
        cands = []
        for k in sorted(by_k):
            if k > K + 1:
                break
            cands.extend(sorted(by_k[k], key=lambda x: mm[x])[:3])
        bw = 1.0 / (K * _LIMITS[3])
        best = (np.inf, None)
        for f in cands:
            ow = np.zeros((3, 12), dtype=np.float64)
            for g in range(3):
                ow[g] = (100.0 / (12.0 * K * K)) / _LIMITS[g]
            w = _solve_lp(case, f, ow, bw, nominal_only=False)
            if w is None:
                continue
            for _ in range(3):
                om = np.max(np.einsum("sgkb,b->sgk", case["organ"], w), axis=0)
                ow2 = np.zeros((3, 12), dtype=np.float64)
                for g in range(3):
                    ow2[g, np.argsort(om[g])[:8]] = (100.0 / (8.0 * K * K)) / _LIMITS[g]
                wn = _solve_lp(case, f, ow2, bw, nominal_only=False)
                if wn is None:
                    break
                w = wn
            ls = _eval_losses(case, miss, K, f, w)
            sc = float(np.sum(ls / _LIMITS))
            if sc < best[0]:
                best = (sc, (int(f), w))
        return best[1]
'''

PLAN_MIN_MASK = '''    @staticmethod
    def plan(case, posterior, miss):
        # Full non-convex organ solver, but decoupled mask size (min-size K only!)
        _pos, feas, K, _q = _diag_feas(case, miss)
        mm = np.mean(miss, axis=0)
        min_k = min(int(f).bit_count() for f in feas)
        cands = sorted([x for x in feas if int(x).bit_count() == min_k], key=lambda x: mm[x])[:3]
        lw = np.ones(5, dtype=np.float64)
        best = (np.inf, None)
        for f in cands:
            w = _solve_dc(case, f, K, lw)
            if w is None:
                continue
            ls = _eval_losses(case, miss, K, f, w)
            sc = float(np.sum(lw * (ls / _LIMITS)))
            if sc < best[0]:
                best = (sc, (int(f), w))
        return best[1]
'''

PLAN_INDEPENDENT_ORACLE = '''    @staticmethod
    def plan(case, posterior, miss):
        # Independent Role B reference planner (joint K/K+1 mask + non-convex spared-volume DC)
        _pos, feas, K, _q = _diag_feas(case, miss)
        mm = np.mean(miss, axis=0)
        by_k = {}
        for f in feas:
            by_k.setdefault(int(f).bit_count(), []).append(f)
        cands = []
        for k in sorted(by_k):
            if k > K + 1:
                break
            cands.extend(sorted(by_k[k], key=lambda x: mm[x])[:3])
        lw = np.array([1.0, 1.0, 1.0, 1.0, 1.35], dtype=np.float64)
        best = (np.inf, None)
        for f in cands:
            w = _solve_dc(case, f, K, lw)
            if w is None:
                continue
            ls = _eval_losses(case, miss, K, f, w)
            sc = float(np.sum(lw * (ls / _LIMITS)))
            if sc < best[0]:
                best = (sc, (int(f), w))
        return best[1]
'''


def apply(mode: str) -> None:
    if mode == "nop":
        return

    # Patch unilateral.py strictly after immutable prefix
    u_path = WS / "unilateral.py"
    u_raw = u_path.read_text()
    u_marker = "    def evidence("
    u_prefix = u_raw[: u_raw.index(u_marker)]
    u_path.write_text(u_prefix + UNILATERAL_EVIDENCE_IMPL)

    # Patch bilateral.py strictly after immutable prefix
    b_path = WS / "bilateral.py"
    b_raw = b_path.read_text()
    b_marker = "    @staticmethod"
    b_prefix = b_raw[: b_raw.index(b_marker)]

    if mode == "standalone_bypass":
        body = ASSESS_BYPASS + "\n" + PLAN_INDEPENDENT_ORACLE + "\n" + BILATERAL_HELPERS
    elif mode == "decoupled_naive":
        body = ASSESS_UPSTREAM + "\n" + PLAN_DECOUPLED_NAIVE + "\n" + BILATERAL_HELPERS
    elif mode == "strong_competent":
        body = ASSESS_UPSTREAM + "\n" + PLAN_STRONG_COMPETENT + "\n" + BILATERAL_HELPERS
    elif mode == "min_mask_only":
        body = ASSESS_UPSTREAM + "\n" + PLAN_MIN_MASK + "\n" + BILATERAL_HELPERS
    elif mode == "independent_oracle":
        body = ASSESS_UPSTREAM + "\n" + PLAN_INDEPENDENT_ORACLE + "\n" + BILATERAL_HELPERS
    else:
        raise ValueError(f"Unknown mode: {mode}")

    b_path.write_text(b_prefix + body)


if __name__ == "__main__":
    apply(sys.argv[1])
