"""Apply a Role B blind control or independent oracle to /workspace (preserving immutable prefixes)."""
from __future__ import annotations

import pathlib
import sys

WS = pathlib.Path("/workspace")

UNILAT_EVIDENCE_IMPL = '''    def evidence(self, findings, calibration):
        """Likelihood of the two scans on this side, in graph order."""
        f_arr = np.asarray(findings)
        c_arr = np.asarray(calibration, dtype=np.float64)
        states = self.graph.state_list  # (16, 4)
        ev = np.ones(16, dtype=np.float64)
        for lvl in range(4):
            st = states[:, lvl]
            for m in range(2):
                obs = int(f_arr[m, lvl])
                if obs == -1:
                    continue
                mod = Modality(float(c_arr[m, lvl, 0]), float(c_arr[m, lvl, 1]))
                cm = mod.confusion_matrix
                ev *= cm[st, obs]
        return ev.astype(np.float64)
'''

BILAT_ASSESS_STANDARD = '''    @staticmethod
    def assess(case):
        """Return the per-draw posterior and the joint miss table."""
        theta = case["theta"]
        scans = case["scans"]
        cal = case["cal"]
        D = int(theta.shape[0])
        post = np.empty((D, 16, 16), dtype=np.float64)
        miss = np.empty((D, 256), dtype=np.float64)
        states = np.arange(256, dtype=np.int32)
        omit = ((states[None, :] & (255 ^ states[:, None])) != 0).astype(np.float64)
        sc_i = scans[:, :4]
        sc_c = scans[:, 4:]
        for d in range(D):
            model = Bilateral(theta[d])
            ev_i = model.ipsi.evidence(sc_i, cal[d, :, :4, :])
            ev_c = model.contra.evidence(sc_c, cal[d, :, 4:, :])
            p_d = model.posterior_state_dist({"ipsi": ev_i, "contra": ev_c})
            post[d] = p_d
            miss[d] = omit @ p_d.reshape(256)
        return post, miss
'''

BILAT_ASSESS_BYPASS = '''    @staticmethod
    def assess(case):
        """Standalone bypass: computes exact posterior/miss WITHOUT calling posterior_state_dist or evidence."""
        theta = case["theta"]
        scans = case["scans"]
        cal = case["cal"]
        D = int(theta.shape[0])
        post = np.empty((D, 16, 16), dtype=np.float64)
        miss = np.empty((D, 256), dtype=np.float64)
        states = np.arange(256, dtype=np.int32)
        omit = ((states[None, :] & (255 ^ states[:, None])) != 0).astype(np.float64)
        for d in range(D):
            sides = []
            for s_idx in range(2):
                p = theta[d, s_idx]
                pr = np.ones(16, dtype=np.float64)
                ev = np.ones(16, dtype=np.float64)
                sc_s = scans[:, 4*s_idx:4*(s_idx+1)]
                cl_s = cal[d, :, 4*s_idx:4*(s_idx+1), :]
                for st in range(16):
                    bits = ((st >> 3) & 1, (st >> 2) & 1, (st >> 1) & 1, st & 1)
                    val_p = 1.0
                    val_e = 1.0
                    for j in range(4):
                        q0 = 1.0 - p[j]
                        if j > 0 and bits[j - 1] == 1:
                            q0 *= 1.0 - p[j + 3]
                        val_p *= (1.0 - q0) if bits[j] == 1 else q0
                        for m in range(2):
                            obs = int(sc_s[m, j])
                            if obs == -1:
                                continue
                            spec, sens = float(cl_s[m, j, 0]), float(cl_s[m, j, 1])
                            val_e *= (spec if obs == 0 else 1.0 - spec) if bits[j] == 0 else (1.0 - sens if obs == 0 else sens)
                    pr[st] = val_p
                    ev[st] = val_e
                sides.append(pr * ev)
            joint = np.outer(sides[0], sides[1])
            joint /= np.sum(joint)
            post[d] = joint
            miss[d] = omit @ joint.reshape(256)
        return post, miss
'''

PLANNER_MODULE = '''"""Blind independent planner module for Role B verification & controls."""
from __future__ import annotations

import numpy as np
from scipy.optimize import linprog


def _pct975(vals: np.ndarray) -> float:
    s = np.sort(np.asarray(vals, dtype=np.float64))
    idx = 0.975 * (len(s) - 1)
    lo = int(np.floor(idx))
    hi = int(np.ceil(idx))
    return float(s[lo]) if lo == hi else float(s[lo] + (idx - lo) * (s[hi] - s[lo]))


def _estimate_F_gn(view: np.ndarray, wash: np.ndarray, signal: np.ndarray, live: np.ndarray) -> np.ndarray:
    T = view.shape[0]
    V_l = [view[t, live[t] > 0.5] for t in range(T)]
    y_l = [signal[t, live[t] > 0.5] for t in range(T)]
    if any(len(y) < 4 for y in y_l):
        return np.ones((3, 12), dtype=np.float64)

    gain = np.ones(T, dtype=np.float64)
    bias = np.zeros(T, dtype=np.float64)
    X = np.ones(36, dtype=np.float64)
    for t in range(T):
        rs = V_l[t].sum(axis=1) * (1.0 + wash[t])
        wt = np.ones(len(rs), dtype=np.float64)
        for _ in range(12):
            A = np.column_stack([rs, np.ones_like(rs)])
            AtW = A.T * wt
            sol = np.linalg.lstsq(AtW @ A + 1e-6 * np.eye(2), AtW @ y_l[t], rcond=None)[0]
            gain[t] = float(np.clip(sol[0], 0.3, 3.0))
            bias[t] = float(np.clip(sol[1], -1.0, 1.0))
            r = y_l[t] - (bias[t] + gain[t] * rs)
            mad = float(np.median(np.abs(r)) * 1.4826) + 1e-3
            wt = 1.0 / (1.0 + (r / (1.5 * mad)) ** 2)

    C1 = np.zeros((3, 36), dtype=np.float64)
    for g in range(3):
        C1[g, 12 * g : 12 * (g + 1)] = 1.0 / 12.0
    for _ in range(10):
        res_all = [y_l[t] - (bias[t] + gain[t] * (1.0 + wash[t]) * (V_l[t] @ X)) for t in range(T)]
        cat = np.concatenate(res_all)
        mad = float(np.median(np.abs(cat)) * 1.4826) + 1e-4
        w_list = [1.0 / (1.0 + (r / (1.5 * mad)) ** 2) for r in res_all]
        AtWA = np.zeros((36, 36), dtype=np.float64)
        AtWb = np.zeros(36, dtype=np.float64)
        for t in range(T):
            Vt = gain[t] * (1.0 + wash[t]) * V_l[t]
            Xtw = Vt.T * w_list[t]
            AtWA += Xtw @ Vt
            AtWb += Xtw @ (y_l[t] - bias[t])
        AtWA += 1e-3 * np.eye(36)
        sol = np.linalg.solve(np.block([[AtWA, C1.T], [C1, np.zeros((3, 3))]]), np.concatenate([AtWb, np.ones(3)]))
        X = np.clip(sol[:36], 0.05, 5.0)
        for g in range(3):
            X[12 * g : 12 * (g + 1)] /= X[12 * g : 12 * (g + 1)].mean()
        for t in range(T):
            p_t = (1.0 + wash[t]) * (V_l[t] @ X)
            A = np.column_stack([p_t, np.ones_like(p_t)])
            AtW = A.T * w_list[t]
            gs = np.linalg.lstsq(AtW @ A + 1e-6 * np.eye(2), AtW @ y_l[t], rcond=None)[0]
            gain[t] = float(np.clip(gs[0], 0.35, 2.6))
            bias[t] = float(np.clip(gs[1], -0.8, 0.8))

    if float(np.std(wash)) < 1e-6:
        return X.reshape(3, 12)

    F = X.copy()
    H = X.copy()
    C = np.zeros((6, 88), dtype=np.float64)
    for g in range(3):
        C[g, 12 * g : 12 * (g + 1)] = 1.0 / 12.0
        C[3 + g, 36 + 12 * g : 36 + 12 * (g + 1)] = 1.0 / 12.0

    for it in range(18):
        res_all = [y_l[t] - (bias[t] + gain[t] * (V_l[t] @ (F + wash[t] * H))) for t in range(T)]
        cat = np.concatenate(res_all)
        mad = float(np.median(np.abs(cat)) * 1.4826) + 1e-5
        if it < 6:
            c_cut = max(0.03, 1.8 * mad)
            w_list = [1.0 / (1.0 + (r / c_cut) ** 2) for r in res_all]
        else:
            c_cut = max(0.015, 4.685 * mad)
            w_list = [np.where(np.abs(r) < c_cut, (1.0 - (r / c_cut) ** 2) ** 2, 0.0) for r in res_all]

        JtWJ = np.zeros((88, 88), dtype=np.float64)
        JtWr = np.zeros(88, dtype=np.float64)
        for t in range(T):
            Vt = V_l[t]
            nt = Vt.shape[0]
            Jt = np.zeros((nt, 88), dtype=np.float64)
            Jt[:, 0:36] = gain[t] * Vt
            Jt[:, 36:72] = gain[t] * wash[t] * Vt
            Jt[:, 72 + t] = Vt @ (F + wash[t] * H)
            Jt[:, 80 + t] = 1.0
            Jtw = Jt.T * w_list[t]
            JtWJ += Jtw @ Jt
            JtWr += Jtw @ res_all[t]

        damp = 1e-2 if it < 3 else (1e-4 if it < 8 else 1e-7)
        JtWJ += damp * np.eye(88)
        theta_cur = np.concatenate([F, H, gain, bias])
        c_rhs = np.ones(6) - C @ theta_cur
        KKT = np.block([[JtWJ, C.T], [C, np.zeros((6, 6))]])
        try:
            step = np.linalg.solve(KKT, np.concatenate([JtWr, c_rhs]))[:88]
        except np.linalg.LinAlgError:
            break

        alpha = 1.0 if it >= 3 else 0.7
        F = np.clip(F + alpha * step[0:36], 0.01, 10.0)
        H = np.clip(H + alpha * step[36:72], 0.01, 10.0)
        gain = np.clip(gain + alpha * step[72:80], 0.35, 2.6)
        bias = np.clip(bias + alpha * step[80:88], -0.8, 0.8)
        for g in range(3):
            F[12 * g : 12 * (g + 1)] /= F[12 * g : 12 * (g + 1)].mean()
            H[12 * g : 12 * (g + 1)] /= H[12 * g : 12 * (g + 1)].mean()

    return F.reshape(3, 12)


def _estimate_F_no_H_sep(view: np.ndarray, wash: np.ndarray, signal: np.ndarray, live: np.ndarray) -> np.ndarray:
    T = view.shape[0]
    V_l = [view[t, live[t] > 0.5] for t in range(T)]
    y_l = [signal[t, live[t] > 0.5] for t in range(T)]
    gain = np.ones(T); bias = np.zeros(T); X = np.ones(36)
    w_list = [np.ones(len(y)) for y in y_l]
    for _ in range(18):
        for t in range(T):
            p_t = (1.0 + wash[t]) * (V_l[t] @ X)
            A = np.column_stack([p_t, np.ones_like(p_t)])
            AtW = A.T * w_list[t]
            sol = np.linalg.lstsq(AtW @ A + 1e-6 * np.eye(2), AtW @ y_l[t], rcond=None)[0]
            gain[t] = float(np.clip(sol[0], 0.3, 3.0)); bias[t] = float(np.clip(sol[1], -1.0, 1.0))
        AtWA = np.zeros((36, 36)); AtWb = np.zeros(36)
        for t in range(T):
            Vt = gain[t] * (1.0 + wash[t]) * V_l[t]
            Xtw = Vt.T * w_list[t]
            AtWA += Xtw @ Vt; AtWb += Xtw @ (y_l[t] - bias[t])
        X = np.clip(np.linalg.lstsq(AtWA + 1e-3 * np.eye(36), AtWb, rcond=None)[0], 0.02, 10.0)
        for g in range(3):
            X[12 * g : 12 * (g + 1)] /= X[12 * g : 12 * (g + 1)].mean()
        res_all = [y_l[t] - (bias[t] + gain[t] * (1.0 + wash[t]) * (V_l[t] @ X)) for t in range(T)]
        mad = float(np.median(np.abs(np.concatenate(res_all))) * 1.4826) + 1e-4
        c = max(0.03, 1.5 * mad)
        w_list = [1.0 / (1.0 + (r / c) ** 2) for r in res_all]
    return X.reshape(3, 12)


def _estimate_F_alt_huber(view: np.ndarray, wash: np.ndarray, signal: np.ndarray, live: np.ndarray) -> np.ndarray:
    T = view.shape[0]
    V_l = [view[t, live[t] > 0.5] for t in range(T)]
    y_l = [signal[t, live[t] > 0.5] for t in range(T)]
    gain = np.ones(T); bias = np.zeros(T); F = np.ones(36); H = np.ones(36)
    for t in range(T):
        rs = V_l[t].sum(axis=1) * (1.0 + wash[t])
        wt = np.ones(len(rs))
        for _ in range(10):
            A = np.column_stack([rs, np.ones_like(rs)])
            sol = np.linalg.lstsq((A.T * wt) @ A + 1e-6 * np.eye(2), (A.T * wt) @ y_l[t], rcond=None)[0]
            gain[t] = float(np.clip(sol[0], 0.3, 3.0)); bias[t] = float(np.clip(sol[1], -1.0, 1.0))
            r = y_l[t] - (bias[t] + gain[t] * rs)
            mad = float(np.median(np.abs(r)) * 1.4826) + 1e-3
            wt = np.where(np.abs(r) <= 1.345 * mad, 1.0, 1.345 * mad / (np.abs(r) + 1e-12))
    C = np.zeros((6, 72))
    for g in range(3):
        C[g, 12*g:12*(g+1)] = 1.0 / 12.0
        C[3+g, 36+12*g:36+12*(g+1)] = 1.0 / 12.0
    w_list = [np.ones(len(y)) for y in y_l]
    for it in range(25):
        lam = 5e-2 if it < 4 else (5e-4 if it < 12 else 1e-6)
        AtWA = np.zeros((72, 72)); AtWb = np.zeros(72)
        for t in range(T):
            Vt = gain[t] * V_l[t]
            Xt = np.hstack([Vt, wash[t] * Vt])
            Xtw = Xt.T * w_list[t]
            AtWA += Xtw @ Xt; AtWb += Xtw @ (y_l[t] - bias[t])
        AtWA += lam * np.eye(72); AtWb += lam * np.ones(72)
        sol = np.linalg.solve(np.block([[AtWA, C.T], [C, np.zeros((6, 6))]]), np.concatenate([AtWb, np.ones(6)]))
        F = np.clip(sol[:36], 0.01, 8.0); H = np.clip(sol[36:72], 0.01, 8.0)
        for g in range(3):
            F[12*g:12*(g+1)] /= F[12*g:12*(g+1)].mean()
            H[12*g:12*(g+1)] /= H[12*g:12*(g+1)].mean()
        for t in range(T):
            p_t = V_l[t] @ (F + wash[t] * H)
            A = np.column_stack([p_t, np.ones_like(p_t)])
            AtW = A.T * w_list[t]
            gs = np.linalg.lstsq(AtW @ A + 1e-8 * np.eye(2), AtW @ y_l[t], rcond=None)[0]
            gain[t] = float(np.clip(gs[0], 0.35, 2.6)); bias[t] = float(np.clip(gs[1], -0.8, 0.8))
        res_all = [y_l[t] - (bias[t] + gain[t] * (V_l[t] @ (F + wash[t] * H))) for t in range(T)]
        mad = float(np.median(np.abs(np.concatenate(res_all))) * 1.4826) + 1e-5
        c = max(0.025, 1.5 * mad)
        w_list = [1.0 / (1.0 + (r / c) ** 2) for r in res_all]
    return F.reshape(3, 12)


def solve_plan(case: dict, posterior: np.ndarray, miss: np.ndarray, mode: str = "oracle"):
    scans = case["scans"]
    tau = float(case["tau"])
    pos_mask = 0
    for lvl in range(8):
        if int(scans[0, lvl]) == 1 or int(scans[1, lvl]) == 1:
            pos_mask |= 1 << (7 - lvl)
    q975 = np.array([_pct975(miss[:, f]) for f in range(256)], dtype=np.float64)
    E = [f for f in range(256) if (f & pos_mask) == pos_mask and q975[f] < tau]
    K = max(1, min(bin(f).count("1") for f in E))

    avg_p = posterior.mean(axis=0).reshape(256)
    st = np.arange(256)
    p = np.array([float(avg_p[(st & (1 << (7 - i))) != 0].sum()) for i in range(8)], dtype=np.float64)
    R = max(
        1e-10,
        min(
            sum(p[i] for i in range(8) if not ((f >> (7 - i)) & 1))
            for f in E if bin(f).count("1") <= K
        ),
    )

    if mode == "no_H_sep":
        F_hat = _estimate_F_no_H_sep(case["view"], case["wash"], case["signal"], case["live"])
    elif mode == "alt_huber":
        F_hat = _estimate_F_alt_huber(case["view"], case["wash"], case["signal"], case["live"])
    else:
        F_hat = _estimate_F_gn(case["view"], case["wash"], case["signal"], case["live"])

    include_residual = mode != "decoupled_no_res"
    allow_dvh_4 = mode != "convex_dvh"

    masks_min = [f for f in E if bin(f).count("1") == min(bin(x).count("1") for x in E)]
    masks_min.sort(key=lambda f: sum(p[i] for i in range(8) if not ((f >> (7 - i)) & 1)))
    cand_masks = masks_min[:2]

    B = int(case["bath"].shape[0])
    tgt, org, crd, bath, vol = case["target"], case["organ"], case["cord"], case["bath"], float(case["volume"])

    # Determine protected 8 subregions per organ
    prot_sets = []
    for g in range(3):
        if allow_dvh_4:
            # If F_hat is nearly uniform (boundary cases), pick the 4 subregions with highest avg organ dose as sacrificial!
            if float(np.std(F_hat[g])) < 1e-3:
                avg_dose = org[:, g, :, :].max(axis=0).mean(axis=1)
                order = np.argsort(-avg_dose)  # top 4 highest-dose subregions sacrificial
                prot_sets.append(set(int(x) for x in order[4:]))
            else:
                order = np.argsort(F_hat[g])  # 4 lowest-F sacrificial
                prot_sets.append(set(int(x) for x in order[4:]))
        else:
            prot_sets.append(set(range(12)))

    def _try_lp(field: int, cur_prot_sets: list[set[int]]):
        n_vars = B + 52
        idx_U, idx_d, idx_z = B, B + 36, B + 44
        c = np.zeros(n_vars, dtype=np.float64)
        c[:B] = bath / (K * 1.535)
        for g in range(3):
            c[idx_U + 12 * g : idx_U + 12 * (g + 1)] = F_hat[g] / (12.0 * K * 0.0145)
        if include_residual:
            for i in range(8):
                c[idx_z + i] = p[i] / (R * 0.526)

        A_ub, b_ub = [], []
        for s in range(3):
            for i in range(8):
                inc = (field >> (7 - i)) & 1
                for k in range(3):
                    row_t = tgt[s, 3 * i + k]
                    r = np.zeros(n_vars); r[:B] = row_t
                    A_ub.append(r); b_ub.append(1.32 - 1e-7)
                    if inc:
                        r2 = np.zeros(n_vars); r2[:B] = -row_t
                        A_ub.append(r2); b_ub.append(-1.0 - 1e-7)
                    elif include_residual and p[i] > 0:
                        r2 = np.zeros(n_vars); r2[:B] = -row_t; r2[idx_d + i] = 1.0
                        A_ub.append(r2); b_ub.append(0.0)

        if include_residual:
            for i in range(8):
                if ((field >> (7 - i)) & 1) == 0 and p[i] > 0:
                    for tk in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
                        r = np.zeros(n_vars); r[idx_d + i] = -2.0 * tk; r[idx_z + i] = -1.0
                        A_ub.append(r); b_ub.append(tk * tk - 2.0 * tk)

        for s in range(3):
            for g in range(3):
                for sub in range(12):
                    r = np.zeros(n_vars); r[:B] = org[s, g, sub]; r[idx_U + 12 * g + sub] = -1.0
                    A_ub.append(r); b_ub.append(0.0)

        for s in range(3):
            for k in range(4):
                r = np.zeros(n_vars); r[:B] = crd[s, k]
                A_ub.append(r); b_ub.append(0.65 - 1e-7)

        bounds = [(0.0, 1.5)] * B
        for g in range(3):
            ps = cur_prot_sets[g]
            for sub in range(12):
                bounds.append((0.0, (vol - 1e-7) if sub in ps else (0.95 - 1e-7)))
        bounds += [(0.0, 1.0)] * 16

        res = linprog(c, A_ub=np.array(A_ub), b_ub=np.array(b_ub), bounds=bounds, method="highs")
        if res.success:
            return float(res.fun), res.x[:B].astype(np.float64)
        return None

    best_obj = 1e99
    best_plan = None
    for field in cand_masks:
        got = _try_lp(field, prot_sets)
        if got is not None and got[0] < best_obj:
            best_obj = got[0]
            best_plan = (int(field), got[1])

    if best_plan is None:
        # Fallback for boundary cases where convex_dvh cannot satisfy tight volume=0.05
        fallback_prot = [set(int(x) for x in np.argsort(-org[:, g, :, :].max(axis=0).mean(axis=1))[4:]) for g in range(3)]
        for field in E:
            got = _try_lp(field, fallback_prot)
            if got is not None:
                return int(field), got[1]
        return int(E[0]), np.zeros(B, dtype=np.float64)

    return best_plan
'''


def apply_variant(variant: str) -> None:
    if variant == "nop":
        return

    # Write helper module
    (WS / "_rb_planner.py").write_text(PLANNER_MODULE)

    # Patch unilateral.py strictly after byte 563
    u_raw = (WS / "unilateral.py").read_bytes()
    u_prefix = u_raw[:563]
    (WS / "unilateral.py").write_bytes(u_prefix + UNILAT_EVIDENCE_IMPL.encode("utf-8"))

    # Patch bilateral.py strictly after byte 1027
    b_raw = (WS / "bilateral.py").read_bytes()
    b_prefix = b_raw[:1027]
    assess_code = BILAT_ASSESS_BYPASS if variant == "standalone_bypass" else BILAT_ASSESS_STANDARD
    mode = "oracle" if variant in ("oracle", "standalone_bypass") else variant
    plan_code = f'''
    @staticmethod
    def plan(case, posterior, miss):
        """Return a field mask and machine weights."""
        from _rb_planner import solve_plan
        return solve_plan(case, posterior, miss, mode={mode!r})
'''
    (WS / "bilateral.py").write_bytes(b_prefix + (assess_code + plan_code).encode("utf-8"))


if __name__ == "__main__":
    apply_variant(sys.argv[1])
