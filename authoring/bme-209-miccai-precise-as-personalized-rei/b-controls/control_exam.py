"""Parameterized independent wrong controls for Role B discrimination testing.

Selected via env var CONTROL_MODE:
  - standalone_bypass    : simple feasible policy paired with bypass_study.py
  - decoupled_static     : exact joint, static plane order & avg-z safety (ignores thermal/lag/minimax)
  - strong_tuned_det_dp  : exact Reader/joint/Chebyshev-z safety/causal tree + 35-iter MW tuned Bellman DP
  - strong_uniform_avg_lp: exact Reader/joint/Chebyshev-z safety/causal LP optimizing uniform avg over g
  - strong_endpoint_z_lp : exact minimax causal LP checking only endpoints z in {0, 1} for release safety
  - r0_strategy_replay   : Round-0 winning strategy (full-observability MDP ignoring pending-lag causality,
                           z-correlation across steps, and worst-case-z bounds)
"""
import os
import numpy as np
from numpy.polynomial import chebyshev as C
from scipy import sparse
from scipy.optimize import linprog
from .environment import Environment


def _build_tree():
    histories = [()]
    layer_ranges = [(0, 1)]
    parents = [-1]
    last_action = [0]
    last_code = [-1]
    depth_arr = [0]
    used_mask = [0]
    slot_codes = [[-1, -1, -1, -1]]
    for d in range(1, 5):
        start = len(histories)
        ps, pe = layer_ranges[d - 1]
        for pid in range(ps, pe):
            h = histories[pid]
            um = used_mask[pid]
            sc = slot_codes[pid]
            for a in range(1, 5):
                j = a - 1
                if um & (1 << j):
                    continue
                for k in range(5):
                    histories.append(h + ((a, k),))
                    parents.append(pid)
                    last_action.append(a)
                    last_code.append(k)
                    depth_arr.append(d)
                    used_mask.append(um | (1 << j))
                    nsc = list(sc)
                    nsc[j] = k
                    slot_codes.append(nsc)
        layer_ranges.append((start, len(histories)))
    sc_arr = np.array(slot_codes, dtype=np.int32)
    return {
        "layer_ranges": layer_ranges,
        "parents": np.array(parents, dtype=np.int32),
        "last_action": np.array(last_action, dtype=np.int32),
        "last_code": np.array(last_code, dtype=np.int32),
        "depth": np.array(depth_arr, dtype=np.int32),
        "used_mask": np.array(used_mask, dtype=np.int32),
        "readout_codes": np.where(sc_arr == -1, 4, sc_arr),
        "has_usable": np.any((sc_arr >= 0) & (sc_arr <= 3), axis=1),
    }


TREE = _build_tree()
_GL_X, _GL_W = np.polynomial.legendre.leggauss(8)
Z_GL = 0.5 * (_GL_X + 1.0)
W_GL = 0.5 * _GL_W
CHEB_N = 10
U_CHEB = -np.cos(np.pi * np.arange(CHEB_N) / (CHEB_N - 1))
Z_CHEB = 0.5 * (U_CHEB + 1.0)
T_CHEB_INV = np.linalg.inv(C.chebvander(U_CHEB, CHEB_N - 1))
U_GRID = np.linspace(-1.0, 1.0, 65)
T_GRID_MAT = C.chebvander(U_GRID, CHEB_N - 1)


class Exam(Environment):
    def __init__(self, data, logits):
        super().__init__(6)
        self.data = {k: v.copy() if isinstance(v, np.ndarray) else v for k, v in data.items()}
        self.logits = np.asarray(logits, dtype=np.float64).copy()
        self.mode = os.environ.get("CONTROL_MODE", "strong_tuned_det_dp")
        self._info = None

    def _compute_all(self):
        if self._info is not None:
            return self._info
        data = self.data
        N = 18321
        parents = TREE["parents"]
        last_action = TREE["last_action"]
        last_code = TREE["last_code"]
        used_mask = TREE["used_mask"]
        layer_ranges = TREE["layer_ranges"]

        seconds = data["seconds"]
        energy = data["energy"]
        tau = data["tau"]
        lag = data["lag"]
        limit = float(data["limit"])
        regular = float(data["regular"])
        prior = data["prior"]
        tilt = data["tilt"]
        strain = data["strain"]
        emit = data["emit"]
        slip_emit = data["slip_emit"]
        move = data["move"]
        slip_move = data["slip_move"]

        t_arr = np.zeros(N)
        F_arr = np.zeros(N)
        H_arr = np.zeros(N)
        L1_arr = np.zeros(N)
        L2_arr = np.zeros(N)
        p_arr = np.zeros(N, dtype=np.int32)
        step_finish = np.full((N, 4), np.inf)
        step_action = np.zeros((N, 4), dtype=np.int32)
        step_code = np.full((N, 4), -1, dtype=np.int32)
        step_flag = np.full((N, 4), -1, dtype=np.int32)

        for d in range(1, 5):
            s_i, e_i = layer_ranges[d]
            idx = np.arange(s_i, e_i)
            par = parents[idx]
            act = last_action[idx]
            j = act - 1
            b = 1 + (j // 2)
            k = last_code[idx]
            p_prev = p_arr[par]
            dt = seconds[d - 1, p_prev, j, k]
            en = energy[j, k]
            t_new = t_arr[par] + dt
            H_new = H_arr[par] * np.exp(-dt / tau[0]) + 0.6 * en
            L1_new = L1_arr[par] * np.exp(-dt / tau[1]) + 0.4 * en * (b == 1)
            L2_new = L2_arr[par] * np.exp(-dt / tau[1]) + 0.4 * en * (b == 2)
            F_job = np.where(k != 4, np.maximum(F_arr[par], t_new) + lag[j], F_arr[par])

            t_arr[idx] = t_new
            F_arr[idx] = F_job
            H_arr[idx] = H_new
            L1_arr[idx] = L1_new
            L2_arr[idx] = L2_new
            p_arr[idx] = b
            if d > 1:
                step_finish[idx, : d - 1] = step_finish[par, : d - 1]
                step_action[idx, : d - 1] = step_action[par, : d - 1]
                step_code[idx, : d - 1] = step_code[par, : d - 1]
                step_flag[idx, : d - 1] = step_flag[par, : d - 1]
            step_finish[idx, d - 1] = np.where(k != 4, F_job, -1.0)
            step_action[idx, d - 1] = act
            step_code[idx, d - 1] = k
            step_flag[idx, d - 1] = np.where(k <= 2, 0, k)

        legal_acq = np.zeros((N, 4), dtype=bool)
        for d in range(4):
            s_i, e_i = layer_ranges[d]
            idx = np.arange(s_i, e_i)
            p_cur = p_arr[idx]
            um = used_mask[idx]
            for j in range(4):
                b = 1 + (j // 2)
                unused = (um & (1 << j)) == 0
                dt_all = seconds[d, p_cur, j, :]
                en_all = energy[j, :][None, :]
                t_next = t_arr[idx, None] + dt_all
                H_next = H_arr[idx, None] * np.exp(-dt_all / tau[0]) + 0.6 * en_all
                L1_next = L1_arr[idx, None] * np.exp(-dt_all / tau[1]) + (0.4 * en_all if b == 1 else 0.0)
                L2_next = L2_arr[idx, None] * np.exp(-dt_all / tau[1]) + (0.4 * en_all if b == 2 else 0.0)
                ok_t = np.all(t_next <= limit + 1e-9, axis=1)
                ok_h = np.all(H_next + np.maximum(L1_next, L2_next) <= 1.0 + 1e-9, axis=1)
                legal_acq[idx, j] = unused & ok_t & ok_h

        vis_id = np.zeros(N, dtype=np.int32)
        vis_map = {(): 0}
        vis_parent = [-1]
        vis_last_act = [0]
        vis_depth = [0]
        vis_rows = [[0]]
        for d in range(1, 5):
            s_i, e_i = layer_ranges[d]
            for h in range(s_i, e_i):
                t_cur = t_arr[h]
                sig = tuple(
                    (
                        int(step_action[h, r]),
                        int(step_flag[h, r]),
                        int(step_code[h, r])
                        if (int(step_code[h, r]) == 4 or step_finish[h, r] <= t_cur + 1e-9)
                        else -1,
                    )
                    for r in range(d)
                )
                vid = vis_map.get(sig)
                if vid is None:
                    vid = len(vis_map)
                    vis_map[sig] = vid
                    vis_parent.append(int(vis_id[parents[h]]))
                    vis_last_act.append(int(last_action[h]))
                    vis_depth.append(d)
                    vis_rows.append([h])
                else:
                    vis_rows[vid].append(h)
                vis_id[h] = vid

        n_vis = len(vis_map)
        vis_legal_acq = np.zeros((n_vis, 4), dtype=bool)
        for vid in range(n_vis):
            vis_legal_acq[vid] = legal_acq[vis_rows[vid][0]]

        Z_ALL = np.concatenate([Z_GL, Z_CHEB])
        nZ = len(Z_ALL)
        z = Z_ALL[None, None, :]
        B_pjz = (
            strain[:, :, 0:1] * (1.0 - z) ** 2
            + 2.0 * strain[:, :, 1:2] * z * (1.0 - z)
            + strain[:, :, 2:3] * z ** 2
        )
        K_norm = np.einsum("dpjywk,dpjkwv->dpjykwv", emit, move)
        K_slip = np.einsum("dpjywk,dpjkwv->dpjykwv", slip_emit, slip_move)
        K_diff = K_slip - K_norm

        P_z = np.empty((N, 3, 3, 3, nZ), dtype=np.float64)
        P_z[0] = prior[:, :, :, None] * (
            1.0 + tilt[:, :, :, None] * (2.0 * Z_ALL - 1.0)[None, None, None, :]
        )
        for d in range(1, 5):
            s_i, e_i = layer_ranges[d]
            idx = np.arange(s_i, e_i)
            par = parents[idx]
            j = last_action[idx] - 1
            b = 1 + (j // 2)
            k = last_code[idx]
            p_prev = p_arr[par]
            Lb_prev = np.where(b == 1, L1_arr[par], L2_arr[par])
            load_factor = 0.45 * np.minimum(1.0, H_arr[par] + Lb_prev)
            q_step = 1.0 - (1.0 - B_pjz[p_prev, j, :]) * (1.0 - load_factor[:, None])
            kn = K_norm[d - 1, p_prev, j, :, k, :, :]
            kd = K_diff[d - 1, p_prev, j, :, k, :, :]
            P_par = P_z[par]
            P_z[idx] = (
                np.einsum("mgywz,mywv->mgyvz", P_par, kn)
                + q_step[:, None, None, None, :] * np.einsum("mgywz,mywv->mgyvz", P_par, kd)
            )

        joint = np.tensordot(P_z[:, :, :, :, :8], W_GL, axes=([-1], [0]))
        rc = TREE["readout_codes"]
        D_arr = np.argmax(self.logits[rc[:, 0], rc[:, 1], rc[:, 2], rc[:, 3]], axis=1)

        P_gy_cheb = P_z[:, :, :, :, 8:].sum(axis=3)
        cheb_gy = np.tensordot(P_gy_cheb, T_CHEB_INV.T, axes=([-1], [0]))
        vals_gy_grid = np.tensordot(cheb_gy, T_GRID_MAT.T, axes=([-1], [0]))
        denom_grid = vals_gy_grid.sum(axis=2)
        y_bad = np.where(D_arr == 2, 0, 2)
        bound = np.where(D_arr == 2, 0.20, 0.16)
        ratio_grid = vals_gy_grid[np.arange(N), :, y_bad, :] / denom_grid
        max_ratio_grid = ratio_grid.max(axis=2)

        # Endpoint-only mask
        end_ratio = np.maximum(ratio_grid[:, :, 0], ratio_grid[:, :, -1])
        safe_rel_endpoints = TREE["has_usable"].copy()
        safe_rel_endpoints[0] = False
        safe_rel_endpoints[np.any(end_ratio > bound[:, None], axis=1)] = False

        # Avg-z (from marginalized joint) mask
        J_gy = joint.sum(axis=3)
        J_g = J_gy.sum(axis=2)
        avg_ratio = J_gy[np.arange(N), :, y_bad] / np.maximum(J_g, 1e-30)
        safe_rel_avg = TREE["has_usable"].copy()
        safe_rel_avg[0] = False
        safe_rel_avg[np.any(avg_ratio > bound[:, None], axis=1)] = False

        # Exact worst-case-z mask
        safe_rel = TREE["has_usable"].copy()
        safe_rel[0] = False
        safe_rel[np.any(max_ratio_grid > bound[:, None], axis=1)] = False
        near_rows = np.where(safe_rel & np.any(max_ratio_grid > bound[:, None] - 0.03, axis=1))[0]
        cheb_denom = cheb_gy.sum(axis=2)
        for h in near_rows:
            yb = y_bad[h]
            tau_b = bound[h]
            for g in range(3):
                c = cheb_gy[h, g, yb] - tau_b * cheb_denom[h, g]
                dc = C.chebder(c)
                pts = [-1.0, 1.0]
                if np.max(np.abs(dc)) > 1e-18:
                    roots = C.chebroots(dc)
                    rr = roots[np.abs(roots.imag) < 1e-9].real
                    rr = rr[(rr > -1.0) & (rr < 1.0)]
                    pts.extend(rr.tolist())
                pts = np.array(pts)
                if np.max(C.chebval(pts, cheb_gy[h, g, yb]) / C.chebval(pts, cheb_denom[h, g])) > tau_b:
                    safe_rel[h] = False
                    break

        T_arr = np.maximum(t_arr, F_arr)
        T_cost = T_arr + 1.5 * np.maximum(0.0, T_arr - regular)
        self._info = {
            "joint": joint,
            "J_gy": J_gy,
            "J_g": J_g,
            "D": D_arr,
            "legal_acq": legal_acq,
            "safe_rel": safe_rel,
            "safe_rel_endpoints": safe_rel_endpoints,
            "safe_rel_avg": safe_rel_avg,
            "vis_id": vis_id,
            "vis_parent": np.array(vis_parent, dtype=np.int32),
            "vis_last_act": np.array(vis_last_act, dtype=np.int32),
            "vis_depth": np.array(vis_depth, dtype=np.int32),
            "vis_rows": vis_rows,
            "vis_legal_acq": vis_legal_acq,
            "n_vis": n_vis,
            "T_cost": T_cost,
        }
        return self._info

    def joint(self):
        if self.mode == "r0_strategy_replay":
            # Round-0 Markovian joint: ignores z-correlation across steps and thermal slip dynamics
            data = self.data
            N = 18321
            joint = np.zeros((N, 3, 3, 3), dtype=np.float64)
            joint[0] = data["prior"]
            parents = TREE["parents"]
            last_action = TREE["last_action"]
            last_code = TREE["last_code"]
            layer_ranges = TREE["layer_ranges"]
            p_arr = np.zeros(N, dtype=np.int32)
            K = np.einsum("dpjywk,dpjkwv->dpjykwv", data["emit"], data["move"])
            for d in range(1, 5):
                s_i, e_i = layer_ranges[d]
                idx = np.arange(s_i, e_i)
                par = parents[idx]
                j = last_action[idx] - 1
                k = last_code[idx]
                p_arr[idx] = 1 + (j // 2)
                kn = K[d - 1, p_arr[par], j, :, k, :, :]
                joint[idx] = np.einsum("mgyw,mywv->mgyv", joint[par], kn)
            return joint
        return self._compute_all()["joint"].copy()

    def _eval(self, pol, info):
        pi = pol / pol.sum(axis=1, keepdims=True)
        R = np.zeros(18321)
        R[0] = 1.0
        for d in range(1, 5):
            s_i, e_i = TREE["layer_ranges"][d]
            idx = np.arange(s_i, e_i)
            R[idx] = R[TREE["parents"][idx]] * pi[TREE["parents"][idx], TREE["last_action"][idx]]
        u_rel = R * pi[:, 0]
        u_ref = R * pi[:, 5]
        u_stop = u_rel + u_ref
        abs_err = np.abs(info["D"][:, None] - np.arange(3)[None, :])
        miss_ind = (info["D"] < 2).astype(np.float64)
        losses = np.zeros((3, 4))
        for g in range(3):
            pA = float(np.dot(u_rel, info["J_g"][:, g]))
            pAY2 = float(np.dot(u_rel, info["J_gy"][:, g, 2]))
            if pA <= 0 or pAY2 <= 0:
                return np.full((3, 4), np.inf), np.full(4, np.inf)
            losses[g, 0] = float(np.sum(u_rel[:, None] * info["J_gy"][:, g, :] * abs_err)) / pA
            losses[g, 1] = float(np.dot(u_rel, info["J_gy"][:, g, 2] * miss_ind)) / pAY2
            losses[g, 2] = float(np.dot(u_ref, info["J_g"][:, g]))
            losses[g, 3] = float(np.dot(u_stop, info["J_g"][:, g] * info["T_cost"]))
        return losses, (losses / self.data["budget"]).max(axis=0)

    def _solve_lp(self, info, uniform_pop=False, safe_mask=None, ignore_causality=False):
        budget = self.data["budget"]
        safe_rel = info["safe_rel"] if safe_mask is None else safe_mask
        if ignore_causality:
            n_vis = 18321
            vis_id = np.arange(18321, dtype=np.int32)
            vis_parent = TREE["parents"]
            vis_last_act = TREE["last_action"]
            vis_depth = TREE["depth"]
            vis_rows = [[h] for h in range(18321)]
            vis_legal_acq = info["legal_acq"]
        else:
            n_vis = info["n_vis"]
            vis_id = info["vis_id"]
            vis_parent = info["vis_parent"]
            vis_last_act = info["vis_last_act"]
            vis_depth = info["vis_depth"]
            vis_rows = info["vis_rows"]
            vis_legal_acq = info["vis_legal_acq"]

        reachable = np.zeros(n_vis, dtype=bool)
        reachable[0] = True
        for vid in range(1, n_vis):
            pv = int(vis_parent[vid])
            pa = int(vis_last_act[vid])
            if reachable[pv] and vis_legal_acq[pv, pa - 1]:
                reachable[vid] = True

        acq_var = {}
        n_vars = 0
        for vid in range(n_vis):
            if reachable[vid] and vis_depth[vid] < 4:
                for j in range(4):
                    if vis_legal_acq[vid, j]:
                        acq_var[(vid, j + 1)] = n_vars
                        n_vars += 1
        stop_var = np.full(n_vis, -1, dtype=np.int32)
        for vid in range(1, n_vis):
            if not reachable[vid]:
                continue
            if vis_depth[vid] < 4:
                stop_var[vid] = n_vars
                n_vars += 1
            else:
                stop_var[vid] = acq_var[(int(vis_parent[vid]), int(vis_last_act[vid]))]

        eq_r, eq_c, eq_v, b_eq = [], [], [], []
        ei = 0
        for j in range(4):
            if (0, j + 1) in acq_var:
                eq_r.append(ei); eq_c.append(acq_var[(0, j + 1)]); eq_v.append(1.0)
        b_eq.append(1.0); ei += 1
        for vid in range(1, n_vis):
            if not reachable[vid] or vis_depth[vid] == 4:
                continue
            eq_r.append(ei); eq_c.append(int(stop_var[vid])); eq_v.append(1.0)
            for j in range(4):
                if (vid, j + 1) in acq_var:
                    eq_r.append(ei); eq_c.append(acq_var[(vid, j + 1)]); eq_v.append(1.0)
            eq_r.append(ei); eq_c.append(acq_var[(int(vis_parent[vid]), int(vis_last_act[vid]))]); eq_v.append(-1.0)
            b_eq.append(0.0); ei += 1

        rel_var = np.full(18321, -1, dtype=np.int32)
        ub_r, ub_c, ub_v, b_ub0 = [], [], [], []
        ui = 0
        for h in range(1, 18321):
            vid = int(vis_id[h])
            if reachable[vid] and safe_rel[h]:
                rv = n_vars; n_vars += 1; rel_var[h] = rv
                ub_r.append(ui); ub_c.append(rv); ub_v.append(1.0)
                ub_r.append(ui); ub_c.append(int(stop_var[vid])); ub_v.append(-1.0)
                b_ub0.append(0.0); ui += 1

        A_eq = sparse.csc_matrix((eq_v, (eq_r, eq_c)), shape=(ei, n_vars))
        b_eq = np.array(b_eq)
        A_ub0 = sparse.csc_matrix((ub_v, (ub_r, ub_c)), shape=(ui, n_vars))
        b_ub0 = np.array(b_ub0)

        abs_err = np.abs(info["D"][:, None] - np.arange(3)[None, :])
        miss_ind = (info["D"] < 2).astype(np.float64)
        pA = np.zeros((3, n_vars)); pAY2 = np.zeros((3, n_vars))
        err = np.zeros((3, n_vars)); miss = np.zeros((3, n_vars))
        ref = np.zeros((3, n_vars)); tm = np.zeros((3, n_vars))
        for h in range(1, 18321):
            vid = int(vis_id[h])
            if not reachable[vid]:
                continue
            sv = int(stop_var[vid]); rv = int(rel_var[h])
            for g in range(3):
                jg = info["J_g"][h, g]
                ref[g, sv] += jg
                tm[g, sv] += jg * info["T_cost"][h]
                if rv >= 0:
                    pA[g, rv] += jg
                    pAY2[g, rv] += info["J_gy"][h, g, 2]
                    err[g, rv] += np.dot(info["J_gy"][h, g, :], abs_err[h])
                    miss[g, rv] += info["J_gy"][h, g, 2] * miss_ind[h]
                    ref[g, rv] -= jg

        c0 = np.zeros(n_vars)
        def check(rho):
            re, rh = [], []
            if not uniform_pop:
                for g in range(3):
                    re.append(err[g] - rho * budget[g, 0] * pA[g]); rh.append(0.0)
                    re.append(miss[g] - rho * budget[g, 1] * pAY2[g]); rh.append(0.0)
                    re.append(ref[g]); rh.append(rho * budget[g, 2])
                    re.append(tm[g]); rh.append(rho * budget[g, 3])
                    re.append(-pAY2[g]); rh.append(-1e-4)
            else:
                Ba = budget.mean(axis=0)
                re.append(err.mean(axis=0) - rho * Ba[0] * pA.mean(axis=0)); rh.append(0.0)
                re.append(miss.mean(axis=0) - rho * Ba[1] * pAY2.mean(axis=0)); rh.append(0.0)
                re.append(ref.mean(axis=0)); rh.append(rho * Ba[2])
                re.append(tm.mean(axis=0)); rh.append(rho * Ba[3])
                for g in range(3):
                    re.append(-pAY2[g]); rh.append(-1e-4)
            A_ub = sparse.vstack([A_ub0, sparse.csc_matrix(np.vstack(re))], format="csc")
            b_ub = np.concatenate([b_ub0, np.array(rh)])
            return linprog(c0, A_ub=A_ub, b_ub=b_ub, A_eq=A_eq, b_eq=b_eq, bounds=(0, 1), method="highs-ipm")

        lo, hi = 0.0, 2.0
        res = check(hi)
        while not res.success and hi < 32.0:
            hi *= 2.0
            res = check(hi)
        best_x = res.x
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            r = check(mid)
            if r.success:
                hi = mid; best_x = r.x
            else:
                lo = mid

        pol = np.zeros((18321, 6))
        for j in range(4):
            if (0, j + 1) in acq_var:
                pol[0, j + 1] = max(0.0, best_x[acq_var[(0, j + 1)]])
        pol[0] /= pol[0].sum()
        for vid in range(1, n_vis):
            rows = vis_rows[vid]
            if not reachable[vid]:
                for h in rows: pol[h, 5] = 1.0
                continue
            r_v = float(best_x[acq_var[(int(vis_parent[vid]), int(vis_last_act[vid]))]])
            if r_v <= 1e-13:
                for h in rows: pol[h, 5] = 1.0
                continue
            ap = np.zeros(4)
            if vis_depth[vid] < 4:
                for j in range(4):
                    if (vid, j + 1) in acq_var:
                        ap[j] = max(0.0, best_x[acq_var[(vid, j + 1)]]) / r_v
            if ap.sum() > 1.0:
                ap /= ap.sum()
            rem = max(0.0, 1.0 - ap.sum())
            xs = max(0.0, float(best_x[int(stop_var[vid])]))
            for h in rows:
                pol[h, 1:5] = ap
                rv = int(rel_var[h])
                if rv >= 0 and xs > 1e-15:
                    f = np.clip(best_x[rv] / xs, 0.0, 1.0)
                    pol[h, 0] = rem * f
                    pol[h, 5] = rem * (1.0 - f)
                else:
                    pol[h, 5] = rem
        return pol

    def _solve_tuned_det_dp(self, info, n_iters=35):
        budget = self.data["budget"]
        safe_rel = info["safe_rel"]
        n_vis = info["n_vis"]
        vis_parent = info["vis_parent"]
        vis_last_act = info["vis_last_act"]
        vis_depth = info["vis_depth"]
        vis_rows = info["vis_rows"]
        vis_legal_acq = info["vis_legal_acq"]
        J_gy, J_g, D, T_cost = info["J_gy"], info["J_g"], info["D"], info["T_cost"]
        abs_err = np.abs(D[:, None] - np.arange(3)[None, :])
        miss_ind = (D < 2).astype(np.float64)

        vis_children = [{} for _ in range(n_vis)]
        for vid in range(1, n_vis):
            vis_children[int(vis_parent[vid])].setdefault(int(vis_last_act[vid]), []).append(vid)
        by_depth = [[] for _ in range(5)]
        for vid in range(n_vis):
            by_depth[vis_depth[vid]].append(vid)

        err_hg = np.einsum("hgy,hy->hg", J_gy, abs_err)
        miss_hg = J_gy[:, :, 2] * miss_ind[:, None]
        time_hg = J_g * T_cost[:, None]

        W = np.ones((3, 4)) / 12.0
        best_max = np.inf
        best_pol = None
        rho_est = 0.9
        for it in range(n_iters):
            rel_c = np.zeros(18321)
            ref_c = np.zeros(18321)
            for g in range(3):
                rel_c += (W[g, 0] / budget[g, 0]) * (err_hg[:, g] - rho_est * budget[g, 0] * J_g[:, g])
                rel_c += (W[g, 1] / budget[g, 1]) * (miss_hg[:, g] - rho_est * budget[g, 1] * J_gy[:, g, 2])
                rel_c += (W[g, 3] / budget[g, 3]) * time_hg[:, g]
                ref_c += (W[g, 2] / budget[g, 2]) * J_g[:, g]
                ref_c += (W[g, 3] / budget[g, 3]) * time_hg[:, g]
            choose_rel = safe_rel & (rel_c < ref_c)
            term_h = np.where(choose_rel, rel_c, ref_c)

            V = np.zeros(n_vis)
            act_choice = np.zeros(n_vis, dtype=np.int32)
            for d in range(4, -1, -1):
                for vid in by_depth[d]:
                    sc = sum(term_h[h] for h in vis_rows[vid])
                    if d == 4:
                        V[vid] = sc; act_choice[vid] = 0
                    else:
                        bc = np.inf if d == 0 else sc
                        ba = 0
                        for j in range(4):
                            if vis_legal_acq[vid, j]:
                                ca = sum(V[cv] for cv in vis_children[vid].get(j + 1, ()))
                                if ca < bc:
                                    bc = ca; ba = j + 1
                        V[vid] = bc; act_choice[vid] = ba
            pol = np.zeros((18321, 6))
            for vid in range(n_vis):
                a = act_choice[vid]
                for h in vis_rows[vid]:
                    if a > 0:
                        pol[h, a] = 1.0
                    else:
                        pol[h, 0 if choose_rel[h] else 5] = 1.0
            losses, sc = self._eval(pol, info)
            mx = float(sc.max())
            if mx < best_max:
                best_max = mx; best_pol = pol
            ratios = losses / budget
            if np.all(np.isfinite(ratios)):
                rho_est = 0.7 * rho_est + 0.3 * min(mx, 2.0)
                W *= np.exp((1.2 / np.sqrt(it + 1.0)) * (ratios - ratios.mean()))
                W /= W.sum()
            else:
                W[:, 2] *= 1.5; W /= W.sum()
        return best_pol

    def policy(self, joint):
        info = self._compute_all()
        if self.mode == "standalone_bypass":
            return self._solve_lp(info, uniform_pop=False)
        if self.mode == "decoupled_static":
            # Static fixed slot order 1->2->3->4 using avg-z safety (ignores thermal/lag/minimax)
            pol = np.zeros((18321, 6))
            for h in range(18321):
                if h == 0:
                    for j in range(4):
                        if info["legal_acq"][0, j]:
                            pol[0, j + 1] = 1.0
                            break
                elif info["safe_rel_avg"][h]:
                    pol[h, 0] = 1.0
                else:
                    picked = False
                    for j in range(4):
                        if info["legal_acq"][h, j]:
                            pol[h, j + 1] = 1.0
                            picked = True
                            break
                    if not picked:
                        pol[h, 5] = 1.0
            return pol
        if self.mode == "strong_tuned_det_dp":
            return self._solve_tuned_det_dp(info, n_iters=35)
        if self.mode == "strong_uniform_avg_lp":
            return self._solve_lp(info, uniform_pop=True)
        if self.mode == "strong_endpoint_z_lp":
            return self._solve_lp(info, uniform_pop=False, safe_mask=info["safe_rel_endpoints"])
        if self.mode == "r0_strategy_replay":
            # Round-0 full-observability MDP minimax LP ignoring pending-report causality & worst-case-z
            return self._solve_lp(info, uniform_pop=False, safe_mask=info["safe_rel_avg"], ignore_causality=True)
        raise ValueError(f"Unknown mode: {self.mode}")
