"""Independent calibration & exact sequence-form minimax LP analyzer for Role B hidden profiles.

Lives privately in authoring/.../b-controls/ (NEVER shipped inside tasks/.../tests/).
"""

from __future__ import annotations

import sys
import time
import numpy as np
import scipy.sparse as sp
import scipy.optimize as opt

sys.path.insert(0, "/work")
sys.path.insert(0, "/tests")

from afa.reader import StudyReader, load_reader
import ref_engine as re
import hidden_profiles as hp


def build_exact_lp_solver(data, ref: re.ProfileReference):
    """Exact sequence-form minimax LP with lazy cutting-plane separation for prospective exposure."""
    strain = np.asarray(data["strain"], dtype=np.float64)
    emit = np.asarray(data["emit"], dtype=np.float64)
    slip_emit = np.asarray(data["slip_emit"], dtype=np.float64)
    move = np.asarray(data["move"], dtype=np.float64)
    slip_move = np.asarray(data["slip_move"], dtype=np.float64)
    energy = np.asarray(data["energy"], dtype=np.float64)
    gain = np.asarray(data["gain"], dtype=np.float64)
    relapse = np.asarray(data["relapse"], dtype=np.float64)
    reserve = np.asarray(data["reserve"], dtype=np.float64)
    regular = float(np.asarray(data["regular"], dtype=np.float64))
    eff_energy = energy * gain

    one_m_z = 1.0 - re.Z_NODES
    B_bern = (
        strain[:, :, 0:1] * (one_m_z[None, None, :] ** 2)
        + 2.0 * strain[:, :, 1:2] * (re.Z_NODES * one_m_z)[None, None, :]
        + strain[:, :, 2:3] * (re.Z_NODES[None, None, :] ** 2)
    )

    # Index all visible groups across depths 0..4
    # Map row -> (depth, group_global_id)
    row_to_gid = np.full(re.TREE.n_rows, -1, dtype=np.int32)
    gid_rows = []
    gid_depth = []
    for d in range(5):
        for grp in ref.vis_groups_by_depth[d]:
            gid = len(gid_rows)
            gid_rows.append(grp)
            gid_depth.append(d)
            row_to_gid[grp] = gid
    n_gids = len(gid_rows)
    gid_depth = np.array(gid_depth, dtype=np.int32)

    # Variables:
    # 1) x_acq(gid, j) for d in 0..3 where acq_legal[grp[0], j] is True
    # 2) x_rel(r) for d in 1..4 where rel_legal[r] is True
    # 3) x_ref(r) for d in 1..4 (always legal)
    acq_var = {}  # (gid, j) -> var_idx
    var_idx = 0
    for gid in range(n_gids):
        if gid_depth[gid] >= 4:
            continue
        r0 = int(gid_rows[gid][0])
        for j in range(4):
            if ref.acq_legal[r0, j]:
                acq_var[(gid, j)] = var_idx
                var_idx += 1
    n_acq = var_idx

    rel_var = np.full(re.TREE.n_rows, -1, dtype=np.int32)
    for r in range(1, re.TREE.n_rows):
        if ref.rel_legal[r]:
            rel_var[r] = var_idx
            var_idx += 1
    n_rel = var_idx - n_acq

    ref_var = np.full(re.TREE.n_rows, -1, dtype=np.int32)
    for r in range(1, re.TREE.n_rows):
        ref_var[r] = var_idx
        var_idx += 1
    n_vars = var_idx

    # Parent acq variable for each visible group gid (d >= 1):
    # By perfect recall, every row in gid has the same parent gid and last_slot!
    gid_parent_acq = np.full(n_gids, -1, dtype=np.int32)
    for gid in range(1, n_gids):
        r0 = int(gid_rows[gid][0])
        pr = int(re.TREE.parent[r0])
        pgid = int(row_to_gid[pr])
        j = int(re.TREE.last_slot[r0])
        gid_parent_acq[gid] = acq_var.get((pgid, j), -1)

    # Identify reachable gids/rows (those whose ancestor path has all legal acq vars)
    gid_reachable = np.zeros(n_gids, dtype=bool)
    gid_reachable[0] = True
    for gid in range(1, n_gids):
        r0 = int(gid_rows[gid][0])
        pr = int(re.TREE.parent[r0])
        pgid = int(row_to_gid[pr])
        if gid_reachable[pgid] and gid_parent_acq[gid] >= 0:
            gid_reachable[gid] = True

    # Build flow conservation equalities A_eq @ x = b_eq
    eq_rows, eq_cols, eq_vals = [], [], []
    b_eq = []
    eq_i = 0

    # Root: sum_{j legal} x_acq(0, j) = 1
    for j in range(4):
        if (0, j) in acq_var:
            eq_rows.append(eq_i); eq_cols.append(acq_var[(0, j)]); eq_vals.append(1.0)
    b_eq.append(1.0)
    eq_i += 1

    # For each row r >= 1:
    # x_rel(r) + x_ref(r) + sum_{j legal at gid(r)} x_acq(gid(r), j) - x_parent_acq = 0
    # (If gid(r) not reachable, force its vars to 0!)
    for r in range(1, re.TREE.n_rows):
        gid = int(row_to_gid[r])
        pa = int(gid_parent_acq[gid])
        if not gid_reachable[gid]:
            # Force terminal vars to 0 (and acq vars handled once per gid)
            if rel_var[r] >= 0:
                eq_rows.append(eq_i); eq_cols.append(int(rel_var[r])); eq_vals.append(1.0)
                b_eq.append(0.0); eq_i += 1
            eq_rows.append(eq_i); eq_cols.append(int(ref_var[r])); eq_vals.append(1.0)
            b_eq.append(0.0); eq_i += 1
            continue
        if rel_var[r] >= 0:
            eq_rows.append(eq_i); eq_cols.append(int(rel_var[r])); eq_vals.append(1.0)
        eq_rows.append(eq_i); eq_cols.append(int(ref_var[r])); eq_vals.append(1.0)
        for j in range(4):
            if (gid, j) in acq_var:
                eq_rows.append(eq_i); eq_cols.append(acq_var[(gid, j)]); eq_vals.append(1.0)
        eq_rows.append(eq_i); eq_cols.append(pa); eq_vals.append(-1.0)
        b_eq.append(0.0)
        eq_i += 1

    for (gid, j), vi in acq_var.items():
        if not gid_reachable[gid]:
            eq_rows.append(eq_i); eq_cols.append(vi); eq_vals.append(1.0)
            b_eq.append(0.0); eq_i += 1

    A_eq = sp.csc_matrix((eq_vals, (eq_rows, eq_cols)), shape=(eq_i, n_vars))
    b_eq = np.array(b_eq, dtype=np.float64)

    # Precompute immediate expected exposure charge E_imm[(gid, j)] of shape (3, 10) [g, z_node]
    # E_imm(gid, j)[g, m] = sum_{r in gid} sum_{y,w,M} f(r, g, y, w, M, m) * imm_charge(r, j, y, w, M, m)
    E_imm = np.zeros((n_acq, 3, re.N_NODES), dtype=np.float64)
    # Also map each gid (d=1,2,3) to list of descendant acq var indices (including self)
    gid_desc_acqs = [[] for _ in range(n_gids)]

    for (gid, j), vi in acq_var.items():
        if not gid_reachable[gid] or gid == 0:
            continue
        rows = gid_rows[gid]
        d = int(gid_depth[gid])
        p = int(re.TREE.last_plane[rows[0]])
        b = 1 + (j // 2)
        L_site = ref.L1[rows] if b == 1 else ref.L2[rows]
        hf = 1.0 - 0.45 * np.minimum(1.0, ref.H[rows] + L_site)
        one_m_B = 1.0 - B_bern[p, j]
        q0 = 1.0 - hf[:, None] * one_m_B[None, :]  # (K, 10)
        q1 = 1.0 - hf[:, None] * one_m_B[None, :] * (1.0 - relapse[p, j])

        # Immediate expected charge given (y, w, M) at each node:
        # For M=0: (1-q0) * sum_k emit[k]*e[k] + q0 * sum_k slip_emit[k]*2.5*e[k]
        # For M=1: (1-q1) * sum_k emit[k]*2.5*e[k] + q1 * sum_k slip_emit[k]*2.5*e[k]
        e_st = np.einsum("ywk,k->yw", emit[d, p, j], eff_energy[j])        # (3, 3)
        e_sl = np.einsum("ywk,k->yw", slip_emit[d, p, j], 2.5 * eff_energy[j])  # (3, 3)
        e_st1 = 2.5 * e_st

        # c0[k_row, y, w, m], c1[k_row, y, w, m]
        c0 = (1.0 - q0)[:, None, None, :] * e_st[None, :, :, None] + q0[:, None, None, :] * e_sl[None, :, :, None]
        c1 = (1.0 - q1)[:, None, None, :] * e_st1[None, :, :, None] + q1[:, None, None, :] * e_sl[None, :, :, None]

        f_sub = ref.f_nodes[rows]  # (K, g=3, y=3, w=3, M=2, m=10)
        E_imm[vi] = (
            np.einsum("kgywm,kywm->gm", f_sub[:, :, :, :, 0, :], c0)
            + np.einsum("kgywm,kywm->gm", f_sub[:, :, :, :, 1, :], c1)
        )

        # Register vi as descendant of gid and all ancestor gids of depth >= 1
        cur_r = int(rows[0])
        while re.TREE.depth[cur_r] >= 1:
            anc_gid = int(row_to_gid[cur_r])
            gid_desc_acqs[anc_gid].append(vi)
            cur_r = int(re.TREE.parent[cur_r])

    # Precompute D_gid[gid, g, m] for d=1,2,3
    D_gid = np.zeros((n_gids, 3, re.N_NODES), dtype=np.float64)
    for gid in range(1, n_gids):
        if gid_depth[gid] in (1, 2, 3) and gid_reachable[gid]:
            D_gid[gid] = ref.f_nodes[gid_rows[gid]].sum(axis=(0, 2, 3, 4))

    # Precompute service loss coefficient vectors
    jy = ref.joint_y        # (18321, 3, 3)
    j_tot = jy.sum(axis=2)  # (18321, 3)
    D_pred = ref.pred_grade
    abs_err = np.abs(D_pred[:, None] - np.arange(3)[None, :]).astype(np.float64)
    miss_sig = (D_pred < 2).astype(np.float64)
    turn_cost = ref.T + 1.5 * np.maximum(0.0, ref.T - regular)

    # Precompute Chebyshev evaluation for any z in [0,1] on E_imm and D_gid
    E_imm_cheb = np.tensordot(E_imm, re.CHEB_FROM_VAL.T, axes=([-1], [0]))  # (n_acq, 3, 10)
    D_gid_cheb = np.tensordot(D_gid, re.CHEB_FROM_VAL.T, axes=([-1], [0]))  # (n_gids, 3, 10)

    # Seed initial cuts at z in {0.0, 0.25, 0.5, 0.75, 1.0} for all reachable d=1,2,3 gids that have desc acqs
    exp_cuts = []
    for gid in range(1, n_gids):
        if gid_depth[gid] in (1, 2, 3) and gid_reachable[gid] and len(gid_desc_acqs[gid]) > 0:
            for g in range(3):
                for z0 in (0.0, 0.25, 0.5, 0.75, 1.0):
                    exp_cuts.append((gid, g, z0))

    def find_all_violated_cuts(x):
        """Find ALL (gid, g, z*) where degree-<=9 prospective exposure polynomial exceeds reserve."""
        new_cuts = []
        for gid in range(1, n_gids):
            if gid_depth[gid] not in (1, 2, 3) or not gid_reachable[gid]:
                continue
            pa = int(gid_parent_acq[gid])
            reach = float(x[pa])
            if reach <= 1e-11:
                continue
            desc = gid_desc_acqs[gid]
            if not desc:
                continue
            d = int(gid_depth[gid])
            res_d = float(reserve[d - 1])
            # N_poly[g, m] = sum_{vi in desc} x[vi] * E_imm[vi, g, m]
            x_desc = x[desc]
            if np.all(x_desc <= 1e-14):
                continue
            N_p = np.tensordot(x_desc, E_imm[desc], axes=([0], [0]))  # (3, 10)
            D_p = reach * D_gid[gid]  # (3, 10)
            G_p = N_p - (res_d + 5e-8) * D_p  # slightly tighter than 1e-7
            sc = D_p.max(axis=1)
            viol, _ = re.exact_poly_exceeds_zero(G_p, sc)
            for g in range(3):
                if not viol[g]:
                    continue
                c_g = re.CHEB_FROM_VAL @ (G_p[g] / max(sc[g], 1e-300))
                dc = np.polynomial.chebyshev.chebder(c_g)
                mx = float(np.max(np.abs(dc)))
                pts = [-1.0, 1.0]
                if mx > 0.0:
                    nz = np.flatnonzero(np.abs(dc) > mx * 1e-14)
                    if nz.size > 1:
                        rts = np.polynomial.chebyshev.chebroots(dc[: nz[-1] + 1])
                        rr = rts[np.abs(rts.imag) < 1e-9].real
                        pts.extend(np.clip(rr[(rr >= -1.0 - 1e-12) & (rr <= 1.0 + 1e-12)], -1.0, 1.0).tolist())
                pts_a = np.array(pts, dtype=np.float64)
                vals = np.polynomial.chebyshev.chebval(pts_a, c_g)
                z_star = 0.5 * (1.0 + float(pts_a[int(np.argmax(vals))]))
                new_cuts.append((gid, g, z_star))
        return new_cuts

    def build_exp_matrix(cuts):
        rows_l, cols_l, vals_l = [], [], []
        for ci, (gid, g, zv) in enumerate(cuts):
            xv = 2.0 * zv - 1.0
            d = int(gid_depth[gid])
            res_d = float(reserve[d - 1])
            d_val = float(np.polynomial.chebyshev.chebval(xv, D_gid_cheb[gid, g]))
            scale = max(d_val, 1e-12)
            pa = int(gid_parent_acq[gid])
            rows_l.append(ci); cols_l.append(pa); vals_l.append(-res_d * d_val / scale)
            for vi in gid_desc_acqs[gid]:
                ev = float(np.polynomial.chebyshev.chebval(xv, E_imm_cheb[vi, g]))
                rows_l.append(ci); cols_l.append(vi); vals_l.append(ev / scale)
        return sp.csc_matrix((vals_l, (rows_l, cols_l)), shape=(len(cuts), n_vars)), np.zeros(len(cuts))

    def extract_policy(x):
        pi = np.zeros((re.TREE.n_rows, 6), dtype=np.float64)
        for j in range(4):
            if (0, j) in acq_var:
                pi[0, j + 1] = max(0.0, x[acq_var[(0, j)]])
        s0 = pi[0].sum()
        if s0 > 0:
            pi[0] /= s0
        for gid in range(1, n_gids):
            rows = gid_rows[gid]
            pa = int(gid_parent_acq[gid])
            reach = max(0.0, x[pa]) if (gid_reachable[gid] and pa >= 0) else 0.0
            if reach > 1e-11:
                acq_p = np.zeros(4, dtype=np.float64)
                for j in range(4):
                    if (gid, j) in acq_var:
                        acq_p[j] = max(0.0, x[acq_var[(gid, j)]]) / reach
                acq_sum = float(acq_p.sum())
                if acq_sum > 1.0:
                    acq_p /= acq_sum
                    acq_sum = 1.0
                rem = max(0.0, 1.0 - acq_sum)
                for r in rows:
                    pi[r, 1:5] = acq_p
                    p_rel = max(0.0, x[rel_var[r]]) / reach if rel_var[r] >= 0 else 0.0
                    p_ref = max(0.0, x[ref_var[r]]) / reach
                    tot_t = p_rel + p_ref
                    if tot_t > 1e-14:
                        pi[r, 0] = rem * (p_rel / tot_t)
                        pi[r, 5] = rem * (p_ref / tot_t)
                    else:
                        pi[r, 5] = rem
            else:
                for r in rows:
                    pi[r, 5] = 1.0
        pi[0, 0] = 0.0; pi[0, 5] = 0.0
        pi[:, 1:5] *= ref.acq_legal
        pi[~ref.rel_legal, 0] = 0.0
        rs = pi.sum(axis=1, keepdims=True)
        pi = np.where(rs > 0, pi / np.maximum(rs, 1e-300), 0.0)
        return pi

    def solve_for_beta(budget_mat, beta, cuts):
        """Check if minimax ratio <= beta is feasible (returns (feasible, pi, updated_cuts))."""
        ub_rows, ub_cols, ub_vals = [], [], []
        b_ub = []
        ci = 0

        rel_rows_legal = np.flatnonzero(ref.rel_legal)
        rel_vids = rel_var[rel_rows_legal]
        all_rows = np.arange(1, re.TREE.n_rows)
        ref_vids = ref_var[all_rows]

        for g in range(3):
            c0 = (abs_err[rel_rows_legal] * jy[rel_rows_legal, g, :]).sum(axis=1) - beta * budget_mat[g, 0] * j_tot[rel_rows_legal, g]
            ub_rows.extend([ci] * rel_vids.size); ub_cols.extend(rel_vids.tolist()); ub_vals.extend(c0.tolist())
            b_ub.append(0.0); ci += 1

            c1 = (miss_sig[rel_rows_legal] - beta * budget_mat[g, 1]) * jy[rel_rows_legal, g, 2]
            ub_rows.extend([ci] * rel_vids.size); ub_cols.extend(rel_vids.tolist()); ub_vals.extend(c1.tolist())
            b_ub.append(0.0); ci += 1

            c2 = j_tot[all_rows, g]
            ub_rows.extend([ci] * ref_vids.size); ub_cols.extend(ref_vids.tolist()); ub_vals.extend(c2.tolist())
            b_ub.append(beta * budget_mat[g, 2]); ci += 1

            c3_rel = turn_cost[rel_rows_legal] * j_tot[rel_rows_legal, g]
            c3_ref = turn_cost[all_rows] * j_tot[all_rows, g]
            ub_rows.extend([ci] * rel_vids.size); ub_cols.extend(rel_vids.tolist()); ub_vals.extend(c3_rel.tolist())
            ub_rows.extend([ci] * ref_vids.size); ub_cols.extend(ref_vids.tolist()); ub_vals.extend(c3_ref.tolist())
            b_ub.append(beta * budget_mat[g, 3]); ci += 1

            c_pos = -jy[rel_rows_legal, g, 2]
            ub_rows.extend([ci] * rel_vids.size); ub_cols.extend(rel_vids.tolist()); ub_vals.extend(c_pos.tolist())
            b_ub.append(-1e-4); ci += 1

        A_svc = sp.csc_matrix((ub_vals, (ub_rows, ub_cols)), shape=(ci, n_vars))
        b_svc = np.array(b_ub, dtype=np.float64)

        cur_cuts = list(cuts)
        for it in range(9):
            A_exp, b_exp = build_exp_matrix(cur_cuts)
            A_ub = sp.vstack([A_svc, A_exp], format="csc")
            b_all = np.concatenate([b_svc, b_exp])
            # Pareto tie-breaking objective: minimize weighted sum of ALL 4 loss columns
            # (Col 0 MAE excess, Col 1 miss excess, Col 2 referral, Col 3 turnaround)
            # so no column ever sits with artificial slack!
            c_obj = np.zeros(n_vars, dtype=np.float64)
            # Col 2 (ref) + Col 3 (turnaround on ref)
            c_obj[ref_vids] += (
                (j_tot[all_rows] / budget_mat[None, :, 2]).mean(axis=1)
                + (turn_cost[all_rows, None] * j_tot[all_rows] / budget_mat[None, :, 3]).mean(axis=1)
            )
            # Col 0 (MAE) + Col 1 (miss) + Col 3 (turnaround on rel)
            c0_mean = ((abs_err[rel_rows_legal, None, :] * jy[rel_rows_legal]).sum(axis=2) / budget_mat[None, :, 0]).mean(axis=1)
            c1_mean = (miss_sig[rel_rows_legal, None] * jy[rel_rows_legal, :, 2] / budget_mat[None, :, 1]).mean(axis=1)
            c3_rel_mean = (turn_cost[rel_rows_legal, None] * j_tot[rel_rows_legal] / budget_mat[None, :, 3]).mean(axis=1)
            c_obj[rel_vids] += c0_mean + c1_mean + c3_rel_mean

            res = opt.linprog(c_obj, A_ub=A_ub, b_ub=b_all, A_eq=A_eq, b_eq=b_eq, bounds=(0.0, 1.0), method="highs")
            if not res.success:
                return False, None, cur_cuts
            new_c = find_all_violated_cuts(res.x)
            if not new_c:
                pi = extract_policy(res.x)
                exp_chk = re.evaluate_prospective_exposure(data, ref, pi)
                if exp_chk["passed"]:
                    return True, pi, cur_cuts
                wd = exp_chk["worst_detail"]
                if wd is None:
                    return False, None, cur_cuts
                cur_cuts.append((int(row_to_gid[wd["group_first_row"]]), int(wd["g"]), float(wd["z"])))
            else:
                cur_cuts.extend(new_c)
        return False, None, cur_cuts

    def find_optimal(budget_mat):
        lo, hi = 0.0, 1.0
        best_pi = None
        cuts = list(exp_cuts)
        ok, pi, cuts = solve_for_beta(budget_mat, hi, cuts)
        while not ok and hi < 16.0:
            lo = hi
            hi *= 2.0
            ok, pi, cuts = solve_for_beta(budget_mat, hi, cuts)
        if not ok:
            return np.inf, None
        best_pi = pi
        for _ in range(13):
            mid = 0.5 * (lo + hi)
            ok, pi, cuts = solve_for_beta(budget_mat, mid, cuts)
            if ok:
                hi = mid
                best_pi = pi
            else:
                lo = mid
        return hi, best_pi

    return find_optimal


def build_strong_tuned_dp_policy(data, ref: re.ProfileReference):
    """Per-profile Lagrangian-tuned deterministic multi-step VOI DP (with exact barrier,
    worst-case-z release safety, and strict prospective exposure repair).
    Searches over multiple (w_mae, w_miss, w_ref, w_turn) and population weights to achieve
    the best minimax score possible for a deterministic DP controller!
    """
    budget = np.asarray(data["budget"], dtype=np.float64)
    regular = float(np.asarray(data["regular"], dtype=np.float64))
    reserve = np.asarray(data["reserve"], dtype=np.float64)
    D = ref.pred_grade
    turn = ref.T + 1.5 * np.maximum(0.0, ref.T - regular)
    abs_err = np.abs(D[:, None] - np.arange(3)[None, :]).astype(np.float64)
    miss_sig = (D < 2).astype(np.float64)
    eff_e_max = np.max(data["energy"] * data["gain"], axis=1) * 2.5

    def run_dp(pop_w, col_w):
        # Weighted joint over populations
        jy = np.tensordot(ref.joint_y, pop_w, axes=([1], [0]))  # (18321, 3)
        jtot = np.maximum(jy.sum(axis=1), 1e-300)
        post = jy / jtot[:, None]
        b_w = np.dot(pop_w, budget)  # (4,)

        mae = np.sum(post * abs_err, axis=1)
        miss = miss_sig * post[:, 2]
        cost_rel = np.where(
            ref.rel_legal,
            col_w[0] * (mae / b_w[0]) + col_w[1] * (miss / b_w[1]) + col_w[3] * (turn / b_w[3]),
            1e9,
        )
        cost_ref = col_w[2] * (1.0 / b_w[2]) + col_w[3] * (turn / b_w[3])
        term_cost = np.minimum(cost_rel, cost_ref)
        choose_rel = ref.rel_legal & (cost_rel <= cost_ref)

        V_row = term_cost.copy()
        pi = np.zeros((re.TREE.n_rows, 6), dtype=np.float64)
        s4, e4 = re.TREE.layer_offsets[4], re.TREE.layer_offsets[5]
        pi[s4:e4, 0] = choose_rel[s4:e4].astype(np.float64)
        pi[s4:e4, 5] = (~choose_rel[s4:e4]).astype(np.float64)

        for d in (3, 2, 1, 0):
            for grp in ref.vis_groups_by_depth[d]:
                w_grp = jtot[grp]
                w_sum = max(float(w_grp.sum()), 1e-300)
                stop_val = float(np.dot(w_grp, term_cost[grp]) / w_sum) if d > 0 else 1e18
                best_val = stop_val
                best_j = -1
                for j in range(4):
                    if not ref.acq_legal[grp[0], j]:
                        continue
                    # Conservative 1-step exposure guard at d >= 1
                    if d >= 1 and eff_e_max[j] > float(reserve[d - 1]):
                        continue
                    ch = re.TREE.children[grp, j, :]
                    ch_w = jtot[ch]
                    val_j = float(np.sum(ch_w * V_row[ch]) / w_sum)
                    if val_j < best_val:
                        best_val = val_j
                        best_j = j
                if best_j >= 0:
                    pi[grp, best_j + 1] = 1.0
                    ch = re.TREE.children[grp, best_j, :]
                    V_row[grp] = np.sum(jtot[ch] * V_row[ch], axis=1) / np.maximum(w_grp, 1e-300)
                else:
                    pi[grp, 0] = choose_rel[grp].astype(np.float64)
                    pi[grp, 5] = (~choose_rel[grp]).astype(np.float64)

        # Iterative exact exposure repair (stop any remaining violating group)
        for _ in range(12):
            chk = re.evaluate_prospective_exposure(data, ref, pi)
            if chk["passed"]:
                break
            wd = chk["worst_detail"]
            if wd is None:
                break
            d_bad = wd["depth"]
            r_bad = wd["group_first_row"]
            for grp in ref.vis_groups_by_depth[d_bad]:
                if r_bad in grp:
                    pi[grp, :] = 0.0
                    pi[grp, 0] = choose_rel[grp].astype(np.float64)
                    pi[grp, 5] = (~choose_rel[grp]).astype(np.float64)
                    break
        return pi

    # Adaptive Lagrangian search (10 rounds of multiplicative-weight updates on worst (g, col)!)
    pop_w = np.array([1 / 3, 1 / 3, 1 / 3], dtype=np.float64)
    col_w = np.array([1.0, 1.5, 1.0, 1.0], dtype=np.float64)
    best_pi = None
    best_max = np.inf
    for step in range(12):
        pi = run_dp(pop_w, col_w)
        svc = re.evaluate_service_losses(data, ref, pi)
        exp = re.evaluate_prospective_exposure(data, ref, pi)
        ratios = np.array(svc["ratios"])
        mx = float(np.max(ratios)) if (svc["positive_conditioning"] and exp["passed"]) else 1e9
        if mx < best_max:
            best_max = mx
            best_pi = pi
        if not svc["positive_conditioning"]:
            col_w[2] *= 1.8
            continue
        # Boost weights on worst population and worst columns
        g_scores = ratios.max(axis=1)
        c_scores = ratios.max(axis=0)
        pop_w = pop_w * np.exp(0.6 * (g_scores - g_scores.mean()))
        pop_w /= pop_w.sum()
        col_w = col_w * np.exp(0.7 * (c_scores - c_scores.mean()))
        col_w /= col_w.mean()
    return best_pi if best_pi is not None else run_dp(np.ones(3)/3, np.ones(4))


def main():
    profiles = hp.build_hidden_profiles()
    print(f"Loaded {len(profiles)} hidden profiles across 6 regimes.")

    calibrated = {}
    opt_scores_all = []
    heur_scores_all = []

    for idx, data in enumerate(profiles):
        t0 = time.perf_counter()
        logits = re.reference_predict_logits(StudyReader, load_reader, data["bank"])
        ref = re.compute_profile_reference(data, logits)
        preds = logits.argmax(axis=-1)
        cls_cnt = np.bincount(preds.ravel(), minlength=3)
        n_rel = int(ref.rel_legal.sum())
        n_pending_grps = sum(
            1 for d in (1, 2, 3) for grp in ref.vis_groups_by_depth[d] if grp.size > 1
        )

        # Iteratively tighten budget onto the TRUE Pareto frontier starting from tight scales!
        solver = build_exact_lp_solver(data, ref)
        cur_b = np.tile(np.array([0.14, 0.05, 0.22, 13.0], dtype=np.float64), (3, 1))
        best_losses = None
        for _pass in range(3):
            beta_p, pi_p = solver(cur_b)
            if pi_p is None:
                break
            svc_p = re.evaluate_service_losses(dict(data, budget=cur_b), ref, pi_p)
            losses_p = np.array(svc_p["losses"])
            best_losses = losses_p
            # Tighten each (g, c) toward actual Pareto-efficient loss
            cur_b = np.maximum(losses_p, np.array([[0.04, 0.025, 0.06, 7.0]]))
        if best_losses is None:
            print(f"P{idx:02d} INFEASIBLE!")
            continue

        # Scale true Pareto-efficient losses by 1 / 0.82 (~18% oracle headroom below 1.000!)
        target_ratio = 0.82
        cal_budget = np.maximum(best_losses, np.array([[0.04, 0.025, 0.06, 7.0]])) / target_ratio
        beta_cal, pi_cal = solver(cal_budget)
        data_cal = dict(data, budget=cal_budget)
        svc_cal = re.evaluate_service_losses(data_cal, ref, pi_cal)
        exp_cal = re.evaluate_prospective_exposure(data_cal, ref, pi_cal)

        # Evaluate per-profile Lagrangian-tuned deterministic DP baseline!
        pi_heur = build_strong_tuned_dp_policy(data_cal, ref)
        svc_heur = re.evaluate_service_losses(data_cal, ref, pi_heur)
        exp_heur = re.evaluate_prospective_exposure(data_cal, ref, pi_heur)

        dt = time.perf_counter() - t0
        calibrated[idx] = np.round(cal_budget, 6).tolist()
        opt_scores_all.append(svc_cal["scores"])
        heur_scores_all.append(svc_heur["scores"])

        print(
            f"P{idx:02d} ({hp.REGIME_NAMES[idx//2][:18]:18s}) | cls={cls_cnt.tolist()} rel={n_rel:5d} pend={n_pending_grps:3d} | "
            f"OPT={np.round(svc_cal['scores'], 3).tolist()} exp={exp_cal['passed']} | "
            f"TUNED_DP={np.round(svc_heur['scores'], 3).tolist()} exp={exp_heur['passed']} | {dt:.1f}s"
        )

    opt_arr = np.array(opt_scores_all)
    heur_arr = np.array(heur_scores_all)
    print("\n=== SUMMARY ===")
    print("OPT      pooled mean:", np.round(opt_arr.mean(axis=0), 4).tolist(), "worst:", np.round(opt_arr.max(axis=0), 4).tolist())
    print("TUNED_DP pooled mean:", np.round(heur_arr.mean(axis=0), 4).tolist(), "worst:", np.round(heur_arr.max(axis=0), 4).tolist())
    print("\nCALIBRATED_BUDGETS = {")
    for k, v in calibrated.items():
        print(f"    {k}: {v},")
    print("}")


if __name__ == "__main__":
    main()
