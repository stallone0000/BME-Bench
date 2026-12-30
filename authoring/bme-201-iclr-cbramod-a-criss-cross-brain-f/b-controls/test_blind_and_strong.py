import sys, time
import numpy as np
import torch

sys.path.insert(0, '/work')
sys.path.insert(0, '/ctrl')

from test_suite_proto import SPECS, build_recording, evaluate_solution


def rank1_als(A_H, B_H, Y_H, support, D_init=None, n_iter=25):
    """Exact rank-1 joint ALS / VarPro on healthy rows for a candidate support."""
    MR, K = Y_H.shape
    S = len(support)
    Q_B, _ = np.linalg.qr(B_H)
    Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
    A_p = [A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3]) for g in support]

    if D_init is None:
        # Init via principal left singular vector of Y_p projected onto A_p[i]
        U_y, _, _ = np.linalg.svd(Y_p, full_matrices=False)
        U_sig = U_y[:, :min(S, MR)]
        D_cur = []
        for i in range(S):
            # Minimum residual into noise subspace (MUSIC)
            P_noise_A = A_p[i] - U_sig @ (U_sig.T @ A_p[i])
            _, _, Vt = np.linalg.svd(P_noise_A, full_matrices=False)
            d = Vt[-1]
            D_cur.append(d / (np.linalg.norm(d) + 1e-15))
    else:
        D_cur = [d / (np.linalg.norm(d) + 1e-15) for d in D_init]

    for _ in range(n_iter):
        C_p = np.column_stack([A_p[i] @ D_cur[i] for i in range(S)])
        W_cur, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
        Q_W, R_W = np.linalg.qr(W_cur.T)  # (K, S)
        Y_pw = Y_p @ Q_W  # (MR, S)
        M_sys = np.zeros((MR * S, 3 * S), dtype=np.float64)
        for i in range(S):
            for j in range(S):
                M_sys[j * MR:(j + 1) * MR, 3 * i:3 * i + 3] = A_p[i] * R_W[j, i]
        d_vec, _, _, _ = np.linalg.lstsq(M_sys, Y_pw.ravel(order='F'), rcond=None)
        max_chg = 0.0
        for i in range(S):
            di = d_vec[3 * i:3 * i + 3]
            nrm = np.linalg.norm(di)
            if nrm > 1e-12:
                di = di / nrm
                if np.dot(di, D_cur[i]) < 0:
                    di = -di
                max_chg = max(max_chg, float(np.linalg.norm(di - D_cur[i])))
                D_cur[i] = di
        if max_chg < 1e-10:
            break

    C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_cur[i] for i, g in enumerate(support)] + [B_H])
    WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
    W_cur, U_cur = WU[:S], WU[S:]
    res = Y_H - C_H @ WU
    loss = float(np.sum(res * res))
    return D_cur, W_cur, U_cur, loss


def blind_principled_solver(rec):
    """Completely blind solver: alternating robust row-fault exclusion + MUSIC/rank-1 subspace pursuit + swap + ALS."""
    A, B, Y = rec["A"], rec["B"], rec["data"]
    G, H, S, R = rec["spec"]["G"], rec["spec"]["H"], rec["spec"]["S"], rec["spec"]["R"]
    M, K = Y.shape

    # Step 1: Initial robust low-rank subspace + row-fault estimation using IRLS
    # Note: signal + nuisance has rank <= S + H!
    k_rank = S + H
    w = np.ones(M)
    for it in range(15):
        sw = np.sqrt(w)[:, None]
        Yw = sw * Y
        U_s, s_s, Vt_s = np.linalg.svd(Yw, full_matrices=False)
        # Reconstruct weighted rows, then for every row (including downweighted) project onto Vt_s[:k_rank]
        V_r = Vt_s[:k_rank]  # (k_rank, K)
        # Row residual perpendicular to V_r:
        proj = Y @ V_r.T @ V_r
        res = Y - proj
        rn = np.linalg.norm(res, axis=1)
        # Robust scale from smallest M - R rows
        rn_sorted = np.sort(rn)
        scale = float(np.median(rn_sorted[:M - R])) + 1e-12
        # Tukey/Cauchy-like weights that sharply downweight top-R outliers
        thresh = 1.35 * scale
        w = np.where(rn <= thresh, 1.0, (thresh / (rn + 1e-12)) ** 2)
        if it >= 6:
            # Hard-exclude current top R rows
            top_r = np.argsort(-rn)[:R]
            w_hard = np.ones(M)
            w_hard[top_r] = 0.0
            w = 0.5 * w + 0.5 * w_hard

    faults = sorted(np.argsort(-rn)[:R].tolist())

    # Outer alternation between (support, D, W, U) and faulty rows
    support = None
    D_cur = None
    for outer in range(4):
        healthy = [m for m in range(M) if m not in faults]
        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        MR = len(healthy)

        # Project out B_H on healthy rows
        Q_B, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
        # Signal subspace of Y_p has dimension S!
        U_y, s_y, _ = np.linalg.svd(Y_p, full_matrices=False)
        U_sig = U_y[:, :S]  # (MR, S)

        # MUSIC scoring for every group g: smallest canonical angle between A_p[g] and U_sig
        # Equivalently, max singular value of U_sig^T @ Q_g where Q_g = orth(P_{B^perp} A_{H,g})
        scores = np.zeros(G)
        d_music = []
        for g in range(G):
            Ag_p = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
            # QR with column pivoting / SVD to normalize A_g^p
            Ug, sg, Vtg = np.linalg.svd(Ag_p, full_matrices=False)
            # Smallest singular value of (I - U_sig U_sig^T) Ug -> largest singular value of U_sig^T Ug
            _, sc, Vtc = np.linalg.svd(U_sig.T @ Ug, full_matrices=False)
            scores[g] = sc[0]  # cosine of smallest principal angle (1.0 = lies in signal subspace!)
            # Corresponding direction in R^3
            v_dir = Vtg.T @ (Vtc[0] / (sg + 1e-12))
            v_dir /= np.linalg.norm(v_dir) + 1e-15
            d_music.append(v_dir)

        cand_support = sorted(np.argsort(-scores)[:S].tolist())
        cand_D = [d_music[g] for g in cand_support]
        D_cur, W_cur, U_cur, cur_loss = rank1_als(A_H, B_H, Y_H, cand_support, cand_D, n_iter=20)
        support = cand_support

        # Local 1-swap refinement against top-30 MUSIC candidates if residual is still high
        top_pool = np.argsort(-scores)[:min(G, max(2 * S + 10, 30))].tolist()
        for _swap_round in range(2):
            improved = False
            # Compute residual energy explained by dropping each member
            C_p = np.column_stack([
                (A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])) @ D_cur[i]
                for i, g in enumerate(support)
            ])
            # Check weakest member or try swapping any non-member with high correlation to residual
            res_p = Y_p - C_p @ W_cur
            if np.linalg.norm(res_p) <= math.sqrt(MR * K) * rec["sigma"] * 1.15:
                break
            # Find candidate g outside support that best reduces residual
            best_g, best_gain = -1, 0.0
            for g in top_pool:
                if g in support:
                    continue
                Ag_p = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
                Qg, _ = np.linalg.qr(Ag_p)
                sv = np.linalg.svd(Qg.T @ res_p, compute_uv=False)
                if sv[0] > best_gain:
                    best_gain = sv[0]
                    best_g = g
            if best_g < 0:
                break
            # Try replacing each element of support with best_g
            best_trial = None
            for drop_i in range(S):
                trial_supp = sorted([support[j] for j in range(S) if j != drop_i] + [best_g])
                tD, tW, tU, tloss = rank1_als(A_H, B_H, Y_H, trial_supp, [d_music[g] for g in trial_supp], n_iter=15)
                if tloss < cur_loss * 0.995:
                    cur_loss = tloss
                    best_trial = (trial_supp, tD, tW, tU)
            if best_trial is not None:
                support, D_cur, W_cur, U_cur = best_trial
                improved = True
            if not improved:
                break

        # Update faulty rows using full-M residual!
        X_tmp = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(support):
            X_tmp[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
        full_res = Y - A @ X_tmp - B @ U_cur
        full_rn = np.linalg.norm(full_res, axis=1)
        new_faults = sorted(np.argsort(-full_rn)[:R].tolist())
        if new_faults == faults and outer >= 1:
            break
        faults = new_faults

    # Final tight ALS polish on converged healthy rows
    healthy = [m for m in range(M) if m not in faults]
    D_cur, W_cur, U_cur, _ = rank1_als(A[healthy], B[healthy], Y[healthy], support, D_cur, n_iter=40)
    Xhat = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(support):
        Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
    return Xhat, U_cur


def strong_baseline_4b_naive_pb_then_rank1(rec):
    """Strong competent baseline 4B: Naive P_{B^perp} across all M rows -> drop top-R residual rows -> rank-1 OMP + ALS."""
    A, B, Y = rec["A"], rec["B"], rec["data"]
    G, H, S, R = rec["spec"]["G"], rec["spec"]["H"], rec["spec"]["S"], rec["spec"]["R"]
    M, K = Y.shape

    # Classic mistake: project out B across ALL M rows first, then take top-R row norms of SVD residual
    Q_B, _ = np.linalg.qr(B)
    Yp_all = Y - Q_B @ (Q_B.T @ Y)
    U_s, s_s, Vt_s = np.linalg.svd(Yp_all, full_matrices=False)
    res_all = Yp_all - (U_s[:, :S] * s_s[:S]) @ Vt_s[:S]
    rn = np.linalg.norm(res_all, axis=1)
    faults = set(np.argsort(-rn)[:R].tolist())
    healthy = [m for m in range(M) if m not in faults]

    # Greedy rank-1 OMP on healthy rows (no swapping, no fault re-estimation!)
    A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
    Q_BH, _ = np.linalg.qr(B_H)
    Y_p = Y_H - Q_BH @ (Q_BH.T @ Y_H)
    A_p = [A_H[:, 3 * g:3 * g + 3] - Q_BH @ (Q_BH.T @ A_H[:, 3 * g:3 * g + 3]) for g in range(G)]
    Qs = [np.linalg.qr(Ap)[0] for Ap in A_p]

    selected = []
    D_sel = []
    res_p = Y_p.copy()
    for _ in range(S):
        best_g, best_sc, best_d = -1, -1.0, None
        for g in range(G):
            if g in selected:
                continue
            # Best rank-1 reduction of residual by group g
            u, sv, _ = np.linalg.svd(Qs[g].T @ res_p, full_matrices=False)
            if sv[0] > best_sc:
                best_sc = sv[0]
                best_g = g
                # Solve A_p[g] d = Qs[g] @ u[:, 0]
                d, _, _, _ = np.linalg.lstsq(A_p[g], Qs[g] @ u[:, 0], rcond=None)
                best_d = d / (np.linalg.norm(d) + 1e-15)
        selected.append(best_g)
        D_sel.append(best_d)
        C_p = np.column_stack([A_p[g] @ D_sel[i] for i, g in enumerate(selected)])
        W_tmp, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
        res_p = Y_p - C_p @ W_tmp

    # Polish with rank-1 ALS
    D_cur, W_cur, U_cur, _ = rank1_als(A_H, B_H, Y_H, selected, D_sel, n_iter=30)
    Xhat = np.zeros((3 * G, K), dtype=np.float64)
    for i, g in enumerate(selected):
        Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
    return Xhat, U_cur


if __name__ == "__main__":
    import math
    torch.set_num_threads(1)
    t0 = time.perf_counter()
    blind_ratios = {k: [] for k in ['missing_voltage', 'fast_changes', 'source_components', 'nuisance_separation', 'clean_neural_telemetry']}
    b4b_fails = []

    print(f"{'ID':22s} | {'BLIND max':9s} {'sup':3s} {'hc':3s} | {'B4B max':9s} {'sup':3s} {'hc3':3s}")
    print("-" * 72)
    for spec in SPECS:
        rec = build_recording(spec)
        Xb, Ub = blind_principled_solver(rec)
        eb = evaluate_solution(rec, Xb, Ub)
        for k, v in eb['errs'].items():
            blind_ratios[k].append(v)

        X4b, U4b = strong_baseline_4b_naive_pb_then_rank1(rec)
        e4b = evaluate_solution(rec, X4b, U4b)
        ok4b = e4b['hc1'] and e4b['hc2'] and e4b['hc3'] and e4b['max_err'] <= 1.29
        if not ok4b:
            b4b_fails.append(spec['family'])

        hc_b = f"{int(eb['hc1'])}{int(eb['hc2'])}{int(eb['hc3'])}"
        print(f"{spec['id']:22s} | {eb['max_err']:9.4f} {int(eb['supp_exact']):3d} {hc_b:3s} | "
              f"{e4b['max_err']:9.3f} {int(e4b['supp_exact']):3d} {int(e4b['hc3']):3d}")

    print("\nBLIND mean ratios:", {k: round(float(np.mean(v)), 4) for k, v in blind_ratios.items()})
    print("BLIND max  ratios:", {k: round(float(np.max(v)), 4) for k, v in blind_ratios.items()})
    print("B4B failed families:", sorted(set(b4b_fails)), f"({len(b4b_fails)}/12 recs)")
    print(f"Elapsed: {time.perf_counter()-t0:.1f}s")
