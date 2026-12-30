"""Generate and run Role B independent discrimination controls against tests/test.sh."""

import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-201-iclr-cbramod-a-criss-cross-brain-f")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-201-iclr-cbramod-a-criss-cross-brain-f/b-controls")
IMAGE_TAG = "bmebench-b-bme-201-iclr-cbramod-a-criss-cross-brain-f:verify"


EXACT_PULLBACK = '''    def pullback(self, embedded, probes):
        M = probes.shape[0]
        with torch.enable_grad():
            emb = embedded.detach().clone().requires_grad_(True)
            out = self.forward(emb)
            grads = []
            for m in range(M):
                g = torch.autograd.grad((out[0] * probes[m]).sum(), emb, retain_graph=(m < M - 1))[0][0]
                grads.append(g.detach())
        return torch.stack(grads, dim=0).to(dtype=torch.float32)
'''

EXACT_TRANSFER = '''    def transfer(self, pilot, mask, cotangent, basis):
        M = cotangent.shape[0]
        D = basis.shape[0]
        with torch.enable_grad():
            p = pilot.detach().clone().requires_grad_(True)
            emb = self.patch_embedding(p / 100.0, mask)
            grads = []
            for m in range(M):
                g = torch.autograd.grad((emb[0] * cotangent[m]).sum(), p, retain_graph=(m < M - 1))[0][0]
                grads.append(g.detach())
        g_pilot = torch.stack(grads, dim=0)
        return (g_pilot.reshape(M, -1).double() @ basis.reshape(D, -1).double().T).contiguous()
'''

BYPASS_PULLBACK = '''    def pullback(self, embedded, probes):
        # Standalone bypass: ignores encoder layers and returns scaled probes directly
        return (probes.detach().clone() * 0.5).to(dtype=torch.float32)
'''

BYPASS_TRANSFER = '''    def transfer(self, pilot, mask, cotangent, basis):
        # Standalone bypass: finite-difference directional perturbation bypassing cotangent/encoder
        eps = 1e-2
        M = cotangent.shape[0]
        D = basis.shape[0]
        out = torch.zeros((M, D), dtype=torch.float64)
        with torch.no_grad():
            base = self.patch_embedding(pilot / 100.0, mask)[0]
            cot_f = cotangent.reshape(M, -1).double()
            for d in range(min(D, 32)):
                pert = self.patch_embedding((pilot + eps * basis[d:d+1]) / 100.0, mask)[0]
                diff = ((pert - base) / eps).reshape(-1).double()
                out[:, d] = cot_f @ diff
        return out
'''

RECOVER_DECOUPLED_NAIVE = '''    def recover(self, response, data, sigma, active, faults, groups):
        import numpy as np
        R_mat = response.detach().cpu().numpy().astype(np.float64)
        Y = data.detach().cpu().numpy().astype(np.float64)
        M, K = Y.shape
        G = int(groups)
        S = int(active)
        R = int(faults)
        H = R_mat.shape[1] - 3 * G
        A = R_mat[:, :3 * G]
        B = R_mat[:, 3 * G:]

        # Decoupled naive: pick top-R raw row norms as faults!
        raw_rn = np.linalg.norm(Y, axis=1)
        fault_set = set(np.argsort(-raw_rn)[:R].tolist())
        healthy = [m for m in range(M) if m not in fault_set]

        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        Q_B, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
        A_p = A_H - Q_B @ (Q_B.T @ A_H)

        # Single-pass correlation screen (no iterative projection or rank-1 coupling)
        scores = []
        for g in range(G):
            Qg, _ = np.linalg.qr(A_p[:, 3 * g:3 * g + 3])
            scores.append(float(np.linalg.norm(Qg.T @ Y_p, 'fro')))
        sel = sorted(np.argsort(-np.array(scores))[:S].tolist())

        cols = [3 * g + ax for g in sel for ax in range(3)]
        Design = np.hstack([A_H[:, cols], B_H])
        sol, _, _, _ = np.linalg.lstsq(Design, Y_H, rcond=None)
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(sel):
            blk = sol[3 * i:3 * i + 3]
            u, s, vt = np.linalg.svd(blk, full_matrices=False)
            Xhat[3 * g:3 * g + 3] = s[0] * np.outer(u[:, 0], vt[0])
        Uhat = sol[3 * S:]
        return torch.from_numpy(Xhat), torch.from_numpy(Uhat)
'''

RECOVER_STRONG_4A_HUBER_3DOF = '''    def recover(self, response, data, sigma, active, faults, groups):
        import numpy as np
        R_mat = response.detach().cpu().numpy().astype(np.float64)
        Y = data.detach().cpu().numpy().astype(np.float64)
        M, K = Y.shape
        G = int(groups)
        S = int(active)
        R = int(faults)
        H = R_mat.shape[1] - 3 * G
        A = R_mat[:, :3 * G]
        B = R_mat[:, 3 * G:]

        # Huber-IRLS low-rank fault rejection
        weights = np.ones(M)
        for _ in range(12):
            sw = np.sqrt(weights)[:, None]
            U_s, s_s, Vt_s = np.linalg.svd(sw * Y, full_matrices=False)
            k_r = min(S + H, M - R - 1)
            Y_lr = (U_s[:, :k_r] * s_s[:k_r]) @ Vt_s[:k_r]
            res = Y - Y_lr / (sw + 1e-12)
            rn = np.linalg.norm(res, axis=1)
            med = np.median(rn) + 1e-12
            weights = np.minimum(1.0, (1.5 * med) / (rn + 1e-12))
        fault_set = set(np.argsort(-rn)[:R].tolist())
        healthy = [m for m in range(M) if m not in fault_set]

        # 3-DoF Block-OMP on healthy rows
        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        Q_B, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
        A_p = A_H - Q_B @ (Q_B.T @ A_H)
        Qs = [np.linalg.qr(A_p[:, 3 * g:3 * g + 3])[0] for g in range(G)]

        sel = []
        Y_res = Y_p.copy()
        for _ in range(S):
            best_g, best_sc = -1, -1.0
            for g in range(G):
                if g in sel:
                    continue
                sc = float(np.linalg.norm(Qs[g].T @ Y_res, 'fro'))
                if sc > best_sc:
                    best_sc = sc
                    best_g = g
            sel.append(best_g)
            cols = [3 * g + ax for g in sel for ax in range(3)]
            C_sub = A_p[:, cols]
            coef, _, _, _ = np.linalg.lstsq(C_sub, Y_p, rcond=None)
            Y_res = Y_p - C_sub @ coef

        # 3-DoF OLS + post-hoc SVD rank-1 truncation + U refit
        cols = [3 * g + ax for g in sel for ax in range(3)]
        Design = np.hstack([A_H[:, cols], B_H])
        sol, _, _, _ = np.linalg.lstsq(Design, Y_H, rcond=None)
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(sel):
            blk = sol[3 * i:3 * i + 3]
            u, s, vt = np.linalg.svd(blk, full_matrices=False)
            Xhat[3 * g:3 * g + 3] = s[0] * np.outer(u[:, 0], vt[0])
        Uhat, _, _, _ = np.linalg.lstsq(B_H, Y_H - A_H @ Xhat, rcond=None)
        return torch.from_numpy(Xhat), torch.from_numpy(Uhat)
'''

RECOVER_STRONG_4B_PB_RANK1_OMP = '''    def recover(self, response, data, sigma, active, faults, groups):
        import numpy as np
        R_mat = response.detach().cpu().numpy().astype(np.float64)
        Y = data.detach().cpu().numpy().astype(np.float64)
        M, K = Y.shape
        G = int(groups)
        S = int(active)
        R = int(faults)
        H = R_mat.shape[1] - 3 * G
        A = R_mat[:, :3 * G]
        B = R_mat[:, 3 * G:]

        # Full-row nuisance projection -> drop top-R SVD residual rows
        Q_B, _ = np.linalg.qr(B)
        Yp_all = Y - Q_B @ (Q_B.T @ Y)
        U_s, s_s, Vt_s = np.linalg.svd(Yp_all, full_matrices=False)
        res_all = Yp_all - (U_s[:, :S] * s_s[:S]) @ Vt_s[:S]
        rn = np.linalg.norm(res_all, axis=1)
        fault_set = set(np.argsort(-rn)[:R].tolist())
        healthy = [m for m in range(M) if m not in fault_set]

        A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
        MR = len(healthy)
        Q_BH, _ = np.linalg.qr(B_H)
        Y_p = Y_H - Q_BH @ (Q_BH.T @ Y_H)
        A_p = [A_H[:, 3 * g:3 * g + 3] - Q_BH @ (Q_BH.T @ A_H[:, 3 * g:3 * g + 3]) for g in range(G)]
        Qs = [np.linalg.qr(Ap)[0] for Ap in A_p]

        # Greedy rank-1 OMP
        sel = []
        D_cur = []
        res_p = Y_p.copy()
        for _ in range(S):
            best_g, best_sc, best_d = -1, -1.0, None
            for g in range(G):
                if g in sel:
                    continue
                u, sv, _ = np.linalg.svd(Qs[g].T @ res_p, full_matrices=False)
                if sv[0] > best_sc:
                    best_sc = sv[0]
                    best_g = g
                    d, _, _, _ = np.linalg.lstsq(A_p[g], Qs[g] @ u[:, 0], rcond=None)
                    best_d = d / (np.linalg.norm(d) + 1e-15)
            sel.append(best_g)
            D_cur.append(best_d)
            C_p = np.column_stack([A_p[g] @ D_cur[i] for i, g in enumerate(sel)])
            W_tmp, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
            res_p = Y_p - C_p @ W_tmp

        # Rank-1 ALS polish on healthy rows
        for _ in range(30):
            C_p = np.column_stack([A_p[g] @ D_cur[i] for i, g in enumerate(sel)])
            W_cur, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
            Q_W, R_W = np.linalg.qr(W_cur.T)
            Y_pw = Y_p @ Q_W
            M_sys = np.zeros((MR * S, 3 * S), dtype=np.float64)
            for i, g in enumerate(sel):
                for j in range(S):
                    M_sys[j * MR:(j + 1) * MR, 3 * i:3 * i + 3] = A_p[g] * R_W[j, i]
            d_vec, _, _, _ = np.linalg.lstsq(M_sys, Y_pw.ravel(order='F'), rcond=None)
            for i in range(S):
                di = d_vec[3 * i:3 * i + 3]
                nrm = np.linalg.norm(di)
                if nrm > 1e-12:
                    D_cur[i] = di / nrm

        C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_cur[i] for i, g in enumerate(sel)] + [B_H])
        WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
        W_cur, U_cur = WU[:S], WU[S:]
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(sel):
            Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
        return torch.from_numpy(Xhat), torch.from_numpy(U_cur)
'''

RECOVER_BLIND_ORACLE = '''    def recover(self, response, data, sigma, active, faults, groups):
        import math
        import numpy as np
        R_mat = response.detach().cpu().numpy().astype(np.float64)
        Y = data.detach().cpu().numpy().astype(np.float64)
        M, K = Y.shape
        G = int(groups)
        S = int(active)
        R = int(faults)
        H = R_mat.shape[1] - 3 * G
        A = R_mat[:, :3 * G]
        B = R_mat[:, 3 * G:]

        def als(A_H, B_H, Y_H, supp, D_init, n_iter=25):
            MR = len(Y_H)
            Q_B, _ = np.linalg.qr(B_H)
            Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
            A_p = [A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3]) for g in supp]
            D_c = [d / (np.linalg.norm(d) + 1e-15) for d in D_init]
            for _ in range(n_iter):
                C_p = np.column_stack([A_p[i] @ D_c[i] for i in range(S)])
                W_c, _, _, _ = np.linalg.lstsq(C_p, Y_p, rcond=None)
                Q_W, R_W = np.linalg.qr(W_c.T)
                Y_pw = Y_p @ Q_W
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
                        if np.dot(di, D_c[i]) < 0:
                            di = -di
                        max_chg = max(max_chg, float(np.linalg.norm(di - D_c[i])))
                        D_c[i] = di
                if max_chg < 1e-10:
                    break
            C_H = np.column_stack([A_H[:, 3 * g:3 * g + 3] @ D_c[i] for i, g in enumerate(supp)] + [B_H])
            WU, _, _, _ = np.linalg.lstsq(C_H, Y_H, rcond=None)
            res = Y_H - C_H @ WU
            return D_c, WU[:S], WU[S:], float(np.sum(res * res))

        k_rank = S + H
        w = np.ones(M)
        for it in range(15):
            sw = np.sqrt(w)[:, None]
            _, _, Vt_s = np.linalg.svd(sw * Y, full_matrices=False)
            V_r = Vt_s[:k_rank]
            res = Y - (Y @ V_r.T) @ V_r
            rn = np.linalg.norm(res, axis=1)
            rn_sorted = np.sort(rn)
            scale = float(np.median(rn_sorted[:M - R])) + 1e-12
            thresh = 1.35 * scale
            w = np.where(rn <= thresh, 1.0, (thresh / (rn + 1e-12)) ** 2)
            if it >= 6:
                top_r = np.argsort(-rn)[:R]
                w_hard = np.ones(M)
                w_hard[top_r] = 0.0
                w = 0.5 * w + 0.5 * w_hard
        fault_list = sorted(np.argsort(-rn)[:R].tolist())

        support = None
        D_cur = None
        for outer in range(4):
            healthy = [m for m in range(M) if m not in fault_list]
            A_H, B_H, Y_H = A[healthy], B[healthy], Y[healthy]
            MR = len(healthy)
            Q_B, _ = np.linalg.qr(B_H)
            Y_p = Y_H - Q_B @ (Q_B.T @ Y_H)
            U_y, _, _ = np.linalg.svd(Y_p, full_matrices=False)
            U_sig = U_y[:, :S]

            scores = np.zeros(G)
            d_music = []
            for g in range(G):
                Ag_p = A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])
                Ug, sg, Vtg = np.linalg.svd(Ag_p, full_matrices=False)
                _, sc, Vtc = np.linalg.svd(U_sig.T @ Ug, full_matrices=False)
                scores[g] = sc[0]
                v_dir = Vtg.T @ (Vtc[0] / (sg + 1e-12))
                v_dir /= np.linalg.norm(v_dir) + 1e-15
                d_music.append(v_dir)

            cand_supp = sorted(np.argsort(-scores)[:S].tolist())
            D_cur, W_cur, U_cur, cur_loss = als(A_H, B_H, Y_H, cand_supp, [d_music[g] for g in cand_supp], n_iter=20)
            support = cand_supp

            top_pool = np.argsort(-scores)[:min(G, max(2 * S + 10, 30))].tolist()
            for _ in range(2):
                C_p = np.column_stack([
                    (A_H[:, 3 * g:3 * g + 3] - Q_B @ (Q_B.T @ A_H[:, 3 * g:3 * g + 3])) @ D_cur[i]
                    for i, g in enumerate(support)
                ])
                res_p = Y_p - C_p @ W_cur
                if np.linalg.norm(res_p) <= math.sqrt(MR * K) * float(sigma) * 1.15:
                    break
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
                best_trial = None
                for drop_i in range(S):
                    t_supp = sorted([support[j] for j in range(S) if j != drop_i] + [best_g])
                    tD, tW, tU, tloss = als(A_H, B_H, Y_H, t_supp, [d_music[g] for g in t_supp], n_iter=15)
                    if tloss < cur_loss * 0.995:
                        cur_loss = tloss
                        best_trial = (t_supp, tD, tW, tU)
                if best_trial is not None:
                    support, D_cur, W_cur, U_cur = best_trial
                else:
                    break

            X_tmp = np.zeros((3 * G, K), dtype=np.float64)
            for i, g in enumerate(support):
                X_tmp[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
            full_rn = np.linalg.norm(Y - A @ X_tmp - B @ U_cur, axis=1)
            new_faults = sorted(np.argsort(-full_rn)[:R].tolist())
            if new_faults == fault_list and outer >= 1:
                break
            fault_list = new_faults

        healthy = [m for m in range(M) if m not in fault_list]
        D_cur, W_cur, U_cur, _ = als(A[healthy], B[healthy], Y[healthy], support, D_cur, n_iter=40)
        Xhat = np.zeros((3 * G, K), dtype=np.float64)
        for i, g in enumerate(support):
            Xhat[3 * g:3 * g + 3] = np.outer(D_cur[i], W_cur[i])
        return torch.from_numpy(Xhat), torch.from_numpy(U_cur)
'''


def make_workspace(name: str, pullback_code: str, transfer_code: str, recover_code: str):
    ws = CTRL_ROOT / "workspaces" / name
    if ws.exists():
        shutil.rmtree(ws)
    shutil.copytree(ENV_DIR, ws)
    if pullback_code is not None:
        s_raw = (ENV_DIR / "stripes.py").read_bytes()
        marker = b"    # EXTENSION\n"
        prefix = s_raw[: s_raw.index(marker) + len(marker)]
        (ws / "stripes.py").write_bytes(prefix + pullback_code.encode("utf-8"))
    if transfer_code is not None and recover_code is not None:
        i_raw = (ENV_DIR / "instrument.py").read_bytes()
        marker = b"    # EXTENSION\n"
        prefix = i_raw[: i_raw.index(marker) + len(marker)]
        (ws / "instrument.py").write_bytes(prefix + (transfer_code + "\n" + recover_code).encode("utf-8"))
    return ws


def run_control(name: str, ws: pathlib.Path):
    log_dir = CTRL_ROOT / "logs" / name
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws}:/workspace:ro",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE_TAG,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    reward = (log_dir / "reward.txt").read_text().strip()
    results = json.loads((log_dir / "results.json").read_text())
    return proc.returncode, reward, results, proc.stdout.strip(), proc.stderr.strip()


def main():
    # Build image strictly with required tag
    subprocess.run(
        ["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)],
        check=True,
    )

    controls = [
        ("ctrl1_nop", None, None, None),
        ("ctrl2_standalone_bypass", BYPASS_PULLBACK, BYPASS_TRANSFER, RECOVER_BLIND_ORACLE),
        ("ctrl3_decoupled_naive", EXACT_PULLBACK, EXACT_TRANSFER, RECOVER_DECOUPLED_NAIVE),
        ("ctrl4a_strong_huber_3dof", EXACT_PULLBACK, EXACT_TRANSFER, RECOVER_STRONG_4A_HUBER_3DOF),
        ("ctrl4b_strong_pb_rank1_omp", EXACT_PULLBACK, EXACT_TRANSFER, RECOVER_STRONG_4B_PB_RANK1_OMP),
        ("ctrl5_blind_independent_oracle", EXACT_PULLBACK, EXACT_TRANSFER, RECOVER_BLIND_ORACLE),
    ]

    summary = {}
    for name, pb, tr, rec in controls:
        ws = make_workspace(name, pb, tr, rec)
        rc, rew, res, out, err = run_control(name, ws)
        counts = res["counts"]
        fams_failed = [f for f, v in res["families"].items() if v["fail"] > 0]
        summary[name] = {
            "reward": float(rew),
            "counts": counts,
            "failed_families": fams_failed,
            "elapsed_sec": res.get("elapsed_sec"),
            "peak_rss_mib": res.get("peak_rss_mib"),
            "aggregate_means": res.get("aggregate_means"),
            "aggregate_maxes": res.get("aggregate_maxes"),
        }
        print(f"{name:32s} | reward={rew} | pass={counts['pass']:2d}/{counts['total']:2d} | "
              f"t={res.get('elapsed_sec')}s | rss={res.get('peak_rss_mib')}MiB | failed_fams={len(fams_failed)}")
        if name == "ctrl5_blind_independent_oracle":
            print("  blind oracle means:", res.get("aggregate_means"))
            print("  blind oracle maxes:", res.get("aggregate_maxes"))

    (CTRL_ROOT / "controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
