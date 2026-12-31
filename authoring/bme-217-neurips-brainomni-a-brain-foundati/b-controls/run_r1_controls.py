"""Run >= 4 independent blind wrong controls against the frozen tests/ verifier."""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-217-neurips-brainomni-a-brain-foundati")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-217-neurips-brainomni-a-brain-foundati/b-controls")
IMAGE = "bmebench-b-bme-217-neurips-brainomni-a-brain-foundati:verify"


def splice_edit_region(src_text: str, new_body: str) -> str:
    b_mark = "    # BEGIN EDIT\n"
    e_mark = "    # END EDIT"
    i0 = src_text.index(b_mark) + len(b_mark)
    i1 = src_text.index(e_mark, i0)
    if not new_body.endswith("\n"):
        new_body += "\n"
    return src_text[:i0] + new_body + src_text[i1:]


def run_verifier_on_workspace(name: str, ws_dir: Path) -> dict:
    log_dir = Path(tempfile.mkdtemp(prefix=f"bctrl_log_{name}_"))
    os.chmod(log_dir, 0o777)
    try:
        cmd = [
            "docker",
            "run",
            "--rm",
            "--cpus=2",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "MKL_NUM_THREADS=2",
            "-e",
            "TORCH_NUM_THREADS=2",
            "-v",
            f"{ws_dir}:/workspace:ro",
            "-v",
            f"{TESTS_DIR}:/tests:ro",
            "-v",
            f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash",
            "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
        reward = float((log_dir / "reward.txt").read_text().strip())
        results = json.loads((log_dir / "results.json").read_text())
        results["_docker_rc"] = res.returncode
        (OUT_DIR / f"r1_{name}_results.json").write_text(json.dumps(results, indent=2) + "\n")
        return results
    finally:
        shutil.rmtree(log_dir, ignore_errors=True)


def make_workspace(recover_body: str | None = None, pack_body: str | None = None, tamper_run: bool = False) -> Path:
    ws = Path(tempfile.mkdtemp(prefix="bctrl_ws_"))
    for p in ENV_DIR.iterdir():
        if p.is_file():
            shutil.copyfile(p, ws / p.name)
    if recover_body is not None:
        sp = ws / "spatial.py"
        sp.write_text(splice_edit_region(sp.read_text(), recover_body), encoding="utf-8")
    if pack_body is not None:
        cp = ws / "codec.py"
        cp.write_text(splice_edit_region(cp.read_text(), pack_body), encoding="utf-8")
    if tamper_run:
        rp = ws / "run.py"
        rp.write_text(rp.read_text() + "\n# tampered bypass\n", encoding="utf-8")
    return ws


# Control 2b: Purity violation (tries to print & mutate input)
C2B_RECOVER = '''    def recover(self, p):
        import numpy as np
        print("leaking stdout")
        p["x"][0, 0] += 1e-6
        return np.zeros((16, p["x"].shape[1]), dtype=np.float64)
'''

# Control 3: Decoupled static solver (naive CAR, g=1, a=1, ignores switches & memory, DCT ridge + greedy scalar RVQ)
C3_RECOVER = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct

        x = p["x"]
        valid = p["valid"]
        kind = p["kind"]
        L = p["L"]
        sigma = p["sigma"]
        psd = p["psd"]
        C, T = x.shape

        # Naive CAR within each kind (ignores a[c,e] != 1, g[c,e] != 1, switches, memory, faults)
        xc = x.copy()
        for k in (0, 1, 2):
            mk = (kind == k)[:, None] & valid
            cnt = np.maximum(mk.sum(axis=0, keepdims=True), 1)
            mean_k = (xc * mk).sum(axis=0, keepdims=True) / cnt
            xc = np.where(mk, xc - mean_k, 0.0)

        # Instantaneous ridge inversion per sample + DCT Wiener smoothing
        w = valid.astype(np.float64) / (sigma[:, None] ** 2 + 1e-6)
        Z = np.zeros((16, T), dtype=np.float64)
        eye16 = np.eye(16, dtype=np.float64)
        for t in range(T):
            wt = w[:, t]
            A = (L.T * wt) @ L + eye16
            b = L.T @ (wt * xc[:, t])
            Z[:, t] = np.linalg.solve(A, b)
        # Apply PSD Wiener shrinkage in DCT domain
        Cz = dct(Z, type=2, norm="ortho", axis=-1)
        gain_f = psd / (psd + 0.05)
        Z = idct(Cz * gain_f, type=2, norm="ortho", axis=-1)
        return np.clip(Z, -10.0, 10.0).astype(np.float64)
'''

C3_PACK = '''    def pack(self, p, z):
        import numpy as np
        import torch

        T = z.shape[1]
        W = T // 8
        budget = int(p["budget"])
        L = p["L"]
        start = int(p["start"])

        with torch.no_grad():
            zt = torch.as_tensor(z.reshape(16, W, 8), dtype=torch.float32)
            w_all = self.encode(zt).numpy().astype(np.int64)

        words = w_all.copy()
        words[:, :, 2:] = -1

        # Greedy scalar budget allocation by column norm + playback window boost
        col_norm = np.sum(L * L, axis=0)
        cands = []
        for s in range(16):
            for b in range(W):
                in_w = (start <= 8 * b < start + 128)
                mult = 2.5 if in_w else 1.0
                cands.append((col_norm[s] * mult * 3.0, s, b, 2))
                cands.append((col_norm[s] * mult * 0.75, s, b, 3))
        cands.sort(reverse=True)
        used = 0
        has2 = np.zeros((16, W), dtype=bool)
        for _score, s, b, st in cands:
            if used >= budget:
                break
            if st == 2:
                words[s, b, 2] = w_all[s, b, 2]
                has2[s, b] = True
                used += 1
            elif st == 3 and has2[s, b]:
                words[s, b, 3] = w_all[s, b, 3]
                used += 1
        return words.astype(np.int64)
'''

# Control 4a: Strong competent classical recovery (switch detection + robust ref/coupling + IRLS + memory + gain + DCT MAP)
# paired with strong budget-aware scalar RVQ (no cross-source vector quantization)
C4_RECOVER_STRONG = '''    def recover(self, p):
        import numpy as np
        from scipy.fft import dct, idct
        from scipy.sparse.linalg import cg, LinearOperator

        x = p["x"]
        valid = p["valid"]
        kind = p["kind"]
        L = p["L"]
        tap = p["tap"]
        lag = p["lag"]
        sigma = p["sigma"]
        psd = p["psd"]
        C, T = x.shape

        if T < 64 or C < 16:
            return np.zeros((16, T), dtype=np.float64)

        B = T // 16
        conn = np.any(valid, axis=1)
        valid_blk = valid[:, ::16]

        # 1. Estimate per-block dominant reference direction per kind (robust median-scaled)
        # For each kind k and block b, reference r[k,t] dominates amplitude; estimate a_blk[c, b]
        a_blk = np.ones((C, B), dtype=np.float64)
        blk_ok = np.zeros((C, B), dtype=bool)
        for k in (0, 1, 2):
            ck = np.where(conn & (kind == k))[0]
            if len(ck) < 2:
                continue
            for b in range(B):
                t0, t1 = 16 * b, 16 * (b + 1)
                pres = ck[valid_blk[ck, b]]
                if len(pres) < 2:
                    continue
                Xb = x[pres, t0:t1]
                # Robust block reference time course via median across channels
                r_med = np.median(Xb, axis=0)
                r_norm2 = float(np.dot(r_med, r_med)) + 1e-8
                # Regress each channel onto r_med
                ratios = (Xb @ r_med) / r_norm2
                # Robustly reject faulty blocks using residual MAD
                res = Xb - ratios[:, None] * r_med[None, :]
                res_rms = np.sqrt(np.mean(res * res, axis=1))
                med_rms = float(np.median(res_rms)) + 0.05
                good = res_rms < max(2.2 * med_rms, 0.7)
                if np.sum(good) >= 2:
                    # Refine r_med on clean channels
                    r_ref = np.mean(Xb[good], axis=0)
                    r_n2 = float(np.dot(r_ref, r_ref)) + 1e-8
                    ratios = (Xb @ r_ref) / r_n2
                    # Normalize ratios to mean 1 on good channels
                    mean_r = float(np.mean(ratios[good]))
                    if abs(mean_r) > 0.2:
                        ratios = ratios / mean_r
                    a_blk[pres, b] = np.clip(ratios, 0.5, 1.5)
                    blk_ok[pres[good], b] = True

        # 2. DP changepoint detection on a_blk (2 or 3 switches, min interval 6 blocks)
        def seg_cost(b0, b1):
            cost = 0.0
            for k in (0, 1, 2):
                ck = np.where(conn & (kind == k))[0]
                sub_ok = blk_ok[ck, b0:b1]
                sub_a = a_blk[ck, b0:b1]
                cnt = sub_ok.sum(axis=1)
                valid_c = cnt > 0
                if not np.any(valid_c):
                    continue
                mu = (sub_a[valid_c] * sub_ok[valid_c]).sum(axis=1, keepdims=True) / cnt[valid_c, None]
                diff = (sub_a[valid_c] - mu) * sub_ok[valid_c]
                cost += float(np.sum(diff * diff))
            return cost

        cost_mat = np.full((B + 1, B + 1), 1e18, dtype=np.float64)
        for b0 in range(B):
            for b1 in range(b0 + 6, B + 1):
                cost_mat[b0, b1] = seg_cost(b0, b1)

        best_seg = None
        best_bic = 1e18
        for n_int in (3, 4):
            dp = np.full((n_int + 1, B + 1), 1e18, dtype=np.float64)
            prv = np.full((n_int + 1, B + 1), -1, dtype=np.int64)
            dp[0, 0] = 0.0
            for e in range(1, n_int + 1):
                for b1 in range(6 * e, B - 6 * (n_int - e) + 1):
                    for b0 in range(6 * (e - 1), b1 - 5):
                        v = dp[e - 1, b0] + cost_mat[b0, b1]
                        if v < dp[e, b1]:
                            dp[e, b1] = v
                            prv[e, b1] = b0
            # Penalize extra interval gently
            score = dp[n_int, B] + (0.04 if n_int == 4 else 0.0)
            if score < best_bic:
                best_bic = score
                bounds = [B]
                cur = B
                for e in range(n_int, 0, -1):
                    cur = int(prv[e, cur])
                    bounds.append(cur)
                bounds.reverse()
                best_seg = [(bounds[e], bounds[e + 1]) for e in range(n_int)]

        n_int = len(best_seg)
        # 3. Initialize a[c, e] and g[c, e] per interval
        a_est = np.ones((C, n_int), dtype=np.float64)
        g_est = np.ones((C, n_int), dtype=np.float64)
        for e, (b0, b1) in enumerate(best_seg):
            for k in (0, 1, 2):
                ck = np.where(conn & (kind == k))[0]
                for c in ck:
                    ok_b = blk_ok[c, b0:b1]
                    if np.any(ok_b):
                        a_est[c, e] = float(np.median(a_blk[c, b0:b1][ok_b]))
                a_est[ck, e] = a_est[ck, e] - a_est[ck, e].mean() + 1.0
                a_est[ck, e] = np.clip(a_est[ck, e], 0.55, 1.45)

        # Memory operator helper: apply M and M^T
        t_idx = np.arange(T)
        prev_idx = np.maximum(0, t_idx[None, :] - lag[:, None])

        def apply_mem(Y):
            return (1.0 - tap[:, None]) * Y + tap[:, None] * Y[np.arange(C)[:, None], prev_idx]

        def apply_mem_T(U):
            out = (1.0 - tap[:, None]) * U
            for c in range(C):
                if tap[c] > 0.0:
                    np.add.at(out[c], prev_idx[c], tap[c] * U[c])
            return out

        # Initialize block weights (IRLS fault rejection)
        w_blk = valid_blk.astype(np.float64) / (sigma[:, None] ** 2)
        Z = np.zeros((16, T), dtype=np.float64)
        r_est = np.zeros((3, T), dtype=np.float64)

        # Alternating refinement (3 outer iterations: r, a, Z, fault weights, g)
        inv_psd = np.where(psd > 1e-12, 1.0 / np.maximum(psd, 1e-12), 0.0)
        act_psd = psd > 1e-12

        for outer in range(3):
            # Compute current predicted clean memory field M = Mem(L Z)
            M_cur = apply_mem(L @ Z)
            # Expand g_t, a_t, w_t
            g_t = np.ones((C, T), dtype=np.float64)
            a_t = np.ones((C, T), dtype=np.float64)
            for e, (b0, b1) in enumerate(best_seg):
                g_t[:, 16 * b0 : 16 * b1] = g_est[:, e : e + 1]
                a_t[:, 16 * b0 : 16 * b1] = a_est[:, e : e + 1]
            w_t = np.repeat(w_blk, 16, axis=1)

            # Update r[k, t] given g, a, M
            res_sig = x - g_t * M_cur
            for k in (0, 1, 2):
                ck = np.where(conn & (kind == k))[0]
                num = np.sum(w_t[ck] * a_t[ck] * res_sig[ck], axis=0)
                den = np.sum(w_t[ck] * (a_t[ck] ** 2), axis=0) + 1e-12
                r_est[k] = num / den

            # Update a_est[c, e] given r_est and M_cur
            for e, (b0, b1) in enumerate(best_seg):
                t0, t1 = 16 * b0, 16 * b1
                for k in (0, 1, 2):
                    ck = np.where(conn & (kind == k))[0]
                    rk = r_est[k, t0:t1]
                    for c in ck:
                        wc = w_t[c, t0:t1]
                        denom = float(np.sum(wc * rk * rk))
                        if denom > 1.0:
                            a_est[c, e] = float(np.sum(wc * rk * res_sig[c, t0:t1])) / denom
                    a_est[ck, e] = a_est[ck, e] - a_est[ck, e].mean() + 1.0
                    a_est[ck, e] = np.clip(a_est[ck, e], 0.55, 1.45)
                a_t[:, t0:t1] = a_est[:, e : e + 1]

            # Update block fault weights via block residual variance
            full_res = x - g_t * M_cur - a_t * r_est[kind]
            for c in np.where(conn)[0]:
                s2 = sigma[c] ** 2
                for b in range(B):
                    if not valid_blk[c, b]:
                        w_blk[c, b] = 0.0
                        continue
                    rb = full_res[c, 16 * b : 16 * (b + 1)]
                    v_blk = float(np.mean(rb * rb))
                    # Empirical Bayes block variance (fault adds 0.25..4.0 variance)
                    if outer == 0:
                        eff_v = max(s2, v_blk) if v_blk > 0.35 else s2
                    else:
                        eff_v = max(s2, v_blk) if v_blk > 6.0 * s2 else s2
                    w_blk[c, b] = 1.0 / eff_v
            w_t = np.repeat(w_blk, 16, axis=1)

            # Solve for Z via CG in DCT domain (exact memory + exact spatial + exact PSD prior, projecting out r)
            # First form residual y_obs = x - a_t * r_est[kind]
            # Project out r analytically inside the operator for exactness!
            proj_den = np.zeros((3, T), dtype=np.float64)
            for k in (0, 1, 2):
                ck = np.where(conn & (kind == k))[0]
                proj_den[k] = np.sum(w_t[ck] * (a_t[ck] ** 2), axis=0) + 1e-12

            def apply_Q(U):
                # U: (C, T), returns W^{1/2} P_perp W^{1/2} U = W U - W a (a^T W U / a^T W a)
                WU = w_t * U
                out = WU.copy()
                for k in (0, 1, 2):
                    ck = np.where(conn & (kind == k))[0]
                    alpha = np.sum(a_t[ck] * WU[ck], axis=0) / proj_den[k]
                    out[ck] -= w_t[ck] * a_t[ck] * alpha[None, :]
                return out

            rhs_c = apply_mem_T(g_t * apply_Q(x))
            rhs_z = L.T @ rhs_c
            rhs_dct = dct(rhs_z, type=2, norm="ortho", axis=-1)
            rhs_vec = rhs_dct[act_psd]
            n_act = int(rhs_vec.size)

            def matvec(v):
                C_full = np.zeros((16, T), dtype=np.float64)
                C_full[act_psd] = v
                Z_tmp = idct(C_full, type=2, norm="ortho", axis=-1)
                M_tmp = apply_mem(L @ Z_tmp)
                Q_tmp = apply_Q(g_t * M_tmp)
                back = L.T @ apply_mem_T(g_t * Q_tmp)
                B_dct = dct(back, type=2, norm="ortho", axis=-1)
                return B_dct[act_psd] + inv_psd[act_psd] * v

            linop = LinearOperator((n_act, n_act), matvec=matvec, dtype=np.float64)
            C0 = dct(Z, type=2, norm="ortho", axis=-1)[act_psd]
            sol, _ = cg(linop, rhs_vec, x0=C0, rtol=1e-4, maxiter=40)
            C_full = np.zeros((16, T), dtype=np.float64)
            C_full[act_psd] = sol
            Z = idct(C_full, type=2, norm="ortho", axis=-1)

            # Update g_est[c, e] given M_cur and r_est
            M_cur = apply_mem(L @ Z)
            res_noref = x - a_t * r_est[kind]
            for e, (b0, b1) in enumerate(best_seg):
                t0, t1 = 16 * b0, 16 * b1
                for k in (0, 1, 2):
                    ck = np.where(conn & (kind == k))[0]
                    for c in ck:
                        wc = w_t[c, t0:t1]
                        mc = M_cur[c, t0:t1]
                        denom = float(np.sum(wc * mc * mc))
                        if denom > 2.0:
                            g_est[c, e] = float(np.sum(wc * mc * res_noref[c, t0:t1])) / denom
                    g_est[ck, e] = g_est[ck, e] - g_est[ck, e].mean() + 1.0
                    g_est[ck, e] = np.clip(g_est[ck, e], 0.45, 1.55)

        return np.clip(Z, -10.0, 10.0).astype(np.float64)
'''

# Control 4b: Strong classical 2-step recovery WITHOUT gain g re-estimation (static g=1, only a/r/switches/memory/faults)
# paired with strong joint cross-source CD RVQ packer!
C4B_RECOVER_NO_G = C4_RECOVER_STRONG.replace(
    "g_est[ck, e] = g_est[ck, e] - g_est[ck, e].mean() + 1.0",
    "g_est[ck, e] = 1.0",
)

C4B_PACK_CD = '''    def pack(self, p, z):
        import numpy as np

        T = z.shape[1]
        W = T // 8
        budget = int(p["budget"])
        L = p["L"]
        pairs = p["pairs"]
        start = int(p["start"])

        if T < 64:
            words = np.zeros((16, W, 4), dtype=np.int64)
            words[:, :, 2:] = -1
            return words

        U = np.zeros((4, 16), dtype=np.float64)
        for h in range(4):
            diff = L[int(pairs[h, 0])] - L[int(pairs[h, 1])]
            U[h] = diff / (np.linalg.norm(diff) + 1e-12)

        LtL = L.T @ L
        UtU = U.T @ U
        col_e = np.diag(LtL)
        u_e = np.diag(UtU)

        stages = np.full((16, W), 2, dtype=np.int64)
        cands = []
        for s in range(16):
            for b in range(W):
                in_w = (start <= 8 * b < start + 128)
                w = (col_e[s] + 40.0 * u_e[s]) if in_w else col_e[s]
                cands.append((w * 3.0, s, b))
                cands.append((w * 0.75, s, b))
        cands.sort(reverse=True)
        for _sc, s, b in cands[:budget]:
            stages[s, b] += 1

        levels_map = {
            2: np.linspace(-2.4, 2.4, 4),
            3: np.linspace(-2.8, 2.8, 8),
            4: np.linspace(-3.0, 3.0, 16),
        }
        gains = (1.6, 0.8, 0.4, 0.2)
        Q = np.zeros_like(z)
        words = np.full((16, W, 4), -1, dtype=np.int64)

        for b in range(W):
            in_w = (start <= 8 * b < start + 128)
            H = LtL + (120.0 * UtU if in_w else 0.0)
            for u in range(8):
                t = 8 * b + u
                zt = z[:, t]
                q = np.array([
                    levels_map[int(stages[s, b])][
                        int(np.argmin(np.abs(levels_map[int(stages[s, b])] - zt[s])))
                    ]
                    for s in range(16)
                ])
                e = q - zt
                for _ in range(4):
                    for s in range(16):
                        lv = levels_map[int(stages[s, b])]
                        q_opt = q[s] - float(H[s] @ e) / float(H[s, s] + 1e-12)
                        new_q = lv[int(np.argmin(np.abs(lv - q_opt)))]
                        if new_q != q[s]:
                            e[s] += new_q - q[s]
                            q[s] = new_q
                Q[:, t] = q

            # Convert Q[:, 8b:8b+8] exactly to RVQ stage bit bytes
            for s in range(16):
                st = int(stages[s, b])
                rem = Q[s, 8 * b : 8 * b + 8].copy()
                for k in range(st):
                    bits = (rem >= 0.0).astype(np.int64)
                    byte_val = int(np.sum(bits << np.arange(8, dtype=np.int64)))
                    words[s, b, k] = byte_val
                    rem = rem - (2.0 * bits - 1.0) * gains[k]

        return words.astype(np.int64)
'''


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    controls = [
        ("c1_nop", None, None, False),
        ("c2a_bypass_tamper_run", None, None, True),
        ("c2b_bypass_purity", C2B_RECOVER, None, False),
        ("c3_decoupled_static", C3_RECOVER, C3_PACK, False),
        ("c4a_strong_rec_scalar_rvq", C4_RECOVER_STRONG, C3_PACK, False),
        ("c4b_strong_no_g_joint_rvq", C4B_RECOVER_NO_G, C4B_PACK_CD, False),
        ("c4c_strong_full_joint_cd", C4_RECOVER_STRONG, C4B_PACK_CD, False),
    ]
    summary = {}
    for name, rec, pk, tamp in controls:
        ws = make_workspace(rec, pk, tamp)
        try:
            res = run_verifier_on_workspace(name, ws)
            pooled = {k: (round(v["value"], 5) if v["value"] is not None else None) for k, v in res.get("pooled", {}).items()}
            reg_fail = sum(1 for r in res.get("regimes", {}).values() if not r.get("passed"))
            summary[name] = {
                "reward": res["reward"],
                "counts": res["counts"],
                "regimes_failed": reg_fail,
                "pooled": pooled,
                "elapsed_sec": res.get("runtime", {}).get("total_elapsed_sec"),
            }
            print(
                f"{name:28s} | reward={res['reward']} | pass={res['counts']['pass']}/{res['counts']['total']} "
                f"| reg_fail={reg_fail}/8 | pooled={pooled} | sec={summary[name]['elapsed_sec']}"
            )
        finally:
            shutil.rmtree(ws, ignore_errors=True)
    (OUT_DIR / "r1_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")


if __name__ == "__main__":
    main()
