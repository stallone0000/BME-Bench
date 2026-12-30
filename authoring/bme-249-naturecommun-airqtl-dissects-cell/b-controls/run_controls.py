"""Build and run Role B wrong controls + blind reference solver against the frozen /tests/test.sh."""
import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-249-naturecommun-airqtl-dissects-cell")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-249-naturecommun-airqtl-dissects-cell/b-controls")
IMAGE = "bmebench-b-bme-249-naturecommun-airqtl-dissects-cell:verify"

KINSHIP_PREFIX = (ENV_DIR / "kinship.py").read_text().split("# --- extension ---")[0] + "# --- extension ---\n"
HERIT_PREFIX = (ENV_DIR / "heritability.py").read_text().split("# --- extension ---")[0] + "# --- extension ---\n"

# --- Stage 1 implementations ---
ROBUST_STAGE1_CODE = '''
import numpy as np

def prepare(y, dosage, counts, quality):
    M, N = y.shape
    H = len(counts)
    D = H // 2
    y64 = y.astype(np.float64)
    starts = np.concatenate([[0], np.cumsum(counts[:-1])])
    ends = np.cumsum(counts)
    grp = np.repeat(np.arange(H), counts)

    q_med = np.median(quality)
    q_mad = np.median(np.abs(quality - q_med)) * 1.4826 + 1e-6
    qn = np.clip((quality - q_med) / q_mad, -4.5, 4.5)
    B = np.column_stack([
        qn, qn ** 2, qn ** 3, np.tanh(qn), np.sin(0.8 * qn),
        np.maximum(0.0, qn - 0.7), np.maximum(0.0, -qn - 0.7),
    ])
    z0 = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        z0[:, h] = np.median(y64[:, starts[h]:ends[h]], axis=1)
    y_within = y64 - z0[:, grp]

    B_grp = np.empty((H, B.shape[1]), dtype=np.float64)
    for h in range(H):
        B_grp[h] = B[starts[h]:ends[h]].mean(axis=0)
    B_within = B - B_grp[grp]

    mad_g = np.median(np.abs(y_within), axis=1, keepdims=True) * 1.4826 + 1e-3
    y_clip = np.clip(y_within, -2.5 * mad_g, 2.5 * mad_g)
    BtB = B_within.T @ B_within + 1e-2 * np.eye(B.shape[1])
    coef = np.linalg.solve(BtB, B_within.T @ y_clip.T).T
    for _ in range(2):
        r = y_within - coef @ B_within.T
        mad_r = np.median(np.abs(r), axis=1, keepdims=True) * 1.4826 + 1e-3
        r_clip = np.clip(r, -2.2 * mad_r, 2.2 * mad_r)
        coef += np.linalg.solve(BtB, B_within.T @ r_clip.T).T

    y_adj = y64 - coef @ B.T
    s_g = np.median(np.abs(y_adj - z0[:, grp]), axis=1) * 1.4826 + 1e-3

    z = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        blk = y_adj[:, starts[h]:ends[h]]
        med = np.median(blk, axis=1)
        if counts[h] <= 2:
            z[:, h] = med
        else:
            loc = med.copy()
            thresh = 1.6 * s_g[:, None]
            for _ in range(3):
                diff = blk - loc[:, None]
                ad = np.abs(diff)
                w_h = np.where(ad <= thresh, 1.0, thresh / (ad + 1e-12))
                loc = (w_h * blk).sum(axis=1) / (w_h.sum(axis=1) + 1e-12)
            z[:, h] = loc

    res_cell = y_adj - z[:, grp]
    sig_cell_g = np.median(np.abs(res_cell), axis=1) * 1.4826 + 1e-3

    z_std = z / sig_cell_g[:, None]
    z_cent = z_std.copy()
    z_cent[:, :D] -= z_cent[:, :D].mean(axis=1, keepdims=True)
    z_cent[:, D:] -= z_cent[:, D:].mean(axis=1, keepdims=True)

    G = dosage.reshape(M * 6, D).astype(np.float64)
    G = G - G.mean(axis=1, keepdims=True)
    g_sd = G.std(axis=1, keepdims=True)
    G = G[g_sd[:, 0] > 1e-4]
    if len(G) > 0:
        G /= (G.std(axis=1, keepdims=True) + 1e-8)
        _, sg, vtg = np.linalg.svd(G, full_matrices=False)
        n_gpc = min(4, D - 2)
        g_pcs = vtg[:n_gpc].T
    else:
        g_pcs = np.zeros((D, 0))

    _, sv, vt = np.linalg.svd(z_cent, full_matrices=False)
    eig = (sv ** 2) / M
    med_eig = np.median(eig[min(20, len(eig)//2):]) if len(eig) > 25 else np.median(eig)
    gamma = H / max(M, 1)
    thresh_eig = med_eig * (1.8 + 2.5 * np.sqrt(gamma))
    n_epc = min(max(int(np.sum(eig[:16] > thresh_eig)), 2), min(16, vt.shape[0]))
    epcs = vt[:n_epc].T

    cols = [epcs]
    rem = 20 - epcs.shape[1]
    if rem > 0 and g_pcs.shape[1] > 0:
        take = min(rem, g_pcs.shape[1])
        cols.append(np.vstack([g_pcs[:, :take], g_pcs[:, :take]]))
    C_raw = np.hstack(cols)
    S_int = np.repeat(np.eye(2), D, axis=0)
    C_raw = C_raw - S_int @ np.linalg.lstsq(S_int, C_raw, rcond=None)[0]
    Q, _ = np.linalg.qr(C_raw)
    c = np.zeros((H, 20), dtype=np.float64)
    k_c = min(20, Q.shape[1])
    c[:, :k_c] = Q[:, :k_c] * np.sqrt(H)

    X_nuis = np.column_stack([S_int, c[:, :k_c]])
    P_nuis = X_nuis @ np.linalg.pinv(X_nuis)
    R = z_std - z_std @ P_nuis.T
    df_factor = H / max(H - X_nuis.shape[1], 1.0)
    R0, R1 = R[:, :D], R[:, D:]
    v0 = float(np.clip(np.median(np.mean(R0 ** 2, axis=0) * df_factor - 1.0 / counts[:D]), 0.02, 15.0))
    v1 = float(np.clip(np.median(np.mean(R1 ** 2, axis=0) * df_factor - 1.0 / counts[D:]), 0.02, 15.0))
    v01 = float(np.clip(np.median(np.mean(R0 * R1, axis=0) * df_factor), -0.95 * np.sqrt(v0 * v1), 0.95 * np.sqrt(v0 * v1)))
    cov2 = np.array([[v0, v01], [v01, v1]])
    ev2, evec2 = np.linalg.eigh(cov2)
    cov2 = (evec2 * np.clip(ev2, 0.01, 20.0)) @ evec2.T

    K = np.kron(cov2, np.eye(D))
    if len(G) > 0:
        K_gen = 0.5 * ((G.T @ G) / len(G) + ((G.T @ G) / len(G)).T)
        emp_cov = (R.T @ R) / M * df_factor
        off = ~np.eye(D, dtype=bool)
        kg_off = K_gen[off]
        if np.var(kg_off) > 1e-6:
            emp_avg = (emp_cov[:D, :D][off] + emp_cov[D:, D:][off] + emp_cov[:D, D:][off]) / 3.0
            vg = float(np.clip(np.dot(kg_off, emp_avg) / (np.dot(kg_off, kg_off) + 1e-8), 0.0, 2.0))
            if vg > 0.005:
                K += vg * np.block([[K_gen, K_gen], [K_gen, K_gen]])

    K = 0.5 * (K + K.T)
    evk, eveck = np.linalg.eigh(K)
    K = (eveck * np.clip(evk, 1e-4, 45.0)) @ eveck.T
    K = 0.5 * (K + K.T)
    return np.clip(z, -100.0, 100.0), np.clip(c, -100.0, 100.0), K
'''

DECOUPLED_STATIC_STAGE1_CODE = '''
import numpy as np

def prepare(y, dosage, counts, quality):
    M, N = y.shape
    H = len(counts)
    y64 = y.astype(np.float64)
    q = quality - quality.mean()
    slope = (y64 @ q) / (np.dot(q, q) + 1e-8)
    y_adj = y64 - np.outer(slope, q)
    starts = np.concatenate([[0], np.cumsum(counts[:-1])])
    ends = np.cumsum(counts)
    z = np.empty((M, H), dtype=np.float64)
    for h in range(H):
        z[:, h] = y_adj[:, starts[h]:ends[h]].mean(axis=1)
    zc = z - z.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    c = np.zeros((H, 20), dtype=np.float64)
    k_c = min(8, vt.shape[0])
    c[:, :k_c] = vt[:k_c].T * np.sqrt(H)
    K = 0.25 * np.eye(H, dtype=np.float64)
    return np.clip(z, -100.0, 100.0), np.clip(c, -100.0, 100.0), K
'''

# --- Stage 2 implementations ---
PAIRED_BMA_STAGE2_CODE = '''
import numpy as np

def infer(gram, cross, energy, df):
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    U_pat = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64)

    single_V = np.zeros((P * 4, Q), dtype=np.float64)
    single_pat = np.zeros(P * 4, dtype=np.int32)
    idx = 0
    for j in range(P):
        for p_id in range(4):
            single_V[idx, j] = U_pat[p_id, 0]
            single_V[idx, P + j] = U_pat[p_id, 1]
            single_pat[idx] = p_id
            idx += 1

    pair_V, pair_pat1, pair_pat2 = [], [], []
    for j1 in range(P):
        for j2 in range(j1 + 1, P):
            for p1 in range(4):
                for p2 in range(4):
                    v = np.zeros((Q, 2), dtype=np.float64)
                    v[j1, 0], v[P + j1, 0] = U_pat[p1, 0], U_pat[p1, 1]
                    v[j2, 1], v[P + j2, 1] = U_pat[p2, 0], U_pat[p2, 1]
                    pair_V.append(v)
                    pair_pat1.append(p1)
                    pair_pat2.append(p2)
    pair_V = np.array(pair_V, dtype=np.float64)
    pair_pat1 = np.array(pair_pat1, dtype=np.int32)
    pair_pat2 = np.array(pair_pat2, dtype=np.int32)

    eyeQ = np.eye(Q)
    s2 = np.empty(M, dtype=np.float64)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr_g = np.trace(Gi) / Q + 1e-6
        b_tmp = np.linalg.solve(Gi + 0.05 * tr_g * eyeQ, ci)
        rss = max(energy[i] - float(ci @ b_tmp), 0.05 * energy[i])
        s2[i] = max(rss / max(df_val - 4.0, 1.0), 1e-6)

    g1 = np.einsum("ma,iab,mb->im", single_V, gram, single_V)
    c1 = np.einsum("ma,ia->im", single_V, cross)
    GV2 = np.einsum("iab,mbc->imac", gram, pair_V)
    G2 = np.einsum("mad,imac->imdc", pair_V, GV2)
    c2 = np.einsum("mac,ia->imc", pair_V, cross)

    pi_k = np.array([0.45, 0.40, 0.15], dtype=np.float64)
    pi_pat = np.array([0.45, 0.21, 0.21, 0.13], dtype=np.float64)
    tau2_grid = np.array([0.08, 0.20], dtype=np.float64)

    for _ in range(5):
        inv_s2 = 1.0 / s2
        lp0 = np.full((M, 1), np.log(pi_k[0] + 1e-12))
        lp1 = np.log(pi_k[1] / P + 1e-12) + np.log(pi_pat[single_pat] + 1e-12)
        lp2 = (np.log(pi_k[2] / (P * (P - 1) / 2) + 1e-12)
               + np.log(pi_pat[pair_pat1] + 1e-12) + np.log(pi_pat[pair_pat2] + 1e-12))

        lbf1_list, mu1_list, lbf2_list, mu2_list = [], [], [], []
        for tau2 in tau2_grid:
            lam = tau2 * inv_s2[:, None]
            denom1 = 1.0 + lam * np.maximum(g1, 0.0)
            prec1 = np.maximum(g1, 0.0) * inv_s2[:, None] + 1.0 / tau2
            m1 = (c1 * inv_s2[:, None]) / prec1
            lbf1_list.append(0.5 * (c1 * inv_s2[:, None]) * m1 - 0.5 * np.log(denom1))
            mu1_list.append(m1)

            a00 = np.maximum(G2[:, :, 0, 0], 0.0) * inv_s2[:, None] + 1.0 / tau2
            a11 = np.maximum(G2[:, :, 1, 1], 0.0) * inv_s2[:, None] + 1.0 / tau2
            a01 = G2[:, :, 0, 1] * inv_s2[:, None]
            detA = np.maximum(a00 * a11 - a01 * a01, 1e-12)
            logdet = np.log(np.maximum((tau2 ** 2) * detA, 1e-12))
            rhs0 = c2[:, :, 0] * inv_s2[:, None]
            rhs1 = c2[:, :, 1] * inv_s2[:, None]
            m2_0 = (a11 * rhs0 - a01 * rhs1) / detA
            m2_1 = (-a01 * rhs0 + a00 * rhs1) / detA
            lbf2_list.append(0.5 * (rhs0 * m2_0 + rhs1 * m2_1) - 0.5 * logdet)
            mu2_list.append(np.stack([m2_0, m2_1], axis=-1))

        lbf1_arr = np.stack(lbf1_list, axis=0)
        mx1 = lbf1_arr.max(axis=0)
        w1 = np.exp(lbf1_arr - mx1[None])
        lbf1_mix = mx1 + np.log(w1.mean(axis=0) + 1e-30)
        mu1_mix = ((w1 / (w1.sum(axis=0, keepdims=True) + 1e-30)) * np.stack(mu1_list, axis=0)).sum(axis=0)

        lbf2_arr = np.stack(lbf2_list, axis=0)
        mx2 = lbf2_arr.max(axis=0)
        w2 = np.exp(lbf2_arr - mx2[None])
        lbf2_mix = mx2 + np.log(w2.mean(axis=0) + 1e-30)
        mu2_mix = (((w2 / (w2.sum(axis=0, keepdims=True) + 1e-30))[:, :, :, None]) * np.stack(mu2_list, axis=0)).sum(axis=0)

        lp_all = np.concatenate([lp0, lp1[None] + lbf1_mix, lp2[None] + lbf2_mix], axis=1)
        lp_all -= lp_all.max(axis=1, keepdims=True)
        post = np.exp(lp_all)
        post /= post.sum(axis=1, keepdims=True)

        p0_post, p1_post, p2_post = post[:, 0], post[:, 1:25], post[:, 25:]
        beta_vec = (p1_post * mu1_mix) @ single_V + np.einsum("im,imc,mac->ia", p2_post, mu2_mix, pair_V)

        pi_k = np.array([p0_post.sum() + 2.0, p1_post.sum() + 2.0, p2_post.sum() + 1.0])
        pi_k /= pi_k.sum()
        pat_cnt = np.full(4, 1.0)
        for pid in range(4):
            pat_cnt[pid] += p1_post[:, single_pat == pid].sum() + p2_post[:, pair_pat1 == pid].sum() + p2_post[:, pair_pat2 == pid].sum()
        pi_pat = pat_cnt / pat_cnt.sum()

        quad_b = np.einsum("ia,iab,ib->i", beta_vec, gram, beta_vec)
        cb = np.einsum("ia,ia->i", cross, beta_vec)
        rss_post = np.maximum(energy - 2.0 * cb + quad_b, 0.05 * energy)
        s2 = np.maximum(rss_post / max(df_val - 2.0, 1.0), 1e-6)

    return np.clip(beta_vec.reshape(M, 2, P), -1.5, 1.5)
'''

RIDGE_STAGE2_CODE = '''
import numpy as np

def infer(gram, cross, energy, df):
    M, Q, _ = gram.shape
    P = Q // 2
    beta = np.zeros((M, Q), dtype=np.float64)
    eyeQ = np.eye(Q)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        lam = 0.25 * (np.trace(Gi) / Q + 1.0)
        beta[i] = np.linalg.solve(Gi + lam * eyeQ, ci)
    return np.clip(beta.reshape(M, 2, P), -1.5, 1.5)
'''

JOINT_LASSO_BIC_STAGE2_CODE = '''
import numpy as np

def infer(gram, cross, energy, df):
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    beta = np.zeros((M, Q), dtype=np.float64)
    lam_grid = np.array([0.8, 1.2, 1.6, 2.0, 2.4, 2.8, 3.2])
    eyeQ = np.eye(Q)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr = np.trace(Gi) / Q + 1e-6
        b_r = np.linalg.solve(Gi + 0.05 * tr * eyeQ, ci)
        rss0 = max(energy[i] - float(ci @ b_r), 0.05 * energy[i])
        s2 = max(rss0 / max(df_val - 4.0, 1.0), 1e-6)
        diag = np.maximum(np.diag(Gi), 1e-8)
        best_bic = df_val * np.log(max(energy[i] / df_val, 1e-12))
        best_b = np.zeros(Q)
        for mult in lam_grid:
            lam = mult * np.sqrt(s2 * diag)
            b = np.zeros(Q)
            for _ in range(25):
                for j in range(Q):
                    r_j = ci[j] - (Gi[j] @ b - Gi[j, j] * b[j])
                    if r_j > lam[j]:
                        b[j] = (r_j - lam[j]) / diag[j]
                    elif r_j < -lam[j]:
                        b[j] = (r_j + lam[j]) / diag[j]
                    else:
                        b[j] = 0.0
            supp = np.where(np.abs(b) > 1e-6)[0]
            k = len(supp)
            if k == 0 or k > 6:
                continue
            Gs = Gi[np.ix_(supp, supp)]
            cs = ci[supp]
            b_ref = np.linalg.solve(Gs + 1e-4 * np.eye(k), cs)
            rss = max(energy[i] - 2.0 * float(cs @ b_ref) + float(b_ref @ (Gs @ b_ref)), 1e-12)
            bic = df_val * np.log(rss / df_val) + k * np.log(df_val)
            if bic < best_bic:
                best_bic = bic
                best_b = np.zeros(Q)
                best_b[supp] = b_ref
        beta[i] = best_b
    return np.clip(beta.reshape(M, 2, P), -1.5, 1.5)
'''

UNSTRUCTURED_EB_STAGE2_CODE = '''
import numpy as np

def infer(gram, cross, energy, df):
    M, Q, _ = gram.shape
    P = Q // 2
    df_val = float(df)
    eyeQ = np.eye(Q)
    pairs = [(a, b) for a in range(Q) for b in range(a + 1, Q)]
    s2 = np.empty(M)
    for i in range(M):
        Gi, ci = gram[i], cross[i]
        tr = np.trace(Gi) / Q + 1e-6
        b_tmp = np.linalg.solve(Gi + 0.05 * tr * eyeQ, ci)
        rss = max(energy[i] - float(ci @ b_tmp), 0.05 * energy[i])
        s2[i] = max(rss / max(df_val - 4.0, 1.0), 1e-6)
    inv_s2 = 1.0 / s2
    tau2 = 0.16

    g1 = np.maximum(np.diagonal(gram, axis1=1, axis2=2), 0.0)
    prec1 = g1 * inv_s2[:, None] + 1.0 / tau2
    m1 = (cross * inv_s2[:, None]) / prec1
    lbf1 = 0.5 * (cross * inv_s2[:, None]) * m1 - 0.5 * np.log(1.0 + tau2 * inv_s2[:, None] * g1)

    lbf2 = np.empty((M, len(pairs)))
    m2 = np.empty((M, len(pairs), 2))
    for k_idx, (a, b) in enumerate(pairs):
        a00 = np.maximum(gram[:, a, a], 0.0) * inv_s2 + 1.0 / tau2
        a11 = np.maximum(gram[:, b, b], 0.0) * inv_s2 + 1.0 / tau2
        a01 = gram[:, a, b] * inv_s2
        detA = np.maximum(a00 * a11 - a01 * a01, 1e-12)
        r0, r1 = cross[:, a] * inv_s2, cross[:, b] * inv_s2
        b0 = (a11 * r0 - a01 * r1) / detA
        b1 = (-a01 * r0 + a00 * r1) / detA
        m2[:, k_idx, 0], m2[:, k_idx, 1] = b0, b1
        lbf2[:, k_idx] = 0.5 * (r0 * b0 + r1 * b1) - 0.5 * np.log(np.maximum(tau2**2 * detA, 1e-12))

    lp0 = np.full((M, 1), np.log(0.45))
    lp1 = np.log(0.35 / Q) + lbf1
    lp2 = np.log(0.20 / len(pairs)) + lbf2
    lp_all = np.concatenate([lp0, lp1, lp2], axis=1)
    lp_all -= lp_all.max(axis=1, keepdims=True)
    post = np.exp(lp_all)
    post /= post.sum(axis=1, keepdims=True)

    out = post[:, 1:1+Q] * m1
    for k_idx, (a, b) in enumerate(pairs):
        w = post[:, 1+Q+k_idx]
        out[:, a] += w * m2[:, k_idx, 0]
        out[:, b] += w * m2[:, k_idx, 1]
    return np.clip(out.reshape(M, 2, P), -1.5, 1.5)
'''


def run_one_control(name, setup_fn):
    tmp = Path(tempfile.mkdtemp(prefix=f"bctrl_{name}_"))
    ws = tmp / "workspace"
    logs = tmp / "logs"
    shutil.copytree(ENV_DIR, ws)
    logs.mkdir()
    try:
        setup_fn(ws)
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        rj = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        (CTRL_DIR / f"result_{name}.json").write_text(json.dumps(rj, indent=2) + "\n")
        print(f"\n=== CONTROL: {name} | rc={res.returncode} | reward={reward} ===")
        if rj:
            c = rj["counts"]
            print(f"  counts: pass={c['pass']}/{c['total']} fail={c['fail']}")
            for fam, st in rj["families"].items():
                print(f"    {fam:32s}: {st['pass']}/{st['total']}")
            for case in rj["cases"]:
                if not case["pass"]:
                    print(f"    FAIL [{case['family']}] {case['name']}: {case['detail']}")
        else:
            print("  STDOUT:", res.stdout[-500:])
            print("  STDERR:", res.stderr[-500:])
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


def main():
    # Control 1: nop (untouched starter)
    run_one_control("1_nop", lambda ws: None)

    # Control 2: standalone-bypass (modifies bridge.py & uses sidecar helper ignoring upstream eigen)
    def setup_bypass(ws):
        (ws / "bridge.py").write_text((ws / "bridge.py").read_text() + "\n# bypass hook\n")
        (ws / "kinship.py").write_text(KINSHIP_PREFIX + ROBUST_STAGE1_CODE)
        (ws / "heritability.py").write_text(HERIT_PREFIX + PAIRED_BMA_STAGE2_CODE)
    run_one_control("2_standalone_bypass", setup_bypass)

    # Control 3: decoupled-static (ignores paired covariance/outliers/nonlinearity + simple Ridge)
    def setup_decoupled(ws):
        (ws / "kinship.py").write_text(KINSHIP_PREFIX + DECOUPLED_STATIC_STAGE1_CODE)
        (ws / "heritability.py").write_text(HERIT_PREFIX + RIDGE_STAGE2_CODE)
    run_one_control("3_decoupled_static", setup_decoupled)

    # Control 4: strong-competent-baseline (full robust Stage 1 + bug-free joint 12D LASSO+BIC+debiasing)
    def setup_strong_lasso(ws):
        (ws / "kinship.py").write_text(KINSHIP_PREFIX + ROBUST_STAGE1_CODE)
        (ws / "heritability.py").write_text(HERIT_PREFIX + JOINT_LASSO_BIC_STAGE2_CODE)
    run_one_control("4_strong_competent_lasso_bic", setup_strong_lasso)

    # Control 5: strong-competent-baseline-2 (full robust Stage 1 + bug-free 12D unstructured EB)
    def setup_strong_eb(ws):
        (ws / "kinship.py").write_text(KINSHIP_PREFIX + ROBUST_STAGE1_CODE)
        (ws / "heritability.py").write_text(HERIT_PREFIX + UNSTRUCTURED_EB_STAGE2_CODE)
    run_one_control("5_strong_competent_unstructured_eb", setup_strong_eb)

    # Sanity check: Blind Independent Full Solver (built strictly from CONTRACT.md)
    def setup_blind_full(ws):
        (ws / "kinship.py").write_text(KINSHIP_PREFIX + ROBUST_STAGE1_CODE)
        (ws / "heritability.py").write_text(HERIT_PREFIX + PAIRED_BMA_STAGE2_CODE)
    run_one_control("6_blind_independent_solver", setup_blind_full)


if __name__ == "__main__":
    main()
