#!/usr/bin/env python3
"""Independent Role B wrong-control runner (v2) inside Docker with strict CPU/thread hygiene."""

import json
import os
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-249-naturecommun-airqtl-dissects-cell")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-249-naturecommun-airqtl-dissects-cell")
OUT_DIR = AUTH_DIR / "b-controls-v2"
IMAGE_TAG = "bmebench-b-bme-249-naturecommun-airqtl-dissects-cell:verify"

ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
KINSHIP_HEADER = (ENV_DIR / "kinship.py").read_text().split("# --- extension ---\n")[0] + "# --- extension ---\n"
HERIT_HEADER = (ENV_DIR / "heritability.py").read_text().split("# --- extension ---\n")[0] + "# --- extension ---\n"


# --- Control 3: Decoupled / Static / Naive ---
DECOUPLED_KINSHIP = KINSHIP_HEADER + '''
import numpy as np

def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    z = np.empty((m, h), dtype=np.float64)
    off = 0
    for idx in range(h):
        cnt = int(counts[idx])
        z[:, idx] = y[:, off:off + cnt].mean(axis=1, dtype=np.float64)
        off += cnt
    z = np.clip(z, -100.0, 100.0)
    c = np.zeros((h, 20), dtype=np.float64)
    k = np.eye(h, dtype=np.float64)
    return z, c, k
'''

DECOUPLED_HERIT = HERIT_HEADER + '''
import numpy as np

def infer(gram, cross, energy, df):
    m, q = cross.shape
    p = q // 2
    eye = np.eye(q, dtype=np.float64)[None, :, :]
    sol = np.linalg.solve(gram + 2.0 * eye, cross[:, :, None])[:, :, 0]
    out = np.stack([sol[:, :p], sol[:, p:]], axis=1)
    return np.clip(out, -1.5, 1.5).astype(np.float64)
'''


# --- Control 4: Strong Competent Baseline A (Full Stage-1 + Per-State Independent Sparse Fine-Mapping) ---
STRONG_A_KINSHIP = KINSHIP_HEADER + '''
import numpy as np
from scipy.optimize import linear_sum_assignment

def _robust_group_means(y, counts, quality):
    m, n = y.shape
    h = len(counts)
    d = h // 2
    z = np.empty((m, h), dtype=np.float64)
    q_adj = y.astype(np.float64, copy=True)
    offsets = np.concatenate([[0], np.cumsum(counts)])
    for s in range(2):
        c0, c1 = int(offsets[s * d]), int(offsets[(s + 1) * d])
        qs = quality[c0:c1]
        ys = q_adj[:, c0:c1]
        med_s = np.empty((m, d), dtype=np.float64)
        grp_id = np.empty(c1 - c0, dtype=np.int64)
        pos = 0
        for r in range(d):
            cnt = int(counts[s * d + r])
            med_s[:, r] = np.median(ys[:, pos:pos + cnt], axis=1)
            grp_id[pos:pos + cnt] = r
            pos += cnt
        res = ys - med_s[:, grp_id]
        qc = np.clip(qs, -3.5, 3.5)
        B = np.vstack([qc, qc**2, qc**3, np.tanh(0.8 * qc)])
        Bm = np.zeros((4, d), dtype=np.float64)
        for r in range(d):
            mask = grp_id == r
            Bm[:, r] = B[:, mask].mean(axis=1)
        Bc = B - Bm[:, grp_id]
        res_clip = np.clip(res, -2.5, 2.5)
        G = Bc @ Bc.T + 1e-3 * np.eye(4)
        coef = (res_clip @ Bc.T) @ np.linalg.inv(G)
        ys -= coef @ B
        pos = 0
        for r in range(d):
            cnt = int(counts[s * d + r])
            blk = ys[:, pos:pos + cnt]
            loc = np.median(blk, axis=1)
            for _ in range(2):
                diff = blk - loc[:, None]
                mad = np.median(np.abs(diff), axis=1) * 1.4826 + 0.35
                w = np.minimum(1.0, (1.5 * mad[:, None]) / (np.abs(diff) + 1e-9))
                loc = (w * blk).sum(axis=1) / (w.sum(axis=1) + 1e-12)
            z[:, s * d + r] = loc
            pos += cnt
    return z

def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    z_raw = _robust_group_means(y, counts, quality)

    if m < 128:
        z = z_raw
    else:
        z0 = z_raw[:, :d]
        z1 = z_raw[:, d:]
        z0c = z0 - z0.mean(axis=1, keepdims=True)
        z1c = z1 - z1.mean(axis=1, keepdims=True)
        u0, s0, vt0 = np.linalg.svd(z0c, full_matrices=False)
        u1, s1, vt1 = np.linalg.svd(z1c, full_matrices=False)
        k_pc = min(12, d // 4)
        r0 = z0c - (u0[:, :k_pc] * s0[:k_pc]) @ vt0[:k_pc, :]
        r1 = z1c - (u1[:, :k_pc] * s1[:k_pc]) @ vt1[:k_pc, :]

        r0n = r0 / (r0.std(axis=1, keepdims=True) + 1e-6)
        r1n = r1 / (r1.std(axis=1, keepdims=True) + 1e-6)

        S_cross = (r0n.T @ r1n) / m
        _, pair_1_for_0 = linear_sum_assignment(-S_cross)
        inv_pair = np.argsort(pair_1_for_0)

        g = dosage.astype(np.float64)
        gc = g - g.mean(axis=2, keepdims=True)
        gs = gc / (gc.std(axis=2, keepdims=True) + 1e-6)

        def cis_r2(res_mat):
            corr = np.einsum("md,mpd->mp", res_mat, gs) / d
            return float(np.sum(corr**2))

        if cis_r2(r0n) >= cis_r2(r1n):
            perm0 = np.arange(d, dtype=np.int64)
            perm1 = pair_1_for_0.copy()
        else:
            perm1 = np.arange(d, dtype=np.int64)
            perm0 = inv_pair.copy()

        eye_p = np.eye(p, dtype=np.float64)[None, :, :]
        gg = np.einsum("mpd,mqd->mpq", gs, gs) + 12.0 * eye_p
        gg_inv = np.linalg.inv(gg)
        for _it in range(4):
            y0_cur = r0n[:, perm0]
            y1_cur = r1n[:, perm1]
            b0 = np.einsum("mpq,mq->mp", gg_inv, np.einsum("mpd,md->mp", gs, y0_cur))
            b1 = np.einsum("mpq,mq->mp", gg_inv, np.einsum("mpd,md->mp", gs, y1_cur))
            pred0 = np.einsum("mp,mpd->md", b0, gs)
            pred1 = np.einsum("mp,mpd->md", b1, gs)
            w0 = np.maximum(0.0, (pred0 * y0_cur).sum(axis=1) - 0.15 * d)
            w1 = np.maximum(0.0, (pred1 * y1_cur).sum(axis=1) - 0.15 * d)
            score_pair = (r0n * w0[:, None]).T @ pred0 + (r1n[:, pair_1_for_0] * w1[:, None]).T @ pred1
            _, assign_d = linear_sum_assignment(-score_pair)
            inv_a = np.argsort(assign_d)
            perm0 = inv_a
            perm1 = pair_1_for_0[inv_a]

        z = np.hstack([z0[:, perm0], z1[:, perm1]])

    zc = z - z.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    k_cov = min(14, h - 4, vt.shape[0])
    c = np.zeros((h, 20), dtype=np.float64)
    c[:, :k_cov] = vt[:k_cov, :].T * np.sqrt(h)

    res_z = zc - (zc @ c[:, :k_cov]) @ c[:, :k_cov].T / h
    v0 = np.var(res_z[:, :d], axis=0).mean()
    v1 = np.var(res_z[:, d:], axis=0).mean()
    cov01 = np.mean(res_z[:, :d] * res_z[:, d:])
    sig_c2 = max(0.15, float(np.median(np.var(y.astype(np.float64), axis=1)) * 0.25))
    su2 = max(0.05, cov01 / sig_c2)
    sv2 = max(0.02, (0.5 * (v0 + v1) - cov01) / sig_c2)
    k = np.zeros((h, h), dtype=np.float64)
    for dd in range(d):
        k[dd, dd] = su2 + sv2
        k[d + dd, d + dd] = su2 + sv2
        k[dd, d + dd] = su2
        k[d + dd, dd] = su2
    ev, evec = np.linalg.eigh(k)
    ev = np.clip(ev, 1e-4, 40.0)
    k = (evec * ev) @ evec.T
    k = 0.5 * (k + k.T)
    return np.clip(z, -100.0, 100.0), np.clip(c, -100.0, 100.0), k
'''

STRONG_A_HERIT = HERIT_HEADER + '''
import numpy as np

def _fit_state_bma(G, c, e, df, tau2=0.14, pi1=0.05):
    m, p, _ = G.shape
    df_f = max(float(df), 10.0)
    lam = 1.0 / tau2
    e_safe = np.maximum(e, 1e-12)

    n_mod = 1 + p + (p * (p - 1)) // 2
    log_ml = np.full((m, n_mod), -1e30, dtype=np.float64)
    betas = np.zeros((m, n_mod, p), dtype=np.float64)

    log_ml[:, 0] = -0.5 * df_f * np.log(e_safe)

    lp1 = np.log(pi1 / (1.0 - pi1))
    idx = 1
    for j in range(p):
        gjj = G[:, j, j]
        cj = c[:, j]
        a = gjj + lam
        bhat = cj / a
        rss = np.maximum(e_safe - cj * bhat, 1e-12 * e_safe)
        log_ml[:, idx] = lp1 + 0.5 * (np.log(lam) - np.log(a)) - 0.5 * df_f * np.log(rss)
        betas[:, idx, j] = bhat
        idx += 1

    lp2 = 2.0 * lp1 - np.log(2.0)
    for j1 in range(p):
        for j2 in range(j1 + 1, p):
            a11 = G[:, j1, j1] + lam
            a22 = G[:, j2, j2] + lam
            a12 = G[:, j1, j2]
            det = np.maximum(a11 * a22 - a12 * a12, 1e-12)
            c1 = c[:, j1]
            c2 = c[:, j2]
            b1 = (a22 * c1 - a12 * c2) / det
            b2 = (-a12 * c1 + a11 * c2) / det
            rss = np.maximum(e_safe - (c1 * b1 + c2 * b2), 1e-12 * e_safe)
            log_ml[:, idx] = lp2 + 0.5 * (2.0 * np.log(lam) - np.log(det)) - 0.5 * df_f * np.log(rss)
            betas[:, idx, j1] = b1
            betas[:, idx, j2] = b2
            idx += 1

    mx = log_ml.max(axis=1, keepdims=True)
    w = np.exp(log_ml - mx)
    w /= w.sum(axis=1, keepdims=True)
    return np.einsum("mn,mnp->mp", w, betas)

def infer(gram, cross, energy, df):
    m, q = cross.shape
    p = q // 2
    df_half = max(float(df) * 0.5, 10.0)
    b0 = _fit_state_bma(gram[:, :p, :p], cross[:, :p], energy * 0.5, df_half)
    b1 = _fit_state_bma(gram[:, p:, p:], cross[:, p:], energy * 0.5, df_half)
    out = np.stack([b0, b1], axis=1)
    return np.clip(out, -1.5, 1.5).astype(np.float64)
'''


# --- Control 5: Strong Competent Baseline B (Independent per-state alignment + simple median + homoscedastic k, WITH full bivariate Stage-2 BMA) ---
STRONG_B_KINSHIP = KINSHIP_HEADER + '''
import numpy as np
from scipy.optimize import linear_sum_assignment

def prepare(y, dosage, counts, quality):
    m, p, d = dosage.shape
    h = 2 * d
    z_raw = np.empty((m, h), dtype=np.float64)
    off = 0
    for idx in range(h):
        cnt = int(counts[idx])
        z_raw[:, idx] = np.median(y[:, off:off + cnt], axis=1)
        off += cnt

    if m < 128:
        z = z_raw
    else:
        g = dosage.astype(np.float64)
        gc = g - g.mean(axis=2, keepdims=True)
        gs = gc / (gc.std(axis=2, keepdims=True) + 1e-6)
        eye_p = np.eye(p, dtype=np.float64)[None, :, :]
        gg_inv = np.linalg.inv(np.einsum("mpd,mqd->mpq", gs, gs) + 15.0 * eye_p)

        aligned_states = []
        for s in range(2):
            zs = z_raw[:, s * d:(s + 1) * d]
            zsc = zs - zs.mean(axis=1, keepdims=True)
            u, sv, vt = np.linalg.svd(zsc, full_matrices=False)
            k_pc = min(10, d // 4)
            rs = zsc - (u[:, :k_pc] * sv[:k_pc]) @ vt[:k_pc, :]
            rsn = rs / (rs.std(axis=1, keepdims=True) + 1e-6)
            perm = np.arange(d, dtype=np.int64)
            for _it in range(4):
                yc = rsn[:, perm]
                b = np.einsum("mpq,mq->mp", gg_inv, np.einsum("mpd,md->mp", gs, yc))
                pred = np.einsum("mp,mpd->md", b, gs)
                w = np.maximum(0.0, (pred * yc).sum(axis=1) - 0.12 * d)
                score = (rsn * w[:, None]).T @ pred
                _, assign = linear_sum_assignment(-score)
                perm = np.argsort(assign)
            aligned_states.append(zs[:, perm])
        z = np.hstack(aligned_states)

    zc = z - z.mean(axis=1, keepdims=True)
    _, _, vt = np.linalg.svd(zc, full_matrices=False)
    k_cov = min(12, h - 4, vt.shape[0])
    c = np.zeros((h, 20), dtype=np.float64)
    c[:, :k_cov] = vt[:k_cov, :].T * np.sqrt(h)
    k = np.eye(h, dtype=np.float64) * 0.5
    return np.clip(z, -100.0, 100.0), np.clip(c, -100.0, 100.0), k
'''

STRONG_B_HERIT = HERIT_HEADER + '''
import numpy as np

_PATTERNS = np.array([[1.0, 1.0], [1.0, 0.0], [0.0, 1.0], [1.0, -1.0]], dtype=np.float64)
_PAT_LOGP = np.log(np.array([0.43, 0.215, 0.215, 0.14], dtype=np.float64))

def infer(gram, cross, energy, df):
    m, q = cross.shape
    p = q // 2
    df_f = max(float(df), 12.0)
    e_safe = np.maximum(energy, 1e-12)
    tau2 = 0.14
    lam = 1.0 / tau2

    V = np.zeros((4 * p, q), dtype=np.float64)
    pat_lp = np.zeros(4 * p, dtype=np.float64)
    for j in range(p):
        for t in range(4):
            V[j * 4 + t, j] = _PATTERNS[t, 0]
            V[j * 4 + t, p + j] = _PATTERNS[t, 1]
            pat_lp[j * 4 + t] = _PAT_LOGP[t]

    PG = np.einsum("aq,mqr,br->mab", V, gram, V)
    Pc = np.einsum("aq,mq->ma", V, cross)

    n1 = 4 * p
    pairs = []
    for j1 in range(p):
        for j2 in range(j1 + 1, p):
            for t1 in range(4):
                for t2 in range(4):
                    pairs.append((j1 * 4 + t1, j2 * 4 + t2))
    n2 = len(pairs)
    n_mod = 1 + n1 + n2

    log_ml = np.empty((m, n_mod), dtype=np.float64)
    log_ml[:, 0] = np.log(0.60) - 0.5 * df_f * np.log(e_safe)

    lp1_base = np.log(0.30 / p)
    diag_PG = np.diagonal(PG, axis1=1, axis2=2)
    a1 = diag_PG + lam
    th1 = Pc / a1
    rss1 = np.maximum(e_safe[:, None] - Pc * th1, 1e-12 * e_safe[:, None])
    log_ml[:, 1:1 + n1] = (
        lp1_base + pat_lp[None, :] + 0.5 * (np.log(lam) - np.log(a1)) - 0.5 * df_f * np.log(rss1)
    )

    idx_a = np.array([pr[0] for pr in pairs], dtype=np.int64)
    idx_b = np.array([pr[1] for pr in pairs], dtype=np.int64)
    lp2_base = np.log(0.10 / (p * (p - 1) // 2))
    a11 = PG[:, idx_a, idx_a] + lam
    a22 = PG[:, idx_b, idx_b] + lam
    a12 = PG[:, idx_a, idx_b]
    det = np.maximum(a11 * a22 - a12 * a12, 1e-12)
    c1 = Pc[:, idx_a]
    c2 = Pc[:, idx_b]
    th2_a = (a22 * c1 - a12 * c2) / det
    th2_b = (-a12 * c1 + a11 * c2) / det
    rss2 = np.maximum(e_safe[:, None] - (c1 * th2_a + c2 * th2_b), 1e-12 * e_safe[:, None])
    log_ml[:, 1 + n1:] = (
        lp2_base
        + (pat_lp[idx_a] + pat_lp[idx_b])[None, :]
        + 0.5 * (2.0 * np.log(lam) - np.log(det))
        - 0.5 * df_f * np.log(rss2)
    )

    mx = log_ml.max(axis=1, keepdims=True)
    w = np.exp(log_ml - mx)
    w /= w.sum(axis=1, keepdims=True)

    w1 = w[:, 1:1 + n1]
    w2 = w[:, 1 + n1:]
    theta_post = w1 * th1
    for k_idx, (ia, ib) in enumerate(pairs):
        theta_post[:, ia] += w2[:, k_idx] * th2_a[:, k_idx]
        theta_post[:, ib] += w2[:, k_idx] * th2_b[:, k_idx]

    beta_flat = theta_post @ V
    out = np.stack([beta_flat[:, :p], beta_flat[:, p:]], axis=1)
    return np.clip(out, -1.5, 1.5).astype(np.float64)
'''


def build_image():
    cmd = ["docker", "build", "-t", IMAGE_TAG, str(ENV_DIR)]
    subprocess.run(cmd, check=True)


def run_control(name: str, files: dict[str, str | None]):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    work_tmp = Path(tempfile.mkdtemp(prefix=f"ctrl_{name}_"))
    log_tmp = Path(tempfile.mkdtemp(prefix=f"log_{name}_"))
    tests_tmp = Path(tempfile.mkdtemp(prefix=f"tests_{name}_"))
    try:
        for fn in ["bridge.py", "kinship.py", "heritability.py", "smoke.py", "CONTRACT.md"]:
            shutil.copyfile(ENV_DIR / fn, work_tmp / fn)
        for fn, content in files.items():
            if content is None:
                continue
            (work_tmp / fn).write_text(content)

        shutil.copyfile(TESTS_DIR / "test.sh", tests_tmp / "test.sh")
        shutil.copyfile(TESTS_DIR / "verify.py", tests_tmp / "verify.py")
        os.chmod(tests_tmp / "test.sh", 0o755)

        cmd = [
            "docker", "run", "--rm",
            "--cpus=2",
            "--memory=4096m",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{work_tmp}:/workspace",
            "-v", f"{tests_tmp}:/tests",
            "-v", f"{log_tmp}:/logs/verifier",
            IMAGE_TAG,
            "bash", "/tests/test.sh",
        ]
        subprocess.run(cmd, check=True)
        reward = (log_tmp / "reward.txt").read_text().strip()
        results = json.loads((log_tmp / "results.json").read_text())
        (OUT_DIR / f"{name}.json").write_text(json.dumps(results, indent=2) + "\n")
        return reward, results
    finally:
        shutil.rmtree(tests_tmp, ignore_errors=True)
        shutil.rmtree(work_tmp, ignore_errors=True)
        shutil.rmtree(log_tmp, ignore_errors=True)


def main():
    build_image()
    r0_dir = AUTH_DIR / "b-controls" / "r0_winner_extracted"
    controls = [
        ("1_nop", {}),
        ("2_standalone_bypass", {
            "bridge.py": (ENV_DIR / "bridge.py").read_text() + "\n# tampered\n",
            "kinship.py": DECOUPLED_KINSHIP,
            "heritability.py": DECOUPLED_HERIT,
        }),
        ("3_decoupled_static", {
            "kinship.py": DECOUPLED_KINSHIP,
            "heritability.py": DECOUPLED_HERIT,
        }),
        ("4_strong_competent_per_state_bma", {
            "kinship.py": STRONG_A_KINSHIP,
            "heritability.py": STRONG_A_HERIT,
        }),
        ("5_strong_competent_indep_align_biv_bma", {
            "kinship.py": STRONG_B_KINSHIP,
            "heritability.py": STRONG_B_HERIT,
        }),
        ("6_r0_sol62m_winner", {
            "kinship.py": (r0_dir / "kinship.py").read_text(),
            "heritability.py": (r0_dir / "heritability.py").read_text(),
        }),
        ("7_strong_competent_joint_align_homosced_k_biv_bma", {
            "kinship.py": STRONG_A_KINSHIP,
            "heritability.py": STRONG_B_HERIT,
        }),
    ]

    summary = {}
    for name, files in controls:
        print(f"Running control {name}...", flush=True)
        reward, res = run_control(name, files)
        fams_failed = [f for f, v in res["families"].items() if v["fail"] > 0]
        summary[name] = {
            "reward": float(reward),
            "counts": res["counts"],
            "failed_families": fams_failed,
            "pool": res.get("metrics", {}).get("pool", {}),
            "worst": res.get("metrics", {}).get("worst", {}),
            "resources": res.get("resources", {}),
        }
        print(
            f"  -> reward={reward}, pass={res['counts']['pass']}/{res['counts']['total']}, "
            f"failed_families={len(fams_failed)}, wall={res.get('resources',{}).get('wall_sec')}s",
            flush=True,
        )
        if summary[name]["pool"]:
            print("     pool:", {k: round(v, 5) for k, v in summary[name]["pool"].items()}, flush=True)
            print("     worst:", {k: round(v, 5) for k, v in summary[name]["worst"].items()}, flush=True)

    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("DONE. Summary written to", OUT_DIR / "summary.json")


if __name__ == "__main__":
    main()
