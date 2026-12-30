#!/usr/bin/env python3
"""Generate and run 4 independent wrong controls against the frozen hidden verifier."""
import json
import pathlib
import subprocess
import sys
import time

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-248-neurips-muss-a-multi-scale-and-seq")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-248-neurips-muss-a-multi-scale-and-seq/b-controls")
CTRL_DIR.mkdir(parents=True, exist_ok=True)

ORIG_ENC = (TASK_DIR / "environment" / "encoder.py").read_bytes()
MARKER = b"    def reconstruct(self, batch):"
PREFIX = ORIG_ENC[: ORIG_ENC.index(MARKER)]

BODY_STANDALONE_BYPASS = '''    def reconstruct(self, batch):
        """Standalone bypass: ignores self/instrument forward pass, uses ATAC accessibility directly."""
        import numpy as np
        panel = batch["panel"]
        atac = batch["atac"].astype(np.float64)
        N, H, _, P = atac.shape
        K = panel["open"].shape[0]
        A = (0.045 + panel["open"].astype(np.float64)) * panel["yield"][None, :]
        A = A / A.sum(axis=-1, keepdims=True)
        amb = float(batch["ambient"])
        qa = (1.0 - amb) * A + amb * batch["blank_a"][None, :]
        ll = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa, 1e-12, None)))
        ll -= ll.max(axis=-1, keepdims=True)
        p = np.exp(ll)
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        pose = np.zeros((N, 3), dtype=np.int64)
        return (p, e, pose)
'''

BODY_DECOUPLED_NAIVE = '''    def reconstruct(self, batch):
        """Decoupled naive solver: calls profiles(), ignores ambient/gains/spatial coupling/cell-size."""
        import numpy as np
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        N, H, _, _ = atac.shape
        K = A.shape[0]

        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(A, 1e-12, None)))
        pa = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))

        # Build pose coordinate tables for H
        tr_tab = np.zeros((72, H, H), dtype=np.int64)
        tc_tab = np.zeros((72, H, H), dtype=np.int64)
        nr, nc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = nr
            c1 = (H - 1 - nc) if turn >= 4 else nc
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            tr_tab[j] = r2 + (dy - 1)
            tc_tab[j] = c2 + (dx - 1)

        pose = np.zeros((N, 3), dtype=np.int64)
        ll_tot = ll_a.copy()
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            ll_m = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(Rm, 1e-12, None)))
            pm = np.exp(ll_m - logsumexp(ll_m, axis=-1, keepdims=True))
            scores = np.zeros((N, 72), dtype=np.float64)
            for j in range(72):
                ar, ac = tr_tab[j], tc_tab[j]
                valid = (ar >= 0) & (ar < H) & (ac >= 0) & (ac < H)
                vr, vc = np.where(valid)
                tar, tac = ar[valid], ac[valid]
                dot = np.einsum("nvk,nvk->nv", pa[:, tar, tac, :], pm[:, vr, vc, :])
                scores[:, j] = np.log(np.clip(dot, 1e-30, None)).sum(axis=-1)
            best_j = scores.argmax(axis=1)
            pose[:, m] = best_j
            for n in range(N):
                j = best_j[n]
                ar, ac = tr_tab[j], tc_tab[j]
                valid = (ar >= 0) & (ar < H) & (ac >= 0) & (ac < H)
                ll_tot[n, ar[valid], ac[valid]] += ll_m[n, valid]

        p = np.exp(ll_tot - logsumexp(ll_tot, axis=-1, keepdims=True))
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return (p, e, pose)
'''

BODY_STRONG_COMPETENT = '''    def reconstruct(self, batch):
        """Strong competent baseline: ambient-aware, 2-pass iterative 8x8 pose registration,
        empirical state prior, damped isotropic Potts BP, independent-marginal edge probabilities.
        Omits feature-efficiency estimation, cell-size coupling, anisotropic BP, and pairwise edge marginals."""
        import numpy as np
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        amb = float(batch["ambient"])
        blank_a = batch["blank_a"]
        blank_r = batch["blank_r"]
        N, H, _, _ = atac.shape
        K = A.shape[0]
        S = H + 2

        q_a = (1.0 - amb) * A + amb * blank_a[None, :]
        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(q_a, 1e-12, None)))
        ll_r = np.zeros((N, 3, H, H, K), dtype=np.float64)
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            qr = (1.0 - amb) * Rm + amb * blank_r[m][None, :]
            ll_r[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr, 1e-12, None)))

        # Pose lookup tables in 0..S-1 tissue coordinates
        tr_tab = np.zeros((72, H, H), dtype=np.int64)
        tc_tab = np.zeros((72, H, H), dtype=np.int64)
        nr, nc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = nr
            c1 = (H - 1 - nc) if turn >= 4 else nc
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            tr_tab[j] = r2 + (dy - 1) + 1
            tc_tab[j] = c2 + (dx - 1) + 1
        flat_idx = tr_tab.reshape(72, H * H) * S + tc_tab.reshape(72, H * H)

        def score_poses(p_other, lr_prob):
            po_flat = p_other.reshape(N, S * S, K)
            lr_flat = lr_prob.reshape(N, H * H, K)
            sc = np.empty((N, 72), dtype=np.float64)
            for j0 in range(0, 72, 18):
                idx = flat_idx[j0 : j0 + 18]
                dot = np.einsum("njik,nik->nji", po_flat[:, idx, :], lr_flat)
                sc[:, j0 : j0 + 18] = np.log(np.clip(dot, 1e-30, None)).sum(axis=-1)
            return sc

        def run_bp(ll_s, log_pi, beta=1.4, n_iter=8):
            phi = ll_s + log_pi[None, None, None, :]
            m_u = np.zeros_like(phi)
            m_d = np.zeros_like(phi)
            m_l = np.zeros_like(phi)
            m_r = np.zeros_like(phi)
            ebm1 = np.expm1(beta)

            def pmsg(cav):
                mx = logsumexp(cav, axis=-1, keepdims=True)
                out = mx + np.log1p(ebm1 * np.exp(cav - mx))
                return out - logsumexp(out, axis=-1, keepdims=True)

            for _ in range(n_iter):
                m_u[:, 1:, :] = 0.4 * m_u[:, 1:, :] + 0.6 * pmsg(phi[:, :-1, :] + m_u[:, :-1, :] + m_l[:, :-1, :] + m_r[:, :-1, :])
                m_d[:, :-1, :] = 0.4 * m_d[:, :-1, :] + 0.6 * pmsg(phi[:, 1:, :] + m_d[:, 1:, :] + m_l[:, 1:, :] + m_r[:, 1:, :])
                m_l[:, :, 1:] = 0.4 * m_l[:, :, 1:] + 0.6 * pmsg(phi[:, :, :-1] + m_u[:, :, :-1] + m_d[:, :, :-1] + m_l[:, :, :-1])
                m_r[:, :, :-1] = 0.4 * m_r[:, :, :-1] + 0.6 * pmsg(phi[:, :, 1:] + m_u[:, :, 1:] + m_d[:, :, 1:] + m_r[:, :, 1:])

            bel = phi + m_u + m_d + m_l + m_r
            bel -= logsumexp(bel, axis=-1, keepdims=True)
            p_s = np.exp(bel)
            p_s /= p_s.sum(axis=-1, keepdims=True)
            return p_s

        p_a_8 = np.full((N, S, S, K), 1.0 / K, dtype=np.float64)
        p_a_8[:, 1 : H + 1, 1 : H + 1] = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))

        pose = np.zeros((N, 3), dtype=np.int64)
        for m in range(3):
            lr_p = np.exp(ll_r[:, m] - logsumexp(ll_r[:, m], axis=-1, keepdims=True))
            pose[:, m] = score_poses(p_a_8, lr_p).argmax(axis=1)

        n_idx = np.arange(N)[:, None, None]
        log_pi = np.full(K, -np.log(K), dtype=np.float64)
        for _ in range(2):
            ll_8 = np.zeros((N, S, S, K), dtype=np.float64)
            ll_8[:, 1 : H + 1, 1 : H + 1] = ll_a
            for m in range(3):
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), ll_r[:, m])
            for m in range(3):
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), -ll_r[:, m])
                p_other = run_bp(ll_8, log_pi, beta=1.4, n_iter=6)
                lr_p = np.exp(ll_r[:, m] - logsumexp(ll_r[:, m], axis=-1, keepdims=True))
                pose[:, m] = score_poses(p_other, lr_p).argmax(axis=1)
                np.add.at(ll_8, (n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]), ll_r[:, m])
            p8 = run_bp(ll_8, log_pi, beta=1.4, n_iter=10)
            pi_est = np.clip(p8[:, 1 : H + 1, 1 : H + 1].mean(axis=(0, 1, 2)), 2e-3, None)
            pi_est /= pi_est.sum()
            log_pi = np.log(pi_est)

        p = p8[:, 1 : H + 1, 1 : H + 1].copy()
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return (p, e, pose)
'''

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_standalone_bypass", BODY_STANDALONE_BYPASS),
    ("ctrl3_decoupled_naive", BODY_DECOUPLED_NAIVE),
    ("ctrl4_strong_competent_baseline", BODY_STRONG_COMPETENT),
]


def run_one(name, body):
    out_dir = CTRL_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    enc_mount = []
    if body is not None:
        enc_path = out_dir / "encoder.py"
        enc_path.write_bytes(PREFIX + body.encode("utf-8"))
        enc_mount = ["-v", f"{enc_path}:/workspace/encoder.py:ro"]

    log_dir = out_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        "docker", "run", "--rm", "--cpus=2",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        *enc_mount,
        "bmebench-b-bme-248-neurips-muss-a-multi-scale-and-seq:verify",
        "bash", "/tests/test.sh",
    ]
    t0 = time.time()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    dt = time.time() - t0
    reward = float((log_dir / "reward.txt").read_text().strip())
    res = json.loads((log_dir / "results.json").read_text())
    fams = res.get("families", {})
    failed_fams = [k for k, v in fams.items() if not v.get("pass", False)]
    summary = res.get("summary", {})
    print(f"\n[{name}] rc={proc.returncode} time={dt:.1f}s reward={reward} counts={res['counts']}", flush=True)
    print(f"  failed_families ({len(failed_fams)}/{len(fams)}): {failed_fams}", flush=True)
    if summary.get("pooled"):
        print(f"  pooled    : { {k: round(v, 4) for k, v in summary['pooled'].items()} }", flush=True)
        print(f"  max_regime: { {k: round(v, 4) for k, v in summary['max_regime'].items()} }", flush=True)
    return {"name": name, "reward": reward, "elapsed_sec": round(dt, 2), "counts": res["counts"], "failed_families": failed_fams, "summary": summary}


if __name__ == "__main__":
    results = []
    for name, body in CONTROLS:
        results.append(run_one(name, body))
    (CTRL_DIR / "controls_summary.json").write_text(json.dumps(results, indent=2) + "\n")
    all_failed = all(r["reward"] == 0.0 for r in results)
    print(f"\nALL 4 WRONG CONTROLS SCORED 0.0: {all_failed}")
    sys.exit(0 if all_failed else 1)
