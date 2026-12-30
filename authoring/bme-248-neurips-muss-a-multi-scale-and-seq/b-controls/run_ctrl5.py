#!/usr/bin/env python3
"""Stress-test an even stronger competent baseline (Control 5: adds batch-level gain MM + 2-pass iterative pose + adaptive prior + isotropic BP) against the frozen verifier."""
import json
import pathlib
import subprocess
import time

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-248-neurips-muss-a-multi-scale-and-seq")
CTRL_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-248-neurips-muss-a-multi-scale-and-seq/b-controls")
ORIG_ENC = (TASK_DIR / "environment" / "encoder.py").read_bytes()
PREFIX = ORIG_ENC[: ORIG_ENC.index(b"    def reconstruct(self, batch):")]

BODY_CTRL5 = '''    def reconstruct(self, batch):
        """Control 5 (extra-strong competent baseline): ambient-aware + batch-level gain MM +
        2-pass iterative 8x8 pose registration + empirical prior + isotropic Potts BP +
        independent-marginal edge probabilities. Omits per-field gains, cell-size coupling,
        anisotropic coupling, and exact pairwise edge marginals."""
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
        q_r = []
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            q_r.append((1.0 - amb) * Rm + amb * blank_r[m][None, :])

        raw_ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(q_a, 1e-12, None)))
        tot_a = atac.sum(axis=-1)
        raw_ll_r = np.zeros((N, 3, H, H, K), dtype=np.float64)
        tot_r = rna.sum(axis=-1)
        for m in range(3):
            raw_ll_r[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(q_r[m], 1e-12, None)))

        def batch_logZ(counts, tots, q, p_site, n_mm=4):
            Xb = counts.sum(axis=(0, 1, 2))
            Wb = np.einsum("nhw,nhwk->k", tots, p_site)
            gb = np.ones(q.shape[1], dtype=np.float64)
            for _ in range(n_mm):
                Zb = q @ gb
                denom = (Wb / np.clip(Zb, 1e-12, None)) @ q
                gb = (Xb + 2.0) / (denom + 2.0)
                gb /= np.exp(np.mean(np.log(np.clip(gb, 1e-6, None))))
            return np.log(np.clip(q @ gb, 1e-12, None))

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

        p_u = np.full((N, H, H, K), 1.0 / K, dtype=np.float64)
        lZa = batch_logZ(atac, tot_a, q_a, p_u)
        ll_a = raw_ll_a - tot_a[..., None] * lZa[None, None, None, :]
        ll_r = np.empty_like(raw_ll_r)
        for m in range(3):
            lZr = batch_logZ(rna[:, m], tot_r[:, m], q_r[m], p_u)
            ll_r[:, m] = raw_ll_r[:, m] - tot_r[:, m, :, :, None] * lZr[None, None, None, :]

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
            lZa = batch_logZ(atac, tot_a, q_a, p8[:, 1 : H + 1, 1 : H + 1])
            ll_a = raw_ll_a - tot_a[..., None] * lZa[None, None, None, :]
            for m in range(3):
                lZr = batch_logZ(rna[:, m], tot_r[:, m], q_r[m], p8[n_idx, tr_tab[pose[:, m]], tc_tab[pose[:, m]]])
                ll_r[:, m] = raw_ll_r[:, m] - tot_r[:, m, :, :, None] * lZr[None, None, None, :]

        p = p8[:, 1 : H + 1, 1 : H + 1].copy()
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1, :] * p[:, 1:, :], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return (p, e, pose)
'''

out_dir = CTRL_DIR / "ctrl5_batchgain_iter_baseline"
out_dir.mkdir(parents=True, exist_ok=True)
enc_path = out_dir / "encoder.py"
enc_path.write_bytes(PREFIX + BODY_CTRL5.encode("utf-8"))
log_dir = out_dir / "logs"
log_dir.mkdir(parents=True, exist_ok=True)

t0 = time.time()
cmd = [
    "docker", "run", "--rm", "--cpus=2",
    "-e", "OPENBLAS_NUM_THREADS=2", "-e", "OMP_NUM_THREADS=2", "-e", "MKL_NUM_THREADS=2", "-e", "TORCH_NUM_THREADS=2",
    "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
    "-v", f"{log_dir}:/logs/verifier",
    "-v", f"{enc_path}:/workspace/encoder.py:ro",
    "bmebench-b-bme-248-neurips-muss-a-multi-scale-and-seq:verify",
    "bash", "/tests/test.sh",
]
proc = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
dt = time.time() - t0
reward = float((log_dir / "reward.txt").read_text().strip())
res = json.loads((log_dir / "results.json").read_text())
fams = res.get("families", {})
failed_fams = [k for k, v in fams.items() if not v.get("pass", False)]
summary = res.get("summary", {})
print(f"[ctrl5_batchgain_iter_baseline] rc={proc.returncode} time={dt:.1f}s reward={reward} counts={res['counts']}")
print(f"  failed_families ({len(failed_fams)}/{len(fams)}): {failed_fams}")
print(f"  pooled    : { {k: round(v, 4) for k, v in summary.get('pooled', {}).items()} }")
print(f"  max_regime: { {k: round(v, 4) for k, v in summary.get('max_regime', {}).items()} }")
