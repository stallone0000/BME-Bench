#!/usr/bin/env python3
"""Run Role B independent Round-1 wrong controls against the blind hidden verifier."""

from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident")
CTRL_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/b-controls")
IMAGE = "bmebench-b-bme-244-neurips-sctrilemma-balancing-ident:verify"

ORIG_VAE = (TASK_DIR / "environment/panel/vae.py").read_text()
SIG = "    def intervene(self, counts, block, standard, empty, axis, track, tracer,\n                  reference, programs):\n"
VAE_PREFIX = ORIG_VAE[: ORIG_VAE.index(SIG) + len(SIG)]

BODY_RAW_BYPASS = '''        """Bypass PanelVAE and controls: return smoothed empirical counts and zero H."""
        import numpy as np
        x = counts.astype(np.float64) + 0.5
        p = x / x.sum(axis=1, keepdims=True)
        h = np.zeros((counts.shape[0], 4, 24), dtype=np.float32)
        return p.astype(np.float64), h
'''

BODY_DECOUPLED_NAIVE = '''        """Decoupled linear standard/axis/ambient deconvolution, H=0, ignoring unrecorded processing."""
        import numpy as np
        N, G = counts.shape
        B = standard.shape[0]
        ref = reference.astype(np.float64)
        std_pre = ref.mean(axis=0)
        std_p = (standard.astype(np.float64) + 0.5)
        std_p /= std_p.sum(axis=1, keepdims=True)
        beta = np.log(std_p) - np.log(std_pre)[None, :]
        beta -= beta.mean(axis=1, keepdims=True)

        amb = empty.astype(np.float64) + 0.5
        amb /= amb.sum(axis=1, keepdims=True)

        obs = counts.astype(np.float64) + 0.5
        obs /= obs.sum(axis=1, keepdims=True)
        log_corr = np.log(obs) - beta[block] - track[:, None] * axis[None, :]
        log_corr -= log_corr.max(axis=1, keepdims=True)
        mix_hat = np.exp(log_corr)
        mix_hat /= mix_hat.sum(axis=1, keepdims=True)

        a = np.clip(tracer, 0.0, 0.65)[:, None]
        y_hat = np.maximum(mix_hat - a * amb[block], 1e-4) / np.maximum(1.0 - a, 0.1)
        y_hat /= y_hat.sum(axis=1, keepdims=True)
        h = np.zeros((N, 4, 24), dtype=np.float32)
        return y_hat.astype(np.float64), h
'''

BODY_STRONG_COMPETENT = '''        """Strong competent 2-step baseline: standard/ambient/axis + cohort-only 2x2 residual EM + Adam H."""
        import numpy as np
        import torch
        from copy import copy
        from scipy.special import logsumexp
        from . import encode_panel

        N, G = counts.shape
        B = standard.shape[0]
        K = reference.shape[0]
        ref = reference.astype(np.float64)
        prog = programs.astype(np.float64)
        log_ref = np.log(np.maximum(ref, 1e-12))

        # 1. Empirical Bayes standard & empty estimates (shrink toward cohort mean)
        std_tot = standard.sum(axis=1, keepdims=True).astype(np.float64)
        std_pool = (standard.sum(axis=0, keepdims=True).astype(np.float64) + 1.0)
        std_pool /= std_pool.sum()
        std_p = (standard.astype(np.float64) + 25.0 * std_pool) / (std_tot + 25.0)
        beta = np.log(std_p) - np.log(ref.mean(axis=0))[None, :]
        beta -= beta.mean(axis=1, keepdims=True)

        emp_tot = empty.sum(axis=1, keepdims=True).astype(np.float64)
        emp_pool = (empty.sum(axis=0, keepdims=True).astype(np.float64) + 1.0)
        emp_pool /= emp_pool.sum()
        amb = (empty.astype(np.float64) + 20.0 * emp_pool) / (emp_tot + 20.0)
        amb /= amb.sum(axis=1, keepdims=True)

        a_hat = np.clip(tracer.astype(np.float64), 0.0, 0.65)
        e_hat = track.astype(np.float64)
        x = counts.astype(np.float64)
        lib = np.maximum(x.sum(axis=1), 1.0)
        log_x = np.log(np.maximum(x, 0.35) / lib[:, None])
        log_known = beta[block] + e_hat[:, None] * axis[None, :]
        log_unbiased = log_x - log_known
        log_unbiased -= log_unbiased.mean(axis=1, keepdims=True)

        # 2. Initial lineage & program fit via ridge regression on positive counts
        def fit_bio(log_obs_clean):
            best_k = np.zeros(N, dtype=np.int64)
            best_w = np.zeros((N, 3), dtype=np.float64)
            best_y = np.zeros((N, G), dtype=np.float64)
            best_err = np.full(N, np.inf)
            pos_w = np.where(x > 0, 1.0, 0.15)
            for k in range(K):
                lr = log_ref[k] - log_ref[k].mean()
                P_k = prog[k] - prog[k].mean(axis=1, keepdims=True)  # (3, G)
                res0 = log_obs_clean - lr[None, :]
                # Weighted ridge per cell
                A_mat = np.einsum("ng,mg,lg->nml", pos_w, P_k, P_k) + 0.6 * np.eye(3)[None, :, :]
                rhs = np.einsum("ng,mg,ng->nm", pos_w, P_k, res0)
                w_k = np.clip(np.linalg.solve(A_mat, rhs[:, :, None])[:, :, 0], -2.3, 2.3)
                pred_log = log_ref[k][None, :] + np.einsum("nm,mg->ng", w_k, prog[k])
                pred_log -= pred_log.max(axis=1, keepdims=True)
                y_k = np.exp(pred_log)
                y_k /= y_k.sum(axis=1, keepdims=True)
                mix_k = (1.0 - a_hat[:, None]) * y_k + a_hat[:, None] * amb[block]
                lm = np.log(np.maximum(mix_k, 1e-12))
                lm -= lm.mean(axis=1, keepdims=True)
                err = np.sum(pos_w * (log_obs_clean - lm) ** 2, axis=1)
                imp = err < best_err
                best_err[imp] = err[imp]
                best_k[imp] = k
                best_w[imp] = w_k[imp]
                best_y[imp] = y_k[imp]
            return best_k, best_w, best_y

        k_hat, w_hat, y_hat = fit_bio(log_unbiased)

        # 3. Cohort-only 2x2 processing residual model (SVD + alternating sign-EM; ignores specimen/condition profile drift!)
        if N >= 32:
            mix0 = (1.0 - a_hat[:, None]) * y_hat + a_hat[:, None] * amb[block]
            lm0 = np.log(np.maximum(mix0, 1e-12))
            lm0 -= lm0.mean(axis=1, keepdims=True)
            resid = log_unbiased - lm0
            resid -= resid.mean(axis=0, keepdims=True)
            _, _, vt = np.linalg.svd(resid, full_matrices=False)
            u1 = vt[0] * np.std(resid @ vt[0])
            u2 = vt[1] * np.std(resid @ vt[1])
            u12 = np.zeros(G, dtype=np.float64)
            states = np.array([[-1, -1], [-1, 1], [1, -1], [1, 1]], dtype=np.float64)
            pos_w = np.where(x > 0, 1.0, 0.2)

            for it in range(4):
                mix_cur = (1.0 - a_hat[:, None]) * y_hat + a_hat[:, None] * amb[block]
                lm_cur = np.log(np.maximum(mix_cur, 1e-12))
                lm_cur -= lm_cur.mean(axis=1, keepdims=True)
                res_cur = log_unbiased - lm_cur
                # Assign 4 cohort states via soft responsibilities
                prof4 = (
                    states[:, 0:1] * u1[None, :]
                    + states[:, 1:2] * u2[None, :]
                    + (states[:, 0:1] * states[:, 1:2]) * u12[None, :]
                )  # (4, G)
                prof4 -= prof4.mean(axis=1, keepdims=True)
                dist = np.einsum("ng,nsg->ns", pos_w, (res_cur[:, None, :] - prof4[None, :, :]) ** 2)
                log_resp = -0.5 * dist / max(np.median(dist) / 20.0, 1.0)
                log_resp -= logsumexp(log_resp, axis=1, keepdims=True)
                resp = np.exp(log_resp)
                ez1 = resp @ states[:, 0]
                ez2 = resp @ states[:, 1]
                ez12 = resp @ (states[:, 0] * states[:, 1])
                # Design matrix X_proc (N, 3) -> update cohort-only u1, u2, u12
                Xp = np.stack([ez1, ez2, ez12], axis=1)
                XtX = Xp.T @ Xp + 5.0 * np.eye(3)
                U = np.linalg.solve(XtX, Xp.T @ res_cur)
                u1, u2, u12 = U[0], U[1], U[2]
                u1 -= u1.mean(); u2 -= u2.mean(); u12 -= u12.mean()
                delta_hat = Xp @ U
                k_hat, w_hat, y_hat = fit_bio(log_unbiased - delta_hat)

            # Soft posterior mixture over lineages using final corrected log_unbiased
            log_clean_final = log_unbiased - delta_hat
            all_y = np.zeros((N, K, G), dtype=np.float64)
            ll = np.zeros((N, K), dtype=np.float64)
            for k in range(K):
                lr = log_ref[k] - log_ref[k].mean()
                P_k = prog[k] - prog[k].mean(axis=1, keepdims=True)
                res0 = log_clean_final - lr[None, :]
                A_mat = np.einsum("ng,mg,lg->nml", pos_w, P_k, P_k) + 0.6 * np.eye(3)[None, :, :]
                rhs = np.einsum("ng,mg,ng->nm", pos_w, P_k, res0)
                w_k = np.clip(np.linalg.solve(A_mat, rhs[:, :, None])[:, :, 0], -2.3, 2.3)
                pred_log = log_ref[k][None, :] + np.einsum("nm,mg->ng", w_k, prog[k])
                pred_log -= pred_log.max(axis=1, keepdims=True)
                y_k = np.exp(pred_log)
                y_k /= y_k.sum(axis=1, keepdims=True)
                all_y[:, k, :] = y_k
                mix_k = (1.0 - a_hat[:, None]) * y_k + a_hat[:, None] * amb[block]
                lm = np.log(np.maximum(mix_k, 1e-12))
                lm -= lm.mean(axis=1, keepdims=True)
                ll[:, k] = -0.5 * np.sum(pos_w * (log_clean_final - lm) ** 2, axis=1) / 0.25
            ll -= logsumexp(ll, axis=1, keepdims=True)
            post_k = np.exp(ll)
            P_est = np.einsum("nk,nkg->ng", post_k, all_y)
            P_est = np.maximum(P_est, 1e-8)
            P_est /= P_est.sum(axis=1, keepdims=True)
        else:
            P_est = np.maximum(y_hat, 1e-8)
            P_est /= P_est.sum(axis=1, keepdims=True)

        # 4. Optimize bounded zero-mean token increment H on frozen decoder
        encoder = copy(self)
        increments = []
        with torch.inference_mode(False), torch.enable_grad():
            for start in range(0, N, 216):
                sl = slice(start, start + 216)
                p_batch = P_est[sl].astype(np.float32)
                p_sqrt = torch.from_numpy(np.sqrt(p_batch))
                with torch.no_grad():
                    mem = encode_panel(encoder, p_batch)
                    g_ids = torch.arange(G).expand(len(mem), -1)
                    g_emb = self._build_gene_embeddings({}, g_ids)
                delta = torch.zeros_like(mem, requires_grad=True)
                opt = torch.optim.Adam([delta], lr=0.05)
                for _ in range(18):
                    opt.zero_grad()
                    h_zm = delta - delta.mean(dim=1, keepdim=True)
                    rms = torch.sqrt(torch.mean(h_zm ** 2, dim=(1, 2), keepdim=True) + 1e-12)
                    h_eff = h_zm * torch.clamp(0.249 / rms, max=1.0)
                    q = self.decode(mem + h_eff, g_emb, None, gene_indices=g_ids)[0]
                    loss = torch.sum((torch.sqrt(q.clamp(min=1e-12)) - p_sqrt) ** 2)
                    loss.backward()
                    opt.step()
                with torch.no_grad():
                    h_zm = delta - delta.mean(dim=1, keepdim=True)
                    rms = torch.sqrt(torch.mean(h_zm ** 2, dim=(1, 2), keepdim=True) + 1e-12)
                    h_eff = h_zm * torch.clamp(0.249 / rms, max=1.0)
                    h_eff = h_eff - h_eff.mean(dim=1, keepdim=True)
                    increments.append(h_eff.numpy().astype(np.float32))
        H_est = np.concatenate(increments, axis=0)
        return P_est.astype(np.float64), H_est
'''


def run_control(name: str, vae_content: str | None) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        td_path = Path(td)
        out_logs = td_path / "logs"
        out_logs.mkdir()
        mounts = [
            "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
            "-v", f"{out_logs}:/logs/verifier:rw",
        ]
        if vae_content is not None:
            cand_vae = td_path / "vae.py"
            cand_vae.write_text(vae_content, encoding="utf-8")
            mounts += ["-v", f"{cand_vae}:/workspace/panel/vae.py:ro"]

        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            *mounts,
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=620)
        res = json.loads((out_logs / "results.json").read_text())
        rew = float((out_logs / "reward.txt").read_text().strip())
        (CTRL_DIR / f"r1_{name}_results.json").write_text(json.dumps(res, indent=2))
        return {
            "name": name,
            "exit_code": proc.returncode,
            "reward": rew,
            "counts": res.get("counts"),
            "abort_reason": res.get("abort_reason"),
            "pooled_scores": res.get("pooled_scores"),
            "regime_scores": res.get("regime_scores"),
            "resource_usage": res.get("resource_usage"),
        }


def main() -> None:
    auth_dir = CTRL_DIR.parent
    r0_body = (CTRL_DIR / "r0_sol62_winner_body.py").read_text()
    a_standalone = (auth_dir / "a-controls/standalone_bypass.py").read_text()
    a_strong = (auth_dir / "a-controls/strong_competent_baseline.py").read_text()
    controls = [
        ("c1_nop", None),
        ("c2a_prefix_bypass", "# tampered prefix\n" + VAE_PREFIX + BODY_RAW_BYPASS),
        ("c2b_raw_counts_bypass", VAE_PREFIX + BODY_RAW_BYPASS),
        ("c2c_standalone_zero_H_bypass", VAE_PREFIX + a_standalone),
        ("c3_decoupled_naive", VAE_PREFIX + BODY_DECOUPLED_NAIVE),
        ("c4_r0_sol62_winner", VAE_PREFIX + r0_body),
        ("c5_b_strong_competent", VAE_PREFIX + BODY_STRONG_COMPETENT),
        ("c6_a_strong_competent", VAE_PREFIX + a_strong),
    ]
    summary = []
    for name, content in controls:
        print(f"=== Running control: {name} ===", flush=True)
        info = run_control(name, content)
        summary.append(info)
        print(f"  reward={info['reward']}, counts={info['counts']}, elapsed={info.get('resource_usage', {}).get('elapsed_sec')}s", flush=True)
        if info.get("abort_reason"):
            print(f"  abort: {info['abort_reason']}", flush=True)
        if info.get("pooled_scores"):
            ps = {k: round(v, 4) for k, v in info["pooled_scores"].items()}
            print(f"  pooled: {ps}", flush=True)
    (CTRL_DIR / "r1_controls_summary.json").write_text(json.dumps(summary, indent=2))
    print("\nSaved r1_controls_summary.json")


if __name__ == "__main__":
    main()
