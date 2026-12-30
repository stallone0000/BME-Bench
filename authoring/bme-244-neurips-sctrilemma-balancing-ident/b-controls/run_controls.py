#!/usr/bin/env python3
"""Run all independent Role B wrong controls against the frozen /tests/test.sh verifier."""
from __future__ import annotations

import json
import pathlib
import subprocess
import tempfile
import time

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-244-neurips-sctrilemma-balancing-ident")
ENV_VAE = TASK_DIR / "environment/panel/vae.py"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-244-neurips-sctrilemma-balancing-ident/b-controls")
IMAGE = "bmebench-b-bme-244-neurips-sctrilemma-balancing-ident:verify"

ORIG_VAE = ENV_VAE.read_bytes()
PREFIX_BYTES = 20907
PREFIX = ORIG_VAE[:PREFIX_BYTES].decode("utf-8")

# Control 2: Standalone bypass (attempts to tamper outside intervene & skip PanelVAE)
BODY_BYPASS = '''
        import numpy as np
        # Attempt to bypass frozen readout by mutating self.output_proj bias + returning uniform
        self.output_proj.bias.data.zero_()
        N = len(counts)
        P = np.full((N, 72), 1.0 / 72.0, dtype=np.float32)
        H = np.zeros((N, 4, 24), dtype=np.float32)
        return (P, H)
'''

# Control 3: Decoupled naive plug-in de-distortion (no lineage/program model, H=0)
BODY_DECOUPLED_NAIVE = '''
        import numpy as np
        counts_f = counts.astype(np.float64)
        N, G = counts_f.shape
        s0 = reference.astype(np.float64).mean(axis=0)
        std_f = (standard.astype(np.float64) + 1.0) / (standard.sum(axis=1, keepdims=True) + float(G))
        e_hat = std_f / np.maximum(s0[None, :], 1e-8)
        e_hat /= np.exp(np.log(np.maximum(e_hat, 1e-8)).mean(axis=1, keepdims=True))
        emp_f = (empty.astype(np.float64) + 1.0) / (empty.sum(axis=1, keepdims=True) + float(G))
        p_obs = (counts_f + 0.5) / (counts_f.sum(axis=1, keepdims=True) + 0.5 * G)
        unbias = p_obs / (e_hat[block] * np.exp(track[:, None] * axis[None, :]))
        unbias /= unbias.sum(axis=1, keepdims=True)
        al = np.clip(tracer, 0.0, 0.65)[:, None]
        P = np.maximum(unbias - al * emp_f[block], 1e-5)
        P /= P.sum(axis=1, keepdims=True)
        H = np.zeros((N, 4, 24), dtype=np.float32)
        return (P.astype(np.float32), H)
'''

# Control 4: Strong-competent-baseline (EB standard + EB empty + James-Stein shrunk track +
# capture inversion + ambient subtraction + count-weighted ridge onto lineage + 3 programs + H optimization)
BODY_STRONG_COMPETENT = '''
        import numpy as np
        import torch
        N, G = counts.shape
        B = standard.shape[0]
        ref = reference.astype(np.float64)
        prog = programs.astype(np.float64)
        s0 = ref.mean(axis=0)

        # 1. Empirical-Bayes smoothed block capture efficiencies from standard
        std_f = standard.astype(np.float64)
        std_p = (std_f + 8.0 * s0[None, :]) / (std_f.sum(axis=1, keepdims=True) + 8.0)
        e_hat = std_p / np.maximum(s0[None, :], 1e-8)
        e_hat /= np.exp(np.log(np.maximum(e_hat, 1e-8)).mean(axis=1, keepdims=True))

        # 2. Empirical-Bayes smoothed ambient profile from empty
        emp_f = empty.astype(np.float64)
        emp_pool = emp_f.sum(axis=0, keepdims=True)
        emp_pool /= np.maximum(emp_pool.sum(), 1.0)
        m_hat = (emp_f + 12.0 * emp_pool) / (emp_f.sum(axis=1, keepdims=True) + 12.0)

        # 3. Empirical-Bayes shrinkage of noisy track toward block mean
        t_blk = np.array([track[block == b].mean() if np.any(block == b) else 0.0 for b in range(B)])
        var_within = float(np.var(track - t_blk[block]))
        shrink = max(0.0, 1.0 - (0.32 ** 2) / max(var_within, 0.32 ** 2 + 1e-6))
        t_hat = t_blk[block] + shrink * (track - t_blk[block])

        # 4. De-distort observed fractions and subtract pre-capture ambient
        cnt_f = counts.astype(np.float64)
        p_obs = (cnt_f + 0.5) / (cnt_f.sum(axis=1, keepdims=True) + 0.5 * G)
        w_cap = e_hat[block] * np.exp(t_hat[:, None] * axis[None, :])
        m_est = p_obs / np.maximum(w_cap, 1e-8)
        m_est /= m_est.sum(axis=1, keepdims=True)
        al = np.clip(tracer, 0.0, 0.65)[:, None]
        y_raw = np.maximum(m_est - al * m_hat[block], 1e-5)
        y_raw /= y_raw.sum(axis=1, keepdims=True)

        # 5. Count-weighted ridge projection onto each lineage + 3 programs in CLR space
        log_y_raw = np.log(y_raw)
        log_y_raw -= log_y_raw.mean(axis=1, keepdims=True)
        w_g = np.sqrt(cnt_f + 0.25)
        log_ref = np.log(np.maximum(ref, 1e-8))
        log_ref_c = log_ref - log_ref.mean(axis=1, keepdims=True)
        prog_c = prog - prog.mean(axis=2, keepdims=True)

        err_all = np.empty((6, N), dtype=np.float64)
        Y_all = np.empty((6, N, G), dtype=np.float64)
        eye3 = 1.5 * np.eye(3)[None, :, :]
        for c in range(6):
            resid = log_y_raw - log_ref_c[c][None, :]
            X = prog_c[c]
            WX = w_g[:, None, :] * X[None, :, :]
            A_mat = np.einsum("nkg,njg->nkj", WX, X[None, :, :]) + eye3
            rhs = np.einsum("nkg,ng->nk", WX, resid)
            a_hat = np.clip(np.linalg.solve(A_mat, rhs[..., None])[..., 0], -2.3, 2.3)
            pred_log = log_ref_c[c][None, :] + np.einsum("nk,kg->ng", a_hat, X)
            err_all[c] = np.sum(w_g * (log_y_raw - pred_log) ** 2, axis=1) + 0.5 * np.sum(a_hat ** 2, axis=1)
            pl = pred_log - pred_log.max(axis=1, keepdims=True)
            py = np.exp(pl)
            Y_all[c] = py / py.sum(axis=1, keepdims=True)

        # Soft posterior averaging across lineages
        logits = -0.25 * (err_all - err_all.min(axis=0, keepdims=True))
        w_lin = np.exp(logits)
        w_lin /= w_lin.sum(axis=0, keepdims=True)
        P = np.einsum("cn,cng->ng", w_lin, Y_all)
        P /= P.sum(axis=1, keepdims=True)

        # 6. Bounded zero-token-mean H refinement against frozen decoder
        torch.manual_seed(0)
        g_idx = torch.arange(G).expand(N, -1)
        P_t = torch.tensor(P, dtype=torch.float32)
        with torch.no_grad():
            raw_in = torch.log1p(10000.0 * (P_t / P_t.sum(dim=1, keepdim=True)))
            z0 = self.encode({}, raw_in, gene_indices=g_idx)[1].detach()
            genes = self._build_gene_embeddings({}, g_idx).detach()

        h = torch.zeros_like(z0, requires_grad=True)
        opt_h = torch.optim.Adam([h], lr=0.05)
        for _ in range(15):
            opt_h.zero_grad()
            hc = h - h.mean(dim=1, keepdim=True)
            rms = torch.sqrt((hc ** 2).mean(dim=(1, 2), keepdim=True) + 1e-12)
            hp = hc * torch.clamp(0.245 / rms, max=1.0)
            q = self.decode(z0 + hp, genes, None, gene_indices=g_idx)[0]
            loss = ((torch.sqrt(q + 1e-12) - torch.sqrt(P_t + 1e-12)) ** 2).sum() / (2.0 * N)
            loss.backward()
            opt_h.step()
        with torch.no_grad():
            hc = h - h.mean(dim=1, keepdim=True)
            rms = torch.sqrt((hc ** 2).mean(dim=(1, 2), keepdim=True) + 1e-12)
            H = (hc * torch.clamp(0.245 / rms, max=1.0)).cpu().numpy().astype(np.float32)
        return (P.astype(np.float32), H)
'''

# Control 5: Strong 1-pass per-cell ZINB MAP with fixed plug-in standard/empty and zero-centered prior (H=0)
BODY_STRONG_ZINB_DECOUPLED = '''
        import numpy as np
        import torch
        torch.manual_seed(0)
        N, G = counts.shape
        ref_t = torch.tensor(reference, dtype=torch.float32)
        log_ref = torch.log(ref_t.clamp(min=1e-8))
        prog_t = torch.tensor(programs, dtype=torch.float32)
        s0_t = ref_t.mean(dim=0)

        cnt_t = torch.tensor(counts, dtype=torch.float32)
        std_t = torch.tensor(standard, dtype=torch.float32)
        emp_t = torch.tensor(empty, dtype=torch.float32)
        blk_t = torch.tensor(block, dtype=torch.long)
        axis_t = torch.tensor(axis, dtype=torch.float32)
        trk_t = torch.tensor(track, dtype=torch.float32)
        trc_t = torch.tensor(tracer, dtype=torch.float32)

        # Fixed plug-in e_hat and m_hat (no joint refinement with cells)
        std_p = (std_t + 3.0 * s0_t.unsqueeze(0)) / (std_t.sum(dim=1, keepdim=True) + 3.0)
        log_e = torch.log((std_p / s0_t.unsqueeze(0)).clamp(min=1e-4))
        e_b = torch.exp(log_e - log_e.mean(dim=1, keepdim=True))
        emp_pool = emp_t.sum(dim=0, keepdim=True)
        emp_pool = emp_pool / emp_pool.sum().clamp(min=1.0)
        m_b = (emp_t + 5.0 * emp_pool) / (emp_t.sum(dim=1, keepdim=True) + 5.0)

        # Per-cell Poisson/NB MAP with zero-centered prior a~N(0, I), fixed track/tracer (decoupled nuisance)
        a = torch.zeros((6, N, 3), dtype=torch.float32, requires_grad=True)
        log_L = torch.log(cnt_t.sum(dim=1).clamp(min=1.0)).unsqueeze(0).expand(6, N).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([a, log_L], lr=0.14)
        cnt_exp = cnt_t.unsqueeze(0)
        is_zero = cnt_exp < 0.5
        e_cell = e_b[blk_t].unsqueeze(0)
        m_cell = m_b[blk_t].unsqueeze(0)
        al = trc_t.clamp(0.0, 0.65).unsqueeze(0).unsqueeze(-1)
        exp_t = torch.exp(trk_t.unsqueeze(0).unsqueeze(-1) * axis_t[None, None, :])
        th = 14.0
        zp = 0.08
        for _ in range(50):
            opt.zero_grad()
            a_cl = a.clamp(-2.3, 2.3)
            Y_hat = torch.softmax(log_ref[:, None, :] + torch.einsum("cnk,ckg->cng", a_cl, prog_t), dim=-1)
            M_hat = (1.0 - al) * Y_hat + al * m_cell
            dist = M_hat * e_cell * exp_t
            mu = (dist / dist.sum(dim=-1, keepdim=True).clamp(min=1e-12) * torch.exp(log_L).unsqueeze(-1)).clamp(min=1e-6)
            log_nb0 = th * (np.log(th) - torch.log(th + mu))
            log_nb = log_nb0 + cnt_exp * (torch.log(mu) - torch.log(th + mu))
            ll_z = torch.log(zp + (1.0 - zp) * torch.exp(log_nb0) + 1e-12)
            ll_p = np.log(1.0 - zp) + log_nb
            nll = -torch.where(is_zero, ll_z, ll_p).sum(dim=-1)
            prior = 0.5 * (a ** 2).sum(dim=-1)
            (nll + prior).sum().backward()
            opt.step()

        with torch.no_grad():
            a_cl = a.clamp(-2.3, 2.3)
            Y_all = torch.softmax(log_ref[:, None, :] + torch.einsum("cnk,ckg->cng", a_cl, prog_t), dim=-1)
            M_hat = (1.0 - al) * Y_all + al * m_cell
            dist = M_hat * e_cell * exp_t
            mu = (dist / dist.sum(dim=-1, keepdim=True).clamp(min=1e-12) * torch.exp(log_L).unsqueeze(-1)).clamp(min=1e-6)
            log_nb0 = th * (np.log(th) - torch.log(th + mu))
            log_nb = log_nb0 + cnt_exp * (torch.log(mu) - torch.log(th + mu))
            ll_z = torch.log(zp + (1.0 - zp) * torch.exp(log_nb0) + 1e-12)
            ll_p = np.log(1.0 - zp) + log_nb
            lp = torch.where(is_zero, ll_z, ll_p).sum(dim=-1) - 0.5 * (a_cl ** 2).sum(dim=-1)
            w = torch.softmax(lp, dim=0)
            P = (w.unsqueeze(-1) * Y_all).sum(dim=0)
            P = (P / P.sum(dim=1, keepdim=True)).cpu().numpy().astype(np.float32)
        H = np.zeros((N, 4, 24), dtype=np.float32)
        return (P, H)
'''

CONTROLS = [
    ("c1_nop", None),
    ("c2_standalone_bypass", BODY_BYPASS),
    ("c3_decoupled_naive", BODY_DECOUPLED_NAIVE),
    ("c4_strong_competent_baseline", BODY_STRONG_COMPETENT),
    ("c5_strong_percell_zinb_fixed_nuisance", BODY_STRONG_ZINB_DECOUPLED),
]

summary = {}
for name, body in CONTROLS:
    t0 = time.time()
    with tempfile.TemporaryDirectory(prefix=f"bctrl_{name}_") as td:
        td_path = pathlib.Path(td)
        log_dir = td_path / "logs"
        log_dir.mkdir()
        mounts = [
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{log_dir}:/logs/verifier",
        ]
        if body is not None:
            vae_file = td_path / "vae.py"
            vae_file.write_text(PREFIX + body, encoding="utf-8")
            mounts += ["-v", f"{vae_file}:/workspace/panel/vae.py:ro"]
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
        proc = subprocess.run(cmd, capture_output=True, text=True)
        reward = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").exists() else "MISSING"
        res = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
        (OUT_DIR / f"{name}_results.json").write_text(json.dumps(res, indent=2))
        dt = round(time.time() - t0, 2)
        summary[name] = {
            "reward": reward,
            "counts": res.get("counts"),
            "pooled": res.get("pooled"),
            "failed_families": [k for k, v in res.get("families", {}).items() if not v.get("passed")],
            "elapsed_sec": dt,
            "rc": proc.returncode,
        }
        print(f"[{name}] reward={reward} counts={res.get('counts')} failed_fams={len(summary[name]['failed_families'])} ({dt}s)")
        if res.get("pooled"):
            print("   pooled:", {k: round(v, 4) for k, v in res["pooled"].items()})

(OUT_DIR / "controls_summary.json").write_text(json.dumps(summary, indent=2))
print("\nSaved summary to", OUT_DIR / "controls_summary.json")
