#!/usr/bin/env python3
"""Run 5 independent Round-1 wrong controls against the frozen hidden verifier."""

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-248-neurips-muss-a-multi-scale-and-seq")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-248-neurips-muss-a-multi-scale-and-seq")
CTRL_DIR = AUTH_DIR / "b-controls" / "r1"
IMAGE = "bmebench-b-bme-248-neurips-muss-a-multi-scale-and-seq:verify"

ENV_ENCODER = (TASK_DIR / "environment" / "encoder.py").read_bytes()
PREFIX_MARKER = b"    def reconstruct("
PREFIX_BYTES = ENV_ENCODER[:ENV_ENCODER.index(PREFIX_MARKER)]


def write_ctrl(name: str, reconstruct_body: str, extra_files: dict = None) -> Path:
    d = CTRL_DIR / name
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True, exist_ok=True)
    # Copy starter environment files
    for fname in ("layers.py", "assay.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(TASK_DIR / "environment" / fname, d / fname)
    (d / "encoder.py").write_bytes(PREFIX_BYTES + reconstruct_body.encode("utf-8"))
    if extra_files:
        for fname, content in extra_files.items():
            if isinstance(content, Path):
                shutil.copy2(content, d / fname)
            else:
                (d / fname).write_text(content, encoding="utf-8")
    return d


CTRL2_BYPASS = '''    def reconstruct(self, batch):
        import numpy as np
        N, H, _, _ = batch["atac"].shape
        K = batch["panel"]["open"].shape[0]
        p = np.full((N, H, H, K), 1.0 / K, dtype=np.float64)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = 0.5
        e[:, :, :-1, 1] = 0.5
        pose = np.full((N, 3), 4, dtype=np.int64)
        return p, e, pose
'''

CTRL3_NAIVE = '''    def reconstruct(self, batch):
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
        q_a = np.clip((1.0 - amb) * A + amb * blank_a[None, :], 1e-12, 1.0)
        ll = np.einsum("nhwp,kp->nhwk", atac, np.log(q_a))
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            qr = np.clip((1.0 - amb) * Rm + amb * blank_r[m][None, :], 1e-12, 1.0)
            ll += np.einsum("nhwm,km->nhwk", rna[:, m], np.log(qr))
        p = np.exp(ll - logsumexp(ll, axis=-1, keepdims=True))
        p = np.clip(p, 0.0, 1.0)
        p /= p.sum(axis=-1, keepdims=True)
        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1] * p[:, 1:], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        pose = np.full((N, 3), 4, dtype=np.int64)
        return p, e, pose
'''

CTRL4_STRONG_BASELINE = '''    def reconstruct(self, batch):
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        amb = float(batch["ambient"])
        blank_a = batch["blank_a"]
        blank_r = batch["blank_r"]
        N, H, _, P = atac.shape
        K = A.shape[0]
        M = rna.shape[-1]
        W = 1 if N == 1 else 4
        n_strips = N // W

        # Build anchor mapping tables for all 72 poses at side H
        anc_mask = np.zeros((72, H, H), dtype=bool)
        anc_src = np.zeros((72, H, H), dtype=np.int64)
        rr, cc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = rr.copy()
            c1 = (H - 1 - cc) if turn >= 4 else cc.copy()
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            ra_m = r2 + dy - 1
            ca_m = c2 + dx - 1
            for r in range(H):
                for c in range(H):
                    ra = int(ra_m[r, c])
                    ca = int(ca_m[r, c])
                    if 0 <= ra < H and 0 <= ca < H:
                        anc_mask[j, ra, ca] = True
                        anc_src[j, ra, ca] = r * H + c

        q0_a = np.clip((1.0 - amb) * A + amb * blank_a[None, :], 1e-12, 1.0)
        q0_r = np.zeros((3, K, M), dtype=np.float64)
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            q0_r[m] = np.clip((1.0 - amb) * Rm + amb * blank_r[m][None, :], 1e-12, 1.0)

        # Batch-level feature efficiency EM (2 iterations)
        gb_a = np.ones(P, dtype=np.float64)
        for _ in range(2):
            qa_b = assay.unit(q0_a * gb_a[None, :])
            ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
            pa = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))
            exp_a = np.einsum("nhw,nhwk,kp->p", atac.sum(-1), pa, qa_b)
            gb_a *= ((atac.sum((0, 1, 2)) + 10.0) / (exp_a + 10.0)) ** 0.85
        qa_b = assay.unit(q0_a * gb_a[None, :])
        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
        lp_a = ll_a - logsumexp(ll_a, axis=-1, keepdims=True)
        pa_flat = np.exp(lp_a).reshape(N, H * H, K)

        ll_r_nat = np.zeros((N, 3, H, H, K), dtype=np.float64)
        for m in range(3):
            gb_r = np.ones(M, dtype=np.float64)
            for _ in range(2):
                qr_b = assay.unit(q0_r[m] * gb_r[None, :])
                lr = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
                pr = np.exp(lr - logsumexp(lr, axis=-1, keepdims=True))
                exp_r = np.einsum("nhw,nhwk,km->m", rna[:, m].sum(-1), pr, qr_b)
                gb_r *= ((rna[:, m].sum((0, 1, 2)) + 10.0) / (exp_r + 10.0)) ** 0.85
            qr_b = assay.unit(q0_r[m] * gb_r[None, :])
            ll_r_nat[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
        lp_r_nat = ll_r_nat - logsumexp(ll_r_nat, axis=-1, keepdims=True)
        pr_nat = np.exp(lp_r_nat)

        da_raw = np.log1p(atac.sum(-1))
        da_z = (da_raw - da_raw.mean((1, 2), keepdims=True)) / (da_raw.std((1, 2), keepdims=True) + 0.25)
        dr_raw = np.log1p(rna.sum(-1))
        dr_z = (dr_raw - dr_raw.mean((2, 3), keepdims=True)) / (dr_raw.std((2, 3), keepdims=True) + 0.25)

        anc_src_flat = anc_src.reshape(72, H * H)
        anc_mask_flat = anc_mask.reshape(72, H * H).astype(np.float64)

        # Independent per-round ATAC-RNA log-Bayes-factor + depth correlation + Hungarian assignment
        pose = np.zeros((N, 3), dtype=np.int64)
        for s in range(n_strips):
            pa_s = pa_flat[s * W:(s + 1) * W]
            da_s = da_z[s * W:(s + 1) * W].reshape(W, H * H)
            for m in range(3):
                pr_s = pr_nat[s * W:(s + 1) * W, m].reshape(W, H * H, K)
                dr_s = dr_z[s * W:(s + 1) * W, m].reshape(W, H * H)
                dot = np.einsum("auk,bjuk->abju", pa_s, pr_s[:, anc_src_flat, :])
                sc = np.einsum("abju,ju->abj", np.log(np.clip(K * dot, 1e-12, None)), anc_mask_flat)
                sc += 0.45 * np.einsum("au,bju,ju->abj", da_s, dr_s[:, anc_src_flat], anc_mask_flat)
                bj = np.argmax(sc, axis=-1)
                bsc = np.max(sc, axis=-1)
                ri, ci = linear_sum_assignment(-bsc)
                for a, b in zip(ri, ci):
                    pose[s * W + a, m] = 72 * ((int(b) - int(a)) % W) + int(bj[a, b])

        # Combine registered log-likelihoods + isotropic mean-field smoothing
        ll_tot = ll_a.copy()
        for i in range(N):
            s = i // W
            for m in range(3):
                d, j = divmod(int(pose[i, m]), 72)
                r = s * W + ((i % W + d) % W)
                ll_tot[i] += ll_r_nat[r, m].reshape(H * H, K)[anc_src[j]] * anc_mask[j, :, :, None]

        p = np.exp(ll_tot - logsumexp(ll_tot, axis=-1, keepdims=True))
        for _ in range(4):
            nb = np.zeros_like(p)
            nb[:, 1:] += p[:, :-1]
            nb[:, :-1] += p[:, 1:]
            nb[:, :, 1:] += p[:, :, :-1]
            nb[:, :, :-1] += p[:, :, 1:]
            lp = ll_tot + 0.85 * nb
            p = np.exp(lp - logsumexp(lp, axis=-1, keepdims=True))
        p = np.clip(p, 0.0, 1.0)
        p /= p.sum(axis=-1, keepdims=True)

        e = np.zeros((N, H, H, 2), dtype=np.float64)
        e[:, :-1, :, 0] = np.clip(1.0 - np.sum(p[:, :-1] * p[:, 1:], axis=-1), 0.0, 1.0)
        e[:, :, :-1, 1] = np.clip(1.0 - np.sum(p[:, :, :-1] * p[:, :, 1:], axis=-1), 0.0, 1.0)
        return p, e, pose
'''

CTRL6_STRONG_LBP_NO_CROSSROUND = '''    def reconstruct(self, batch):
        import numpy as np
        from scipy.optimize import linear_sum_assignment
        from scipy.special import logsumexp
        import assay

        A, R = assay.profiles(self, batch["panel"])
        atac = batch["atac"].astype(np.float64)
        rna = batch["rna"].astype(np.float64)
        measured = batch["measured"]
        amb = float(batch["ambient"])
        blank_a = batch["blank_a"]
        blank_r = batch["blank_r"]
        N, H, _, P = atac.shape
        K = A.shape[0]
        M = rna.shape[-1]
        W = 1 if N == 1 else 4
        n_strips = N // W

        anc_mask = np.zeros((72, H, H), dtype=bool)
        anc_src = np.zeros((72, H, H), dtype=np.int64)
        rr, cc = np.meshgrid(np.arange(H), np.arange(H), indexing="ij")
        for j in range(72):
            turn, step = divmod(j, 9)
            dy, dx = divmod(step, 3)
            r1 = rr.copy()
            c1 = (H - 1 - cc) if turn >= 4 else cc.copy()
            r2, c2 = r1, c1
            for _ in range(turn % 4):
                r2, c2 = H - 1 - c2, r2
            ra_m = r2 + dy - 1
            ca_m = c2 + dx - 1
            for r in range(H):
                for c in range(H):
                    ra = int(ra_m[r, c])
                    ca = int(ca_m[r, c])
                    if 0 <= ra < H and 0 <= ca < H:
                        anc_mask[j, ra, ca] = True
                        anc_src[j, ra, ca] = r * H + c

        q0_a = np.clip((1.0 - amb) * A + amb * blank_a[None, :], 1e-12, 1.0)
        q0_r = np.zeros((3, K, M), dtype=np.float64)
        for m in range(3):
            Rm = assay.unit(R[:, measured[m]])
            q0_r[m] = np.clip((1.0 - amb) * Rm + amb * blank_r[m][None, :], 1e-12, 1.0)

        # Batch-level EM feature efficiencies
        gb_a = np.ones(P, dtype=np.float64)
        for _ in range(3):
            qa_b = assay.unit(q0_a * gb_a[None, :])
            ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
            pa = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True))
            exp_a = np.einsum("nhw,nhwk,kp->p", atac.sum(-1), pa, qa_b)
            gb_a *= ((atac.sum((0, 1, 2)) + 8.0) / (exp_a + 8.0)) ** 0.85
        qa_b = assay.unit(q0_a * gb_a[None, :])
        ll_a = np.einsum("nhwp,kp->nhwk", atac, np.log(np.clip(qa_b, 1e-12, 1.0)))
        pa_flat = np.exp(ll_a - logsumexp(ll_a, axis=-1, keepdims=True)).reshape(N, H * H, K)

        ll_r_nat = np.zeros((N, 3, H, H, K), dtype=np.float64)
        for m in range(3):
            gb_r = np.ones(M, dtype=np.float64)
            for _ in range(3):
                qr_b = assay.unit(q0_r[m] * gb_r[None, :])
                lr = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
                pr = np.exp(lr - logsumexp(lr, axis=-1, keepdims=True))
                exp_r = np.einsum("nhw,nhwk,km->m", rna[:, m].sum(-1), pr, qr_b)
                gb_r *= ((rna[:, m].sum((0, 1, 2)) + 8.0) / (exp_r + 8.0)) ** 0.85
            qr_b = assay.unit(q0_r[m] * gb_r[None, :])
            ll_r_nat[:, m] = np.einsum("nhwm,km->nhwk", rna[:, m], np.log(np.clip(qr_b, 1e-12, 1.0)))
        pr_nat = np.exp(ll_r_nat - logsumexp(ll_r_nat, axis=-1, keepdims=True))

        da_raw = np.log1p(atac.sum(-1))
        da_z = (da_raw - da_raw.mean((1, 2), keepdims=True)) / (da_raw.std((1, 2), keepdims=True) + 0.25)
        dr_raw = np.log1p(rna.sum(-1))
        dr_z = (dr_raw - dr_raw.mean((2, 3), keepdims=True)) / (dr_raw.std((2, 3), keepdims=True) + 0.25)

        anc_src_flat = anc_src.reshape(72, H * H)
        anc_mask_flat = anc_mask.reshape(72, H * H).astype(np.float64)

        # Independent per-round ATAC-RNA registration + Hungarian (no cross-round RNA-RNA / out-of-anchor coupling)
        pose = np.zeros((N, 3), dtype=np.int64)
        for s in range(n_strips):
            pa_s = pa_flat[s * W:(s + 1) * W]
            da_s = da_z[s * W:(s + 1) * W].reshape(W, H * H)
            for m in range(3):
                pr_s = pr_nat[s * W:(s + 1) * W, m].reshape(W, H * H, K)
                dr_s = dr_z[s * W:(s + 1) * W, m].reshape(W, H * H)
                dot = np.einsum("auk,bjuk->abju", pa_s, pr_s[:, anc_src_flat, :])
                sc = np.einsum("abju,ju->abj", np.log(np.clip(K * dot, 1e-12, None)), anc_mask_flat)
                sc += 0.45 * np.einsum("au,bju,ju->abj", da_s, dr_s[:, anc_src_flat], anc_mask_flat)
                bj = np.argmax(sc, axis=-1)
                bsc = np.max(sc, axis=-1)
                ri, ci = linear_sum_assignment(-bsc)
                for a, b in zip(ri, ci):
                    pose[s * W + a, m] = 72 * ((int(b) - int(a)) % W) + int(bj[a, b])

        # Fuse ATAC + registered RNA + isotropic Potts LBP + Bethe pairwise edges (still no field-gain EM or cross-round!)
        ll_tot = ll_a.copy()
        for i in range(N):
            s = i // W
            for m in range(3):
                d, j = divmod(int(pose[i, m]), 72)
                r = s * W + ((i % W + d) % W)
                ll_tot[i] += ll_r_nat[r, m].reshape(H * H, K)[anc_src[j]] * anc_mask[j, :, :, None]

        J = 0.85
        def pass_msg(cav):
            a = logsumexp(cav, axis=-1, keepdims=True)
            b = cav + np.log(np.expm1(J))
            mx = np.maximum(a, b)
            out = mx + np.log(np.exp(a - mx) + np.exp(b - mx))
            return out - logsumexp(out, axis=-1, keepdims=True)

        mu = np.zeros_like(ll_tot); md = np.zeros_like(ll_tot)
        ml = np.zeros_like(ll_tot); mr = np.zeros_like(ll_tot)
        for _ in range(8):
            mu[:, 1:] = 0.5 * mu[:, 1:] + 0.5 * pass_msg(ll_tot[:, :-1] + mu[:, :-1] + ml[:, :-1] + mr[:, :-1])
            md[:, :-1] = 0.5 * md[:, :-1] + 0.5 * pass_msg(ll_tot[:, 1:] + md[:, 1:] + ml[:, 1:] + mr[:, 1:])
            ml[:, :, 1:] = 0.5 * ml[:, :, 1:] + 0.5 * pass_msg(ll_tot[:, :, :-1] + mu[:, :, :-1] + md[:, :, :-1] + ml[:, :, :-1])
            mr[:, :, :-1] = 0.5 * mr[:, :, :-1] + 0.5 * pass_msg(ll_tot[:, :, 1:] + mu[:, :, 1:] + md[:, :, 1:] + mr[:, :, 1:])

        bel = ll_tot + mu + md + ml + mr
        p = np.exp(bel - logsumexp(bel, axis=-1, keepdims=True))
        p = np.clip(p, 0.0, 1.0)
        p /= p.sum(axis=-1, keepdims=True)

        e = np.zeros((N, H, H, 2), dtype=np.float64)
        lu = ll_tot[:, :-1] + mu[:, :-1] + ml[:, :-1] + mr[:, :-1]
        ld = ll_tot[:, 1:] + md[:, 1:] + ml[:, 1:] + mr[:, 1:]
        pu = np.exp(lu - logsumexp(lu, axis=-1, keepdims=True))
        pd = np.exp(ld - logsumexp(ld, axis=-1, keepdims=True))
        sv = np.sum(pu * pd, axis=-1) * np.exp(J)
        dv = 1.0 - np.sum(pu * pd, axis=-1)
        e[:, :-1, :, 0] = np.clip(dv / (sv + dv), 0.0, 1.0)

        ll1 = ll_tot[:, :, :-1] + mu[:, :, :-1] + md[:, :, :-1] + ml[:, :, :-1]
        ll2 = ll_tot[:, :, 1:] + mu[:, :, 1:] + md[:, :, 1:] + mr[:, :, 1:]
        p1 = np.exp(ll1 - logsumexp(ll1, axis=-1, keepdims=True))
        p2 = np.exp(ll2 - logsumexp(ll2, axis=-1, keepdims=True))
        sh = np.sum(p1 * p2, axis=-1) * np.exp(J)
        dh = 1.0 - np.sum(p1 * p2, axis=-1)
        e[:, :, :-1, 1] = np.clip(dh / (sh + dh), 0.0, 1.0)
        return p, e, pose
'''


def run_control(name: str, ws_dir: Path) -> dict:
    log_dir = CTRL_DIR / f"logs_{name}"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--memory=4g",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{ws_dir}:/workspace:ro",
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    dt = time.perf_counter() - t0
    reward_txt = (log_dir / "reward.txt").read_text().strip() if (log_dir / "reward.txt").exists() else "MISSING"
    res = json.loads((log_dir / "results.json").read_text()) if (log_dir / "results.json").exists() else {}
    print(f"[{name}] rc={proc.returncode} reward={reward_txt} time={dt:.1f}s counts={res.get('counts')} pooled={res.get('pooled_metrics')}")
    if proc.stdout.strip():
        print("  stdout:", proc.stdout.strip().splitlines()[-1])
    if proc.stderr.strip():
        print("  stderr:", proc.stderr.strip().splitlines()[-1])
    return {"name": name, "reward": reward_txt, "time_sec": round(dt, 2), "counts": res.get("counts"),
            "pooled_metrics": res.get("pooled_metrics"), "max_regime_metrics": res.get("max_regime_metrics"),
            "headroom_pct": res.get("headroom_pct"),
            "failed_cases": [c["id"] + ": " + c["detail"] for c in res.get("cases", []) if not c["passed"]]}


def main():
    CTRL_DIR.mkdir(parents=True, exist_ok=True)
    # 1. nop
    d_nop = CTRL_DIR / "ctrl1_nop"
    if d_nop.exists():
        shutil.rmtree(d_nop)
    d_nop.mkdir(parents=True)
    for fname in ("layers.py", "assay.py", "encoder.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(TASK_DIR / "environment" / fname, d_nop / fname)

    # 2. standalone-bypass
    d_byp = write_ctrl("ctrl2_standalone_bypass", CTRL2_BYPASS)
    # 3. decoupled-naive
    d_nav = write_ctrl("ctrl3_decoupled_naive", CTRL3_NAIVE)
    # 4. strong-competent-baseline
    d_str = write_ctrl("ctrl4_strong_competent_baseline", CTRL4_STRONG_BASELINE)
    # 5. strong-competent-baseline-v2 (LBP + Bethe edges, still no cross-round RNA-RNA / field-gain EM)
    d_str2 = write_ctrl("ctrl5_strong_lbp_bethe_baseline", CTRL6_STRONG_LBP_NO_CROSSROUND)
    # 6. archived Round-0 winning strategy
    d_r0 = CTRL_DIR / "ctrl6_r0_winner"
    if d_r0.exists():
        shutil.rmtree(d_r0)
    d_r0.mkdir(parents=True)
    for fname in ("layers.py", "assay.py", "smoke.py", "CONTRACT.md"):
        shutil.copy2(TASK_DIR / "environment" / fname, d_r0 / fname)
    r0_src = AUTH_DIR / "a-controls" / "r0_winner"
    shutil.copy2(r0_src / "encoder.py", d_r0 / "encoder.py")
    shutil.copy2(r0_src / "spatial_reconstruction.py", d_r0 / "spatial_reconstruction.py")

    summary = []
    for name, path in [
        ("ctrl1_nop", d_nop),
        ("ctrl2_standalone_bypass", d_byp),
        ("ctrl3_decoupled_naive", d_nav),
        ("ctrl4_strong_competent_baseline", d_str),
        ("ctrl5_strong_lbp_bethe_baseline", d_str2),
        ("ctrl6_r0_winner", d_r0),
    ]:
        summary.append(run_control(name, path))

    (CTRL_DIR / "r1_controls_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print("\nSummary written to", CTRL_DIR / "r1_controls_summary.json")


if __name__ == "__main__":
    main()
