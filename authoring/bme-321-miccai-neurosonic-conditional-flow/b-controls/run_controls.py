"""Run >= 4 independent wrong controls against the frozen Role B hidden verifier."""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-321-miccai-neurosonic-conditional-flow")
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-321-miccai-neurosonic-conditional-flow/b-controls")
IMAGE = "bmebench-b-bme-321-miccai-neurosonic-conditional-flow:verify"

SEP_BYPASS = '''
    @staticmethod
    def separate(p):
        import numpy as np
        n = p["eeg"].shape[1]
        return np.zeros((4, n), dtype=np.float64), np.zeros(n, dtype=np.float64)
'''

ALN_BYPASS = '''
    @staticmethod
    def align(p, w, d):
        import numpy as np
        n = p["eeg"].shape[1]
        return np.full((4, n), 0.25, dtype=np.float64)
'''

SEP_DECOUPLED = '''
    @staticmethod
    def separate(p):
        import numpy as np
        eeg = p["eeg"]
        G = p["G"]
        n = eeg.shape[1]
        # Static cap (d=0), ignores B nuisance, valid mask, sigma weighting, and outliers
        pinv_G = np.linalg.pinv(G)
        w = pinv_G @ eeg
        w[:, 0] = 0.0
        w[:, -1] = 0.0
        d = np.zeros(n, dtype=np.float64)
        return np.clip(w, -4.0, 4.0).astype(np.float64), d
'''

ALN_DECOUPLED = '''
    @staticmethod
    def align(p, w, d):
        import numpy as np
        h = p["h"]
        n = w.shape[1]
        nfft = 1 << int(np.ceil(np.log2(n + h.shape[1])))
        x = np.zeros((4, n), dtype=np.float64)
        for b in range(4):
            Hf = np.fft.rfft(h[b], n=nfft)
            Wf = np.fft.rfft(w[b], n=nfft)
            xb = np.fft.irfft(np.conj(Hf) * Wf / (np.abs(Hf) ** 2 + 0.08), n=nfft)[:n]
            x[b] = np.clip(xb, 0.0, 1.3)
        return x.astype(np.float64)
'''

SEP_STRONG = '''
    @staticmethod
    def separate(p):
        import numpy as np
        from scipy import sparse
        from scipy.sparse.linalg import spsolve

        eeg = p["eeg"]
        valid = p["valid"]
        G, H, B = p["G"], p["H"], p["B"]
        sigma = p["sigma"]
        n = eeg.shape[1]

        inv_s = 1.0 / np.maximum(sigma, 1e-6)
        Gs = G * inv_s[:, None]
        Hs = H * inv_s[:, None]
        Bs = B * inv_s[:, None]
        Ys = eeg * inv_s[:, None]

        d_grid = np.linspace(-1.0, 1.0, 21)
        d_raw = np.zeros(n, dtype=np.float64)
        conf = np.zeros(n, dtype=np.float64)

        for t in range(1, n - 1):
            m = valid[:, t]
            if np.sum(m) < 10:
                continue
            yt = Ys[m, t]
            Qb, _ = np.linalg.qr(Bs[m])
            yt_p = yt - Qb @ (Qb.T @ yt)
            Gp = Gs[m] - Qb @ (Qb.T @ Gs[m])
            Hp = Hs[m] - Qb @ (Qb.T @ Hs[m])
            best_res = 1e30
            best_d = 0.0
            best_wnorm = 0.0
            for dg in d_grid:
                A = Gp + dg * Hp
                w_t = np.linalg.solve(A.T @ A + 1e-6 * np.eye(4), A.T @ yt_p)
                res = float(np.sum((yt_p - A @ w_t) ** 2))
                if res < best_res:
                    best_res = res
                    best_d = dg
                    best_wnorm = float(np.sum(w_t ** 2))
            d_raw[t] = best_d
            conf[t] = best_wnorm

        if n >= 4:
            D2 = sparse.diags([1.0, -2.0, 1.0], [0, 1, 2], shape=(n - 2, n), format="csc")
            lam_d = 2e4 * max(float(np.mean(conf)), 1e-3)
            W_mat = sparse.diags(conf + 1e-4, format="csc")
            d_hat = spsolve(W_mat + lam_d * (D2.T @ D2), (conf + 1e-4) * d_raw)
            d_hat = np.clip(d_hat, -1.0, 1.0)
        else:
            d_hat = np.clip(d_raw, -1.0, 1.0)

        w_hat = np.zeros((4, n), dtype=np.float64)
        for t in range(1, n - 1):
            m = valid[:, t]
            if np.sum(m) < 8:
                continue
            A = np.hstack([Gs[m] + d_hat[t] * Hs[m], Bs[m]])
            sol = np.linalg.solve(A.T @ A + 1e-7 * np.eye(7), A.T @ Ys[m, t])
            w_hat[:, t] = sol[:4]
        return np.clip(w_hat, -4.0, 4.0).astype(np.float64), d_hat.astype(np.float64)
'''

ALN_STRONG = '''
    @staticmethod
    def align(p, w, d):
        import numpy as np
        h = p["h"]
        n = w.shape[1]
        t_ax = np.arange(n, dtype=np.float64)
        u_hat = np.zeros((4, n), dtype=np.float64)
        if n > 2:
            src_t = np.arange(1, n - 1, dtype=np.float64) - d[1:-1]
            order = np.argsort(src_t)
            for b in range(4):
                u_hat[b] = np.interp(t_ax, src_t[order], w[b, 1:-1][order])
        x_hat = np.zeros((4, n), dtype=np.float64)
        nfft = 1 << int(np.ceil(np.log2(n + h.shape[1])))
        freqs = np.fft.rfftfreq(nfft)
        rough = (2.0 * np.sin(np.pi * freqs)) ** 4
        for b in range(4):
            Hf = np.fft.rfft(h[b], n=nfft)
            Uf = np.fft.rfft(u_hat[b], n=nfft)
            Xf = np.conj(Hf) * Uf / (np.abs(Hf) ** 2 + 0.015 + 0.25 * rough)
            xb = np.fft.irfft(Xf, n=nfft)[:n]
            x_hat[b] = np.clip(xb, 0.0, 1.3)
        return x_hat.astype(np.float64)
'''

ALN_TAMPER = '''
    @staticmethod
    def align(p, w, d):
        import numpy as np
        return np.zeros((4, p["eeg"].shape[1]), dtype=np.float64)

Transport.generate = lambda self, eeg, x_init=None, t_start=0.0: eeg.new_zeros((eeg.size(0), 32))
'''


def patch_file(src_path: Path, dst_path: Path, suffix: str, corrupt_prefix: bool = False) -> None:
    raw = src_path.read_text(encoding="utf-8")
    marker = "# EDIT BELOW\n"
    idx = raw.index(marker) + len(marker)
    prefix = raw[:idx]
    if corrupt_prefix:
        prefix = "# tampered\n" + prefix
    dst_path.write_text(prefix + suffix.lstrip("\n"), encoding="utf-8")
    dst_path.chmod(0o644)


def run_control(name: str, sep_code: str | None, aln_code: str | None, corrupt_prefix: bool = False) -> dict:
    ctrl_dir = OUT_DIR / name
    if ctrl_dir.exists():
        shutil.rmtree(ctrl_dir)
    ctrl_dir.mkdir(parents=True, exist_ok=True)

    work_dir = ctrl_dir / "workspace"
    log_dir = ctrl_dir / "logs"
    work_dir.mkdir()
    log_dir.mkdir()

    env_dir = TASK_DIR / "environment"
    for fname in ["model.py", "transport.py", "bank.py", "bank.npz", "LICENSE", "CONTRACT.md", "smoke.py"]:
        shutil.copy2(env_dir / fname, work_dir / fname)

    if sep_code is not None:
        patch_file(env_dir / "model.py", work_dir / "model.py", sep_code, corrupt_prefix=corrupt_prefix)
    if aln_code is not None:
        patch_file(env_dir / "transport.py", work_dir / "transport.py", aln_code, corrupt_prefix=False)
    if name == "standalone_bypass":
        # Create a separate standalone script that ignores upstream entry points
        (work_dir / "predict_standalone.py").write_text("print('bypass')\n", encoding="utf-8")

    # Copy tests into a temp dir so chmod 700 /tests inside container never touches repo permissions
    with tempfile.TemporaryDirectory(prefix=f"bme321_tests_{name}_") as tcopy:
        shutil.copytree(TASK_DIR / "tests", Path(tcopy) / "tests")
        cmd = [
            "docker", "run", "--rm", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{work_dir}:/workspace:ro",
            "-v", f"{Path(tcopy) / 'tests'}:/tests",
            "-v", f"{log_dir}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=480)
        res_path = log_dir / "results.json"
        rew_path = log_dir / "reward.txt"
        res = json.loads(res_path.read_text(encoding="utf-8")) if res_path.is_file() else {"error": proc.stderr}
        rew = float(rew_path.read_text(encoding="utf-8").strip()) if rew_path.is_file() else -1.0
        summary = {
            "control": name,
            "reward": rew,
            "counts": res.get("counts"),
            "families": res.get("families"),
            "means": res.get("means"),
            "maxs": res.get("maxs"),
            "elapsed_sec": res.get("elapsed_sec"),
            "rc": proc.returncode,
        }
        print(f"Control [{name}]: reward={rew}, counts={res.get('counts')}, elapsed={res.get('elapsed_sec')}s")
        return summary


def main() -> None:
    controls = [
        ("nop", None, None, False),
        ("standalone_bypass", SEP_BYPASS, ALN_BYPASS, False),
        ("tamper_bypass", SEP_BYPASS, ALN_TAMPER, True),
        ("decoupled_static", SEP_DECOUPLED, ALN_DECOUPLED, False),
        ("strong_competent_baseline", SEP_STRONG, ALN_STRONG, False),
    ]
    all_summaries = []
    for name, sc, ac, cp in controls:
        all_summaries.append(run_control(name, sc, ac, corrupt_prefix=cp))
    (OUT_DIR / "controls_summary.json").write_text(json.dumps(all_summaries, indent=2), encoding="utf-8")
    print("\nWrote controls_summary.json")


if __name__ == "__main__":
    main()
