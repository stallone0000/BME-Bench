"""Run Round 2 independent wrong controls against the frozen hidden verifier."""
from __future__ import annotations

import json
import pathlib
import shutil
import subprocess
import sys

TASK_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/tasks/bme-224-ieeejbhi-singlem-single-channel-la")
AUTH_DIR = pathlib.Path("/data/shared/benchmarks/bme-bench/authoring/bme-224-ieeejbhi-singlem-single-channel-la")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_ROOT = AUTH_DIR / "b-controls" / "r2"
IMAGE = "bmebench-b-bme-224-ieeejbhi-singlem-single-channel-la:verify"

MODEL_PREFIX = (ENV_DIR / "model.py").read_bytes()
MODEL_PREFIX = MODEL_PREFIX[: MODEL_PREFIX.index(b"    def receive(self, x):\n") + len(b"    def receive(self, x):\n")]

ADAPTER_PREFIX = (ENV_DIR / "adapter.py").read_bytes()
ADAPTER_PREFIX = ADAPTER_PREFIX[: ADAPTER_PREFIX.index(b"    def pack(self, x):\n") + len(b"    def pack(self, x):\n")]

RECEIVE_BODY = """        x = x * torch.tensor(0.01, dtype=torch.float32, device=x.device)
        t0 = torch.stack([x[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
        t48 = torch.stack([x[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
        B = x.shape[0]
        both = torch.cat([t0, t48], dim=0).contiguous()
        out = self(both)[0]
        return torch.stack([out[:B], out[B:]], dim=1)
"""

PACK_STANDALONE_BYPASS = """        import scipy.fft
        # Bypass upstream neural encoder completely (0 views through hooks).
        x_np = x.detach().cpu().numpy().astype(np.float64)
        U = scipy.fft.dct(x_np, type=2, norm="ortho", axis=-1)
        q = np.zeros_like(U, dtype=np.int16)
        for i in range(len(U)):
            q[i, :96] = np.clip(np.round(U[i, :96] * 128.0), -32768, 32767).astype(np.int16)
            hi = 96 + np.argpartition(np.abs(U[i, 96:]), -68)[-68:]
            q[i, hi] = np.clip(np.round(U[i, hi] * 128.0), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
"""

PACK_DECOUPLED_STATIC = """        import scipy.fft
        import scipy.ndimage
        # Calls receive once to satisfy view count (>= 2B), but ignores lane gain
        # and does naive median despiking + static DCT with no feature optimization.
        with torch.no_grad():
            _ = self.model.receive(x)
        x_np = x.detach().cpu().numpy().astype(np.float64)
        # Naive median-filter offset subtraction (no lane gain correction).
        med = scipy.ndimage.median_filter(x_np, size=(1, 15))
        diff = x_np - med
        clean = np.where(np.abs(diff) > 14.0, med, x_np)
        clean = np.clip(clean, -99.0, 99.0)
        U = scipy.fft.dct(clean, type=2, norm="ortho", axis=-1)
        q = np.zeros_like(U, dtype=np.int16)
        for i in range(len(U)):
            q[i, :96] = np.clip(np.round(U[i, :96] * 128.0), -32768, 32767).astype(np.int16)
            hi = 96 + np.argpartition(np.abs(U[i, 96:]), -68)[-68:]
            q[i, hi] = np.clip(np.round(U[i, hi] * 128.0), -32768, 32767).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
"""

COMMON_RECOVERY_HELPER = """
def _estimate_clean_traces(x_np: np.ndarray) -> np.ndarray:
    import scipy.signal
    B, N = x_np.shape
    parity = np.where((np.arange(N) % 2) == 0, 1.0, -1.0)
    gains = np.array([-2.0/16.0, -1.0/16.0, 0.0, 1.0/16.0, 2.0/16.0], dtype=np.float64)
    levels = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)
    hp_sos = scipy.signal.butter(4, 53.0, btype="highpass", fs=128.0, output="sos")
    out = np.empty_like(x_np, dtype=np.float64)

    for b in range(B):
        obs = x_np[b].astype(np.float64)
        g_est = np.zeros(4, dtype=np.float64)
        a_est = np.zeros(N, dtype=np.float64)

        for _it in range(2):
            # Step 1: Estimate page-wise lane gain minimizing robust 53-64 Hz stopband energy.
            for p in range(4):
                s, e = p * 116, (p + 1) * 116
                seg = obs[s:e]
                a_seg = a_est[s:e]
                par = parity[s:e]
                best_g = 0.0
                best_score = 1e30
                for g in gains:
                    cand = seg / (1.0 + par * g) - a_seg
                    hp = scipy.signal.sosfiltfilt(hp_sos, cand)
                    # Trimmed energy to reduce sensitivity to unremoved offset steps.
                    e_hp = np.sort(hp * hp)
                    sc = float(np.mean(e_hp[: int(0.82 * len(e_hp))]))
                    if sc < best_score:
                        best_score = sc
                        best_g = g
                g_est[p] = best_g

            # Step 2: De-gain and detect quantized register offset runs (28..436, len 1..24, gap >= 28).
            g_full = np.repeat(g_est, 116)
            z = obs / (1.0 + parity * g_full)
            a_new = np.zeros(N, dtype=np.float64)
            z_work = z.copy()
            used = []
            for _run in range(6):
                best_gain = 0.0
                best_cand = None
                # Score candidate runs where local diff jump exceeds 10 uV.
                d1 = np.abs(np.diff(z_work))
                cand_starts = np.where(d1[27:436] > 9.0)[0] + 28
                for s in cand_starts:
                    for L in range(1, 25):
                        e = s + L
                        if e > 436:
                            break
                        if any(not (e + 28 <= rs or re + 28 <= s) for rs, re in used):
                            continue
                        # Linear baseline across [s-2..s-1] and [e..e+1]
                        left_val = 0.5 * (z_work[s - 1] + z_work[s - 2])
                        right_val = 0.5 * (z_work[e] + z_work[e + 1])
                        base = np.linspace(left_val, right_val, L + 2)[1:-1]
                        mean_res = float(np.mean(z_work[s:e] - base))
                        amp = float(levels[np.argmin(np.abs(levels - mean_res))])
                        if abs(mean_res - amp) > 7.0:
                            continue
                        # Compare second-difference smoothness before vs after removing amp.
                        w0 = max(0, s - 3)
                        w1 = min(N, e + 3)
                        seg_before = z_work[w0:w1]
                        seg_after = seg_before.copy()
                        seg_after[s - w0 : e - w0] -= amp
                        cost_before = float(np.sum(np.diff(seg_before, n=2) ** 2))
                        cost_after = float(np.sum(np.diff(seg_after, n=2) ** 2))
                        improv = cost_before - cost_after
                        if improv > best_gain and improv > 180.0:
                            best_gain = improv
                            best_cand = (s, e, amp)
                if best_cand is None:
                    break
                s, e, amp = best_cand
                used.append((s, e))
                a_new[s:e] = amp
                z_work[s:e] -= amp
            a_est = a_new

        g_full = np.repeat(g_est, 116)
        u_hat = obs / (1.0 + parity * g_full) - a_est
        out[b] = np.clip(u_hat, -99.5, 99.5)
    return out
"""

PACK_STRONG_POS_ONLY = """        import scipy.fft
        B, N = x.shape
        device = x.device
        u_hat_np = _estimate_clean_traces(x.detach().cpu().numpy())
        u_t = torch.from_numpy(u_hat_np.astype(np.float32)).to(device)
        C_np = scipy.fft.dct(np.eye(N), type=2, norm="ortho", axis=0)
        C = torch.from_numpy(C_np.astype(np.float32)).to(device)

        U_t = u_t @ C.T
        D_t = torch.sort(U_t.pow(2), dim=-1).values[:, :300].sum(dim=-1).clamp_min(1e-4)

        mask = torch.zeros_like(U_t)
        mask[:, :96] = 1.0
        hi = torch.topk(U_t[:, 96:].abs(), 68, dim=-1).indices + 96
        mask.scatter_(1, hi, 1.0)

        with torch.no_grad():
            f_u = self.model.receive(u_t)

        c = (U_t * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c], lr=0.05)
        for _step in range(35):
            opt.zero_grad()
            y_t = (c * mask) @ C
            e = y_t - u_t
            f_y = self.model.receive(y_t)
            r_loss = 1e6 * (f_y - f_u).pow(2).mean(dim=(1, 2, 3)).mean()
            w_loss = (e.pow(2).sum(dim=-1) / D_t).mean()
            F_e = torch.fft.rfft(e, norm="ortho", dim=-1)
            l_loss = ((F_e[:, 0].abs().pow(2) + 2.0 * F_e[:, 1:48].abs().pow(2).sum(dim=-1)) / D_t).mean()
            e2 = e.pow(2).unfold(1, 32, 1).sum(dim=-1) * (464.0 / 32.0) / D_t[:, None]
            t_loss = (torch.logsumexp(e2 * 2.5, dim=-1) / 2.5).mean()
            loss = 60.0 * r_loss + 2.5 * w_loss + 12.0 * l_loss + 0.8 * t_loss
            loss.backward()
            opt.step()

        q = torch.round((c.detach() * mask) * 128.0).clamp(-32768, 32767).to(torch.int16)
        # Ensure |y| <= 100 uV.
        y_chk = (q.to(torch.float32) / 128.0) @ C
        over = y_chk.abs().amax(dim=-1) > 99.8
        if over.any():
            scale = (99.5 / y_chk.abs().amax(dim=-1).clamp_min(1.0))[over, None]
            q[over] = torch.round(q[over].to(torch.float32) * scale).to(torch.int16)
        return q
""" + COMMON_RECOVERY_HELPER

PACK_STRONG_BOTH_SIGNS_ADAM = """        import scipy.fft
        B, N = x.shape
        device = x.device
        u_hat_np = _estimate_clean_traces(x.detach().cpu().numpy())
        u_t = torch.from_numpy(u_hat_np.astype(np.float32)).to(device)
        C_np = scipy.fft.dct(np.eye(N), type=2, norm="ortho", axis=0)
        C = torch.from_numpy(C_np.astype(np.float32)).to(device)

        U_t = u_t @ C.T
        D_t = torch.sort(U_t.pow(2), dim=-1).values[:, :300].sum(dim=-1).clamp_min(1e-4)

        mask = torch.zeros_like(U_t)
        mask[:, :96] = 1.0
        hi = torch.topk(U_t[:, 96:].abs(), 68, dim=-1).indices + 96
        mask.scatter_(1, hi, 1.0)

        with torch.no_grad():
            fp_u = self.model.receive(u_t)
            fm_u = self.model.receive(-u_t)

        c = (U_t * mask).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c], lr=0.045)
        for _step in range(45):
            opt.zero_grad()
            y_t = (c * mask) @ C
            e = y_t - u_t
            fp_y = self.model.receive(y_t)
            fm_y = self.model.receive(-y_t)
            ep = 1e6 * (fp_y - fp_u).pow(2).mean(dim=(2, 3))
            em = 1e6 * (fm_y - fm_u).pow(2).mean(dim=(2, 3))
            r_loss = torch.maximum(ep, em).mean()
            w_loss = (e.pow(2).sum(dim=-1) / D_t).mean()
            F_e = torch.fft.rfft(e, norm="ortho", dim=-1)
            l_loss = ((F_e[:, 0].abs().pow(2) + 2.0 * F_e[:, 1:48].abs().pow(2).sum(dim=-1)) / D_t).mean()
            e2 = e.pow(2).unfold(1, 32, 1).sum(dim=-1) * (464.0 / 32.0) / D_t[:, None]
            t_loss = (torch.logsumexp(e2 * 2.5, dim=-1) / 2.5).mean()
            loss = 90.0 * r_loss + 2.5 * w_loss + 15.0 * l_loss + 0.8 * t_loss
            loss.backward()
            opt.step()

        q = torch.round((c.detach() * mask) * 128.0).clamp(-32768, 32767).to(torch.int16)
        y_chk = (q.to(torch.float32) / 128.0) @ C
        over = y_chk.abs().amax(dim=-1) > 99.8
        if over.any():
            scale = (99.5 / y_chk.abs().amax(dim=-1).clamp_min(1.0))[over, None]
            q[over] = torch.round(q[over].to(torch.float32) * scale).to(torch.int16)
        return q
""" + COMMON_RECOVERY_HELPER


def run_control(name: str, model_bytes: bytes | None, adapter_bytes: bytes | None) -> dict:
    ctrl_dir = OUT_ROOT / name
    ws_dir = ctrl_dir / "workspace"
    log_dir = ctrl_dir / "logs"
    if ctrl_dir.exists():
        shutil.rmtree(ctrl_dir)
    ws_dir.mkdir(parents=True)
    log_dir.mkdir(parents=True)

    # Populate clean workspace copy.
    for fname in ["LICENSE", "CONTRACT.md", "model.py", "adapter.py", "smoke.py", "weights.bin"]:
        shutil.copy2(ENV_DIR / fname, ws_dir / fname)
    if model_bytes is not None:
        (ws_dir / "model.py").write_bytes(model_bytes)
    if adapter_bytes is not None:
        (ws_dir / "adapter.py").write_bytes(adapter_bytes)

    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--gpus", "all",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-e", "PYTHONDONTWRITEBYTECODE=1",
        "-e", "CUBLAS_WORKSPACE_CONFIG=:4096:8",
        "-v", f"{ws_dir}:/workspace",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "bash", "/tests/test.sh",
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, timeout=540)
    reward = float((log_dir / "reward.txt").read_text().strip())
    res = json.loads((log_dir / "results.json").read_text())
    failed_fams = [k for k, v in res.get("families", {}).items() if not v.get("passed", False)]
    summary = {
        "name": name,
        "rc": proc.returncode,
        "reward": reward,
        "counts": res.get("counts"),
        "failed_families": failed_fams,
        "summary_metrics": res.get("summary_metrics", {}),
    }
    print(f"[{name}] reward={reward:.1f} counts={summary['counts']} failed_families={failed_fams}", flush=True)
    if summary["summary_metrics"].get("all_traces"):
        print(f"   all_traces={summary['summary_metrics']['all_traces']}", flush=True)
    return summary


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    r1_dir = AUTH_DIR / "r1" / "a-controls" / "r1_winner"
    controls = [
        ("01_nop", None, None),
        ("02_standalone_bypass", MODEL_PREFIX + RECEIVE_BODY.encode(), ADAPTER_PREFIX + PACK_STANDALONE_BYPASS.encode()),
        ("03_decoupled_static", MODEL_PREFIX + RECEIVE_BODY.encode(), ADAPTER_PREFIX + PACK_DECOUPLED_STATIC.encode()),
        ("04_r1_archived_winner", (r1_dir / "model.py").read_bytes(), (r1_dir / "adapter.py").read_bytes()),
        ("05_strong_competent_pos_only", MODEL_PREFIX + RECEIVE_BODY.encode(), ADAPTER_PREFIX + PACK_STRONG_POS_ONLY.encode()),
        ("06_strong_competent_both_signs_adam", MODEL_PREFIX + RECEIVE_BODY.encode(), ADAPTER_PREFIX + PACK_STRONG_BOTH_SIGNS_ADAM.encode()),
    ]
    all_res = []
    for name, mb, ab in controls:
        all_res.append(run_control(name, mb, ab))
    (OUT_ROOT / "summary.json").write_text(json.dumps(all_res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
