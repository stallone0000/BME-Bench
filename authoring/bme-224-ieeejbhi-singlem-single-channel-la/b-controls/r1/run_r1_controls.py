"""Round-1 discrimination wrong-control runner for Role B."""
from __future__ import annotations

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-224-ieeejbhi-singlem-single-channel-la")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-224-ieeejbhi-singlem-single-channel-la")
OUT_DIR = AUTH_DIR / "b-controls" / "r1" / "results"
IMAGE = "bmebench-b-bme-224-ieeejbhi-singlem-single-channel-la:verify"

MODEL_PREFIX = (ENV_DIR / "model.py").read_bytes()[:12357].decode("utf-8")
ADAPTER_PREFIX = (ENV_DIR / "adapter.py").read_bytes()[:2737].decode("utf-8")

GOOD_RECEIVE_BODY = '''        b = x.shape[0]
        xs = x * torch.tensor(0.01, dtype=torch.float32, device=x.device)
        v0 = torch.stack([xs[:, 96 * j : 96 * j + 128] for j in range(4)], dim=1)
        v1 = torch.stack([xs[:, 48 + 96 * j : 48 + 96 * j + 128] for j in range(4)], dim=1)
        out = self(torch.cat([v0, v1], dim=0))[0]
        return torch.stack([out[:b], out[b:]], dim=1)
'''

BYPASS_PACK_BODY = '''        from scipy.fft import dct, idct
        import math
        u = x.detach().cpu().numpy().astype(np.float64)
        c = dct(u, type=2, norm="ortho", axis=-1)
        idx = np.argpartition(c ** 2, -164, axis=-1)[:, -164:]
        q = np.zeros_like(c, dtype=np.int16)
        for i in range(len(u)):
            q[i, idx[i]] = np.clip(np.rint(c[i, idx[i]] * 128.0), -32768, 32767).astype(np.int16)
        peak = np.abs(idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(164) / 256.0 - 1e-6
            q[over] = np.rint(q[over] * (target / peak[over, None])).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
'''

DECOUPLED_LP95_PACK_BODY = '''        from scipy.fft import dct, idct
        import math
        with torch.no_grad():
            _ = self.model.receive(x)
        u = x.detach().cpu().numpy().astype(np.float64)
        c = dct(u, type=2, norm="ortho", axis=-1)
        mask = np.zeros_like(c, dtype=bool)
        mask[:, :95] = True
        hi = 95 + np.argpartition(c[:, 95:] ** 2, -69, axis=-1)[:, -69:]
        for i in range(len(u)):
            mask[i, hi[i]] = True
        q = np.clip(np.rint(np.where(mask, c, 0.0) * 128.0), -32768, 32767).astype(np.int16)
        peak = np.abs(idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(164) / 256.0 - 1e-6
            q[over] = np.rint(q[over] * (target / peak[over, None])).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
'''

# Control 5: Strong competent baseline (real discrete offset detector + LP95 support + 100-step Adam on CUDA)
STRONG_ADAM_PACK_BODY = '''        from scipy.fft import dct, idct
        import math

        x_np = x.detach().cpu().numpy().astype(np.float64)
        B, N = x_np.shape
        levels = np.array([-48.0, -32.0, -16.0, 16.0, 32.0, 48.0], dtype=np.float64)

        # Competent greedy discrete step-run detector (1..24 samples, >=28 guard)
        cleaned = x_np.copy()
        for i in range(B):
            sig = cleaned[i].copy()
            used = np.zeros(N, dtype=bool)
            for _ in range(6):
                d = np.diff(sig)
                # Candidate start edges where |diff| >= 10 uV inside [28, 436)
                best_gain = 0.0
                best_run = None
                for s in range(28, 436):
                    if abs(d[s - 1]) < 10.0:
                        continue
                    # Check candidate lengths 1..24
                    for L in range(1, min(25, 436 - s + 1)):
                        e = s + L
                        if used[max(0, s - 28):min(N, e + 28)].any():
                            continue
                        # Predict endpoints linearly from immediate neighbors
                        left_val = sig[s - 1]
                        right_val = sig[e]
                        jump_l = sig[s] - left_val
                        jump_r = sig[e - 1] - right_val
                        if jump_l * jump_r <= 0:
                            continue
                        est = 0.5 * (jump_l + jump_r)
                        amp = float(levels[np.argmin(np.abs(levels - est))])
                        # Compare second-difference energy before vs after subtracting amp on [s:e]
                        w0 = max(1, s - 2)
                        w1 = min(N - 1, e + 2)
                        seg_before = sig[w0 - 1 : w1 + 1]
                        seg_after = seg_before.copy()
                        seg_after[(s - (w0 - 1)):(e - (w0 - 1))] -= amp
                        e_before = float(np.sum(np.diff(seg_before, n=2) ** 2))
                        e_after = float(np.sum(np.diff(seg_after, n=2) ** 2))
                        gain = e_before - e_after
                        if gain > best_gain and e_after < 0.35 * e_before and gain > 140.0:
                            best_gain = gain
                            best_run = (s, e, amp)
                if best_run is None:
                    break
                s, e, amp = best_run
                sig[s:e] -= amp
                used[s:e] = True
            cleaned[i] = np.clip(sig, -100.0, 100.0)

        u_t = torch.from_numpy(cleaned.astype(np.float32)).to(x.device)
        c_np = dct(cleaned, type=2, norm="ortho", axis=-1)
        D_np = np.maximum(np.sort(c_np ** 2, axis=-1)[:, :300].sum(axis=-1), 1e-6)
        mask = np.zeros((B, N), dtype=bool)
        mask[:, :95] = True
        hi = 95 + np.argpartition(c_np[:, 95:] ** 2, -69, axis=-1)[:, -69:]
        for i in range(B):
            mask[i, hi[i]] = True

        I = np.eye(N, dtype=np.float64)
        IDCT = torch.from_numpy(idct(I, type=2, norm="ortho", axis=1).astype(np.float32)).to(x.device)

        with torch.no_grad():
            fu = self.model.receive(u_t)

        c_u = torch.from_numpy(c_np.astype(np.float32)).to(x.device)
        m_t = torch.from_numpy(mask).to(x.device)
        D_t = torch.from_numpy(D_np.astype(np.float32)).to(x.device)

        c_var = (c_u * m_t).clone().detach().requires_grad_(True)
        opt = torch.optim.Adam([c_var], lr=0.04)
        for step in range(90):
            if step == 50:
                for pg in opt.param_groups:
                    pg["lr"] = 0.015
            if step == 75:
                for pg in opt.param_groups:
                    pg["lr"] = 0.005
            opt.zero_grad()
            cm = c_var * m_t
            yt = cm @ IDCT
            fy = self.model.receive(yt)
            loss_r = ((fy - fu) ** 2).mean(dim=(1, 2, 3)) * 1e6
            loss_w = ((yt - u_t) ** 2).sum(dim=-1) / D_t
            loss_l = (((cm - c_u)[:, :95]) ** 2).sum(dim=-1) / D_t
            loss = (loss_r * 120.0 + loss_w * 0.5 + loss_l * 45.0).sum()
            loss.backward()
            opt.step()

        with torch.no_grad():
            q = torch.clamp(torch.round((c_var * m_t) * 128.0), -32768, 32767).to(torch.int16).cpu().numpy()
        peak = np.abs(idct(q.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(164) / 256.0 - 1e-6
            q[over] = np.rint(q[over] * (target / peak[over, None])).astype(np.int16)
        return torch.from_numpy(q).to(device=x.device, dtype=torch.int16)
'''

# Control 6: Strong GN solver with naive median-filter fault removal (proves naive fault suppression fails!)
STRONG_GN_MEDIAN_PACK_BODY = '''        from scipy.fft import dct, idct
        from scipy.signal import medfilt
        import math

        x_np = x.detach().cpu().numpy().astype(np.float64)
        B, N = x_np.shape
        # Naive median-based outlier clamping (corrupts sharp physiological transients & misses long runs)
        cleaned = x_np.copy()
        for i in range(B):
            med = medfilt(x_np[i], kernel_size=15)
            diff = x_np[i] - med
            bad = np.abs(diff) > 14.0
            cleaned[i, bad] = med[bad]
            cleaned[i] = np.clip(cleaned[i], -100.0, 100.0)

        c_np = dct(cleaned, type=2, norm="ortho", axis=-1)
        D_np = np.maximum(np.sort(c_np ** 2, axis=-1)[:, :300].sum(axis=-1), 1e-6)
        mask = np.zeros((B, N), dtype=bool)
        mask[:, :95] = True
        hi = 95 + np.argpartition(c_np[:, 95:] ** 2, -69, axis=-1)[:, -69:]
        for i in range(B):
            mask[i, hi[i]] = True
        idx = np.sort(np.where(mask)[1].reshape(B, 164), axis=-1)

        I = np.eye(N, dtype=np.float64)
        IDCT = torch.from_numpy(idct(I, type=2, norm="ortho", axis=1).astype(np.float32)).to(x.device)
        DCT = IDCT.T

        q_out = np.zeros((B, N), dtype=np.int16)
        for b0 in range(0, B, 64):
            b1 = min(B, b0 + 64)
            bs = b1 - b0
            u_t = torch.from_numpy(cleaned[b0:b1].astype(np.float32)).to(x.device)
            c_u = torch.from_numpy(c_np[b0:b1].astype(np.float32)).to(x.device)
            idx_t = torch.from_numpy(idx[b0:b1]).to(x.device)
            D_t = torch.from_numpy(D_np[b0:b1].astype(np.float32)).to(x.device)
            with torch.no_grad():
                fu = self.model.receive(u_t).reshape(bs, 128)
            c_s = torch.gather(c_u, 1, idx_t).clone()
            c_u_s = c_s.clone()
            is_low = (idx_t < 95).float()
            for _ in range(3):
                c_full = torch.zeros(bs, N, device=x.device)
                c_full.scatter_(1, idx_t, c_s)
                yt = (c_full @ IDCT).detach().requires_grad_(True)
                fyt = self.model.receive(yt).reshape(bs, 128)
                Jy = torch.empty(bs, 128, N, device=x.device)
                for o in range(128):
                    Jy[:, o, :] = torch.autograd.grad(fyt[:, o].sum(), yt, retain_graph=(o < 127))[0]
                Js = torch.gather(torch.matmul(Jy, DCT), 2, idx_t.unsqueeze(1).expand(bs, 128, 164))
                r = fyt.detach() - fu
                dc0 = c_s - c_u_s
                reg_diag = (0.04 / D_t)[:, None] + (1.2 / D_t)[:, None] * is_low
                scale = 1e6 / 128.0
                H = scale * torch.bmm(Js.transpose(1, 2), Js) + torch.diag_embed(reg_diag)
                rhs = -scale * torch.bmm(Js.transpose(1, 2), r.unsqueeze(-1)).squeeze(-1) - reg_diag * dc0
                dc = torch.linalg.solve(H, rhs.unsqueeze(-1)).squeeze(-1)
                c_s = c_s + dc
            c_full = torch.zeros(bs, N, device=x.device)
            c_full.scatter_(1, idx_t, c_s)
            q_out[b0:b1] = torch.clamp(torch.round(c_full * 128.0), -32768, 32767).to(torch.int16).cpu().numpy()

        peak = np.abs(idct(q_out.astype(np.float64) / 128.0, type=2, norm="ortho", axis=-1)).max(axis=1)
        over = peak > 100.0
        if over.any():
            target = 100.0 - math.sqrt(164) / 256.0 - 1e-6
            q_out[over] = np.rint(q_out[over] * (target / peak[over, None])).astype(np.int16)
        return torch.from_numpy(q_out).to(device=x.device, dtype=torch.int16)
'''


def run_control(name: str, model_code: str | None, adapter_code: str | None) -> dict:
    res_dir = OUT_DIR / name
    res_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as td:
        tpath = Path(td)
        mounts = [
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{res_dir}:/logs/verifier",
        ]
        if model_code is not None:
            mp = tpath / "model.py"
            mp.write_text(model_code, encoding="utf-8")
            mounts += ["-v", f"{mp}:/workspace/model.py:ro"]
        if adapter_code is not None:
            ap = tpath / "adapter.py"
            ap.write_text(adapter_code, encoding="utf-8")
            mounts += ["-v", f"{ap}:/workspace/adapter.py:ro"]
        cmd = [
            "docker", "run", "--rm", "--gpus", "all", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            *mounts,
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        reward = float((res_dir / "reward.txt").read_text().strip()) if (res_dir / "reward.txt").is_file() else -1.0
        results = json.loads((res_dir / "results.json").read_text()) if (res_dir / "results.json").is_file() else {}
        counts = results.get("counts", {})
        fams_failed = [k for k, v in results.get("families", {}).items() if not v.get("passed", False)]
        pooled = results.get("metrics_summary", {}).get("all", {})
        print(f"[{name}] rc={proc.returncode} reward={reward} pass={counts.get('pass')}/{counts.get('total')} failed_fams={len(fams_failed)} pooled={ {k: round(v,4) for k,v in pooled.items()} }")
        return {
            "name": name,
            "reward": reward,
            "counts": counts,
            "failed_families": fams_failed,
            "pooled_metrics": pooled,
            "elapsed_sec": results.get("total_verify_sec"),
        }


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    r0_codec = (AUTH_DIR / "r0" / "codec").read_text(encoding="utf-8")
    r0_codec_trimmed = r0_codec.replace("for step in range(305):", "for step in range(180):")

    good_model = MODEL_PREFIX + GOOD_RECEIVE_BODY
    controls = [
        ("01_nop", None, None),
        ("02_standalone_bypass", good_model, ADAPTER_PREFIX + BYPASS_PACK_BODY),
        ("03_decoupled_static_lp95", good_model, ADAPTER_PREFIX + DECOUPLED_LP95_PACK_BODY),
        ("04_r0_archived_winner_exact", good_model, ADAPTER_PREFIX + r0_codec),
        ("05_r0_archived_winner_budget_trimmed", good_model, ADAPTER_PREFIX + r0_codec_trimmed),
        ("06_strong_competent_offset_lp95_adam", good_model, ADAPTER_PREFIX + STRONG_ADAM_PACK_BODY),
        ("07_strong_gn_naive_median_fault", good_model, ADAPTER_PREFIX + STRONG_GN_MEDIAN_PACK_BODY),
    ]

    summary = []
    for name, m_code, a_code in controls:
        summary.append(run_control(name, m_code, a_code))
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\nALL CONTROLS FINISHED:")
    for row in summary:
        print(f"  {row['name']:38s}: reward={row['reward']} ({row['counts'].get('pass')}/{row['counts'].get('total')}) failed_fams={len(row['failed_families'])}")


if __name__ == "__main__":
    main()
