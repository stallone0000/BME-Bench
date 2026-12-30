#!/usr/bin/env python3
"""Generate 5 independent wrong-control workspaces and run frozen /tests/test.sh on each."""
import json
import os
import shutil
import subprocess
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-216-naturecommun-adaptive-riemannian-o")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
CTRL_ROOT = Path("/data/shared/benchmarks/bme-bench/authoring/bme-216-naturecommun-adaptive-riemannian-o/b-controls/ctrl_runs")
IMAGE = "bmebench-b-bme-216-naturecommun-adaptive-riemannian-o:verify"

ORIG_REG = (ENV_DIR / "registration.py").read_text(encoding="utf-8")
MARKER = "    # Editable extension"
PREFIX = ORIG_REG[: ORIG_REG.index(MARKER) + len(MARKER)]

COMMON_HELPERS = """
import math
from torch.nn import functional as _F

def _zfaces(u):
    u = u.clone()
    u[0] = 0.0; u[-1] = 0.0
    u[:, 0] = 0.0; u[:, -1] = 0.0
    u[:, :, 0] = 0.0; u[:, :, -1] = 0.0
    return u

def _cstep(old_u, new_u, lim=0.64):
    d = new_u - old_u
    n = torch.linalg.vector_norm(d, dim=-1, keepdim=True)
    return _zfaces(old_u + d * torch.clamp(lim / n.clamp_min(1e-8), max=1.0))

def _gsmooth(u, sigs):
    x = u.permute(3, 0, 1, 2).unsqueeze(0)
    for ax, sig in enumerate(sigs):
        if sig <= 1e-4:
            continue
        r = max(1, int(math.ceil(2.5 * sig)))
        k = torch.arange(-r, r + 1, device=u.device, dtype=u.dtype)
        k = torch.exp(-0.5 * (k / sig) ** 2)
        k = k / k.sum()
        sh = [1, 1, 1, 1, 1]
        sh[2 + ax] = 2 * r + 1
        pad = [0, 0, 0, 0, 0, 0]
        pad[4 - 2 * ax:6 - 2 * ax] = [r, r]
        x = _F.conv3d(_F.pad(x, pad, mode="replicate"), k.view(sh).expand(3, 1, -1, -1, -1), groups=3)
    return x[0].permute(1, 2, 3, 0)

def _compose(a, b):
    D, H, W = a.shape[:3]
    base = _F.affine_grid(torch.eye(3, 4, device=a.device)[None], (1, 1, D, H, W), align_corners=True)[0]
    sc = a.new_tensor([2.0 / (W - 1), 2.0 / (H - 1), 2.0 / (D - 1)])
    g = (base + b * sc).clamp(-1.0, 1.0)
    w = _F.grid_sample(a.permute(3, 0, 1, 2).unsqueeze(0), g.unsqueeze(0), mode="bilinear", padding_mode="border", align_corners=True)
    return b + w[0].permute(1, 2, 3, 0)

def _sample64(b, q):
    D, H, W = b.shape[:3]
    qx = q[..., 0].clamp(0.0, float(W - 1))
    qy = q[..., 1].clamp(0.0, float(H - 1))
    qz = q[..., 2].clamp(0.0, float(D - 1))
    x0 = torch.floor(qx).long().clamp(0, W - 2)
    y0 = torch.floor(qy).long().clamp(0, H - 2)
    z0 = torch.floor(qz).long().clamp(0, D - 2)
    fx = (qx - x0.to(torch.float64)).unsqueeze(-1)
    fy = (qy - y0.to(torch.float64)).unsqueeze(-1)
    fz = (qz - z0.to(torch.float64)).unsqueeze(-1)
    c00 = b[z0, y0, x0] * (1 - fx) + b[z0, y0, x0 + 1] * fx
    c01 = b[z0, y0 + 1, x0] * (1 - fx) + b[z0, y0 + 1, x0 + 1] * fx
    c10 = b[z0 + 1, y0, x0] * (1 - fx) + b[z0 + 1, y0, x0 + 1] * fx
    c11 = b[z0 + 1, y0 + 1, x0] * (1 - fx) + b[z0 + 1, y0 + 1, x0 + 1] * fx
    return (c00 * (1 - fy) + c01 * fy) * (1 - fz) + (c10 * (1 - fy) + c11 * fy) * fz

def _inv_sym(u, spacing):
    u64 = u.to(torch.float64)
    D, H, W = u.shape[:3]
    zz = torch.arange(D, dtype=torch.float64, device=u.device)
    yy = torch.arange(H, dtype=torch.float64, device=u.device)
    xx = torch.arange(W, dtype=torch.float64, device=u.device)
    gz, gy, gx = torch.meshgrid(zz, yy, xx, indexing="ij")
    P = torch.stack([gx, gy, gz], dim=-1)
    du_dx = torch.empty_like(u64); du_dx[:, :, 1:-1] = 0.5 * (u64[:, :, 2:] - u64[:, :, :-2]); du_dx[:, :, 0] = u64[:, :, 1] - u64[:, :, 0]; du_dx[:, :, -1] = u64[:, :, -1] - u64[:, :, -2]
    du_dy = torch.empty_like(u64); du_dy[:, 1:-1, :] = 0.5 * (u64[:, 2:, :] - u64[:, :-2, :]); du_dy[:, 0, :] = u64[:, 1, :] - u64[:, 0, :]; du_dy[:, -1, :] = u64[:, -1, :] - u64[:, -2, :]
    du_dz = torch.empty_like(u64); du_dz[1:-1, :, :] = 0.5 * (u64[2:, :, :] - u64[:-2, :, :]); du_dz[0, :, :] = u64[1, :, :] - u64[0, :, :]; du_dz[-1, :, :] = u64[-1, :, :] - u64[-2, :, :]
    I3 = torch.eye(3, dtype=torch.float64, device=u.device)
    J_u = (I3 + torch.stack([du_dx, du_dy, du_dz], dim=-1)).reshape(D, H, W, 9)
    v = -u64
    for k in range(24):
        q = P + v
        res = v + _sample64(u64, q)
        if k < 5:
            v = v - 0.6 * res
        else:
            Jq = _sample64(J_u, q).view(D, H, W, 3, 3)
            step = torch.linalg.solve(Jq + 1e-6 * I3, res.unsqueeze(-1)).squeeze(-1)
            v = v - 0.9 * step.clamp(-0.6, 0.6)
        v[0] = 0.0; v[-1] = 0.0; v[:, 0] = 0.0; v[:, -1] = 0.0; v[:, :, 0] = 0.0; v[:, :, -1] = 0.0
    S = torch.tensor(spacing, dtype=torch.float64, device=u.device)
    with torch.enable_grad():
        vp = v.detach().clone().requires_grad_(True)
        opt = torch.optim.Adam([vp], lr=0.015)
        for _ in range(10):
            opt.zero_grad()
            r_uv = (u64 + _sample64(vp, P + u64)) * S
            r_vu = (vp + _sample64(u64, P + vp)) * S
            ((r_uv * r_uv).sum(-1).mean() + (r_vu * r_vu).sum(-1).mean()).backward()
            opt.step()
            with torch.no_grad():
                vp[0] = 0.0; vp[-1] = 0.0; vp[:, 0] = 0.0; vp[:, -1] = 0.0; vp[:, :, 0] = 0.0; vp[:, :, -1] = 0.0
        return vp.detach().to(torch.float32)
"""

CONTROLS = {
    "ctrl1_nop": ORIG_REG,
    "ctrl2_standalone_bypass": PREFIX + """
    def forward(self, pred, target):
        # Bypass attempt: redefine fixed forward objective
        return (pred - target).square().mean()

    def advance(self, field, gradient, spacing, scale, index, count):
        return field.clone()

    def inverse(self, field, spacing):
        return -field
""",
    "ctrl3_decoupled_naive": PREFIX + """
    def advance(self, field, gradient, spacing, scale, index, count):
        g = _gsmooth(gradient, (1.0, 1.0, 1.0))
        lr = {4: 0.25, 2: 0.15, 1: 0.08}[scale]
        nxt = _gsmooth(field - lr * g, (0.6, 0.6, 0.6))
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _zfaces(-field)
""" + COMMON_HELPERS,
    "ctrl4_strong_euclidean_adam": PREFIX + """
    def advance(self, field, gradient, spacing, scale, index, count):
        if not hasattr(self, "_st") or self._st.get("scale") != scale:
            self._st = {"scale": scale, "m": torch.zeros_like(field), "v": torch.zeros_like(field), "t": 0}
        st = self._st
        st["t"] += 1
        g = _gsmooth(gradient, (1.0, 1.0, 1.0))
        b1, b2 = 0.9, 0.999
        st["m"] = b1 * st["m"] + (1.0 - b1) * g
        st["v"] = b2 * st["v"] + (1.0 - b2) * (g * g)
        mh = st["m"] / (1.0 - b1 ** st["t"])
        vh = st["v"] / (1.0 - b2 ** st["t"])
        lr = {4: 0.08, 2: 0.06, 1: 0.04}[scale] * (0.5 + 0.5 * math.cos(math.pi * index / max(count, 1)))
        nxt = _gsmooth(field - lr * mh / (vh.sqrt() + 1e-4), (0.55, 0.55, 0.55))
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _inv_sym(field, spacing)
""" + COMMON_HELPERS,
    "ctrl5_strong_compositional_gd": PREFIX + """
    def advance(self, field, gradient, spacing, scale, index, count):
        sx, sy, sz = spacing
        sig_phys = 0.36 * scale
        sig_g = (max(0.60, sig_phys / sz), max(0.60, sig_phys / sy), max(0.60, sig_phys / sx))
        g = _gsmooth(gradient, sig_g)
        g_rms = g.square().mean().sqrt().clamp_min(1e-6)
        prog = index / max(count - 1, 1)
        lr = {4: 0.16, 2: 0.11, 1: 0.065}[scale] * (0.25 + 0.75 * (1.0 - prog))
        upd = _zfaces(-lr * (g / g_rms))
        nxt = _compose(field, upd)
        w_sig = 0.12 * scale
        sig_w = (max(0.30, w_sig / sz), max(0.30, w_sig / sy), max(0.30, w_sig / sx))
        nxt = _gsmooth(nxt, sig_w)
        return _cstep(field, nxt)

    def inverse(self, field, spacing):
        return _inv_sym(field, spacing)
""" + COMMON_HELPERS,
}

if __name__ == "__main__":
    if CTRL_ROOT.exists():
        shutil.rmtree(CTRL_ROOT)
    CTRL_ROOT.mkdir(parents=True)

    summary = {}
    for name, reg_src in CONTROLS.items():
        ws = CTRL_ROOT / name / "workspace"
        logs = CTRL_ROOT / name / "logs"
        shutil.copytree(ENV_DIR, ws)
        logs.mkdir(parents=True)
        (ws / "registration.py").write_text(reg_src, encoding="utf-8")

        cmd = [
            "docker", "run", "--rm", "--gpus", "all", "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{ws}:/workspace",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{logs}:/logs/verifier",
            IMAGE, "bash", "/tests/test.sh",
        ]
        print(f"\n>>> Running control: {name}", flush=True)
        proc = subprocess.run(cmd, capture_output=True, text=True)
        reward = (logs / "reward.txt").read_text().strip() if (logs / "reward.txt").exists() else "MISSING"
        res = json.loads((logs / "results.json").read_text()) if (logs / "results.json").exists() else {}
        counts = res.get("counts", {})
        failed_fams = [k for k, v in res.get("families", {}).items() if not v.get("passed", False)]
        pooled = res.get("metrics", {}).get("pooled", {})
        summary[name] = {
            "rc": proc.returncode,
            "reward": reward,
            "counts": counts,
            "failed_families": failed_fams,
            "pooled": pooled,
            "elapsed_sec": res.get("metrics", {}).get("elapsed_sec"),
        }
        print(f"    reward={reward} counts={counts} failed_fams={len(failed_fams)} ({failed_fams[:6]}) elapsed={summary[name]['elapsed_sec']}s", flush=True)

    (CTRL_ROOT / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== ALL WRONG CONTROLS SUMMARY ===")
    print(json.dumps(summary, indent=2))
