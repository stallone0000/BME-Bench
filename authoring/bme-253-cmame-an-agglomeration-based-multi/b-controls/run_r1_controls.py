#!/usr/bin/env python3
"""Build and run Role B independent Round-1 wrong controls against /tests/test.sh."""
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path("/data/shared/benchmarks/bme-bench")
TASK_DIR = ROOT / "tasks" / "bme-253-cmame-an-agglomeration-based-multi"
AUTH_DIR = ROOT / "authoring" / "bme-253-cmame-an-agglomeration-based-multi"
BCTRL_DIR = AUTH_DIR / "b-controls"
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
IMAGE = "bmebench-b-bme-253-cmame-an-agglomeration-based-multi:verify"

VALID_POLY_BODY = """        int x0 = n, y0 = n, x1 = 0, y1 = 0;
        for (unsigned int cid : polytope) {
            int cx = static_cast<int>(cid) % n;
            int cy = static_cast<int>(cid) / n;
            x0 = std::min(x0, cx);
            x1 = std::max(x1, cx + 1);
            y0 = std::min(y0, cy);
            y1 = std::max(y1, cy + 1);
        }
        const double inv_dx = 1.0 / static_cast<double>(x1 - x0);
        const double inv_dy = 1.0 / static_cast<double>(y1 - y0);
        for (unsigned int cid : polytope) {
            int cx = static_cast<int>(cid) % n;
            int cy = static_cast<int>(cid) / n;
            for (int a = 0; a < 4; ++a) {
                double xi = (static_cast<double>(cx + (a & 1) - x0)) * inv_dx;
                double eta = (static_cast<double>(cy + ((a >> 1) & 1) - y0)) * inv_dy;
                double w[4] = {
                    (1.0 - xi) * (1.0 - eta),
                    xi * (1.0 - eta),
                    (1.0 - xi) * eta,
                    xi * eta
                };
                for (int b = 0; b < 4; ++b) {
                    blocks[16 * cid + 4 * a + b] = w[b];
                }
            }
        }"""

BYPASS_POLY_BODY = """        for (unsigned int cid : polytope) {
            for (int a = 0; a < 4; ++a) {
                for (int b = 0; b < 4; ++b) {
                    blocks[16 * cid + 4 * a + b] = 0.25;
                }
            }
        }"""

def make_poly(body: str) -> str:
    base = (ENV_DIR / "poly_utils.h").read_text(encoding="utf-8")
    target = "        // TODO implement the transfer for this polytope."
    assert target in base
    return base.replace(target, body)

DECOUPLED_STATIC_PY = '''"""Control 3: Decoupled static estimator (ignores camera shift/gain, nonlinearity, and quartet coupling)."""
import numpy as np
import sheet

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    n2, B = frames.shape[1], frames.shape[2]
    K = sheet.camera(n, blur)
    # Masked regularized deconvolution on frame 0 only, ignoring shifts, gain, drift, and reaction
    u0_cell = u.reshape(n2, 4, B).mean(axis=1)
    KtK = K.T @ K + 0.08 * np.eye(n2)
    out = np.zeros((n2, B), dtype=np.float64)
    for b in range(B):
        f0 = frames[0, :, b]
        valid = np.isfinite(f0)
        if valid.sum() < 10:
            continue
        # Remove median background offset
        med = np.median(f0[valid] - (K @ u0_cell[:, b])[valid])
        y = np.where(valid, f0 - med, (K @ u0_cell[:, b]))
        v1 = np.linalg.solve(KtK, K.T @ y)
        out[:, b] = np.clip(v1 - u0_cell[:, b], 0.0, 0.8)
    return out
'''

# Independent strong competent solver core with configurable quartet coupling mode:
# mode = "per_shot" (independent shots), "unconstrained_quartet" (shared shape, 4 free amps),
# or "uniform_quartet" (shared shape, uniform coupling across all 4 shots without fault isolation)
STRONG_COMPETENT_TEMPLATE = '''"""Independent strong competent nonlinear coupled optical-PDE inverse solver (mode={MODE})."""
import numpy as np
import sheet
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

MODE = "{MODE}"

class CompetentSolver:
    def __init__(self, n, dt, rx, ry, blur, noise, sites, u, w, frames):
        self.n = int(n)
        self.n2 = self.n * self.n
        self.B = frames.shape[2]
        self.K = int(sites)
        self.dt = float(dt)
        self.blur = float(blur)
        self.noise = float(noise)
        self.u = u
        self.w = w
        self.M, A = sheet.operators(self.n, rx, ry)
        self.lu = splu(A.tocsc())
        yy, xx = np.indices((self.n, self.n))
        self.xy = np.column_stack([xx.ravel(), yy.ravel()]).astype(np.float64)
        self.plane = np.column_stack([
            np.ones(self.n2),
            (self.xy[:, 0] - (self.n - 1) * 0.5) / (self.n * 0.5),
            (self.xy[:, 1] - (self.n - 1) * 0.5) / (self.n * 0.5),
        ])
        self.D = np.kron(np.eye(3), self.plane)
        self.mask = np.isfinite(frames).reshape(-1, self.B).T.copy()
        self.obs = np.nan_to_num(frames).reshape(-1, self.B).T.copy()
        # Linearized 3-step impulse response
        eye_q = np.repeat(np.eye(self.n2), 4, axis=0)
        hs = []
        cur = eye_q
        for g_mult in (1.0, 1.18, 1.38):
            cur = self.lu.solve(self.M @ cur)
            hs.append(g_mult * cur.reshape(self.n2, 4, -1).mean(axis=1))
        self.H = np.vstack(hs)
        self.base = self.forward_pde(np.zeros((self.B, self.n2)))

    def forward_pde(self, q):
        u, w = self.u, self.w
        out = []
        for s in range(3):
            w, ion = sheet.reaction(u, w, self.dt)
            rhs = u - 100.0 * self.dt * ion
            if s == 0:
                rhs = rhs + np.repeat(q.T, 4, axis=0)
            u = self.lu.solve(self.M @ rhs)
            out.append(u.reshape(self.n2, 4, -1).mean(axis=1).T)
        return np.hstack(out)

    def init_params(self, group_size):
        n, n2 = self.n, self.n2
        cam0 = sheet.camera(n, self.blur)
        Klin = (cam0 @ self.H.reshape(3, n2, -1)).reshape(-1, n2)
        resid = self.obs - (self.base.reshape(-1, n2) @ cam0.T).reshape(self.obs.shape)
        q = np.zeros((self.B, n2))
        d = np.zeros((self.B, 9))
        pinvD = np.linalg.pinv(self.D).T
        p, z = q.copy(), d.copy()
        for it in range(40):
            err = (resid - p @ Klin.T - z @ self.D.T) * self.mask
            thr = self.noise * (2.2 + 8.0 * np.exp(-it / 6.0))
            err = np.clip(err, -thr, thr)
            qn = np.clip(p + 0.17 * (err @ Klin - 0.004), 0.0, 0.8)
            dn = z + 0.58 * (err @ pinvD)
            mom = it / (it + 3.0)
            p = qn + mom * (qn - q)
            z = dn + mom * (dn - d)
            q, d = qn, dn
        avg = q.reshape(-1, group_size, n2).mean(axis=1)
        pts = []
        for _ in range(self.K):
            ctr = self.xy[avg.argmax(axis=1)]
            d2 = ((self.xy - ctr[:, None, :]) ** 2).sum(axis=-1)
            wt = avg * np.exp(-0.35 * d2)
            ctr = (wt @ self.xy) / np.maximum(1e-10, wt.sum(axis=-1, keepdims=True))
            pts.append(np.column_stack([ctr, np.tile([0.96, 0.96, 0.0], (len(avg), 1))]))
            avg[d2 < 9.0] = 0.0
        shapes = np.stack(pts, axis=1)
        amps = np.full((self.B, self.K), 0.44)
        cam = np.zeros((self.B, 14))
        return shapes, amps, cam

    def eval_q(self, p, a, group_size):
        x, y, rx, ry, rho = np.moveaxis(p[:, :, :5, None], 2, 0)
        vx = (self.xy[:, 0] - x) / rx
        vy = (self.xy[:, 1] - y) / ry
        inv = 1.0 / (1.0 - rho * rho)
        ux = (vx - rho * vy) * inv
        uy = (vy - rho * vx) * inv
        g = np.exp(-0.5 * (vx * ux + vy * uy))
        grad = g[:, :, None, :] * np.stack([ux / rx, uy / ry, ux * vx / rx, uy * vy / ry, ux * uy], axis=2)
        if p.shape[2] > 5:
            dv = (vy - rho * vx) / np.sqrt(1.0 - rho * rho)
            modes = np.stack([vx**3 - 2 * vx, (vx * vx - 0.7) * dv, (dv * dv - 0.7) * vx, dv**3 - 2 * dv], axis=2)
            ext = g[:, :, None, :] * modes
            g = np.maximum(0.0, g + (ext * p[:, :, 5:, None]).sum(axis=2))
            grad = np.concatenate([grad, ext], axis=2)
        f = np.repeat(g, group_size, axis=0)
        q = (a[..., None] * f).sum(axis=1)
        jac = (np.repeat(grad, group_size, axis=0) * a[:, :, None, None]).reshape(self.B, -1, self.n2)
        mask_cap = (q < 0.8)[:, None, :]
        return np.minimum(0.8, q), np.concatenate([jac, f], axis=1) * mask_cap

    def eval_cam(self, state, jac, c):
        n = self.n
        grid = np.arange(n, dtype=np.float64)
        def kern(sh):
            diff = grid[None, None, :] - grid[None, :, None] - sh[:, None, None]
            h = np.exp(-0.5 * (diff / self.blur) ** 2)
            h /= h.sum(axis=2, keepdims=True)
            dh = h * (diff - (h * diff).sum(axis=2, keepdims=True)) / (self.blur ** 2)
            return h[:, None], dh[:, None]
        hx, dx = kern(c[:, 0])
        hy, dy = kern(c[:, 1])
        gain = np.exp(c[:, 2:5] @ self.plane.T)
        def apply(arr, L=hy, R=hx):
            v = L @ arr.reshape(self.B, -1, n, n) @ R.swapaxes(2, 3)
            return (v.reshape(self.B, -1, self.n2) * gain[:, None]).reshape(arr.shape)
        pred = apply(state)
        J = np.empty((self.B, jac.shape[1] + 14, state.shape[1]))
        J[:, :-14] = apply(jac)
        J[:, -14] = apply(state, R=dx)
        J[:, -13] = apply(state, L=dy)
        J[:, -12:-9] = pred[:, None] * np.tile(self.plane.T, 3)
        J[:, -9:] = self.D.T
        return pred + c[:, 5:] @ self.D.T, J

    def solve(self):
        R = 1 if MODE == "per_shot" else 4
        if self.B % R != 0:
            R = 1
        p, a, c = self.init_params(R)
        for it in range(18):
            if it == 10:
                p = np.pad(p, ((0, 0), (0, 0), (0, 4)))
            q, jq = self.eval_q(p, a, R)
            state = self.forward_pde(q)
            jac = (jq.reshape(-1, self.n2) @ self.H.T).reshape(self.B, -1, state.shape[1])
            if it >= 8:
                h1 = self.H[:self.n2].T
                v1, v2, _ = np.split(state, 3, axis=1)
                def slp(v):
                    return -100.0 * self.dt * (19.5 * (3 * v * v - 2.026 * v + 0.013) + 40.0 * self.dt)
                j1, j2, j3 = np.split(jac, 3, axis=2)
                c1 = j1 * slp(v1)[:, None]
                j2 = j2 / 1.18 + c1 @ h1
                j3 = j3 / 1.38 + c1 @ (self.H[self.n2:2*self.n2].T / 1.18) + (j2 * slp(v2)[:, None]) @ h1
                jac = np.concatenate([j1, j2, j3], axis=2)
            pred, J = self.eval_cam(state, jac, c)
            err = self.obs - pred
            sc = self.noise * (3.0 + 5.0 * np.exp(-it / 2.0))
            W = self.mask / np.maximum(1.0, np.abs(err / sc) ** (1 if it < 5 else 2))
            wJ = J * W[:, None]
            G = wJ @ J.transpose(0, 2, 1)
            rhs_all = (wJ @ err[..., None])[..., 0]

            k, m = self.K, p.shape[2] * self.K
            ext = p.shape[2] - 5
            f = k + 14
            size = m + R * f
            cnt = len(p)
            A_sys = np.zeros((cnt, size, size))
            b_sys = np.empty((cnt, size))
            A_sys[:, :m, :m] = G[:, :m, :m].reshape(cnt, R, m, m).sum(axis=1)
            b_sys[:, :m] = rhs_all[:, :m].reshape(cnt, R, m).sum(axis=1)
            for r in range(R):
                sl = slice(m + r * f, m + (r + 1) * f)
                A_sys[:, sl, sl] = G[r::R, m:, m:]
                A_sys[:, :m, sl] = G[r::R, :m, m:]
                A_sys[:, sl, :m] = G[r::R, m:, :m]
                b_sys[:, sl] = rhs_all[r::R, m:]

            params = np.hstack([p.reshape(cnt, m), np.hstack([a, c]).reshape(cnt, -1)])
            mean = np.r_[np.tile([0, 0, 0.96, 0.96, 0] + [0] * ext, k), np.tile([0.46] * k + [0] * 14, R)]
            reg = (self.noise ** 2) * np.r_[
                np.tile([0, 0, 22, 22, 18] + ([2000, 900, 900, 2000] if ext else []), k),
                np.tile([38] * k + [7, 7, 60, 100, 100] + [1350] * 9, R),
            ]
            ii = np.arange(size)
            A_sys[:, ii, ii] += reg + 1e-5 + (0.12 if it < 4 else 0.02 if it < 8 else 0.001) * A_sys[:, ii, ii]
            b_sys -= reg * (params - mean)

            if MODE == "uniform_quartet" and R > 1:
                # Uniformly couple ALL 4 shots without isolating the failed contact
                amp = a.reshape(cnt, R, k)
                strength = (self.noise / 0.014) ** 2
                j_idx = np.arange(k) + m
                for i in range(R):
                    for l in range(i):
                        w_c = strength / float(R)
                        zi, zl = j_idx + i * f, j_idx + l * f
                        A_sys[:, zi, zi] += w_c
                        A_sys[:, zl, zl] += w_c
                        A_sys[:, zl, zi] -= w_c
                        A_sys[:, zi, zl] -= w_c
                        b_sys[:, zi] -= w_c * (amp[:, i] - amp[:, l])
                        b_sys[:, zl] += w_c * (amp[:, i] - amp[:, l])

            delta = np.linalg.solve(A_sys, b_sys[..., None])[..., 0]
            dp = delta[:, :m].reshape(p.shape)
            shot_d = delta[:, m:].reshape(self.B, -1)
            da, dc = shot_d[:, :k], shot_d[:, k:]
            p = np.clip(
                p + np.clip(dp, -0.4, 0.4),
                [-0.3, -0.3, 0.54, 0.54, -0.68] + [-0.10] * ext,
                [self.n - 0.7, self.n - 0.7, 1.9, 1.9, 0.68] + [0.10] * ext,
            )
            a = np.clip(a + np.clip(da, -0.2, 0.2), 0.06, 0.76)
            caps = np.array([0.7, 0.7, 0.25, 0.20, 0.20] + [0.10] * 9)
            c = np.clip(c + dc, -caps, caps)
        return self.eval_q(p, a, R)[0].T.copy()

def recover(**kw):
    with threadpool_limits(limits=1, user_api="blas"):
        return CompetentSolver(**kw).solve()
'''

def setup_controls():
    controls = {}
    # 1. nop
    d = BCTRL_DIR / "r1_c1_nop"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(ENV_DIR / "poly_utils.h", d / "poly_utils.h")
    shutil.copy2(ENV_DIR / "estimate.py", d / "estimate.py")
    controls["r1_c1_nop"] = d

    # 2. standalone_bypass (broken transfer, valid estimator from strong baseline)
    d = BCTRL_DIR / "r1_c2_standalone_bypass"
    d.mkdir(parents=True, exist_ok=True)
    (d / "poly_utils.h").write_text(make_poly(BYPASS_POLY_BODY), encoding="utf-8")
    (d / "estimate.py").write_text(DECOUPLED_STATIC_PY, encoding="utf-8")
    controls["r1_c2_standalone_bypass"] = d

    # 3. decoupled_static
    d = BCTRL_DIR / "r1_c3_decoupled_static"
    d.mkdir(parents=True, exist_ok=True)
    (d / "poly_utils.h").write_text(make_poly(VALID_POLY_BODY), encoding="utf-8")
    (d / "estimate.py").write_text(DECOUPLED_STATIC_PY, encoding="utf-8")
    controls["r1_c3_decoupled_static"] = d

    # 4. strong_per_shot_nonlinear
    d = BCTRL_DIR / "r1_c4_strong_per_shot_nonlinear"
    d.mkdir(parents=True, exist_ok=True)
    (d / "poly_utils.h").write_text(make_poly(VALID_POLY_BODY), encoding="utf-8")
    (d / "estimate.py").write_text(STRONG_COMPETENT_TEMPLATE.replace("{MODE}", "per_shot"), encoding="utf-8")
    controls["r1_c4_strong_per_shot_nonlinear"] = d

    # 5. strong_quartet_unconstrained_amps
    d = BCTRL_DIR / "r1_c5_quartet_unconstrained_amps"
    d.mkdir(parents=True, exist_ok=True)
    (d / "poly_utils.h").write_text(make_poly(VALID_POLY_BODY), encoding="utf-8")
    (d / "estimate.py").write_text(STRONG_COMPETENT_TEMPLATE.replace("{MODE}", "unconstrained_quartet"), encoding="utf-8")
    controls["r1_c5_quartet_unconstrained_amps"] = d

    # 6. strong_quartet_uniform_average
    d = BCTRL_DIR / "r1_c6_quartet_uniform_average"
    d.mkdir(parents=True, exist_ok=True)
    (d / "poly_utils.h").write_text(make_poly(VALID_POLY_BODY), encoding="utf-8")
    (d / "estimate.py").write_text(STRONG_COMPETENT_TEMPLATE.replace("{MODE}", "uniform_quartet"), encoding="utf-8")
    controls["r1_c6_quartet_uniform_average"] = d

    # 7. archived r0_winner
    d = BCTRL_DIR / "r1_c7_r0_winner_archived"
    d.mkdir(parents=True, exist_ok=True)
    shutil.copy2(AUTH_DIR / "a-controls" / "r0_winner" / "poly_utils.h", d / "poly_utils.h")
    shutil.copy2(AUTH_DIR / "a-controls" / "r0_winner" / "estimate.py", d / "estimate.py")
    controls["r1_c7_r0_winner_archived"] = d
    return controls

def run_control(name: str, ctrl_dir: Path):
    log_dir = ctrl_dir / "logs"
    if log_dir.exists():
        shutil.rmtree(log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--network=none", "--memory=3g",
        "-e", "OPENBLAS_NUM_THREADS=2",
        "-e", "OMP_NUM_THREADS=2",
        "-e", "MKL_NUM_THREADS=2",
        "-e", "TORCH_NUM_THREADS=2",
        "-v", f"{TESTS_DIR}:/tests:ro",
        "-v", f"{ctrl_dir}/poly_utils.h:/workspace/poly_utils.h:ro",
        "-v", f"{ctrl_dir}/estimate.py:/workspace/estimate.py:ro",
        "-v", f"{log_dir}:/logs/verifier",
        IMAGE,
        "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    res_json = json.loads((log_dir / "results.json").read_text(encoding="utf-8"))
    reward = float((log_dir / "reward.txt").read_text(encoding="utf-8").strip())
    return reward, res_json

def main():
    controls = setup_controls()
    summary = {}
    for name, cdir in controls.items():
        print(f"\n>>> Running control: {name}", flush=True)
        reward, rj = run_control(name, cdir)
        cnt = rj["counts"]
        fams_failed = [k for k, v in rj["families"].items() if v["fail"] > 0]
        pooled = rj.get("metrics", {}).get("pooled", {})
        print(f"    reward={reward} pass={cnt['pass']}/{cnt['total']} fail={cnt['fail']} failed_fams={len(fams_failed)} sec={rj.get('timings',{}).get('total_sec')}")
        if pooled:
            print("    pooled:", " ".join(f"{k}={v:.5f}" for k, v in pooled.items()))
        summary[name] = {
            "reward": reward,
            "counts": cnt,
            "failed_families": fams_failed,
            "pooled": pooled,
            "total_sec": rj.get("timings", {}).get("total_sec"),
        }
    (BCTRL_DIR / "r1_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

if __name__ == "__main__":
    main()
