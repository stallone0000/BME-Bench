#!/usr/bin/env python3
"""Run 6 independent Round-2 discrimination controls against frozen tests/test.sh."""

import json
import shutil
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-253-cmame-an-agglomeration-based-multi")
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
AUTHOR_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-253-cmame-an-agglomeration-based-multi")
R2_CTRL_DIR = AUTHOR_DIR / "b-controls" / "r2"
R1_WINNER_DIR = AUTHOR_DIR / "a-controls" / "r1_winner"
IMAGE = "bmebench-b-bme-253-cmame-an-agglomeration-based-multi:verify"


def make_exact_poly_utils() -> str:
    src = (ENV_DIR / "poly_utils.h").read_text(encoding="utf-8")
    body = """        int xmin = n, ymin = n, xmax = 0, ymax = 0;
        for (auto id : polytope) {
            int cx = static_cast<int>(id) % n;
            int cy = static_cast<int>(id) / n;
            xmin = std::min(xmin, cx);
            xmax = std::max(xmax, cx + 1);
            ymin = std::min(ymin, cy);
            ymax = std::max(ymax, cy + 1);
        }
        double inv_dx = 1.0 / static_cast<double>(xmax - xmin);
        double inv_dy = 1.0 / static_cast<double>(ymax - ymin);
        for (auto id : polytope) {
            int cx = static_cast<int>(id) % n;
            int cy = static_cast<int>(id) / n;
            for (int a = 0; a < 4; ++a) {
                double xi = (cx + (a & 1) - xmin) * inv_dx;
                double eta = (cy + ((a >> 1) & 1) - ymin) * inv_dy;
                blocks[16 * id + 4 * a + 0] = (1.0 - xi) * (1.0 - eta);
                blocks[16 * id + 4 * a + 1] = xi * (1.0 - eta);
                blocks[16 * id + 4 * a + 2] = (1.0 - xi) * eta;
                blocks[16 * id + 4 * a + 3] = xi * eta;
            }
        }"""
    assert "// TODO implement the transfer for this polytope." in src
    return src.replace("        // TODO implement the transfer for this polytope.", body)


def make_bypass_poly_utils() -> str:
    # Modifies partition(n) to bypass R-tree AND writes uniform 0.25 blocks
    src = (ENV_DIR / "poly_utils.h").read_text(encoding="utf-8")
    old_part = """inline auto partition(int n) {
    std::vector<Entry> boxes;
    for(int j=0;j<n;j++)
        for(int i=0;i<n;i++)
            boxes.emplace_back(Box(Point(i,j),Point(i+1,j+1)),j*n+i);
    Tree tree(boxes);
    // Collect internal nodes just above leaf pages.
    boost::geometry::index::detail::rtree::utilities::view<Tree> view(tree);
    return extract_children_of_level(tree,view.depth()-1).second;
}"""
    new_part = """inline auto partition(int n) {
    std::vector<std::vector<unsigned int>> groups(1);
    for (int i = 0; i < n * n; ++i) groups[0].push_back(i);
    return groups;
}"""
    assert old_part in src
    src = src.replace(old_part, new_part)
    src = src.replace(
        "        // TODO implement the transfer for this polytope.",
        "        for (auto id : polytope) for (int k = 0; k < 16; ++k) blocks[16 * id + k] = 0.25;",
    )
    return src


EST_BYPASS = """import numpy as np

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    b = frames.shape[2]
    med = np.nanmedian(frames, axis=0)
    med = np.nan_to_num(med, nan=0.0)
    return np.clip(med, 0.0, 0.8).astype(np.float64)
"""


EST_DECOUPLED_STATIC = """import numpy as np
import sheet
from scipy.sparse.linalg import splu

def recover(n, dt, rx, ry, blur, noise, sites, u, w, frames):
    b = frames.shape[2]
    M, A = sheet.operators(n, rx, ry)
    lu = splu(A.tocsc())
    # Linearized impulse response
    E = np.repeat(np.eye(n * n), 4, axis=0)
    H_list = []
    h = E
    for _ in range(3):
        h = lu.solve(M @ h)
        H_list.append(h.reshape(n * n, 4, n * n).mean(axis=1))
    K0 = sheet.camera(n, blur)
    K = np.vstack([K0 @ H for H in H_list])  # (3*n*n, n*n)

    # Zero-dose nonlinear baseline
    u_cur, w_cur = u.copy(), w.copy()
    base = []
    for _ in range(3):
        w_cur, ion = sheet.reaction(u_cur, w_cur, dt)
        u_cur = lu.solve(M @ (u_cur - 100.0 * dt * ion))
        base.append(K0 @ u_cur.reshape(n * n, 4, b).mean(axis=1))
    base = np.vstack(base).T  # (b, 3*n*n)

    y_idx, x_idx = np.indices((n, n)).reshape(2, -1)
    plane = np.column_stack([np.ones(n * n), (x_idx - (n - 1) / 2) / (n / 2), (y_idx - (n - 1) / 2) / (n / 2)])
    D = np.kron(np.eye(3), plane)
    proj = np.linalg.pinv(D).T

    obs = np.nan_to_num(frames).reshape(-1, b).T
    good = np.isfinite(frames).reshape(-1, b).T.astype(np.float64)
    data = obs - base

    q = np.zeros((b, n * n), dtype=np.float64)
    d = np.zeros((b, 9), dtype=np.float64)
    p, z = q.copy(), d.copy()
    for it in range(60):
        res = (data - p @ K.T - z @ D.T) * good
        clip = noise * (2.5 + 6.0 * np.exp(-it / 8.0))
        res = np.clip(res, -clip, clip)
        qn = np.clip(p + 0.16 * (res @ K - 0.004 * p), 0.0, 0.8)
        dn = z + 0.55 * (res @ proj)
        beta = it / (it + 3.0)
        p = qn + beta * (qn - q)
        z = dn + beta * (dn - d)
        q, d = qn, dn
    return q.T.copy()
"""


# Strong competent baseline template: full nonlinear 3-step DG replay + moving camera (s,a) + shutter lambda +
# gain plane c + background planes d_f + explicit shadow T_j vs pacing loss + shared elliptical Gaussians.
# mode='clamped_intact': clamps 3 intact shots to shared nominal amplitude (no fluctuation recovery, no shoulder).
# mode='unconstrained': leaves per-shot amplitudes free without intact cross-coupling shrinkage (no shoulder).
def make_strong_competent(mode: str) -> str:
    return f"""import numpy as np
import sheet
from scipy.sparse.linalg import splu
from threadpoolctl import threadpool_limits

MODE = {mode!r}

class StrongJointSolver:
    repeat = 4

    def __init__(self, n, dt, rx, ry, blur, noise, sites, u, w, frames):
        self.n, self.dt, self.rx, self.ry = n, dt, rx, ry
        self.blur, self.s, self.k = blur, noise, sites
        self.u, self.w = u, w
        self.b = frames.shape[2]
        self.M, A = sheet.operators(n, rx, ry)
        self.lu = splu(A.tocsc())
        y, x = np.indices((n, n)).reshape(2, -1)
        self.xy = np.column_stack([x, y]).astype(float)
        self.plane = np.column_stack([np.ones(n * n), (self.xy - (n - 1) / 2) / (n / 2)])
        self.D = np.kron(np.eye(3), self.plane)
        self.good = np.isfinite(frames).reshape(-1, self.b).T.copy()
        self.obs = np.nan_to_num(frames).reshape(-1, self.b).T.copy()
        h = np.repeat(np.eye(n * n), 4, axis=0)
        kernels = []
        for gain in (1.0, 1.18, 1.38):
            h = self.lu.solve(self.M @ h)
            kernels.append(gain * h.reshape(n * n, 4, -1).mean(1))
        self.H = np.vstack(kernels).astype(np.float32)
        self.initial = u.reshape(n * n, 4, -1).mean(1).T
        self.time = np.arange(-1.0, 2.0)
        self.base = self.predict(np.zeros((self.b, n * n)))

    def predict(self, q):
        u, w = self.u, self.w
        frames = []
        for i in range(3):
            w, ion = sheet.reaction(u, w, self.dt)
            v = u - 100.0 * self.dt * ion
            if i == 0:
                v = v + np.repeat(q.T, 4, axis=0)
            u = self.lu.solve(self.M @ v)
            frames.append(u.reshape(self.n ** 2, 4, -1).mean(1).T)
        return np.hstack(frames)

    def init_params(self):
        n = self.n
        h = sheet.camera(n, self.blur)
        K = (h @ self.H.reshape(3, n * n, -1)).reshape(-1, n * n)
        data = self.obs - (self.base.reshape(-1, n * n) @ h.T).reshape(self.obs.shape)
        q = np.zeros((self.b, n * n))
        d = np.zeros((self.b, 9))
        proj = np.linalg.pinv(self.D).T
        p, z = q, d
        for i in range(40):
            e = (data - p @ K.T - z @ self.D.T) * self.good
            c = self.s * (2.5 + 8.0 * np.exp(-i / 6.0))
            e = np.clip(e, -c, c)
            qn = np.clip(p + 0.18 * (e @ K - 0.004), 0.0, 0.8)
            dn = z + 0.60 * (e @ proj)
            beta = i / (i + 3.0)
            p, z = qn + beta * (qn - q), dn + beta * (dn - d)
            q, d = qn, dn
        rem = q.reshape(-1, self.repeat, n * n).mean(1)
        pts = []
        for _ in range(self.k):
            ctr = self.xy[rem.argmax(axis=1)]
            rr = ((self.xy - ctr[:, None]) ** 2).sum(-1)
            wt = rem * np.exp(-0.35 * rr)
            ctr = wt @ self.xy / np.maximum(1e-10, wt.sum(-1, keepdims=True))
            pts.append(np.column_stack([ctr, np.tile([0.95, 0.95, 0.0], (len(rem), 1))]))
            rem[rr < 9.0] = 0.0
        shape = np.stack(pts, axis=1)
        cam = np.zeros((self.b, 17 + self.k))
        cam[:, 7] = 0.24
        return shape, np.full((self.b, self.k), 0.45), cam

    def density(self, p, a):
        x, y, r, s, t = np.moveaxis(p[:, :, :5, None], 2, 0)
        v = (self.xy[:, 0] - x) / r
        z = (self.xy[:, 1] - y) / s
        u = (v - t * z) / (1.0 - t * t)
        w = (z - t * v) / (1.0 - t * t)
        g = np.exp(-0.5 * (v * u + z * w))
        grad = g[:, :, None, :] * np.stack([u / r, w / s, u * v / r, w * z / s, u * w], axis=2)
        f = np.repeat(g, self.repeat, axis=0)
        q = (a[..., None] * f).sum(1)
        jac = (np.repeat(grad, self.repeat, axis=0) * a[:, :, None, None]).reshape(self.b, -1, self.n ** 2)
        return np.minimum(0.8, q), np.concatenate([jac, f], axis=1) * (q < 0.8)[:, None, :]

    def camera(self, state, jac, c, p):
        n, b = self.n, self.b
        def kernel(shift):
            v = np.arange(n)
            d = v[None, None, None, :] - v[None, None, :, None] - shift[:, :, None, None]
            h = np.exp(-0.5 * (d / self.blur) ** 2)
            h /= h.sum(3, keepdims=True)
            return h[:, None], (h * (d - (h * d).sum(3, keepdims=True)) / self.blur ** 2)[:, None]
        hx, dx = kernel(c[:, 0, None] + self.time * c[:, 5, None])
        hy, dy = kernel(c[:, 1, None] + self.time * c[:, 6, None])
        gain = np.exp(c[:, 2:5] @ self.plane.T)
        def image(values, left=hy, right=hx):
            out = left @ values.reshape(b, -1, 3, n, n) @ right.swapaxes(-2, -1)
            return (out.reshape(b, -1, 3, n * n) * gain[:, None, None]).reshape(values.shape)
        sep = self.xy[None, None] - p[:, :, None, :2]
        patch = np.repeat(np.exp(-np.sum(sep ** 2, axis=-1) / 8.0), 4, axis=0)
        trans = 1.0 - (patch * c[:, 8:-9, None]).sum(1)
        v = state.reshape(b, 3, -1)
        diff = np.concatenate([self.initial[:, None], v[:, :2]], axis=1) - v
        raw = v + c[:, 7, None, None] * diff
        light = (raw * trans[:, None]).reshape(b, -1)
        pred = image(light)
        J = np.empty((b, jac.shape[1] + c.shape[1], 3 * n * n), dtype=np.float32)
        tail = J[:, jac.shape[1]:]
        j = jac.reshape(b, -1, 3, n * n)
        j[:, :, 1:] = j[:, :, 1:] * (1.0 - c[:, None, None, 7, None]) + j[:, :, :2] * c[:, None, None, 7, None]
        j[:, :, 0] *= 1.0 - c[:, None, 7, None]
        j *= trans[:, None, None]
        val = hy.astype("f") @ j.reshape(b, -1, 3, n, n) @ hx.astype("f").swapaxes(-2, -1)
        J[:, :jac.shape[1]] = (val.reshape(b, -1, 3, n * n) * gain[:, None, None]).reshape(jac.shape)
        tail[:, 0] = image(light, right=dx)
        tail[:, 1] = image(light, left=dy)
        tail[:, 2:5] = pred[:, None] * np.tile(self.plane.T, 3)
        tail[:, 5:7] = tail[:, :2] * np.repeat(self.time, n * n)
        tail[:, 7] = image((diff * trans[:, None]).reshape(b, -1))
        tail[:, 8:-9] = image((-raw[:, None] * patch[:, :, None]).reshape(b, self.k, -1))
        tail[:, -9:] = self.D.T
        return pred + c[:, -9:] @ self.D.T, J

    def solve_step(self, G, h, p, a, c, it):
        k, m, R = self.k, 5 * self.k, self.repeat
        f = k + c.shape[1]
        size = m + R * f
        count = len(p)
        A = np.zeros((count, size, size))
        b = np.empty((count, size))
        A[:, :m, :m] = G[:, :m, :m].reshape(count, R, m, m).sum(1)
        b[:, :m] = h[:, :m].reshape(count, R, m).sum(1)
        for r in range(R):
            sl = slice(m + r * f, m + (r + 1) * f)
            A[:, sl, sl] = G[r::R, m:, m:]
            A[:, :m, sl] = G[r::R, :m, m:]
            A[:, sl, :m] = G[r::R, m:, :m]
            b[:, sl] = h[r::R, m:]
        params = np.hstack([p.reshape(count, m), np.hstack([a, c]).reshape(count, -1)])
        mean = np.r_[np.tile([0, 0, 0.97, 0.97, 0], k), np.tile([0.46] * k + [0] * 7 + [0.245] + [0] * (k + 9), R)]
        reg = (self.s ** 2) * np.r_[np.tile([0, 0, 20, 20, 16], k), np.tile([30] * k + [7, 7, 60, 100, 100, 18, 18, 32] + [14] * k + [1900] * 9, R)]
        ii = np.arange(size)
        A[:, ii, ii] += reg + 1e-5 + (0.12 if it < 4 else 0.02 if it < 8 else 0.002) * A[:, ii, ii]
        b -= reg * (params - mean)

        dark = c[:, 8:-9].reshape(count, R, k)
        row = np.arange(count)
        if it >= 6:
            active = np.zeros_like(dark)
            sh = dark.reshape(count, -1).argmax(1)
            active.reshape(count, -1)[row, sh] = 1.0
            select = (np.arange(R) != (sh // k)[:, None])
            idx = m + k + 8 + np.arange(k)[None, :] + np.arange(R)[:, None] * f
            weight = (1.0 - active) * 12.0
            A[:, idx, idx] += weight
            b[:, idx] -= weight * dark

        if MODE == "clamped_intact" and it >= 6:
            # Strong rigid coupling forcing all 3 intact shots to identical nominal amplitude (ignores ±2-3% fluctuations)
            amp = a.reshape(count, R, k)
            residual = np.where(select[:, :, None], (amp - amp.mean(1, keepdims=True)) / np.maximum(0.05, amp.mean(1, keepdims=True)), 1.0)
            intact = np.ones_like(amp)
            intact.reshape(count, -1)[row, residual.reshape(count, -1).argmin(1)] = 0.0
            strength = 500.0
            j = np.arange(k) + m
            for i in range(R):
                for l in range(i):
                    w = strength * intact[:, i] * intact[:, l] / np.maximum(1.0, intact.sum(1))
                    z = j + i * f
                    y = j + l * f
                    A[:, z, z] += w
                    A[:, y, y] += w
                    A[:, y, z] -= w
                    A[:, z, y] -= w
                    b[:, z] -= w * (amp[:, i] - amp[:, l])
                    b[:, y] += w * (amp[:, i] - amp[:, l])

        delta = np.linalg.solve(A, b[..., None])[..., 0]
        shot = delta[:, m:].reshape(self.b, -1)
        return delta[:, :m].reshape(p.shape), shot[:, :k], shot[:, k:]

    def fit(self):
        p, a, c = self.init_params()
        for it in range(16):
            q, j = self.density(p, a)
            state = self.predict(q)
            jac = (j.astype("f").reshape(-1, self.n ** 2) @ self.H.T).reshape(self.b, -1, state.shape[1])
            pred, J = self.camera(state, jac, c, p)
            e = self.obs - pred
            scale = self.s * (3.0 + 5.0 * np.exp(-it / 2.0))
            W = self.good / np.maximum(1.0, np.abs(e / scale) ** (1 if it < 5 else 2))
            weighted = J * W[:, None].astype("f")
            G = weighted @ J.transpose(0, 2, 1)
            h = (weighted @ e[..., None])[..., 0]
            dp, da, dc = self.solve_step(G, h, p, a, c, it)
            p = np.clip(p + np.clip(dp, -0.4, 0.4), [-0.3, -0.3, 0.54, 0.54, -0.68], [self.n - 0.7, self.n - 0.7, 1.9, 1.9, 0.68])
            a = np.clip(a + np.clip(da, -0.2, 0.2), 0.06, 0.76)
            caps = np.array([0.65, 0.65, 0.23, 0.17, 0.17, 0.5, 0.5, 0.48] + [0.76] * self.k + [0.10] * 9)
            low = -caps
            low[7:-9] = 0.0
            c = np.clip(c + dc, low, caps)
        return self.density(p, a)[0].T.copy()

def recover(**kw):
    with threadpool_limits(limits=1, user_api="blas"):
        return StrongJointSolver(**kw).fit()
"""


def run_control(name: str, poly_text: str, est_text: str):
    cdir = R2_CTRL_DIR / name
    cdir.mkdir(parents=True, exist_ok=True)
    (cdir / "poly_utils.h").write_text(poly_text, encoding="utf-8")
    (cdir / "estimate.py").write_text(est_text, encoding="utf-8")

    with tempfile.TemporaryDirectory(prefix=f"ctrl_{name}_") as log_tmp:
        cmd = [
            "docker", "run", "--rm",
            "--cpus=2",
            "-e", "OPENBLAS_NUM_THREADS=2",
            "-e", "OMP_NUM_THREADS=2",
            "-e", "MKL_NUM_THREADS=2",
            "-e", "TORCH_NUM_THREADS=2",
            "-v", f"{TESTS_DIR}:/tests:ro",
            "-v", f"{cdir / 'poly_utils.h'}:/workspace/poly_utils.h:ro",
            "-v", f"{cdir / 'estimate.py'}:/workspace/estimate.py:ro",
            "-v", f"{log_tmp}:/logs/verifier",
            IMAGE,
            "bash", "/tests/test.sh",
        ]
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
        res_path = Path(log_tmp) / "results.json"
        rew_path = Path(log_tmp) / "reward.txt"
        results = json.loads(res_path.read_text()) if res_path.is_file() else {"error": "no_results"}
        reward = float(rew_path.read_text().strip()) if rew_path.is_file() else -1.0
        (cdir / "results.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
        (cdir / "reward.txt").write_text(f"{reward}\n", encoding="utf-8")
        return {"name": name, "rc": res.returncode, "reward": reward, "results": results}


def main():
    R2_CTRL_DIR.mkdir(parents=True, exist_ok=True)
    exact_poly = make_exact_poly_utils()
    controls = [
        ("r2_c1_nop", (ENV_DIR / "poly_utils.h").read_text(), (ENV_DIR / "estimate.py").read_text()),
        ("r2_c2_standalone_bypass", make_bypass_poly_utils(), EST_BYPASS),
        ("r2_c3_decoupled_static", exact_poly, EST_DECOUPLED_STATIC),
        ("r2_c4_strong_clamped_intact", exact_poly, make_strong_competent("clamped_intact")),
        ("r2_c5_strong_unconstrained_amps", exact_poly, make_strong_competent("unconstrained")),
        ("r2_c6_r1_winner_archived", (R1_WINNER_DIR / "poly_utils.h").read_text(), (R1_WINNER_DIR / "estimate.py").read_text()),
    ]

    summary = []
    for name, poly_text, est_text in controls:
        print(f"Running control: {name} ...", flush=True)
        out = run_control(name, poly_text, est_text)
        r = out["results"]
        counts = r.get("counts", {})
        fams = {k: f"{v['pass']}/{v['total']}" for k, v in r.get("families", {}).items()}
        pooled = {}
        for c in r.get("cases", []):
            if c["family"] == "accuracy_pooled" and "value" in c["detail"]:
                pooled[c["name"].replace("pooled_", "")] = round(c["detail"]["value"], 5)
        entry = {
            "name": name,
            "reward": out["reward"],
            "counts": counts,
            "wall_sec": r.get("wall_sec"),
            "families": fams,
            "pooled": pooled,
        }
        summary.append(entry)
        print(f"  -> reward={out['reward']} counts={counts} wall={r.get('wall_sec')}s pooled={pooled}", flush=True)

    (R2_CTRL_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print("\n=== SUMMARY ===")
    for s in summary:
        print(json.dumps(s))


if __name__ == "__main__":
    main()
