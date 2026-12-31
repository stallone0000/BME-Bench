#!/usr/bin/env python3
"""Run Role B Round 2 discrimination controls + oracle against /tests/test.sh."""
import json
import pathlib
import shutil
import subprocess
import sys
import tempfile

TASK_DIR = pathlib.Path(
    "/data/shared/benchmarks/bme-bench/tasks/bme-241-iclr-unified-biomolecular-trajecto"
)
AUTH_DIR = pathlib.Path(
    "/data/shared/benchmarks/bme-bench/authoring/bme-241-iclr-unified-biomolecular-trajecto"
)
ENV_DIR = TASK_DIR / "environment"
TESTS_DIR = TASK_DIR / "tests"
OUT_DIR = AUTH_DIR / "b-controls" / "r2" / "results"
IMAGE = "bmebench-b-bme-241-iclr-unified-biomolecular-trajecto:verify"

IM_PREFIX = (ENV_DIR / "interpolant_matcher.py").read_bytes()
IM_PREFIX = IM_PREFIX[: IM_PREFIX.index(b"    def recover")]


DECOUPLED_STATIC_TAIL = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        P = _decoupled_static(ref, yt, mask)
        den = self.expectation_on_den(yt, y0, P, t, sigma)
        return P - y0, den


INTERP_MATCHER = StochasticInterpolantMatcher()


def _decoupled_static(ref, yt, mask):
    n = yt.shape[0]
    out = np.empty_like(yt, dtype=np.float64)
    for k in range(n):
        m = mask[k]
        if int(m.sum()) < 4:
            out[k] = ref
            continue
        x = ref[m]
        y = yt[k, m]
        xc = x.mean(0)
        yc = y.mean(0)
        U, _, Vt = np.linalg.svd((x - xc).T @ (y - yc))
        d = 1.0 if np.linalg.det(U @ Vt) >= 0.0 else -1.0
        R = U @ np.diag([1.0, 1.0, d]) @ Vt
        out[k] = (ref - xc) @ R + yc
    return out
'''


B_STRONG_BASELINE_TAIL = '''    def recover(self, ref, bank, y0, yt, t, sigma, mask):
        P = _b_strong_baseline(ref, bank, y0, yt, t, sigma, mask)
        den = self.expectation_on_den(yt, y0, P, t, sigma)
        return P - y0, den


INTERP_MATCHER = StochasticInterpolantMatcher()


def _rigid_chains(ref, X):
    h = ref.reshape(4, 13, 3)
    p = X.reshape(len(X), 4, 13, 3)
    hc = h.mean(1, keepdims=True)
    pc = p.mean(2, keepdims=True)
    U, _, Vt = np.linalg.svd((h - hc).transpose(0, 2, 1) @ (p - pc))
    U[..., 2] *= np.where(np.linalg.det(U @ Vt) >= 0.0, 1.0, -1.0)[..., None]
    return ((h - hc) @ U @ Vt + pc).reshape(X.shape)


def _kabsch_batch(X, Y, W):
    ws = np.maximum(W.sum(1, keepdims=True), 1e-8)
    wn = W / ws
    xc = (X * wn).sum(1, keepdims=True)
    yc = (Y * wn).sum(1, keepdims=True)
    U, _, Vt = np.linalg.svd(((X - xc) * wn).transpose(0, 2, 1) @ (Y - yc))
    U[:, :, 2] *= np.where(np.linalg.det(U @ Vt) >= 0.0, 1.0, -1.0)[:, None]
    R = U @ Vt
    return R, yc - xc @ R


def _fit_block_affine(X, Y, W, blocks=None):
    n = len(X)
    Xa = np.concatenate([X, np.full((n, X.shape[1], 1), 6.0)], axis=2)
    M = np.zeros((n, 4, 3), dtype=np.float64)
    M[:, :3, :3] = np.eye(3)
    eye43 = np.eye(4, 3)
    w = W.copy()
    for it in range(3):
        if it > 0:
            r2 = ((Y - Xa @ M) ** 2).sum(-1, keepdims=True)
            w = W / (1.0 + (r2 / 3.0) ** 2)
        h = Xa.transpose(0, 2, 1) * w.transpose(0, 2, 1)
        lhs = h @ Xa
        rhs = h @ Y
        if blocks is not None:
            for lo, hi in blocks:
                A = lhs[lo:hi].sum(0) + 6.0 * np.eye(4)
                B = rhs[lo:hi].sum(0) + 6.0 * eye43
                M[lo:hi] = np.linalg.solve(A, B)
        else:
            M = np.linalg.solve(lhs + 8.0 * np.eye(4), rhs + 8.0 * eye43)
    return M


def _segment_1d(feats, pen, min_len=18):
    n = len(feats)
    if n < 2 * min_len:
        return [(0, n)]
    cs = np.vstack([np.zeros((1, feats.shape[1])), np.cumsum(feats, axis=0)])
    dp = np.full(n + 1, np.inf)
    back = np.zeros(n + 1, dtype=int)
    dp[0] = 0.0
    for j in range(min_len, n + 1):
        for i in range(0, j - min_len + 1):
            diff = cs[j] - cs[i]
            cost = dp[i] + pen - float(np.dot(diff, diff)) / (j - i)
            if cost < dp[j]:
                dp[j] = cost
                back[j] = i
    edges = [n]
    while edges[-1] > 0:
        edges.append(int(back[edges[-1]]))
    edges = edges[::-1]
    return list(zip(edges[:-1], edges[1:]))


def _fit_spd_blocks(model, meas, W, blocks):
    n = len(model)
    H = np.broadcast_to(np.eye(3), (n, 3, 3)).copy()
    m = model.transpose(0, 2, 1) * W.transpose(0, 2, 1)
    lhs = m @ model
    rhs = m @ meas
    for lo, hi in blocks:
        A = lhs[lo:hi].sum(0) + 15.0 * np.eye(3)
        B = rhs[lo:hi].sum(0) + 15.0 * np.eye(3)
        G = np.linalg.solve(A, B)
        G = 0.5 * (G + G.T)
        ev, Q = np.linalg.eigh(G)
        ev = np.clip(ev, 0.80, 1.20)
        H[lo:hi] = (Q * ev[None, :]) @ Q.T
    return H


def _smooth_series(Z, lam1=12.0, lam2=30.0):
    n, d = Z.shape
    A = np.eye(n)
    for w, coef in [(lam1, [1.0, -1.0]), (lam2, [1.0, -2.0, 1.0])]:
        L = len(coef)
        for k in range(n - L + 1):
            for i in range(L):
                for j in range(L):
                    A[k + i, k + j] += w * coef[i] * coef[j]
    return np.linalg.solve(A, Z)


def _b_strong_baseline(ref, bank, y0, yt, t, sigma, mask):
    """Competent classical baseline: block (H, D, h) calibration, 3-DOF linear PCA bank,
    robust Kabsch pose, Huber outlier weights, Tikhonov smoothing, and residual-matched
    single-chain/paired excursion projection (without within-record contrast or spin-fault
    discrimination)."""
    n = len(t)
    if not np.any(bank - bank[:1]):
        R, c = _kabsch_batch(np.broadcast_to(ref, yt.shape), yt, mask[..., None].astype(float))
        return ref @ R + c

    # 3-DOF linear PCA collective model from bank
    B = (bank - ref).reshape(len(bank), -1)
    bmean = B.mean(0)
    Bc = B - bmean
    _, _, Vt = np.linalg.svd(Bc, full_matrices=False)
    U3 = Vt[:3]  # (3, 156)

    valid = mask[..., None].astype(np.float64)
    d = (y0 * valid).sum(1, keepdims=True) / np.maximum(valid.sum(1, keepdims=True), 1.0)
    M_loc = _fit_block_affine(y0 - d, yt - d, valid, blocks=None)
    d_blocks = _segment_1d(M_loc.reshape(n, -1), pen=0.12, min_len=18)
    M = _fit_block_affine(y0 - d, yt - d, valid, blocks=d_blocks)

    X0 = np.broadcast_to(ref, y0.shape)
    w = valid.copy()
    for _ in range(3):
        R, d = _kabsch_batch(X0, y0, w)
        r2 = ((y0 - X0 @ R - d) ** 2).sum(-1, keepdims=True)
        w = valid / (1.0 + (r2 / 20.0) ** 2)
    M = _fit_block_affine(y0 - d, yt - d, valid, blocks=d_blocks)

    H_loc = _fit_spd_blocks(X0 @ R, y0 - d, w, [(k, k + 1) for k in range(n)])
    h_blocks = _segment_1d(H_loc.reshape(n, -1), pen=0.07, min_len=18)
    H = _fit_spd_blocks(X0 @ R, y0 - d, w, h_blocks)

    z = np.zeros((n + 1, 3), dtype=np.float64)
    sd_g = sigma * np.sqrt((1.0 - t) / t)
    w_a = 1.0 / 0.5
    w_g = 1.0 / (sd_g ** 2 + 0.05)

    for it in range(5):
        H_inv = np.linalg.inv(H)
        D_inv = np.linalg.inv(M[:, :3, :])
        A_est = (y0 - d) @ H_inv + d
        C_est = (yt - d - 6.0 * M[:, 3:, :]) @ D_inv @ H_inv + d
        G_est = (C_est - (1.0 - t) * A_est) / t

        # Evaluate resting model
        X_rest = ref[None, :, :] + (bmean[None, :] + z @ U3).reshape(n + 1, 52, 3)

        # Robust pose update combining A_est and G_est
        obs_cat = np.concatenate([A_est, G_est], axis=1)
        mod_cat = np.concatenate([X_rest[:-1], X_rest[1:]], axis=1)
        vis_cat = np.concatenate([valid, valid], axis=1)
        wt_base = np.concatenate([np.full_like(valid, w_a), np.broadcast_to(w_g, valid.shape)], axis=1)
        err = obs_cat - mod_cat @ R - d
        wt = vis_cat * wt_base / (1.0 + (((err ** 2).sum(-1, keepdims=True)) / 6.0) ** 2)
        R, d = _kabsch_batch(mod_cat, obs_cat, wt)

        # Update H and M
        if it in (1, 3):
            H = _fit_spd_blocks(X_rest[:-1] @ R, y0 - d, valid * wt[:, :52], h_blocks)
            design = (1.0 - t) * (y0 - d) + t * ((X_rest[1:] @ R) @ H)
            M = _fit_block_affine(design, yt - d, valid, blocks=d_blocks)

        # Project canonical residuals onto 3-DOF PCA modes per frame, then smooth
        A_can = (A_est - d) @ R.transpose(0, 2, 1)
        G_can = (G_est - d) @ R.transpose(0, 2, 1)
        z_raw = np.zeros((n + 1, 3), dtype=np.float64)
        U3_sites = U3.reshape(3, 52, 3)
        for f in range(n + 1):
            lhs = np.eye(3) * 0.5
            rhs = np.zeros(3)
            if f < n:
                m_f = mask[f]
                r_f = A_can[f, m_f] - ref[m_f] - bmean.reshape(52, 3)[m_f]
                U_f = U3_sites[:, m_f, :].reshape(3, -1)
                lhs += w_a * (U_f @ U_f.T)
                rhs += w_a * (U_f @ r_f.reshape(-1))
            if f > 0:
                m_f = mask[f - 1]
                wg_f = float(w_g[f - 1, 0, 0])
                r_f = G_can[f - 1, m_f] - ref[m_f] - bmean.reshape(52, 3)[m_f]
                U_f = U3_sites[:, m_f, :].reshape(3, -1)
                lhs += wg_f * (U_f @ U_f.T)
                rhs += wg_f * (U_f @ r_f.reshape(-1))
            z_raw[f] = np.linalg.solve(lhs, rhs)
        z = _smooth_series(z_raw, lam1=8.0, lam2=25.0)

    # Naive dwell excursion detector based on smoothed chain-centroid axial residual
    X_rest = ref[None, :, :] + (bmean[None, :] + z @ U3).reshape(n + 1, 52, 3)
    H_inv = np.linalg.inv(H)
    D_inv = np.linalg.inv(M[:, :3, :])
    A_est = (y0 - d) @ H_inv + d
    C_est = (yt - d - 6.0 * M[:, 3:, :]) @ D_inv @ H_inv + d
    G_est = (C_est - (1.0 - t) * A_est) / t
    G_can = (G_est - d) @ R.transpose(0, 2, 1)

    X_out = X_rest[1:].copy()
    aw = np.arange(13, dtype=np.float64) - 6.0
    for c in range(4):
        sl = slice(c * 13, (c + 1) * 13)
        proj = np.zeros(n)
        for k in range(n):
            if not mask[k, sl].any():
                continue
            pts = X_rest[k + 1, sl]
            u = (aw[:, None] * pts).sum(0)
            u /= np.linalg.norm(u)
            diff = (G_can[k, sl][mask[k, sl]] - pts[mask[k, sl]]).mean(0)
            proj[k] = float(np.dot(diff, u))
        # Moving median / threshold over 5 frames
        sm = np.convolve(proj, np.ones(5) / 5.0, mode="same")
        for k in range(n):
            if abs(sm[k]) > 1.6:
                pts = X_rest[k + 1, sl]
                u = (aw[:, None] * pts).sum(0)
                u /= np.linalg.norm(u)
                s_est = float(np.clip(sm[k], -3.3, 3.3))
                # Pure axial slide + fixed pitch screw
                ang = 0.14 * s_est
                mc = pts.mean(0)
                ux, uy, uz = u
                K = np.array([[0, -uz, uy], [uz, 0, -ux], [-uy, ux, 0]], dtype=float)
                R_sw = np.eye(3) - np.sin(ang) * K + (1 - np.cos(ang)) * (K @ K)
                X_out[k, sl] = mc + (pts - mc) @ R_sw + s_est * u
    X_out -= X_out.mean(1, keepdims=True)
    X_rigid = _rigid_chains(ref, X_out)
    # Simple steric repair
    from scipy.spatial.distance import pdist
    for k in range(n):
        if pdist(X_rigid[k]).min() < 3.001:
            X_rigid[k] = ref
    return X_rigid @ R + d
'''


def setup_workspace(name: str, ws: pathlib.Path):
    for f in ENV_DIR.iterdir():
        if f.is_file():
            shutil.copy2(f, ws / f.name)
    if name == "nop":
        return
    elif name == "standalone_bypass":
        # Replace INTERP_MATCHER with a patched bypass class (violates contract & AST)
        (ws / "interpolant_matcher.py").write_text(
            "import numpy as np\n"
            "class Bypass:\n"
            "    def recover(self, ref, bank, y0, yt, t, sigma, mask):\n"
            "        return np.zeros_like(y0), np.zeros_like(y0)\n"
            "INTERP_MATCHER = Bypass()\n",
            encoding="utf-8",
        )
    elif name == "decoupled_static":
        (ws / "interpolant_matcher.py").write_bytes(
            IM_PREFIX + DECOUPLED_STATIC_TAIL.encode("utf-8")
        )
    elif name == "r1_winner":
        src = AUTH_DIR / "a-controls" / "r1_winner"
        shutil.copy2(src / "interpolant_matcher.py", ws / "interpolant_matcher.py")
        shutil.copy2(src / "recovery.py", ws / "recovery.py")
    elif name == "a_strong_competent_baseline":
        tail = (AUTH_DIR / "a-controls" / "strong_competent_baseline" / "method.py").read_bytes()
        (ws / "interpolant_matcher.py").write_bytes(IM_PREFIX + tail)
    elif name == "b_independent_strong_baseline":
        (ws / "interpolant_matcher.py").write_bytes(
            IM_PREFIX + B_STRONG_BASELINE_TAIL.encode("utf-8")
        )
    elif name == "oracle":
        tail = (TASK_DIR / "solution" / "method.py").read_bytes()
        (ws / "interpolant_matcher.py").write_bytes(IM_PREFIX + tail)
    else:
        raise ValueError(f"unknown control: {name}")


def run_one(name: str):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    log_out = OUT_DIR / name
    if log_out.exists():
        shutil.rmtree(log_out)
    log_out.mkdir(parents=True)
    with tempfile.TemporaryDirectory(prefix=f"bme-ctrl-{name}-") as tmp:
        ws = pathlib.Path(tmp) / "workspace"
        ws.mkdir()
        setup_workspace(name, ws)
        cmd = [
            "docker",
            "run",
            "--rm",
            "--cpus=2",
            "--memory=4g",
            "-e",
            "OPENBLAS_NUM_THREADS=2",
            "-e",
            "OMP_NUM_THREADS=2",
            "-e",
            "MKL_NUM_THREADS=2",
            "-e",
            "TORCH_NUM_THREADS=2",
            "-v",
            f"{ws}:/workspace",
            "-v",
            f"{TESTS_DIR}:/tests:ro",
            "-v",
            f"{log_out}:/logs/verifier",
            IMAGE,
            "bash",
            "/tests/test.sh",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=360)
        res = json.loads((log_out / "results.json").read_text(encoding="utf-8"))
        rew = float((log_out / "reward.txt").read_text(encoding="utf-8").strip())
        print(
            f"[{name:30s}] reward={rew:.1f} pass={res['counts']['pass']}/{res['counts']['total']} "
            f"fail={res['counts']['fail']} time={res.get('elapsed_sec', 0):.1f}s "
            f"rss={res.get('peak_rss_mib', 0):.1f}MiB",
            flush=True,
        )
        pm = res.get("pooled_metrics", {})
        if pm:
            pc = res["pooled_ceilings"]
            parts = [
                f"{k[:4]}={pm[k]:.4f}/{pc[k]:.3f}({100*(pc[k]-pm[k])/pc[k]:+.1f}%)"
                for k in ["obs_frame", "fast_motion", "quiet_motion", "contact_dist", "chain_gaps"]
            ]
            print("    POOLED: " + "  ".join(parts), flush=True)
            rm = res.get("regime_metrics", {})
            rc = res["regime_ceilings"]
            failed_regimes = set()
            for r_idx, rid in enumerate(["R0", "R1", "R2", "R3", "R4", "R5"]):
                if rid not in rm:
                    continue
                for k in ["obs_frame", "fast_motion", "quiet_motion", "contact_dist", "chain_gaps"]:
                    if rm[rid][k] > rc[k][r_idx]:
                        failed_regimes.add(rid)
            print(f"    Failed regimes ({len(failed_regimes)}/6): {sorted(failed_regimes)}", flush=True)
        return name, rew, res


if __name__ == "__main__":
    targets = sys.argv[1:] if len(sys.argv) > 1 else [
        "nop",
        "standalone_bypass",
        "decoupled_static",
        "r1_winner",
        "a_strong_competent_baseline",
        "b_independent_strong_baseline",
        "oracle",
    ]
    summary = {}
    for t in targets:
        name, rew, res = run_one(t)
        summary[name] = {
            "reward": rew,
            "counts": res["counts"],
            "elapsed_sec": res.get("elapsed_sec"),
            "peak_rss_mib": res.get("peak_rss_mib"),
            "pooled_metrics": res.get("pooled_metrics", {}),
            "regime_metrics": res.get("regime_metrics", {}),
        }
    (OUT_DIR / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
