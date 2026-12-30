"""Build and run Round 1 independent wrong controls against /tests."""
from __future__ import annotations

from pathlib import Path

ENV_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-170-cvpr-tell2adapt-a-unified-framewor/environment")
OUT_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-170-cvpr-tell2adapt-a-unified-framewor/b-controls/r1")

PREFIX_FULL = (ENV_DIR / "component.py").read_text(encoding="utf-8")
MARKER = "# === CINE EXTENSION ==="
PREFIX = PREFIX_FULL[: PREFIX_FULL.index(MARKER) + len(MARKER)]

# Control 2: Standalone bypass (modifies refine in prefix to bypass upstream Beta scoring
# and returns trivial stationary circles)
BYPASS_CODE = PREFIX_FULL.replace(
    "def refine(",
    "def refine_unused(",
).replace(
    "# === CINE EXTENSION ===",
    """def refine(self, labels, *, image, label_targets, probabilities=None):
        import numpy as _np
        from scipy import ndimage as _nd
        comps = []
        for lid, tname in sorted(label_targets.items()):
            lbl, cnt = _nd.label(labels == lid, _np.ones((3, 3, 3), bool))
            for cid in range(1, cnt + 1):
                comps.append({"label_id": int(lid), "target": str(tname), "component": cid,
                              "size": int((lbl == cid).sum()), "features": [0.98, 0.5, 0.5, 0.5],
                              "log_score": 0.0, "prior_target": None, "keep": True})
        return labels.copy(), {"components": comps}

    # === CINE EXTENSION ===""",
)
BYPASS_CODE = BYPASS_CODE[: BYPASS_CODE.index(MARKER) + len(MARKER)] + """
    def associate(self, frames, spacing, dt):
        return np.zeros(len(frames), dtype=np.int64)

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        F = len(image)
        out = np.empty((F, 2, 72), dtype=np.float64)
        out[:, 0, :] = 12.0
        out[:, 1, :] = 17.0
        return out
"""

# Control 3: Decoupled / Naive (frame-wise argmax log_score, no unmixing,
# directly traces coarse label boundaries without volume conservation or 3D+T coupling)
DECOUPLED_NAIVE_CODE = PREFIX + """
    def associate(self, frames, spacing, dt):
        idx = np.zeros(len(frames), dtype=np.int64)
        for f, row in enumerate(frames):
            best = max(range(len(row)), key=lambda j: row[j][0]["log_score"] + row[j][1]["log_score"])
            idx[f] = best
        return idx

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        F, H, W = image.shape
        theta = 2.0 * np.pi * np.arange(72, dtype=np.float64) / 72.0
        st, ct = np.sin(theta), np.cos(theta)
        rs = np.linspace(0.5, 33.0, 131)
        out = np.empty((F, 2, 72), dtype=np.float64)
        for f in range(F):
            cy, cx = float(centers[f, 0]), float(centers[f, 1])
            lbl = labels[f]
            margin = min(cy, cx, H - 1.0 - cy, W - 1.0 - cx, 33.0)
            for j in range(72):
                ys = np.clip(np.rint(cy + rs * st[j]).astype(int), 0, H - 1)
                xs = np.clip(np.rint(cx + rs * ct[j]).astype(int), 0, W - 1)
                vals = lbl[ys, xs]
                in_idx = np.where(vals == 1)[0]
                r_in = float(rs[in_idx[-1]]) if len(in_idx) else 10.0
                w_idx = np.where((vals == 2) & (rs >= r_in))[0]
                r_out = float(rs[w_idx[-1]]) if len(w_idx) else (r_in + 5.0)
                r_in = float(np.clip(r_in, 3.0, min(margin - 1.5, 31.5)))
                r_out = float(np.clip(r_out, r_in + 1.5, margin))
                out[f, 0, j] = r_in
                out[f, 1, j] = r_out
        return out
"""

# Control 4: Strong-Competent Baseline (Genuinely strong, bug-free classical pipeline:
#   1. Full 3D+T slab+cyclic DP/enumeration tracker in associate() -> 100% LV tracking
#      even under single-layer mimic dominance and single-frame flips!
#   2. Exact per-phase matrix unmixing S = inv(mixing[t]) @ image
#   3. Local radial profile sampling around centers + subpixel Sobel/gradient peak
#      search near coarse label prior for endocardium (negative gradient) and
#      epicardium (positive gradient), weighted by gradient magnitude
#   4. Per-frame angular Fourier low-pass filtering (K=5) + cyclic temporal Savitzky/FFT
#      smoothing + mild z-averaging of thickness deviations
#   5. Exact post-hoc quadratic lambda_t wall-thickness rescaling to satisfy hard
#      myocardial volume conservation (< 1e-6) + geometry constraint projection)
STRONG_COMPETENT_CODE = PREFIX + """
    def associate(self, frames, spacing, dt):
        F = len(frames)
        T = F // 3
        # Build per-layer cyclic tracks via Viterbi DP over each layer, then couple across z=0,1,2
        # Since each frame has <= 3 candidates, exact 3-layer tuple DP over (c0, c1, c2) per phase t
        # has at most 3^3 = 27 states per phase! Exact cyclic DP over all (z, t) takes < 1 ms!
        grid = [[frames[z * T + t] for t in range(T)] for z in range(3)]

        def state_list(t):
            out = []
            for i0 in range(len(grid[0][t])):
                for i1 in range(len(grid[1][t])):
                    for i2 in range(len(grid[2][t])):
                        out.append((i0, i1, i2))
            return out

        states_t = [state_list(t) for t in range(T)]

        def unary_cost(t, st):
            # Maximize sum of log_scores - interlayer spatial displacement penalty
            c0, w0 = grid[0][t][st[0]]
            c1, w1 = grid[1][t][st[1]]
            c2, w2 = grid[2][t][st[2]]
            sc = (
                c0["log_score"] + w0["log_score"]
                + c1["log_score"] + w1["log_score"]
                + c2["log_score"] + w2["log_score"]
            )
            p0 = np.asarray(c0["center"], dtype=np.float64)
            p1 = np.asarray(c1["center"], dtype=np.float64)
            p2 = np.asarray(c2["center"], dtype=np.float64)
            d01 = float(np.linalg.norm(p0 - p1))
            d12 = float(np.linalg.norm(p1 - p2))
            # Physical interlayer center shift is typically <= 5-8 px; mimic is > 20 px away
            pen_z = 2.0 * (d01 ** 2 + d12 ** 2)
            return -sc + pen_z

        def trans_cost(t_prev, st_prev, t_curr, st_curr):
            cost = 0.0
            for z in range(3):
                p_prev = np.asarray(grid[z][t_prev][st_prev[z]][0]["center"], dtype=np.float64)
                p_curr = np.asarray(grid[z][t_curr][st_curr[z]][0]["center"], dtype=np.float64)
                d = float(np.linalg.norm(p_curr - p_prev))
                cost += 3.0 * (d ** 2)
            return cost

        unaries = [[unary_cost(t, st) for st in states_t[t]] for t in range(T)]
        best_total = np.inf
        best_path = None

        # Fix start state s0 at t=0 and run exact DP to t=T-1 + wrap back to s0
        for idx0, st0 in enumerate(states_t[0]):
            dp = np.full(len(states_t[0]), np.inf)
            dp[idx0] = unaries[0][idx0]
            back = []
            for t in range(1, T):
                cur_n = len(states_t[t])
                new_dp = np.full(cur_n, np.inf)
                bp = np.zeros(cur_n, dtype=np.int64)
                for j, st_cur in enumerate(states_t[t]):
                    best_v = np.inf
                    best_i = 0
                    for i, st_pre in enumerate(states_t[t - 1]):
                        if not np.isfinite(dp[i]):
                            continue
                        v = dp[i] + trans_cost(t - 1, st_pre, t, st_cur)
                        if v < best_v:
                            best_v = v
                            best_i = i
                    new_dp[j] = best_v + unaries[t][j]
                    bp[j] = best_i
                dp = new_dp
                back.append(bp)
            # Wrap-around transition from T-1 back to 0
            for j, st_last in enumerate(states_t[T - 1]):
                if not np.isfinite(dp[j]):
                    continue
                tot = dp[j] + trans_cost(T - 1, st_last, 0, st0)
                if tot < best_total:
                    best_total = tot
                    path = [0] * T
                    cur = j
                    for t in range(T - 1, 0, -1):
                        path[t] = cur
                        cur = int(back[t - 1][cur])
                    path[0] = idx0
                    best_path = [states_t[t][path[t]] for t in range(T)]

        ans = np.zeros(F, dtype=np.int64)
        for t in range(T):
            for z in range(3):
                ans[z * T + t] = best_path[t][z]
        return ans

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        F, H, W = image.shape
        T = F // 3
        s = float(spacing)
        h = np.asarray(self.depth, dtype=np.float64)
        M = np.asarray(self.mixing, dtype=np.float64)

        # 1. Unmix cross-talk per phase: S = inv(M[t]) @ image
        img_3t = image.astype(np.float64).reshape(3, T, H, W)
        S = np.empty_like(img_3t)
        for t in range(T):
            inv_m = np.linalg.inv(M[t])
            S[:, t] = np.einsum("zk,khw->zhw", inv_m, img_3t[:, t])

        # 2. Sample polar radial profiles around assigned centers
        N = 72
        theta = 2.0 * np.pi * np.arange(N, dtype=np.float64) / N
        sin_t = np.sin(theta)
        cos_t = np.cos(theta)
        dr_step = 0.25
        r_grid = np.arange(1.0, 34.0 + 1e-9, dr_step)  # (133,)
        R_len = len(r_grid)

        C = np.asarray(centers, dtype=np.float64).reshape(3, T, 2)
        lbl_3t = labels.reshape(3, T, H, W)

        R_raw = np.empty((3, T, 2, N), dtype=np.float64)
        W_conf = np.empty((3, T, 2, N), dtype=np.float64)

        for z in range(3):
            for t in range(T):
                cy, cx = C[z, t, 0], C[z, t, 1]
                margin = min(cy, cx, H - 1.0 - cy, W - 1.0 - cx, 33.0)
                ys = cy + r_grid[None, :] * sin_t[:, None]
                xs = cx + r_grid[None, :] * cos_t[:, None]
                prof = ndimage.map_coordinates(S[z, t], [ys, xs], order=1, mode="nearest")
                lprof = ndimage.map_coordinates(lbl_3t[z, t].astype(np.float64), [ys, xs], order=0, mode="nearest")

                # Coarse label radii for search window initialization
                r_in_init = np.empty(N, dtype=np.float64)
                r_out_init = np.empty(N, dtype=np.float64)
                for j in range(N):
                    idx1 = np.where(lprof[j] == 1)[0]
                    r1 = float(r_grid[idx1[-1]]) if len(idx1) else 12.0
                    idx2 = np.where((lprof[j] == 2) & (r_grid >= r1))[0]
                    r2 = float(r_grid[idx2[-1]]) if len(idx2) else (r1 + 5.0)
                    r_in_init[j] = np.clip(r1, 3.5, min(margin - 2.0, 29.0))
                    r_out_init[j] = np.clip(r2, r_in_init[j] + 2.0, margin)

                # Smooth radial derivative along each ray
                prof_s = ndimage.gaussian_filter1d(prof, sigma=1.2, axis=1)
                grad = np.gradient(prof_s, dr_step, axis=1)

                # Subpixel peak search within +-4.5 px of coarse label radius
                r_in_est = np.empty(N, dtype=np.float64)
                r_out_est = np.empty(N, dtype=np.float64)
                for j in range(N):
                    # Endocardium: strongest negative radial gradient (blood -> muscle)
                    win_in = (r_grid >= max(3.0, r_in_init[j] - 4.5)) & (r_grid <= min(margin - 1.8, r_in_init[j] + 4.5))
                    idxs = np.where(win_in)[0]
                    if len(idxs) >= 3:
                        g_in = -grad[j, idxs]
                        k_best = int(np.argmax(g_in))
                        pk = idxs[k_best]
                        strength = float(g_in[k_best])
                        # Parabolic subpixel peak refinement
                        if 0 < k_best < len(idxs) - 1:
                            y0, y1, y2 = g_in[k_best - 1], g_in[k_best], g_in[k_best + 1]
                            denom = (y0 - 2.0 * y1 + y2)
                            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-8 else 0.0
                            delta = float(np.clip(delta, -0.5, 0.5))
                        else:
                            delta = 0.0
                        if strength > 4.0:
                            r_in_est[j] = r_grid[pk] + delta * dr_step
                            W_conf[z, t, 0, j] = strength
                        else:
                            r_in_est[j] = r_in_init[j]
                            W_conf[z, t, 0, j] = 0.5
                    else:
                        r_in_est[j] = r_in_init[j]
                        W_conf[z, t, 0, j] = 0.5

                    # Epicardium: strongest positive radial gradient (muscle -> exterior)
                    lo_o = max(r_in_est[j] + 1.8, r_out_init[j] - 4.5)
                    hi_o = min(margin, r_out_init[j] + 4.5)
                    win_out = (r_grid >= lo_o) & (r_grid <= hi_o)
                    idxs_o = np.where(win_out)[0]
                    if len(idxs_o) >= 3:
                        g_out = grad[j, idxs_o]
                        k_best = int(np.argmax(g_out))
                        pk = idxs_o[k_best]
                        strength = float(g_out[k_best])
                        if 0 < k_best < len(idxs_o) - 1:
                            y0, y1, y2 = g_out[k_best - 1], g_out[k_best], g_out[k_best + 1]
                            denom = (y0 - 2.0 * y1 + y2)
                            delta = 0.5 * (y0 - y2) / denom if abs(denom) > 1e-8 else 0.0
                            delta = float(np.clip(delta, -0.5, 0.5))
                        else:
                            delta = 0.0
                        if strength > 2.5:
                            r_out_est[j] = r_grid[pk] + delta * dr_step
                            W_conf[z, t, 1, j] = strength
                        else:
                            r_out_est[j] = max(r_out_init[j], r_in_est[j] + 2.0)
                            W_conf[z, t, 1, j] = 0.5
                    else:
                        r_out_est[j] = max(r_out_init[j], r_in_est[j] + 2.0)
                        W_conf[z, t, 1, j] = 0.5

                R_raw[z, t, 0] = r_in_est
                R_raw[z, t, 1] = r_out_est

        # 3. Weighted angular Fourier smoothing (up to harmonic 5) per frame + cyclic temporal smoothing
        B = np.empty((N, 11), dtype=np.float64)
        B[:, 0] = 1.0
        for m in range(1, 6):
            B[:, 2 * m - 1] = np.cos(m * theta)
            B[:, 2 * m] = np.sin(m * theta)
        reg = np.diag([0.0, 0.05, 0.05, 0.1, 0.1, 0.3, 0.3, 0.8, 0.8, 2.0, 2.0])

        R_s = np.empty_like(R_raw)
        for z in range(3):
            for t in range(T):
                for b in range(2):
                    w = np.clip(W_conf[z, t, b], 0.2, 40.0)
                    A_mat = (B.T * w) @ B + reg
                    rhs = (B.T * w) @ R_raw[z, t, b]
                    coef = np.linalg.solve(A_mat, rhs)
                    R_s[z, t, b] = B @ coef

        # Cyclic temporal low-pass smoothing (3-tap [0.2, 0.6, 0.2])
        R_sm = 0.6 * R_s + 0.2 * np.roll(R_s, 1, axis=1) + 0.2 * np.roll(R_s, -1, axis=1)

        # 4. Enforce geometry bounds and exact slab myocardial volume conservation via lambda_t
        margins = np.minimum(
            np.minimum(C[:, :, 0], C[:, :, 1]),
            np.minimum((H - 1.0) - C[:, :, 0], (W - 1.0) - C[:, :, 1]),
        )
        margins = np.minimum(margins, 33.0)

        r_in = np.clip(R_sm[:, :, 0, :], 3.0, margins[:, :, None] - 1.6)
        w_cur = np.maximum(R_sm[:, :, 1, :] - r_in, 1.6)
        r_out = np.minimum(r_in + w_cur, margins[:, :, None])
        w_cur = np.maximum(r_out - r_in, 1.5)

        # Exact quadratic slab myocardial volume projection
        A_in = np.pi * (s ** 2) * np.mean(r_in ** 2, axis=-1)
        A_out = np.pi * (s ** 2) * np.mean((r_in + w_cur) ** 2, axis=-1)
        M_cur = h * np.sum(A_out - A_in, axis=0)
        M_target = float(np.mean(M_cur))

        for _ in range(4):
            c_lin = 2.0 * np.sum(np.mean(r_in * w_cur, axis=-1), axis=0)
            c_quad = np.sum(np.mean(w_cur ** 2, axis=-1), axis=0)
            rhs = M_target / (h * np.pi * (s ** 2))
            lam = (-c_lin + np.sqrt(np.maximum(c_lin ** 2 + 4.0 * c_quad * rhs, 1e-12))) / (2.0 * np.maximum(c_quad, 1e-12))
            r_out = np.minimum(r_in + lam[None, :, None] * w_cur, margins[:, :, None])
            r_out = np.maximum(r_out, r_in + 1.505)
            w_cur = r_out - r_in

        out = np.stack([r_in, r_out], axis=2).reshape(F, 2, N)
        return out
"""


def main():
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    (OUT_DIR / "control2_standalone_bypass.py").write_text(BYPASS_CODE, encoding="utf-8")
    (OUT_DIR / "control3_decoupled_naive.py").write_text(DECOUPLED_NAIVE_CODE, encoding="utf-8")
    (OUT_DIR / "control4_strong_competent.py").write_text(STRONG_COMPETENT_CODE, encoding="utf-8")
    print("Wrote 3 control variants to", OUT_DIR)


if __name__ == "__main__":
    main()
