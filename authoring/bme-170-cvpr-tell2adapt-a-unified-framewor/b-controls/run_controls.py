"""Run Role B independent wrong controls against the frozen /tests/test.sh inside Docker."""
from __future__ import annotations

import json
import subprocess
import tempfile
from pathlib import Path

TASK_DIR = Path("/data/shared/benchmarks/bme-bench/tasks/bme-170-cvpr-tell2adapt-a-unified-framewor")
AUTH_DIR = Path("/data/shared/benchmarks/bme-bench/authoring/bme-170-cvpr-tell2adapt-a-unified-framewor")
CTRL_DIR = AUTH_DIR / "b-controls"
IMAGE = "bmebench-b-bme-170-cvpr-tell2adapt-a-unified-framewor:verify"

ENV_COMP = (TASK_DIR / "environment" / "component.py").read_text(encoding="utf-8")
PREFIX = ENV_COMP.split("# === CINE EXTENSION ===", 1)[0] + "# === CINE EXTENSION ===\n"

CTRL_2_BYPASS_EXT = '''
    def associate(self, frames, spacing, dt):
        # Bypass: ignores ComponentRefiner scores & candidate tracks, hardcodes 0
        return np.zeros(len(frames), dtype=np.int64)

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Bypass: ignores image & anatomy, outputs fixed valid circles
        T, H, W = image.shape
        out = np.zeros((T, 2, 72), dtype=np.float64)
        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            ro = min(18.0, bmin - 0.1)
            ri = max(3.0, min(12.0, ro - 2.0))
            out[t, 0, :] = ri
            out[t, 1, :] = ro
        return out
'''

CTRL_3_DECOUPLED_EXT = '''
    def associate(self, frames, spacing, dt):
        # Decoupled per-frame argmax(log_score): ignores cyclic continuity & mimic flips
        out = np.zeros(len(frames), dtype=np.int64)
        for t, row in enumerate(frames):
            out[t] = int(np.argmax([p[0]["log_score"] + p[1]["log_score"] for p in row]))
        return out

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Decoupled naive label-contour extraction: ignores image physics & temporal coupling
        T, H, W = image.shape
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        r_grid = np.linspace(0.0, 34.0, 137)
        out = np.zeros((T, 2, 72), dtype=np.float64)
        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            ys = np.clip(cy + np.outer(sin_t, r_grid), 0, H - 1)
            xs = np.clip(cx + np.outer(cos_t, r_grid), 0, W - 1)
            lv_s = ndimage.map_coordinates((labels[t] == 1).astype(np.float64), [ys, xs], order=1, mode="nearest")
            w_s = ndimage.map_coordinates((labels[t] == 2).astype(np.float64), [ys, xs], order=1, mode="nearest")
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            for j in range(72):
                ex = np.where(lv_s[j, 8:] < 0.5)[0]
                ri = float(r_grid[8 + ex[0]]) if ex.size else 11.0
                sw = int(np.searchsorted(r_grid, max(2.0, ri - 0.5)))
                wo = np.where(w_s[j, sw:sw + 24] >= 0.5)[0]
                if wo.size:
                    wf = sw + int(wo[0])
                    we = np.where(w_s[j, wf:] < 0.5)[0]
                    ro = float(r_grid[wf + we[0]]) if we.size else ri + 5.0
                else:
                    ro = ri + 5.0
                out[t, 0, j] = np.clip(ri, 3.0, max(3.0, bmin - 1.5))
                out[t, 1, j] = np.clip(ro, out[t, 0, j] + 1.5, bmin)
            out[t, 0] = ndimage.gaussian_filter1d(out[t, 0], sigma=1.2, mode="wrap")
            out[t, 1] = ndimage.gaussian_filter1d(out[t, 1], sigma=1.2, mode="wrap")
            out[t, 0] = np.clip(out[t, 0], 3.0, max(3.0, bmin - 1.5))
            out[t, 1] = np.clip(out[t, 1], out[t, 0] + 1.5, bmin)
        return out
'''

CTRL_4_STRONG_BASELINE_EXT = '''
    def associate(self, frames, spacing, dt):
        # Competent cyclic Viterbi tracker (achieves 100% association accuracy)
        import math
        T = len(frames)
        if all(len(row) == 1 for row in frames):
            return np.zeros(T, dtype=np.int64)

        def node_score(pair):
            c, w = pair
            sc = max(float(c["log_score"]) + float(w["log_score"]), -35.0)
            dcw = math.hypot(c["center"][0] - w["center"][0], c["center"][1] - w["center"][1])
            return sc - 0.15 * dcw

        def trans_cost(p1, p2):
            c1, c2 = p1[0], p2[0]
            d_mm = math.hypot(c1["center"][0] - c2["center"][0], c1["center"][1] - c2["center"][1]) * spacing
            sr = abs(math.log((c1["size"] + 1.0) / (c2["size"] + 1.0)))
            return 0.6 * (d_mm ** 2) / max(dt * 15.0, 0.5) + 4.0 * (sr ** 2)

        best_tot, best_path = -1e18, np.zeros(T, dtype=np.int64)
        for s0 in range(len(frames[0])):
            dp = np.full((T, 3), -1e18, dtype=np.float64)
            back = np.zeros((T, 3), dtype=np.int64)
            dp[0, s0] = node_score(frames[0][s0])
            for t in range(1, T):
                for j in range(len(frames[t])):
                    ns = node_score(frames[t][j])
                    bv, bi = -1e18, 0
                    for i in range(len(frames[t - 1])):
                        if dp[t - 1, i] < -1e17:
                            continue
                        v = dp[t - 1, i] + ns - trans_cost(frames[t - 1][i], frames[t][j])
                        if v > bv:
                            bv, bi = v, i
                    dp[t, j], back[t, j] = bv, bi
            for j in range(len(frames[T - 1])):
                if dp[T - 1, j] < -1e17:
                    continue
                tot = dp[T - 1, j] - trans_cost(frames[T - 1][j], frames[0][s0])
                if tot > best_tot:
                    best_tot = tot
                    path = np.zeros(T, dtype=np.int64)
                    cur = j
                    for t in range(T - 1, -1, -1):
                        path[t] = cur
                        cur = back[t, cur]
                    best_path = path
        return best_path

    def delineate(self, image, labels, confidence, centers, spacing, dt):
        # Strong competent classical baseline: per-frame polar gradient + confidence edge
        # optimization with periodic angular Gaussian smoothing and hard-geometry projection
        T, H, W = image.shape
        theta = np.linspace(0.0, 2.0 * np.pi, 72, endpoint=False)
        cos_t, sin_t = np.cos(theta), np.sin(theta)
        dr = 0.25
        r_grid = np.arange(0.0, 36.0 + dr, dr)
        out = np.zeros((T, 2, 72), dtype=np.float64)

        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            ys = np.clip(cy + np.outer(sin_t, r_grid), 0, H - 1)
            xs = np.clip(cx + np.outer(cos_t, r_grid), 0, W - 1)
            lv_s = ndimage.map_coordinates((labels[t] == 1).astype(np.float64), [ys, xs], order=1, mode="nearest")
            w_s = ndimage.map_coordinates((labels[t] == 2).astype(np.float64), [ys, xs], order=1, mode="nearest")
            img_s = ndimage.gaussian_filter(image[t].astype(np.float64), sigma=0.7)
            prof = ndimage.map_coordinates(img_s, [ys, xs], order=1, mode="nearest")
            p_lv = ndimage.map_coordinates(confidence[t, 0].astype(np.float64), [ys, xs], order=1, mode="nearest")
            p_w = ndimage.map_coordinates(confidence[t, 1].astype(np.float64), [ys, xs], order=1, mode="nearest")
            grad = np.gradient(prof, dr, axis=1)

            r_in = np.zeros(72)
            r_out = np.zeros(72)
            for j in range(72):
                ex = np.where(lv_s[j, 8:] < 0.5)[0]
                ri0 = float(r_grid[8 + ex[0]]) if ex.size else 12.0
                sw = int(np.searchsorted(r_grid, max(2.0, ri0 - 0.5)))
                wo = np.where(w_s[j, sw:sw + 24] >= 0.5)[0]
                if wo.size:
                    wf = sw + int(wo[0])
                    we = np.where(w_s[j, wf:] < 0.5)[0]
                    ro0 = float(r_grid[wf + we[0]]) if we.size else ri0 + 5.0
                else:
                    ro0 = ri0 + 5.0

                idx = np.where((r_grid >= max(3.0, ri0 - 4.5)) & (r_grid <= min(28.0, ri0 + 4.5)))[0]
                g_plv = -np.gradient(p_lv[j], dr)
                sc_in = -grad[j, idx] + 15.0 * g_plv[idx] - 0.8 * (r_grid[idx] - ri0) ** 2
                r_in[j] = r_grid[idx[int(np.argmax(sc_in))]]

                idx2 = np.where((r_grid >= max(r_in[j] + 1.8, ro0 - 4.5)) & (r_grid <= min(32.5, ro0 + 4.5)))[0]
                if idx2.size:
                    g_pw = -np.gradient(p_w[j], dr)
                    sc_out = grad[j, idx2] + 15.0 * g_pw[idx2] - 0.8 * (r_grid[idx2] - ro0) ** 2
                    r_out[j] = r_grid[idx2[int(np.argmax(sc_out))]]
                else:
                    r_out[j] = r_in[j] + 4.0

            r_in = ndimage.gaussian_filter1d(r_in, sigma=1.8, mode="wrap")
            r_out = ndimage.gaussian_filter1d(r_out, sigma=1.8, mode="wrap")
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            r_in = np.clip(r_in, 3.0, max(3.0, bmin - 1.5))
            r_out = np.clip(r_out, r_in + 1.5, bmin)
            for _ in range(6):
                for arr in (r_in, r_out):
                    for j in range(72):
                        jn = (j + 1) % 72
                        d = arr[jn] - arr[j]
                        if abs(d) > 3.95:
                            m = 0.5 * (arr[j] + arr[jn])
                            s = 1.975 if d > 0 else -1.975
                            arr[j], arr[jn] = m - s, m + s
                r_in = np.clip(r_in, 3.0, max(3.0, bmin - 1.5))
                r_out = np.clip(r_out, r_in + 1.5, bmin)
            out[t, 0] = r_in
            out[t, 1] = r_out
        return out
'''

CTRL_5_STRONG_SPATIOTEMP_EXT = CTRL_4_STRONG_BASELINE_EXT.replace(
    "            out[t, 0] = r_in\n            out[t, 1] = r_out\n        return out",
    """            out[t, 0] = r_in
            out[t, 1] = r_out
        # Add mild periodic temporal smoothing (keep k<=3) in centroid-relative polar coords
        # Still lacks global center tracking, papillary-aware 3-layer model & dropout weighting
        for ch in (0, 1):
            ft = np.fft.rfft(out[:, ch, :], axis=0)
            kt = np.fft.rfftfreq(T) * T
            ft[kt > 3.5] *= 0.25
            out[:, ch, :] = np.fft.irfft(ft, n=T, axis=0)
        for t in range(T):
            cy, cx = float(centers[t, 0]), float(centers[t, 1])
            bmin = min(cy, H - 1.0 - cy, cx, W - 1.0 - cx, 33.0)
            out[t, 0] = np.clip(out[t, 0], 3.0, max(3.0, bmin - 1.5))
            out[t, 1] = np.clip(out[t, 1], out[t, 0] + 1.5, bmin)
        return out""",
)

CONTROLS = [
    ("ctrl1_nop", None),
    ("ctrl2_standalone_bypass", PREFIX + CTRL_2_BYPASS_EXT),
    ("ctrl3_decoupled_perframe", PREFIX + CTRL_3_DECOUPLED_EXT),
    ("ctrl4_strong_competent_baseline", PREFIX + CTRL_4_STRONG_BASELINE_EXT),
    ("ctrl5_strong_spatiotemp_classical", PREFIX + CTRL_5_STRONG_SPATIOTEMP_EXT),
]


def run_one(name: str, comp_src: str | None) -> dict:
    log_dir = CTRL_DIR / f"logs_{name}"
    log_dir.mkdir(parents=True, exist_ok=True)
    for f in log_dir.iterdir():
        f.unlink()

    mounts = [
        "-v", f"{TASK_DIR / 'tests'}:/tests:ro",
        "-v", f"{log_dir}:/logs/verifier",
    ]
    tmp_comp = None
    if comp_src is not None:
        tmp_comp = CTRL_DIR / f"{name}_component.py"
        tmp_comp.write_text(comp_src, encoding="utf-8")
        mounts += ["-v", f"{tmp_comp}:/workspace/component.py:ro"]

    cmd = [
        "docker", "run", "--rm", "--cpus=2", "--memory=4g",
        "--network=none",
        *mounts,
        IMAGE, "bash", "/tests/test.sh",
    ]
    res = subprocess.run(cmd, capture_output=True, text=True)
    reward = float((log_dir / "reward.txt").read_text().strip())
    data = json.loads((log_dir / "results.json").read_text())
    print(f"[{name}] rc={res.returncode} reward={reward} counts={data['counts']} elapsed={data.get('elapsed_sec')}s")
    if data.get("pooled"):
        p = data["pooled"]
        print(f"   pooled: lv={p['lv_loss']:.5f} w={p['wall_loss']:.5f} s={p['wall_surf_mm']:.4f} a={p['area_rate']:.4f} th={p['sector_thick_mm']:.4f}")
        failed_regs = [r for r, v in data.get("regimes", {}).items() if not v["sla_ok"]]
        print(f"   failed_regimes ({len(failed_regs)}/12): {failed_regs}")
    else:
        print(f"   abort_reason={data.get('abort_reason')} families={ {k: v['pass'] for k, v in data.get('families', {}).items()} }")
    return data


if __name__ == "__main__":
    summary = {}
    for name, src in CONTROLS:
        summary[name] = run_one(name, src)
    (CTRL_DIR / "controls_summary.json").write_text(
        json.dumps(
            {
                k: {
                    "reward": v["reward"],
                    "counts": v["counts"],
                    "elapsed_sec": v.get("elapsed_sec"),
                    "pooled": v.get("pooled", {}),
                    "abort_reason": v.get("abort_reason", ""),
                }
                for k, v in summary.items()
            },
            indent=2,
        ),
        encoding="utf-8",
    )
