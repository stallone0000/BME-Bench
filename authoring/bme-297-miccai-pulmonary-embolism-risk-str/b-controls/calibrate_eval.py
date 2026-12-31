"""Fast calibration harness to evaluate Role B controls & physics sanity solver
on our independent 12-regime generator (using N cases per regime for fast iteration).
"""
import importlib.util
import sys
import time
import numpy as np

sys.path.insert(0, "/workspace")
sys.path.insert(0, "/controls")

import pipeline
import generator as gen


def load_mod(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def score_case(raw, truth, d_pred, f_pred):
    F = truth["field"]
    d_true = truth["shifts"]
    e_arr = f_pred - F

    D = float(np.mean(np.abs(d_pred - d_true)))
    U = float(np.mean(np.maximum(-e_arr, 0.0)))
    S = float(np.mean(f_pred[F == 0.0]))

    cell_vol = np.pi * (raw["radius"][:, 0, 4:36] ** 2) * raw["spacing"][:, None] / 1000.0
    V_true = float(np.sum(F * cell_vol))
    V_pred = float(np.sum(f_pred * cell_vol))
    V = abs(V_pred - V_true)

    g = pipeline.tree(raw["parent"], raw["level"])
    idx_true = pipeline.indices(g, F)
    idx_pred = pipeline.indices(g, f_pred)
    dQ = abs(idx_pred[0] - idx_true[0])
    dC = abs(idx_pred[1] - idx_true[1])
    dP = abs(idx_pred[2] - idx_true[2])
    dG = abs(idx_pred[3] - idx_true[3])
    I = 0.5 * (dQ + (dC + dP + dG) / 3.0)

    e_pad = np.pad(e_arr, ((0, 0), (1, 1)), mode="constant", constant_values=0.0)
    B = float(np.mean(np.abs(np.diff(e_pad, axis=1))))
    return np.array([D, U, S, V, I, B], dtype=np.float64)


def run_eval(mod_path: str, n_per_regime: int = 64):
    mod = load_mod(mod_path, "cand_mod")
    pipeline.vn_g.register = mod.register
    pipeline.scores.recover = mod.recover

    axes = ["D", "U", "S", "V", "I", "B"]
    t0 = time.perf_counter()
    reg_means = {}
    fails = []
    for r in range(1, 13):
        rng = gen.regime_rng(r)
        spec = gen.REGIME_SPECS[r]
        acc = np.zeros(6, dtype=np.float64)
        for _ in range(n_per_regime):
            raw, truth = gen.generate_case(spec, rng)
            d_pred, f_pred = pipeline.solve(raw)
            acc += score_case(raw, truth, d_pred, f_pred)
        m = acc / n_per_regime
        reg_means[r] = m
        lim = gen.LIMITS[r]
        row_status = []
        for k, ax in enumerate(axes):
            ratio = m[k] / lim[ax]
            ok = m[k] <= lim[ax]
            if not ok:
                fails.append((r, ax, m[k], lim[ax]))
            mark = "OK" if ok else "FAIL"
            row_status.append(f"{ax}={m[k]:.5f}({ratio*100:4.0f}%){'*' if not ok else ''}")
        print(f"G{r:02d} ({spec.name:25s}): " + "  ".join(row_status))

    pooled = np.mean([reg_means[r] for r in range(1, 13)], axis=0)
    p_status = []
    for k, ax in enumerate(axes):
        ratio = pooled[k] / gen.POOLED_LIMITS[ax]
        ok = pooled[k] <= gen.POOLED_LIMITS[ax]
        if not ok:
            fails.append(("Pooled", ax, pooled[k], gen.POOLED_LIMITS[ax]))
        p_status.append(f"{ax}={pooled[k]:.5f}({ratio*100:4.0f}%){'*' if not ok else ''}")
    dt = time.perf_counter() - t0
    print(f"POOLED ({n_per_regime*12} cases, {dt:.1f}s): " + "  ".join(p_status))
    print(f"TOTAL FAILURES: {len(fails)} -> {fails[:10]}")
    print()


if __name__ == "__main__":
    n = int(sys.argv[1]) if len(sys.argv) > 1 else 64
    for path in sys.argv[2:]:
        print(f"=== {path} ===")
        run_eval(path, n_per_regime=n)
