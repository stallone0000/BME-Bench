"""Isolated Stage 1 runner: executes PulseSeries.recover in its own Python process.

Strict contract enforcement:
- Imports /workspace/series.py with /workspace on sys.path.
- Captures stdout around every recover() call (must be empty).
- Checks output type, shape, dtype, finiteness, and hard bounds on every call.
- Tests determinism (repeated identical call) and order-independence (reversed pair).
- Reports peak RSS in MiB.
"""

import contextlib
import io
import json
import resource
import sys
import traceback
import numpy as np

sys.path.insert(0, "/workspace")


def _check_w_bounds(w):
    if type(w) is not np.ndarray:
        return f"wrong type: {type(w)}"
    if w.shape != (1200,):
        return f"wrong shape: {w.shape}"
    if w.dtype != np.float64:
        return f"wrong dtype: {w.dtype}"
    if not np.isfinite(w).all():
        return "non-finite values in w"
    mean_abs = float(abs(np.mean(w)))
    std_dev = float(abs(np.std(w, ddof=0) - 1.0))
    max_abs = float(np.max(np.abs(w)))
    if mean_abs > 1e-6:
        return f"|mean(w)|={mean_abs:.3e} > 1e-6"
    if std_dev > 1e-6:
        return f"|std(w)-1|={std_dev:.3e} > 1e-6"
    if max_abs > 6.0:
        return f"max(|w|)={max_abs:.6f} > 6.0"
    return None


def main():
    in_path, out_w_path, out_meta_path = sys.argv[1], sys.argv[2], sys.argv[3]
    meta = {
        "ok": False,
        "error": None,
        "stdout_bytes": 0,
        "bound_violations": [],
        "determinism_ok": False,
        "order_independence_ok": False,
        "probe_violations": [],
        "peak_rss_mib": 0.0,
    }
    try:
        from series import PulseSeries

        data = np.load(in_path)
        regions_all = data["regions"]      # (M, 8, 1200)
        contexts_all = data["contexts"]    # (M, 3, 1200)
        probe_reg = data["probe_regions"]  # (P, 8, 1200)
        probe_ctx = data["probe_contexts"] # (P, 3, 1200)

        M = regions_all.shape[0]
        W = np.empty((M, 1200), dtype=np.float64)
        stdout_buf = io.StringIO()

        for i in range(M):
            reg_i = np.array(regions_all[i], dtype=np.float64, copy=True)
            ctx_i = np.array(contexts_all[i], dtype=np.float64, copy=True)
            with contextlib.redirect_stdout(stdout_buf):
                w = PulseSeries.recover(reg_i, ctx_i)
            err = _check_w_bounds(w)
            if err is not None:
                meta["bound_violations"].append({"index": i, "error": err})
                W[i] = 0.0
            else:
                W[i] = w

        # Determinism & order-independence checks on records 0 and 1
        with contextlib.redirect_stdout(stdout_buf):
            w1_again = PulseSeries.recover(
                np.array(regions_all[1], dtype=np.float64, copy=True),
                np.array(contexts_all[1], dtype=np.float64, copy=True),
            )
            w0_again = PulseSeries.recover(
                np.array(regions_all[0], dtype=np.float64, copy=True),
                np.array(contexts_all[0], dtype=np.float64, copy=True),
            )
        meta["determinism_ok"] = bool(np.array_equal(W[0], w0_again))
        meta["order_independence_ok"] = bool(np.array_equal(W[1], w1_again) and np.array_equal(W[0], w0_again))

        # Boundary / stability probes
        P = probe_reg.shape[0]
        W_probe = np.empty((P, 1200), dtype=np.float64)
        for p in range(P):
            with contextlib.redirect_stdout(stdout_buf):
                wp = PulseSeries.recover(
                    np.array(probe_reg[p], dtype=np.float64, copy=True),
                    np.array(probe_ctx[p], dtype=np.float64, copy=True),
                )
            err = _check_w_bounds(wp)
            if err is not None:
                meta["probe_violations"].append({"probe_index": p, "error": err})
                W_probe[p] = 0.0
            else:
                W_probe[p] = wp

        meta["stdout_bytes"] = len(stdout_buf.getvalue())
        meta["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        np.savez(out_w_path, W=W, W_probe=W_probe)
        meta["ok"] = True
    except Exception:
        meta["error"] = traceback.format_exc()
        meta["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
