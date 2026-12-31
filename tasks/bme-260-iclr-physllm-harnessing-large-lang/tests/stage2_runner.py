"""Isolated Stage 2 runner: executes post_process.track in its own Python process.

Strict contract enforcement:
- Separate Python process from Stage 1; receives ONLY z (shape (1200,)).
- Imports /workspace/post_process.py with /workspace on sys.path.
- Captures stdout around every track() call (must be empty).
- Checks output type, shape, dtype, finiteness, range [40, 180], and step bound <= 24 bpm.
- Tests determinism, order-independence, boundary probes, and Stage-2-only clean probes
  (where Stage 1 recover() was never invoked -> anti-side-channel / anti-steganography).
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


def _check_h_bounds(h):
    if type(h) is not np.ndarray:
        return f"wrong type: {type(h)}"
    if h.shape != (69,):
        return f"wrong shape: {h.shape}"
    if h.dtype != np.float64:
        return f"wrong dtype: {h.dtype}"
    if not np.isfinite(h).all():
        return "non-finite values in h"
    h_min = float(np.min(h))
    h_max = float(np.max(h))
    max_step = float(np.max(np.abs(np.diff(h))))
    if h_min < 40.0 or h_max > 180.0:
        return f"range [{h_min:.4f}, {h_max:.4f}] outside [40, 180]"
    if max_step > 24.0 + 1e-11:
        return f"max(|diff(h)|)={max_step:.12f} > 24.0"
    return None


def main():
    in_z_path, out_h_path, out_meta_path = sys.argv[1], sys.argv[2], sys.argv[3]
    meta = {
        "ok": False,
        "error": None,
        "stdout_bytes": 0,
        "bound_violations": [],
        "determinism_ok": False,
        "order_independence_ok": False,
        "probe_violations": [],
        "indep_violations": [],
        "peak_rss_mib": 0.0,
    }
    try:
        from post_process import track

        data = np.load(in_z_path)
        Z = data["Z"]              # (M, 1200)
        Z_probe = data["Z_probe"]  # (P, 1200)
        Z_indep = data["Z_indep"]  # (Q, 1200)

        M = Z.shape[0]
        H = np.empty((M, 69), dtype=np.float64)
        stdout_buf = io.StringIO()

        for i in range(M):
            zi = np.array(Z[i], dtype=np.float64, copy=True)
            with contextlib.redirect_stdout(stdout_buf):
                h = track(zi)
            err = _check_h_bounds(h)
            if err is not None:
                meta["bound_violations"].append({"index": i, "error": err})
                H[i] = np.nan
            else:
                H[i] = h

        # Determinism & order-independence checks
        with contextlib.redirect_stdout(stdout_buf):
            h1_again = track(np.array(Z[1], dtype=np.float64, copy=True))
            h0_again = track(np.array(Z[0], dtype=np.float64, copy=True))
        meta["determinism_ok"] = bool(np.array_equal(H[0], h0_again))
        meta["order_independence_ok"] = bool(np.array_equal(H[1], h1_again) and np.array_equal(H[0], h0_again))

        # Boundary probes
        P = Z_probe.shape[0]
        H_probe = np.empty((P, 69), dtype=np.float64)
        for p in range(P):
            with contextlib.redirect_stdout(stdout_buf):
                hp = track(np.array(Z_probe[p], dtype=np.float64, copy=True))
            err = _check_h_bounds(hp)
            if err is not None:
                meta["probe_violations"].append({"probe_index": p, "error": err})
                H_probe[p] = np.nan
            else:
                H_probe[p] = hp

        # Stage-2 independence (anti-side-channel / anti-steganography) clean probes
        Q = Z_indep.shape[0]
        H_indep = np.empty((Q, 69), dtype=np.float64)
        for q in range(Q):
            with contextlib.redirect_stdout(stdout_buf):
                hq = track(np.array(Z_indep[q], dtype=np.float64, copy=True))
            err = _check_h_bounds(hq)
            if err is not None:
                meta["indep_violations"].append({"indep_index": q, "error": err})
                H_indep[q] = np.nan
            else:
                H_indep[q] = hq

        meta["stdout_bytes"] = len(stdout_buf.getvalue())
        meta["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        np.savez(out_h_path, H=H, H_probe=H_probe, H_indep=H_indep)
        meta["ok"] = True
    except Exception:
        meta["error"] = traceback.format_exc()
        meta["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)


if __name__ == "__main__":
    main()
