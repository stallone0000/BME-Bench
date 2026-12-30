"""Isolated unprivileged worker runner for candidate evaluation."""
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback
import numpy as np


def _digest_array(arr):
    h = hashlib.sha256()
    h.update(str(arr.shape).encode("ascii"))
    h.update(str(arr.dtype).encode("ascii"))
    h.update(np.ascontiguousarray(arr).view(np.uint8).tobytes())
    return h.hexdigest()


def main():
    if len(sys.argv) != 5:
        sys.stderr.write("usage: worker.py <batch.npz> <out_dir> <shift_hz> <meta.json>\n")
        sys.exit(2)

    batch_path = sys.argv[1]
    out_dir = sys.argv[2]
    shift_hz = float(sys.argv[3])
    meta_path = sys.argv[4]

    meta = {
        "ok": False,
        "error": None,
        "identify_calls": 0,
        "replay_calls": 0,
        "identify_sec": 0.0,
        "replay_sec": 0.0,
        "total_sec": 0.0,
        "peak_rss_mib": 0.0,
        "wrapper_intact": False,
        "inputs_unmodified": False,
        "theta_unmodified": False,
        "theta_valid": False,
        "out_valid": False,
    }

    t_start = time.perf_counter()
    try:
        run_dir = os.path.dirname(os.path.abspath(__file__))
        sys.path[:] = [run_dir] + [p for p in sys.path if p not in ("", run_dir, "/workspace", "/tests")]

        # Load batch arrays as read-only and snapshot digests
        npz = np.load(batch_path)
        batch = {}
        orig_keys = sorted(npz.files)
        orig_digests = {}
        for k in orig_keys:
            arr = np.array(npz[k], copy=True)
            arr.flags.writeable = False
            batch[k] = arr
            orig_digests[k] = _digest_array(arr)
        npz.close()

        B, N, _ = batch["basis"].shape
        L = batch["sham"].shape[2]

        # Import column first, wrap column.advance, then import network
        col = importlib.import_module("column")
        orig_advance = col.advance

        phase = ["init"]
        counts = {"identify": 0, "replay": 0}

        def wrapped_advance(state, theta, drive):
            if phase[0] == "identify":
                counts["identify"] += 1
            elif phase[0] == "replay":
                counts["replay"] += 1
            if shift_hz != 0.0:
                drive = drive + shift_hz
            return orig_advance(state, theta, drive)

        col.advance = wrapped_advance
        net = importlib.import_module("network")

        # Call identify
        phase[0] = "identify"
        t0 = time.perf_counter()
        theta = col.identify(batch)
        meta["identify_sec"] = time.perf_counter() - t0
        phase[0] = "between"

        wrapper_ok_1 = (col.advance is wrapped_advance)

        # Validate theta type, dtype, shape, finiteness
        theta_valid = (
            type(theta) is np.ndarray
            and theta.dtype == np.float64
            and theta.shape == (B, N, 4)
            and bool(np.isfinite(theta).all())
        )
        meta["theta_valid"] = theta_valid
        if not theta_valid:
            raise ValueError(
                f"invalid theta: type={type(theta).__name__}, "
                f"dtype={getattr(theta, 'dtype', None)}, shape={getattr(theta, 'shape', None)}"
            )

        # Prepare read-only copy for replay and snapshot digest
        theta_ro = np.array(theta, dtype=np.float64, copy=True)
        theta_ro.flags.writeable = False
        theta_digest = _digest_array(theta_ro)

        # Call replay
        phase[0] = "replay"
        t1 = time.perf_counter()
        out = net.replay(batch, theta_ro)
        meta["replay_sec"] = time.perf_counter() - t1
        phase[0] = "done"

        wrapper_ok_2 = (col.advance is wrapped_advance)
        meta["wrapper_intact"] = bool(wrapper_ok_1 and wrapper_ok_2)

        # Validate out type, dtype, shape, finiteness
        out_valid = (
            type(out) is np.ndarray
            and out.dtype == np.float64
            and out.shape == (B, N, 2, L, 3)
            and bool(np.isfinite(out).all())
        )
        meta["out_valid"] = out_valid
        if not out_valid:
            raise ValueError(
                f"invalid out: type={type(out).__name__}, "
                f"dtype={getattr(out, 'dtype', None)}, shape={getattr(out, 'shape', None)}"
            )

        # Verify batch and theta were not modified
        keys_ok = (sorted(batch.keys()) == orig_keys)
        vals_ok = keys_ok and all(
            isinstance(batch[k], np.ndarray) and _digest_array(batch[k]) == orig_digests[k]
            for k in orig_keys
        )
        meta["inputs_unmodified"] = bool(vals_ok)
        meta["theta_unmodified"] = bool(_digest_array(theta_ro) == theta_digest)

        meta["identify_calls"] = int(counts["identify"])
        meta["replay_calls"] = int(counts["replay"])

        np.save(os.path.join(out_dir, "theta.npy"), theta_ro)
        np.save(os.path.join(out_dir, "out.npy"), out)
        meta["ok"] = True
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}"
        sys.stderr.write(traceback.format_exc())
    finally:
        meta["total_sec"] = time.perf_counter() - t_start
        # On Linux ru_maxrss is in KiB
        meta["peak_rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0
        with open(meta_path, "w", encoding="utf-8") as fh:
            json.dump(meta, fh, indent=2)


if __name__ == "__main__":
    main()
