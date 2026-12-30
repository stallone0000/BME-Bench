"""Isolated candidate worker runner. Never touches ground truth."""
import argparse
import hashlib
import importlib
import json
import os
import resource
import sys
import time
import traceback

import numpy as np


def _array_digest(arr):
    arr_c = np.ascontiguousarray(arr)
    return hashlib.sha256(arr_c.view(np.uint8)).hexdigest()


def _verify_readonly_batch(batch, digests):
    if set(batch.keys()) != set(digests.keys()):
        return False
    for k, d0 in digests.items():
        arr = batch[k]
        if not isinstance(arr, np.ndarray) or arr.flags.writeable or _array_digest(arr) != d0:
            return False
    return True


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage-dir", required=True)
    parser.add_argument("--in-npz", required=True)
    parser.add_argument("--out-npz", required=True)
    parser.add_argument("--meta-json", required=True)
    parser.add_argument("--perturb-drive", type=float, default=0.0)
    args = parser.parse_args()

    # Strip /tests, /workspace, and script directory from sys.path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    blocked = {script_dir, "/tests", "/workspace", ""}
    sys.path = [p for p in sys.path if os.path.abspath(p) not in blocked and p not in blocked]
    sys.path.insert(0, os.path.abspath(args.stage_dir))

    meta = {
        "ok": False,
        "error": None,
        "identify_calls": 0,
        "replay_calls": 0,
        "identify_sec": 0.0,
        "replay_sec": 0.0,
        "total_sec": 0.0,
        "peak_rss_kib": 0,
        "input_unmodified": True,
        "instrumentation_intact": True,
        "theta_is_plain_ndarray": False,
        "theta_dtype": None,
        "theta_shape": None,
        "out_is_plain_ndarray": False,
        "out_dtype": None,
        "out_shape": None,
    }

    t_start = time.monotonic()
    try:
        loaded = np.load(args.in_npz, allow_pickle=False)
        batch = {}
        digests = {}
        for k in loaded.files:
            arr = np.array(loaded[k], copy=True)
            arr.flags.writeable = False
            batch[k] = arr
            digests[k] = _array_digest(arr)
        loaded.close()

        # Import column first and instrument column.advance BEFORE importing network
        column = importlib.import_module("column")
        orig_advance = column.advance
        phase = {"mode": "idle"}
        counts = {"identify": 0, "replay": 0}
        perturb = float(args.perturb_drive)

        def wrapped_advance(state, theta, drive):
            m = phase["mode"]
            if m in counts:
                counts[m] += 1
            if perturb != 0.0:
                drive = drive + perturb
            return orig_advance(state, theta, drive)

        column.advance = wrapped_advance
        network = importlib.import_module("network")

        # Execute column.identify(batch)
        phase["mode"] = "identify"
        t0 = time.monotonic()
        theta = column.identify(batch)
        meta["identify_sec"] = time.monotonic() - t0
        phase["mode"] = "idle"
        meta["identify_calls"] = int(counts["identify"])

        if column.advance is not wrapped_advance:
            meta["instrumentation_intact"] = False
        if not _verify_readonly_batch(batch, digests):
            meta["input_unmodified"] = False

        meta["theta_is_plain_ndarray"] = (type(theta) is np.ndarray)
        if isinstance(theta, np.ndarray):
            meta["theta_dtype"] = str(theta.dtype)
            meta["theta_shape"] = list(theta.shape)
            theta_ro = np.array(theta, copy=True)
            theta_ro.flags.writeable = False
            theta_digest = _array_digest(theta_ro)
        else:
            raise TypeError(f"identify returned {type(theta).__name__}, expected numpy.ndarray")

        # Execute network.replay(batch, theta)
        phase["mode"] = "replay"
        t1 = time.monotonic()
        out = network.replay(batch, theta_ro)
        meta["replay_sec"] = time.monotonic() - t1
        phase["mode"] = "idle"
        meta["replay_calls"] = int(counts["replay"])

        if column.advance is not wrapped_advance:
            meta["instrumentation_intact"] = False

        meta["out_is_plain_ndarray"] = (type(out) is np.ndarray)
        if isinstance(out, np.ndarray):
            meta["out_dtype"] = str(out.dtype)
            meta["out_shape"] = list(out.shape)
        else:
            raise TypeError(f"replay returned {type(out).__name__}, expected numpy.ndarray")

        # Verify read-only integrity of batch and theta after replay
        if theta_ro.flags.writeable or _array_digest(theta_ro) != theta_digest:
            meta["input_unmodified"] = False
        if not _verify_readonly_batch(batch, digests):
            meta["input_unmodified"] = False

        np.savez(args.out_npz, theta=theta_ro, out=np.asarray(out))
        meta["ok"] = True
    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
    finally:
        meta["total_sec"] = time.monotonic() - t_start
        meta["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        with open(args.meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f)


if __name__ == "__main__":
    main()
