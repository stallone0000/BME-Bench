"""Isolated receiver subprocess invoked by the blind hidden grader."""
from __future__ import annotations

import hashlib
import json
import os
import resource
import sys
import time
import traceback
import contextlib
from pathlib import Path

import numpy as np
import torch


def _state_digests(module: torch.nn.Module) -> dict[str, str]:
    digests = {}
    for k, v in module.state_dict().items():
        t = v.detach().cpu().contiguous()
        digests[k] = hashlib.sha256(t.numpy().tobytes()).hexdigest()
    return digests


def _snapshot_inputs(received, indices, side, sigma) -> list[str]:
    snaps = []
    for tup in ((received,), indices, side, sigma):
        for arr in tup:
            snaps.append((arr.dtype.str, arr.shape, arr.strides, hashlib.sha256(arr.tobytes()).hexdigest()))
    return snaps


def main() -> int:
    os.environ["OPENBLAS_NUM_THREADS"] = "1"
    os.environ["OMP_NUM_THREADS"] = "1"
    os.environ["MKL_NUM_THREADS"] = "1"
    torch.set_num_threads(1)

    workspace = sys.argv[1]
    sys.path.insert(0, workspace)
    os.chdir(workspace)

    try:
        import backbone
        from instrument import Instrument

        device = Instrument(800)
        device.eval()
        class_ok = (type(device.patch_embed) is backbone.MultiScalePatchEmbedding)
        before_state = _state_digests(device)
    except Exception as exc:
        sys.stdout.write(json.dumps({
            "ok": False,
            "stage": "init",
            "error": f"{type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        }) + "\n")
        sys.stdout.flush()
        return 1

    sys.stdout.write(json.dumps({"ok": True, "stage": "init", "class_ok": class_ok}) + "\n")
    sys.stdout.flush()

    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        cmd = json.loads(line)
        if cmd.get("cmd") == "quit":
            after_state = _state_digests(device)
            maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            sys.stdout.write(json.dumps({
                "ok": True,
                "stage": "quit",
                "state_intact": (before_state == after_state),
                "maxrss_kb": int(maxrss_kb),
            }) + "\n")
            sys.stdout.flush()
            return 0

        if cmd.get("cmd") == "call":
            in_path = Path(cmd["in_path"])
            out_path = Path(cmd["out_path"])
            try:
                if cmd["reset"]:
                    device = Instrument(800)
                    if type(device.patch_embed) is not backbone.MultiScalePatchEmbedding or _state_digests(device) != before_state:
                        raise RuntimeError("invalid instrument on stream reset")
                data = np.load(in_path, allow_pickle=False)
                received = np.ascontiguousarray(data["received"], dtype=np.float32)
                indices = tuple(np.ascontiguousarray(data[f"indices_{g}"], dtype=np.int64) for g in range(3))
                side = tuple(np.ascontiguousarray(data[f"side_{g}"], dtype=np.float32) for g in range(3))
                sigma = tuple(np.ascontiguousarray(data[f"sigma_{g}"], dtype=np.float64) for g in range(3))
                data.close()

                before_in = _snapshot_inputs(received, indices, side, sigma)
                t0 = time.perf_counter()
                with contextlib.redirect_stdout(sys.stderr):
                    y = device.patch_embed.recover(received, indices, side, sigma)
                elapsed = time.perf_counter() - t0
                after_in = _snapshot_inputs(received, indices, side, sigma)

                mutated = (before_in != after_in)
                is_ndarray = isinstance(y, np.ndarray)
                dtype_ok = bool(is_ndarray and y.dtype == np.float32)
                shape_ok = bool(is_ndarray and tuple(y.shape) == tuple(received.shape))

                if dtype_ok and shape_ok:
                    np.save(out_path, y, allow_pickle=False)

                mid_state = _state_digests(device)
                maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                sys.stdout.write(json.dumps({
                    "ok": True,
                    "stage": "call",
                    "elapsed_s": float(elapsed),
                    "mutated": bool(mutated),
                    "is_ndarray": bool(is_ndarray),
                    "dtype_ok": bool(dtype_ok),
                    "shape_ok": bool(shape_ok),
                    "state_intact": (before_state == mid_state),
                    "maxrss_kb": int(maxrss_kb),
                }) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                maxrss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
                sys.stdout.write(json.dumps({
                    "ok": False,
                    "stage": "call",
                    "error": f"{type(exc).__name__}: {exc}",
                    "traceback": traceback.format_exc(),
                    "maxrss_kb": int(maxrss_kb),
                }) + "\n")
                sys.stdout.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
