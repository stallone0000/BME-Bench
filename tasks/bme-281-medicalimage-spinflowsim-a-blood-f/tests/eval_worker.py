"""Unprivileged worker subprocess that imports /workspace/syn.py once and
evaluates pipenet.encode and pipenet.reconstruct on read-only arrays.
Communicates with the root grader over dedicated pipe FDs + IPC directory.
"""

import json
import os
import resource
import sys
import traceback
import numpy as np


def _get_peak_rss_bytes():
    # On Linux, ru_maxrss is in KiB
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


def _load_ro(path):
    arr = np.load(path, allow_pickle=False)
    arr.setflags(write=False)
    return arr


def _send(ack_f, payload):
    payload["peak_rss_bytes"] = _get_peak_rss_bytes()
    ack_f.write(json.dumps(payload) + "\n")
    ack_f.flush()


def main():
    cmd_fd = int(sys.argv[1])
    ack_fd = int(sys.argv[2])
    ipc_dir = sys.argv[3]

    os.chdir("/workspace")
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    cmd_f = os.fdopen(cmd_fd, "r", encoding="utf-8")
    ack_f = os.fdopen(ack_fd, "w", encoding="utf-8")

    try:
        import syn
        pipenet_cls = syn.pipenet
    except Exception as exc:
        _send(ack_f, {
            "ok": False,
            "error": f"Failed to import syn.pipenet: {type(exc).__name__}: {exc}",
            "traceback": traceback.format_exc(),
        })
        return

    _send(ack_f, {"ok": True, "stage": "imported"})

    cached = {}

    for line in cmd_f:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req["op"]

            if op == "quit":
                _send(ack_f, {"ok": True, "stage": "quit"})
                break

            elif op == "load_common_encode":
                cached["gradients"] = _load_ro(os.path.join(ipc_dir, req["gradients"]))
                _send(ack_f, {"ok": True})

            elif op == "load_common_reconstruct":
                cached["b"] = _load_ro(os.path.join(ipc_dir, req["b"]))
                cached["x"] = _load_ro(os.path.join(ipc_dir, req["x"]))
                cached["spectra"] = _load_ro(os.path.join(ipc_dir, req["spectra"]))
                cached["properties"] = _load_ro(os.path.join(ipc_dir, req["properties"]))
                _send(ack_f, {"ok": True})

            elif op == "encode":
                walk = _load_ro(os.path.join(ipc_dir, req["walk"]))
                if "gradients" in req and req["gradients"] is not None:
                    grads = _load_ro(os.path.join(ipc_dir, req["gradients"]))
                else:
                    grads = cached["gradients"]
                dt = float(req["dt"])
                out = pipenet_cls.encode(walk, grads, dt)
                arr = np.asarray(out)
                out_path = os.path.join(ipc_dir, req["out"])
                np.save(out_path, arr)
                _send(ack_f, {
                    "ok": True,
                    "shape": list(arr.shape),
                    "dtype": str(arr.dtype),
                })

            elif op == "reconstruct":
                y = _load_ro(os.path.join(ipc_dir, req["y"]))
                sigma = float(req["sigma"])
                ans = pipenet_cls.reconstruct(
                    y,
                    cached["b"],
                    cached["x"],
                    sigma,
                    cached["spectra"],
                    cached["properties"],
                )
                if not isinstance(ans, (tuple, list)) or len(ans) != 4:
                    raise TypeError(
                        f"reconstruct must return a 4-tuple (f, d, w, gain); got {type(ans).__name__}"
                    )
                names = ["f", "d", "w", "gain"]
                meta = {}
                for name, item in zip(names, ans):
                    arr = np.asarray(item)
                    np.save(os.path.join(ipc_dir, req["out_prefix"] + f"_{name}.npy"), arr)
                    meta[name] = {"shape": list(arr.shape), "dtype": str(arr.dtype)}
                _send(ack_f, {"ok": True, "meta": meta})

            else:
                raise ValueError(f"Unknown op: {op}")

        except Exception as exc:
            _send(ack_f, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
            })


if __name__ == "__main__":
    main()
