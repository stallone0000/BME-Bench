"""Isolated stage worker process for Stage 1 (SensorGraph.restore) or Stage 2 (Trajectory.decode)."""

from __future__ import annotations

import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np


def _read_exact(stream, nbytes: int) -> bytes:
    buf = bytearray()
    while len(buf) < nbytes:
        chunk = stream.read(nbytes - len(buf))
        if not chunk:
            raise EOFError("Unexpected EOF on worker stdin")
        buf.extend(chunk)
    return bytes(buf)


def _recv_msg(stream):
    hdr = stream.read(4)
    if not hdr:
        return None
    if len(hdr) < 4:
        raise EOFError("Truncated header")
    (length,) = struct.unpack(">I", hdr)
    payload = _read_exact(stream, length)
    return pickle.loads(payload)


def _send_msg(stream, obj) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack(">I", len(payload)))
    stream.write(payload)
    stream.flush()


def _get_peak_rss_mb() -> float:
    # On Linux, ru_maxrss is in KiB.
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_maxrss) / 1024.0


def _make_readonly(*arrs: np.ndarray) -> None:
    for a in arrs:
        a.flags.writeable = False


def _validate_array(arr, expected_shape: tuple[int, ...], name: str) -> str | None:
    if type(arr) is not np.ndarray:
        return f"{name}: expected plain numpy.ndarray, got {type(arr).__name__}"
    if arr.dtype != np.float64:
        return f"{name}: expected float64, got {arr.dtype}"
    if arr.shape != expected_shape:
        return f"{name}: expected shape {expected_shape}, got {arr.shape}"
    if not np.isfinite(arr).all():
        return f"{name}: contains non-finite values (NaN or Inf)"
    return None


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: worker.py <stage1|stage2> <isolated_workdir>\n")
        return 2
    stage = sys.argv[1]
    workdir = sys.argv[2]
    os.chdir(workdir)
    sys.path.insert(0, workdir)

    stdin_bin = sys.stdin.buffer
    stdout_bin = sys.stdout.buffer

    try:
        if stage == "stage1":
            import graph as cand_graph
            fn = cand_graph.SensorGraph.restore
        elif stage == "stage2":
            import ref_graph
            import trajectory as cand_traj
            fn = cand_traj.Trajectory.decode
        else:
            raise ValueError(f"Unknown stage: {stage}")
    except Exception:
        _send_msg(stdout_bin, {"ok": False, "error": f"Import failure:\n{traceback.format_exc()}", "peak_rss_mb": _get_peak_rss_mb()})
        return 1

    _send_msg(stdout_bin, {"ok": True, "ready": True, "peak_rss_mb": _get_peak_rss_mb()})

    while True:
        req = _recv_msg(stdin_bin)
        if req is None or req.get("cmd") == "quit":
            break
        try:
            if stage == "stage1":
                eeg = np.array(req["eeg"], dtype=np.float64, copy=True)
                xyz = np.array(req["xyz"], dtype=np.float64, copy=True)
                lead = np.array(req["lead"], dtype=np.float64, copy=True)
                gradient = np.array(req["gradient"], dtype=np.float64, copy=True)
                nuisance = np.array(req["nuisance"], dtype=np.float64, copy=True)
                sigma = np.array(req["sigma"], dtype=np.float64, copy=True)
                _make_readonly(eeg, xyz, lead, gradient, nuisance, sigma)

                out = fn(eeg, xyz, lead, gradient, nuisance, sigma)
                if not isinstance(out, tuple) or len(out) != 2:
                    raise ValueError(f"restore must return a 2-tuple (z, d), got {type(out).__name__}")
                z, d = out
                n = len(eeg)
                err = _validate_array(z, (n, 12), "z") or _validate_array(d, (n, 2), "d")
                if err is not None:
                    raise ValueError(err)
                _send_msg(stdout_bin, {
                    "ok": True,
                    "z": np.ascontiguousarray(z, dtype=np.float64),
                    "d": np.ascontiguousarray(d, dtype=np.float64),
                    "peak_rss_mb": _get_peak_rss_mb(),
                })
            else:
                tokens = np.array(req["tokens"], dtype=np.float64, copy=True)
                xyz = np.array(req["xyz"], dtype=np.float64, copy=True)
                lead = np.array(req["lead"], dtype=np.float64, copy=True)
                atlas = np.array(req["atlas"], dtype=np.float64, copy=True)
                _make_readonly(tokens, xyz, lead, atlas)

                g_inst = ref_graph.SensorGraph(xyz, lead)
                # Snapshot all parameters and buffers to guarantee immutability
                before_snap = {
                    k: v.detach().cpu().numpy().copy()
                    for k, v in g_inst.state_dict().items()
                }
                a = fn(tokens, g_inst, lead, atlas)
                n = len(tokens)
                err = _validate_array(a, (n, 6), "a")
                if err is not None:
                    raise ValueError(err)

                after_sd = g_inst.state_dict()
                if set(after_sd.keys()) != set(before_snap.keys()):
                    raise ValueError("Trajectory.decode modified graph state_dict keys")
                for k, v_before in before_snap.items():
                    v_after = after_sd[k].detach().cpu().numpy()
                    if not np.array_equal(v_before, v_after):
                        raise ValueError(f"Trajectory.decode mutated fixed graph parameter/buffer '{k}'")

                _send_msg(stdout_bin, {
                    "ok": True,
                    "a": np.ascontiguousarray(a, dtype=np.float64),
                    "peak_rss_mb": _get_peak_rss_mb(),
                })
        except Exception:
            _send_msg(stdout_bin, {
                "ok": False,
                "error": traceback.format_exc(),
                "peak_rss_mb": _get_peak_rss_mb(),
            })

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
