"""Isolated single-process worker executing candidate driver.reconstruct."""
from __future__ import annotations

import os
import pickle
import resource
import struct
import sys
import traceback
from typing import Any, Dict, List, Tuple

import numpy as np


def _read_exact(fd: int, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        b = os.read(fd, rem)
        if not b:
            raise EOFError("IPC pipe closed")
        chunks.append(b)
        rem -= len(b)
    return b"".join(chunks)


def _recv_msg(fd: int) -> Any:
    hdr = _read_exact(fd, 4)
    (length,) = struct.unpack(">I", hdr)
    payload = _read_exact(fd, length)
    return pickle.loads(payload)


def _send_msg(fd: int, obj: Any) -> None:
    payload = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    hdr = struct.pack(">I", len(payload))
    view = memoryview(hdr + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise BrokenPipeError("IPC pipe write failed")
        sent += n


def _peak_rss_kib() -> int:
    s = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    c = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    return int(max(s, c))


def _snapshot_scan(scan: Dict[str, np.ndarray]) -> Dict[str, Tuple[Tuple[int, ...], str, bytes]]:
    snap = {}
    for k, v in scan.items():
        snap[k] = (tuple(v.shape), str(v.dtype), v.tobytes())
    return snap


def _check_scan_unchanged(
    scan: Dict[str, np.ndarray],
    snap: Dict[str, Tuple[Tuple[int, ...], str, bytes]],
) -> Tuple[bool, str]:
    if not isinstance(scan, dict):
        return False, "scan is no longer a dict"
    if set(scan.keys()) != set(snap.keys()):
        return False, f"scan keys mutated: {sorted(scan.keys())} vs {sorted(snap.keys())}"
    for k, (sh, dt, raw) in snap.items():
        v = scan[k]
        if not isinstance(v, np.ndarray):
            return False, f"scan['{k}'] is no longer ndarray"
        if tuple(v.shape) != sh:
            return False, f"scan['{k}'] shape mutated: {v.shape} vs {sh}"
        if str(v.dtype) != dt:
            return False, f"scan['{k}'] dtype mutated: {v.dtype} vs {dt}"
        if v.tobytes() != raw:
            return False, f"scan['{k}'] array contents mutated"
    return True, ""


def _validate_outputs(
    res: Any, N: int, K: int, B: int, F: int
) -> Tuple[bool, str, Tuple[np.ndarray, np.ndarray, np.ndarray] | None]:
    if not isinstance(res, (tuple, list)) or len(res) != 3:
        return False, f"fit() must return 3-tuple (P, R, D), got {type(res).__name__}", None
    P, R, D = res
    specs = [
        ("P", P, (N, K), 0.0, 0.8),
        ("R", R, (B,), 0.6, 1.4),
        ("D", D, (F, 2), -2.0, 2.0),
    ]
    for name, arr, exp_shape, lo, hi in specs:
        if not isinstance(arr, np.ndarray):
            return False, f"{name} is not a NumPy ndarray (got {type(arr).__name__})", None
        if arr.dtype != np.float64:
            return False, f"{name} dtype is {arr.dtype}, expected float64", None
        if tuple(arr.shape) != exp_shape:
            return False, f"{name} shape is {arr.shape}, expected {exp_shape}", None
        if not np.all(np.isfinite(arr)):
            return False, f"{name} contains non-finite values", None
        amin = float(np.min(arr))
        amax = float(np.max(arr))
        if amin < lo or amax > hi:
            return False, f"{name} out of inclusive bounds [{lo}, {hi}]: [{amin}, {amax}]", None
    return True, "", (P, R, D)


def main() -> int:
    if len(sys.argv) != 3:
        sys.stderr.write("Usage: worker_host.py <read_fd> <write_fd>\n")
        return 2
    r_fd = int(sys.argv[1])
    w_fd = int(sys.argv[2])

    sys.path.insert(0, "/workspace")

    # Import workspace modules once
    try:
        import driver
        import gaussian_renderer
        import scene.gaussian_model as gm_mod
    except Exception:
        _send_msg(
            w_fd,
            {
                "ok": False,
                "stage": "import",
                "error": traceback.format_exc(),
                "peak_rss_kib": _peak_rss_kib(),
            },
        )
        return 1

    # Verify driver bindings match workspace modules
    orig_project = driver.project
    orig_prepare = driver.prepare
    orig_gm_cls = driver.GaussianModel
    orig_fit = orig_gm_cls.fit

    bindings_ok = (
        orig_project is gaussian_renderer.project
        and orig_prepare is gaussian_renderer.prepare
        and orig_gm_cls is gm_mod.GaussianModel
    )

    trace_state: Dict[str, Any] = {
        "active": False,
        "events": [],
        "prep_state": None,
        "fit_state": None,
        "fit_depth": 0,
    }

    def traced_project(*args, **kwargs):
        if trace_state["active"]:
            trace_state["events"].append("project")
        return orig_project(*args, **kwargs)

    def traced_prepare(*args, **kwargs):
        res = orig_prepare(*args, **kwargs)
        if trace_state["active"]:
            trace_state["events"].append("prepare")
            trace_state["prep_state"] = res
        return res

    def traced_fit(self, state):
        is_top = trace_state["active"] and trace_state["fit_depth"] == 0
        if is_top:
            trace_state["events"].append("fit")
            trace_state["fit_state"] = state
        trace_state["fit_depth"] += 1
        try:
            return orig_fit(self, state)
        finally:
            trace_state["fit_depth"] -= 1

    driver.project = traced_project
    driver.prepare = traced_prepare
    orig_gm_cls.fit = traced_fit

    _send_msg(
        w_fd,
        {
            "ok": True,
            "stage": "ready",
            "bindings_ok": bindings_ok,
            "peak_rss_kib": _peak_rss_kib(),
        },
    )

    while True:
        try:
            msg = _recv_msg(r_fd)
        except EOFError:
            break

        cmd = msg[0]
        if cmd == "shutdown":
            _send_msg(w_fd, {"ok": True, "peak_rss_kib": _peak_rss_kib()})
            break

        elif cmd == "parity":
            _, probe_scan, probe_cams, probe_offsets, probe_times = msg
            try:
                pc = orig_gm_cls(probe_scan)
                cov1 = np.asarray(pc.get_covariance(1))
                cov011 = np.asarray(pc.get_covariance([0, 1, 1]))
                uv, axial, radial = orig_project(pc, probe_cams, 60)

                # Supply offset table cleanly
                pc._time_opacity = probe_offsets.copy()
                try:
                    to = pc.get_time_opacity
                    if to is not pc._time_opacity and isinstance(to, np.ndarray):
                        to[:] = probe_offsets
                except Exception:
                    pass

                op_list = [gaussian_renderer.opacity_at(pc, float(t)) for t in probe_times]
                _send_msg(
                    w_fd,
                    {
                        "ok": True,
                        "cov1": cov1,
                        "cov011": cov011,
                        "uv": uv,
                        "axial": axial,
                        "radial": radial,
                        "opacities": op_list,
                        "peak_rss_kib": _peak_rss_kib(),
                    },
                )
            except Exception:
                _send_msg(
                    w_fd,
                    {
                        "ok": False,
                        "error": traceback.format_exc(),
                        "peak_rss_kib": _peak_rss_kib(),
                    },
                )

        elif cmd == "reconstruct":
            _, scan = msg
            N = int(scan["xyz"].shape[0])
            K = int(scan["knots"].shape[0])
            B = int(np.max(scan["branch"])) + 1
            F = int(scan["image"].shape[0])

            snap = _snapshot_scan(scan)
            trace_state["active"] = True
            trace_state["events"] = []
            trace_state["prep_state"] = None
            trace_state["fit_state"] = None
            trace_state["fit_depth"] = 0

            try:
                res = driver.reconstruct(scan)
            except Exception:
                trace_state["active"] = False
                _send_msg(
                    w_fd,
                    {
                        "ok": False,
                        "error": traceback.format_exc(),
                        "peak_rss_kib": _peak_rss_kib(),
                    },
                )
                continue
            finally:
                trace_state["active"] = False

            events: List[str] = list(trace_state["events"])
            state_same = trace_state["fit_state"] is trace_state["prep_state"]
            hooks_intact = (
                driver.project is traced_project
                and driver.prepare is traced_prepare
                and orig_gm_cls.fit is traced_fit
            )

            # Release references so state memory can be reclaimed
            trace_state["prep_state"] = None
            trace_state["fit_state"] = None

            immut_ok, immut_err = _check_scan_unchanged(scan, snap)
            out_ok, out_err, arrays = _validate_outputs(res, N, K, B, F)

            proto_errors = []
            if events != ["project", "prepare", "fit"]:
                proto_errors.append(f"call order violation: {events}")
            if not state_same:
                proto_errors.append("state passed to fit is not exact object returned by prepare")
            if not hooks_intact:
                proto_errors.append("driver bindings mutated during reconstruct")
            if not immut_ok:
                proto_errors.append(f"scan mutation: {immut_err}")
            if not out_ok:
                proto_errors.append(f"output validation: {out_err}")

            if proto_errors:
                _send_msg(
                    w_fd,
                    {
                        "ok": False,
                        "error": "; ".join(proto_errors),
                        "peak_rss_kib": _peak_rss_kib(),
                    },
                )
            else:
                P, R, D = arrays
                _send_msg(
                    w_fd,
                    {
                        "ok": True,
                        "P": np.ascontiguousarray(P, dtype=np.float64),
                        "R": np.ascontiguousarray(R, dtype=np.float64),
                        "D": np.ascontiguousarray(D, dtype=np.float64),
                        "peak_rss_kib": _peak_rss_kib(),
                    },
                )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
