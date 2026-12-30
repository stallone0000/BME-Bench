"""Isolated persistent worker process for evaluating candidate code.

Runs strictly inside a clean staging directory containing only the three
contracted files (utils.py, src/calibrate.py, sde_lib.py) plus an empty
src/__init__.py, with /workspace excluded from sys.path.
Communicates via length-prefixed binary pickle frames on dedicated stdin/stdout
pipes while redirecting sys.stdout to sys.stderr so stray prints cannot break IPC.
"""
import hashlib
import os
import pickle
import resource
import struct
import sys
import traceback
from types import SimpleNamespace
import numpy as np


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    rem = n
    while rem > 0:
        buf = stream.read(rem)
        if not buf:
            return b""
        chunks.append(buf)
        rem -= len(buf)
    return b"".join(chunks)


def _recv_msg(stream):
    hdr = _read_exact(stream, 4)
    if not hdr:
        return None
    (length,) = struct.unpack("!I", hdr)
    payload = _read_exact(stream, length)
    if len(payload) != length:
        return None
    return pickle.loads(payload)


def _send_msg(stream, obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    stream.write(struct.pack("!I", len(data)))
    stream.write(data)
    stream.flush()


def _peak_rss_mib() -> float:
    # Read VmHWM from /proc/self/status when available; fallback to getrusage
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return float(parts[1]) / 1024.0
    except OSError:
        pass
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / 1024.0


def _capture_fixed_fingerprints(utils_mod, cal_mod, sde_mod) -> dict:
    """Capture code bytecode & constants of every fixed engine symbol."""
    targets = {
        "utils.FFT2c": utils_mod.FFT2c,
        "utils.IFFT2c": utils_mod.IFFT2c,
        "utils.fft": utils_mod.fft,
        "utils.ifft": utils_mod.ifft,
        "utils.orthogonal_csm": utils_mod.orthogonal_csm,
        "utils.phase_field": utils_mod.phase_field,
        "CalibrateRSC.__init__": cal_mod.CalibrateRSC.__init__,
        "CalibrateRSC.forward": cal_mod.CalibrateRSC.forward,
        "CalibrateRSC.adjoint": cal_mod.CalibrateRSC.adjoint,
        "CalibrateRSC.normal": cal_mod.CalibrateRSC.normal,
        "calibrate.dat2AtA": cal_mod.dat2AtA,
        "calibrate.im2row": cal_mod.im2row,
        "calibrate.calibrate_single_coil": cal_mod.calibrate_single_coil,
        "calibrate.calibrate": cal_mod.calibrate,
        "sde.field": sde_mod.field,
        "sde.Flow.__init__": sde_mod.Flow.__init__,
        "sde.Flow.discretize": sde_mod.Flow.discretize,
        "sde.Flow.run": sde_mod.Flow.run,
        "sde.reconstruct": sde_mod.reconstruct,
    }
    fp = {}
    for k, fn in targets.items():
        code = getattr(fn, "__code__", None)
        if code is None:
            fp[k] = None
        else:
            fp[k] = (code.co_code, code.co_names, code.co_varnames, repr(code.co_consts))
    return fp


def _canonical_header_fingerprints(staging_dir: str) -> dict:
    """Compile ONLY the immutable prefix above '# EDIT BELOW' in a clean namespace
    to detect import-time monkey-patching of fixed engine code by editable regions."""
    with open(os.path.join(staging_dir, "utils.py"), "r", encoding="utf-8") as f:
        utils_src = f.read()
    with open(os.path.join(staging_dir, "src", "calibrate.py"), "r", encoding="utf-8") as f:
        cal_src = f.read()
    with open(os.path.join(staging_dir, "sde_lib.py"), "r", encoding="utf-8") as f:
        sde_src = f.read()

    cal_prefix = cal_src[: cal_src.index("# EDIT BELOW")]
    sde_prefix = sde_src[: sde_src.index("# EDIT BELOW")]

    ns_utils = {"__name__": "_ref_utils"}
    exec(compile(utils_src, "utils.py", "exec"), ns_utils)

    # Create stub module namespace for canonical compile without running candidate code
    ns_cal = {
        "__name__": "_ref_cal",
        "np": np,
        "fft": ns_utils["fft"],
        "ifft": ns_utils["ifft"],
    }
    # Strip the top import line from cal_prefix or provide fake utils in sys.modules temporarily
    cal_lines = [ln for ln in cal_prefix.splitlines() if not ln.startswith("from utils import")]
    exec(compile("\n".join(cal_lines), "calibrate.py", "exec"), ns_cal)

    sde_lines = [
        ln for ln in sde_prefix.splitlines()
        if not ln.startswith("from utils import") and not ln.startswith("from src.calibrate import")
    ]
    ns_sde = {
        "__name__": "_ref_sde",
        "SimpleNamespace": SimpleNamespace,
        "np": np,
        "fft": ns_utils["fft"],
        "ifft": ns_utils["ifft"],
        "phase_field": ns_utils["phase_field"],
        "orthogonal_csm": ns_utils["orthogonal_csm"],
        "CalibrateRSC": ns_cal["CalibrateRSC"],
    }
    exec(compile("\n".join(sde_lines), "sde_lib.py", "exec"), ns_sde)

    ref_utils = SimpleNamespace(**ns_utils)
    ref_cal = SimpleNamespace(**ns_cal)
    ref_sde = SimpleNamespace(**ns_sde)
    return _capture_fixed_fingerprints(ref_utils, ref_cal, ref_sde)


def _hash_arrays(scan: dict) -> dict:
    h = {}
    for k in ("data", "labels", "nominal", "monitor"):
        arr = scan[k]
        h[k] = hashlib.sha256(np.ascontiguousarray(arr).tobytes()).hexdigest()
    return h


def main():
    staging_dir = sys.argv[1]
    # Preserve binary protocol pipes and redirect sys.stdout to sys.stderr
    in_stream = sys.stdin.buffer
    out_stream = sys.stdout.buffer
    sys.stdout = sys.stderr

    # Enforce strict isolation: only staging_dir on sys.path (plus stdlib/site-packages)
    sys.path = [p for p in sys.path if os.path.abspath(p) != "/workspace"]
    sys.path.insert(0, staging_dir)
    os.chdir(staging_dir)

    try:
        ref_fp = _canonical_header_fingerprints(staging_dir)
        import utils as utils_mod
        import src.calibrate as cal_mod
        import sde_lib as sde_mod
        live_fp = _capture_fixed_fingerprints(utils_mod, cal_mod, sde_mod)
        mismatches = [k for k in ref_fp if ref_fp[k] != live_fp.get(k)]
        if mismatches:
            _send_msg(out_stream, {"ok": False, "error": f"Fixed engine patched at import: {mismatches}"})
            return
        _send_msg(out_stream, {"ok": True, "stage": "init", "peak_rss_mib": _peak_rss_mib()})
    except Exception as exc:
        _send_msg(out_stream, {"ok": False, "error": f"Import failure: {exc}\n{traceback.format_exc()}"})
        return

    while True:
        req = _recv_msg(in_stream)
        if req is None:
            break
        cmd = req.get("cmd")
        try:
            if cmd == "run_scan":
                scan = req["scan"]
                # Make fresh copies for immutability check
                scan_in = {
                    "data": np.array(scan["data"], dtype=np.complex128, copy=True),
                    "labels": np.array(scan["labels"], dtype=np.int64, copy=True),
                    "nacs": int(scan["nacs"]),
                    "nominal": np.array(scan["nominal"], dtype=np.complex128, copy=True),
                    "monitor": np.array(scan["monitor"], dtype=np.float64, copy=True),
                    "noise": float(scan["noise"]),
                }
                pre_hashes = _hash_arrays(scan_in)
                X, P = sde_mod.reconstruct(**scan_in)
                post_hashes = _hash_arrays(scan_in)
                cur_fp = _capture_fixed_fingerprints(utils_mod, cal_mod, sde_mod)
                mismatches = [k for k in ref_fp if ref_fp[k] != cur_fp.get(k)]
                if mismatches:
                    raise RuntimeError(f"Fixed engine patched during execution: {mismatches}")
                if pre_hashes != post_hashes:
                    raise RuntimeError("Candidate mutated input scan arrays")
                _send_msg(out_stream, {
                    "ok": True,
                    "X": np.asarray(X),
                    "P": np.asarray(P),
                    "X_type": type(X).__name__,
                    "P_type": type(P).__name__,
                    "peak_rss_mib": _peak_rss_mib(),
                })
            elif cmd == "trace_hard_check":
                scan = req["scan"]
                scan_ns = SimpleNamespace(
                    data=np.array(scan["data"], dtype=np.complex128, copy=True),
                    labels=np.array(scan["labels"], dtype=np.int64, copy=True),
                    nacs=int(scan["nacs"]),
                    nominal=np.array(scan["nominal"], dtype=np.complex128, copy=True),
                    monitor=np.array(scan["monitor"], dtype=np.float64, copy=True),
                    noise=float(scan["noise"]),
                )
                for v in vars(scan_ns).values():
                    if isinstance(v, np.ndarray):
                        v.setflags(write=False)

                counts = {"discretize": 0, "normal": 0, "maps": 0, "condition": 0}
                timesteps = []
                code_disc = sde_mod.Flow.discretize.__code__
                code_norm = cal_mod.CalibrateRSC.normal.__code__
                code_maps = cal_mod.CalibrateRSC.maps.__code__
                code_cond = sde_mod.Reverse.condition.__code__

                def _prof(frame, event, arg):
                    if event == "call":
                        co = frame.f_code
                        if co is code_disc:
                            counts["discretize"] += 1
                            if "timestep" in frame.f_locals:
                                timesteps.append(int(frame.f_locals["timestep"]))
                        elif co is code_norm:
                            counts["normal"] += 1
                        elif co is code_maps:
                            counts["maps"] += 1
                        elif co is code_cond:
                            counts["condition"] += 1

                # Manually construct Flow so we can inspect img_kernel before/after
                sys.setprofile(_prof)
                try:
                    flow = sde_mod.Flow(scan_ns)
                    kern_pre = hashlib.sha256(np.ascontiguousarray(flow.cal.img_kernel).tobytes()).hexdigest()
                    csm_copy = flow.csm.copy()
                    X, P = flow.run()
                    kern_post = hashlib.sha256(np.ascontiguousarray(flow.cal.img_kernel).tobytes()).hexdigest()
                finally:
                    sys.setprofile(None)

                cur_fp = _capture_fixed_fingerprints(utils_mod, cal_mod, sde_mod)
                mismatches = [k for k in ref_fp if ref_fp[k] != cur_fp.get(k)]
                _send_msg(out_stream, {
                    "ok": True,
                    "counts": counts,
                    "timesteps": timesteps,
                    "kernel_unchanged": (kern_pre == kern_post),
                    "csm_norm_err": float(np.max(np.abs(np.sum(np.abs(csm_copy) ** 2, axis=0) - 1.0))),
                    "mismatches": mismatches,
                    "X": np.asarray(X),
                    "P": np.asarray(P),
                    "peak_rss_mib": _peak_rss_mib(),
                })
            else:
                _send_msg(out_stream, {"ok": False, "error": f"Unknown cmd: {cmd}"})
        except Exception as exc:
            _send_msg(out_stream, {
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "traceback": traceback.format_exc(),
                "peak_rss_mib": _peak_rss_mib(),
            })


if __name__ == "__main__":
    main()
