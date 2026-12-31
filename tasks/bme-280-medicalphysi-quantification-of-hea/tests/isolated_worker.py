"""Isolated serial worker for blind verification of helpers.recover(case)."""
import io
import json
import os
import resource
import sys
import numpy as np


def _fn_signature(fn):
    code = fn.__code__
    return (
        fn.__name__,
        code.co_code,
        code.co_consts,
        code.co_varnames,
        code.co_names,
        code.co_argcount,
        code.co_kwonlyargcount,
        fn.__defaults__,
    )


def _load_expected_signatures(starter_path):
    ns = {}
    with open(starter_path, "r", encoding="utf-8") as fh:
        src = fh.read()
    exec(compile(src, starter_path, "exec"), ns)
    names = [
        "get_contour_z_spacing",
        "trim_contours_to_match_z",
        "get_min_mandible_slice",
        "trim_contours_to_match_zs_neck",
        "get_dist_mask_body",
        "get_distances_of_points_from_cloud",
        "cloud",
        "points",
        "get_distances_from_contours",
        "measure",
    ]
    return {k: _fn_signature(ns[k]) for k in names}


def _check_integrity(helpers_mod, pipeline_mod, slopes_mod, exp_helpers, exp_pipe, exp_slopes):
    for name, sig in exp_helpers.items():
        fn = getattr(helpers_mod, name, None)
        if fn is None or not callable(fn) or _fn_signature(fn) != sig:
            raise RuntimeError(f"upstream helpers.{name} modified or patched")
    for name, sig in exp_pipe.items():
        fn = getattr(pipeline_mod, name, None)
        if fn is None or not callable(fn) or _fn_signature(fn) != sig:
            raise RuntimeError(f"upstream pipeline.{name} modified or patched")
    for name, sig in exp_slopes.items():
        fn = getattr(slopes_mod, name, None)
        if fn is None or not callable(fn) or _fn_signature(fn) != sig:
            raise RuntimeError(f"upstream get_slopes.{name} modified or patched")


def _peak_rss_mib():
    # Linux ru_maxrss is in KiB; also check /proc/self/status VmHWM if present.
    rss_kib = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        rss_kib = max(rss_kib, int(parts[1]))
                    break
    except OSError:
        pass
    return rss_kib / 1024.0


def _read_exact(stream, n):
    chunks = []
    rem = n
    while rem > 0:
        chunk = stream.read(rem)
        if not chunk:
            return b""
        chunks.append(chunk)
        rem -= len(chunk)
    return b"".join(chunks)


def main():
    starter_helpers_path = sys.argv[1]
    exp_helpers = _load_expected_signatures(starter_helpers_path)

    stream = sys.stdin.buffer
    out = sys.stdout.buffer
    sys.stdout = sys.stderr

    # Record baseline child rusage before importing candidate module.
    child_before = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss

    import get_slopes
    import pipeline

    exp_pipe = {
        "validate": _fn_signature(pipeline.validate),
        "features": _fn_signature(pipeline.features),
    }
    exp_slopes = {
        "get_domain_from_keys": _fn_signature(get_slopes.get_domain_from_keys),
        "get_patient_slope_for_num_fx": _fn_signature(get_slopes.get_patient_slope_for_num_fx),
    }

    import helpers

    _check_integrity(helpers, pipeline, get_slopes, exp_helpers, exp_pipe, exp_slopes)

    child_after_import = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    if child_after_import > child_before:
        raise RuntimeError("subprocess spawned during module import")

    # Handshake ready token (8 bytes zero length + ready JSON frame).
    ready_payload = json.dumps({"status": "ready", "rss_mib": _peak_rss_mib()}).encode("utf-8")
    out.write(len(ready_payload).to_bytes(8, "little"))
    out.write(ready_payload)
    out.flush()

    calls = 0
    while True:
        hdr = _read_exact(stream, 8)
        if not hdr:
            break
        nbytes = int.from_bytes(hdr, "little")
        if nbytes == 0:
            # Explicit graceful shutdown & final integrity / RSS report.
            _check_integrity(helpers, pipeline, get_slopes, exp_helpers, exp_pipe, exp_slopes)
            child_end = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
            if child_end > child_before:
                raise RuntimeError("subprocess spawned during recover execution")
            summary = json.dumps({
                "status": "done",
                "calls": calls,
                "peak_rss_mib": _peak_rss_mib(),
            }).encode("utf-8")
            out.write(len(summary).to_bytes(8, "little"))
            out.write(summary)
            out.flush()
            break

        raw = _read_exact(stream, nbytes)
        if len(raw) != nbytes:
            raise EOFError("truncated packet")

        with np.load(io.BytesIO(raw), allow_pickle=False) as data:
            case = {k: data[k].copy() for k in data.files}
        for arr in case.values():
            arr.setflags(write=False)

        ret = helpers.recover(case)
        r = pipeline.validate(ret, case)
        if not np.all(np.isfinite(r)):
            raise ValueError("non-finite radii returned")
        calls += 1

        # Periodically verify no lazy runtime monkey-patching or child processes.
        if calls == 1 or calls % 64 == 0:
            _check_integrity(helpers, pipeline, get_slopes, exp_helpers, exp_pipe, exp_slopes)
            if resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss > child_before:
                raise RuntimeError("subprocess spawned during recover call")

        payload = np.ascontiguousarray(r, dtype="<f8").tobytes()
        out.write(len(payload).to_bytes(8, "little"))
        out.write(payload)
        out.flush()


if __name__ == "__main__":
    main()
