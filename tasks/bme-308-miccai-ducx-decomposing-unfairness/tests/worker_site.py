"""Isolated fresh-process worker executing one site or one edge-case check."""
import argparse
import hashlib
import json
import os
import sys
import time
import traceback
import numpy as np


def _peak_rss_mib() -> float:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = float(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    import resource
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0


def _dict_digest(d: dict) -> dict:
    out = {}
    for k, v in d.items():
        h = hashlib.sha256()
        h.update(np.ascontiguousarray(v).view(np.uint8).tobytes())
        out[k] = h.hexdigest()
    return out


def _run_site(workspace: str, in_npz: str, out_npz: str, meta_json: str):
    sys.path.insert(0, workspace)
    meta = {"ok": False, "error": None}
    t0 = time.perf_counter()
    try:
        import fairness_posthoc

        mod_path = os.path.realpath(getattr(fairness_posthoc, "__file__", ""))
        expected_path = os.path.realpath(os.path.join(workspace, "fairness_posthoc.py"))
        meta["module_path"] = mod_path
        meta["module_path_ok"] = (mod_path == expected_path)

        data = np.load(in_npz)
        keys = ("archive", "group", "answer", "preview", "prediction", "edges", "words")
        pilot = {k: data[f"pilot_{k}"].copy() for k in keys}
        target = {k: data[f"target_{k}"].copy() for k in keys}

        pilot_before = _dict_digest(pilot)
        target_before = _dict_digest(target)

        t_link0 = time.perf_counter()
        P = fairness_posthoc.link(pilot, target)
        t_link = time.perf_counter() - t_link0

        t_run0 = time.perf_counter()
        out = fairness_posthoc.run_single(target, P)
        t_run = time.perf_counter() - t_run0

        pilot_after = _dict_digest(pilot)
        target_after = _dict_digest(target)
        meta["inputs_immutable"] = (pilot_before == pilot_after) and (target_before == target_after)

        meta["P_is_ndarray"] = isinstance(P, np.ndarray)
        meta["P_dtype"] = str(P.dtype) if isinstance(P, np.ndarray) else str(type(P))
        meta["P_shape"] = list(P.shape) if isinstance(P, np.ndarray) else None

        meta["out_is_dict"] = isinstance(out, dict)
        meta["out_keys"] = sorted(list(out.keys())) if isinstance(out, dict) else None
        out_types = {}
        out_shapes = {}
        save_dict = {}
        if isinstance(P, np.ndarray):
            save_dict["P"] = P
        if isinstance(out, dict):
            for k, v in out.items():
                out_types[k] = str(v.dtype) if isinstance(v, np.ndarray) else str(type(v))
                out_shapes[k] = list(v.shape) if isinstance(v, np.ndarray) else None
                if isinstance(v, np.ndarray) and k in ("outcome", "exposure", "routing", "language"):
                    save_dict[f"out_{k}"] = v
        meta["out_dtypes"] = out_types
        meta["out_shapes"] = out_shapes
        meta["link_sec"] = t_link
        meta["run_single_sec"] = t_run
        meta["total_sec"] = time.perf_counter() - t0
        meta["peak_rss_mib"] = _peak_rss_mib()
        np.savez(out_npz, **save_dict)
        meta["ok"] = True
    except Exception as exc:
        meta["ok"] = False
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
        meta["total_sec"] = time.perf_counter() - t0
        meta["peak_rss_mib"] = _peak_rss_mib()

    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def _run_edge_cases(workspace: str, in_npz: str, out_npz: str, meta_json: str):
    sys.path.insert(0, workspace)
    meta = {"ok": False, "error": None}
    try:
        import fairness_posthoc

        data = np.load(in_npz)
        keys = ("archive", "group", "answer", "preview", "prediction", "edges", "words")
        target = {k: data[f"target_{k}"].copy() for k in keys}
        P = data["P"].copy()
        before = _dict_digest(target)
        out = fairness_posthoc.run_single(target, P)
        after = _dict_digest(target)
        meta["inputs_immutable"] = (before == after)
        meta["out_is_dict"] = isinstance(out, dict)
        meta["out_keys"] = sorted(list(out.keys())) if isinstance(out, dict) else None
        meta["out_dtypes"] = {
            k: (str(v.dtype) if isinstance(v, np.ndarray) else str(type(v)))
            for k, v in (out.items() if isinstance(out, dict) else [])
        }
        save_dict = {}
        if isinstance(out, dict):
            for k in ("outcome", "exposure", "routing", "language"):
                if k in out and isinstance(out[k], np.ndarray):
                    save_dict[f"out_{k}"] = out[k]
        np.savez(out_npz, **save_dict)
        meta["ok"] = True
    except Exception as exc:
        meta["ok"] = False
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()

    with open(meta_json, "w", encoding="utf-8") as f:
        json.dump(meta, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["site", "edge"], required=True)
    ap.add_argument("--workspace", required=True)
    ap.add_argument("--in-npz", required=True)
    ap.add_argument("--out-npz", required=True)
    ap.add_argument("--meta-json", required=True)
    args = ap.parse_args()
    if args.mode == "site":
        _run_site(args.workspace, args.in_npz, args.out_npz, args.meta_json)
    else:
        _run_edge_cases(args.workspace, args.in_npz, args.out_npz, args.meta_json)


if __name__ == "__main__":
    main()
