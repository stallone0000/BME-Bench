"""Isolated persistent single-stage subprocess worker.

Runs either Stage 1 (`SensorGraph.restore`) or Stage 2 (`Trajectory.decode`)
inside a fresh temporary directory containing ONLY the candidate's corresponding
module, preventing cross-stage state leakage, file side channels, or runtime
monkey-patching of verifier code.
"""
import importlib.util
import os
import pickle
import struct
import sys
import traceback
import numpy as np


def _read_msg():
    hdr = sys.stdin.buffer.read(4)
    if not hdr:
        return None
    (size,) = struct.unpack(">I", hdr)
    data = sys.stdin.buffer.read(size)
    return pickle.loads(data)


def _write_msg(obj):
    data = pickle.dumps(obj, protocol=pickle.HIGHEST_PROTOCOL)
    sys.stdout.buffer.write(struct.pack(">I", len(data)))
    sys.stdout.buffer.write(data)
    sys.stdout.buffer.flush()


def _peak_rss_mib():
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    kb = int(line.split()[1])
                    return kb / 1024.0
    except Exception:
        pass
    return 0.0


def _load_module(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def _check_array(arr, expected_shape, label):
    if type(arr) is not np.ndarray:
        return f"{label}: expected plain np.ndarray, got {type(arr).__name__}"
    if arr.dtype != np.float64:
        return f"{label}: expected dtype float64, got {arr.dtype}"
    if arr.shape != expected_shape:
        return f"{label}: expected shape {expected_shape}, got {arr.shape}"
    if not np.isfinite(arr).all():
        return f"{label}: contains non-finite values"
    return None


def _snapshot_graph(graph):
    snaps = []
    for k, v in graph.state_dict().items():
        snaps.append((k, v.detach().cpu().numpy().copy()))
    return snaps


def _check_graph_unchanged(graph, snaps):
    cur = graph.state_dict()
    if len(cur) != len(snaps):
        return "graph state_dict size mutated"
    for k, orig in snaps:
        if k not in cur:
            return f"graph key {k} removed"
        now = cur[k].detach().cpu().numpy()
        if not np.array_equal(orig, now):
            return f"graph parameter {k} mutated during decode"
    return None


def main():
    stage = sys.argv[1]
    candidate_path = sys.argv[2]
    ref_dir = sys.argv[3]
    workdir = sys.argv[4]
    os.chdir(workdir)
    baseline_files = set(os.listdir(workdir))

    try:
        if stage == "stage1":
            mod = _load_module("cand_graph", candidate_path)
            fn = mod.SensorGraph.restore
            ref_graph_cls = None
        elif stage == "stage2":
            mod = _load_module("cand_trajectory", candidate_path)
            fn = mod.Trajectory.decode
            ref_mod = _load_module("ref_graph_mod", os.path.join(ref_dir, "ref_graph.py"))
            ref_graph_cls = ref_mod.SensorGraph
        else:
            raise ValueError(f"Unknown stage {stage}")
    except Exception:
        _write_msg({"ok": False, "error": f"Import failed: {traceback.format_exc()}", "rss_mib": _peak_rss_mib()})
        return

    _write_msg({"ok": True, "ready": True, "rss_mib": _peak_rss_mib()})

    while True:
        req = _read_msg()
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
                for arr in (eeg, xyz, lead, gradient, nuisance, sigma):
                    arr.flags.writeable = False
                ret = fn(eeg, xyz, lead, gradient, nuisance, sigma)
                if not isinstance(ret, tuple) or len(ret) != 2:
                    raise ValueError(f"restore must return 2-tuple (z, d), got {type(ret).__name__}")
                z, d = ret
                n = len(eeg)
                err = _check_array(z, (n, 12), "z") or _check_array(d, (n, 2), "d")
                if err:
                    raise ValueError(err)
                extra_files = set(os.listdir(workdir)) - baseline_files
                if extra_files:
                    raise ValueError(f"unexpected files created in stage1 workdir: {sorted(extra_files)}")
                _write_msg({"ok": True, "z": z.copy(), "d": d.copy(), "rss_mib": _peak_rss_mib()})
            else:
                tokens = np.array(req["tokens"], dtype=np.float64, copy=True)
                xyz = np.array(req["xyz"], dtype=np.float64, copy=True)
                lead = np.array(req["lead"], dtype=np.float64, copy=True)
                atlas = np.array(req["atlas"], dtype=np.float64, copy=True)
                graph = ref_graph_cls(xyz, lead)
                snaps = _snapshot_graph(graph)
                for arr in (tokens, lead, atlas):
                    arr.flags.writeable = False
                a = fn(tokens, graph, lead, atlas)
                n = len(tokens)
                err = _check_array(a, (n, 6), "a") or _check_graph_unchanged(graph, snaps)
                if err:
                    raise ValueError(err)
                extra_files = set(os.listdir(workdir)) - baseline_files
                if extra_files:
                    raise ValueError(f"unexpected files created in stage2 workdir: {sorted(extra_files)}")
                _write_msg({"ok": True, "a": a.copy(), "rss_mib": _peak_rss_mib()})
        except Exception as exc:
            _write_msg({
                "ok": False,
                "error": f"{type(exc).__name__}: {exc}",
                "trace": traceback.format_exc(),
                "rss_mib": _peak_rss_mib(),
            })


if __name__ == "__main__":
    main()
