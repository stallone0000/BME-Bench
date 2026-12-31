"""Fresh-process isolated worker for evaluating submitted solid mechanics modules."""
from __future__ import annotations

import argparse
import json
import os
import resource
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np


def _make_readonly(*arrays: np.ndarray) -> None:
    for arr in arrays:
        arr.flags.writeable = False


def _prepare_sandbox(workspace_dir: str) -> str:
    sandbox = tempfile.mkdtemp(prefix="bme_b_sandbox_")
    for fname in ("solid_material.py", "solid_kinematics_constitutive.py"):
        shutil.copy2(os.path.join(workspace_dir, fname), os.path.join(sandbox, fname))
    ws_abs = os.path.abspath(workspace_dir)
    sys.path[:] = [sandbox] + [
        p for p in sys.path if os.path.abspath(p) != ws_abs and p != ""
    ]
    os.chdir(sandbox)
    return sandbox


def _peak_rss_gib() -> float:
    kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(kb) / (1024.0 * 1024.0)


def _run_batch(workspace_dir: str, input_npz: str, output_npz: str, meta_json: str) -> None:
    t0 = time.perf_counter()
    sandbox = _prepare_sandbox(workspace_dir)
    meta = {"ok": False, "error": None, "wall_sec": 0.0, "peak_rss_gib": 0.0}
    try:
        data = np.load(input_npz)
        grad = np.array(data["grad"], dtype=np.float64, copy=True)
        rate = np.array(data["rate"], dtype=np.float64, copy=True)
        fraction = np.array(data["fraction"], dtype=np.float64, copy=True)
        observed = np.array(data["observed"], dtype=np.float64, copy=True)
        grad2 = np.array(data["grad2"], dtype=np.float64, copy=True)
        rate2 = np.array(data["rate2"], dtype=np.float64, copy=True)
        dt = float(data["dt"])
        _make_readonly(grad, rate, fraction, observed, grad2, rate2)

        from solid_kinematics_constitutive import kinematics

        m = kinematics()
        p = m.identify(grad, rate, fraction, dt, observed)
        if type(p) is not np.ndarray or p.dtype != np.float64:
            raise TypeError(f"identify must return native float64 np.ndarray, got {type(p).__name__} / {getattr(p, 'dtype', None)}")
        y = m.material(grad2, rate2).response(p, fraction, dt)
        if type(y) is not np.ndarray or y.dtype != np.float64:
            raise TypeError(f"response must return native float64 np.ndarray, got {type(y).__name__} / {getattr(y, 'dtype', None)}")

        np.savez(output_npz, p_hat=p, y_hat=y)
        meta["ok"] = True
        meta["p_shape"] = list(p.shape)
        meta["y_shape"] = list(y.shape)
    except Exception as exc:
        meta["ok"] = False
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
    finally:
        meta["wall_sec"] = time.perf_counter() - t0
        meta["peak_rss_gib"] = _peak_rss_gib()
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        shutil.rmtree(sandbox, ignore_errors=True)


def _run_invariants(workspace_dir: str, input_npz: str, output_npz: str, meta_json: str) -> None:
    t0 = time.perf_counter()
    sandbox = _prepare_sandbox(workspace_dir)
    meta = {"ok": False, "error": None, "wall_sec": 0.0, "peak_rss_gib": 0.0}
    try:
        data = np.load(input_npz)
        dt = float(data["dt"])

        from solid_kinematics_constitutive import kinematics

        outs = {}
        for tag in ("a", "b", "c"):
            g = np.array(data[f"grad_{tag}"], dtype=np.float64, copy=True)
            r = np.array(data[f"rate_{tag}"], dtype=np.float64, copy=True)
            p = np.array(data[f"p_{tag}"], dtype=np.float64, copy=True)
            w = np.array(data[f"w_{tag}"], dtype=np.float64, copy=True)
            _make_readonly(g, r, p, w)
            m = kinematics()
            y = m.material(g, r).response(p, w, dt)
            if type(y) is not np.ndarray or y.dtype != np.float64:
                raise TypeError(f"response({tag}) must return native float64 np.ndarray, got {type(y).__name__}/{getattr(y, 'dtype', None)}")
            outs[f"y_{tag}"] = y

        dg = np.array(data["det_grad"], dtype=np.float64, copy=True)
        dr = np.array(data["det_rate"], dtype=np.float64, copy=True)
        dw = np.array(data["det_fraction"], dtype=np.float64, copy=True)
        do = np.array(data["det_observed"], dtype=np.float64, copy=True)
        dg2 = np.array(data["det_grad2"], dtype=np.float64, copy=True)
        dr2 = np.array(data["det_rate2"], dtype=np.float64, copy=True)
        _make_readonly(dg, dr, dw, do, dg2, dr2)

        m1 = kinematics()
        p1 = m1.identify(dg, dr, dw, dt, do)
        y1 = m1.material(dg2, dr2).response(p1, dw, dt)

        m2 = kinematics()
        p2 = m2.identify(dg, dr, dw, dt, do)
        y2 = m2.material(dg2, dr2).response(p2, dw, dt)

        for name, arr in (("p1", p1), ("y1", y1), ("p2", p2), ("y2", y2)):
            if type(arr) is not np.ndarray or arr.dtype != np.float64:
                raise TypeError(f"{name} must be native float64 np.ndarray")

        outs["p1"] = p1
        outs["p2"] = p2
        outs["y1"] = y1
        outs["y2"] = y2
        np.savez(output_npz, **outs)
        meta["ok"] = True
    except Exception as exc:
        meta["ok"] = False
        meta["error"] = f"{type(exc).__name__}: {exc}"
        meta["traceback"] = traceback.format_exc()
    finally:
        meta["wall_sec"] = time.perf_counter() - t0
        meta["peak_rss_gib"] = _peak_rss_gib()
        with open(meta_json, "w", encoding="utf-8") as f:
            json.dump(meta, f)
        shutil.rmtree(sandbox, ignore_errors=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("batch", "invariants"), required=True)
    parser.add_argument("--workspace", required=True)
    parser.add_argument("--input-npz", required=True)
    parser.add_argument("--output-npz", required=True)
    parser.add_argument("--meta-json", required=True)
    args = parser.parse_args()

    if args.mode == "batch":
        _run_batch(args.workspace, args.input_npz, args.output_npz, args.meta_json)
    else:
        _run_invariants(args.workspace, args.input_npz, args.output_npz, args.meta_json)


if __name__ == "__main__":
    main()
