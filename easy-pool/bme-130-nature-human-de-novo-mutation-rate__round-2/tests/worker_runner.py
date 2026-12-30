"""Unprivileged batch worker with operator-execution and determinism verification."""

from __future__ import annotations

import functools
import json
import os
import pickle
import resource
import sys
import threading
import traceback
from types import SimpleNamespace
import numpy as np


MAX_FILE_BYTES = 32 * 1024 * 1024


def _set_limits() -> None:
    resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))


def _code_fingerprint(co) -> tuple:
    if hasattr(co, "__code__"):
        co = co.__code__
    nested = tuple(
        (c.co_code, c.co_names, c.co_varnames)
        for c in co.co_consts
        if hasattr(c, "co_code")
    )
    consts = tuple(c for c in co.co_consts if not hasattr(c, "co_code"))
    return (co.co_code, co.co_names, co.co_varnames, consts, nested)


def _load_reference_fingerprints(ref_dir: str) -> dict[str, tuple]:
    fps: dict[str, tuple] = {}
    for mod_name, fname, fn_names in (
        ("panel", "panel.py", ("run",)),
        ("consistency", "consistency_starter.py", ("eval_assignment", "residuals")),
        (
            "inheritance",
            "inheritance_starter.py",
            ("convert_state", "create_transition_matrix", "powerset", "marker_table"),
        ),
    ):
        src_path = os.path.join(ref_dir, fname)
        with open(src_path, "r", encoding="utf-8") as fh:
            src = fh.read()
        mod_code = compile(src, src_path, "exec")
        by_name = {
            c.co_name: c
            for c in mod_code.co_consts
            if hasattr(c, "co_code")
        }
        for fn_name in fn_names:
            fps[f"{mod_name}.{fn_name}"] = _code_fingerprint(by_name[fn_name])
    return fps


def _validate_hard(
    origin: np.ndarray,
    interval: np.ndarray,
    event: np.ndarray,
    valid: np.ndarray,
    T: int,
    N: int,
) -> str | None:
    for name, arr, shape in (
        ("origin", origin, (T, N, 2)),
        ("interval", interval, (T, N, 2)),
        ("event", event, (T, N, 13)),
    ):
        if arr.shape != shape or not np.isfinite(arr).all():
            return f"{name} bad shape/non-finite"
        if arr.min() < 0.0 or arr.max() > 1.0:
            return f"{name} out of [0,1]"
    if np.any(interval[0] != 0.0):
        return "interval[0] nonzero"
    if T > 1:
        lo = np.abs(origin[:-1] - origin[1:])
        hi = 1.0 - np.abs(origin[:-1] + origin[1:] - 1.0)
        if np.any(interval[1:] < lo - 1e-7) or np.any(interval[1:] > hi + 1e-7):
            return "interval bounds violated"
    if np.max(np.abs(event.sum(axis=-1) - 1.0)) > 1e-7:
        return "event sum != 1"
    inv = ~valid
    if np.any(inv) and (np.any(event[inv, 0] != 1.0) or np.any(event[inv, 1:] != 0.0)):
        return "invalid trio not masked to (1,0,...,0)"
    return None


def main() -> int:
    _set_limits()
    batch_idx = int(sys.argv[1])
    stage_dir = sys.argv[2]
    ref_dir = sys.argv[3]
    in_path = sys.argv[4]
    out_pred_path = sys.argv[5]
    out_meta_path = sys.argv[6]

    telemetry = {
        "batch": batch_idx,
        "ok": False,
        "error": None,
        "panels_completed": 0,
        "operator_checks_ok": True,
        "readonly_checks_ok": True,
        "hard_checks_ok": True,
        "determinism_ok": True,
        "determinism_checked": 0,
        "max_threads_seen": 1,
        "operator_min_calls": {},
    }

    try:
        sys.path.insert(0, stage_dir)
        ref_fps = _load_reference_fingerprints(ref_dir)

        import consistency
        import inheritance
        import panel

        # Verify installed operators match reference code objects exactly
        installed_targets = {
            "panel.run": (panel, "run"),
            "consistency.eval_assignment": (consistency, "eval_assignment"),
            "consistency.residuals": (consistency, "residuals"),
            "inheritance.convert_state": (inheritance, "convert_state"),
            "inheritance.create_transition_matrix": (
                inheritance,
                "create_transition_matrix",
            ),
            "inheritance.powerset": (inheritance, "powerset"),
            "inheritance.marker_table": (inheritance, "marker_table"),
        }
        for key, (mod, attr) in installed_targets.items():
            fn = getattr(mod, attr, None)
            if not callable(fn) or _code_fingerprint(fn) != ref_fps[key]:
                raise RuntimeError(f"Installed operator modified or shadowed: {key}")

        # Wrap all 8 required functions to verify genuine execution per call
        tracked_fns = {
            "consistency.eval_assignment": (consistency, "eval_assignment"),
            "consistency.residuals": (consistency, "residuals"),
            "consistency.measure": (consistency, "measure"),
            "inheritance.convert_state": (inheritance, "convert_state"),
            "inheritance.create_transition_matrix": (
                inheritance,
                "create_transition_matrix",
            ),
            "inheritance.powerset": (inheritance, "powerset"),
            "inheritance.marker_table": (inheritance, "marker_table"),
            "inheritance.infer": (inheritance, "infer"),
        }
        call_counts = {k: 0 for k in tracked_fns}
        min_calls = {k: 10**9 for k in tracked_fns}
        wrappers = {}
        orig_codes = {}

        for key, (mod, attr) in tracked_fns.items():
            orig = getattr(mod, attr)
            orig_codes[key] = _code_fingerprint(orig)

            @functools.wraps(orig)
            def _make_wrapper(_orig=orig, _key=key):
                def _wrapped(*args, **kwargs):
                    call_counts[_key] += 1
                    return _orig(*args, **kwargs)
                return _wrapped

            w = _make_wrapper()
            setattr(mod, attr, w)
            wrappers[key] = w

        orig_panel_run = panel.run

        with open(in_path, "rb") as fh:
            panels_data: list[dict[str, np.ndarray]] = pickle.load(fh)

        # Select up to 5 diverse panels in batch 0 for determinism replay
        det_indices: set[int] = set()
        if batch_idx == 0:
            by_shape: dict[tuple[int, int], int] = {}
            for idx, d in enumerate(panels_data):
                T_i, N_i = d["valid"].shape
                key_sh = (T_i, N_i)
                if key_sh not in by_shape and (
                    T_i in (2, 3, 16, 144) or len(by_shape) < 5
                ):
                    by_shape[key_sh] = idx
            det_indices = set(list(by_shape.values())[:5])

        with open(out_pred_path, "wb") as out_f:
            for idx, raw_dict in enumerate(panels_data):
                # Make every input array read-only and checksum a view
                pre_hashes = {}
                for k, arr in raw_dict.items():
                    arr.setflags(write=False)
                    pre_hashes[k] = arr.tobytes()
                raw_ns = SimpleNamespace(**raw_dict)

                # Reset per-call counters and verify wrappers weren't replaced
                for k in call_counts:
                    call_counts[k] = 0
                if panel.run is not orig_panel_run:
                    raise RuntimeError("panel.run was tampered with")
                for key, (mod, attr) in tracked_fns.items():
                    if getattr(mod, attr) is not wrappers[key]:
                        raise RuntimeError(f"Operator tampered with before call: {key}")

                origin, interval, event = panel.run(raw_ns)

                # Post-call anti-tampering and operator execution checks
                if panel.run is not orig_panel_run:
                    raise RuntimeError("panel.run tampered with during call")
                for key, (mod, attr) in tracked_fns.items():
                    if getattr(mod, attr) is not wrappers[key]:
                        raise RuntimeError(f"Operator tampered with during call: {key}")
                    if call_counts[key] < 1:
                        telemetry["operator_checks_ok"] = False
                        raise RuntimeError(f"Operator not executed on panel {idx}: {key}")
                    if call_counts[key] < min_calls[key]:
                        min_calls[key] = call_counts[key]

                # Thread check
                tc = threading.active_count()
                if tc > telemetry["max_threads_seen"]:
                    telemetry["max_threads_seen"] = tc
                if tc > 1:
                    raise RuntimeError(f"Worker spawned extra Python threads: {tc}")

                # Read-only input check
                for k, arr in raw_dict.items():
                    if arr.tobytes() != pre_hashes[k]:
                        telemetry["readonly_checks_ok"] = False
                        raise RuntimeError(f"Input array mutated: {k}")

                origin = np.ascontiguousarray(origin, dtype=np.float64)
                interval = np.ascontiguousarray(interval, dtype=np.float64)
                event = np.ascontiguousarray(event, dtype=np.float64)
                T, N = raw_dict["valid"].shape
                herr = _validate_hard(origin, interval, event, raw_dict["valid"], T, N)
                if herr is not None:
                    telemetry["hard_checks_ok"] = False
                    raise RuntimeError(f"Panel {idx} hard constraint failed: {herr}")

                # Determinism spot-check on selected panels
                if idx in det_indices:
                    raw_ns2 = SimpleNamespace(**raw_dict)
                    o2, i2, e2 = panel.run(raw_ns2)
                    o2 = np.asarray(o2, dtype=np.float64)
                    i2 = np.asarray(i2, dtype=np.float64)
                    e2 = np.asarray(e2, dtype=np.float64)
                    if not (
                        np.allclose(origin, o2, rtol=0.0, atol=1e-12)
                        and np.allclose(interval, i2, rtol=0.0, atol=1e-12)
                        and np.allclose(event, e2, rtol=0.0, atol=1e-12)
                    ):
                        telemetry["determinism_ok"] = False
                        raise RuntimeError(f"Non-deterministic output on panel {idx}")
                    telemetry["determinism_checked"] += 1

                # Stream float64 arrays sequentially
                out_f.write(origin.tobytes())
                out_f.write(interval.tobytes())
                out_f.write(event.tobytes())
                telemetry["panels_completed"] += 1

        telemetry["operator_min_calls"] = min_calls
        telemetry["ok"] = True
    except BaseException as exc:
        telemetry["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"
    finally:
        with open(out_meta_path, "w", encoding="utf-8") as mf:
            json.dump(telemetry, mf, indent=2)

    return 0 if telemetry["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
