"""Unprivileged isolated worker executed as nobody to run candidate submission."""
import json
import hashlib
import os
import pickle
import resource
import sys
import time
import traceback
from pathlib import Path
import numpy as np


class _MonitoredFunc:
    def __init__(self, raw_fn, name, monitor):
        object.__setattr__(self, "_raw_fn", raw_fn)
        object.__setattr__(self, "_name", name)
        object.__setattr__(self, "_monitor", monitor)

    def __call__(self, *args, **kwargs):
        self._monitor.record_call(self._name)
        return self._raw_fn(*args, **kwargs)

    def __getattr__(self, attr):
        return getattr(self._raw_fn, attr)

    def __setattr__(self, attr, value):
        setattr(self._raw_fn, attr, value)


class MonitoredLib:
    """Proxy around ctypes.CDLL monitoring attribute and item access to public symbols."""

    def __init__(self, raw_lib):
        object.__setattr__(self, "_raw_lib", raw_lib)
        object.__setattr__(self, "_cache", {})
        object.__setattr__(self, "_seq_calls", 0)
        object.__setattr__(self, "_seq_symbols", [])

    def reset_sequence(self):
        object.__setattr__(self, "_seq_calls", 0)
        object.__setattr__(self, "_seq_symbols", [])

    def record_call(self, name):
        object.__setattr__(self, "_seq_calls", self._seq_calls + 1)
        if name not in self._seq_symbols:
            self._seq_symbols.append(name)

    def get_sequence_stats(self):
        return int(self._seq_calls), list(self._seq_symbols)

    def _wrap_symbol(self, name):
        if not isinstance(name, str) or not name or name.startswith("_"):
            raise AttributeError(f"Access to non-public native attribute '{name}' is disallowed")
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        raw_lib = object.__getattribute__(self, "_raw_lib")
        raw_fn = getattr(raw_lib, name)
        wrapped = _MonitoredFunc(raw_fn, name, self)
        cache[name] = wrapped
        return wrapped

    def __getattr__(self, name):
        return self._wrap_symbol(name)

    def __getitem__(self, name):
        if not isinstance(name, str) or not name or name.startswith("_"):
            raise KeyError(f"Access to non-public native symbol '{name}' is disallowed")
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        raw_lib = object.__getattribute__(self, "_raw_lib")
        raw_fn = raw_lib[name]
        wrapped = _MonitoredFunc(raw_fn, name, self)
        cache[name] = wrapped
        return wrapped


def _snapshot_case(case):
    snap = {}
    for k, v in case.items():
        if isinstance(v, np.ndarray):
            h = hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()
            snap[k] = ("ndarray", v.shape, str(v.dtype), h)
        else:
            snap[k] = ("other", type(v).__name__, repr(v))
    return snap


def _build_eq_records(case, d, s, a):
    w = case["weights"]
    sp = case["spatial"]
    center = case["center"]
    basis = case["basis"]
    width = case["width"]
    T = len(case["time"])
    N = len(center)

    U = np.einsum("nm,tmc->tnc", w, d)
    F = np.exp(np.einsum("nm,tmc->tnc", w, np.log(s)))
    C = center[None, :, :] + U
    I3 = np.eye(3, dtype=np.float64)[None, None, :, :]
    G = I3 + np.einsum("tmi,nmj->tnij", d, sp)
    J = np.linalg.det(G)
    wf = width[None, :, :] * F
    GB = np.einsum("tnij,njk->tnik", G, basis)
    L = GB * wf[:, :, None, :]
    Sigma = np.einsum("tnik,tnjk->tnij", L, L)
    P = np.linalg.inv(Sigma)
    halfbox = 3.75 * np.sqrt(np.diagonal(Sigma, axis1=-2, axis2=-1))
    eq_peak = a[None, :] / J

    recs = np.empty((T, N, 16), dtype=np.float64)
    recs[:, :, 0:3] = C
    recs[:, :, 3] = eq_peak
    recs[:, :, 4:13] = P.reshape(T, N, 9)
    recs[:, :, 13:16] = halfbox
    return recs


def main():
    work_dir = Path(sys.argv[1]).resolve()
    in_path = Path(sys.argv[2]).resolve()
    out_path = Path(sys.argv[3]).resolve()

    os.chdir(work_dir)
    sys.path.insert(0, str(work_dir))

    t_start = time.monotonic()
    result = {
        "compile_ok": False,
        "import_ok": False,
        "error": None,
        "probes": [],
        "fits": [],
        "repeat": None,
        "fitted_native": [],
        "extra_files": [],
        "wall_sec": 0.0,
        "peak_rss_kib": 0,
    }

    try:
        with open(in_path, "rb") as f:
            payload = pickle.load(f)

        import native
        raw_lib = native.compile_grid()
        result["compile_ok"] = True

        import motion
        if not hasattr(motion, "fit") or not callable(motion.fit):
            raise RuntimeError("motion.fit is missing or not callable")
        result["import_ok"] = True

        allowed_files = {"discretize_grid.cpp", "grid.hpp", "native.py", "motion.py", "grid.so"}

        # 1. Native operator edge probes (on raw_lib via native.render / native.backward)
        for name, shape, spacing, recs, cot in payload["probes"]:
            sp_in = np.array(spacing, dtype=np.float64, copy=True)
            rc_in = np.array(recs, dtype=np.float64, copy=True)
            ct_in = np.array(cot, dtype=np.float64, copy=True)
            sp_h0 = hashlib.sha256(sp_in.tobytes()).hexdigest()
            rc_h0 = hashlib.sha256(rc_in.tobytes()).hexdigest()
            ct_h0 = hashlib.sha256(ct_in.tobytes()).hexdigest()

            vol = native.render(raw_lib, shape, sp_in, rc_in)
            grd = native.backward(raw_lib, sp_in, rc_in, ct_in)

            immutable = (
                hashlib.sha256(sp_in.tobytes()).hexdigest() == sp_h0
                and hashlib.sha256(rc_in.tobytes()).hexdigest() == rc_h0
                and hashlib.sha256(ct_in.tobytes()).hexdigest() == ct_h0
            )
            result["probes"].append({
                "name": name,
                "render": vol,
                "backward": grd,
                "immutable": immutable,
            })

        # 2. Run motion.fit across all 24 sequences with monitored lib
        monitored_lib = MonitoredLib(raw_lib)
        cases = payload["cases"]
        fitted_outputs = []

        for idx, case in enumerate(cases):
            # Pass fresh deep copies to isolate each call
            case_copy = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in case.items()}
            snap_before = _snapshot_case(case_copy)
            monitored_lib.reset_sequence()
            t0 = time.monotonic()
            out = motion.fit(case_copy, monitored_lib)
            dt = time.monotonic() - t0
            snap_after = _snapshot_case(case_copy)
            calls, syms = monitored_lib.get_sequence_stats()
            immutable = (snap_before == snap_after) and (set(case_copy.keys()) == set(case.keys()))

            cur_files = {p.name for p in work_dir.iterdir()}
            extra = sorted(cur_files - allowed_files)
            if extra:
                result["extra_files"].extend([(idx, fn) for fn in extra])

            # Validate basic tuple structure for serialization
            if not isinstance(out, tuple) or len(out) != 3:
                result["fits"].append({
                    "seq": idx,
                    "valid_tuple": False,
                    "error": f"Expected 3-tuple, got {type(out).__name__}",
                    "native_calls": calls,
                    "native_symbols": syms,
                    "immutable": immutable,
                    "sec": dt,
                })
                fitted_outputs.append(None)
                continue

            d_out, s_out, a_out = out
            result["fits"].append({
                "seq": idx,
                "valid_tuple": True,
                "types_ok": all(isinstance(x, np.ndarray) and x.dtype == np.float64 for x in (d_out, s_out, a_out)),
                "d": np.array(d_out, copy=True) if isinstance(d_out, np.ndarray) else None,
                "s": np.array(s_out, copy=True) if isinstance(s_out, np.ndarray) else None,
                "a": np.array(a_out, copy=True) if isinstance(a_out, np.ndarray) else None,
                "native_calls": calls,
                "native_symbols": syms,
                "immutable": immutable,
                "sec": dt,
            })
            fitted_outputs.append((d_out, s_out, a_out))

        # 3. Determinism & zero cross-case drift check: repeat sequence 0 after all 24
        case0 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in cases[0].items()}
        monitored_lib.reset_sequence()
        t0 = time.monotonic()
        before_repeat = _snapshot_case(case0)
        rep_out = motion.fit(case0, monitored_lib)
        dt_rep = time.monotonic() - t0
        rep_calls, rep_syms = monitored_lib.get_sequence_stats()
        if isinstance(rep_out, tuple) and len(rep_out) == 3 and before_repeat == _snapshot_case(case0) and all(isinstance(x, np.ndarray) and x.dtype == np.float64 and x.shape == y.shape for x,y in zip(rep_out, fitted_outputs[0] or (None,)*3)) and not ({p.name for p in work_dir.iterdir()}-allowed_files):
            result["repeat"] = {
                "valid_tuple": True,
                "d": np.array(rep_out[0], copy=True),
                "s": np.array(rep_out[1], copy=True),
                "a": np.array(rep_out[2], copy=True),
                "native_calls": rep_calls,
                "native_symbols": rep_syms,
                "sec": dt_rep,
            }
        else:
            result["repeat"] = {"valid_tuple": False, "native_calls": rep_calls, "sec": dt_rep}

        # 4. Fitted-geometry native operator checks across all 24 sequences x T frames
        for idx, (case, fout) in enumerate(zip(cases, fitted_outputs)):
            if fout is None:
                result["fitted_native"].append({"seq": idx, "ok": False, "reason": "invalid_fit_output"})
                continue
            d_out, s_out, a_out = fout
            T = len(case["time"])
            M = len(case["nodes"])
            N = len(case["center"])
            shape = case["cine"].shape[1:]
            if not (
                isinstance(d_out, np.ndarray) and d_out.shape == (T, M, 3) and d_out.dtype == np.float64 and np.isfinite(d_out).all()
                and isinstance(s_out, np.ndarray) and s_out.shape == (T, M, 3) and s_out.dtype == np.float64 and np.isfinite(s_out).all() and (s_out > 0).all()
                and isinstance(a_out, np.ndarray) and a_out.shape == (N,) and a_out.dtype == np.float64 and np.isfinite(a_out).all()
            ):
                result["fitted_native"].append({"seq": idx, "ok": False, "reason": "bad_shape_dtype_or_nonfinite"})
                continue

            try:
                recs = _build_eq_records(case, d_out, s_out, a_out)
                if not np.isfinite(recs).all():
                    result["fitted_native"].append({"seq": idx, "ok": False, "reason": "nonfinite_records"})
                    continue
                V_cand = np.empty((T, *shape), dtype=np.float64)
                G_cand = np.empty((T, N, 13), dtype=np.float64)
                imm_ok = True
                sp_in = np.ascontiguousarray(case["spacing"], dtype=np.float64).copy()
                sp_h0 = hashlib.sha256(sp_in.tobytes()).hexdigest()
                for k in range(T):
                    rk = np.ascontiguousarray(recs[k], dtype=np.float64).copy()
                    rk_h0 = hashlib.sha256(rk.tobytes()).hexdigest()
                    vk = native.render(raw_lib, shape, sp_in, rk)
                    V_cand[k] = vk
                    cotk = np.ascontiguousarray(case["cine"][k] - vk, dtype=np.float64)
                    cot_h0 = hashlib.sha256(cotk.tobytes()).hexdigest()
                    gk = native.backward(raw_lib, sp_in, rk, cotk)
                    G_cand[k] = gk
                    if (
                        hashlib.sha256(sp_in.tobytes()).hexdigest() != sp_h0
                        or hashlib.sha256(rk.tobytes()).hexdigest() != rk_h0
                        or hashlib.sha256(cotk.tobytes()).hexdigest() != cot_h0
                    ):
                        imm_ok = False
                result["fitted_native"].append({
                    "seq": idx,
                    "ok": True,
                    "immutable": imm_ok,
                    "V_cand": V_cand,
                    "G_cand": G_cand,
                })
            except Exception as exc:
                result["fitted_native"].append({"seq": idx, "ok": False, "reason": str(exc)})

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    result["wall_sec"] = time.monotonic() - t_start
    result["peak_rss_kib"] = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)

    with open(out_path, "wb") as f:
        arrays = {}
        def pack(x):
            if not isinstance(x,np.ndarray) or x.dtype != np.float64:
                return None
            key = f"data_{len(arrays)}"
            arrays[key] = x
            return {"array_key":key}
        manifest = json.dumps(result,default=pack)
        np.savez(f, manifest=manifest, **arrays)


if __name__ == "__main__":
    main()
