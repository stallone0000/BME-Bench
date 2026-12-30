"""Unprivileged worker script run inside isolated temp workspace (as nobody)."""
import hashlib
import json
import os
import resource
import sys
import time
import traceback
from pathlib import Path
import numpy as np


class _TrackedFn:
    """Transparent ctypes function wrapper that counts invocations."""
    def __init__(self, fn, counter, key):
        object.__setattr__(self, "_fn", fn)
        object.__setattr__(self, "_counter", counter)
        object.__setattr__(self, "_key", key)

    def __getattr__(self, name):
        return getattr(object.__getattribute__(self, "_fn"), name)

    def __setattr__(self, name, value):
        setattr(object.__getattribute__(self, "_fn"), name, value)

    def __call__(self, *args, **kwargs):
        counter = object.__getattribute__(self, "_counter")
        key = object.__getattribute__(self, "_key")
        counter[key] += 1
        return object.__getattribute__(self, "_fn")(*args, **kwargs)


class _TrackedLib:
    """Transparent ctypes.CDLL proxy that counts render, backward, and custom symbol calls."""
    def __init__(self, lib, counter):
        object.__setattr__(self, "_lib", lib)
        object.__setattr__(self, "_counter", counter)
        object.__setattr__(self, "_cache", {})

    def _wrap_attr(self, name, attr):
        if name == "render":
            key = "render"
        elif name == "backward":
            key = "backward"
        else:
            key = "custom"
        if callable(attr) and not isinstance(attr, type):
            return _TrackedFn(attr, object.__getattribute__(self, "_counter"), key)
        return attr

    def __getattr__(self, name):
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        lib = object.__getattribute__(self, "_lib")
        attr = getattr(lib, name)
        if name.startswith("_"):
            return attr
        wrapped = self._wrap_attr(name, attr)
        cache[name] = wrapped
        return wrapped

    def __getitem__(self, name):
        cache = object.__getattribute__(self, "_cache")
        if name in cache:
            return cache[name]
        lib = object.__getattribute__(self, "_lib")
        attr = lib[name]
        wrapped = self._wrap_attr(name, attr)
        cache[name] = wrapped
        return wrapped

    def __setattr__(self, name, value):
        lib = object.__getattribute__(self, "_lib")
        cache = object.__getattribute__(self, "_cache")
        cache.pop(name, None)
        setattr(lib, name, value)


def _hash_case(case):
    h = hashlib.sha256()
    for k in sorted(case.keys()):
        arr = np.ascontiguousarray(case[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("utf-8"))
        h.update(str(arr.shape).encode("utf-8"))
        h.update(arr.tobytes())
    return h.hexdigest()


def _build_records(case, d_t, s_t, a):
    G = np.eye(3) + np.einsum("mi,nmj->nij", d_t, case["spatial"])
    U = case["weights"] @ d_t
    w = case["width"] * np.exp(case["weights"] @ np.log(s_t))
    A = (G @ case["basis"]) * w[:,None,:]
    C = A @ A.transpose(0,2,1)
    r = np.empty((len(a),16))
    r[:,:3] = case["center"] + U
    r[:,3] = a / np.linalg.det(G)
    r[:,4:13] = np.linalg.inv(C).reshape(len(a),9)
    r[:,13:] = 3.75*np.sqrt(np.diagonal(C,axis1=1,axis2=2))
    return r


def main():
    io_dir = Path(sys.argv[1])
    meta = {
        "compile_ok": False,
        "import_ok": False,
        "cases": [],
        "determinism_ok": False,
        "determinism_max_diff": None,
        "native_probe_ok": False,
        "native_inputs_immutable": True,
        "render_calls": 0,
        "backward_calls": 0,
        "custom_calls": 0,
        "peak_rss_mb": 0.0,
        "error": None,
    }

    try:
        sys.path.insert(0, os.getcwd())
        import native
        lib = native.compile_grid()
        meta["compile_ok"] = True

        import motion
        if not hasattr(motion, "fit") or not callable(motion.fit):
            raise RuntimeError("motion.fit is missing or not callable")
        meta["import_ok"] = True

        # Keep raw lib untouched for post-fit native verification; pass tracked proxy to fit
        counts = {"render": 0, "backward": 0, "custom": 0}
        tracked_lib = _TrackedLib(lib, counts)

        case_files = sorted((io_dir / "inputs").glob("case_*.npz"))
        out_dir = io_dir / "outputs"
        out_dir.mkdir(parents=True, exist_ok=True)

        first_case_saved = None
        first_pred_saved = None

        for idx, cfile in enumerate(case_files):
            z = np.load(cfile, allow_pickle=False)
            case = {k: z[k].copy() for k in z.files}
            pre_hash = _hash_case(case)
            r0, b0, c0 = counts["render"], counts["backward"], counts["custom"]
            t0 = time.perf_counter()
            res = motion.fit(case, tracked_lib)
            elapsed = time.perf_counter() - t0
            r1, b1, c1 = counts["render"], counts["backward"], counts["custom"]
            post_hash = _hash_case(case)

            cmeta = {
                "index": idx,
                "name": cfile.stem,
                "elapsed_sec": elapsed,
                "input_immutable": (pre_hash == post_hash),
                "render_calls": r1 - r0,
                "backward_calls": b1 - b0,
                "custom_calls": c1 - c0,
                "format_ok": False,
                "native_eval_ok": False,
                "error": None,
            }

            if not (isinstance(res, tuple) and len(res) == 3):
                cmeta["error"] = f"Expected 3-tuple (d, s, a), got {type(res).__name__}"
                meta["cases"].append(cmeta)
                continue

            d, s, a = res
            T, D, H, W = case["cine"].shape
            N = case["center"].shape[0]
            M = case["nodes"].shape[0]
            ok_types = (
                isinstance(d, np.ndarray) and d.dtype == np.float64 and d.shape == (T, M, 3)
                and isinstance(s, np.ndarray) and s.dtype == np.float64 and s.shape == (T, M, 3)
                and isinstance(a, np.ndarray) and a.dtype == np.float64 and a.shape == (N,)
                and np.isfinite(d).all() and np.isfinite(s).all() and np.isfinite(a).all()
            )
            if not ok_types:
                cmeta["error"] = (
                    f"Bad dtype/shape/finiteness: "
                    f"d=({type(d).__name__},{getattr(d,'dtype',None)},{getattr(d,'shape',None)}), "
                    f"s=({type(s).__name__},{getattr(s,'dtype',None)},{getattr(s,'shape',None)}), "
                    f"a=({type(a).__name__},{getattr(a,'dtype',None)},{getattr(a,'shape',None)})"
                )
                meta["cases"].append(cmeta)
                continue

            cmeta["format_ok"] = True
            np.savez(out_dir / f"pred_{idx:02d}.npz", d=d, s=s, a=a)

            if idx == 0:
                first_case_saved = {k: z[k].copy() for k in z.files}
                first_pred_saved = (d.copy(), s.copy(), a.copy())

            # Evaluate candidate native.render & native.backward on EVERY frame of candidate's fit
            # Only if widths are positive (valid fit)
            if (np.max(abs(d)) <= 14 and np.min(s) >= .55 and np.max(s) <= 1.60
                    and np.min(np.linalg.det(np.eye(3)+np.einsum("tmi,nmj->tnij",d,case["spatial"]))) >= .40):
                rendered_frames = np.zeros((T, D, H, W), dtype=np.float64)
                grad_frames = np.zeros((T, N, 13), dtype=np.float64)
                all_immut = True
                for t in range(T):
                    rec = _build_records(case, d[t], s[t], a)
                    sp = np.ascontiguousarray(case["spacing"], dtype=np.float64)
                    rec_copy = rec.copy()
                    sp_copy = sp.copy()
                    ren = native.render(lib, (D, H, W), sp, rec)
                    if not (np.array_equal(rec, rec_copy) and np.array_equal(sp, sp_copy)):
                        all_immut = False
                    cot = np.ascontiguousarray(case["cine"][t] - ren, dtype=np.float64)
                    cot_copy = cot.copy()
                    grd = native.backward(lib, sp, rec, cot)
                    if not (np.array_equal(rec, rec_copy) and np.array_equal(sp, sp_copy) and np.array_equal(cot, cot_copy)):
                        all_immut = False
                    rendered_frames[t] = ren
                    grad_frames[t] = grd
                np.savez(out_dir / f"native_{idx:02d}.npz", rendered=rendered_frames, grads=grad_frames)
                cmeta["native_eval_ok"] = True
                if not all_immut:
                    meta["native_inputs_immutable"] = False

            meta["cases"].append(cmeta)

        meta["render_calls"] = counts["render"]
        meta["backward_calls"] = counts["backward"]
        meta["custom_calls"] = counts["custom"]

        # Determinism check: re-run case 0 in a fresh call
        if first_case_saved is not None and first_pred_saved is not None:
            d2, s2, a2 = motion.fit(first_case_saved, tracked_lib)
            max_diff = max(
                float(np.max(np.abs(d2 - first_pred_saved[0]))),
                float(np.max(np.abs(s2 - first_pred_saved[1]))),
                float(np.max(np.abs(a2 - first_pred_saved[2]))),
            )
            meta["determinism_max_diff"] = max_diff
            meta["determinism_ok"] = (max_diff <= 1e-12)

        # Synthetic rotated-Gaussian probe verifying all 9 precision entries independently
        # and fixed support at exact grid boundaries
        probe_path = io_dir / "inputs" / "native_probe.npz"
        if probe_path.exists():
            pz = np.load(probe_path, allow_pickle=False)
            p_sp = np.ascontiguousarray(pz["spacing"], dtype=np.float64)
            p_rec = np.ascontiguousarray(pz["records"], dtype=np.float64)
            p_cot = np.ascontiguousarray(pz["cotangent"], dtype=np.float64)
            p_sp0, p_rec0, p_cot0 = p_sp.copy(), p_rec.copy(), p_cot.copy()
            p_ren = native.render(lib, p_cot.shape, p_sp, p_rec)
            p_grd = native.backward(lib, p_sp, p_rec, p_cot)
            if not (np.array_equal(p_sp, p_sp0) and np.array_equal(p_rec, p_rec0) and np.array_equal(p_cot, p_cot0)):
                meta["native_inputs_immutable"] = False
            np.savez(out_dir / "native_probe_out.npz", rendered=p_ren, grads=p_grd)
            meta["native_probe_ok"] = True

    except Exception as exc:
        meta["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"

    # ru_maxrss is in KiB on Linux
    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    meta["peak_rss_mb"] = float(rss_kb) / 1024.0
    (io_dir / "worker_meta.json").write_text(json.dumps(meta, indent=2))


if __name__ == "__main__":
    main()
