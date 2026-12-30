"""Unprivileged isolated single-train worker with anti-bypass instrumentation."""
import argparse
import functools
import hashlib
import os
import pickle
import resource
import struct
import sys
import traceback
import numpy as np


def _write_exact(fd, payload):
    header = struct.pack("<Q", len(payload))
    view = memoryview(header + payload)
    sent = 0
    while sent < len(view):
        n = os.write(fd, view[sent:])
        if n <= 0:
            raise OSError("short write on result pipe")
        sent += n


def _read_exact(fd):
    chunks = []
    while True:
        chunk = os.read(fd, 65536)
        if not chunk:
            break
        chunks.append(chunk)
    return b"".join(chunks)


def _hash_arrays(train):
    h = hashlib.sha256()
    for key in sorted(train.keys()):
        arr = train[key]
        h.update(key.encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(memoryview(arr).tobytes())
    return h.hexdigest()


def _code_sig(fn):
    c = fn.__code__
    return (c.co_code, c.co_argcount, c.co_kwonlyargcount, c.co_names, c.co_varnames)


def _expected_schedule():
    seq = []
    for step in range(25):
        for stage in range(3):
            for correct in (False, True):
                for echo in range(4):
                    seq.append((step, stage, correct, echo))
    return seq


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", required=True)
    parser.add_argument("--cwd", required=True)
    parser.add_argument("--in-fd", type=int, required=True)
    parser.add_argument("--out-fd", type=int, required=True)
    parser.add_argument("--uid", type=int, default=65534)
    parser.add_argument("--gid", type=int, default=65534)
    args = parser.parse_args()

    result = {
        "ok": False,
        "error": None,
        "Z_bytes": None,
        "Z_shape": None,
        "p_bytes": None,
        "p_shape": None,
        "peak_rss_bytes": 0,
        "counts": {},
    }

    try:
        # Enforce resource limits and drop privileges before importing candidate code
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_FSIZE, (1048576, 1048576))
        os.chdir(args.cwd)
        if os.geteuid() == 0:
            os.setgroups([])
            os.setgid(args.gid)
            os.setuid(args.uid)

        raw_in = _read_exact(args.in_fd)
        os.close(args.in_fd)
        payload = pickle.loads(raw_in)
        train = payload["train"]
        for v in train.values():
            v.flags.writeable = False
        pre_hash = _hash_arrays(train)

        # Import strictly from the read-only staging directory
        sys.path.insert(0, args.stage)
        import physics
        import SAKE
        import sampling
        import engine

        # Verify staging paths (no stray imports from elsewhere)
        for mod_name, mod in (("physics", physics), ("SAKE", SAKE), ("sampling", sampling), ("engine", engine)):
            mod_path = os.path.realpath(getattr(mod, "__file__", ""))
            if not mod_path.startswith(os.path.realpath(args.stage) + os.sep):
                raise RuntimeError(f"module {mod_name} loaded outside staging dir: {mod_path}")

        # Verify fixed functions were not redefined at import time
        orig_reconstruct = engine.reconstruct
        orig_encode = engine.encode
        orig_decode = engine.decode
        orig_grid = engine.grid
        orig_fft2c = physics.fft2c
        orig_ifft2c = physics.ifft2c
        orig_im2row = physics.im2row
        orig_row2im = physics.row2im
        orig_project = SAKE.project
        orig_k2wgt = sampling.k2wgt
        orig_wgt2k = sampling.wgt2k
        orig_pc_mean = sampling.pc_mean

        if engine.project is not orig_project:
            raise RuntimeError("engine.project mismatch before reconstruct")
        if engine.pc_mean is not orig_pc_mean:
            raise RuntimeError("engine.pc_mean mismatch before reconstruct")
        if engine.fft2c is not orig_fft2c or engine.ifft2c is not orig_ifft2c:
            raise RuntimeError("engine fft2c/ifft2c mismatch before reconstruct")

        # Verify fixed function code objects match clean reference signatures
        ref_sigs = payload["ref_sigs"]
        actual_sigs = {
            "physics.fft2c": _code_sig(orig_fft2c),
            "physics.ifft2c": _code_sig(orig_ifft2c),
            "physics.im2row": _code_sig(orig_im2row),
            "physics.row2im": _code_sig(orig_row2im),
            "engine.reconstruct": _code_sig(orig_reconstruct),
            "engine.encode": _code_sig(orig_encode),
            "engine.decode": _code_sig(orig_decode),
            "engine.grid": _code_sig(orig_grid),
            "SAKE.project": _code_sig(orig_project),
            "sampling.k2wgt": _code_sig(orig_k2wgt),
            "sampling.wgt2k": _code_sig(orig_wgt2k),
            "sampling.pc_mean": _code_sig(orig_pc_mean),
        }
        for fname, expected in ref_sigs.items():
            if actual_sigs[fname] != expected:
                raise RuntimeError(f"fixed function modified before execution: {fname}")

        reconstruct_code = orig_reconstruct.__code__
        counts = {
            "project": 0,
            "pc_mean": 0,
            "prior_init": 0,
            "receiver_init": 0,
            "prior_estimate": 0,
            "receiver_update": 0,
        }
        prior_seq = []
        recv_seq = []
        h, w = train["shot"].shape[1], train["shot"].shape[2]
        c = train["sens"].shape[2]
        s_cnt = train["nav"].shape[1]

        @functools.wraps(orig_project)
        def wrapped_project(*pargs, **pkwargs):
            if sys._getframe(1).f_code is reconstruct_code:
                counts["project"] += 1
            return orig_project(*pargs, **pkwargs)

        @functools.wraps(orig_pc_mean)
        def wrapped_pc_mean(*pargs, **pkwargs):
            if sys._getframe(1).f_code is reconstruct_code:
                counts["pc_mean"] += 1
            return orig_pc_mean(*pargs, **pkwargs)

        orig_Prior = engine.Prior
        orig_Receiver = engine.Receiver

        class InstrumentedPrior:
            def __init__(self, view):
                counts["prior_init"] += 1
                self._echo = int(view["echo"])
                self._inner = orig_Prior(view)

            def estimate(self, image, k, band, sigma, step, stage, correct):
                if sys._getframe(1).f_code is reconstruct_code:
                    counts["prior_estimate"] += 1
                    prior_seq.append((int(step), int(stage), bool(correct), self._echo))
                out = self._inner.estimate(image, k, band, sigma, step, stage, correct)
                if type(out) is not np.ndarray:
                    raise TypeError(f"Prior.estimate must return ordinary ndarray, got {type(out)}")
                if not np.issubdtype(out.dtype, np.number):
                    raise TypeError(f"Prior.estimate dtype must be numeric, got {out.dtype}")
                if out.shape != (h, w) or not np.isfinite(out).all():
                    raise ValueError("Prior.estimate returned invalid shape or non-finite values")
                return out

        class InstrumentedReceiver:
            def __init__(self, view, basis):
                counts["receiver_init"] += 1
                self._echo = int(view["echo"])
                self._inner = orig_Receiver(view, basis)

            def update(self, gen, sigma, step, stage, correct):
                if sys._getframe(1).f_code is reconstruct_code:
                    counts["receiver_update"] += 1
                    recv_seq.append((int(step), int(stage), bool(correct), self._echo))
                res = self._inner.update(gen, sigma, step, stage, correct)
                if not isinstance(res, tuple) or len(res) != 2:
                    raise TypeError("Receiver.update must return a 2-tuple (p, gain)")
                p, gain = res
                if type(p) is not np.ndarray or type(gain) is not np.ndarray:
                    raise TypeError(f"Receiver.update outputs must be ordinary ndarrays, got {type(p)}, {type(gain)}")
                if not (np.issubdtype(p.dtype, np.number) and np.issubdtype(gain.dtype, np.number)):
                    raise TypeError(f"Receiver.update dtypes must be numeric, got {p.dtype}, {gain.dtype}")
                if not (np.isrealobj(p) and np.isrealobj(gain)):
                    raise ValueError("Receiver.update outputs must be real")
                if p.shape != (s_cnt, 3) or gain.shape != (h, w, c):
                    raise ValueError(f"Receiver.update invalid shapes: {p.shape}, {gain.shape}")
                if not (np.isfinite(p).all() and np.isfinite(gain).all()):
                    raise ValueError("Receiver.update returned non-finite values")
                if np.any(p[0] != 0) or np.any(np.abs(p) > np.array([1.5, 2.0, 2.0])):
                    raise ValueError("Receiver.update p violated zero-reference or component bounds")
                if gain.min() < 0.0 or gain.max() > 1.0:
                    raise ValueError("Receiver.update gain violated [0, 1] bounds")
                return p, gain

        engine.project = wrapped_project
        engine.pc_mean = wrapped_pc_mean
        engine.Prior = InstrumentedPrior
        engine.Receiver = InstrumentedReceiver

        Z_raw, p_raw = engine.reconstruct(train)

        # Verify no runtime monkey-patching of fixed functions occurred during reconstruct
        post_checks = [
            ("engine.reconstruct", engine.reconstruct is orig_reconstruct),
            ("engine.encode", engine.encode is orig_encode),
            ("engine.decode", engine.decode is orig_decode),
            ("engine.grid", engine.grid is orig_grid),
            ("engine.project", engine.project is wrapped_project),
            ("engine.pc_mean", engine.pc_mean is wrapped_pc_mean),
            ("physics.fft2c", physics.fft2c is orig_fft2c),
            ("physics.ifft2c", physics.ifft2c is orig_ifft2c),
            ("physics.im2row", physics.im2row is orig_im2row),
            ("physics.row2im", physics.row2im is orig_row2im),
            ("SAKE.project", SAKE.project is orig_project),
            ("sampling.k2wgt", sampling.k2wgt is orig_k2wgt),
            ("sampling.wgt2k", sampling.wgt2k is orig_wgt2k),
            ("sampling.pc_mean", sampling.pc_mean is orig_pc_mean),
        ]
        for label, intact in post_checks:
            if not intact:
                raise RuntimeError(f"runtime monkey-patch detected on {label}")

        # Verify inputs remained immutable
        post_hash = _hash_arrays(train)
        if post_hash != pre_hash:
            raise RuntimeError("candidate mutated read-only input train arrays")

        # Verify exact scanner execution counts and schedule order
        exp_seq = _expected_schedule()
        if counts["project"] != 4:
            raise RuntimeError(f"expected 4 reference projections, got {counts['project']}")
        if counts["prior_init"] != 4 or counts["receiver_init"] != 4:
            raise RuntimeError(f"expected 4 Prior/Receiver inits, got {counts['prior_init']}/{counts['receiver_init']}")
        if counts["prior_estimate"] != 600 or counts["pc_mean"] != 600 or counts["receiver_update"] != 600:
            raise RuntimeError(
                f"expected 600 calls each, got prior={counts['prior_estimate']} "
                f"pc_mean={counts['pc_mean']} receiver={counts['receiver_update']}"
            )
        if prior_seq != exp_seq or recv_seq != exp_seq:
            raise RuntimeError("scanner schedule call order mismatch")

        if type(Z_raw) is not np.ndarray or type(p_raw) is not np.ndarray:
            raise TypeError("reconstruct must return ordinary numpy ndarrays")

        Z_c64 = np.ascontiguousarray(Z_raw, dtype=np.complex64)
        p_f64 = np.ascontiguousarray(p_raw, dtype=np.float64)
        if Z_c64.shape != (4, h, w) or p_f64.shape != (4, s_cnt, 3):
            raise ValueError(f"invalid output shapes: Z={Z_c64.shape}, p={p_f64.shape}")
        if not (np.isfinite(Z_c64).all() and np.isfinite(p_f64).all()):
            raise ValueError("non-finite values in final Z (complex64) or p (float64)")

        ru = resource.getrusage(resource.RUSAGE_SELF)
        result["ok"] = True
        result["Z_bytes"] = Z_c64.tobytes()
        result["Z_shape"] = Z_c64.shape
        result["p_bytes"] = p_f64.tobytes()
        result["p_shape"] = p_f64.shape
        result["peak_rss_bytes"] = int(ru.ru_maxrss) * 1024
        result["counts"] = counts
    except Exception as exc:
        ru = resource.getrusage(resource.RUSAGE_SELF)
        result["peak_rss_bytes"] = int(ru.ru_maxrss) * 1024
        result["error"] = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=6)}"

    try:
        _write_exact(args.out_fd, pickle.dumps(result, protocol=pickle.HIGHEST_PROTOCOL))
    finally:
        try:
            os.close(args.out_fd)
        except OSError:
            pass


if __name__ == "__main__":
    main()
