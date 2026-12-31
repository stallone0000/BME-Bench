"""Unprivileged isolated worker harness for mixed-array telemetry evaluation."""
import io
import os
import sys
import traceback
import numpy as np


def _arrays_identical(a, b):
    if type(a) is not type(b):
        return False
    if isinstance(a, np.ndarray):
        return (
            a.dtype == b.dtype
            and a.shape == b.shape
            and np.array_equal(a, b, equal_nan=True)
        )
    return a == b


def main():
    if len(sys.argv) != 2:
        sys.stderr.write("usage: worker_harness.py <code_dir>\n")
        sys.exit(2)
    code_dir = os.path.abspath(sys.argv[1])
    # Ensure assembled frozen modules take sole precedence over everything else
    sys.path = [code_dir] + [
        p for p in sys.path
        if p and os.path.abspath(p) != "/workspace" and os.path.abspath(p) != code_dir
    ]

    import run as run_mod
    import device as device_mod

    # Verify modules loaded from assembled code_dir
    for mod in (run_mod, device_mod):
        mod_path = os.path.abspath(getattr(mod, "__file__", ""))
        if not mod_path.startswith(code_dir + os.sep):
            sys.stderr.write(f"module path violation: {mod_path}\n")
            sys.exit(3)

    real_stdout = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        in_path, out_path = line.split()
        try:
            with np.load(in_path, allow_pickle=False) as raw:
                p = {k: raw[k].copy() for k in raw.files}

            # Snapshot original inputs including authoritative L
            snap = {k: v.copy() for k, v in p.items()}
            L_orig = device_mod.field(p["query"], p["gain"]).copy()
            orig_keys = set(p.keys())

            buf = io.StringIO()
            sys.stdout = buf
            try:
                z, words = run_mod.run(p)
            finally:
                sys.stdout = real_stdout

            printed = buf.getvalue()
            printed_len = len(printed)

            # Verify no input mutation (run.run adds 'L', nothing else should change)
            mutated = False
            if set(p.keys()) != (orig_keys | {"L"}):
                mutated = True
            else:
                for k, v_old in snap.items():
                    if not _arrays_identical(p[k], v_old):
                        mutated = True
                        break
                if not mutated and not _arrays_identical(p["L"], L_orig):
                    mutated = True

            # Verify return types strictly
            z_ok = (
                isinstance(z, np.ndarray)
                and z.dtype == np.float64
                and z.ndim == 2
            )
            w_ok = (
                isinstance(words, np.ndarray)
                and words.dtype == np.int64
                and words.ndim == 3
            )
            if not (z_ok and w_ok):
                raise TypeError(
                    f"invalid return types/shapes: z=({type(z)}, {getattr(z, 'dtype', None)}, {getattr(z, 'shape', None)}), "
                    f"words=({type(words)}, {getattr(words, 'dtype', None)}, {getattr(words, 'shape', None)})"
                )

            np.savez(
                out_path,
                z=z,
                words=words,
                printed_len=np.int64(printed_len),
                mutated=np.bool_(mutated),
                ok=np.bool_(True),
                error=np.array(""),
            )
        except Exception as exc:
            sys.stdout = real_stdout
            tb = traceback.format_exc(limit=6)
            np.savez(
                out_path,
                z=np.zeros((1, 1), dtype=np.float64),
                words=np.zeros((1, 1, 1), dtype=np.int64),
                printed_len=np.int64(0),
                mutated=np.bool_(False),
                ok=np.bool_(False),
                error=np.array(f"{type(exc).__name__}: {exc}\n{tb}"),
            )
        real_stdout.write("done\n")
        real_stdout.flush()


if __name__ == "__main__":
    main()
