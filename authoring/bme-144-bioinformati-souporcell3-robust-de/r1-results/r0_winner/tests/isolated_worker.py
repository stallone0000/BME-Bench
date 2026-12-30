"""Isolated single-module subprocess runner enforcing CONTRACT.md boundaries."""
import importlib.util
import json
import os
import resource
import sys
import time
import numpy as np

MAX_FILE_BYTES = 64 * 1024 * 1024


def main():
    if len(sys.argv) != 6:
        raise SystemExit("Usage: isolated_worker.py <cluster|consensus> <module_path> <in_npz> <out_bin> <meta_json>")

    mode, module_path, in_npz, out_bin, meta_json = sys.argv[1:]
    work_dir = os.path.dirname(os.path.abspath(module_path))
    script_dir = os.path.dirname(os.path.abspath(__file__))

    # Enforce 64 MiB per-file write limit per CONTRACT.md
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))

    # Scrub /workspace and /tests from sys.path so the module must be completely self-contained
    cleaned = [work_dir]
    for p in sys.path:
        ap = os.path.abspath(p) if p else ""
        if ap in ("", "/workspace", script_dir, work_dir):
            continue
        cleaned.append(p)
    sys.path[:] = cleaned
    os.chdir(work_dir)

    with np.load(in_npz, allow_pickle=False) as z:
        data = {key: (z[key].item() if z[key].ndim == 0 else z[key]) for key in z.files}

    # Ensure Python int/float scalar types per CONTRACT.md
    data["k"] = int(data["k"])
    for sk in ("rho", "rate", "burst", "minor", "prior"):
        if sk in data:
            data[sk] = float(data[sk])

    mod_name = "cluster" if mode == "cluster" else "consensus"
    spec = importlib.util.spec_from_file_location(mod_name, module_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load module spec for {module_path}")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod

    t0 = time.perf_counter()
    spec.loader.exec_module(mod)

    n, l = data["alt"].shape
    k = data["k"]
    if mode == "cluster":
        if not hasattr(mod, "initialize"):
            raise AttributeError("cluster.py missing initialize")
        result = mod.initialize(**data)
        shapes = [(k, l), (n,), (k,)]
    elif mode == "consensus":
        if not hasattr(mod, "resolve"):
            raise AttributeError("consensus.py missing resolve")
        result = mod.resolve(**data)
        shapes = [(k, l), (n, k * (k + 1) // 2)]
    else:
        raise ValueError(f"Unknown mode: {mode}")
    elapsed = time.perf_counter() - t0

    if not isinstance(result, (tuple, list)) or len(result) != len(shapes):
        raise ValueError(f"Expected {len(shapes)}-tuple output, got {type(result).__name__}")

    with open(out_bin, "wb") as out:
        for arr, shape in zip(result, shapes):
            a = np.asarray(arr)
            if a.shape != shape:
                raise ValueError(f"Expected shape {shape}, got {a.shape}")
            if a.dtype.kind not in "biuf":
                raise ValueError(f"Expected numeric/bool array, got dtype {a.dtype}")
            a64 = np.asarray(a, dtype="<f8")
            if not np.isfinite(a64).all():
                raise ValueError("Output contains non-finite values (NaN or Inf)")
            out.write(a64.tobytes())

    rss_kib = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    with open(meta_json, "w", encoding="utf-8") as mf:
        json.dump({"elapsed_sec": elapsed, "rss_kib": rss_kib}, mf)


if __name__ == "__main__":
    main()
