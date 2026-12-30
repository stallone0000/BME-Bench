"""Isolated single-call worker for cluster.initialize and consensus.resolve."""
import json
import os
import resource
import sys
import numpy as np

MAX_FILE_BYTES = 64 * 1024 * 1024  # 64 MiB per CONTRACT.md


def main():
    if len(sys.argv) != 6:
        raise SystemExit("usage: isolated_worker.py <module> <workdir> <in.npz> <out.bin> <meta.json>")
    module_name, workdir, in_path, out_path, meta_path = sys.argv[1:6]

    os.chdir(workdir)
    resource.setrlimit(resource.RLIMIT_FSIZE, (MAX_FILE_BYTES, MAX_FILE_BYTES))

    # Strip workspace, tests, and cwd-empty paths; keep only workdir + stdlib/site-packages.
    clean_path = [workdir]
    for p in sys.path:
        if not p:
            continue
        rp = os.path.realpath(p)
        if rp in ("/workspace", "/tests") or rp.startswith("/workspace/") or rp.startswith("/tests/"):
            continue
        if rp == os.path.realpath(workdir):
            continue
        clean_path.append(p)
    sys.path[:] = clean_path

    with np.load(in_path, allow_pickle=False) as z:
        data = {}
        for key in z.files:
            arr = z[key]
            if arr.ndim == 0:
                val = arr.item()
                data[key] = int(val) if key == "k" else float(val)
            else:
                data[key] = arr

    n_rows, n_loci = data["alt"].shape
    k = int(data["k"])

    if module_name == "cluster":
        import cluster
        result = cluster.initialize(**data)
        expected_shapes = [(k, n_loci), (n_rows,), (k,)]
    elif module_name == "consensus":
        import consensus
        result = consensus.resolve(**data)
        expected_shapes = [(k, n_loci), (n_rows, k * (k + 1) // 2)]
    else:
        raise ValueError(f"unknown module: {module_name}")

    if not isinstance(result, (tuple, list)) or len(result) != len(expected_shapes):
        raise ValueError(
            f"expected tuple/list of length {len(expected_shapes)}, got {type(result).__name__}"
        )

    arrays = []
    for idx, (item, shape) in enumerate(zip(result, expected_shapes)):
        arr = np.asarray(item)
        if arr.shape != shape:
            raise ValueError(f"output[{idx}] shape {arr.shape} != expected {shape}")
        if arr.dtype.kind not in "biuf":
            raise ValueError(f"output[{idx}] dtype {arr.dtype} is not real numeric")
        arr64 = np.asarray(arr, dtype="<f8")
        if not np.isfinite(arr64).all():
            raise ValueError(f"output[{idx}] contains non-finite values")
        arrays.append(arr64)

    with open(out_path, "wb") as f:
        for arr64 in arrays:
            f.write(arr64.tobytes())

    self_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    child_rss = resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump({"self_rss_kib": int(self_rss), "child_rss_kib": int(child_rss)}, f)


if __name__ == "__main__":
    main()
