"""Isolated worker process for FeatureBank inference.

Strictly follows CONTRACT.md:
- Imports models.lku2d.FeatureBank from /workspace in a separate process
- Seeds Python, NumPy, and PyTorch to 0 before each pair
- Instantiates a fresh FeatureBank().eval() per pair
- Calls it once under torch.no_grad()
- Validates feature tensor contract and saves only dense CPU float32 arrays to disk
"""

import argparse
import json
import os
import random
import resource
import sys
import time
import numpy as np
import torch


def validate_features(feats):
    if not isinstance(feats, (list, tuple)):
        return f"expected list or tuple of 2 tensors, got {type(feats).__name__}"
    if len(feats) != 2:
        return f"expected length 2, got {len(feats)}"
    for idx, (f, n) in enumerate(zip(feats, (48, 96))):
        if not isinstance(f, torch.Tensor):
            return f"level {idx}: expected torch.Tensor, got {type(f).__name__}"
        if f.is_sparse:
            return f"level {idx}: sparse tensor not allowed"
        if f.device.type != "cpu":
            return f"level {idx}: expected CPU tensor, got {f.device}"
        if f.dtype != torch.float32:
            return f"level {idx}: expected float32, got {f.dtype}"
        if f.ndim != 4 or f.shape[0] != 2 or f.shape[2] != n or f.shape[3] != n:
            return f"level {idx}: invalid shape {tuple(f.shape)}, expected (2, C, {n}, {n})"
        c = int(f.shape[1])
        if not (2 <= c <= 8):
            return f"level {idx}: channel count {c} outside [2, 8]"
        if not bool(torch.isfinite(f).all()):
            return f"level {idx}: non-finite values detected"
        max_abs = float(f.detach().abs().max().item())
        if max_abs > 128.0:
            return f"level {idx}: max abs {max_abs:.6g} exceeds 128"
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input-dir", required=True)
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--indices", required=True, help="Comma-separated pair indices")
    parser.add_argument("--report", required=True)
    args = parser.parse_args()

    t0 = time.perf_counter()
    torch.set_num_threads(2)

    sys.path.insert(0, "/workspace")
    os.chdir("/workspace")
    from models.lku2d import FeatureBank

    indices = [int(x) for x in args.indices.split(",") if x.strip() != ""]
    os.makedirs(args.output_dir, exist_ok=True)

    errors = {}
    channels = {}
    for idx in indices:
        in_path = os.path.join(args.input_dir, f"scan_{idx:03d}.npz")
        data = np.load(in_path)
        scan = {
            "mask": np.array(data["mask"], dtype=bool, copy=True),
            "tags": np.array(data["tags"], dtype=np.float32, copy=True),
            "pitch": np.array(data["pitch"], dtype=np.float32, copy=True),
            "marks": np.array(data["marks"], dtype=np.float32, copy=True),
        }

        random.seed(0)
        np.random.seed(0)
        torch.manual_seed(0)

        try:
            model = FeatureBank().eval()
            with torch.no_grad():
                feats = model(scan)
        except Exception as exc:
            errors[str(idx)] = f"forward exception: {type(exc).__name__}: {exc}"
            continue

        err = validate_features(feats)
        if err is not None:
            errors[str(idx)] = err
            continue

        c0 = feats[0].detach().contiguous().cpu().numpy().astype(np.float32, copy=False)
        c1 = feats[1].detach().contiguous().cpu().numpy().astype(np.float32, copy=False)
        channels[str(idx)] = [int(c0.shape[1]), int(c1.shape[1])]
        out_path = os.path.join(args.output_dir, f"feat_{idx:03d}.npz")
        np.savez(out_path, coarse=c0, fine=c1)

    elapsed = time.perf_counter() - t0
    peak_rss_kb = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    report = {
        "elapsed_sec": elapsed,
        "peak_rss_mib": peak_rss_kb / 1024.0,
        "num_requested": len(indices),
        "num_succeeded": len(indices) - len(errors),
        "errors": errors,
        "channels": channels,
    }
    with open(args.report, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=2)


if __name__ == "__main__":
    main()
