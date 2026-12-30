"""Isolated one-shot phase worker for causal site-local respiratory tracking."""

from __future__ import annotations

import hashlib
import os
import multiprocessing
from pathlib import Path
import sys

# Enforce single-threaded BLAS and CPU-only execution before numeric imports
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["TORCH_NUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"
os.environ["CUDA_VISIBLE_DEVICES"] = ""

import numpy as np


def _arr_digest(arr: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(arr).view(np.uint8).tobytes()).hexdigest()


def run_phase(directory: Path) -> None:
    # The parent handles the control pipe. Keep candidate output separate.
    os.dup2(sys.stderr.fileno(), sys.stdout.fileno())
    os.chdir(directory / "cwd")
    in_path = directory / "in.npz"
    out_path = directory / "out.npz"

    with np.load(in_path, allow_pickle=False) as data:
        reference = np.array(data["reference"], dtype=np.float32, copy=True)
        mask = np.array(data["mask"], dtype=np.uint8, copy=True)
        spacing = tuple(float(x) for x in data["spacing"])
        measured = np.array(data["measured"], dtype=np.float32, copy=True)
        pairs = np.array(data["pairs"], dtype=np.float32, copy=True)
        state = bytes(data["state"].tobytes())

    # Mark all input arrays read-only and verify immutability across the call
    pre_digests = (
        _arr_digest(reference),
        _arr_digest(mask),
        _arr_digest(measured),
        _arr_digest(pairs),
    )
    reference.setflags(write=False)
    mask.setflags(write=False)
    measured.setflags(write=False)
    pairs.setflags(write=False)

    from fedrad.runtime.respiratory import track_phase

    res = track_phase(reference, mask, spacing, measured, pairs, state)
    if not isinstance(res, tuple) or len(res) != 2:
        raise TypeError("track_phase must return a 2-tuple (pull_mm, next_state)")

    pull_mm, next_state = res
    post_digests = (
        _arr_digest(reference),
        _arr_digest(mask),
        _arr_digest(measured),
        _arr_digest(pairs),
    )
    if pre_digests != post_digests:
        raise ValueError("Input arrays were mutated during track_phase")

    if not isinstance(pull_mm, np.ndarray):
        raise TypeError(f"pull_mm must be a numpy.ndarray, got {type(pull_mm).__name__}")
    if not np.issubdtype(pull_mm.dtype, np.floating):
        raise TypeError(f"pull_mm must have floating dtype, got {pull_mm.dtype}")
    expected_shape = (3, *reference.shape)
    if tuple(pull_mm.shape) != expected_shape:
        raise ValueError(f"pull_mm shape {pull_mm.shape} != expected {expected_shape}")
    if not np.all(np.isfinite(pull_mm)):
        raise ValueError("pull_mm contains non-finite values")
    max_abs = float(np.max(np.abs(pull_mm)))
    if max_abs > 8.0:
        raise ValueError(f"pull_mm exceeds 8.0 mm limit: max|v|={max_abs:.6f}")

    if type(next_state) is not bytes:
        raise TypeError(f"next_state must be exact bytes object, got {type(next_state).__name__}")
    if len(next_state) > 4096:
        raise ValueError(f"next_state length {len(next_state)} exceeds 4096 bytes")

    np.savez(
        out_path,
        pull_mm=np.asarray(pull_mm, dtype=np.float64),
        next_state=np.frombuffer(next_state, dtype=np.uint8),
    )


if __name__ == "__main__":
    # Only preload numerical libraries. Each child imports the candidate
    # from scratch and can see just the packet committed for this call.
    import scipy.ndimage

    context = multiprocessing.get_context("fork")
    for line in sys.stdin:
        child = context.Process(target=run_phase, args=(Path(line.rstrip("\n")),))
        child.start()
        child.join(timeout=45)
        if child.is_alive():
            child.kill()
            child.join()
        print(child.exitcode, flush=True)
        child.close()
