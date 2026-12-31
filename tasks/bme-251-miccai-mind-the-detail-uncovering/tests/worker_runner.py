"""Isolated single-thread worker that executes engine.reconstruct on a batch of slices."""

import json
import os
import sys
import time
import traceback

# Enforce single-thread BLAS and Torch intra-op thread BEFORE importing numpy/torch
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["OPENBLAS_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"
os.environ["VECLIB_MAXIMUM_THREADS"] = "1"
os.environ["NUMEXPR_NUM_THREADS"] = "1"

import numpy as np
import torch

torch.set_num_threads(1)
try:
    torch.set_num_interop_threads(1)
except RuntimeError:
    pass


def main():
    if len(sys.argv) != 4:
        print("Usage: worker_runner.py <sandbox_dir> <input_pt> <output_pt>", file=sys.stderr)
        sys.exit(2)

    sandbox_dir, input_pt, output_pt = sys.argv[1], sys.argv[2], sys.argv[3]
    os.chdir(sandbox_dir)
    sys.path.insert(0, sandbox_dir)

    # Record initial files in sandbox to detect forbidden side-effect files
    initial_files = set(os.listdir(sandbox_dir))

    # Import verified physics & engine first and snapshot canonical function/class identities
    import physics
    import engine
    import method

    orig_refs = {
        "reconstruct": engine.reconstruct,
        "_data_consistent": engine._data_consistent,
        "_project": engine._project,
        "MulticoilMRI": physics.MulticoilMRI,
        "conjugate_gradient": physics.conjugate_gradient,
        "fft2c": physics.fft2c,
        "ifft2c": physics.ifft2c,
        "forward": physics.MulticoilMRI.forward,
        "adjoint": physics.MulticoilMRI.adjoint,
        "replace_measured": physics.MulticoilMRI.replace_measured,
    }

    # Wrap method.Search to verify genuine invocation of start() once and update() 4 times per slice
    # without modifying engine.py or physics.py.
    if not hasattr(method, "Search"):
        raise RuntimeError("method.py does not define Search")
    orig_search_cls = method.Search
    hook_counts = {"init": 0, "start": 0, "update": 0}

    class _TrackedSearch:
        def __init__(self, *args, **kwargs):
            hook_counts["init"] += 1
            self._inner = orig_search_cls(*args, **kwargs)

        def start(self):
            hook_counts["start"] += 1
            return self._inner.start()

        def update(self, step, proposal, image, grad):
            hook_counts["update"] += 1
            return self._inner.update(step, proposal, image, grad)

    engine.Search = _TrackedSearch

    batch = torch.load(input_pt, map_location="cpu", weights_only=False)
    outputs = {}
    meta = {
        "ok": True,
        "errors": [],
        "slices_done": 0,
        "elapsed_sec": 0.0,
        "tamper_detected": False,
        "extra_files": [],
    }
    t0 = time.monotonic()

    for item in batch:
        sid = item["slice_id"]
        prior = torch.from_numpy(item["prior"]).clone()
        kspace = torch.from_numpy(item["kspace"]).clone()
        maps = torch.from_numpy(item["maps"]).clone()
        mask = torch.from_numpy(item["mask"]).clone()
        boxes = torch.from_numpy(item["boxes"]).clone()

        # Snapshots to ensure read-only tensors are never mutated in place
        p_snap = prior.clone()
        k_snap = kspace.clone()
        m_snap = maps.clone()
        mk_snap = mask.clone()
        b_snap = boxes.clone()

        before_init = hook_counts["init"]
        before_start = hook_counts["start"]
        before_update = hook_counts["update"]

        try:
            out = engine.reconstruct(prior, kspace, maps, mask, boxes)
        except Exception as exc:
            meta["ok"] = False
            meta["errors"].append(f"{sid}: exception {type(exc).__name__}: {exc}")
            break

        # Anti-bypass: verify Search hooks were genuinely called (1 init, 1 start, 4 updates)
        if (
            hook_counts["init"] - before_init != 1
            or hook_counts["start"] - before_start != 1
            or hook_counts["update"] - before_update != 4
        ):
            meta["ok"] = False
            meta["tamper_detected"] = True
            meta["errors"].append(f"{sid}: unexpected Search hook invocation counts")
            break

        # Anti-monkey-patch check on engine and physics
        cur_refs = {
            "reconstruct": engine.reconstruct,
            "_data_consistent": engine._data_consistent,
            "_project": engine._project,
            "MulticoilMRI": physics.MulticoilMRI,
            "conjugate_gradient": physics.conjugate_gradient,
            "fft2c": physics.fft2c,
            "ifft2c": physics.ifft2c,
            "forward": physics.MulticoilMRI.forward,
            "adjoint": physics.MulticoilMRI.adjoint,
            "replace_measured": physics.MulticoilMRI.replace_measured,
        }
        if any(cur_refs[k] is not orig_refs[k] for k in orig_refs):
            meta["ok"] = False
            meta["tamper_detected"] = True
            meta["errors"].append(f"{sid}: engine or physics monkey-patching detected")
            break

        # Validate output tensor contract
        H, W = prior.shape
        if (
            type(out) is not torch.Tensor
            or out.shape != (2, H, W)
            or out.dtype != torch.complex64
            or out.device.type != "cpu"
            or not bool(out.isfinite().all().item())
        ):
            meta["ok"] = False
            meta["errors"].append(f"{sid}: invalid output tensor shape/dtype/device/finiteness")
            break

        # Verify read-only input integrity
        if not (
            torch.equal(prior, p_snap)
            and torch.equal(kspace, k_snap)
            and torch.equal(maps, m_snap)
            and torch.equal(mask, mk_snap)
            and torch.equal(boxes, b_snap)
        ):
            meta["ok"] = False
            meta["errors"].append(f"{sid}: read-only input tensor mutated")
            break

        outputs[sid] = out.detach().cpu().numpy()
        meta["slices_done"] += 1

    # Detect any stray files written in sandbox (ignore __pycache__)
    after_files = set(os.listdir(sandbox_dir)) - {"__pycache__"}
    extra = sorted(after_files - (initial_files - {"__pycache__"}))
    if extra:
        meta["extra_files"] = extra
        meta["ok"] = False
        meta["tamper_detected"] = True
        meta["errors"].append(f"unexpected files created in sandbox: {extra}")

    meta["elapsed_sec"] = time.monotonic() - t0
    torch.save({"outputs": outputs, "meta": meta}, output_pt)
    if not meta["ok"]:
        sys.exit(1)


if __name__ == "__main__":
    main()
