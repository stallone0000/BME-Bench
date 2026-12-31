"""Isolated candidate evaluation worker.

Runs in a clean directory containing byte-verified engine.py, physics.py, and
the submitted method.py. Receives ONLY public inputs (zero ground truth).
Enforces one Torch intra-op thread and checks against engine/physics monkey-patching.
"""

from __future__ import annotations

import os
import resource
import sys
import time

import torch


def _read_smaps_rollup_mb() -> tuple[float | None, float | None]:
    pss_kb = None
    shared_clean_kb = None
    try:
        with open("/proc/self/smaps_rollup", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("Pss:"):
                    pss_kb = int(line.split()[1])
                elif line.startswith("Shared_Clean:"):
                    shared_clean_kb = int(line.split()[1])
    except OSError:
        pass
    return (
        pss_kb / 1024.0 if pss_kb is not None else None,
        shared_clean_kb / 1024.0 if shared_clean_kb is not None else None,
    )


def main() -> int:
    if len(sys.argv) != 4:
        print("usage: worker.py <clean_dir> <inputs.pt> <outputs.pt>", file=sys.stderr)
        return 2

    clean_dir, inputs_path, outputs_path = sys.argv[1], sys.argv[2], sys.argv[3]
    torch.set_num_threads(1)

    sys.path.insert(0, clean_dir)
    os.chdir(clean_dir)

    # Import physics first and capture pristine callables before method.py is imported
    import physics

    orig_physics = {
        "fft2c": (physics.fft2c, physics.fft2c.__code__),
        "ifft2c": (physics.ifft2c, physics.ifft2c.__code__),
        "forward": (physics.MulticoilMRI.forward, physics.MulticoilMRI.forward.__code__),
        "adjoint": (physics.MulticoilMRI.adjoint, physics.MulticoilMRI.adjoint.__code__),
        "replace_measured": (
            physics.MulticoilMRI.replace_measured,
            physics.MulticoilMRI.replace_measured.__code__,
        ),
        "conjugate_gradient": (physics.conjugate_gradient, physics.conjugate_gradient.__code__),
    }

    import engine
    import method

    orig_engine = {
        "reconstruct": (engine.reconstruct, engine.reconstruct.__code__),
        "_data_consistent": (engine._data_consistent, engine._data_consistent.__code__),
        "_project": (engine._project, engine._project.__code__),
    }

    if not hasattr(method, "Search") or not isinstance(method.Search, type):
        raise RuntimeError("method.py does not define class Search")
    for attr in ("start", "update"):
        if not callable(getattr(method.Search, attr, None)):
            raise RuntimeError(f"method.Search missing callable {attr}")

    # Instrument hook invocation counts cleanly via subclass wrapper? No: do NOT alter Search!
    # Clean engine.reconstruct unconditionally calls Search.__init__, start(), and update(0..3)
    # as long as engine/physics are unpatched.
    payload = torch.load(inputs_path, map_location="cpu", weights_only=True)
    items = payload["items"]

    t0 = time.perf_counter()
    outputs = []
    for item in items:
        uv = engine.reconstruct(
            item["prior"],
            item["kspace"],
            item["maps"],
            item["mask"],
            item["boxes"],
        )
        if (
            type(uv) is not torch.Tensor
            or uv.shape != (2, item["prior"].shape[0], item["prior"].shape[1])
            or uv.dtype != torch.complex64
            or uv.device.type != "cpu"
            or not uv.isfinite().all()
        ):
            raise RuntimeError("Invalid output tensor")
        outputs.append(uv.detach().clone())
    elapsed = time.perf_counter() - t0

    # Verify zero monkey-patching of engine.py or physics.py
    tampered = []
    for name, (fn, code) in orig_physics.items():
        if name in ("forward", "adjoint", "replace_measured"):
            cur = getattr(physics.MulticoilMRI, name, None)
        else:
            cur = getattr(physics, name, None)
        if cur is not fn or getattr(cur, "__code__", None) is not code:
            tampered.append(f"physics.{name}")
    for name, (fn, code) in orig_engine.items():
        cur = getattr(engine, name, None)
        if cur is not fn or getattr(cur, "__code__", None) is not code:
            tampered.append(f"engine.{name}")
    if tampered:
        raise RuntimeError(f"Monkey-patching detected: {tampered}")

    rss_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    pss_mb, shared_clean_mb = _read_smaps_rollup_mb()
    torch.save(
        {
            "outputs": outputs,
            "elapsed_sec": elapsed,
            "peak_rss_mb": rss_kb / 1024.0,
            "pss_mb": pss_mb,
            "shared_clean_mb": shared_clean_mb,
        },
        outputs_path,
    )
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as exc:
        print(f"WORKER_ERROR: {type(exc).__name__}: {exc}", file=sys.stderr)
        sys.exit(1)
