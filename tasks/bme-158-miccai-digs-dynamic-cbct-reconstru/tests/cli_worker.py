"""Reusable isolated Python CLI worker for executing cbct4d.reconstruct.

Instruments xray_gaussian_rasterization_voxelization.GaussianRasterizer.forward
to verify that real dynamic CUDA rasterization with non-identity deformJacobians
receives finite nonzero gradients during every scan's reconstruction fit.
Tracks peak process RSS (Linux VmHWM) and peak PyTorch CUDA allocated bytes.
"""
from __future__ import annotations

import gc
import json
import os
import resource
import runpy
import sys
import time
import traceback

import torch
from xray_gaussian_rasterization_voxelization import GaussianRasterizer


def get_peak_rss_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class _RasterAudit:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_calls = 0
        self.dynamic_cuda_calls = 0
        self.dynamic_grad_ok = False
        self.max_jacobian_dev = 0.0


_AUDIT = _RasterAudit()
_ORIG_RASTER_FORWARD = GaussianRasterizer.forward


def _instrumented_raster_forward(
    self,
    means3D,
    means2D,
    opacities,
    scales=None,
    rotations=None,
    deformJacobians=None,
    cov3D_precomp=None,
):
    _AUDIT.total_calls += 1
    qualifying = False
    dev_val = 0.0
    if (
        deformJacobians is not None
        and isinstance(deformJacobians, torch.Tensor)
        and deformJacobians.is_cuda
        and deformJacobians.ndim == 3
        and deformJacobians.shape[0] >= 1
        and deformJacobians.shape[1:] == (3, 3)
        and torch.isfinite(deformJacobians).all()
    ):
        with torch.no_grad():
            eye = torch.eye(3, dtype=deformJacobians.dtype, device=deformJacobians.device).unsqueeze(0)
            dev_val = float((deformJacobians - eye).abs().max().item())
        if dev_val > 1e-6:
            qualifying = True
            _AUDIT.dynamic_cuda_calls += 1
            if dev_val > _AUDIT.max_jacobian_dev:
                _AUDIT.max_jacobian_dev = dev_val

    rendered_image, radii = _ORIG_RASTER_FORWARD(
        self,
        means3D=means3D,
        means2D=means2D,
        opacities=opacities,
        scales=scales,
        rotations=rotations,
        deformJacobians=deformJacobians,
        cov3D_precomp=cov3D_precomp,
    )

    if qualifying and isinstance(rendered_image, torch.Tensor) and rendered_image.requires_grad:
        def _grad_hook(grad):
            if (
                grad is not None
                and torch.isfinite(grad).all()
                and float(grad.abs().max().item()) > 0.0
            ):
                _AUDIT.dynamic_grad_ok = True
            return grad

        rendered_image.register_hook(_grad_hook)

    return rendered_image, radii


GaussianRasterizer.forward = _instrumented_raster_forward


def main():
    real_stdout = sys.stdout
    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd != "run":
            real_stdout.write(json.dumps({"ok": False, "error": f"Unknown cmd {cmd}"}) + "\n")
            real_stdout.flush()
            continue

        scan_path = req["scan_path"]
        output_dir = req["output_dir"]
        seed = int(req.get("seed", 0))
        os.makedirs(output_dir, exist_ok=True)
        _AUDIT.reset()

        t0 = time.perf_counter()
        ok = True
        err_msg = ""
        saved_argv = sys.argv[:]
        try:
            sys.stdout = sys.stderr
            sys.argv = [
                "cbct4d.reconstruct",
                "--input",
                scan_path,
                "--output",
                output_dir,
                "--seed",
                str(seed),
            ]
            runpy.run_module("cbct4d.reconstruct", run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            code = exc.code if isinstance(exc.code, int) else (0 if exc.code is None else 1)
            if code != 0:
                ok = False
                err_msg = f"CLI exited with code {code}"
        except Exception:
            ok = False
            err_msg = traceback.format_exc()[-2000:]
        finally:
            sys.argv = saved_argv
            sys.stdout = real_stdout
            if torch.cuda.is_available():
                torch.cuda.synchronize()
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

        elapsed = time.perf_counter() - t0
        peak_rss = get_peak_rss_bytes()
        peak_cuda = int(torch.cuda.max_memory_allocated()) if torch.cuda.is_available() else 0
        resp = {
            "ok": ok,
            "error": err_msg,
            "elapsed_sec": elapsed,
            "raster_calls": _AUDIT.total_calls,
            "dynamic_cuda_calls": _AUDIT.dynamic_cuda_calls,
            "dynamic_grad_ok": _AUDIT.dynamic_grad_ok,
            "max_jacobian_dev": _AUDIT.max_jacobian_dev,
            "peak_rss_bytes": peak_rss,
            "peak_cuda_bytes": peak_cuda,
        }
        real_stdout.write(json.dumps(resp) + "\n")
        real_stdout.flush()


if __name__ == "__main__":
    main()
