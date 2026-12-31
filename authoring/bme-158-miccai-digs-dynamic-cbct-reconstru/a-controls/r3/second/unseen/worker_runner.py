"""Reusable persistent CLI worker for cbct4d.reconstruct.

Runs cbct4d.reconstruct as __main__ with CLI arguments per CONTRACT §5.3,
instruments GaussianRasterizer.forward for CUDA deformJacobians [N_g, 3, 3],
and tracks Linux peak RSS (VmHWM) and peak PyTorch CUDA allocated bytes.
"""
import contextlib
import gc
import io
import json
import os
import runpy
import sys
import time
import traceback

import torch
from xray_gaussian_rasterization_voxelization import GaussianRasterizer


def _read_vmhwm_bytes() -> int:
    try:
        with open("/proc/self/status", "r", encoding="utf-8") as f:
            for line in f:
                if line.startswith("VmHWM:"):
                    parts = line.split()
                    if len(parts) >= 2:
                        return int(parts[1]) * 1024
    except Exception:
        pass
    import resource
    return int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024


class _RasterizerMonitor:
    def __init__(self):
        self.reset()

    def reset(self):
        self.total_calls = 0
        self.deform_jac_cuda_calls = 0
        self.deform_jac_nonidentity_calls = 0
        self.max_ng_seen = 0
        self.dynamic_backward = False


_MONITOR = _RasterizerMonitor()
_ORIG_FORWARD = GaussianRasterizer.forward


def _instrumented_forward(
    self,
    means3D,
    means2D,
    opacities,
    scales=None,
    rotations=None,
    deformJacobians=None,
    cov3D_precomp=None,
):
    _MONITOR.total_calls += 1
    dynamic = False
    if (
        deformJacobians is not None
        and isinstance(deformJacobians, torch.Tensor)
        and deformJacobians.is_cuda
        and deformJacobians.ndim == 3
        and deformJacobians.shape[1:] == (3, 3)
        and deformJacobians.shape[0] > 0
    ):
        _MONITOR.deform_jac_cuda_calls += 1
        _MONITOR.max_ng_seen = max(_MONITOR.max_ng_seen, int(deformJacobians.shape[0]))
        try:
            with torch.no_grad():
                eye = torch.eye(
                    3, device=deformJacobians.device, dtype=deformJacobians.dtype
                ).unsqueeze(0)
                if float((deformJacobians - eye).abs().max().item()) > 1e-6:
                    _MONITOR.deform_jac_nonidentity_calls += 1
                    dynamic = True
        except Exception:
            pass
    result = _ORIG_FORWARD(
        self,
        means3D,
        means2D,
        opacities,
        scales=scales,
        rotations=rotations,
        deformJacobians=deformJacobians,
        cov3D_precomp=cov3D_precomp,
    )

    if dynamic and result[0].requires_grad and not _MONITOR.dynamic_backward:
        def record(grad):
            if torch.isfinite(grad).all() and torch.count_nonzero(grad):
                _MONITOR.dynamic_backward = True
        result[0].register_hook(record)
    return result


GaussianRasterizer.forward = _instrumented_forward


def main():
    proto_out = sys.stdout
    peak_cuda_overall = 0

    for raw_line in sys.stdin:
        line = raw_line.strip()
        if not line:
            continue
        req = json.loads(line)
        cmd = req.get("cmd")
        if cmd == "quit":
            break
        if cmd != "run":
            proto_out.write(json.dumps({"ok": False, "error": f"unknown cmd {cmd}"}) + "\n")
            proto_out.flush()
            continue

        input_npz = req["input"]
        output_dir = req["output"]
        seed = int(req.get("seed", 0))

        _MONITOR.reset()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        t0 = time.monotonic()
        buf_out = io.StringIO()
        buf_err = io.StringIO()
        ok = True
        err_msg = ""
        exited_sysexit = False

        old_argv = list(sys.argv)
        try:
            sys.argv = [
                "cbct4d.reconstruct",
                "--input",
                input_npz,
                "--output",
                output_dir,
                "--seed",
                str(seed),
            ]
            with contextlib.redirect_stdout(buf_out), contextlib.redirect_stderr(buf_err):
                try:
                    runpy.run_module("cbct4d.reconstruct", run_name="__main__", alter_sys=True)
                except SystemExit as se:
                    exited_sysexit = True
                    if se.code not in (None, 0):
                        ok = False
                        err_msg = f"SystemExit({se.code})"
        except Exception:
            ok = False
            err_msg = traceback.format_exc()
        finally:
            sys.argv = old_argv

        elapsed = time.monotonic() - t0
        if torch.cuda.is_available():
            torch.cuda.synchronize()
            cur_peak_cuda = int(torch.cuda.max_memory_allocated())
            peak_cuda_overall = max(peak_cuda_overall, cur_peak_cuda)
        peak_rss = _read_vmhwm_bytes()

        resp = {
            "ok": ok,
            "elapsed_sec": elapsed,
            "error": err_msg,
            "exited_sysexit": exited_sysexit,
            "stdout_tail": buf_out.getvalue()[-1000:],
            "stderr_tail": buf_err.getvalue()[-1000:],
            "dynamic_backward": _MONITOR.dynamic_backward,
            "raster_total_calls": _MONITOR.total_calls,
            "raster_deform_jac_cuda_calls": _MONITOR.deform_jac_cuda_calls,
            "raster_deform_jac_nonidentity_calls": _MONITOR.deform_jac_nonidentity_calls,
            "raster_max_ng_seen": _MONITOR.max_ng_seen,
            "peak_rss_bytes": peak_rss,
            "peak_cuda_bytes": peak_cuda_overall,
        }
        proto_out.write(json.dumps(resp) + "\n")
        proto_out.flush()


if __name__ == "__main__":
    main()
