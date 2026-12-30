"""One isolated, reusable CLI interpreter. Only paths and the CLI seed cross the pipe."""
import gc
import json
import os
import resource
import runpy
import sys
import traceback

import torch
from xray_gaussian_rasterization_voxelization import GaussianRasterizer

original = GaussianRasterizer.forward


def observe(self, *args, **kwargs):
    global transported
    k = args[5] if len(args) > 5 else kwargs.get("deformJacobians")
    if torch.is_tensor(k) and k.is_cuda and k.ndim == 3 and k.shape[-2:] == (3,3):
        transported += 1
    return original(self, *args, **kwargs)


GaussianRasterizer.forward = observe
response = os.fdopen(int(sys.argv[1]), "w", buffering=1)
for request in sys.stdin:
    scan, dest, seed = json.loads(request)
    sys.argv = ["cbct4d.reconstruct", "--input", scan, "--output", dest, "--seed", str(seed)]
    transported = 0
    rc, error = 0, ""
    try:
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            runpy.run_module("cbct4d.reconstruct", run_name="__main__", alter_sys=True)
        except SystemExit as exc:
            if exc.code not in (None, 0):
                raise
        torch.cuda.synchronize()
    except BaseException:
        rc, error = 1, traceback.format_exc()[-1000:]
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
    gpu = torch.cuda.max_memory_allocated() / 2**30
    response.write(json.dumps([rc, error, peak, gpu, transported])+"\n")
# Avoid the platform's sporadic CUDA extension destructor race.
os._exit(0)
