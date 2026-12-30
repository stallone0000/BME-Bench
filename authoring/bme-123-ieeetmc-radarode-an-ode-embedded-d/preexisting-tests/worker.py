"""Run the editable heads in a separate, read-confined interpreter."""
import ctypes as ct
import os
import resource
import sys


def confine():
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_FSIZE, (1048576,1048576))
    # Linux Landlock read access for runtime libraries and the copied modules.
    lib = ct.CDLL(None, use_errno=True)
    def check(status):
        if status < 0:
            raise OSError(ct.get_errno(), 'read confinement')
        return status
    mask = ct.c_uint64(12)
    rules = check(lib.syscall(444,ct.byref(mask),8,0))
    class PathRule(ct.Structure):
        _fields_ = [('access',ct.c_uint64),('fd',ct.c_int32)]
    for path in ('.','/usr','/etc','/dev','/sys','/proc/self','/opt'):
        if os.path.isdir(path):
            fd = os.open(path, os.O_PATH)
            check(lib.syscall(445,rules,1,ct.byref(PathRule(12,fd)),0))
            os.close(fd)
    check(lib.prctl(38,1,0,0,0))
    check(lib.syscall(446,rules,0))
    os.close(rules)


confine()
sys.path.insert(0,os.getcwd())
sink = sys.stdout.buffer
sys.stdout = sys.stderr
import numpy as np
import torch
import random
from nets.decoder import CNNLSTMDecoder
from nets.ODE_solver import ECGParameterEstimator

with torch.no_grad():
    for _ in range(int(sys.argv[1])):
        random.seed(0)
        torch.manual_seed(0)
        np.random.seed(0)
        x, q, h, k = [np.load(sys.stdin.buffer, allow_pickle=False) for _ in range(4)]
        features = CNNLSTMDecoder().eval()(x, q, h, int(k))
        out = ECGParameterEstimator().eval()(features)
        if type(out) is not np.ndarray or out.shape != (int(k),3) or out.dtype != np.float64:
            raise ValueError('Expected a float64 array of electrical beats')
        sink.write(out.tobytes())
