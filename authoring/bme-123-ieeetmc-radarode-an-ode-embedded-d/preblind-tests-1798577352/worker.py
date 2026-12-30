"""Fresh process per inference, forked from a clean library import."""
import ctypes
import os
import resource
import sys
import traceback
import numpy as np
import torch
import scipy.signal
import scipy.optimize


def isolate(source):
    os.chdir(source)
    os.setgroups([])
    os.setgid(65534)
    os.setuid(65534)
    resource.setrlimit(resource.RLIMIT_CORE,(0,0))
    resource.setrlimit(resource.RLIMIT_NPROC,(0,0))
    # Allow shared libraries and module imports, deny workspace and verifier access.
    lib = ctypes.CDLL(None, use_errno=True)
    def call(n,*args):
        result = lib.syscall(n,*args)
        if result < 0:
            raise OSError(ctypes.get_errno(), 'filesystem isolation')
        return result
    mask = ctypes.c_uint64((1<<13)-1)
    rules = call(444,ctypes.byref(mask),8,0)
    for path in [source,'/usr','/lib','/etc/ld.so.cache','/dev/null','/dev/urandom']:
        if os.path.exists(path):
            fd = os.open(path,os.O_PATH)
            rule = (ctypes.c_uint64*2)(12 if os.path.isdir(path) else 4,fd)
            call(445,rules,1,ctypes.byref(rule),0)
            os.close(fd)
    if lib.prctl(38,1,0,0,0):
        raise RuntimeError('no_new_privs')
    call(446,rules,0)
    os.close(rules)


def run(source, args, fd):
    isolate(source)
    for module in list(sys.modules):
        if module == "nets" or module.startswith("nets."):
            del sys.modules[module]
    sys.path.insert(0,source)
    torch.manual_seed(0)
    from nets.decoder import CNNLSTMDecoder
    from nets.ODE_solver import ECGParameterEstimator
    with torch.no_grad():
        features = CNNLSTMDecoder().eval()(*args)
        result = ECGParameterEstimator().eval()(features)
    if type(result) is not np.ndarray or result.dtype != np.float64 or result.shape != (32,3):
        raise ValueError('expected plain float64 (32,3)')
    os.write(fd,result.tobytes())


def infer(source,args):
    reader, writer = os.pipe()
    pid = os.fork()
    if not pid:
        try:
            os.close(reader)
            run(source,args,writer)
        except BaseException:
            traceback.print_exc(limit=4)
            os._exit(1)
        os._exit(0)
    os.close(writer)
    _,status,usage = os.wait4(pid,0)
    data = os.read(reader,769)
    os.close(reader)
    if status or len(data)!=768:
        raise RuntimeError(f'inference failed (status {status})')
    if usage.ru_maxrss >= 3*1024**2:
        raise MemoryError('3 GiB RSS limit')
    return np.frombuffer(data,dtype=float).reshape(32,3).copy(),usage.ru_maxrss
