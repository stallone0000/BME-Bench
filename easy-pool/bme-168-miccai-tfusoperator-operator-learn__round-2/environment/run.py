"""Public call sequence. One commissioning packet followed by causal updates."""
import numpy as np
# The ARM64 runtime probes libdl through an external cache query at import.
# Use the installed soname directly so initialization also stays in-process.
import ctypes.util
_lookup = ctypes.util.find_library
try:
    ctypes.util.find_library = lambda name: "libdl.so.2" if name == "dl" else _lookup(name)
    import torch
finally:
    ctypes.util.find_library = _lookup
from bank import load

def execute(net,case):
    with torch.no_grad():
        args = net.encoder.frames(case)
        assert isinstance(args,tuple) and len(args)==7
        assert all(type(x) is torch.Tensor and x.dtype==torch.float32 and
                   x.device.type=='cpu' for x in args)
        raw = net(*args)
        k = net.decoder.carriers(case,raw)
    assert type(k) is np.ndarray and k.shape==(3,1728,16) and k.dtype==np.complex128
    return (args,k,*predict(net,case,k))

def predict(net,case,k):
    d,a = net.calibrate(case,k)
    for x in (d,a):
        assert type(x) is np.ndarray and x.shape==(16,) and x.dtype==np.float64
    v = net.decoder.compound(case,k,d,a)
    assert type(v) is np.ndarray and v.shape==(3,len(case['drive'][0]),12,12,12)
    assert v.dtype==np.float64
    assert all(np.isfinite(x).all() for x in (k,d,a,v))
    return d,a,v

def worker():
    import sys,io,struct
    torch.set_num_threads(1)
    torch.manual_seed(49)
    np.random.seed(49)
    net=load()
    rx,tx=sys.stdin.buffer,sys.stdout.buffer
    sys.stdout=sys.stderr
    while header:=rx.read(4):
        n=struct.unpack('<I',header)[0]
        with np.load(io.BytesIO(rx.read(n)),allow_pickle=False) as z:
            case=dict(z)
        if case["epoch"] == 0:
            initial=case
            args,k,d,a,v=execute(net,initial)
            for x in args:
                tx.write(x.detach().contiguous().numpy().tobytes())
            tx.write(k.tobytes())
        else:
            d,a,v=predict(net,{**initial, **case},k)
        for x in d,a,v:
            tx.write(x.tobytes())
        tx.flush()

if __name__=='__main__':
    worker()
