import sys, io, struct, hashlib
import numpy as np
import torch
sys.path.insert(0,'/workspace')
import loader, reader

net = reader.calibrated()
def fingerprint():
    h = hashlib.sha256()
    for v in net.state_dict().values():
        h.update(v.detach().contiguous().numpy().tobytes())
    return h.digest(), tuple(m.training for m in net.modules())

original = fingerprint()
def send(x,shape):
    assert isinstance(x,np.ndarray) and x.dtype.kind=='f' and x.shape==shape
    x = np.array(x,dtype='<f8')
    sys.stdout.buffer.write(x.tobytes())
    sys.stdout.buffer.flush()
    return x

f = sys.stdin.buffer
while size := f.read(4):
    with np.load(io.BytesIO(f.read(struct.unpack('<I',size)[0])),allow_pickle=False) as z:
        sample = dict(z)
    backup = {k:v.copy() for k,v in sample.items()}
    pulse = send(loader.restore(sample),(160,4))
    response = np.frombuffer(f.read(1280),dtype='<f8').copy()
    before = pulse.copy(),response.copy()
    result = net.rate(pulse,response)
    assert fingerprint()==original and np.array_equal(before[0],pulse) and np.array_equal(before[1],response)
    assert sample.keys()==backup.keys() and all(np.array_equal(sample[k],v) for k,v in backup.items())
    send(result,(120,))
