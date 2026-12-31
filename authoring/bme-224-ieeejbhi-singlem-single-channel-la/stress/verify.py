import hashlib
import json
import os
import subprocess
import sys
import tempfile
import time
import types
from pathlib import Path

import numpy as np
from scipy.fft import dct, idct

sys.path.insert(0, '/tests')
from signals import suite

SEED = int(os.environ.get("SUITE_SEED") or 41946643628741)
LIMIT = np.array([.77, 1.42, .154, .154])
WORST = np.array([1.00, 1.56, .184, .18])
DIGESTS = {'weights.bin': '12a4698d29a0aee3a715620c7066aeb3776d69d3a93354ef7023d460dca92f7c', 'model.py': 'b899e93312ee139cd38937366e0d450bec83e3978dd98b5dde3582cafcc173a8', 'adapter.py': '3cda0d4bf0d9fd3090f8082b66732564b9079a0d5e4b0ba34fa50bb268f7500f'}


def frozen(name):
    data = Path(name).read_bytes()
    if name.endswith('.py'):
        header = b'    def receive(self, x):\n' if name=='model.py' else b'    def pack(self, x):\n'
        data = data[:data.index(header)+len(header)]
    assert hashlib.sha256(data).hexdigest() == DIGESTS[name], name
    return data


def check():
    start = time.monotonic()
    frozen("weights.bin")
    model = frozen('model.py')
    adapter = frozen('adapter.py')
    print("suite seed", SEED)
    x = suite(SEED)
    rng = np.random.default_rng(SEED+110)
    order = rng.permutation(len(x))
    v = rng.uniform(-1,1,(7,2,4,16)).astype('f')
    with tempfile.TemporaryDirectory() as d:
        paths = [str(Path(d)/s) for s in ('x.npy','v.npy','out.npz')]
        np.save(paths[0],x[order])
        np.save(paths[1],v)
        subprocess.run([sys.executable,'-I','/tests/runner.py',*paths],check=True)
        with np.load(paths[-1],allow_pickle=False) as data:
            q = data['codes']
            assert q.shape == x.shape and q.dtype == np.int16
            q = q[order.argsort()]
            fp, gp = data['features'], data['grad']
    print("packet digest", hashlib.sha256(q.tobytes()).hexdigest())
    print("decoded nonzeros", np.count_nonzero(q,axis=1).max())
    assert np.all(np.count_nonzero(q,axis=1)<=164)
    y = idct(q.astype(float)/128, norm='ortho')
    print("decoded peak",np.max(abs(y)))
    assert np.max(abs(y)) <= 100
    # Rebuild only the immutable code, without submitted methods.
    import torch
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True)
    sys.modules['model'] = types.ModuleType("model")
    exec(model+b'        pass\n',vars(sys.modules['model']))
    env = {}
    exec(adapter+b'        pass\n',env)
    rx = env['Adapter']()

    def views(w):
        return torch.stack([rx.model(torch.stack(
            [w[:,i:i+128] for i in range(offset,offset+384,96)],1)*.01)[0]
            for offset in [0,48]],1)

    p = torch.tensor(x[order[:len(v)]],device='cuda',requires_grad=True)
    f = views(p)
    g, = torch.autograd.grad((f*torch.tensor(v,device='cuda')).sum(),p)
    for pred,ref in [(fp,f),(gp,g)]:
        assert pred.shape == tuple(ref.shape) and pred.dtype == np.float32
        np.testing.assert_allclose(pred,ref.detach().cpu().numpy(),atol=2e-5,rtol=1e-4)
    # Independent extraction via the original channel-wise adapter.
    def read(w):
        return np.stack([rx.extract(w[:,None,k:k+416]*np.float32(.01),48)[:,0]
                         for k in (0,48)],1).astype(float)

    rep = read(y.astype('f')) - read(x)
    err = y-x
    floor2 = (np.sort(abs(dct(x.astype(float),norm='ortho')))[:,:-164]**2).sum(1)
    band = np.fft.rfft(err,norm='ortho')[:,48:182]
    squared = np.column_stack([np.maximum(0,(err**2).sum(1)/floor2-1),
                               2*(abs(band)**2).sum(1)/floor2,
                               (rep**2).mean((2,3))*1e6])
    pooled = np.sqrt(squared.mean(0))
    groups = np.sqrt(squared.reshape(12,-1,4).mean(1))
    print(json.dumps(dict(pooled=pooled.tolist(),groups=groups.tolist(),
                          worst=groups.max(0).tolist(),fails=(groups>WORST).sum(0).tolist())))
    print("verify seconds",time.monotonic()-start, "memory peak",Path('/sys/fs/cgroup/memory.peak').read_text().strip() if Path('/sys/fs/cgroup/memory.peak').exists() else "unknown")
    assert (pooled <= LIMIT).all() and (groups <= WORST).all()


if __name__ == '__main__':
    check()
