#!/bin/bash
set -eu
cd /workspace
cat > standalone.py <<'PY'
import numpy as np
from scipy.sparse.linalg import LinearOperator,cg


def reconstruct(scan):
    m = scan.nominal
    y,x = (np.indices(scan.labels.shape)-len(scan.labels)//2)/len(scan.labels)
    dy,dx,phase = scan.monitor[scan.labels].transpose(2,0,1)
    b = scan.data*np.exp(1j*(2*np.pi*(y*dy+x*dx)-phase))
    def transform(a,fn):
        return np.fft.fftshift(fn(np.fft.ifftshift(a,axes=(-2,-1)),norm='ortho'),axes=(-2,-1))
    def adj(k):
        return np.sum(m.conj()*transform(k,np.fft.ifft2),0).ravel()
    def normal(v):
        k = transform(m*v.reshape(x.shape),np.fft.fft2)
        return adj(k*(scan.labels>=0))+.003*v
    op = LinearOperator((x.size,x.size),matvec=normal,dtype=complex)
    img = cg(op,adj(b),maxiter=50)[0].reshape(x.shape)
    return m*img, scan.monitor
PY
python3 - <<'PY'
from types import SimpleNamespace
from smoke import data, labels, nominal, pose
from standalone import reconstruct
import numpy as np
out, _ = reconstruct(SimpleNamespace(data=data, labels=labels, nominal=nominal, monitor=pose))
assert np.isfinite(out).all() and out.shape == data.shape
print('standalone solution norm', np.linalg.norm(out))
PY
