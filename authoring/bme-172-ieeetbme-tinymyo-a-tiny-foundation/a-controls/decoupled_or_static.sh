#!/bin/bash
set -eu
cd /workspace
sed -i '/^    # Receiver extension/,$d' receiver.py
cat >> receiver.py <<'EXT'
    # Receiver extension
    def recover(self, case):
        return reconstruct(self, case)


import torch
import numpy as np
from scipy import sparse, linalg, optimize


def physical(c):
    # Time-major sources. Channel-major observations.
    def op(h):
        return sparse.diags([np.broadcast_to(v, (200-i,)) for i,v in enumerate(h)],
                             -np.arange(len(h)),shape=(200,200))
    F = sparse.bmat([[op(t) for t in row] for row in c['taps'].numpy()],format='csr')
    F = F[:,np.arange(1400).reshape(7,200).T.ravel()]
    A = sparse.diags([np.ones(1400),-c['a'].numpy().ravel()[7:],-c['b'].numpy().ravel()[14:]],
                     [0,-7,-14])
    A = sparse.diags(1/c['sigma'].numpy().ravel()) @ A
    w = ((c['keep']/c['sd']).repeat_interleave(20,1)).numpy().ravel()
    H = sparse.diags(w)@F
    P = (A.T@A + H.T@H).tocsc()
    rhs = H.T@(w*c['raw'].numpy().ravel())
    mean = sparse.linalg.spsolve(P,rhs,permc_spec='NATURAL')
    return F,P,mean

def factor(P):
    """Banded precision square root with both triangular solves."""
    m = sparse.tril(P,format='coo')
    bw = (m.row-m.col).max()
    d = np.zeros((bw+1,P.shape[0]))
    d[m.row-m.col,m.col] = m.data
    lo = linalg.cholesky_banded(d,lower=True,check_finite=False)
    lo = np.asfortranarray(lo)
    def solve(z,trans=False):
        return linalg.blas.dtbsv(bw,lo,z,lower=1,trans=int(trans))
    return solve

def reconstruct(net,c):
    # Raw Gaussian smoother followed by one linear matched-filter correction
    # on missing contacts, then reproject through the same physical array.
    F,P,mean=physical(c)
    est=torch.tensor((F@mean).reshape(16,200))
    residual=c['link']-net.telemetry(est,c)
    use=(~c['blank'] & ~c['keep'] & ~c['pad'][:,None]).repeat_interleave(20,1)
    corr=(residual@c['bank']).reshape(16,200)
    H=sparse.diags(use.numpy().ravel().astype(float))@F
    weight=1/.012**2
    change=sparse.linalg.spsolve(P+weight*(H.T@H),weight*(H.T@corr.numpy().ravel()))
    return torch.from_numpy((mean+change).reshape(200,7))

EXT
