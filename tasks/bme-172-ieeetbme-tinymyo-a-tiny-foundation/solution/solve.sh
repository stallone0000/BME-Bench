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

def jac(net,e,c):
    # Freeze only the attention residual in this approximate curvature.
    # Each local output then has just one input patch, so eight VJPs suffice.
    x=net.prepare_tokens(e[None].float(),c['blank'].repeat_interleave(20,1)[None])
    pos=torch.arange(10).repeat(16)[None]
    good=~c['pad'].repeat_interleave(10)[None,None,None,:]
    for b in net.blocks:
        x=x+b.attn(b.norm1(x),pos,good).detach()
        x=x+b.mlp(b.norm2(x))
    y=net.model_head(net.norm(x))@c['bank'].float().T
    return torch.stack([torch.autograd.grad(s,e,retain_graph=True)[0].reshape(160,20) for s in y.sum((0,1))],1).numpy()

def reconstruct(net,c):
    # Complete the square for raw measurements and source innovations.
    F,P,mean=physical(c)
    tau=float(c['tau'])
    d0=np.zeros(1400)
    # Start with soft side information. Rebuild the metric near each
    # improved estimate. Only the preconditioner drops cross-token terms.
    plan=[(.006,.18,30),(.002,.07,36),(.0007,.025,45),(tau,.009,69)]
    for tau,reg,n in plan:
        e=torch.from_numpy((F@(mean+d0)).reshape(16,200)).requires_grad_()
        j=jac(net,e,c)/tau
        R=sparse.bsr_matrix((j,np.arange(160),np.arange(161)),shape=(1280,3200))
        B=R@F
        Q=P+B.T@B+((reg/tau)**2)*(F.T@F)
        inv=factor(Q)
        # Evaluate the full coupled objective in whitened coordinates.
        def fun(z):
            d=d0+inv(z,True)
            x=mean+d
            e=torch.from_numpy((F@x).reshape(16,200)).requires_grad_()
            r=(net.telemetry(e,c)-c['link'])/tau
            loss=.5*r.square().sum()
            g=torch.autograd.grad(loss,e)[0].numpy().ravel()
            p=P@d
            return loss.item()+.5*d.dot(p),inv(p+F.T@g)
        z,loss,info=optimize.fmin_l_bfgs_b(fun,np.zeros(1400),m=18,maxiter=n,maxfun=n+10,maxls=10,factr=1e7)
        d0+=inv(z,True)
    return torch.tensor((mean+d0).reshape(200,7))

EXT
