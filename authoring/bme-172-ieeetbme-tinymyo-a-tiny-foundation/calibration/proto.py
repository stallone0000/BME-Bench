import torch
import numpy as np
from scipy import sparse, linalg, optimize
from device import electrodes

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
    m = sparse.tril(P,format='coo')
    bw = (m.row-m.col).max()
    d = np.zeros((bw+1,P.shape[0]))
    d[m.row-m.col,m.col] = m.data
    lo = linalg.cholesky_banded(d,lower=True,check_finite=False)
    lo = np.asfortranarray(lo)
    def solve(z,trans=False):
        return linalg.blas.dtbsv(bw,lo,z,lower=1,trans=int(trans))
    return solve

def recover(net,c,mode='static',its=65):
    if mode=="cont":return best(net,c,its,[(.006,.18,its//6),(.002,.07,its//5),(.0007,.025,its//4),(.0005,.009,its*23//60)])
    if mode=="best":return best(net,c,its)
    F,P,mean=physical(c)
    if mode=='raw':
        return torch.tensor(mean.reshape(200,7))
    tau=float(c['tau'])
    if mode=='static':
        mask=(~c['blank']).numpy().ravel()
        R=sparse.kron(sparse.diags(mask.astype(float)),c['bank'].numpy()/tau,format='csr')
        B=R@F
        Q=P+B.T@B
    if mode=='white':
        Q=P
    if mode=='diag':
        Q=sparse.diags(P.diagonal()+np.asarray(F.power(2).sum(0)).ravel()*.4/tau**2)
    inv=factor(Q)
    def fun(z):
        d=inv(z,True)
        x=mean+d
        e=torch.from_numpy((F@x).reshape(16,200)).requires_grad_()
        r=(net.telemetry(e,c)-c['link'])/tau
        loss=.5*r.square().sum()
        g=torch.autograd.grad(loss,e)[0].numpy().ravel()
        p=P@d
        return loss.item()+.5*d.dot(p),inv(p+F.T@g)
    z,loss,info=optimize.fmin_l_bfgs_b(fun,np.zeros(1400),m=18,maxiter=its,factr=1e7)
    return torch.tensor((mean+inv(z,True)).reshape(200,7))

def jac(net,e,c):
    x=net.prepare_tokens(e[None].float(),c['blank'].repeat_interleave(20,1)[None])
    pos=torch.arange(10).repeat(16)[None]
    good=~c['pad'].repeat_interleave(10)[None,None,None,:]
    for b in net.blocks:
        x=x+b.attn(b.norm1(x),pos,good).detach()
        x=x+b.mlp(b.norm2(x))
    y=net.model_head(net.norm(x))@c['bank'].float().T
    return torch.stack([torch.autograd.grad(s,e,retain_graph=True)[0].reshape(160,20) for s in y.sum((0,1))],1).numpy()

def best(net,c,its,plan=None):
    F,P,mean=physical(c)
    tau=float(c['tau'])
    d0=np.zeros(1400)
    if plan is None: plan=[(.22,its//6),(.075,its//6),(.025,its//4),(.008,its*5//12)]
    for step in plan:
        reg,n=step[-2:]
        if len(step)==3:tau=step[0]
        e=torch.from_numpy((F@(mean+d0)).reshape(16,200)).requires_grad_()
        j=jac(net,e,c)/tau
        R=sparse.bsr_matrix((j,np.arange(160),np.arange(161)),shape=(1280,3200))
        B=R@F
        Q=P+B.T@B+((reg/tau)**2)*(F.T@F)
        inv=factor(Q)
        def fun(z):
            d=d0+inv(z,True)
            x=mean+d
            e=torch.from_numpy((F@x).reshape(16,200)).requires_grad_()
            r=(net.telemetry(e,c)-c['link'])/tau
            loss=.5*r.square().sum()
            g=torch.autograd.grad(loss,e)[0].numpy().ravel()
            p=P@d
            return loss.item()+.5*d.dot(p),inv(p+F.T@g)
        z,loss,info=optimize.fmin_l_bfgs_b(fun,np.zeros(1400),m=18,maxiter=n,factr=1e7)
        d0+=inv(z,True)
    return torch.tensor((mean+d0).reshape(200,7))
