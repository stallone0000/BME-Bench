"""Exact band-limited interpolation, whitening, graduated group-robust LBFGS."""
import torch
import numpy as np
from scipy.ndimage import convolve1d


def recover(model, received, indices, side, sigma):
    n = received.size // 800
    known = np.nan_to_num(received.reshape(n,800)).astype('d')
    cols = np.where(np.isnan(received.reshape(n,800)))[1].reshape(n,-1)
    f = np.fft.rfftfreq(800,.005)
    omega = np.outer(np.arange(800), f[(f<.5)|(f>75)])*(2*np.pi/200)
    stop = np.column_stack([np.cos(omega),np.sin(omega[:,1:-1])])/20
    q,r = np.linalg.qr(stop[cols],mode='complete')
    k = stop.shape[1]
    init = q[:,:,:k]@np.linalg.solve(r[:,:k].transpose(0,2,1),-(known@stop)[...,None])
    basis = q[:,:,k:].copy()
    known[np.arange(n)[:,None],cols] = init.squeeze(-1)
    eye = np.eye(800)
    fir = convolve1d(eye.reshape(-1,200),np.array([1,4,6,4,1])/16,axis=1).reshape(800,800)
    D = np.diff(eye,n=2,axis=0)
    precision = .005*eye+np.diff(eye,axis=0).T@np.diff(eye,axis=0)+.5*D.T@D
    sub = lambda mat: mat[cols[:,:,None],cols[:,None,:]]
    adj = basis.transpose(0,2,1)
    prior = adj@sub(precision)@basis
    rhs = adj@(known@precision)[np.arange(n)[:,None],cols,None]
    mu = np.linalg.solve(prior,-rhs)
    metric = adj@sub(fir.T@fir)@basis
    root = np.linalg.inv(np.linalg.cholesky(metric+.00002*prior)).transpose(0,2,1)
    T = lambda x: torch.from_numpy(x.astype('f'))
    W = T(basis@root)
    P = T(root.transpose(0,2,1)@prior@root)
    known[np.arange(n)[:,None],cols] += (basis@mu).squeeze(-1)
    ref = T(known)
    ix = torch.from_numpy(cols)
    inp = T(fir[:200,:200])
    targets = [T(y) for y in side]
    ids = [torch.from_numpy(idx) for idx in indices]
    x = torch.zeros(n,root.shape[2],1,requires_grad=True)
    def mapped():
        return ref.scatter_add(1,ix,(W@x).squeeze(-1)).view(received.shape)
    for width, steps in [(.035,45),(.008,45),(.002,50),(.00045,60),(.00012,80),(0,140)]:
        optimizer = torch.optim.LBFGS([x],max_iter=steps,history_size=30,
                                      line_search_fn='strong_wolfe',tolerance_change=1e-9)
        def closure():
            optimizer.zero_grad()
            y = mapped()
            loss = (x*(P@x)).sum()
            for p,idx,t,s in zip(model((y.reshape(-1,200)@inp).view_as(y)),ids,targets,sigma):
                a = torch.from_numpy(np.maximum(width,3*s).astype("f"))
                r = (p.index_select(-1,idx)-t)/a
                loss = loss+36*torch.log1p(r.reshape(-1,4).square().mean(1)).sum()
            loss.backward()
            return loss
        optimizer.step(closure)
    return mapped().detach().numpy()
