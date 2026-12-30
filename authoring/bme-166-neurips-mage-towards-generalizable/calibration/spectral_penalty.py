"""Joint robust inversion with spectral kriging and a staged quasi-Newton fit."""
import torch
import numpy as np


def recover(model, received, indices, side, sigma):
    inp = torch.from_numpy(received)
    known = torch.isfinite(inp)
    blank = torch.nan_to_num(inp)
    # Conditional Gaussian interpolation on a smooth stationary spectrum.
    row = blank.view(-1,200)
    u = torch.eye(200)
    from scipy.ndimage import convolve1d
    fir = torch.from_numpy(convolve1d(u.numpy(),np.array([1,4,6,4,1])/16,axis=-1))
    q = u.clone()
    for order,lam in ((1,3.),(2,12.),(4,6.)):
        d = torch.diff(u,n=order,dim=0)
        q += lam*(d.T@d)
    # Stop band regularizer and approximate inverse Hessian factor.
    d = torch.diff(u.double(),n=28,dim=0)/2**28
    q += (60000*d.T@d).float()
    a,b = (~known).view(-1,200).nonzero(as_tuple=True)
    cols = b.view(len(row),-1)
    precision = q[cols[:,:,None],cols[:,None,:]]
    rhs = (row@q).gather(1,cols)
    mu = torch.linalg.solve(precision,-rhs[:,:,None]).squeeze(-1)
    start = row.scatter(1,cols,mu)
    # Spatial ridge across electrodes from observed intersections.
    valid = known.float()
    cov = (blank@blank.mT)/(valid@valid.mT).clamp_min(1)
    eig,v = torch.linalg.eigh(cov)
    inv = (v/eig.clamp_min(.08).unsqueeze(1))@v.mT
    pred = start.view_as(inp)
    pred = pred-(inv@pred)/inv.diagonal(dim1=1,dim2=2).unsqueeze(-1)
    init = torch.lerp(mu,pred.reshape_as(row).gather(1,cols),.3)
    factor = (fir.T@fir)[cols[:,:,None],cols[:,None,:]]
    estimate = init

    targets = [torch.from_numpy(y) for y in side]
    ids = [torch.from_numpy(idx) for idx in indices]
    for scale, penalty, steps in [(150.,250.,50),(25.,20.,65),(5.,1.,90),(3.,1.,120)]:
        hess = precision*penalty + factor*min(200000.,0.03/(min(sigma)*scale)**2)
        factor_inv = torch.linalg.inv(torch.linalg.cholesky(hess)).transpose(1,2)
        def mapped():
            return estimate + (factor_inv@x[:,:,None]).squeeze(2)
        x = torch.zeros_like(estimate,requires_grad=True)
        optimizer = torch.optim.LBFGS([x],lr=1.,max_iter=steps,history_size=20,
                                      line_search_fn='strong_wolfe',tolerance_change=1e-9)
        def closure():
            optimizer.zero_grad()
            y = row.scatter(1,cols,mapped()).view_as(inp)
            diff = mapped()-mu
            loss = penalty*(diff*(precision@diff.unsqueeze(2)).squeeze(2)).sum()
            freq = torch.fft.rfft(y,norm="ortho")
            outside = freq[...,:2].abs().square().sum()+freq[...,301:].abs().square().sum()
            loss = loss+2*min(120000.,1e6/scale)*outside
            for p,idx,t,s in zip(model((y.reshape(-1,200)@fir).view_as(y)),ids,targets,sigma):
                r = (p.index_select(-1,idx)-t)/(scale*float(s))
                loss = loss+4*scale**2*torch.log1p(r.reshape(-1,4).square().mean(1)).sum()
            loss.backward()
            return loss
        optimizer.step(closure)
        estimate = mapped().detach()
    return row.scatter(1,cols,estimate).view_as(inp).numpy()
