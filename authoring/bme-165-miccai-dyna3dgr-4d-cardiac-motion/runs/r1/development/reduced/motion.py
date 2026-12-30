"""Joint material, preparation and receive-field inversion."""
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward


def fit(c, lib):
    W, R, B = c['weights'], c['spatial'], c['basis']
    obs, mix, profile = c['cine'].copy(), c['mix'], c['profile']
    T,Z,H,Y = obs.shape
    N,M = W.shape
    pitch, sigma = c['spacing'], float(c['noise'])
    t, tag = c['time'], c['tag']
    decay = np.exp(-np.diff(t)[:,None] / c['t1'])
    eye = np.eye(3)
    # Orthonormal coordinates on the trace-free diagonal tensors.
    plane = np.array([[2.,-1.,-1.],[0.,1.,-1.]])/np.sqrt([[6.],[2.]])
    rec = np.empty((T,N,16))
    prep = np.empty_like(obs)
    g = np.empty((T,N,13))
    nodes = c['nodes']
    dist = np.sum((nodes[:,None]-nodes[None])**2,2)
    space = np.linalg.inv(np.exp(-dist/350)+.06*np.eye(M))
    D = np.diff(np.eye(T),axis=0)/np.diff(t)[:,None]*.14
    D = np.diff(D,axis=0)
    temporal = D.T@D
    # Local wall coordinates separate shortening, thickening and twist.
    axis = B[:,:,2].mean(0)
    axis /= np.linalg.norm(axis)
    loc = nodes-nodes.mean(0)
    height = loc@axis
    er = loc-height[:,None]*axis
    er /= np.linalg.norm(er,axis=1)[:,None]
    frame = np.stack([er,np.cross(axis,er),np.tile(axis,(M,1))],axis=1)
    h = height/max(np.ptp(height)*.5,1.)
    trend = np.stack([np.ones(M), h, h*h],axis=1)
    smooth_kernel = np.exp(-dist/650)+.035*np.eye(M)
    mat = np.linalg.inv(smooth_kernel + 20*trend@trend.T)
    tensile = np.linalg.inv(smooth_kernel + 10 + 2*er@er.T)
    modes = np.zeros((2,T,2))
    mode_scale = np.array([[.005,.055],[.016,.18]])
    # Parameter scales reflect observed support of common and regional modes.
    bulk_scale = .042
    ready = False
    proj = np.eye(M)-np.ones((M,M))/M
    # Approximate whitening in the response metric, including strain.
    gram = W.T@W+14*np.einsum('nmi,nki->mk',R,R)
    eig, vec = np.linalg.eigh(gram)
    L = (vec*(eig+.08)**(-.42))@vec.T
    units = np.array([.55,.55,.55,.11,.11])
    gain_basis = c['sensitivity'][None,:,None,None]
    mag = np.ones((T,N))
    pred = np.empty_like(obs)

    def unpack(x):
        z = np.zeros((T,M,5))
        if not ready:
            z[1:] = (L@x[N+T:].reshape(T-1,M,5))*units
        else:
            fields, bulk, dt = split(x[N+T:])
            patterns = (L@fields)*units
            patterns[:,:,:3] = proj@patterns[:,:,:3]
            for k,sl in enumerate([slice(0,3),slice(3,5)]):
                clock = modes[k,1:]+dt[k]*mode_scale[k]
                z[1:,:,sl] = np.einsum("tk,kmj->tmj",clock,patterns[:,:,sl])
            z[1:,:,:3] += bulk_scale*bulk[:,None]
        a = c['peak']+.08*x[:N]
        b = .009*x[N:N+T]
        return z,a,b

    def split(v):
        bulk_end = 10*M+3*(T-1)
        return (v[:10*M].reshape(2,M,5),v[10*M:bulk_end].reshape(T-1,3),
                v[bulk_end:].reshape(2,T-1,2))

    def reduce(x):
        z = unpack(x)[0]
        fields = np.zeros((2,M,5))
        nonlocal ready
        ready = True
        for k,u in enumerate([proj@z[:,:,:3],z[:,:,3:]]):
            U,sv,_ = np.linalg.svd(u.reshape(T,-1),full_matrices=False)
            # Allow a secondary coherent mode for delayed territories.
            f = U[:,0]
            curve = CubicSpline(np.r_[t,1.],np.r_[f,0.])
            lag = curve(np.maximum(t-.04,0.))
            lag -= f*(lag@f)
            lag /= max(np.linalg.norm(lag),1e-8)
            modes[k] = np.column_stack((f,lag))
            sl = slice(0,3) if k==0 else slice(3,5)
            fields[:,:,sl] = np.einsum('tk,tmj->kmj',modes[k],u)
        return np.r_[x[:N+T], (np.linalg.inv(L)@(fields/units)).ravel(),
                     (z[1:,:,:3].mean(1)/bulk_scale).ravel(), np.zeros(4*(T-1))]

    def correct_ghosts():
        for j,k in np.ndindex(T,Z):
            v = c['valid'][j,k]
            target = c['cine'][j,k]
            signal = pred[j,k]
            r = (target-signal)*v
            obs[j,k] = target
            best = 7*sigma
            clipped = np.clip(r,-9*sigma,9*sigma)
            if np.linalg.norm(signal*v)<best:
                continue
            for axis,shift in np.ndindex(2,9):
                ghost = np.roll(signal,shift+6,axis=axis)
                norm = np.linalg.norm(ghost*v)+1e-10
                score = np.sum(ghost*clipped)/norm
                if score>best:
                    best = score
                    alpha = score/norm
                    for _ in range(3):
                        alpha += np.sum(ghost*np.clip(r-alpha*ghost*v,-3*sigma,3*sigma))/norm**2
                    obs[j,k] = target-np.clip(alpha,0,.35)*ghost

    def objective(x,delta,smooth):
        z,a,b = unpack(x)
        d = z[:,:,:3]
        G = eye + np.einsum('tmi,nmj->tnij',d,R)
        invT = np.linalg.inv(G).swapaxes(-1,-2)
        J = np.linalg.det(G)
        width = c['width']*np.exp((W@z[:,:,3:])@plane)
        A = (G@B)*width[:,:,None,:]
        Q = (invT@B)/width[:,:,None,:]
        P = Q@Q.swapaxes(-1,-2)
        rec[:,:,:3] = c['center']+W@d
        phase = np.einsum('tni,ti->tn',rec[:-1,:,:3],tag[:,:3])+tag[:,3,None]
        keep = 1-tag[:,4,None]*(1+np.cos(phase))
        for j in range(T-1):
            mag[j+1] = 1-decay[j]*(1-keep[j]*mag[j])
        rec[:,:,3] = mag*a/J
        rec[:,:,4:13] = P.reshape(T,N,9)
        rec[:,:,13:] = 3.75*np.sqrt((A*A).sum(-1))
        for j in range(T):
            prep[j] = render(lib,(Z,H,Y),pitch,rec[j])
        gain = np.exp(b[:,None,None,None]*gain_basis)
        slabs = np.einsum('kzi,kihw->kzhw',profile,prep)
        pred[:] = gain*np.einsum('ztk,kzhw->tzhw',mix,slabs)
        residual = (pred-obs)*c['valid']
        den = np.sqrt(1+(residual/delta)**2)
        loss = delta**2*(den-1).sum()
        v = residual/den
        if ready:
            # A bounded influence function rejects impulses in the final fit.
            ratio = (residual/(5*sigma))**2
            loss = .5*(5*sigma)**2*np.sum(ratio/(1+ratio))
            v = residual/(1+ratio)**2
        gb = np.einsum('tzhw,tzhw,z->t',v,pred,c['sensitivity'])
        u = np.einsum('ztk,tzhw->kzhw',mix,v*gain)
        cot = np.einsum('kzi,kzhw->kihw',profile,u,order='C')
        for j in range(T):
            g[j] = backward(lib,pitch,rec[j],cot[j])
        # Pull back both precision and conserved spin density.
        pgrad = g[:,:,4:].reshape(T,N,3,3)
        sym = pgrad+pgrad.swapaxes(-1,-2)
        gG = -(P@sym)@invT - (g[:,:,3]*rec[:,:,3])[:,:,None,None]*invT
        gw = -np.sum(Q*(sym@Q),axis=-2)
        ga = (g[:,:,3]*mag/J).sum(0)
        gm = g[:,:,3]*a/J
        for j in reversed(range(T-1)):
            carry = gm[j+1]*decay[j]
            gp = carry*mag[j]*tag[j,4]*np.sin(phase[j])
            g[j,:,:3] += gp[:,None]*tag[j,:3]
            gm[j] += carry*keep[j]
        gd = W.T@g[:,:,:3] + np.einsum('tnij,nmj->tmi',gG,R)
        gz = np.concatenate((gd,W.T@(gw@plane.T)),axis=2)

        reg = sigma**2*smooth
        rg = (space@z)*np.array([.65,.25,.25,130.,260.])
        rg += np.einsum('ij,jmk->imk',temporal,z)*np.array([.7,.4,.4,150.,240.])
        if ready:
            relative = proj@d
            local = np.einsum('mij,tmj->tmi',frame,relative)
            # Quadratic form on the wall, with extra shrinkage outside
            # the data-supported subspace and a free respiratory offset.
            penalty = (mat@local)*np.array([.55,2.,1.])
            rg[:,:,:3] += proj@np.einsum('mij,tmi->tmj',frame,penalty)
            rg[:,:,3:] += (tensile@z[:,:,3:])*[350.,1200.]
        ra = sigma**2*(a-c['peak'])/(.12*c['peak'])**2
        rb = sigma**2*b/.12**2
        loss += .5*(reg*(rg*z).sum()+ra@(a-c['peak'])+rb@b)
        v = (gz+reg*rg)[1:]
        if ready:
            fields, bulk, dt = split(x[N+T:])
            patterns = (L@fields)*units
            patterns[:,:,:3] = proj@patterns[:,:,:3]
            gf = np.empty_like(fields)
            gt = np.empty_like(dt)
            for k,sl in enumerate([slice(0,3),slice(3,5)]):
                clock = modes[k,1:]+dt[k]*mode_scale[k]
                gf[:,:,sl] = np.einsum('tk,tmj->kmj',clock,v[:,:,sl])
                gt[k] = np.einsum('tmj,kmj->tk',v[:,:,sl],patterns[:,:,sl])*mode_scale[k]
            gf[:,:,:3] = proj@gf[:,:,:3]
            extra = sigma**2*dt*(mode_scale/np.array([[.012,.045],[.023,.07]]))[:,None,:]**2
            loss += .5*np.sum(dt*extra)
            # Spatially regularize the delayed component more strongly.
            rp = sigma**2*(space@patterns[1])*[7.,6.,6.,2000.,4300.]
            loss += .5*np.sum(rp*patterns[1])
            rp[:,:3] = proj@rp[:,:3]
            gf[1] += rp
            tail = np.r_[((L.T@gf)*units).ravel(), (bulk_scale*v[:,:,:3].sum(1)).ravel(),
                         (gt+extra).ravel()]
        else:
            tail = ((L.T@v)*units).ravel()
        return loss,np.r_[.08*(ga+ra),.009*(gb+rb),tail]

    x = np.zeros(N+T+(T-1)*M*5)
    bounds = list(zip((.04-c['peak'])/.08,(1.-c['peak'])/.08))
    bounds += [(-24.,24.)]*T+[(None,None)]*((T-1)*M*5)
    stages = [(.09,12,43),(2*sigma,2.,58),(1.7*sigma,1.,95),(1.7*sigma,1.,78)]
    for stage,(delta,smooth,iters) in enumerate(stages):
        x,val,info = fmin_l_bfgs_b(objective,x,args=(delta,smooth),bounds=bounds,
                              m=12,maxiter=iters,factr=20,pgtol=1e-7)
        print(val,info["nit"],info["task"],np.linalg.norm(info["grad"]),flush=True)
        if 0 < stage < len(stages)-1:
            if not ready:
                x = reduce(x)
                bounds = bounds[:len(x)]
            correct_ghosts()
    z,a,_ = unpack(x)
    return z[:,:,:3].copy(),np.exp(z[:,:,3:]@plane),a
