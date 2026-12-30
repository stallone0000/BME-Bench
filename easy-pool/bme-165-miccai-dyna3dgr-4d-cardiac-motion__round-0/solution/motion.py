"""Patient-specific joint fit of contrast, trajectories and principal stretches."""
import numpy as np
from scipy.optimize import fmin_l_bfgs_b
from native import render, backward

def fit(c, lib):
    W = c["weights"]
    obs, mix, pitch = c['cine'].copy(), c['mix'], c['spacing']
    T, Z, H, Y = obs.shape
    N, M = W.shape
    if T == 2:
        return np.zeros((T,M,3)), np.ones((T,M,3)), c['peak']
    sigma = float(c['noise'])
    base = c['basis'] * c['width'][:,None,:]
    dual = c['basis'] / c['width'][:,None,:]
    cov = (base**2).transpose(0,2,1)
    pp = (dual[:,: ,None,:]*dual[:,None,:,:]).reshape(N,9,3)
    rec = np.empty((T,N,16))
    clean = np.empty_like(obs)
    g = np.empty((T,N,13))
    nodes = c['nodes']
    t = c['time']
    # Penalize departures from locally smooth fields.
    diff = nodes[:,None]-nodes[None]
    dist = (diff*diff).sum(2)
    K = np.exp(-dist/350)
    space = np.linalg.inv(K+.045*np.eye(M))
    # Second differences on a nonuniform time axis, including the ED anchor.
    D = np.diff(np.eye(T),axis=0)/np.diff(t)[:,None]*.14
    D = np.diff(D,axis=0)
    temporal = D.T@D
    units = np.array([1,1,1,.18,.18,.18])
    scale_peak = .08

    def unpack(x):
        z = np.zeros((T,M,6))
        z[1:] = x[N:].reshape(T-1,M,6)
        a = c['peak']+scale_peak*x[:N]
        return z,a

    # Residual variation around the learned systolic mode. Keep free bulk
    # translation so respiration does not pollute cardiac phase estimation.
    prior = np.zeros((T,T))
    projection = np.eye(M)-np.ones((M,M))/M

    def update_phase(z):
        centered = z.copy()
        centered[:,:,:3] = projection@z[:,:,:3]
        U,sv,_ = np.linalg.svd(centered.reshape(T,-1),full_matrices=False)
        # Keep the leading mode, shrink less along a credible phase lag.
        confidence = np.clip((sv[1]-1.1)/3,0,.98)
        prior[:] = np.eye(T)-np.outer(U[:,0],U[:,0])-confidence*np.outer(U[:,1],U[:,1])

    def correct_ghosts():
        pred = np.einsum('ztk,kzhw->tzhw',mix,clean)
        for j in range(T):
            for k in range(Z):
                v = c['valid'][j,k]
                target = c['cine'][j,k]
                r = (target-pred[j,k])*v
                best = 6*sigma
                for axis in range(2):
                    for shift in range(4,15):
                        ghost = np.roll(pred[j,k],shift,axis=axis)
                        norm = np.linalg.norm(ghost*v)+1e-10
                        score = np.sum(ghost*np.clip(r,-7*sigma,7*sigma))/norm
                        if score>best:
                            best = score
                            obs[j,k] = target-np.clip(score/norm,0,.35)*ghost

    def objective(x,delta,smooth):
        z,a = unpack(x)
        local = W@(z*units)
        stretch = 1+local[:,:,3:]
        rec[:,:,:3] = c['center']+local[:,:,:3]
        rec[:,:,3] = a
        rec[:,:,4:13] = np.einsum('nij,tnj->tni',pp,stretch**-2)
        rec[:,:,13:] = 3.75*np.sqrt(np.einsum('nji,tnj->tni',cov,stretch**2))
        for j in range(T):
            clean[j] = render(lib,(Z,H,Y),pitch,rec[j])
        residual = np.einsum('ztk,kzhw->tzhw',mix,clean)-obs
        residual *= c['valid']
        den = np.sqrt(1+(residual/delta)**2)
        loss = delta**2 * (den-1).sum()
        cot = np.einsum('ztk,tzhw->kzhw',mix,residual/den,order='C')
        for j in range(T):
            g[j] = backward(lib,pitch,rec[j],cot[j])
        gs = -2*np.einsum('tni,nij->tnj',g[:,:,4:],pp)/stretch**3
        gz = W.T@np.concatenate([g[:,:,:3],gs],axis=2)*units
        ga = g[:,:,3].sum(0)*scale_peak
        # Quadratic penalties in standardized parameter units.
        reg = smooth*sigma**2
        rg = (space@z)*np.array([.8,.35,.35,3.,4.,5.])
        rg += np.einsum('ij,jmk->imk',temporal,z)*np.array([1.,.6,.6,6.,8.,8.])
        shape_res = np.einsum('ij,jmk->imk',prior,z)
        shape_res[:,:,:3] = projection@shape_res[:,:,:3]
        rg += shape_res*np.array([150.,75.,75.,300.,300.,300.])
        ra = (scale_peak/(.12*c['peak']))**2*x[:N]
        loss += .5*(reg*(rg*z).sum()+sigma**2*(ra@x[:N]))
        return loss,np.r_[ga+sigma**2*ra,(gz+reg*rg)[1:].ravel()]

    x = np.zeros(N+(T-1)*M*6)
    bounds = list(zip(-.4*c['peak']/scale_peak,.4*c['peak']/scale_peak))
    bounds += ([(-12.,12.)]*3+[(-2.,3.)]*3)*((T-1)*M)
    stages = [(.15,12,42),(1.6*sigma,2.,65),(1.65*sigma,1.,65),(1.65*sigma,1.,50)]
    for stage,(delta,smooth,iters) in enumerate(stages):
        x,_,_ = fmin_l_bfgs_b(objective,x,args=(delta,smooth),bounds=bounds,
                              m=12,maxiter=iters,factr=20,pgtol=1e-7)
        if 0 < stage < len(stages)-1:
            update_phase(unpack(x)[0])
            correct_ghosts()
    z,a = unpack(x)
    return z[:,:,:3].copy(),1+z[:,:,3:]*units[3:],a
