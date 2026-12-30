"""Patient-specific parameter fitting entry point."""
import numpy as np
from engine import MODS, optParams, simulate

def evaluateModel(case, z):
    params = optParams(case['base'], z)
    return simulate(params, case['init'])[1]

GROUPS=(slice(0,6),slice(6,8),slice(8,12))
ROW=np.arange(12)[:,None]
PHASE=np.linspace(-1,1,24)
G=np.repeat(np.eye(3),[6,2,4],axis=0)
CLOCK=np.concatenate([G[:,None,:]*np.ones((24,1)),G[:,None,:]*PHASE[:,None]],axis=2)
WINDOWS=np.array([(np.arange(24)>=j)&(np.arange(24)<j+n)
                  for n in range(6,11) for j in range(1,24-n)],float)

def register(times,curve,values):
    # Broad initial alignment tolerates low-frequency drift.
    cost=[]
    grid=np.linspace(-2.4,2.4,25)
    for delay in grid:
        q=times+delay
        j=q.astype(int)
        a=curve[j,ROW]
        res=a+(q-j)*(curve[j+1,ROW]-a)-values
        res-=np.nanmedian(res,axis=1)[:,None]
        cost.append([np.nansum(np.hypot(res[g],3)) for g in GROUPS])
    return grid[np.argmin(cost,0)]

def design(case,theta,curve,tangent):
    q=case['time']-1+CLOCK@theta[11:17]
    j=q.astype(int)
    a=curve[j,ROW]
    slope=curve[j+1,ROW]-a
    u=q-j
    raw=a+u*slope
    jac=tangent[j,ROW]*(1-u[:,:,None])+tangent[j+1,ROW]*u[:,:,None]
    return raw,np.concatenate([jac,CLOCK*slope[:,:,None]],2)

def choose_windows(res,mask,modes):
    # Marginalize smooth baseline variations in every proposed interval.
    # Identify the two most influential impulsive errors for each candidate.
    labels=np.zeros((12,24))
    for sl in (slice(i,i+2) for i in range(0,12,2)):
        M=modes[sl]
        W=mask[sl]
        B=np.empty((len(WINDOWS),len(M),24,4))
        B[:,:,:,:3]=M
        B[:,:,:,3]=WINDOWS[:,None,:]
        Bt=(B*W[:,:,None]).swapaxes(-1,-2)
        inv=np.linalg.inv(Bt@B+np.diag([1,1,1,.01]))
        beta=(inv@(Bt@res[sl,:,None]))
        e=(res[sl]-(B@beta)[...,0])*W
        leverage=((B@inv)*B).sum(-1)
        # Two impulse deletions with their joint leverage correction.
        bad=np.argpartition(e**2/np.maximum(1-leverage,.08),-2,axis=-1)[:,:,-2:]
        J=np.take_along_axis(B,bad[:,:,:,None],axis=2)
        r=np.take_along_axis(e,bad,axis=2)
        S=np.eye(2)-J@inv@J.swapaxes(-1,-2)
        reduction=(r*np.linalg.solve(S,r[...,None])[...,0]).sum(-1)
        loss=(e**2).sum(-1)+(beta[...,0]**2 @ [1,1,1,.01])-reduction
        labels[sl]=WINDOWS[np.argmin(loss.sum(1))]
    return labels

def update(theta, diff, jac, mask, modes, window, scale, trim, motion):
    # Jointly eliminate the per-channel calibration terms by a Schur complement.
    B=modes if window is None else np.concatenate([modes,window[:,:,None]],axis=-1)
    # The motion coordinate couples all simultaneous modalities.
    B=np.concatenate([B,motion[:,None,None]*np.eye(24)],axis=2)
    Bt=B.transpose(0,2,1)
    d=B.shape[2]-24
    prior=np.diag([1.,1.,1.,.01][:d])
    weights=mask.astype(float)
    precision=np.array([30.]*11+[.4]*3+[5.]*3)
    features=np.concatenate([jac,diff[:,:,None]],axis=2)
    for it in range(6):
        wt=weights[:,:,None]
        T=Bt*weights[:,None,:]
        # Local drift blocks and the global motion block form an arrowhead.
        A=T@B
        F=T@features
        inv=np.linalg.inv(A[:,:d,:d]+prior)
        D=inv@A[:,:d,d:]
        H=inv@F[:,:d]
        cross=A[:,d:,:d]
        global_matrix=np.eye(24)+(A[:,d:,d:]-cross@D).sum(0)
        rhs=(F[:,d:]-cross@H).sum(0)
        C=np.linalg.solve(global_matrix,rhs)
        R=features-B[:,:,:d]@(H-D@C)-B[:,:,d:]@C
        Y=wt*R
        A=features.reshape(-1,18).T@Y.reshape(-1,18)
        step=np.linalg.solve(A[:17,:17]+np.diag(precision),A[:17,17]-precision*theta)
        attempt=np.clip(theta+step, -BOUNDS,BOUNDS)
        dz=attempt-theta
        resid=R@np.r_[-dz,1.]
        weights=mask/np.hypot(1.,resid/scale)
        if trim and it>=2:
            # Two large impulses per channel. Avoid eliminating clean samples.
            k=np.argpartition(abs(resid)*mask,-2,axis=1)[:,-2:]
            weights[ROW,k]*=(abs(resid[ROW,k])<4.0)
    return attempt,C@np.r_[-dz,1.]

BOUNDS=np.r_[[.30]*11,[2.4]*3,[.6]*3]

def fit(case):
    scale=case['sigma']
    data=case['value']/scale[:,None]
    mask=np.isfinite(data)
    theta=np.zeros(17)
    window=None
    motion=case["motion"]
    latent=np.zeros(24)
    for it in range(10):
        z=theta[:11]
        curve=evaluateModel(case,z)[:,:12]/scale
        if it==0:
            theta[11:14]=register(case['time']-1,curve,data)
        # One-sided local response on the same valve branch where possible.
        tangent=np.empty((96,12,11))
        for k in range(11):
            h=1.e-5 if z[k]<=0 else -1.e-5
            trial=z.copy()
            trial[k]+=h
            tangent[:,:,k]=(evaluateModel(case,trial)[:,:12]/scale-curve)/h
        raw,jac=design(case,theta,curve,tangent)
        diff=np.where(mask,data-raw,0.)
        if it in (2,4,6,8):
            window=choose_windows(np.where(mask,diff-motion[:,None]*latent,0),mask,case['modes'])
        new,latent=update(theta,diff,jac,mask,case['modes'],window,
                   (5.,3.,2.,1.5,1.5,2.,3.,4.,6.,8.)[it],it>=4,motion)
        if it>=6 and np.max(abs(new-theta))<.0004:
            theta=new
            break
        theta=new
    return theta[:11]
