import numpy as np
from scipy.linalg import block_diag
from scipy.fft import dct,idct


def clean_data(y):
    c,t=y.shape
    t//=2
    P=np.eye(c)-1/c
    cov=np.cov(y[:,:t])
    noise=np.sqrt(np.median(cov.diagonal()))
    D,U=np.linalg.eigh(.48*cov+.52*np.eye(c)*noise**2)
    W=(U/np.sqrt(D))@U.T@P
    data=y[:,t:]
    data=data-np.median(data,axis=0)
    return data,W,noise


def smooth(y):
    freq=np.arange(y.shape[1])
    return idct(dct(y,norm='ortho')/(1+(freq/13.0)**10),norm='ortho')


def pursuit(dictionary,data,count):
    # Rank by explained multiframe energy, then exchange supports conditionally.
    atoms=dictionary/np.maximum(1.e-9,np.linalg.norm(dictionary,axis=0))
    indices=[]
    for iteration in range(count*3):
        if len(indices)==count:
            indices.pop(0)
        if indices:
            q=np.linalg.qr(atoms[:,indices])[0]
            residual=data-q@(q.T@data)
            projection=q.T@atoms
            den=np.maximum(.18,1-(projection**2).sum(0))
        else:
            residual=data
            den=1
        scores=((atoms.T@residual)**2).sum(1)/den
        indices.append(scores.argmax())
    return np.array(indices)


def prepare_sim_data(eeg_data,leadfield,xyz,evals,emodes):
    A=block_diag(*emodes)
    lam=evals.copy()
    lam[:,0]=lam[:,1]
    scale=np.sqrt(-1/np.log(lam.ravel()))
    gain=leadfield@A
    data,W,noise=clean_data(eeg_data)
    patches=np.hstack([np.exp(-.5*s*s*evals.ravel()[:,None])*A.T
                       for s in [11,15,19,24]])
    patches/=np.linalg.norm(patches,axis=0)
    dictionary=W@gain@patches
    pred=np.zeros_like(data)
    # Detect transients through temporal innovation, retaining smooth high-gain peaks.
    innov=data-smooth(data)
    valid=np.abs(innov)<3.2*noise
    base=smooth(data)
    for _ in range(3):
        base=smooth(np.where(valid,data,base))
    for it in range(3):
        resid=data-pred
        resid-=np.median(resid,axis=0)
        limit=[10.,4.,3.3][it]*noise+np.abs(pred)*.35
        cleaned=base if it==0 else smooth(pred+np.where(np.abs(resid)<limit,resid,0))
        target=W@cleaned
        idx=pursuit(dictionary,dct(target,norm="ortho")[:,:15],4)
        F=patches[:,idx]
        B=W@gain@F
        coeff=np.linalg.solve(B.T@B+.03*np.eye(4),B.T@target)
        pred=gain@F@coeff
    # Local first moments encode in-patch latency gradients.
    strengths=np.linalg.norm(coeff,axis=1)/np.sqrt(target.shape[1])
    energy=strengths*np.linalg.norm(B,axis=0)
    strengths*=np.clip(energy/2,.23,1)
    extra=[]
    for p,center,s in zip(F.T,idx%len(xyz),strengths):
        delta=xyz-xyz[center]
        extra.append((A.T@((A@p)[:,None]*delta))*(s/15))
    prior=np.column_stack([F*strengths,*extra])
    return cleaned,W,prior*scale[:,None]
