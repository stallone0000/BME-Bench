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


def transient_mask(data,noise):
    # Reject short high-amplitude events with localized high-frequency energy.
    n=data.shape[1]
    x=np.arange(n)
    diff=x[:,None]-x
    shapes=np.vstack([np.exp(-.5*(diff/w)**2) for w in (.7,1.4,2.2)])
    hi=shapes-smooth(shapes)
    hi/=np.linalg.norm(hi,axis=1,keepdims=True)
    scores=np.abs(data@hi.T)
    loc=scores.argmax(1)
    strength=scores.max(1)
    return ((strength[:,None]>4.8*noise)&
            (np.abs(x-loc[:,None]%n)<=np.array([2,4,6])[loc//n,None]))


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
                       for s in [10,13,16,19,23]])
    patches/=np.linalg.norm(patches,axis=0)
    dictionary=W@gain@patches
    pred=np.zeros_like(data)
    # Detect transients through temporal innovation, retaining smooth high-gain peaks.
    valid=~transient_mask(data,noise)
    base=smooth(np.where(valid,.4*data,data))
    for _ in range(4):
        base=smooth(np.where(valid,data,base))
    for it in range(3):
        resid=data-pred
        resid-=np.median(resid,axis=0)
        limit=[10.,4.,3.3][it]*noise+np.abs(pred)*.35
        cleaned=base if it==0 else smooth(pred+np.where((np.abs(resid)<limit)&(valid | (np.abs(resid)<2.6*noise+.28*np.abs(pred))),resid,0))
        target=W@cleaned
        idx=pursuit(dictionary,dct(target,norm="ortho")[:,:15],4)
        F=patches[:,idx]
        B=W@gain@F
        coeff=np.linalg.solve(B.T@B+.03*np.eye(4),B.T@target)
        pred=gain@F@coeff
    # Fit local propagation delays jointly, eliminating nuisance amplitudes.
    gradients=np.column_stack([A.T@((A@p)[:,None]*(xyz[xyz_idx]-xyz))
                               for p,xyz_idx in zip(F.T,idx%len(xyz))])
    wg=W@gain
    L=wg@gradients
    left=np.linalg.solve(B.T@B+.045*np.eye(4),B.T)
    spatial=L-B@(left@L)
    deriv=np.repeat(np.gradient(coeff,axis=1),3,axis=0)
    residual=target-B@coeff
    mat=(spatial.T@spatial)*(deriv@deriv.T)
    rhs=np.sum((spatial.T@residual)*deriv,axis=1)
    delays=np.linalg.solve(mat+110*np.eye(12),rhs).reshape(-1,3)
    delays/=np.maximum(1.,np.linalg.norm(delays,axis=1,keepdims=True)/.31)
    first=np.column_stack([gradients[:,3*i:3*i+3]@v for i,v in enumerate(delays)])
    coeff=left@(target-wg@first@deriv[::3])
    # Shrink directions supported only by weak, incoherent residuals.
    rms=np.sqrt(np.mean(coeff**2,axis=1))
    energy=rms*np.linalg.norm(B,axis=0)
    strength=rms*np.clip(energy/2.1,.13,1)
    prior=np.column_stack([F*strength,first*(strength*.24),gradients*np.repeat(strength/48,3)])
    # Update scalp traces from the delay fit.
    forecast=gain@(F@coeff+first@np.gradient(coeff,axis=1))
    cleaned=.7*cleaned+.3*forecast
    return cleaned,W,prior*scale[:,None]
