import numpy as np
def recover(scalp, fields, subject):
    # Robust broadband linearly constrained minimum variance beamformer.
    out = np.empty((len(subject),2,2,2,128))
    for i, A in enumerate(fields):
        ix = subject==i
        spec = np.fft.rfft(scalp[ix].reshape(-1,10,128))
        high = spec[...,28:64]/8
        cov = (high@high.conj().transpose(0,2,1)).real/72
        tr = np.trace(cov,axis1=1,axis2=2)
        pool = (cov*np.minimum(1,np.median(tr)/tr)[:,None,None]).mean(0)
        floor = np.median(np.linalg.eigvalsh(cov),axis=1)
        # Adapt to transient contamination from each epoch.
        noise = .22*pool + .78*cov + .24*floor[:,None,None]*np.eye(10)
        for b,(start,end) in enumerate([(8,14),(16,27)]):
            a = A[:,:4 if b==0 else 2]
            # Iterative robust regression downweights narrow-band electrode faults.
            Y = spec[...,start:end]
            work = noise.copy()
            for step in range(3):
                inv = np.linalg.inv(work)
                B = a.T@inv
                beam = np.linalg.solve(B@a,B)
                residual = inv@(Y-a@(beam@Y))
                denom = (inv-inv@a@beam).diagonal(axis1=1,axis2=2)
                energy = np.mean(abs(residual)**2,axis=2)/128/denom
                infl = np.maximum(0, energy-2.6)/denom
                work += infl[:,:,None]*np.eye(10)
            B = a.T@np.linalg.inv(work)
            W = np.linalg.solve(B@a,B)[:,:2]
            z = np.zeros((len(spec),2,65),complex)
            est = W@spec[...,start:end]
            # Wiener attenuation estimated from projected noise and band energy.
            nv = (W@work@W.transpose(0,2,1)).diagonal(axis1=1,axis2=2)*128
            power = np.mean(abs(est)**2,axis=2)
            typical = np.median(power,axis=0)
            shrink = np.clip(1-.60*nv/(.30*power+.70*typical),.72,1)
            z[...,start:end] = est*shrink[...,None]
            out[ix,:,b] = np.fft.irfft(z).reshape(-1,2,2,128)
    return out


def confidence(train, labels, source):
    from runner import features
    ft,fs = features(train),features(source)
    # Shrinkage discriminant with contralateral motor prior.
    prior = np.array([-1.,0,1.,-.72,0,.72])
    means = np.array([ft[labels==j].mean(0) for j in range(2)])
    z = ft-means[labels]
    diff = .7*prior+.3*(means[1]-means[0])
    w = np.linalg.solve(z.T@z/len(z)+.65*np.eye(6),diff)
    logits = (fs-.25*means.mean(0))@w
    return 1/(1+np.exp(-1.5*logits))
