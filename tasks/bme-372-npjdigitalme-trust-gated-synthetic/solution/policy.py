import numpy as np
def recover(scalp, fields, subject):
    n = len(subject)
    result = np.empty((n,2,2,2,128))
    freq = np.arange(65)
    for group, lead in enumerate(fields):
        select = subject == group
        x = scalp[select].reshape(-1,10,128)
        spec = np.fft.rfft(x)
        noise = spec[..., (freq>=28) | (freq==15)] / 8
        cov = (noise@noise.conj().transpose(0,2,1)).real/noise.shape[-1]/2
        # Estimate persistent artifact fields after rejecting channel faults.
        eye = np.eye(10)
        good = np.ones(len(x),bool)
        for iteration in range(4):
            pool = cov[good]
            if iteration == 0:
                pool = pool/np.trace(pool,axis1=1,axis2=2)[:,None,None]
            C = pool.mean(0)
            w,V = np.linalg.eigh(C)
            m = V[:,-2:]
            P = eye-m@m.T
            residual = (P@cov@P).diagonal(axis1=1,axis2=2)
            ratio = residual/np.median(residual,axis=0)
            good = ratio.max(-1)<2.35
            if good.sum()<7:
                good = ratio.max(-1)<=np.sort(ratio.max(-1))[min(7,len(x)-1)]
        # Separate stationary scalp floor from local transient variance.
        floor = np.median(residual,axis=0)/np.diag(P)
        j = np.argmax(ratio,axis=1)
        a = np.arange(len(x))
        extra = np.maximum(0,residual[a,j]-np.median(residual,axis=0)[j]) / np.diag(P)[j]**2
        C = m@np.diag(w[-2:])@m.T + np.diag(floor)
        C = np.tile(C,(len(x),1,1))
        C[a,j,j] += np.where(ratio[a,j]>1.9,extra*9,0)
        for b,(lo,hi) in enumerate([(8,14),(16,27)]):
            Y = spec[...,lo:hi]
            var = np.array([9,9,22,1]) if not b else np.array([2.5,2.5,0,.14])
            mix = C+lead@np.diag(var)@lead.T
            # Test for a focal source even when ringing is confined to a motor band.
            precision = np.linalg.inv(mix)
            norm = precision.diagonal(axis1=1,axis2=2)
            dev = (precision@Y)/np.sqrt(128*norm[...,None])
            power = (abs(dev)**2).mean(-1)
            peak = power.argmax(1)
            flagged = power[a,peak] > 3.65
            mix[a,peak,peak] += flagged*power[a,peak]/norm[a,peak]
            W = (var[:2,None]*lead[:,:2].T)@np.linalg.inv(mix)
            z = np.zeros((len(x),2,65),complex)
            z[:,:,lo:hi] = W@Y
            result[select,:,b] = np.fft.irfft(z).reshape(-1,2,2,128)
    return result


def confidence(train, labels, source):
    from runner import features
    ft,fs = features(train),features(source)
    d = np.array([-1,0,1,-.75,0,.75])
    diff = ft[labels==1].mean(0)-ft[labels==0].mean(0)
    v = .88*d+.12*diff
    return 1/(1+np.exp(-1.23*(fs@v)))
