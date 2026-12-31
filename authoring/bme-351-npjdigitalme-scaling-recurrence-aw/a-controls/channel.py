import numpy as np


def posterior(p, axes):
    # Fit each output of the assay separately so one contaminated
    # reference reading does not discard three good ones.
    x = np.pad(p['reference'], ((0,0),(0,0),(1,0)), constant_values=1)
    qc = p['qc']
    fits = []
    for target in qc.transpose(2,0,1):
        y = target[...,None]
        w = np.ones_like(y)
        for _ in range(7):
            lhs = (w*x).transpose(0,2,1)
            b = np.linalg.solve(lhs@x,lhs@y)
            w = 1 / np.maximum(1,np.abs(y-x@b)/.16)
        fits.append(b[...,0])
    calibration = np.stack(fits,-1)
    values = p['lab'] - calibration[p['lot'],0]
    transfer = calibration[:,1:]
    day = p['day']
    gaps = np.diff(day, prepend=0, axis=1)
    n,t = day.shape
    k = len(axes)
    # Joint chronic-status distribution, indexed by bit mask and current stress.
    bits = ((np.arange(2**k)[:,None] >> np.arange(k)) & 1)
    sig = p['signature']
    shape = (n,2**k,4)
    # Integrate instrument failures with a broad observation component.
    likelihood = np.ones((n,t,2**k,4))
    profiles = sig[None,:,:] + np.pad(bits,((0,0),(0,1)))[:,None,:] if k==3 else None
    if k==3:
        response = np.einsum('sai,lij->lsaj',profiles,transfer)
    else:
        # A single disease filter can still exploit all reference standards.
        # Marginalize cross-talk from other chronic axes using incidence priors.
        prior = 1-np.exp(-day[:,:,None]*p['annual'][:,None,:]/365)
        prior[:,:,axes] = 0
        response = np.einsum('ai,lij->laj',sig,transfer)[:,None,:,:]
        response = response + bits[None,:,:,None]*transfer[:,None,axes,:]
    for i,channel in enumerate([*axes,3]):
        mean = response[p['lot'],:,:,channel]
        sd = np.hypot(p['sigma'][channel],.037)
        if k<3:
            coeff = transfer[p['lot'],:3,channel]
            mean += (coeff*prior).sum(2)[:,:,None,None]
            sd = np.sqrt(sd**2+(coeff**2*prior*(1-prior)).sum(2)[:,:,None,None])
        err = values[:,:,channel,None,None] - mean
        likelihood *= np.nan_to_num(.975/sd*np.exp(-.5*(err/sd)**2)
                                     +.025/1.3*np.exp(-.5*(err/1.3)**2), nan=1)
        if i == k:
            break
        claim = p['claim'][:,:,channel,None,None]
        sensitivity = p['sens'][channel]
        fresh = np.where(bits[:,i,None], sensitivity,
                         np.where(sig[:,channel]>.6, sensitivity-.07, p['fp'][channel]))
        billing = np.where(claim, fresh, 1-fresh)
        billing[:,1:] = (1-p['copy'])*billing[:,1:]+p['copy']*(claim[:,1:]==claim[:,:-1])
        likelihood *= billing

    # Factorized transforms avoid per-patient dense transition matrices.
    survive = np.exp(-gaps[:,:,None]*p['annual'][:,None,axes]/365.)
    keep = p['persist'] ** (gaps/38.)
    keep[:,0] = 0
    mix = np.column_stack((1-p['burden'].sum(1), p['burden']))
    pairs = [(np.where(b==0)[0],np.where(b==1)[0]) for b in bits.T]

    def propagate(x, j, reverse=False):
        a = keep[:,j,None,None]
        refresh = (x*mix[j]).sum(2,keepdims=True) if reverse else x.sum(2,keepdims=True)*mix[j]
        y = a*x+(1-a)*refresh
        for i,(lo,hi) in enumerate(pairs):
            r = survive[:,j,i,None,None]
            if reverse:
                y[:,lo] = r*y[:,lo]+(1-r)*y[:,hi]
            else:
                y[:,hi] += (1-r)*y[:,lo]
                y[:,lo] *= r
        return y / y.sum((1,2),keepdims=True)

    alpha = np.zeros(shape)
    alpha[:,0,0] = 1
    forward = []
    for j in range(t):
        alpha = propagate(alpha,j)*likelihood[:,j]
        forward.append(alpha)
    beta = np.ones(shape)
    cdf = np.zeros((n,t,k))
    for j in reversed(range(t)):
        smooth = (forward[j]*beta).sum(2)
        cdf[:,j] = (smooth @ bits)/smooth.sum(1,keepdims=True)
        beta = propagate(beta*likelihood[:,j],j,True)
    return np.clip(cdf,0,1)


def estimate(panel):
    return np.concatenate([posterior(panel,[c]) for c in range(3)],axis=2)
