import numpy as np
from threadpoolctl import threadpool_limits
from scipy.fft import rfft
from scipy.linalg import eigh, cho_factor, cho_solve
from scipy.special import softmax
_blas = threadpool_limits(limits=1, user_api="blas")

def whiten(x, rest, bank, gap):
    # Undo the reference null space and whiten each Fourier bin jointly
    # across leads. Pool neighboring bins to stabilize the noise estimate.
    l = x.shape[1]
    h = np.linalg.qr(np.eye(8)[:,:7]-1/8)[0]
    def spectrum(z):
        return rfft(z @ h, n=l, axis=1, norm="ortho").transpose(1,2,0)
    noise = spectrum(rest)
    cov = (noise @ noise.conj().swapaxes(1,2)).real/len(rest)
    cov[1:-1] = (.2*cov[:-2]+.6*cov[1:-1]+.2*cov[2:])
    cov[0] = cov[1]
    v,u = np.linalg.eigh(cov)
    w = u.swapaxes(1,2)/np.sqrt(v[:,:,None]+.025)
    w[0] = 0
    w[1:(l+1)//2] *= np.sqrt(2)
    w[int(l*.15):] = 0
    def flat(s):
        return np.ascontiguousarray((w[:int(l*.15)]@s[:int(l*.15)]).transpose(2,0,1)).view(float).reshape(s.shape[2],-1)
    s = spectrum(bank)
    shift = np.exp(-2j*np.pi*np.arange(len(s))*gap/l)
    return flat(s),flat(s*shift[:,None,None]),flat(spectrum(x))

def separate(x,gap,rest,atlas,labels):
    atlas = align(x,gap,atlas)
    left,right,data = whiten(x,rest,atlas,gap)
    design = np.stack([d.mean(0) for d in (left,right)])
    scale = np.linalg.solve(design@design.T+.01*np.eye(2),design@data.mean(0)).clip(.45,1.75)
    left *= scale[0]
    right *= scale[1]
    cross = left@right.T
    priors = [data@a.T-.5*(a*a).sum(1) for a in (left,right)]
    # Marginalize both events over the full empirical library.
    weights = []
    probs = []
    for i in range(len(x)):
        ll = (priors[0][i,:,None]+priors[1][i,None,:]-cross)
        ll -= ll.max()
        mass = np.exp(.86*ll)
        wt = np.stack((mass.sum(1),mass.sum(0)))/mass.sum()
        weights.append(wt)
        probs.append(wt@labels)
    return (scale[None,:,None]*np.stack(weights)@atlas.reshape(len(atlas),-1)).reshape(len(x),2,200,8),np.stack(probs)
def align(x,gap,atlas):
    # Initial spatial mapping from the paired grand average.
    d = np.zeros((2,x.shape[1],8))
    d[0,:200] = d[1,gap:] = atlas.mean(0)
    mean = x.mean(0)
    scale = np.linalg.lstsq(d.reshape(2,-1).T,mean.ravel(),rcond=None)[0]
    ref = (scale@d.reshape(2,-1)).reshape(-1,8)
    g = ref.T@ref
    delta = np.linalg.solve(g+.018*np.trace(g)*np.eye(8),ref.T@(mean-ref))
    z = atlas + atlas@delta
    return z-z.mean(2,keepdims=True)
