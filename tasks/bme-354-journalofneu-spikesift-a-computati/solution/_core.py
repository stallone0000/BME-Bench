import numpy as np
from scipy.signal import find_peaks
from scipy.linalg import toeplitz
from .registration import precision, clean


def detect_and_cluster_spikes(x, aligned, sites):
    clean(x,np.empty(0,int),np.empty((0,40,16)))
    p = precision(x)
    # Partial compensation for sub-pitch smearing.
    waves = aligned.astype(float)
    waves[:,1:-1,:] -= .06*np.diff(waves,2,axis=1)
    waves[:,:,1:-1] -= .115*np.diff(aligned,2,axis=2)
    m = len(waves)
    # Estimate a regularized separable inverse covariance.
    z = x@np.linalg.cholesky(p)
    z = np.clip(z,-2.8,2.8)
    ac = np.array([(z[:len(z)-j]*z[j:]).mean() for j in range(40)])
    temporal = toeplitz(ac*np.exp(-np.arange(40)**2/450))
    filters = np.linalg.solve(temporal+.065*np.eye(40), waves@p)
    norm = np.sqrt((filters*waves).sum((1,2)))
    filters = (filters/norm[:,None,None]).astype('f')
    # Correlate in blocks, then update the score field exactly in the
    # 79-sample interaction neighborhood after each residual change.
    padded = np.pad(x, ((20,19),(0,0)))
    design = np.lib.stride_tricks.sliding_window_view(padded,40,axis=0).transpose(0,2,1)
    f = filters.reshape(m,-1).T.copy()
    score = np.vstack([b.reshape(len(b),-1).copy() @ f for b in np.array_split(design,10)])
    sd = np.median(abs(score[::3]),axis=0)/.70
    score /= sd
    norm /= sd
    gram = np.stack([np.pad(w,((39,39),(0,0)))[np.arange(79)[:,None]+np.arange(40)]
                     .reshape(79,-1)@f for w in waves])/sd
    # MAP amplitude with a physiological prior.
    prior = 20.
    den = norm**2+prior
    def update(t,j,a):
        score[t-39:t+40] -= gram[j]*a
    def fit(t,j):
        return min(1.85,max(.35,(score[t,j]*norm[j]+prior*.92)/den[j]))
    limit = 3.75
    score[:40] = score[-40:] = -1e4
    busy = np.zeros_like(score,dtype=int)
    events = []
    for sweep in range(3):
        candidates = []
        for j in range(m):
            peaks = find_peaks(score[:,j],height=limit)[0]
            candidates.extend(zip(score[peaks,j],peaks,[j]*len(peaks)))
        for old,t,j in sorted(candidates,reverse=True):
            if busy[t,j] or score[t,j]<limit:
                continue
            a = fit(t,j)
            update(t,j,a)
            busy[t-29:t+30,j]+=1
            events.append((t,j,a))
        # Remove each event and jointly reconsider identity, latency and gain.
        keep = []
        for t,j,a in reversed(events):
            update(t,j,-a)
            busy[t-29:t+30,j]-=1
            block = score[t-4:t+5]
            merit = (block*norm+prior*.92)/np.sqrt(den)
            merit[(busy[t-4:t+5]>0)|(block<limit)] = -1e5
            k = merit.argmax()
            if merit.flat[k] < 0:
                continue
            t,j = t-4+k//m,k%m
            a = fit(t,j)
            update(t,j,a)
            busy[t-29:t+30,j]+=1
            keep.append((t,j,a))
        events = keep
    # Reconstruct leave-one-out snippets for a competing contact model.
    if not events:
        return np.empty((0,3))
    events = sorted(events)
    residual = x.copy()
    for t,j,a in events:
        residual[t-20:t+20] -= a*waves[j]
    times,units,amps = map(np.array,zip(*events))
    patch = residual[times[:,None]+np.arange(-20,20)] + waves[units]*amps[:,None,None]
    likelihood = (patch*filters[units]).sum((1,2))
    # Model finite trains of narrowband ringing with unknown phase.
    axis = np.arange(-20,20)
    osc = np.exp(1j*np.arange(.35,1.06,.13)[:,None,None]*axis)
    osc = osc*np.exp(-.5*((axis-np.arange(-6,7,3)[:,None])/5.5)**2)
    osc = osc.reshape(-1,40)
    kernel = []
    for w in (5,9):
        h = np.ones(w)/w
        kernel.append(np.convolve(np.convolve(h,h),np.convolve(h,h)))
    h = np.pad(kernel[0],8)-kernel[1]
    osc = np.stack([np.convolve(a,h,'same') for a in osc])
    basis = np.stack([osc.real,osc.imag],axis=2)
    inv = np.linalg.inv(temporal+.065*np.eye(40))
    proj = inv@basis
    chol = np.linalg.cholesky(basis.transpose(0,2,1)@proj)
    proj = (proj@np.linalg.inv(chol.transpose(0,2,1))).transpose(1,0,2)
    fields = np.exp(-abs(np.subtract.outer(sites[:,1],sites[:,1]))/15.)
    weight = p@fields
    weight /= np.sqrt((weight*fields).sum(0))
    peak = waves.min(1).argmin(1)[units]
    channels = (peak[:,None]+np.arange(-1,2)).clip(0,15)
    local = patch@weight.T[channels].transpose(0,2,1)
    energy = local.transpose(0,2,1).reshape(-1,40)@proj.reshape(40,-1)
    alt = (energy.reshape(len(events),-1,2)**2).sum(2).max(1)
    allowed = alt <= likelihood**2 + 9
    # Short-lag spike depression and empirical per-unit amplitude shrinkage.
    result = []
    center = np.full(m,.98)
    last = np.full(m,-10000)
    for j in range(m):
        a = amps[(units==j)&allowed]
        if len(a):
            center[j] += (np.median(a)-.94)*len(a)/(len(a)+12)
    for k,(t,j,a) in enumerate(events):
        if not allowed[k]:
            continue
        mu = center[j]*(.80 if t-last[j]<135 else 1.)
        alpha = 39.
        a = (likelihood[k]/sd[j]*norm[j]+alpha*mu)/(norm[j]**2+alpha)
        result.append((t,j,min(1.9,max(.3,a))))
        last[j] = t
    return np.asarray(result,float).reshape(-1,3)
