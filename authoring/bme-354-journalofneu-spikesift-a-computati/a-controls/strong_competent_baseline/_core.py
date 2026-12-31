from .registration import precision,notch
import numpy as np
from scipy.signal import find_peaks


def detect_and_cluster_spikes(x, aligned, sites):
    # Spatially whitened normalized matched filter, exact residual updates,
    # re-pick local peaks, two rounds of leave-one-out gain refinement.
    x = notch(x)
    m = len(aligned)
    f = aligned @ precision(x)
    f /= (f*aligned).sum((1,2))[:,None,None]
    f = f.reshape(m,-1).T.astype('f').copy()
    def scan(y):
        win = np.lib.stride_tricks.sliding_window_view(np.pad(y,((20,19),(0,0))),40,axis=0)
        return np.vstack([b.transpose(0,2,1).reshape(len(b),-1).copy()@f
                          for b in np.array_split(win,10)])
    s = scan(x)
    sigma = np.median(abs(s),axis=0)/.70
    response = np.array([scan(np.pad(w,((19,20),(0,0)))) for w in aligned])
    threshold = 3.75
    s[:40] = s[-40:] = -1e4
    forbidden = np.zeros(s.shape,dtype=int)
    events = []
    def fit(t,j):
        a = np.clip((s[t,j]+.94*(sigma[j]/.2)**2)/(1+(sigma[j]/.2)**2),.2,2.)
        s[t-39:t+40] -= a*response[j]
        forbidden[t-29:t+30,j] += 1
        return (t,j,a)
    for sweep in range(3):
        queue = []
        for j in range(m):
            t = find_peaks(s[:,j],height=threshold*sigma[j])[0]
            queue.extend(zip(s[t,j]/sigma[j],t,[j]*len(t)))
        for _,t,j in sorted(queue,reverse=True):
            if not forbidden[t,j] and s[t,j]>=threshold*sigma[j]:
                events.append(fit(t,j))
        new = []
        for t,j,a in reversed(events):
            s[t-39:t+40] += a*response[j]
            forbidden[t-29:t+30,j] -= 1
            local = np.where(forbidden[t-3:t+4,j],-np.inf,s[t-3:t+4,j])
            if local.max()>=threshold*sigma[j]:
                new.append(fit(t-3+local.argmax(),j))
        events = new
    return np.array(sorted(events),float).reshape(-1,3)
