"""Independent absolute-time matching. Accumulate sufficient statistics before division."""
import numpy as np

names = ('waveform','miss','false_discovery','overlap_miss','time','event_set')
pooled = (.130,.0595,.0165,.093,.540,.0745)
single = (.170,.124,.040,.188,.650,.133)

def counts(g,p,w,r):
    matches = overlaps = recovered = distance = 0
    for unit in range(6):
        train = np.sort(p[p[:,1] == unit,0])
        if np.any(np.diff(train) < 32):
            raise ValueError('refractory')
        times = g[g[:,1] == unit,0]
        others = np.sort(g[g[:,1] != unit,0])
        collision = (others.searchsorted(times+12,side='right') >
                     others.searchsorted(times-12))
        # Refractory spacing gives at most one detection in each admissible interval.
        idx = train.searchsorted(times-6)
        found = idx < train.searchsorted(times+6,side='right')
        matches += found.sum()
        distance += np.abs(train[idx[found]] - times[found]).sum()
        overlaps += collision.sum()
        recovered += (collision & found).sum()
    reference = np.asarray(r, dtype=np.float64)
    return np.array([len(g),len(p),matches,overlaps,recovered,distance,
                     np.square(reference-w).sum(),np.square(reference).sum()],dtype=np.float64)

def errors(raw):
    g,p,m,b,h,d,e,q = raw
    return list(map(float, [np.sqrt(e/q), (g-m)/g, (p-m)/p if p else 1,
                            (b-h)/b, d/m if m else 7, (g+p-2*m)/(g+p-m)]))

def check():
    truth = np.array([[50,0],[62,1],[82,0],[95,2]])
    pred = np.array([[56,0],[55,1],[88,0]])
    w = np.ones(1)
    assert counts(truth,pred,w,w).tolist() == [4,3,2,2,1,12,0,1]
    assert errors(counts(truth,pred[:0],w,w)) == [0,1,1,1,7,1]
    triple = np.array([[10,1],[10,2],[22,3]])
    assert counts(triple,triple-[[6,0]],w,w).tolist() == [3,3,3,3,3,18,0,1]
    try:
        counts(truth,np.array([[50,0],[81,0]]),w,w)
    except ValueError:
        return
    raise AssertionError('accepted spacing of 31')
