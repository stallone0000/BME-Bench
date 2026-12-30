import numpy as np

names = ('waveform','miss','false_discovery','overlap_miss','time','event_set')
pooled = (.130,.0595,.0165,.093,.540,.0745)
single = (.170,.124,.040,.188,.650,.133)

def counts(g,p,w,r):
    t,u=g.T
    close = ((abs(t[:,None]-t)<=12)&(u[:,None]!=u)).any(1)
    dist=np.full(len(t),7)
    for k in range(6):
        h=np.sort(p[p[:,1]==k,0])
        if np.any(np.diff(h)<32):
            raise ValueError('refractory')
        if len(h):
            dist[u==k]=np.minimum(7,abs(t[u==k,None]-h).min(1))
    match=dist<=6
    return np.array([len(g),len(p),match.sum(),close.sum(),(close&match).sum(),
                     dist[match].sum(),np.square(w.astype('d')-r).sum(),np.square(r).sum()],float)

def errors(raw):
    g,p,m,b,h,d,e,q=raw
    return [float(v) for v in ((e/q)**.5,(g-m)/g,(p-m)/p if p else 1,
                               (b-h)/b,d/m if m else 7,(g+p-2*m)/(g+p-m))]

def check():
    g=np.array([[50,0],[62,1],[82,0],[95,2]])
    p=np.array([[56,0],[55,1],[88,0]])
    w=np.ones(1)
    assert counts(g,p,w,w).tolist()==[4,3,2,2,1,12,0,1]
    assert errors(counts(g,p[:0],w,w))==[0,1,1,1,7,1]
    try:
        counts(g,np.array([[50,0],[81,0]]),w,w)
    except ValueError:
        return
    raise AssertionError()
