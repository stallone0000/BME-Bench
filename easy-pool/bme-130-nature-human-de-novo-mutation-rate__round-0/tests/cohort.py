"""Generative model. Only raw observations cross the worker boundary."""
import numpy as np

# switch, phase reversal, individual noise, missing, orientation error,
# slip, primary decay, second assay availability, dropout, offspring, risk, paternal
REGIMES = {
    'linked':       (.007,.06,.035,.08,.03,.08,.045,.91,.04,.72,.14,.55),
    'phase':        (.015,.24,.025,.08,.01,.06,.035,.92,.04,.74,.15,.6),
    'sparse':       (.018,.05,.04,.55,.004,.08,.03,.96,.03,.8,.15,.55),
    'hotspots':     (.022,.04,.02,.08,.005,.06,.04,.96,.03,.83,.17,.55),
    'stutter':      (.012,.05,.03,.1,.02,.32,.065,.94,.03,.85,.15,.6),
    'dropout':      (.009,.04,.035,.07,.02,.07,.025,.97,.16,.86,.12,.6),
    'confirmation': (.01,.04,.025,.09,.02,.12,.018,.60,.03,.91,.12,.55),
    'uninformative':(.006,.03,.02,.05,.07,.08,.03,.95,.03,.82,.15,.55),
    'maternal':     (.023,.08,.04,.16,.006,.19,.04,.94,.04,.78,.17,.12),
    'paternal':     (.02,.09,.04,.15,.006,.17,.04,.95,.04,.79,.18,.91),
    'no_desc':      (.013,.06,.03,.12,.01,.08,.023,.99,.025,0,.12,.52),
    'blackout':     (.026,.06,.03,.1,.002,.14,.03,.98,.02,.9,.17,.6),
}

def generate(name,j):
    r = np.random.default_rng([87139,list(REGIMES).index(name),j])
    s,f,e,m,o,b,q,a,d,h,v,p = REGIMES[name]
    q*=1.6; a*=.9; h*=.9; o=min(.28,o*8); s*=2.6; d*=1.3
    if name not in ("sparse","blackout","maternal","paternal"):
        s*=1.34; e*=1.45
    if name not in ("stutter","hotspots","phase"):
        q*=1.55; a*=.85; h*=.83; d*=1.2
    if name=="uninformative":
        m=.26; e=.065
    if name in ("linked","dropout","confirmation","uninformative","phase","no_desc"):
        s*=1.45; o=min(.34,1.35*o)
    if name in ("phase","hotspots","dropout","confirmation","uninformative","no_desc"):
        q*=1.25; h*=.86; a*=.92
    T,N = [160,151,157,149,160,155][j],[4,5,5,6,6,6][j]
    if name=='linked' and j==0:
        T,N=2,2
    if name=='phase' and j==0:
        N=3
    def jitter(x,*shape):
        return x*r.uniform(.7,1.3,shape)
    def coin(x):
        return r.random(np.shape(x))<x
    pos=np.cumsum(r.integers(100,800000,T))
    switch=jitter(s,T,2)
    if name=='hotspots':
        switch[::7] *= 6
    switch[0]=0
    change=coin(switch[:,None,:]*np.ones((1,N,1)))
    origin=(np.cumsum(change,axis=0)+r.integers(2,size=(N,2)))%2
    phase=r.integers(2,size=(T,2))
    flip=jitter(f,T,2)
    error=jitter(e,T,N,2)
    alt=origin^(phase^coin(flip))[:,None,:]^coin(error)
    alt[r.random(alt.shape)<m]=-1
    if name=='blackout':
        alt[T//4:3*T//4]=-1
    unit=r.integers(1,11,T)
    # Distinct alleles, interleaved parental ranges, occasional collisions.
    first=r.integers(9,14,T)
    pool=first[:,None]+np.cumsum(np.column_stack((np.zeros(T,int),r.integers(1,7,(T,3)))),1)
    pool=r.permuted(pool,axis=1)
    if name=='uninformative':
        pool[::5,0]=pool[::5,1]
        pool[1::5,2]=pool[1::5,0]
    parents=np.sort(pool.reshape(T,2,2),axis=2)
    orient=jitter(o,T,2)
    orient=np.where(r.random((T,2))<.5,orient,1-orient)
    if name=='uninformative':
        orient[::3]=.5
    ix=origin^coin(orient)[:,None,:]
    truth=parents[np.arange(T)[:,None,None],np.arange(2),ix]
    risk=jitter(v,T)
    father=np.clip(jitter(p,T),.01,.99)
    side=(r.random((T,N))>=father[:,None]).astype(int)
    size=r.choice(6,(T,N),p=[.06,.14,.3,.3,.14,.06])
    mutation=r.random((T,N))<risk[:,None]
    event=mutation*(1+6*side+size)
    rows,cols=np.indices((T,N))
    truth[rows,cols,side]+=mutation*np.array([-4,-2,-1,1,2,4])[size]
    depth=r.integers(10,60,(T,N+2))
    depth[r.random(depth.shape)<.023]=9
    valid=(depth[:,:2].min(1)>=10)[:,None] & (depth[:,2:]>=10)
    slip=jitter(b,T)
    offset=coin(slip)*r.choice([-1,1],T)
    decay=jitter(q,T,N,2)
    decay[:,:,1]*=.36
    dropout=jitter(d,T,N,2)
    def observe(x,k):
        k=np.broadcast_to(k,x.shape)
        weights=k[...,None]**np.array([2,1,0,1,2])
        cdf=weights.cumsum(-1)
        noise=(r.random(x.shape+(1,))*cdf[..., -1:] > cdf).sum(-1)-2
        return np.where(r.random(x.shape)<.01,r.integers(1,65,x.shape),x+noise)
    duplicate=truth[rows[:,:,None],cols[:,:,None],r.integers(2,size=(T,N,2))]
    source=np.where(coin(dropout)[...,None],duplicate[...,None],truth[:,:,None,:])
    source[:,:,0]+=offset[:,None,None]
    calls=np.sort(observe(source,decay[...,None]),axis=-1)
    calls[:,:,1][r.random((T,N))>=a]=0
    link=r.uniform(.01,.16,(T,N))
    link=np.where(r.random((T,N))<.5,link,1-link)
    desc=observe(truth[rows,cols,(~coin(link)).astype(int)],.04)
    desc[r.random(desc.shape)>=h]=0
    parents*=unit[:,None,None]
    calls*=unit[:,None,None,None]
    desc*=unit[:,None]
    data=locals()
    return {k:data[k] for k in 'pos switch phase alt flip error unit parents orient risk father depth valid calls decay dropout slip desc link'.split()},(origin,change,event)
