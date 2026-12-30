"""Synthetic autosomal panels. Randomness and latent labels stay in the grader."""
import numpy as np

SEED = 431967
REPS = 180
# net change, phase switch, anchor density, missing, marker noise, orientation error,
# primary decay, bias, dropout, orthogonal availability, G4 availability, paternal risk fraction
REGIMES = {
    'assembly': (.088,.24,.12,.12,.06,.09,.115,.16,.12,.42,.81,.60),
    'gaps':     (.077,.18,.10,.46,.05,.11,.090,.12,.08,.55,.85,.35),
    'stutter':  (.082,.21,.14,.21,.04,.08,.165,.34,.16,.34,.93,.74),
    'overlap':  (.091,.19,.12,.16,.065,.13,.105,.20,.14,.58,.72,.50),
}

def generate(name, j):
    r = np.random.default_rng([SEED, list(REGIMES).index(name), j])
    s,f,an,m,e,o,q,b,d,a,h,p = REGIMES[name]
    T,N = 96, [2,3,3,3,3,4][j%6]
    if j == 0:
        T,N = 2,2
    if j == 5:
        T,N = 48,5
    if j == 14:
        T = 144
    def jitter(x,*shape):
        return x*r.uniform(.65,1.35,shape)
    def coin(x):
        return r.random(np.shape(x))<x

    pos = np.cumsum(r.integers(5000,2000000,T))
    switch = jitter(s,T,2)
    switch[::8] *= 2.3
    switch[0] = 0
    change = r.random((T,N,2)) < switch[:,None,:]
    origin = (np.cumsum(change,axis=0)+r.integers(2,size=(N,2)))%2

    phase = r.integers(2,size=(T,2))
    flip = jitter(f,T,2)
    flip[0] = .5
    reverse = np.cumsum(coin(flip),axis=0)%2
    anchor = reverse ^ (r.random((T,2)) < .045)
    anchor[r.random((T,2)) >= an] = -1
    bridge = np.full((T,2),-1)
    parity = np.full_like(bridge,-1)
    for side in range(2):
        start = r.integers(2)
        while start<T-1:
            end = min(T-1,start+r.integers(2,6))
            bridge[end,side] = start
            parity[end,side] = reverse[end,side]^reverse[start,side]^(r.random()<.012)
            start = end+int(r.random()<.2)
    error = jitter(e,T,N,2)
    alt = origin ^ (phase^reverse)[:,None,:] ^ coin(error)
    alt[r.random(alt.shape)<m] = -1
    if name=='gaps':
        alt[T//3:T//2] = -1

    unit = r.integers(1,11,T)
    first = r.integers(9,14,T)
    gaps = r.integers(1,4 if name=='overlap' else 7,(T,3))
    pool = first[:,None]+np.cumsum(np.column_stack((np.zeros(T,int),gaps)),1)
    pool = r.permuted(pool,axis=1)
    if name=='overlap':
        pool[::5,0] = pool[::5,1]
        pool[1::5,2] = pool[1::5,0]
    parents = np.sort(pool.reshape(T,2,2),axis=2)
    orient = jitter(o,T,2)
    orient = np.where(r.random((T,2))<.5,orient,1-orient)
    orient[::8] = .5
    ix = origin ^ (coin(orient)^reverse)[:,None,:]
    truth = parents[np.arange(T)[:,None,None],np.arange(2),ix]
    risk = jitter(.19,T)
    father = np.clip(jitter(p,T),.01,.99)
    side = (r.random((T,N))>=father[:,None]).astype(int)
    size = r.choice(6,(T,N),p=[.06,.14,.3,.3,.14,.06])
    mutation = r.random((T,N))<risk[:,None]
    event = mutation*(1+6*side+size)
    rows,cols = np.indices((T,N))
    truth[rows,cols,side] += mutation*np.array([-4,-2,-1,1,2,4])[size]
    depth = r.integers(10,60,(T,N+2))
    depth[r.random(depth.shape)<.031] = 9
    valid = (depth[:,:2].min(1)>=10)[:,None] & (depth[:,2:]>=10)
    slip = jitter(b,T)
    offset = coin(slip)*r.choice([-1,1],T)
    decay = jitter(q,T,N,2)
    decay[:,:,1] *= .39
    dropout = jitter(d,T,N,2)
    def observe(x,k):
        k = np.broadcast_to(k,x.shape)
        weights = k[...,None]**np.array([2,1,0,1,2])
        cdf = weights.cumsum(-1)
        noise = (r.random(x.shape+(1,))*cdf[..., -1:] > cdf).sum(-1)-2
        return np.where(r.random(x.shape)<.01,r.integers(1,65,x.shape),x+noise)
    duplicate = truth[rows[:,:,None],cols[:,:,None],r.integers(2,size=(T,N,2))]
    source = np.where(coin(dropout)[...,None],duplicate[...,None],truth[:,:,None,:])
    source[:,:,0] += offset[:,None,None]
    calls = np.sort(observe(source,decay[...,None]),axis=-1)
    calls[:,:,1][r.random((T,N))>=a] = 0

    residual = abs(calls[:,:,0,:,None]-pool[:,None,None,:]).min(-1)
    probe = calls[rows,cols,0,residual.argmax(-1)]
    reads = r.integers(4,21,(T,N))
    reads[r.random((T,N))<.12] = 0
    support = r.binomial(reads,.025+.875*(truth==probe[:,:,None]).mean(-1))

    tracked = r.choice(N,2,replace=False)
    relay = jitter(.075,T,2)
    relay[0] = 0
    line = (np.cumsum(coin(relay),axis=0)+r.integers(2,size=2))%2
    link = np.full((T,N),.5)
    mis = jitter(.15,T,2)
    link[:,tracked] = np.where(line ^ coin(mis),mis,1-mis)
    link[r.random((T,N))<.54] = .5
    desc = np.zeros((T,N),int)
    desc[:,tracked] = observe(truth[np.arange(T)[:,None],tracked,line],.04)
    desc[r.random(desc.shape)>=h] = 0
    parents *= unit[:,None,None]
    calls *= unit[:,None,None,None]
    desc *= unit[:,None]
    probe *= unit[:,None]
    data = locals()
    keys = ('pos switch phase alt flip error unit parents orient risk father depth valid '
            'calls decay dropout slip desc link anchor bridge parity tracked relay probe reads support')
    return {k:data[k] for k in keys.split()},(origin,change,event)
