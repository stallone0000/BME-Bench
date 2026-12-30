import sys
from pathlib import Path
t=Path(sys.argv[1])
s=Path('original.py').read_text().replace('    delay = rng.choice([-2,0,2]', '''    # Intermittent impedance changes and electrolyte bridges.
    p = .40 + .6*p
    h *= .35
    distance = ((pos[:,None]-pos)**2).sum(-1)
    neighbors = np.argsort(distance,axis=1)[:,1:4]
    fields = np.stack([a, g*a]+[(1-c)*a+c*a[v] for v in neighbors.T for c in (.42,.84)])
    scales = sigma*np.array([1.,k,1.,1.,1.,1.,1.,1.])
    pi = np.array([1-p,.16*p]+[.14*p]*6)
    delay = rng.choice([-2,-1,0,1,2]''')
s=s[:s.index('    truth =')]+'''    state = rng.choice(8,(n,64),p=pi)
    hold = rng.random(state.shape)>h
    for i in range(1,n):
        state[i] = np.where(hold[i],state[i-1],state[i])
    y = np.einsum('tcd,tcd->tc',x[clock.clip(0,n-1).repeat(16,axis=1)],
                  fields[state,np.arange(64)])
    y += scales[state]*rng.normal(size=y.shape)
    y[rng.random(y.shape)<loss] = np.nan
    y[[0,1,-2,-1]] = np.nan
    data = dict(y=y,lead=fields,ar=ar,sd=sd,montage=m,sigma=scales,
                contact=np.r_[h,pi])
    return data,x[:,:8].copy()
'''
(t/'tests/phantom.py').write_text(s)
s=Path('initial.py').read_text()
s=s[:s.index('@njit')]+'''@njit
def posterior(cost, h, pi):
    n,c,s = cost.shape
    out = np.empty_like(cost)
    for j in range(c):
        f = pi.copy()
        b = np.ones(s)
        for i in range(n):
            z = 0.
            for l in range(s):
                f[l] = ((1-h)*f[l]+h*pi[l])*cost[i,j,l]
                z += f[l]
            for l in range(s):
                f[l] /= z
                out[i,j,l] = f[l]
        for i in range(n-1,-1,-1):
            z = 0.
            average = 0.
            for l in range(s):
                out[i,j,l] *= b[l]
                z += out[i,j,l]
                b[l] *= cost[i,j,l]
                average += b[l]*pi[l]
            for l in range(s):
                b[l] = h+(1-h)*b[l]/average
                out[i,j,l] /= z
    return out


'''+s[s.index('def prior'):]
s=s.replace('diag = (weights[:,None,:]*lead.T) @ lead','diag = weights').replace('rhs = (target @ lead).ravel()','rhs = target.ravel()')
s=s.replace('[-2,0,2]','range(-2,3)').replace('axis=0).T*2-2','axis=0).T-2')
s=s[:s.index('    enter,leave')]+'''    h,pi = contact[0],contact[1:]
    n = len(y)
    ok = np.isfinite(y)
    y = np.nan_to_num(y)
    shifts = align(y,lead[0])
    base = prior(ar,sd)
    fields = lead.transpose(1,0,2).copy()
    avg = pi @ fields
    time = np.arange(n)[:,None]
    bank = np.arange(4)
    def indices(lag):
        return (time + lag.repeat(32,0)).clip(0,n-1)
    def gather(signal,lag):
        return signal.reshape(n,4,16,-1)[indices(lag),bank].reshape(n,64,-1)
    def solve(design, weights):
        outer = (design[...,None,:]*design[...,None]).reshape(4,-1,100)
        gram = weights.reshape(n,4,-1).transpose(1,0,2) @ outer
        rhs = (weights*y[...,None]).reshape(n,4,-1).transpose(1,0,2) @ design.reshape(4,-1,10)
        packed = np.concatenate([gram,rhs],axis=-1)
        out = np.zeros((n,110))
        for j,idx in enumerate(indices(shifts).T):
            np.add.at(out,idx,packed[j])
        return smooth(base,None,out[:,:100].reshape(n,10,10),out[:,100:])

    x,factor = solve(avg[:,None],ok[...,None]/sigma[0]**2)
    logscale = np.log(sigma)
    for it in range(10):
        pred = (x @ fields.reshape(-1,10).T).reshape(n,64,-1)
        err = (gather(pred,shifts)-y[...,None])/sigma
        cost = (.5*err**2+logscale)*ok[...,None]
        cost -= cost.min(axis=2,keepdims=True)
        likelihood = np.exp(-np.minimum(cost/(2 if it==0 else 1),90))
        prob = posterior(likelihood,h,pi)
        if it in (0,2,5,8):
            current = (pred*0)
            weights = ok[...,None]*prob/sigma**2
            scores = []
            for lag in range(-2,3):
                residual = np.roll(pred,-lag,axis=0)-y[...,None]
                scores.append((weights*residual**2).reshape(-1,32,4,128).sum((1,3)))
            shifts = np.argmin(scores,axis=0)-2
            shifts[:,0] = 0
        x,factor = solve(fields,ok[...,None]*prob/sigma**2)
    return x[:,:8],factor
'''
s=s.replace('            current = (pred*0)\n','')
(t/'solution/receiver.py').write_text(s)
s=s[:s.index('from numba')]+'''from scipy.ndimage import uniform_filter1d


def posterior(cost,h,pi):
    evidence = np.maximum(np.log(cost),-9)
    width = 11
    neighbors = width*uniform_filter1d(evidence,width,axis=0,mode='constant')-evidence
    neighbors -= neighbors.max(axis=2,keepdims=True)
    q = cost*pi*np.maximum(np.exp(neighbors*(1-h)**3),h*pi)
    return q/q.sum(axis=2,keepdims=True)


'''+s[s.index('def prior'):]
Path('a-controls/local.py').write_text(s)
