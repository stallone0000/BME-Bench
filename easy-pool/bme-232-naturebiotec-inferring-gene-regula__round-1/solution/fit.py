import itertools
import functools

@functools.lru_cache(None)
def library(d,k):
    idx = np.array(list(itertools.combinations(range(d),k)))
    ptr = np.zeros((len(idx),2**k,d),np.float32)
    ptr[np.arange(len(idx))[:,None],:,idx] = np.array(list(itertools.product([-1,1],repeat=k))).T
    return ptr.reshape(-1,d)


PERM = np.array(list(itertools.permutations(range(3))))


def predict(case, z):
    x = np.concatenate((case['tf'].repeat(3,axis=1),np.tile(case['re'],(1,3,1))),2)
    n = len(x)
    x = x.reshape(n*9,-1)
    D = case['direction']
    hot = np.flatnonzero(np.any(D,axis=1))
    pre = x @ case['w'].T + case['b']
    fixed = pre.clip(0)
    fixed[:,hot] = 0
    base = fixed @ case['v'].T + case['c']
    change = (x[:,None,:]*D[hot]).reshape(-1,x.shape[1])
    out = []
    for lo in range(0,len(z),256):
        dz = (z[lo:lo+256] @ change.T).reshape(-1,n*9,len(hot))
        mid = (dz + pre[:,hot]).clip(0) @ case['v'][:,hot].T
        out.append(((mid + base).clip(0) @ case['u'].T).reshape(-1,n,3,3))
    return np.concatenate(out).transpose(1,2,3,0) + case['h'][0]


def infer(case):
    st = case['state']
    d = case['w'].shape[1]
    s = library(d,int(case['k'])).astype(float)
    if not st:
        D = case['direction']
        Q = (D.T@D)*graph(case['motif']).numpy()*case['smooth']
        Q += np.diag((D**2*case['precision']).sum(0))
        logp = -.5*((s@Q)*s).sum(1)
        prior = np.exp(logp-logp.max())
        a = np.arange(len(s))
        b = a
        tank = outlet = 0.
        p = np.repeat(case['start']*.5,2)[:,None]*prior
        st['prior'] = prior
    else:
        a,b,p,tank,outlet = st['filter']
        if case['epoch']==1:
            # Introduce the second context only once it can affect the sensor.
            n = len(s)
            prior = st['prior']
            left = np.argsort(-p.sum(0))[:max(3,14000//n)]
            right = np.arange(n)
            p = (p[:,left,None]*prior[right]).reshape(12,-1)
            a,b = a[left].repeat(len(right)),np.tile(right,len(left))
    pred = predict(case,s)
    mu = case['tf'] @ case['load']
    inv = np.linalg.inv(np.linalg.cholesky(case['cov']))
    burst = float(case['burst'])
    for g,(alpha,beta) in enumerate(case['retain']):
        tank = alpha*tank+(1-alpha)*case['source']
        outlet = beta*outlet+(1-beta)*tank
        if case['epoch'] or g:
            # On a barcode change the baseline polarity is reacquired.
            M = case['move'][g-1] if g else case['bridge']
            T = np.kron(M,np.full((2,2),.5))
            adjustment = np.diag(np.diag(M))*(case['keep'][g]-.5)
            T += np.kron(adjustment,[[1.,-1.],[-1.,1.]])
            p = T.T @ p
        re = case['re'][g,PERM]
        dist = np.where(re!=0,(re-mu[g])/case['scatter'],0)
        reg = -.5*(dist**2).sum((1,2))
        reg = np.exp(reg-reg.max())
        for i in range(6):
            block = p[2*i:2*i+2]
            if reg[i]<1e-22 or not block.any():
                block.fill(0)
                continue
            f = pred[g,np.arange(3),PERM[i]]
            mixed = (1-outlet)*f[:,a] + outlet*f[:,b]
            res = inv[g] @ (mixed-case['y'][g,:,None])
            drift = inv[g] @ case['shift'][g]
            for j,sign in enumerate((-1,1)):
                e = res + sign*drift[:,None]
                q = np.einsum('ij,ij->j',e,e)
                likelihood = (1-burst)*np.exp(-.5*q)+(burst/64)*np.exp(-q/32)
                block[j] *= reg[i]*likelihood
        mass = p.sum(axis=0)
        if mass.max()==0:
            raise ArithmeticError('empty filter')
        # Remove negligible joint hypotheses after each measurement.
        idx = np.flatnonzero(mass>mass.max()*1.e-11)
        if len(idx)>2048:
            idx = np.argpartition(-mass,2048)[:2048]
        a,b,p = a[idx],b[idx],np.ascontiguousarray(p[:,idx])
        p /= p.sum()
    st['filter'] = a,b,p,tank,outlet
    marginal = np.bincount(b if case['source'] else a,weights=p.sum(0),minlength=len(s))
    return marginal @ s
