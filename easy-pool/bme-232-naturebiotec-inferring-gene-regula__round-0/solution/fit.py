import itertools
import functools

@functools.lru_cache(None)
def library(d,k):
    idx = np.array(list(itertools.combinations(range(d),k)))
    ptr = np.zeros((len(idx),2**k,d),np.float32)
    ptr[np.arange(len(idx))[:,None],:,idx] = np.array(list(itertools.product([-1,1],repeat=k))).T
    return ptr.reshape(-1,d)


def infer(case):
    w,D = case['w'],case['direction']
    s = library(w.shape[1],int(case['k']))
    mat = (D.T@D)*graph(case['motif']).numpy()*case['smooth']
    mat += np.diag((D**2*case['precision']).sum(0))
    prior = -.5*((s@mat)*s).sum(1)
    # All possible matches. Cache the fixed neurons before expanding states.
    a,b = case['tf'], case['re']
    n = len(a)
    X = np.concatenate((a.repeat(3,axis=1), np.tile(b,(1,3,1))),axis=2).reshape(n*9,-1)
    hot = np.flatnonzero(np.any(D,axis=1))
    pre = X @ w.T + case['b']
    fixed = pre.clip(0)
    fixed[:,hot] = 0
    base = (fixed @ case['v'].T + case['c']).astype('f')
    V = np.ascontiguousarray(case['v'][:,hot].T,dtype='f')
    U = case['u'].ravel().astype('f')
    A = (X.T[:,:,None]*D[hot].T[:,None,:]).reshape(len(w.T),-1).astype('f')
    permutations = np.array(list(itertools.permutations(range(3))))
    inv = np.linalg.inv(case['cov'])
    scores = []
    for low in range(0,len(s),512):
        change = (s[low:low+512] @ A).reshape(-1,n*9,len(hot))
        change += pre[:,hot].astype('f')
        np.maximum(change,0,out=change)
        mid = change @ V
        mid += base
        np.maximum(mid,0,out=mid)
        err = (mid.reshape(-1,16)@U).reshape(-1,n,3,3) + case['h'][0] - case['y'][None,:,:,None]
        err = err.transpose(1,2,3,0)[:,np.arange(3),permutations,:]
        q = np.einsum('gpik,gij,gpjk->gpk',err,inv,err)
        burst = case['burst']
        emission = np.exp(-.5*q)*(1-burst) + np.exp(-q/32)*(burst/64)
        f = case['start'][:,None]*emission[0]
        for M,E in zip(case['move'],emission[1:]):
            f = (M.T@f)*E
        scores.append(np.log(np.maximum(f.sum(0),1e-300)))
    post = np.concatenate(scores) + prior
    weights = np.exp(post-post.max())
    return (weights @ s) / weights.sum()
