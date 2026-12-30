import numpy as np


def compress(case, posterior, bank):
    B,T = posterior.shape[:2]
    n = B*T
    A,point,logits = bank
    r = 1 / np.sqrt(case['curvature'].mean())
    x = point[:,1:]
    u = np.linalg.norm(x,axis=1,keepdims=True)
    tangent = x*(r*np.arcsinh(u/r)/np.maximum(u,1e-15))
    codes = np.indices((3,3,3)).reshape(3,-1).T
    change = (codes[:,None] != codes[None]).reshape(729,3)
    def scaled(z, weight):
        z = z.reshape(729,-1).astype(float)
        z -= z.mean(0)
        return z * np.sqrt(weight/(z*z).sum(1).mean())
    # Offsets common to every candidate have no effect on the optimum.
    F = np.column_stack([scaled(A,1),scaled(tangent,1),scaled(logits,1),
                         change*np.sqrt(1.4)])
    q = posterior.reshape(n,729)
    gram = F@F.T
    lin = (q@F)@F.T
    G = np.tile(gram,(8,1,1))
    idx = np.arange(729)%27
    marginal = posterior.sum(2).reshape(n,27)
    mask = case['mask'].reshape(-1)
    unary = np.zeros((n,27))
    unary_cross = np.zeros((8,27,27))
    for m,bank_m in enumerate(case['waves']):
        z = bank_m[codes[:,m]]
        g = z@z.T/np.mean((bank_m**2).sum(1))
        weight = .62 + 1.45*((np.arange(8)>>m)%2==0)
        unary_cross += weight[:,None,None]*g
        unary += weight[mask,None]*(marginal@g)
    G += unary_cross[:,idx[:,None],idx[None]]
    lin += unary[:,idx]
    linear = (.25*G.diagonal(axis1=1,axis2=2)[mask]-lin).reshape(B,T,729)
    # Keep the most likely individual states at each clock tick. DP over
    # unordered pairs of these states, retaining both possible matchings.
    K = 6
    marginal = np.concatenate([posterior[:,:1].sum(-1),posterior.sum(2)],1)
    candidates = np.argsort(-marginal,axis=2,kind="stable")[:,:,:K]
    a,b = np.triu_indices(K)
    pairs = candidates[:,:,np.stack([a,b],-1)]
    costs = np.zeros((B,len(a)))
    back = []
    rows = np.arange(B)
    for t in range(T):
        old = pairs[:,t,:,None,:]
        new = pairs[:,t+1,None,:,:]
        edges = 27*old+new
        def cost(e):
            i,j = e[...,0],e[...,1]
            L = linear[:,t]
            p = rows[:,None,None]
            return L[p,i]+L[p,j]+.5*G[case["mask"][:,t,None,None],i,j]
        same,swap = cost(edges),cost(27*old+new[...,::-1])
        transition = costs[:,:,None] + np.minimum(same,swap)
        prev = transition.argmin(axis=1)
        curr = np.arange(len(a))[None]
        best = (rows[:,None],prev,curr)
        costs = transition[best]
        back.append((prev,(swap<same)[best]))
    choice = costs.argmin(axis=1)
    flipped = np.zeros(B,bool)
    out = np.empty((B,T+1,2),dtype=np.int64)
    for t in reversed(range(T+1)):
        pick = pairs[rows,t,choice]
        out[:,t] = np.where(flipped[:,None],pick[:,::-1],pick)
        if t:
            prev,swap = back.pop()
            flipped ^= swap[rows,choice]
            choice = prev[rows,choice]
    return out
