import numpy as np
from scipy.linalg import solve_triangular


def design(case, mode):
    # Eighteen isolated electrode responses (two sides of a packet edge).
    waves = case["waves"]
    cut = case["delay"][mode]
    bank = np.zeros((2,3,3,3,100))
    for m,d in enumerate(cut):
        bank[0,m,:,m,:d] = waves[m,:,-d:]
        bank[1,m,:,m,d:] = waves[m,:,:100-d]
    return (case["mix"][mode] @ bank).reshape(18,300)


def likelihood(case):
    B,T = case["mask"].shape
    codes = np.indices((3,3,3)).reshape(3,-1).T
    selector = np.eye(3)[codes].reshape(27,9)
    selector = np.concatenate([np.repeat(selector,27,axis=0),
                               np.tile(selector,(27,1))],axis=1)
    electrode = np.tile(np.repeat(np.arange(3),3),2)
    gain_pairs = np.triu_indices(3)
    gain = case["gain"].reshape(-1,3)
    obs = case["y"].reshape(-1,300)
    logp = np.empty((B*T,4,729))
    for h in range(4):
        bank = design(case,h)
        for mask in range(8):
            rows = np.flatnonzero(case["mask"].ravel()==mask)
            if not len(rows):
                continue
            prior = np.log(case["retain"][h,mask])
            if mask == 0:
                logp[rows,h] = prior
                continue
            idx = np.repeat((mask >> np.arange(3)) & 1,100).astype(bool)
            L = np.linalg.cholesky(case["cov"][h][np.ix_(idx,idx)])
            X = np.ascontiguousarray(solve_triangular(L,bank[:,idx].T,lower=True).T)
            Y = np.ascontiguousarray(solve_triangular(
                L,obs[np.ix_(rows,idx)].T,lower=True).T)
            g = gain[rows]
            linear = (Y @ X.T) * g[:,electrode]
            offset = prior - np.log(L.diagonal()).sum() - .5*np.einsum('ij,ij->i',Y,Y)
            # Coefficients of the six distinct gain products after whitening.
            gram = X @ X.T
            terms = []
            for i,j in zip(*gain_pairs):
                block = gram * (electrode[:,None]==i) * (electrode[None,:]==j)
                terms.append((-.5 if i==j else -1) * ((selector@block)*selector).sum(1))
            a,b = gain_pairs
            features = np.column_stack((linear,g[:,a]*g[:,b]))
            coeff = np.vstack((selector.T,terms))
            logp[rows,h] = offset[:,None] + features @ coeff
    logp -= logp.max((1,2), keepdims=True)
    np.exp(logp,out=logp)
    return logp.reshape(B,T,4,27,27).swapaxes(0,1)


def transport(case):
    # Rows carry the residual life before consuming a frame. At zero renew.
    S,D = case["dwell"].shape
    trans = np.zeros((S,D,S,D))
    trans[:,0] = case["renew"][:,:,None]*case["dwell"]
    for d in range(1,D):
        trans[:,d,:,d-1] = np.eye(S)
    return trans.reshape(S*D,S*D)


def recover(case):
    likelihoods = likelihood(case)
    T,B,H,N,_ = likelihoods.shape
    S,D = case["dwell"].shape
    A = transport(case)
    C = case["contact"]
    F = case["source"]
    # State order: record, microstate, contact, residual, clean code.
    first = (case["p0"][:,None,None,None] * case["h0"][None,:,None,None]
             * case["dwell"][:,None,:,None] * case["init"][:,None,None,:])
    prev = np.broadcast_to(first,(B,S,H,D,N))
    history = []
    def advance(x, mat):
        flat = x.transpose(0,1,3,2,4).reshape(B,S*D,H*N)
        return (mat@flat).reshape(B,S,D,H,N).transpose(0,1,3,2,4)
    def switch(x, mat):
        return (mat@x.reshape(B,S,H,D*N)).reshape(B,S,H,D,N)
    for t,L in enumerate(likelihoods):
        before = switch(advance(prev,A.T) if t else prev, C.swapaxes(1,2))
        history.append(before)
        joint = F[:,None]*L[:,None]
        prev = before@joint
        prev /= prev.sum((1,2,3,4),keepdims=True)
    after = np.ones_like(prev)
    out = np.empty((B,T,N,N))
    for t in reversed(range(T)):
        before = history.pop()
        joint = F[:,None]*likelihoods[t,:,None]
        post = ((before.swapaxes(-1,-2)@after)*joint).sum((1,2))
        out[:,t] = post/post.sum((1,2),keepdims=True)
        if t:
            back = after@joint.swapaxes(-1,-2)
            after = advance(switch(back,C),A)
            after /= after.max((1,2,3,4),keepdims=True)
    return out
