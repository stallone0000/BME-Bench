import numpy as np
from scipy.cluster.hierarchy import linkage, fcluster
from scipy.sparse.linalg import eigsh
from scipy.sparse import csr_matrix
from scipy.special import softmax


def merge(x, membership, k):
    """Agglomerate small groups using their coverage-weighted allele deviations."""
    n = membership.max()+1
    weight = np.bincount(membership)
    sums = np.zeros((n,x.shape[1]),dtype='f')
    np.add.at(sums,membership,x)
    gram = sums @ sums.T
    # Center correlations cancel missing coordinates. Update only affected entries.
    for _ in range(n-k):
        scale = 1/np.sqrt(np.maximum(gram.diagonal(),1.e-8))
        corr = gram*scale[:,None]*scale
        np.fill_diagonal(corr,-np.inf)
        i,j = divmod(int(corr.argmax()),n)
        old = gram[i,i]+gram[j,j]+2*gram[i,j]
        gram[i] += gram[j]
        gram[:,i] = gram[i]
        gram[i,i] = old
        gram[j] = 0
        gram[:,j] = 0
        weight[i] += weight[j]
        weight[j] = 0
        membership[membership==j] = i
    return np.unique(membership,return_inverse=True)[1]


def initialize(alt, ref, k, freq, het, ambient, rho, rate):
    if k<=2:
        return np.full((k,len(freq)),.5), np.ones(len(alt)), np.zeros(k)
    d = alt.astype('f')+ref
    mu = (alt.sum(0)+1)/(d.sum(0)+2)
    x = (alt-d*mu)/np.sqrt(np.maximum(d,1)*(.08+mu*(1-mu)))
    x = (x/np.linalg.norm(x,axis=1,keepdims=True).clip(.001)).astype('f')
    gram = x @ x.T
    np.fill_diagonal(gram,0.)
    # Upweight consistent neighbors without eliminating sparse cells.
    affinity = np.maximum(gram,0)**2
    scale = 1/np.sqrt(affinity.sum(1).clip(.001))
    affinity *= scale[:,None]*scale
    _, v = eigsh(affinity,k=k,which='LA',v0=np.ones(len(x),'f'),tol=1.e-5)
    z = v[:,:-1]
    z = z/np.linalg.norm(z,axis=1,keepdims=True).clip(.0001)
    tree = linkage(z,method='ward')
    groups = fcluster(tree,10*k,criterion='maxclust')-1
    assignment = merge(x,groups,k)
    a,r = csr_matrix(alt,dtype=float),csr_matrix(ref,dtype=float)
    w = np.eye(k)[assignment]
    def center(w):
        return (a.T.dot(w).T+2*mu)/((a.T.dot(w)+r.T.dot(w)).T+2)
    def score(c):
        return a.dot(np.log(c).T) + r.dot(np.log1p(-c).T)
    c = center(w)
    for temp in (2.5,1.5,1.,1.):
        ll = score(c)
        w = softmax(ll/temp,axis=1)
        c = center(w)
    # Detect merged subpopulations by excess residual covariance within a
    # provisional donor. Test candidate splits against the evidence for
    # all three diploid states, integrating missing coordinates out.
    locks = np.zeros(k)
    from scipy.special import logsumexp
    pred = .009+.982*((1-rho)*np.array([het*0,het,het*0+1])+rho*ambient)
    prior = np.log(np.array([(1-freq)**2,2*freq*(1-freq),freq**2]))
    def integrated(idx):
        a0 = alt[idx].sum(0)
        r0 = ref[idx].sum(0)
        return logsumexp(prior+a0*np.log(pred)+r0*np.log1p(-pred),axis=0).sum()
    for step in range(3):
        ll = score(c)
        label = ll.argmax(1)
        size = np.bincount(label,minlength=k)
        proposals = []
        for h in range(k):
            idx = np.flatnonzero(label==h)
            if len(idx) < .90*len(x)/k:
                continue
            da = d[idx]
            delta = (alt[idx]-da*c[h])/np.sqrt(da.clip(1))
            cov = delta@delta.T
            np.fill_diagonal(cov,0.)
            pc = np.linalg.eigh(cov)[1][:,-1]
            side = pc>0
            left,right = idx[side],idx[~side]
            gain = integrated(left)+integrated(right)-integrated(idx)
            if gain>15:
                proposals.append((gain,h,left,right))
        if not proposals:
            break
        # A redundant center has little unique predictive support.
        gap = -np.diff(np.sort(ll,axis=1)[:,::-1][:,:2],axis=1).ravel()
        value = np.bincount(label,weights=(gap-10).clip(0,30),minlength=k)
        protected = {p[1] for p in proposals}
        available = [h for h in np.argsort(value) if h not in protected]
        touched = []
        for (gain,h,left,right),bad in zip(sorted(proposals,reverse=True),available):
            if value[bad]>len(x)/k*6:
                break
            for j,idx in [(h,left),(bad,right)]:
                c[j] = (alt[idx].sum(0)+2*mu)/(d[idx].sum(0)+2)
                touched.append(j)
        if not touched:
            break
        good = [h for h in range(k) if h not in touched]
        for temp in (2.,1.,1.,1.):
            cand = center(softmax(score(c)/temp,axis=1))
            cand[good] = c[good]
            c = cand

    ll = score(c)
    best = ll.argmax(1)
    gap = -np.diff(np.sort(ll,axis=1)[:,::-1][:,:2],axis=1).ravel()
    size = np.bincount(best,minlength=k)
    confident = np.bincount(best,weights=gap.clip(0,50),minlength=k)
    locks[np.argsort(-confident/np.sqrt(1+size))[:k//2]] = 1
    # Compare a droplet to a blended profile to flag mixtures.
    weight = np.ones(len(alt))
    if rate>0:
        order = np.argsort(-ll,axis=1)[:,:4]
        i,j = np.nonzero(d)
        primary = c[order[i,0],j]
        def evidence(p):
            return np.bincount(i,alt[i,j]*np.log(p)+ref[i,j]*np.log1p(-p),minlength=len(d))
        pair = np.maximum.reduce([evidence((primary+c[order[i,h],j])/2) for h in range(1,4)])
        diff = pair-ll.max(1)
        weight = 1/(1+np.exp((diff-np.quantile(diff,1-rate))/.7))
    return np.clip(c,.002,.998),weight,locks
