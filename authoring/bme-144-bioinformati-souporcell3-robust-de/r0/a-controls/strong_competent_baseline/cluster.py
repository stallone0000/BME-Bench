import numpy as np
from scipy.special import softmax,logsumexp
from scipy.sparse import csr_matrix
from scipy.sparse.linalg import eigsh
from scipy.cluster.hierarchy import linkage,fcluster
from scipy.cluster.vq import kmeans2

def initialize(alt,ref,k,freq,het,ambient,rho,rate):
    rng=np.random.default_rng(173)
    a,r=csr_matrix(alt,dtype=float),csr_matrix(ref,dtype=float)
    d=alt+ref
    mu=(alt.sum(0)+freq*2)/(d.sum(0)+2)
    x=(alt-d*mu)/np.sqrt(d.clip(1)*(.05+mu*(1-mu)))
    x=(x/np.linalg.norm(x,axis=1,keepdims=True).clip(.01)).astype('f')
    gram=x@x.T
    np.fill_diagonal(gram,0)
    affinity=np.maximum(gram,0)**2
    norm=1/np.sqrt(affinity.sum(1).clip(.01))
    affinity*=norm[:,None]*norm
    v=eigsh(affinity,k=k,which='LA',v0=rng.normal(size=len(x)).astype('f'),tol=1e-5)[1][:,:-1]
    z=v/np.linalg.norm(v,axis=1,keepdims=True).clip(.001)
    starts=[fcluster(linkage(z,method='ward'),k,criterion='maxclust')-1]
    starts.extend(kmeans2(z,k,iter=25,minit='++',seed=rng)[1] for _ in range(4))
    best=-np.inf
    for init in starts:
        w=np.eye(k)[init]
        for temp in (3.,2.,1.5,1.,1.,1.,1.,1.):
            at=a.T.dot(w).T
            rt=r.T.dot(w).T
            p=(at+2*mu)/(at+rt+2)
            ll=a.dot(np.log(p.T))+r.dot(np.log1p(-p.T))
            w=softmax(ll/temp,axis=1)
        objective=logsumexp(ll,axis=1).sum()
        if objective>best:
            best=objective
            keep=p,ll
    p,ll=keep
    i,j=np.triu_indices(k,1)
    # Full pair search with empirical discovery prior
    if rate:
        pair=.5*(p[i]+p[j])
        dual=a.dot(np.log(pair.T))+r.dot(np.log1p(-pair.T))
        advantage=logsumexp(dual,axis=1)-logsumexp(ll,axis=1)
        good=1/(1+np.exp(advantage-np.quantile(advantage,1-rate)))
    else:
        good=np.ones(len(d))
    conf=np.bincount(ll.argmax(1),weights=good,minlength=k)
    lock=np.zeros(k)
    lock[np.argsort(-conf)[:k//2]]=1
    return p.clip(.002,.998),good,lock
