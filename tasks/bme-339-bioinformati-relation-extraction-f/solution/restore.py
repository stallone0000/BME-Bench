"""Batch calibration and two-level likelihood propagation for evidence synthesis."""
import numpy as np
from itertools import product
from scipy.special import softmax

I = np.eye(10)
CODES = np.array(list(product([-1,1],repeat=5)))

def norm(x):
    return x / x.sum(-1,keepdims=True)

def sums(x,index):
    out = np.zeros((index.max()+1,x.shape[1]))
    np.add.at(out,index,x)
    return out

def register(x, b, e, y, sec):
    # Synchronize within each archive, then resolve the remaining orientation
    # ambiguity using blinded cross-archive evidence for each concept pair.
    for pairs in [[(1,2),(3,4)],[(8,9)]]:
        axis = np.zeros(11)
        switch = np.arange(11)
        switch[-1] = -1
        for a,c in pairs:
            axis[a],axis[c] = 1,-1
            switch[a],switch[c] = c,a
        idx = [np.flatnonzero(b==h) for h in range(b.max()+1)]
        obs = axis[x]
        init, votes = [], np.zeros(len(x))
        for ids in idx:
            z = obs[ids]
            mat = z.T@z
            for j in (0,2):
                mat[j,j+1] = mat[j+1,j] = .35*mat[j,j+1]
            model = ((CODES@mat)*CODES).sum(1)*.13
            anchor = CODES@(z.T@axis[y[ids]])*1.6 + .49*CODES.sum(1)
            if len(pairs)==1:
                anchor -= .20*CODES@z[sec[ids]==2].sum(0)
            state = CODES[(model+anchor).argmax()]
            init.append((state,anchor[CODES.tolist().index(state.tolist())]))
            votes[ids] = np.clip(z@state/2,-1,1)
        weight = np.choose(sec,[1.,.78,.14])
        for _ in range(3):
            pool = sums((votes*weight)[:,None],e).ravel()
            for h,ids in enumerate(idx):
                old,base = init[h]
                local = np.bincount(e[ids],votes[ids]*weight[ids],minlength=len(pool))
                support = np.clip((pool-local)/14,-1,1)
                if base + .55*(local@support)<0:
                    votes[ids] *= -1
                    init[h] = -old,-base
        for (state,_),ids in zip(init,idx):
            x[ids] = np.where(state<0,switch[x[ids]],x[ids])
    return x

def propagate(ll, d, edge_of_doc, prior, section, carry):
    # Topical consistency is a mixture, not an assumption that all mentions
    # have identical truth. Compute cavity distributions on both levels.
    a = np.choose(section,[.90,.78,.23])[:,None]
    bg = np.where((section==2)[:,None],.53*prior+.47*I[9],prior)
    like = np.exp(ll-ll.max(1,keepdims=True))
    up = np.log(a*like+(1-a)*(like*bg).sum(1,keepdims=True))
    L = sums(up,d)
    v = softmax(L,axis=1)
    dp = sums(prior,d)
    dp = norm(dp)
    g = np.log(carry*v+(1-carry)*(v*dp).sum(1,keepdims=True))
    H = sums(g,edge_of_doc)
    context = softmax(H[edge_of_doc]-g+np.log(dp+1e-14),axis=1)
    log_doc = np.log(carry*context+(1-carry)*dp+1e-14)+L
    doc = softmax(log_doc[d]-up,axis=1)
    return norm(like*(a*doc+(1-a)*bg))

def estimate(q, b, x, previous):
    # Shrink the off-diagonal distribution more than accuracy, which varies
    # markedly across the ingestion batches. Exclude likely copied readings.
    par = []
    for j,t in enumerate(x.T):
        w=q
        if previous and j in (1,3):
            p = previous[j][b,:,t]
            copied = (t==x[:,j-1])[:,None]
            w = q*np.where(copied,p/(p+.29),1.)
        n = np.zeros((b.max()+1,10,11))
        np.add.at(n.transpose(0,2,1),(b,t),w)
        c = n[:,:,:10]
        pooled = norm(c.sum(0)+.12+3*I)
        accuracy = (c.diagonal(axis1=1,axis2=2).sum(1)+4)/(c.sum((1,2))+6)
        smoothed = norm(c+8*(accuracy[:,None,None]*I+(1-accuracy[:,None,None])*norm(pooled*(1-I)+.00001)))
        diag = np.diagonal(smoothed,axis1=1,axis2=2)[:,:,None]
        par.append(np.concatenate([diag*I+(1-diag)*norm((c+100*pooled)*(1-I)+.00001),
                                  np.ones((*diag.shape[:2],1))],axis=2))
    return par

def likelihood(par, x, b, y, permitted):
    ll = np.zeros_like(permitted)
    for j,t in enumerate(x.T):
        p = par[j][b,:,t]
        if j in (1,3):
            p = p+.29*((t>=0)&(t==x[:,j-1]))[:,None]
        ll += np.log(p)
    ll[permitted==0] = -1000
    ll[y>=0] = 1000*I[y[y>=0]]
    return ll

def postprocess_relations(df):
    b,y,d,e,s = [df[t].to_numpy() for t in ('batch','audit','block','edge','section')]
    edge_of_doc = np.empty(d.max()+1,int)
    edge_of_doc[d] = e
    x = register(df[['r0','r1','r2','r3','r4']].values.copy(),b,e,y,s)
    fam = ((df.e1_type=='foodRelated')&(df.e2_type=='foodRelated')).values.astype(int)
    permit=np.ones((2,10))
    permit[0,[5,7]]=0
    allowed = permit[fam]
    q = norm((np.eye(11)[x].sum(1)[:,:10]+.01)*allowed)
    q[y>=0] = I[y[y>=0]]
    par = []
    for it in range(8):
        par = estimate(q,b,x,par)
        ll = likelihood(par,x,b,y,allowed)
        prior = norm((sums(q*(s!=2)[:,None],fam)+2)*permit)[fam]
        q = propagate(ll,d,edge_of_doc,prior,s,.65 if it else .42)
    df['processed_relation'] = q.argmax(1)
    return df
