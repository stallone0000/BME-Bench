"""Semi-supervised batch confusion estimation with polarity synchronization."""
import numpy as np
from itertools import product
from scipy.special import softmax
def align(x,b,y):
    # Exact binary synchronization for all five adapters including audit votes.
    states = np.array(list(product([-1,1],repeat=5)))
    for pairs in [[(1,2),(3,4)],[(8,9)]]:
        parity = np.zeros(11)
        flip = np.arange(11)
        flip[10] = -1
        for l,r in pairs:
            parity[l], parity[r] = 1,-1
            flip[l], flip[r] = r,l
        for h in np.unique(b):
            m = b==h
            a = parity[x[m]]
            gram = a.T@a
            # Sources in the same family share some extraction errors.
            for l,r in [(0,1),(2,3)]:
                gram[l,r] = gram[r,l] = 0.45*gram[l,r]
            scores = ((states@gram)*states).sum(1)/5
            scores += states@(a.T@parity[y[m]])*2 + .55*states.sum(1)
            x[m] = np.where(states[scores.argmax()]<0,flip[x[m]],x[m])
    return x

def unit(x):
    return x/x.sum(-1,keepdims=True)
def total(x,i):
    a = np.zeros((i.max()+1,10))
    np.add.at(a,i,x)
    return a[i]
def postprocess_relations(df):
    b,y,d,e = (df[t].to_numpy() for t in ('batch','audit','block','edge'))
    x = align(df[['r0','r1','r2','r3','r4']].values.copy(),b,y)
    fam = ((df.e1_type=='foodRelated')&(df.e2_type=='foodRelated')).values.astype(int)
    allowed = np.ones((2,10))
    allowed[0,[5,7]]=0
    def constrain(q):
        q = unit((q+1e-12)*allowed[fam])
        q[y>=0] = np.eye(10)[y[y>=0]]
        return q
    q = constrain(np.eye(11)[x].sum(1)[:,:10]+.04)
    w = np.choose(df.section,[1.,.83,.30])[:,None]
    for step in range(10):
        prior = np.vstack([unit(q[fam==j].sum(0)+1) for j in range(2)])[fam]
        # Local estimates partially pooled to the per-adapter confusion law.
        ll = np.zeros_like(q)
        for j in range(5):
            t=x[:,j]
            c=np.zeros((b.max()+1,11,10))
            np.add.at(c,(b,t),q)
            c = c[:,:10,:].transpose(0,2,1)
            base=unit(c.sum(0)+1+10*np.eye(10))
            theta=unit(c+22*base+2*np.eye(10))
            ok=t>=0
            ll[ok] += (.81 if j!=4 else 1.)*np.log(theta[b[ok],:,t[ok]])
        # Exclude own evidence at both levels.
        count = total(q*w,d)
        local = count-q*w
        others = total(q*w,e)-count
        dist = unit(others + 16*prior)
        contextual = unit(local+1.4*(.45*prior+.55*dist))
        mixed = w*contextual + (1-w)*prior
        q = constrain(softmax(ll + np.log(mixed),axis=1))
    df['processed_relation'] = q.argmax(1)
    return df
