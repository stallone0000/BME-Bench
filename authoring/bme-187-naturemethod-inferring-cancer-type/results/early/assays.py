"""Independent forward model for coupled origin and seeding assays."""
import numpy as np
import itertools

def origin_codes(z,k,seed):
    # Split on individual clone-site indicators, conditional on the seed panel.
    code=seed.astype(int)
    for depth in (3,4):
        groups=np.eye(2**depth,dtype=np.int64)[code]
        feats=(z[:,:,None]==np.arange(k)).reshape(len(z),-1)
        ones=groups.T @ feats
        score=(ones*(groups.sum(0)[:,None]-ones)).sum(0)
        code=2*code+feats[:,score.argmax()]
    return code

def forward():
    rows=[]
    weights=[]
    for t in range(6):
        for ys in itertools.product((0,1),repeat=t):
            row=[]
            for code in range(32):
                a,b,c,d,e=map(int,format(code,'05b'))
                y1,y2=(ys+(0,0))[:2]
                order=[a,e if y1 else d,c if y2 else b,d if y1 else e,b if y2 else c]
                intact,damaged,reserve=.72,.28,1.
                for truth,y in zip(order,ys):
                    p=reserve*(.97 if truth else .025)
                    q=reserve*(.58 if truth else .10)
                    intact*=p if y else 1-p
                    damaged*=q if y else 1-q
                    loss=intact*(.16 if y else .025)
                    intact-=loss
                    damaged+=loss
                    reserve*=(.80 if y else .98)*(.94 if truth else 1.)
                row.append(intact+damaged)
            rows.append(row)
            weights.append(1./(6*2**t))
    return np.array(rows),np.array(weights)

L,W=forward()

def errors(info,code,q,b):
    z=info['z']
    h,n=z.shape
    k=info['K']
    seed=((info['sm'][:,None]>>np.arange(n))&1)
    carrier=np.zeros((h,n,k),dtype=np.int16)
    for child,parent in enumerate(info['parent'][1:],1):
        carrier[:,parent]+=((z[:,child,None]==np.arange(k)) & (z[:,child,None]!=z[:,parent,None]))
    for p,s in info['wits']:
        carrier[:,p,s]+=z[:,p]!=s
    origin=z[:,:,None]==np.arange(k)
    route=origin.transpose(0,2,1).astype(np.int16)@carrier
    membership=np.eye(32)[code]
    def conditional(w):
        R=L/(L@(w@membership))[:,None]
        return (R@membership.T)*w
    diff=(conditional(b)-conditional(q))*np.sqrt(W[:,None])
    # Breadth-first numbering makes the positive child of y index 2*y+2.
    def forecast(w):
        prob=L@(w@membership)
        return np.log(prob[4:63:2]/prob[3:62:2])
    prediction=np.sqrt(1.5*W[1:31]@(forecast(q)-forecast(b))**2)
    return np.r_[[np.linalg.norm(diff@f.reshape(h,-1))/np.sqrt(d)
                     for f,d in [(origin,n),(seed,n),(route,k),(carrier,n),(membership,1)]],prediction]
