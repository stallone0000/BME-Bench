import numpy as np
from numpy.linalg import norm

limits = {
    "Kernel": (0.0151, 0.0182),
    "Fields": (0.00223, 0.00246),
    "Sensitivity": (0.000755, 0.000915),
    "Delivery": (0.00089, 0.00111),
    "Target": (0.0159, 0.0181),
    "Burden": (0.548, 0.555),
}


def tail(y,v):
    order = np.argsort(-y)
    w = v[order]
    size = v.sum()*.1
    taken = np.minimum(w,np.maximum(0,size-np.r_[0,w.cumsum()[:-1]]))
    return taken@y[order]/size


def banks(c,z):
    b,h,w = c['shape']
    y,s = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    p = np.stack([np.ones_like(s),np.exp(-1.8*(s*s+y*y)),s,y],-1).reshape(h*w,4)
    P = np.kron(np.eye(b),p/norm(p,axis=0))
    G = []
    for j in range(4):
        v = c['cc']*(c['region']==j)
        center = v@c['xyz']/v.sum()
        G.extend([v,*((c['xyz']-center).T*v)])
    G = np.stack(G,1)
    Z = np.vstack([
                       np.eye(b).repeat(h*w,axis=1)*t for t in z])
    return P,G/norm(G,axis=0),Z.T


def evaluate(c,A,B,x,z,d,e):
    bad = []
    def check(ok,name):
        if not ok:
            bad.append(name)
    u = c['rx']/c['fractions']
    g = c['region']
    eps = 1e-7
    q = (x/u).reshape((-1,*c['shape']))
    check(x.min()>=0 and x.max()<=c['cap'] and (x.max(1)>0).all(),'command')
    sweep = np.maximum(np.diff(q,axis=3,prepend=0.),0).sum(3)
    check((sweep<=c['windows'][:,:,None]+eps).all(),'sweep')
    check(e.min()>=-eps,'negative')
    for label,path in [('full',d),('model',e)]:
        avg = path.mean(0)
        check(path.max()<=1.28+eps,label+' peak')
        check((avg<=c['max_gy'][g]/c['rx']+eps).all(),label+' maximum')
        for j,a in enumerate(c['ab']):
            mask = g==j+1
            v = c['cc'][mask]
            bio = (path[:,mask]*(a+u*path[:,mask])).mean(0)/(a+u)
            check(tail(bio,v)<=c['hot'][j]+eps,f'{label} hot {j+1}')
            check(v@avg[mask]/v.sum()<=c['mean_gy'][j]/c['rx']+eps,f'{label} mean {j+1}')
    target = d[:,g==0]
    D = target.mean(0)
    check(D.min()>=.90 and 20*(D>=.95).sum()>=19*D.size,'coverage')
    check((d.max(1)>0).all(),'zero dose')
    P,G,Z = banks(c,z/u)
    E = A-B
    values = [norm(E)/norm(A),norm(E@P)/norm(A@P),norm(E.T@G)/norm(A.T@G),
              norm(E@Z)/norm(A@Z) if norm(A@Z)>0 else None,
              np.sqrt(np.mean((D-1)**2)+.05*target.var(1).mean()+.002*np.mean((target-1)**2)),
              np.sqrt(sum(w*np.mean(d[:,g==j]**2) for j,w in enumerate([0,.40,.32,.28]) if j)
                      +1.2*np.mean(np.diff(q,axis=3)**2)+.8*np.mean(np.diff(q,axis=2)**2))]
    return dict(zip(limits,values)),bad
