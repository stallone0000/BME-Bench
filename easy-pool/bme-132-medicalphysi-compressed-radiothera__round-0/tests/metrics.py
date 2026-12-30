import numpy as np

limits = dict(kernel=(.0367,.0385), fields=(.0108,.0122), sensitivity=(.00351,.00405),
              discrepancy=(.000543,.000622), target=(.0466,.065), burden=(.402,.438))


def banks(c):
    b,h,w = c['shape']
    y,z = np.mgrid[-1:1:complex(h),-1:1:complex(w)]
    p = np.kron(np.eye(b),np.stack([np.ones_like(y),np.exp(-1.8*(z*z+y*y)),z,y]).reshape(4,-1).T)
    g = []
    for k in range(4):
        v = c['cc']*(c['region']==k)
        off = c['xyz']-np.average(c['xyz'],axis=0,weights=v)
        g.extend([v,*(v*off.T)])
    g = np.column_stack(g)
    return p/np.linalg.norm(p,axis=0),g/np.linalg.norm(g,axis=0)


def evaluate(c,A,S,H,W,x,lifted):
    R = c['rx']
    u = R/c['fractions']
    d,e = A@x/u, lifted/u
    masks = [c['region']==k for k in range(4)]
    t = d[masks[0]]
    checks = dict(fluence=(x.min()>=0 and 0<x.max()<=c['cap']),
                  floor=t.min()>=.75, coverage=10*sum(t>=.9)>=9*len(t), predicted=e.min()>=-1e-7)
    for name,a in [('full',d),('compressed',e)]:
        checks[name+'_max'] = np.all(a<=c['max_gy'][c['region']]/R+1e-7)
        for k in [1,2]:
            q = masks[k]
            checks[name+'_mean'+str(k)] = np.average(a[q],weights=c['cc'][q])<=c['mean_gy'][k-1]/R+1e-7
    P,G = banks(c)
    E = A-(S.toarray()+H@W)
    def ratio(a,b):
        return np.linalg.norm(a)/np.linalg.norm(b)
    X,Y = [np.mean(np.diff(x.reshape(c['shape'])/u,axis=j)**2) for j in (2,1)]
    m = [np.mean(d[q]**2) for q in masks[1:]]
    values = dict(kernel=ratio(E,A), fields=ratio(E@P,A@P), sensitivity=ratio(E.T@G,A.T@G),
                  target=np.sqrt(np.mean((t-1)**2)),
                  burden=np.sqrt(np.dot(m,[.4,.32,.28])+2*(.6*X+.4*Y)))
    if np.linalg.norm(d)>0:
        values['discrepancy'] = ratio(e-d,d)
    else:
        checks['zero_dose'] = False
    if not np.isfinite(list(values.values())).all() or not np.isfinite(e).all():
        raise ValueError('nonfinite')
    return {k:float(values[k]) for k in limits if k in values},[k for k,v in checks.items() if not v]
