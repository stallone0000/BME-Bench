import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter

def basis(s):
    return np.stack([s*0+1,s,s*s,1-np.exp(-s/.12)],-1)

def profile(c, coeff, ranges, rows):
    n=len(rows)
    fit=[]
    for a,b,m,d in zip(c['tip'],c['shaft'],c['mask'],c['depth']):
        y,x=np.where((m==1)&(d>0))
        uv=np.stack([x,y],1)-a
        s=uv@(b-a)/np.sum((b-a)**2)
        X=basis(s)
        z=d[y,x]
        w=np.ones(len(z))
        for _ in range(6):
            W=X.T*w
            beta=np.linalg.solve(W@X+np.diag([0,.4,.3,.16]),W@z+[0,-2.4,0,0])
            w=1/np.maximum(1,abs(X@beta-z)/.30)
        fit.append(beta)
    fit=np.array(fit)
    raw=fit@basis(np.array([0.,.08,.2,.4,.7,1.])).T
    for i,r in enumerate(rows):
        g=r['d_perp_frame']
        if g is None:
            g=(r['intercept']-raw[i,0])*r['projection']
        raw[i]+=r['intercept']-np.clip(g,0.,5.)/r['projection']-raw[i,0]
    return raw
