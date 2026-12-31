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
    fit[:,1:]=gaussian_filter1d(fit[:,1:],1.45,axis=0)
    raw=fit@basis(np.array([0.,.08,.2,.4,.7,1.])).T
    # Robust global ray search, including the complementary branch.
    h=np.linspace(0,5,201)
    side=[]
    proj=np.array([r['projection'] for r in rows])
    intercept=np.array([r['intercept'] for r in rows])
    for i,(a,b,d) in enumerate(zip(c['tip'],coeff,ranges)):
        u,v=((c['anchors'][i]-a)/16).T
        z=b@np.stack([1+0*u,u,v,u*u,u*v,v*v])
        p=np.column_stack([(c['anchors'][i]-[47.5,39.5])/170,z*0+1])*z[:,None]
        ray=np.r_[(a-[47.5,39.5])/170,1.]
        tip=(intercept[i]-h/proj[i])[:,None]*ray
        err=np.linalg.norm(tip[:,None]-p,axis=-1)-d
        score=(np.log1p((err/.16)**2)*(d>0)).sum(1)
        side.append(h[np.argmin(score)] if (d>0).sum()>=3 else np.nan)
    side=np.asarray(side)
    blade=(intercept-raw[:,0])*proj
    k=np.isfinite(side)
    t=np.arange(n)
    bias=np.interp(t,t[k],((side-blade)/proj)[k])
    from scipy.ndimage import median_filter
    fused=blade+proj*gaussian_filter1d(median_filter(bias,5),1.5)
    weight=.70/(1+((side-fused)/.45)**2)
    gap=np.where(k,weight*side+(1-weight)*fused,fused)
    gap=np.clip(savgol_filter(gap,min(5,n),2),0.,5.)
    return raw-raw[:,:1]+(intercept-gap/proj)[:,None]
