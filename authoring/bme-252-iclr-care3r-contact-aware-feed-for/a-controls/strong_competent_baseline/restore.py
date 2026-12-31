from scipy.ndimage import gaussian_filter1d
from scipy.signal import savgol_filter


def restore(c):
    y,x = np.indices((80,96))
    b=[]
    for tip,m,d in zip(c['tip'],c['mask'],c['depth']):
        u,v=(x-tip[0])/16,(y-tip[1])/16
        take=(m==0)&(d>0)&(u*u+v*v<1.8**2)
        u,v=u[take],v[take]
        A=np.stack([1+0*u,u,v,u*u,u*v,v*v],1)
        z=d[take]
        w=np.ones(len(z))
        for _ in range(6):
            B=A.T*w
            p=np.linalg.solve(B@A,B@z)
            w=1/np.maximum(1,abs(A@p-z)/.26)
        b.append(p)
    k=c['gauge']>0
    t=np.arange(len(k))
    gauge=np.interp(t,t[k],c['gauge'][k])
    return savgol_filter(b,min(5,len(b)),2,axis=0), c['ranges']*9.2/gaussian_filter1d(gauge,1)[:,None]
