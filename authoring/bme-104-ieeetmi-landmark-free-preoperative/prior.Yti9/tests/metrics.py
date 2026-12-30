import numpy as np
from scipy.spatial import cKDTree
from acquisitions import render

limits = np.array([
    [3.25, 0.69, 0.365, 0.071, 0.555, 0.1],
    [4.4, 1.3, 0.495, 0.098, 0.945, 0.174],
    [7.0, 1.87, 0.82, 0.154, 1.13, 0.246],
])
norm=lambda x: np.linalg.norm(x,axis=-1)
rms=lambda x: np.sqrt(np.mean(x*x))

def measure(raw,truth,packed):
    R,T,P,s,Z=truth
    (_,r0,t0),(scale,r,p)=packed
    V,F,K=map(raw.get,('V','F','K'))
    a,b=np.unique(np.sort(np.concatenate([F[:,[0,1]],F[:,[1,2]],F[:,[2,0]]]),axis=1),axis=0).T
    lengths=lambda x:norm(x[a]-x[b])
    def normals(x):
        i,j,k=x[F.T]
        return np.cross(j-i,k-i)
    n,m=normals(V)@r.T,normals(p)
    if not (np.isfinite(p).all() and p[:,2].min()>=105 and (norm(m)>0).all()
            and ((n*m).sum(1)>=.59*norm(n)*norm(m)).all()):
        raise ValueError('depth or face safety')
    ratio=lengths(p)/lengths(V)
    if ratio.min()<.52 or ratio.max()>1.64:
        raise ValueError('edge safety')
    z=render(p,F,K)[0]
    if not z.any(): raise ValueError('empty')
    def cloud(d):
        y,x=np.nonzero(d)
        return np.c_[(x-K[0,2])/K[0,0],(y-K[1,2])/K[1,1],np.ones(len(y))]*d[y,x,None]
    u,v=cloud(z),cloud(Z)
    mse=lambda i,j:np.mean(cKDTree(j).query(i)[0]**2)
    return np.array([rms(norm(V@r0.T+t0-(V@R.T+T))),np.quantile(norm(p-P),.95),
                     np.sqrt((mse(u,v)+mse(v,u))/2),100*(1-2*np.count_nonzero((z>0)&(Z>0))/(len(u)+len(v))),
                     100*rms((lengths(p)-lengths(P))/lengths(V)),100*abs(scale/s-1)])
