import numpy as np
from scipy.spatial import cKDTree
from phantoms import render

def rms(x):
    return np.sqrt(np.mean(x**2))


def cloud(d,k):
    y,x = np.nonzero(d)
    return np.c_[(x-k[0,2])/k[0,0],(y-k[1,2])/k[1,1],np.ones(len(y))]*d[y,x,None]


def evaluate(raw,truth,pred):
    v,f,k = raw['V'],raw['F'],raw['K']
    rot,tr,gt,d0,scale = truth
    (_,ri,ti),(s,r,p) = pred
    init = np.linalg.norm(v@(ri-rot).T+(ti-tr),axis=1)
    prev,now = (v@r.T)[f],p[f]
    def normal(q):
        a,b,c = q.transpose(1,0,2)
        return np.cross(b-a,c-a)
    a,b = normal(prev),normal(now)
    cosine = ((a*b).sum(1)/(np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1))).min()
    edges = np.unique(np.sort(f[:,[[0,1],[1,2],[2,0]]].reshape(-1,2),axis=1),axis=0)
    def lengths(x):
        return np.linalg.norm(x[edges[:,0]]-x[edges[:,1]],axis=1)
    ratio = lengths(p)/lengths(v)
    safety = [p[:,2].min(),cosine,ratio.min(),ratio.max()]
    if p[:,2].min()<=1:
        raise ValueError('behind camera')
    d1 = render(p,f,k,d0.shape)[0]
    u,w = cloud(d0,k),cloud(d1,k)
    if not len(w):
        raise ValueError('empty mask')
    cd = np.sqrt(.5*(rms(cKDTree(u).query(w)[0])**2+rms(cKDTree(w).query(u)[0])**2))
    dice = 1-2*((d0>0)&(d1>0)).sum()/(len(u)+len(w))
    metrics = [rms(init), np.percentile(np.linalg.norm(p-gt,axis=1),95),cd,100*dice,
               100*rms(ratio-lengths(gt)/lengths(v)),100*abs(s/scale-1)]
    return metrics,safety
