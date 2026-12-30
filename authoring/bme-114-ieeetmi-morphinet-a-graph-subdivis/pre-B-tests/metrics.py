import numpy as np
from scipy.spatial import ConvexHull
from model.geometry import rest_mesh

_, labels, low, high, edges, fine_edges = rest_mesh()
n = len(labels)-len(edges)
names = ['coarse', 'normal', 'tail', 'strain', 'jerk', 'pump']


def norm(x):
    return np.linalg.norm(x,axis=-1)


def area(x,f):
    a,b,c = (x[...,j,:] for j in f.T)
    return np.cross(b-a,c-a)


def safety(x,u,f):
    a = area(x,f)
    b = area(x+u,f)
    j = (a*b).sum(-1)/(a*a).sum(-1)
    return [j.min(), (norm(b)/norm(a)).max(), norm(u).max()]


def scores(data, truth, coarse, dense):
    x = data['xyz']
    delta = dense - truth
    a = norm(coarse-truth[:,:n])
    b = (delta * data['normal']).sum(-1)
    c = np.quantile(norm(delta),.95)
    i,j = fine_edges.T
    def lengths(y):
        return norm(y[...,i,:] - y[...,j,:])
    e = (lengths(x+dense)-lengths(x+truth))/lengths(x)
    g = np.diff(np.concatenate((np.zeros_like(delta[:1]),delta)),n=3,axis=0)
    def volume(y,k):
        return ConvexHull(y[labels==k]).volume
    ef = [100*abs(volume(x+dense[-1],k)-volume(x+truth[-1],k))/volume(x,k)
          for k in (0,1)]
    return np.array([np.sqrt(np.mean(a*a)),np.sqrt(np.mean(b*b)),c,
                     np.sqrt(np.mean(e*e)),np.sqrt(np.mean(norm(g)**2)),max(ef)])
