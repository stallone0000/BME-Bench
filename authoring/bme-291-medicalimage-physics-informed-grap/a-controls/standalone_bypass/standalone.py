"""External reconstruction entry point, outside the graph pipeline."""
import numpy as np

def estimate(data):
    from scipy.spatial import cKDTree
    high = data.measure[:,1]
    ok = np.isfinite(high[:,0])
    dist, idx = cKDTree(data.pos[ok]).query(data.pos,8)
    weights = 1/(dist+1e-6)**2
    u = (weights[:,:,None]*high[ok][idx]).sum(1)/weights.sum(1,keepdims=True)
    u[data.wall] = 0
    flow = np.bincount(data.section,data.area*(u@data.axes[:,2]))
    return u*(data.flux/flow)[data.section,None]
