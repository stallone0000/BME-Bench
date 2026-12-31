import numpy as np
from separate_assignment import decode_clusters
from separate_geometry import restore

def reconstruct(scan):
    angle = np.linspace(0,2*np.pi,1601,dtype='float32')[:,None]*2**np.arange(6)
    lookup = np.stack([np.sin(angle),np.cos(angle)],axis=-1).reshape(1601,-1)
    xy = (np.argmax(scan['pos'].reshape(-1,12)@lookup.T,axis=1).reshape(scan['pos'].shape[:-1]+(2,))-800)*.1
    p,w = decode_clusters(scan,xy)
    mass = w.sum(-1)
    r = np.searchsorted(np.flatnonzero(scan['degree']),p[1:])
    pooled = dict(mass=mass)
    for key,data in [('xy',xy),('bend',scan['bend']),('logr',scan['logr'])]:
        pooled[key]=np.einsum('evs,evs...->ev...',w/mass[...,None],data[r])
    node,samples = restore(scan,p,pooled)
    return p,np.concatenate([node[p[1:],None], samples, node[1:,None]],axis=1)
