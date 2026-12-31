"""Tiny schema exercise. No accuracy checks."""
from types import SimpleNamespace
import numpy as np
from scipy.spatial import cKDTree
from main import estimate

rng = np.random.default_rng(11)
a = np.tile(np.arange(8)*np.pi/4, 10)
section = np.repeat(np.arange(5),16)
wall = np.arange(len(a))%16 >= 8
uv = np.column_stack([np.cos(a),np.sin(a)])*np.where(wall,1.,.5)[:,None]
pos = np.c_[.003*uv,(section-2)*.001]
n = len(pos)
edges = np.stack([np.repeat(np.arange(n),13), cKDTree(pos).query(pos,14)[1][:,1:].ravel()])
obs = np.zeros((n,2,3))
obs[:,:,2] = .25
obs[wall] = np.nan
d = SimpleNamespace(pos=pos, edge_index=edges, wall=wall,normal=np.c_[uv*wall[:,None],np.zeros(n)],
    section=section,area=np.where(wall,0,np.pi*.003**2/8),axes=np.eye(3),uv=uv,
    radius=np.full(5,.003),slope=np.zeros_like(uv),z=(np.arange(5)-2)*.001, flux=np.pi*.003**2*.25,
    fold=np.repeat(np.arange(n)[:,None],2,axis=1),measure=obs,magnitude=np.where(np.isfinite(obs),1.,np.nan),high=1.5,slab=section//5,sigma=np.full(n,.02),gain=np.ones(n),venc=1.,
    static_pos=rng.normal(size=(40,3))*.005,static=np.zeros((40,3)))
for x,shape in zip(estimate(d),[(n,3),(n,),(n,3),(wall.sum(),3)],strict=True):
    assert x.shape==shape and np.isfinite(x).all()
print("interface OK")
