"""Shared recursive decoder. Only inference and vessel are extension points."""
import numpy as np
from core import make_position_lookup, DecodedNode, DecodedTree, DecodedTreeShape, make_branches_single, make_parents_single
import inference
import vessel

CONFIG = dict(pos_octaves=[1,2,4,8,16,32], posdims=2, domain=(-80.,80.))
GRID = make_position_lookup(CONFIG, infer_node_config=dict(grid_size=1601))


def invert(features):
    # Batched nearest-grid version of decode_slot_positions.
    flat = features.reshape(-1,12)
    idx = np.concatenate([(block @ GRID.T).argmax(1) for block in np.array_split(flat, max(1,len(flat)//256))])
    return (idx.reshape(features.shape[:-1]+(2,)) - 800) * .1


def check(x, shape):
    a = np.asarray(x)
    if a.shape != shape or a.dtype.kind not in 'fiu' or not np.isfinite(a).all():
        raise ValueError("bad array", a.shape, shape)
    return a.astype(float)


def reconstruct(scan):
    n = len(scan['degree'])
    d = scan['degree'].copy()
    active = np.flatnonzero(d)
    xy = invert(scan['pos'])
    p, w = inference.decode_clusters(scan, xy)
    p = check(p,(n,)); assert (p == p.astype(int)).all() and p[0] == -1
    p = p.astype(int)
    assert np.all((p[1:]>=0)&(p[1:]<n)) and np.array_equal(np.bincount(p[1:],minlength=n),d)
    w = check(w,(n-1,5,32))
    assert (w>=0).all() and (w<=1).all()
    mass = w.sum(-1)
    assert ((mass>=2).sum(1)>=3).all() and ((mass==0)|(mass>=2)).all()
    rows = np.searchsorted(active,p[1:])
    totals = np.zeros_like(xy[...,0])
    np.add.at(totals,rows,w)
    assert (totals<=1+1e-8).all()
    fields = ('pos','top','bend','logr')
    meta = {k:v for k,v in scan.items() if k not in fields}
    pooled = {'mass':mass}
    for name, data in [('xy',xy),('bend',scan['bend']),('logr',scan['logr']),('top',scan['top'])]:
        pooled[name] = np.einsum('evs,evs...->ev...', w/np.maximum(mass,1)[...,None], data[rows])
    nodes, interior = vessel.restore(meta,p.copy(),pooled)
    nodes = check(nodes,(n,4))
    interior = check(interior,(n-1,15,4))
    def node(i,depth):
        return DecodedNode(nodes[i,:3], depth, int(d[i]), int(i), nodes[i,3])
    tree = DecodedTree(DecodedTreeShape(n,2,n-1,n,n,3),True,node(0,0))
    children = np.full((n,2),-1,int)
    curves = np.empty((n-1,17,4))
    q = tree.select_incomplete_node_idx()
    while q is not None:
        parent = tree.get_node(q)
        for k,i in enumerate(np.flatnonzero(p==q)):
            parent.edge_indices.append(tree.count_edges())
            parent.child_nodes.append(node(i,parent.depth+1))
            children[q,k] = i
            curves[i-1] = np.vstack((nodes[q],interior[i-1],nodes[i]))
        q = tree.select_incomplete_node_idx()
    assert tree.count_nodes()==n and tree.count_edges()==n-1
    incidence = make_parents_single(children,np.ones(n))
    paths, mask = make_branches_single(children,np.ones(n),np.arange(n)==0,n,n)
    assert len(np.unique(paths[paths>=0]))==n
    return incidence,curves
