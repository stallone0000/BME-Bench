"""Serial Q1 sheet operators. Vectors use (degree of freedom, experiment)."""
import ctypes as c
import numpy as np
import scipy.sparse as sp

native = c.CDLL('/opt/sheet.so')


def groups(n):
    indices = np.empty(n*n, dtype=np.int32)
    native.labels(n, c.c_void_p(indices.ctypes.data))
    return indices


def reaction(u,w,dt):
    u,w = map(np.ascontiguousarray,(u,w))
    if u.shape != w.shape or u.dtype != np.float64 or w.dtype != np.float64:
        raise ValueError("expected matching float64 arrays")
    q,i = np.empty_like(u),np.empty_like(u)
    native.ionic(u.size,c.c_double(dt),*(c.c_void_p(x.ctypes.data) for x in (u,w,q,i)))
    return q,i


def operators(n,rx,ry):
    """Dimensionless mass and implicit left side, with directional diffusion numbers."""
    m = np.array([[2.,1.],[1.,2.]])/6
    g = np.array([-1.,1.])
    jump = np.array([0.,1.,-1.,0.])
    flux = np.tile(g,2)*.5
    face = 2*np.outer(jump,jump)-np.outer(jump,flux)-np.outer(flux,jump)
    cell = np.outer(g,g)
    mass = sp.kron(sp.eye(n*n),np.kron(m,m),format='csr')
    a = mass + sp.kron(sp.eye(n*n),rx*np.kron(m,cell)+ry*np.kron(cell,m))
    ids = np.arange(n*n).reshape(n,n)
    for coeff, pairs, local in (
        (rx, (ids[:,:-1],ids[:,1:]),np.kron(m,face).reshape(2,2,2,2,2,2).transpose(1,0,2,4,3,5).reshape(8,8)),
        (ry, (ids[:-1],ids[1:]),np.kron(face,m))):
        ij = (4*np.stack(pairs,axis=-1).reshape(-1,2,1)+np.arange(4)).reshape(-1,8)
        rows,cols,vals = np.broadcast_arrays(ij[:,:,None],ij[:,None,:],local*coeff)
        a += sp.coo_matrix((vals.ravel(),(rows.ravel(),cols.ravel())),shape=a.shape)
    return mass,a.tocsr()


def camera(n,blur):
    x=np.arange(n)
    k=np.exp(-.5*((x[:,None]-x)/blur)**2)
    k/=k.sum(axis=1,keepdims=True)
    return np.kron(k,k)
