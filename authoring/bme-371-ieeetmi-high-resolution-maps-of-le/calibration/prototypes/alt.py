"""Subject-specific robust kernel reconstruction."""
import numpy as np
from scipy.spatial.distance import cdist
from scipy.sparse.linalg import cg, LinearOperator


def calculate_principal_strains_covariant(Gij, gij, basis):
    E = .5 * (gij[..., :2, :2] - Gij[..., :2, :2])
    dual = np.linalg.inv(basis)
    return dual @ E @ dual.swapaxes(-1, -2)


def prior(x, f, atlas):
    # Spatial smoothness on the chamber and a periodic temporal residual
    # pinned to zero at the ECG trigger.
    q = x-x.mean(0)
    q /= q.std(0)*np.sqrt(3)
    d2 = cdist(q,q,'sqeuclidean')
    space = .95*np.exp(-d2/.73) + (1-.95)*np.exp(-d2/.27)
    space -= space.mean(0)
    space -= space.mean(1)[:,None]
    i = np.arange(20)
    time = np.exp(-4.8*np.sin(np.pi*(i[:,None]-i)/20)**2)
    time = time-time[:1]-time[:,:1]+1
    pulse = np.linalg.norm(atlas.reshape(20,-1),axis=1)
    pulse /= pulse.max()
    rate = (np.roll(pulse,-1)-np.roll(pulse,1))*.5
    rate -= rate[0]
    late = np.exp(-.5*((i-15)/2.3)**2)
    time = (.43**2*np.outer(pulse,pulse)+.28*np.outer(rate,rate)
            +.003*time + .07*np.outer(late,late))
    s,U = np.linalg.eigh(space)
    t,V = np.linalg.eigh(time[1:,1:])
    return U,V,np.maximum(t[:,None]*s,0)


def reconstruct(case):
    atlas = case["atlas"]
    n = atlas.shape[1]
    h = case['direction']
    g = np.eye(case['group'].max()+1)[case['group']]
    y = case['y'] - np.einsum('tnki,tni->tnk',h,atlas)
    y[:,:,2] += np.einsum('tni,tni->tn',h[:,:,2],np.roll(atlas,1,axis=0))
    sigma = case["sigma"]
    inv = np.divide(1.,sigma,where=sigma>0,out=np.zeros_like(sigma))
    U,V,var = prior(case["points"]*case["spacing"],case["faces"],atlas)
    # Whiten with approximate posterior in the separable eigenbasis.
    scale = np.sqrt(var/(1+40*var))
    penalty = 1-40*scale**2
    def decode(z):
        a = z.reshape(19,n,3)*scale[:,:,None]
        a = (V@a.reshape(19,-1)).reshape(19,n,3)
        u = np.zeros_like(atlas)
        u[1:] = (U@a.transpose(1,0,2).reshape(n,-1)).reshape(n,19,3).transpose(1,0,2)
        return u
    def encode(u):
        a = U.T@u[1:].transpose(1,0,2).reshape(n,-1)
        a = V.T@a.reshape(n,19,3).transpose(1,0,2).reshape(19,-1)
        return (a.reshape(19,n,3)*scale[:,:,None]).ravel()
    def forward(u):
        m = np.einsum('tnki,tni->tnk',h,u)
        m[:,:,2] -= np.einsum('tni,tni->tn',h[:,:,2],np.roll(u,1,axis=0))
        return m
    def adj(m):
        b = np.einsum('tnki,tnk->tni',h,m)
        b -= np.roll(h[:,:,2]*m[:,:,2,None],-1,axis=0)
        return encode(b)
    def offsets(m):
        return (((w[:,:,:2]*m[:,:,:2]).sum(2)@g)/den)@g.T
    def weight(m):
        m = m.copy()
        m[:,:,:2] -= offsets(m)[:,:,None]
        return w*m
    def op(z):
        return adj(weight(forward(decode(z)))) + (penalty[:,:,None]*z.reshape(19,n,3)).ravel()

    z = np.zeros(19*n*3)
    w = inv**2
    den = w[:,:,:2].sum(2)@g+25
    for cutoff in [4.,2.7,2.4,2.4]:
        res = y-forward(decode(z))
        res[:,:,:2] -= offsets(res)[:,:,None]
        w = inv**2/(1+(res*inv/cutoff)**4)
        den = w[:,:,:2].sum(2)@g+25
        z,_ = cg(LinearOperator((z.size,z.size),matvec=op,dtype=float),adj(weight(y)),
                 x0=z,rtol=.00015,maxiter=35)
    u = decode(z)+atlas
    return (u-u.mean(1,keepdims=True))/case["spacing"]
