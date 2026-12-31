#!/bin/bash
set -eu
cd /workspace
module=surface_mesh_analysis/registration.py
sed -i '/^def initialize(/,$d' "$module"
cat >> "$module" <<'PY'
def initialize(md, faces, uv, candidates, covariance, ids, anchors):
    # Embed large-scale planar motion and shorter-range bending separately.
    x,y = uv.T-.5
    polynomial = np.c_[np.ones(len(x)),x,y,x*y,x*x,y*y]
    delta = (uv[:,None]-uv)/[1,1.36]
    d2 = np.sum(delta**2,axis=-1)
    broad = np.exp(-d2/(2*.29**2))
    fine = np.exp(-d2/(2*.135**2))
    kernel = (polynomial*[30,55,55,8,6,6])@polynomial.T
    xy = modes(kernel+.45*broad+.005*fine,45)
    z = modes(2*kernel+2*broad+.10*fine,72)
    model = Model(xy,z,md,candidates,covariance,ids,anchors)
    # Diffuse start from robust central tendency, with independently traced anchors.
    p = np.broadcast_to(np.eye(3)*1.3,covariance.shape).copy()
    est = model.solve(p,np.median(candidates,axis=1))
    for tau in [.45,.29,.19,.13,.09,.07,.06]:
        est = model.update(est,tau)
    return est, model


def modes(kernel, count):
    val, vec = np.linalg.eigh(kernel)
    return vec[:,-count:]*np.sqrt(np.maximum(val[-count:],0))


class Model:
    def __init__(self, xy, z, md, candidates, covariance, ids, anchors):
        self.base = md.copy()
        self.base[:,2] = 0
        self.B = np.zeros((len(md),3,2*xy.shape[1]+z.shape[1]))
        m = xy.shape[1]
        self.B[:,0,:m] = self.B[:,1,m:2*m] = xy
        self.B[:,2,2*m:] = z
        self.ids, self.anchors = ids, anchors
        self.c, self.cov = candidates, covariance

    def solve(self, precision, obs, plane=None):
        from scipy.linalg import solve
        b = self.B
        k = b.shape[2]
        weighted = (precision@b).reshape(-1,k)
        system = weighted.T@b.reshape(-1,k) + np.eye(k)
        rhs = weighted.T@(obs-self.base).ravel()
        anchor = b[self.ids].reshape(-1,k)
        system += anchor.T@anchor/.08**2
        rhs += anchor.T@(self.anchors-self.base[self.ids]).ravel()/.08**2
        if plane is not None:
            n, h, w = plane
            proj = (n[:,None,:]@b)[:,0]
            system += (proj.T*w)@proj
            rhs += (proj.T*w)@(h-np.sum(n*self.base,1))
        coef = solve(system,rhs,assume_a='pos',check_finite=False)
        return self.base + b@coef

    def update(self, est, tau, plane=None):
        cov = self.cov + np.eye(3)*tau**2
        inv = np.linalg.inv(cov)
        delta = self.c-est[:,None]
        mahal = np.sum((delta@inv)*delta,axis=2)
        like = np.exp(-.5*mahal)
        total = like.sum(1)
        bg = .038*np.sqrt(np.linalg.det(cov)*(2*np.pi)**3)
        confidence = total/(total+bg)
        obs = np.sum(like[:,:,None]*self.c,axis=1)/np.maximum(total[:,None],1.e-25)
        return self.solve(inv*confidence[:,None,None],obs,plane)


def patch_fit(est, cloud, mass):
    # Estimate a local curved graph with heteroscedastic extrapolation error.
    d = cloud-est[:,None]
    x,y,z = d.transpose(2,0,1)
    A = np.stack([np.ones_like(x),x,y,x*x,x*y,y*y],axis=2)
    prior = np.diag([.002,.006,.006,.29,.22,.29])
    base = (.45+mass)*np.exp(-.17*(x*x+y*y))
    w = base/(1+(z/1.1)**4)
    for scale in [.27,.135,.115,.115]:
        T = A.transpose(0,2,1)*w[:,None,:]
        inv = np.linalg.inv(T@A+prior)
        coef = (inv@(T@z[:,:,None]))[:,:,0]
        err = z-(A@coef[:,:,None])[:,:,0]
        w = base/(1+(err/scale)**4)
    n = np.c_[-coef[:,1:3],np.ones(len(est))]
    h = (n*est).sum(1)+coef[:,0]
    var = .0036*(.085+inv[:,0,0])*(n*n).sum(1)
    return n,h,1/var


def refine(md, faces, uv, candidates, covariance, ids, anchors, initial, state, patches, ownership):
    est = initial
    for tau in [.06,.045,.04,.04]:
        constraint = patch_fit(est,patches,ownership)
        est = state.update(est,tau,constraint)
    return np.asarray(est,dtype=np.float64)
PY
