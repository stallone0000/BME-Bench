#!/bin/bash
set -eu
cd /workspace
module=surface_mesh_analysis/registration.py
sed -i '/^def initialize(/,$d' "$module"
cat >> "$module" <<'PY'
def initialize(md, faces, uv, candidates, covariance, ids, anchors):
    # Smooth sign convention along scan, estimate secondary offset by consensus.
    axis = np.linalg.eigh(covariance)[1][:,:,-1]
    order = np.argsort(uv[:,0])
    for i,j in zip(order,order[1:]):
        if axis[i]@axis[j]<0:
            axis[j] *= -1
    bins = np.r_[np.arange(-1.8,-.59,.025),np.arange(.6,1.81,.025)]
    r = candidates[ids,None]-anchors[:,None,None]
    score = np.exp(-np.sum((r-bins[None,:,None,None]*axis[ids,None,None])**2,axis=3)/.09)
    shift = bins[np.argmax(score.sum((0,2)))]
    base = md.copy()
    base[:,2] = 0
    uv = uv*[1,.65]
    a = np.c_[np.ones(len(uv)),uv]
    d2 = np.sum((uv[:,None]-uv)**2,2)
    K = 30*a@a.T + np.exp(-d2/.145) + .043*np.exp(-d2/.036)
    val, U = np.linalg.eigh(K)
    B = U[:,-60:]*np.sqrt(val[-60:])
    def fit(obs,w):
        H = B.T*w
        return base+B@np.linalg.solve(H@B+np.eye(B.shape[1]),H@(obs-base))
    def assimilate(est, temp):
        nonlocal shift
        err = candidates-est[:,None]
        residual = err-shift*axis[:,None]
        v = .15**2+temp**2
        secondary = np.exp(-np.sum(residual**2,2)/(2*v))
        secondary /= secondary.sum(1,keepdims=True)+.003
        cov = covariance+np.eye(3)*temp**2
        direct = np.exp(-.5*np.sum((err@np.linalg.inv(cov))*err,axis=2))*(1-secondary)
        direct /= direct.sum(1,keepdims=True)+.025
        if temp<.23:
            shift += .7*np.sum(secondary*np.sum(residual*axis[:,None],2))/secondary.sum()
        wd = direct/(.245**2+temp**2)
        ws = secondary/v
        w = wd.sum(1)+ws.sum(1)+1.e-10
        b = np.sum((wd+ws)[:,:,None]*candidates-ws[:,:,None]*shift*axis[:,None],1)
        b[ids] += anchors/.08**2
        w[ids] += 1/.08**2
        return fit(b/w[:,None],w)
    z = np.median(candidates,axis=1)
    z[ids] = anchors
    w = np.full(len(uv),1.5)
    w[ids] = 130
    est = fit(z,w)
    for tau in [.38,.26,.19,.13,.09,.06,.04,.04,.04]:
        est = assimilate(est,tau)
    return est, (B,assimilate)


def refine(md, faces, uv, candidates, covariance, ids, anchors, initial, state, patches, ownership):
    # Re-estimate echo assignments after robust local surface projection.
    B, assimilate = state
    est = initial
    for _ in range(4):
        x,y,z = (patches-est[:,None]).transpose(2,0,1)
        design = np.stack((np.ones_like(x),x,y,x*x,x*y,y*y),2)
        base = np.sqrt(ownership)*np.exp(-.14*(x*x+y*y))
        w = base/(1+z*z)
        for c in [.28,.14,.10,.10]:
            H = design.transpose(0,2,1)*w[:,None]
            M = H@design+np.diag([.004,.01,.01,.14,.14,.14])
            b = np.linalg.solve(M,H@z[:,:,None])
            err = z-(design@b)[:,:,0]
            w = base/(1+(err/c)**4)
        n = np.c_[-b[:,1:3,0],np.ones(len(md))]
        point = assimilate(est,.05)
        dz = b[:,0,0]-np.sum(n*(point-est),axis=1)
        # Correct only the normal component, smooth over neighboring sites.
        delta = n*(dz/np.sum(n*n,axis=1))[:,None]
        est = point+B@np.linalg.solve(B.T@B+.00035*np.eye(B.shape[1]),B.T@delta)
    return est
PY
