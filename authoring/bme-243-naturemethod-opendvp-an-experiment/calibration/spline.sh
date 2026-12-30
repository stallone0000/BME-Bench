#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate(/,$d' coverage_qc.py
cat >> coverage_qc.py <<'PY'
def calibrate(adata):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return estimate(adata)


def estimate(adata):
    from recovery import decompose
    # Additive instrument surface in log units. Constrain the gauge for
    # each protein, including runs where its intensity is unobserved.
    rt = adata.var.RT.to_numpy(float)
    window = adata.var['Protein.Names'].to_numpy()
    bands = np.eye(len(np.unique(window)))[np.unique(window,return_inverse=True)[1]]
    from scipy.interpolate import BSpline
    knots = np.r_[np.zeros(4),np.arange(1,9)/9,np.ones(4)]
    curve = BSpline.design_matrix(rt,knots,3).toarray()
    B = np.column_stack([bands,curve[:,1:]])
    B = np.linalg.qr(B)[0]
    y = adata.X
    offset = np.zeros_like(y)
    for i in range(3):
        target = np.nanmedian(y-offset,axis=0) if i==0 else pred
        residual = y-target
        for j in range([9,6,5][i]):
            step = np.nan_to_num(residual-offset)
            limit = [max(.5,2.*.73**j),.38,.32][i]
            change = np.clip(step,-limit,limit)
            offset += 1.23*(change@B)@B.T
            offset -= offset.mean(0)
        if i<2:
            pred = decompose(adata,y-offset,9)
    pred = decompose(adata,y-offset,12)
    offset += disentangle(adata,pred,B)
    return offset

def disentangle(adata, pred, B):
    # A residual response along a biological sample direction is hard
    # to distinguish from true expression by row normalization. Estimate
    # that overlap using sparsity of protein loadings across programs.
    obs = adata.obs
    group = (obs.slide*3+obs.niche).to_numpy()
    g = np.eye(6)[group]
    f = obs[['tumor','immune']].to_numpy()/100
    D = np.c_[g,f]
    q = np.linalg.qr(D)[0]
    residual = pred - q@(q.T@pred)
    from scipy.linalg import eigh
    _, U = eigh(residual@residual.T,subset_by_index=[len(pred)-8,len(pred)-1])
    # Whiten and rotate to resolve concentrated protein modules.
    L = U.T @ residual
    scale = np.linalg.norm(L,axis=1,keepdims=True)
    L /= scale
    rot = np.eye(len(U.T))
    for _ in range(26):
        h,_,v = np.linalg.svd(((rot@L)**3)@L.T)
        rot = h@v
    scores = (rot@L)*np.sqrt(pred.shape[1])
    reg = np.linalg.pinv(D)@pred
    # Estimate projection of each latent field on baseline covariates
    # via robust regression. Include elution and window nuisance columns.
    joint = np.c_[scores.T,B]
    weights = reg@np.linalg.pinv(joint.T)
    for _ in range(8):
        a = 1/np.hypot(reg-weights@joint.T,.09)
        wj = joint.T*a[:,None,:]
        weights = np.linalg.solve(wj@joint,wj@reg[:,:,None])[:,:,0]
    factors = U@(scale*rot.T)/np.sqrt(pred.shape[1])+D@weights[:,:8]
    # Paired niche means and contrasts, phenotype effects and fields.
    A = np.c_[g[:,:3]+g[:,3:],(g[:,3:]-g[:,:3])*.5,f,factors]
    coef = np.linalg.pinv(A)@pred
    coef[:3] -= coef[:3].mean(0)
    # Allow high uncertainty for phenotype effects in homogeneous niches.
    eps = np.array([.06]*3+[.055]*3+[.18]*2+[.016]*8)[:,None]
    projection = coef@B
    for _ in range(14):
        w = 1/np.hypot((coef-projection@B.T)/eps,1)**1.65
        wb = B.T*w[:,None,:]
        projection = np.linalg.solve(wb@B,wb@coef[:,:,None])[:,:,0]
    return (A-A.mean(0))@projection@B.T

PY
sed -i '/^def recover(/,$d' recovery.py
cat >> recovery.py <<'PY'
def recover(adata):
    from threadpoolctl import threadpool_limits
    with threadpool_limits(limits=1):
        return decompose(adata,adata.X,18,True)


def decompose(adata,x,iters,final=False):
    from scipy.linalg import eigh
    from scipy.spatial.distance import cdist
    obs = adata.obs
    group = (obs.slide*3+obs.niche).to_numpy()
    g = np.eye(6)[group]
    f = obs[['tumor','immune']].to_numpy()/100
    D = np.c_[g,f]
    q = np.linalg.qr(D)[0]
    # Taper across spatial distance within a single section.
    coords = obs[['x','y']].to_numpy()
    d = cdist(coords,coords)
    K = np.exp(-.5*(d/310)**2)*(group[:,None]//3 == group//3)
    K /= K.sum(1)[:,None]
    pred = np.array([np.nanmedian(x[group==k],0) for k in range(6)])[group]
    # Robust missing-data subspace iteration. Never feed gross positive
    # interference back into the estimate once the subspace has stabilized.
    for j in range(iters):
        delta = np.nan_to_num(x-pred)
        lim = max(.48,1.18*.86**j)
        change = np.clip(delta,-lim,lim)
        if j>=5:
            good = np.clip((1.03-.05*min(j-5,6)-delta)*4,0,1)
            change *= good
        fill = pred + (1 if j==0 else 1.18)*change
        bulk = q@(q.T@fill)
        rest = fill-bulk
        if j==0:
            _, U = eigh(rest@rest.T,subset_by_index=[len(x)-8,len(x)-1])
        else:
            U = rest@(rest.T@U)
        U += .045*(K@U-U)
        U = np.linalg.qr(U-q@(q.T@U))[0]
        load = U.T@rest
        pred = bulk + U@load
    if final:
        residual = np.nan_to_num(x-pred)
        pred += .12*residual*np.clip((.67-residual)*5,0,1)
    return pred
PY
