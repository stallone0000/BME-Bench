#!/bin/bash
set -eu
sed -i '/^def calibrate(/,$d' coverage_qc.py
cat >> coverage_qc.py <<'PY'
def calibrate(adata):
    # Robust per-run fit to joint elution and isolation response. Revisit
    # protein baselines after removal of run effects under censoring.
    y = adata.X
    rt = adata.var.RT.astype(float).to_numpy()
    win = pdummy(adata.var['Protein.Names'])
    grid = np.linspace(0,1,10)
    curve = np.exp(-.5*((rt[:,None]-grid)/.094)**2)
    basis = np.column_stack([win,curve])
    center = np.nanmedian(y,0)
    for _ in range(3):
        x = y-center
        w = np.isfinite(y).astype(float)
        for rep in range(4):
            wb = basis.T * w[:,None,:]
            lhs = wb @ basis + .08*np.eye(basis.shape[1])
            rhs = wb @ np.nan_to_num(x)[:,:,None]
            fit = np.linalg.solve(lhs,rhs)[:,:,0] @ basis.T
            w = np.nan_to_num(np.minimum(1,.40/(1.e-9+abs(x-fit))))
        fit -= fit.mean(0)
        center = np.nanmedian(y-fit,0)
    fit /= np.maximum(1., np.max(abs(fit),axis=0)/8.)
    return fit


def pdummy(series):
    return np.eye(series.nunique())[np.unique(series.to_numpy(),return_inverse=True)[1]]
PY
sed -i '/^def recover(/,$d' recovery.py
cat >> recovery.py <<'PY'
def recover(adata):
    # Group effects + cell composition regression, robust low-rank residuals.
    # Recover coherent spatial patterns, shrink single-ROI noise and outliers.
    from scipy.spatial.distance import cdist
    from scipy.linalg import eigh
    x = adata.X
    obs = adata.obs
    g = (obs.slide*3+obs.niche).to_numpy()
    cell = obs[['tumor','immune']].to_numpy()/100
    design = np.column_stack([np.eye(6)[g],cell])
    project = design @ np.linalg.pinv(design)
    xy = obs[['x','y']].to_numpy()
    smooth = np.exp(-.5*(cdist(xy,xy)/370)**2) * (g[:,None]//3==g//3)
    smooth /= smooth.sum(1)[:,None]
    from warnings import catch_warnings, simplefilter
    with catch_warnings():
        simplefilter("ignore", RuntimeWarning)
        med = np.array([np.nanmedian(x[g==k],0) for k in range(6)])
        pooled = np.array([np.nanmedian(x[g%3==k],0) for k in range(3)])
    pooled = np.where(np.isfinite(pooled), pooled, np.nanmedian(x,0))
    med = np.where(np.isfinite(med), med, np.tile(pooled,(2,1)))
    pred = med[g]
    for j in range(18):
        res = x-pred
        delta = np.nan_to_num(np.clip(res,-.82 if j<5 else -.53,.76 if j<5 else .44))
        updated = pred+delta
        base = project @ updated
        residual = updated-base
        eig, U = eigh(residual@residual.T,subset_by_index=[len(x)-11,len(x)-1])
        U = U+.12*(smooth@U-U)
        U = np.linalg.qr(U)[0]
        pred = base + (U*np.maximum(0,1-26/np.maximum(eig,1))) @ (U.T@residual)
    d = np.nan_to_num(x-pred)
    for slide in (0,1):
        rows = g//3 == slide
        centered = pred[rows]-pred[rows].mean(0)
        noise = np.minimum(d[rows]**2,.30**2).mean(0)
        gain = np.clip(1-.075*noise/(centered.var(0)+1.e-9),0,1)
        pred[rows] -= (1-gain)*centered
    return np.clip(pred + .15*d*np.exp(-.5*(d/.32)**2),0.,40.)
PY
