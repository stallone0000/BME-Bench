#!/bin/bash
set -eu
cd /workspace
sed -i '/^def calibrate(/,$d' coverage_qc.py
cat >> coverage_qc.py <<'PY'
def calibrate(adata):
    from recovery import decompose
    # Additive instrument surface in log units. Constrain the gauge for
    # each protein, including runs where its intensity is unobserved.
    rt = adata.var.RT.to_numpy(float)
    window = adata.var['Protein.Names'].to_numpy()
    bands = np.eye(len(np.unique(window)))[np.unique(window,return_inverse=True)[1]]
    phase = rt[:,None] * (2*np.pi*np.arange(1,4))
    B = np.column_stack([bands,rt,np.sin(phase),np.cos(phase)])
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
            pred = decompose(adata,y-offset,11)
    return offset
PY
sed -i '/^def recover(/,$d' recovery.py
cat >> recovery.py <<'PY'
def recover(adata):
    return decompose(adata,adata.X,20,True)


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
