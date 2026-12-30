"""Independently integrate dense first-packet covariances and test later transitions."""
import numpy as np
from scipy.special import softmax
import torch
import verify as v
from eeg import config, spatial, inference as filt, views

torch.set_num_threads(1)
rng = np.random.default_rng(675398)
for name in v.REGIMES:
    packets = v.stream(rng, name, config, spatial)
    r, (G, X, _, _) = next(packets)
    live = v.reference_lead_field(config, spatial, r['coeff'], r['cap'], r['poles'])
    D = r['leads'][0]
    M, C = D.shape
    y = r['y'][0]
    L = y.shape[1]
    gap = r['gap'][0]
    sites = np.r_[np.flatnonzero(D.any(0)), C]
    alpha = r['dynamics'][0]
    p, sd, rho = r['fault']
    A = np.column_stack((live, r['ocular'])) * r['amp'][0]
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    kernel = r['decay']**lag[:, :, None] * np.cos(lag[:, :, None]*np.pi*r['freq']/100)
    W = r['drive'].transpose(1, 0, 2).reshape(L*C, 2)
    V = np.einsum('ik,jk,abk->aibj', A, A, kernel).reshape(L*C, L*C) + W@W.T
    ix = [(i,j) for i in range(M) for j in range(L if i<M//2 else L-gap)]
    obs = np.array([y[i,j] for i,j in ix])
    noise = np.diag([r['sigma'][0,i]**2 for i,j in ix])
    score = np.zeros((gap+1,len(sites)))
    for d in range(gap+1):
        # Simulate each electrode impulse independently, including missed ticks.
        mat = np.zeros((len(ix),L,C))
        for b,(lead,t) in enumerate(ix):
            t += (lead >= M//2)*d
            mat[b,t] = D[lead]
            for j in range(t):
                mat[b,j] = -(1-alpha)*alpha**(t-1-j)*D[lead]
        proj = mat.reshape(len(ix), L*C)
        cov = proj@V@proj.T + noise
        for j,e in enumerate(sites):
            R = cov.copy()
            if e<C:
                R += mat[:,:,e] @ (sd**2*rho**lag) @ mat[:,:,e].T
            base = 1-p if e==C else p/(M+1)
            score[d,j] = np.log(base)-.5*(np.linalg.slogdet(R)[1]+obs@np.linalg.solve(R,obs))
    inst = views.instrument()
    signal, clock, fault = inst.recover(r,G)
    joint = inst._history[2]
    err = np.max(np.abs(softmax(score)-joint[:,sites]))
    assert err < 1e-6
    # Literal sum over the old hidden pair and all transition branches.
    r2, _ = next(packets)
    used = np.r_[np.flatnonzero(r2['leads'][0].any(0)), C]
    predicted = filt.discrete(r2,joint,used)
    _, _, h, k = r2['dynamics']
    p2 = r2['fault'][0]
    direct = np.zeros_like(predicted)
    for d,e in np.ndindex(joint.shape):
        keep = h if e in used else 0.
        for n,f in np.ndindex(direct.shape):
            renewal = (1-p2 if used[f]==C else p2/(M+1))/(gap+1)
            direct[n,f] += joint[d,e]*((1-keep)*renewal+
                keep*(e==used[f])*(k*(d==n)+(1-k)/(gap+1)))
    delta = np.max(np.abs(predicted-direct))
    assert delta < 1e-12
    print(name, 'posterior max error',err,'transition max error',delta)
