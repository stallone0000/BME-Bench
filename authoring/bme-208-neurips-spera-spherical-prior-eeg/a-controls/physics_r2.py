"""Independent dense lag covariance and literal transition sum."""
import numpy as np
from scipy.special import softmax
import workloads as v
from eeg import inference

rng = np.random.default_rng(7380103)
for name in v.POPULATION_COUNTS:
    rec = v.generate_recording(rng, name)
    r = next(rec['packets'])
    # Interior values are continuous observations. Move samples off the rails
    # for this Gaussian identity check only.
    r['y'] *= .8
    live = v.reference_lead_field(r['coeff'], r['cap'], r['poles'])
    M, C = r['leads'][0].shape
    L = 10
    g = r['gap'][0]
    p, sd, rho = r['fault']
    A = np.column_stack((live, r['ocular'])) * r['amp'][0]
    lag = np.abs(np.subtract.outer(np.arange(L), np.arange(L)))
    kernel = r['decay']**lag[:, :, None] * np.cos(lag[:, :, None]*np.pi*r['freq']/100)
    W = r['drive'].transpose(1, 0, 2).reshape(L*C, 2)
    V = np.einsum('ik,jk,abk->aibj', A, A, kernel).reshape(L*C, L*C) + W@W.T
    ix = [(i,j) for i in range(M) for j in range(L if i<M//2 else L-g)]
    obs = np.array([r['y'][0,i,j] for i,j in ix])
    noise = np.diag([r['sigma'][0,i]**2 for i,j in ix])
    score = np.full((3,g+1,C+1), -np.inf)
    for q,D in enumerate(np.concatenate([r['leads'],r['reserve']])):
        alpha = r['dynamics'][0] ** [1.,1.18,.84][q]
        u = r['coupling'][q]
        U = V + np.kron(.995**lag*np.cos(lag*np.pi*r['mains'][0]/100), np.outer(u,u))
        for d in range(g+1):
            mat = np.zeros((len(ix),L,C))
            for b,(lead,t) in enumerate(ix):
                t += (lead >= M//2)*d
                mat[b,t] = D[lead]
                for j in range(t):
                    mat[b,j] = -(1-alpha)*alpha**(t-1-j)*D[lead]
            proj = mat.reshape(len(ix), L*C)
            cov = proj@U@proj.T + noise
            for e in np.r_[np.flatnonzero(D.any(0)), C]:
                R = cov.copy()
                if e<C:
                    R += mat[:,:,e] @ (sd**2*rho**lag) @ mat[:,:,e].T
                base = (1-p if e==C else p/(M+1))*(.6 if q==r['hint'][0] else .2)
                score[q,d,e] = np.log(base)-.5*(np.linalg.slogdet(R)[1]+obs@np.linalg.solve(R,obs))
    f = inference.Filter(r)
    f.step(r, rec['G'])
    err = abs(softmax(score)-f.last).max()
    assert err < 1e-6
    r2 = next(rec['packets'])
    trees = np.concatenate([r2['leads'],r2['reserve']])
    sites = np.stack([np.r_[np.flatnonzero(t.any(0)), C] for t in trees])
    pred = f.prior(r2, sites)
    direct = np.zeros_like(pred)
    _, _, h, k = r2['dynamics']
    p2 = r2['fault'][0]
    for b,d,e in np.ndindex(score.shape):
        weight = f.last[b,d,e]
        if not weight:
            continue
        jump = .18 if e == C else .52
        for q in range(3):
            mass = weight*(1-jump if q == b else jump/2)*(.6 if q==r2['hint'][0] else .2)
            keep = h if q==b and e in sites[q] else 0.
            for j,site in enumerate(sites[q]):
                renewal = (1-p2 if site==C else p2/(M+1))/(g+1)
                direct[q,:,j] += mass*((1-keep)*renewal + keep*(e==site)*(1-k)/(g+1))
                if e==site:
                    direct[q,d,j] += mass*keep*k
    delta = abs(pred-direct).max()
    assert delta < 1e-12
    print(name, 'posterior max error',err,'transition max error',delta)
