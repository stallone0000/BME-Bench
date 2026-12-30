"""Independent numerical and integration checks for the private rehearsal."""
import sys
sys.path[:0]=['/tests','/workspace']
import numpy as np
from scipy.linalg import solve
from scipy.optimize import linprog
from core.rcmodel import harmonic,geometry
from driver import run
import grade,workload as physics

n,m = physics.N_EVAL,physics.M_EVAL
original = physics.solve_ctmc
def check_ctmc(F,Dr,Dp):
    q,mu = original(F,Dr,Dp)
    rates = physics.directed_rates(F,Dr,Dp)
    flux = rates*np.exp(-F[...,None])
    np.testing.assert_allclose(flux[:-1,:,1],flux[1:,:,0],rtol=1.e-12)
    np.testing.assert_allclose(flux[:,:,3],np.roll(flux[:,:,2],-1,axis=1),rtol=1.e-12)
    # Construct the embedded jump chain from directed rates.
    sites = np.arange(n*m).reshape(n,m)
    neighbors = np.stack([np.roll(sites,b,axis=ax)[1:-1].ravel()
                          for ax in [0,1] for b in [1,-1]],axis=1)
    P = np.zeros((q.size,n*m))
    a = rates[1:-1].reshape(-1,4)
    P[np.arange(q.size)[:,None],neighbors] = a/a.sum(1)[:,None]
    direct = solve(np.eye(q.size)-P[:,m:-m], P[:,-m:].sum(1))
    np.testing.assert_allclose(q.ravel(),direct,rtol=0,atol=1.e-11)
    return q,mu

physics.solve_ctmc = check_ctmc
rng = np.random.default_rng(519239)
for g in range(physics.N_REGIMES):
    for land in range(12):
        cv,t,c,ids,ends,p,mu=physics.generate_window(g,rng,regime_idx=land)
        assert (c[t==0]==0).all() and not c[0,:,0].any() and not c[-1,:,1].any()
        assert (ids>=m).all() and (ids<(n-1)*m).all() and (ends.sum(1)==2).all()
        assert np.all((cv>=0)&(cv<=1)) and abs(mu.sum()-1)<1e-12
        stock = 4+np.bincount(ids-m,minlength=p.size)
        cap = 2.5*stock/stock.sum()
        # Solve the resource LP independently with a split-probability objective.
        reward = 2*p.ravel()*(1-p.ravel())
        res = linprog(-reward,A_eq=np.ones((1,p.size)),b_eq=[1.],
                      bounds=np.column_stack((np.zeros(p.size),cap)))
        assert res.success
        pred = run(cv,t,c,ids,ends)
        assert np.max(pred[2].ravel()-cap)<1e-12
        losses = grade._compute_window_sq_losses(pred[None],p[None],mu[None],cap[None])
        assert abs(losses['split_regret'][0]+(res.fun+pred[2].ravel()@reward)/2)<1e-10
        rho = mu*p*(1-p)
        ideal = np.stack((p,mu,rho/rho.sum()))[None]
        ideal[0,0,0,0] += 1.e-4
        losses = grade._compute_window_sq_losses(ideal,p[None],mu[None],cap[None])
        assert abs(losses['neighbor_diff'][0]*(2*n-3)*m-4.e-8)<1e-15
        assert abs(losses['commitment'][0]*p.size-1.e-8)<1e-15
        assert max(losses['equilibrium'][0],losses['reactive_coverage'][0])<1.e-20
_,_,_,B,*_ = geometry(n,m)
g = np.exp(rng.normal(size=B.shape[0]))
v = rng.normal(size=(len(g),1))
_,jac = harmonic(B,g,m,v)
eps = 1.e-4
err = np.max(abs((harmonic(B,g*np.exp(eps*v[:,0]),m)-
                  harmonic(B,g*np.exp(-eps*v[:,0]),m))/(2*eps)-jac[:,0]))
assert err < 1.e-7
print('72/72 landscape-assay checks passed including embedded jump chain, detailed balance, LP and seam')
print('peak absolute sensitivity error',err)
