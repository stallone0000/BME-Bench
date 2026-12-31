"""Independent score checks in the private task image."""
import numpy as np
from scipy.spatial.distance import pdist
from run_verifier import REGIMES, generate_case, check_geometry, score_case
from interpolant_matcher import INTERP_MATCHER
from geometry import kabsch_numpy
from decoder import decode

for index, cfg in enumerate(REGIMES):
    args = generate_case(cfg, index, 0, INTERP_MATCHER)
    ref, bank, y0, yt, t, sigma, mask, truth = args
    p = decode(*args[:-1])
    assert check_geometry(truth, ref)[0]
    assert all(value == 0 for value in score_case(truth,truth,ref,mask,kabsch_numpy).values())
    mirror = truth.copy()
    mirror[...,0] *= -1
    ok, detail = check_geometry(mirror,ref)
    assert not ok and 'rigidity' in detail
    assert check_geometry(p,ref)[0]
    assert not mask.all() and (mask.reshape(-1,4,13).any(-1).sum(-1) >= 3).all()
    assert not y0[~mask].any() and not yt[~mask].any()
    assert all(pdist(q).min() >= 3 for q in bank)
    # Recompute using explicit pairs, independent iteration and reductions.
    def align(q):
        return np.array([kabsch_numpy(f,ref)[0] for f in q],dtype=float).reshape(-1,4,13,3)
    T = align(truth)
    E = align(p)-T
    def mean_length(v):
        return sum(np.linalg.norm(r) for r in v)/len(v)
    ranks = sorted((mean_length(T[k+2,c]-T[k,c]),k,c) for k in range(142) for c in range(4))
    motion = [mean_length(E[k+2,c]-E[k,c]) for _,k,c in ranks]
    gaps = []
    for k,c in zip(*np.where(~mask.reshape(-1,4,13).any(-1))):
        u = sum((j-6)*row for j,row in enumerate(T[k,c]))
        gaps.append(mean_length(E[k,c]@(np.eye(3)-np.outer(u,u)/(u@u))))
    i,j = np.triu_indices(52,1)
    contacts = np.array([(pdist(a)<10)^(pdist(b)<10) for a,b in zip(p,truth)])
    checks = [mean_length((p-truth).reshape(-1,3)),np.mean(motion[-114:]),np.mean(motion[:284]),
              contacts[:,i//13!=j//13].mean(),np.mean(gaps)]
    observed = list(score_case(p,truth,ref,mask,kabsch_numpy).values())
    np.testing.assert_allclose(checks, observed,rtol=0,atol=1e-12)
    print(cfg['name'], 'truth, reflection rejection, masks and scores OK')
