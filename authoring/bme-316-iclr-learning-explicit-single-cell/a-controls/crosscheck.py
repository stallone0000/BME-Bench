"""Direct numerical cross-check of shapes, time and sign conventions."""
import sys
sys.path.insert(0, '/tests')
import grade
import numpy as np
from scipy.linalg import expm
from scipy.spatial.distance import cdist
from scipy.optimize import linear_sum_assignment

rng = np.random.default_rng(212)
_, truth = grade.panel(rng, grade.SETTINGS[1])
x, W, indices, law = truth
A = law*.86
A[:, 2, 3] += .07
assert max(abs(grade.scores(law,truth))) < 1e-13


def cost(p,r):
    C = cdist(p,r)
    return C[linear_sum_assignment(C)].mean()


def laplace(p,r):
    return np.exp(-np.maximum(1e-8, cdist(p,r,'cityblock')/5)).mean()


def predict(a,z):
    early, mid, late = [z@expm(t*a).T for t in [.62,1.18,1.76]]
    contrib = (W@a@W.T)[None,:,:]*(z@W.T)[:,None,:]
    return early, mid@a.T, late, contrib[:, ~np.eye(14,dtype=bool)]


w, kernel, vel, over, under = [], [], [], [], []
for j in range(len(x)):
    p, u, l, C = predict(A[j],x[j])
    r, v, k, D = predict(law[j],x[j])
    w.append(cost(p,r))
    kernel.append(laplace(l,l)+laplace(k,k)-2*laplace(l,k))
    if j in indices:
        vel.append((u-v)**2)
    for b in (-1, 1):
        delta = np.maximum(b*C,0)-np.maximum(b*D,0)
        over.append(np.maximum(delta,0)**2)
        under.append(np.minimum(delta,0)**2)

ref = [np.mean(w),np.mean(kernel)] + [np.sqrt(np.mean(a)) for a in [vel,over,under]]
got = grade.scores(A,truth)
print('max absolute error',max(abs(got-ref)))
np.testing.assert_allclose(got,ref,rtol=0,atol=2e-13)
for m in [np.nan, np.inf, .00001]:
    bad = A.copy()
    bad[0,0,3] = m
    try:
        grade.scores(bad,truth)
    except ValueError:
        continue
    raise AssertionError('accepted invalid operator')
print('OK')
