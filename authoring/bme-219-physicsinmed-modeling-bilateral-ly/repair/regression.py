"""Small analytic planner regressions, independent of the hidden generator."""
import numpy as np
from planning import optimize

n = 8
target = np.tile(np.repeat(np.eye(n), 3, axis=0), (3, 1, 1))
case = dict(target=target, cord=np.zeros((3, 4, n)), organ=np.zeros((3, 3, 12, n)),
            bath=np.ones(n), scans=np.zeros((2, 8), dtype=int), tau=.2)
ids = np.arange(256)
def misses(*pairs):
    return sum(p * ((s & ~ids) != 0) for s, p in pairs)[None, :]

f, w = optimize(case, misses((1, .1)))
assert f == 0 and w.dtype == np.float64 and not w.any()

# Both levels require the same column. The second never wins an argmax.
shared = target.copy()
shared[:, 3:6] = .9 * shared[:, :3]
f, w = optimize(dict(case, target=shared), misses((192, .5)))
assert f == 192 and abs(w[0] - 1 / .9) < 1e-8

# A cheap column is hot in just one setup. A second violates only cord.
a = target.copy()
a[:, :3, :3] = 1
a[:, 3:9] = 0
a[2, 0, 0] = 2
cord = case["cord"].copy()
cord[1, 2, 1] = 1.
f, w = optimize(dict(case, target=a, cord=cord), misses((128, .5)))
assert f == 128 and w[0] <= .32 + 1e-8 and w[1] <= .65 + 1e-8 and w[2] >= .03-1e-8

# The lowest-risk one-level mask cannot be covered, but the next one can.
a = target.copy()
a[:, :3] = 0
f, w = optimize(dict(case, target=a), misses((128, .15), (64, .12)))
assert f == 64 and w[1] >= 1-1e-8

# The first three one-level masks and every two-level mask are infeasible.
a = target.copy()
a[:, :9] = 0
f, w = optimize(dict(case, target=a), misses((128,.062), (64,.061), (32,.06), (16,.059)))
assert f == 16 and w[3] >= 1-1e-8

# K+1 eliminates residual at little extra integral exposure via the shared beam.
f, w = optimize(dict(case, target=shared), misses((128, .5), (64, .19)))
assert f == 192 and w[0] >= 1/.9-1e-8
print("6 analytic regressions passed")
