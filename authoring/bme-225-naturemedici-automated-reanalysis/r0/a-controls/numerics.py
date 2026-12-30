"""Private regression cases. Run after installing the reference in the image."""
import sys
sys.path.insert(0, '/workspace')
from utils import emissions, estimate
from numpy.testing import assert_allclose


def site(parent='', dn=0.2, reads=None, phase=None):
    return dict(confirmed=parent, dn=dn, bias=0.5, error=0.01,
                reads=reads or [[0, 0]] * 3, phase=phase)


def check(sites, origin, scores, affected=True, fragments=()):
    data = dict(sites=sites, affected=affected, fragments=fragments)
    u, pq = estimate(data, [(0, 1)])
    assert_allclose(u, origin, atol=1e-11, rtol=0)
    assert_allclose(pq, [scores], atol=1e-11, rtol=0)


for p, parent in enumerate('MF'):
    for h, t in enumerate(emissions({'sites': [site(parent)]})):
        assert t[0][p] == (1, (h >> p) & 1)
        assert t[0][1-p] == (0, 0)
for affected in (True, False):
    check([site('M'), site('F')], [0, 1], [1, .25 if affected else .75], affected)
    check([site('M', phase=[1,0]), site(phase=[1,1])], [0, 1],
          [1, .20 if affected else .80], affected)
for n in (160, 250, 500, 10000):
    reads = [[n,n//2],[n,1],[n,n//2]]
    check([site(dn=.05, reads=reads), site('F')], [0, 1], [1, .5])

# Both sharing values lose over 1000 log units somewhere in the block.
# The evidence cancels by symmetry (bias and error complementary).
sites = [site('M'), site('F'), site('M')]
for s, k in zip(sites, (1000, 500, 0)):
    s.update(error=.25, bias=.75, reads=[[0,0], [0,0], [1000,k]])
check(sites, [0,1,0], [1,.25])
# Neither local optimum is compatible with the hard phase set.
reads = [[2000,1000],[2000,1],[0,0]]
check([site(dn=0,reads=reads,phase=[1,b]) for b in (0,1)], [.5,.5], [1,.25])
# The phase constraint forces the low-weight orientation of every fragment.
many = [[.1, [[0,1,.01],[1,1,.01]]]] * 1200
check([site('M'),site('F')], [0,1], [1,.25], fragments=many)
exact = [[0, [[0,1,0],[1,0,0]]]]
check([site('M'),site()], [0,1], [1,.20], fragments=exact)
try:
    estimate(dict(affected=True, sites=[site('M'),site('M')], fragments=exact), [])
except ValueError as exc:
    assert 'No compatible' in str(exc)
else:
    raise AssertionError('inconsistent zero-likelihood input accepted')
print('Confirmation, depth, phase, conflicting sharing evidence and fragment checks passed')
