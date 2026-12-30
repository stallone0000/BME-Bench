"""Independent handoff and grading invariants on the current assay."""
import sys
from pathlib import Path
import itertools
import numpy as np

sys.path[:0] = ['/workspace', '/tests']
import hidden_suite as h
import verify
import bridge

caps = {}
for line in Path('CONTRACT.md').read_text().splitlines():
    fields = [x.strip() for x in line.split('|')[1:-1]]
    if len(fields) == 6 and fields[0] in h.CAPS:
        caps[fields[0]] = dict(zip(('dosage','singlet','escape','doublet','pair'),
                                   map(float,fields[1:]), strict=True))
assert h.CAPS == caps
specs = h.build_experiment_specs()
assert len({s.seed for s in specs}) == 18
rng = np.random.default_rng(3217)
for spec in specs:
    session = h.ExperimentSession(spec)
    k,w = spec.k,session.w
    prev,single,donor = session.build_discovery()
    assert np.bincount(donor[single],minlength=k).min() >= 26
    assert (~single).sum() == round(spec.rate*spec.n)
    for idx,(i,j) in enumerate(itertools.combinations(range(k),2)):
        assert verify.pair_column_index(k,i,j) == idx == verify.pair_column_index(k,j,i)
    for lane in range(1,5):
        q,dosage,dbl,s,pair = session.generate_lane(lane)
        for field in ('freq','het','ambient'):
            np.testing.assert_array_equal(prev[field][w:],q[field][:w])
        prev = q
        assert dbl.sum() == round(spec.m*q['prior'])
        d = q['alt'] + q['ref']
        assert d.max() <= 4 and (d.reshape(spec.m,2,w)>0).sum(2).min() >= 12
        p = rng.dirichlet(np.ones(k*(k+1)//2),spec.m)
        carried = bridge.transfer(q,p)
        v = 1/(1+q['burst']*np.maximum(d[:,w:].astype(float)-1,0))
        for field,raw in [('count',q['alt']),('total',d)]:
            expected = np.einsum('ih,ij,ij->hj',p[:,:k],v,raw[:,w:])
            assert not carried[field][:,w:].any()
            np.testing.assert_allclose(carried[field][:,:w],expected)
            assert np.all(expected.sum(0) <= (v*raw[:,w:]).sum(0)+1e-8)
        p[:,:k] = 0
        p /= p.sum(1,keepdims=True)
        assert not any(value.any() for value in bridge.transfer(q,p).values())
        mapping = rng.permutation(k)
        p.fill(0)
        p[~dbl,mapping[s[~dbl]]] = 1
        lookup = {x:y for y,x in enumerate(itertools.combinations(range(k),2),k)}
        p[dbl,[lookup[tuple(sorted(mapping[r]))] for r in pair[dbl]]] = 1
        err = verify.compute_lane_errors(dosage[np.argsort(mapping)],p,dosage,dbl,s,pair,mapping,k)
        assert not any(err.values())
print('PASS: 35 ceilings, 18 discoveries and 72 lanes, calibration continuity, transfer, conservation, donor and pair indexing, perfect predictions')
