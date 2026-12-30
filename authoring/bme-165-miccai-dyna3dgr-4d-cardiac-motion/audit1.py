"""Independent arithmetic and metadata cross-check of the two graded suites."""
from pathlib import Path
import numpy as np
import json,re
import generator as g

root=Path('/runs')
pub=Path('CONTRACT.md').read_text()
table=np.array([list(map(float,line.split('|')[3:5])) for line in pub.splitlines()
                if re.search(r'^\| (Tracking |Volume ratio |Intrinsic shape |Reconstruction |Velocity )',line)])
assert table.shape==(5,2)
for run,seed in [('dev1',g.SEED),('fresh1',int(Path('/seed').read_text()))]:
    path=root/run/'results.json'
    data=json.loads(path.read_text())
    cases={c['name']:c['details'] for c in data['cases']}
    Q=[]
    for spec in g.SUITE_SPECS:
        rng_seed=np.random.SeedSequence([seed+250149*(int(spec['name'][-1])-1),spec['protocol'],spec['variant']])
        c,_=g.generate_sequence(dict(spec,seed=rng_seed),lambda *x:np.zeros(x[0]))
        for k in ['profile','mix','weights']:
            assert np.all(c[k]>=0) and np.allclose(c[k].sum(-1),1,atol=1e-12,rtol=0)
        assert np.all(c['cine'][~c['valid']]==0)
        t,z,h,w=c['cine'].shape
        q2=0.
        for ti,zi in np.ndindex(t,z):
            energy=0.
            for ki in range(t):
                coeff=c['mix'][zi,ti,ki]*c['profile'][ki,zi]
                energy+=coeff@coeff
            q2+=c['valid'][ti,zi].sum()*energy
        Q.append(np.sqrt(q2/c['cine'].size))
        # Independent normalized ED response derivative.
        def response(delta):
            delta=c['center'][:,None]+delta-c['nodes']
            K=np.exp(-np.sum(delta**2,axis=2)/(2*c['radius']**2))
            return K/K.sum(1,keepdims=True)
        assert np.max(abs(response(0)-c['weights']))<1e-12
        for j,step in enumerate(np.eye(3)*.0001):
            assert np.max(abs((response(step)-response(-step))/.0002-c['spatial'][:,:,j]))<1e-9
    qerr=np.max(abs(np.array(Q)-cases['worst_regime']['Q']))
    assert qerr<1e-12
    scores=np.array([list(cases[spec['name']]['metrics'].values()) for spec in g.SUITE_SPECS])
    values=np.array(Q)[:,None]*scores
    groups=[np.linalg.norm(chunk,axis=0)/np.sqrt(6) for chunk in np.split(values,4)]
    for i,(key,vec) in enumerate([('pooled',scores.mean(0)),('worst_regime',np.max(groups,axis=0))]):
        assert np.max(abs(vec-list(cases[key]['metrics'].values())))<1e-12
        assert np.array_equal(table[:,i],list(cases[key]['limits'].values()))
        assert np.all(vec<=table[:,i])
    print(run,'Q range',min(Q),max(Q),'max Q error',qerr,'public limits and statistics agree')
