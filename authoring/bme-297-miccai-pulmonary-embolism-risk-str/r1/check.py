import sys
from pathlib import Path
sys.path[:0]=['/workspace','/tests']
import pipeline
import numpy as np
import generator as gen
import ref_checks

contract = Path('/workspace/CONTRACT.md').read_text()
table = [row.split('|')[1:-1] for row in contract.splitlines() if row.startswith('| ')][-5:]
bounds = np.array([list(map(float,row[1:])) for row in table])
assert [row[0].strip() for row in table]==['1','2','3','4','Pooled']
np.testing.assert_array_equal(bounds,[[row[a] for a in gen.AXES] for row in [*gen.LIMITS.values(),gen.POOLED_LIMITS]])
assert np.all(bounds[-1]<bounds[:-1].mean(axis=0))
print("30 ceilings match, pooling strictly stronger for all six")
rng = np.random.default_rng(223948)
for i,spec in gen.REGIME_SPECS.items():
    offsets=set()
    counts = np.zeros(3,dtype=int)
    for _ in range(150):
        raw,y = gen.generate_case(spec,rng)
        case = pipeline.prepare(raw)
        np.testing.assert_allclose(case['blood'],raw['pool'] + raw['transit'])
        offsets.update(y['shifts'])
        aligned = pipeline.align(case,y['shifts'])
        for name in ('ray','radius','hu'):
            stations = np.arange(4,36)+y['shifts'][:,None]
            np.testing.assert_array_equal(aligned[name][:,1],np.take_along_axis(raw[name][:,1],stations,axis=1))
            np.testing.assert_array_equal(aligned[name][:,0],raw[name][:,0,4:36])
        for f in y['field']:
            turns = np.diff(np.r_[0,(f>0).astype(int),0])
            widths = np.nonzero(turns<0)[0]-np.nonzero(turns>0)[0]
            assert np.all((widths>=2)&(widths<=16))
            counts[len(widths)]+=1
    assert offsets==set(range(-3,4)) and counts.min()>0
    print(i,"clear, single, tandem",counts,"offsets",sorted(offsets))
l=raw['level']
f=np.zeros((len(l),32))
f[l==1,4]=.25
f[l==4,17]=.75
g=pipeline.tree(raw['parent'],l)
out=pipeline.indices(g,f)
assert out[0]==1 and np.isclose(out[2],.8)
f[l==1,4]=np.nextafter(.25,1.)
assert pipeline.indices(g,f)[0]==.5
for thr in [1e-6,.25,.5,.75,1]:
    for v in [np.nextafter(thr,0.),thr,min(1.,np.nextafter(thr,2.))]:
        f.fill(v)
        np.testing.assert_allclose(pipeline.indices(g,f),ref_checks.independent_indices(raw['parent'],l,f),atol=1e-12,rtol=0)
print('Independent threshold tests passed')
