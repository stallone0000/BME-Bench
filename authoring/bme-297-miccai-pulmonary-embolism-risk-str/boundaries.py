import sys
sys.path[:0]=['/workspace','/tests']
import pipeline
import numpy as np
import phantom,grade

# Check threshold equality, direction, terminal weighting and fractional volume.
raw, d, _ = phantom.generate(np.random.default_rng(833), 0)
case = pipeline.prepare(raw)
assert np.allclose(case['blood'],raw['pool'] + raw['transit'].sum(0) + raw['transit'])
assert np.linalg.norm(raw['transit'].sum(0))>1
aligned = pipeline.align(case,d)
for i,k in enumerate(d):
    assert np.array_equal(aligned['hu'][i,1],raw['hu'][i,1,4+k:36+k],equal_nan=True)
    assert np.array_equal(aligned['radius'][i,0],raw['radius'][i,0,4:36])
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
        np.testing.assert_allclose(pipeline.indices(g,f),grade.summary(raw,f),atol=1e-12,rtol=0)
print('passed independent threshold-side, calibration and coordinate checks')
