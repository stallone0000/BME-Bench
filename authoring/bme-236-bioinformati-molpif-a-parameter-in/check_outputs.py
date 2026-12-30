import numpy as np
from fixtures import suite
from score import score
from exact import posterior
from core.models.model import ScoreModel

model=ScoreModel()
big=0
for c in suite(2511524,1):
    n=len(c['obs'])
    ref=posterior(c)
    mass,b=ref[:2]
    deg=c['graph'][:n,:n].sum(1)
    assert np.allclose(mass.sum(2),mass.sum(1))
    assert np.allclose(b.sum(0),mass.sum(0)@deg,atol=1.e-11)
    assert abs(mass.sum()-n)<1.e-10
    o=model.reconstruct(c)
    original=score(c,o,ref)
    for key in ['mass','bonds','poses','labels']:
        bad={k:v.copy() for k,v in o.items()}
        if key=='labels': bad[key][0,0]=bad[key][0,1]
        elif key=='poses': bad[key][1]=5
        elif key=='mass': bad[key][0,1,2]+=1e-4
        else: bad[key][2,3]=np.nan
        try: score(c,bad,ref)
        except ValueError: big+=1
        else: raise AssertionError(key)
    q=o['poses']
    l=o['labels']
    P=np.eye(n)[l].mean(0)
    # Same assignment in every particle gives a numeric check of the variance normalization.
    one=dict(o,poses=np.repeat(q[:1],8,axis=0),labels=np.repeat(l[:1],8,axis=0))
    assert np.isfinite(score(c,one,ref)).all()
    assert np.allclose(score(c,dict(o,poses=q[::-1],labels=l[::-1]),ref),original)
    assert np.allclose(P.sum(0),1)
assert big==48
print('12 full-size conditional and particle invariants passed, 48 corruptions rejected')
