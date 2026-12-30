import json
import wall,fit
from specimens import *
fixtures=json.load(open('/tests/fixtures.json'))
assert fixtures[:8]==json.load(open('/aux/b-original/fixtures.json'))
out=[]
for ix,(c,y,d) in enumerate(fixtures):
    i,seed=schedules[ix]
    m=np.array(design[i][3])
    y=list(map(np.array,y))
    z=fit.transfer(c,m)
    pred=history(c,z,c['protocol'],wall.sweep)
    actual=errors(pred,y)/d
    assert np.all(actual/limits[c['regime']]<.85)
    ref=target(c,m,wall.sweep)
    err=errors(ref,y)/d
    assert max(err)<1.e-4
    out.append(dict(index=ix,seed=seed,scores=actual.tolist(),max_reference_delta=max(err),min_denominator=min(d)))
print(json.dumps(out,indent=2))
