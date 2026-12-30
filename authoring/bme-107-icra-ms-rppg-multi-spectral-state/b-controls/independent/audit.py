import numpy as np, json
from pathlib import Path
import loader,reader
code=Path('/tests/phantom.py').read_text().replace('    shape=np.cos(phase)','''    def angle(x):
        return tau/60*(base*x+.5*slope*(x-2.6)**2-np.cos(mod(x))@(amp/(tau*freq)))
    step=1.e-5
    numerical=(angle(T+step)-angle(T-step))*60/(2*step*tau)
    assert abs(offsets.mean())<1.e-12 and abs(offsets).max()<.045
    assert np.allclose(numerical,rate(T),rtol=0,atol=1.e-6)
    assert numerical.min()>40 and numerical.max()<200
    shape=np.cos(phase)''')
exec(code)
model=reader.calibrated()
rows={x['name']:x for x in json.load(open('/record'))['cases']}
err=[]
for i,name in enumerate(REGIMES):
    for j in range(3):
        s,q,g=clip(i,j)
        assert np.allclose(s['shutter'].sum(-1),1) and s['shutter'].min()>=0
        assert np.array_equal(s['video']==0,s['sigma']==0) and 0<=s['video'].min() and s['video'].max()<1
        assert abs(q).max()<3 and q.std(0).min()>1.e-6
        p=loader.restore(s)
        r=model.rate(p,reader.response_of(model,s,p))
        residual=r-g
        errors=[sum(abs(residual))/120,sum(abs(residual[k+15]-residual[k]) for k in range(105))/105]
        saved=rows[f'{name}/{j}']['errors']
        np.testing.assert_allclose(errors,[saved['rate'],saved['change']],atol=1.e-10,rtol=0)
        err.append(errors)
print(len(err),np.mean(err,0))
