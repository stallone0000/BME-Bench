from verify import compute_metrics,generate_regime,REGIMES
import numpy as np
from collections import defaultdict
from statistics import mean
rng=np.random.default_rng(222)
for cfg in REGIMES:
    inp,t=generate_regime(cfg,B=24)
    q=t["q_true"]
    assert np.all((0<=q)&(q<=.8))
    v=t["v_true_7"]
    f,h=t["failed_shot"],t["shadow_shot"]
    assert (f!=h).all()
    def score(e,d):
        return compute_metrics(q+e,q,v+d,v,f,h)
    assert not any(score(0,0).values())
    for k,z in zip([f,h],["Loss","Intact"]):
        e=np.zeros_like(q)
        e[:,4*np.arange(len(f))+k]=.1
        m=score(e,0)
        assert abs(m[z]-(.1 if z=='Loss' else .1/3))<1e-14
        assert all(m[other]==0 for other in {"Loss","Intact","Late","Quiet"}-{z})
    e=rng.random(q.shape)*.03
    d=rng.normal(size=v.shape)
    r=score(e,d)
    expected=defaultdict(list)
    def rms(x):
        return np.linalg.norm(x)/max(len(x),1)**.5
    for j in range(q.shape[1]):
        expected["Core"].append(rms(e[q[:,j]>=.22,j]))
        expected["Spill"].append(rms(e[q[:,j]<.035,j]))
        expected["Late"].append(rms(d[:,j]))
    for i in range(len(f)):
        block=e[:,4*i:4*i+4]
        rest=[j for j in range(4) if j not in (h[i],f[i])]
        mid=(block[:,rest[0]]+block[:,rest[1]])/2
        for j in range(4):
            key="Loss" if f[i]==j else "Shadow" if h[i]==j else "Quiet"
            expected[key].append(rms(block[:,j]-mid))
    expected["Intact"]=expected.pop("Shadow")+expected["Quiet"]
    assert expected.keys()==r.keys() and max(abs(mean(expected[k])-r[k]) for k in r)<1e-13
    print(cfg['name'],'ok')
