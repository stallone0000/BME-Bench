from pathlib import Path
import sys
sys.path.insert(0,'/tests')
from grade import MEAN, WORST, np
for name in ('dev1','dev2','unseen1','unseen2','blind1','blind2','finaldev','strong_competent_baseline','decoupled_or_static'):
    lines = (Path('/runs')/name).read_text().splitlines()
    def load(tag):
        return np.array(next(l.split()[1:] for l in lines if l.startswith(tag+' ')),float)
    vals=np.array([l.split()[2:7] for l in lines if l.startswith('regime ')],float)
    assert len(vals)==12
    n,b,d,s,r=vals.T
    local=np.array([n,np.hypot(b,3*d),s,r,d+s]).T
    pooled=load('pooled')
    chk=vals.mean(0)
    chk[4]=np.sqrt((r*r).mean())
    assert np.allclose(pooled,chk,rtol=0,atol=1e-14)
    assert np.array_equal(local.max(0),load('worst'))
    passed=(pooled<=MEAN).all() and (local<=WORST).all()
    assert float(passed)==float(lines[-2])
    print(name,'reward',float(passed),'failed axes',int((pooled>MEAN).sum()),'local violations',(local>WORST).sum(1).tolist())
    if passed:
        gaps=1-np.r_[pooled/MEAN,local.max(0)/WORST]
        assert gaps.min()>=.15 and gaps.max()<=.24
        print('headroom',100*gaps)
