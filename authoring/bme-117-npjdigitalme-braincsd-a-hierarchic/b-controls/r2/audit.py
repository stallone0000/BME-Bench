import sys
sys.path.insert(0,'/tests')
from pathlib import Path
import numpy as np
from phantom import sample,correlations
# Load definitions without starting evaluation.
exec(Path('/tests/evaluate.py').read_text().split('\ntry:\n    run()')[0])
rng = np.random.default_rng(9714)
for i in range(24):
    s,raw,y,x,d,e = sample(i)
    te = raw[3]-raw[3].mean(1,keepdims=True)
    read = np.einsum('tvi,ti->tv',raw[0],te)/(te**2).sum(1)[:,None]
    assert abs((read-raw[1]*raw[2][:,None])/raw[4][s['network']]-y).max()<1e-10
    assert np.allclose(d,np.stack([np.corrcoef(a.T) for a in [x,*np.split(x,5)]]))
    assert max(score(s,x,d,e,x,d,d,e))==0
    changes=s['basis']@rng.normal(0,.02,(60,160))
    pred=x+changes
    pre=correlations(pred[None])
    got=score(s,x,d,e,pred,pre,pre,pre)
    def norm(a):
        return np.linalg.norm(a)/np.sqrt(a.size)
    edge=np.triu(np.ones((160,160),bool),1)
    ref=[norm(changes[s['valid']]),norm(changes[~s['valid']]),norm((pre-d)[0,edge]),norm((pre-d)[1:,edge])]
    group=s['network']
    diff=pre-d
    means=np.array([[diff[1:,group==j][:,:,group==k].mean((1,2)) for j in range(6)] for k in range(6)])
    ref.extend([norm(np.diff(means,axis=-1)),norm((pre-e)[:,edge])])
    assert np.max(abs(np.array(ref)-got))<1e-12
    assert not s['valid'][[39,121,0 if i%2 else 199]].any()
    assert np.any((s['index'][:,:,:2]==s['index'][:,:,2:]).any(2))
    assert np.all(np.bincount(s['packet'])==32)
    assert np.linalg.eigvalsh(s['library']).min()>.379
def reject(why,*args):
    try:
        score(s,x,d,e,*args)
    except (ValueError,AssertionError) as ex:
        assert str(ex)==why,(why,ex)
        print('rejected',why)
    else:
        raise RuntimeError(why)
reject('projection',x+.01,d,d,e)
reject('constant time column',x*0,d,d,e)
reject('range',10*x,d,d,e)
reject('Pearson',x,d*.98,d,e)
reject('bounds',x,d,2*d,e)
bad=e.copy()
bad[0,0,0]=.99
reject('diagonal',x,d,d,bad)
bad=e.copy()
bad[0,0,1]=.9
reject('symmetry',x,d,d,bad)
bad=e.copy()
bad[0,:3,:3]=2*np.eye(3)-1
reject('PSD',x,d,d,bad)
print('24 clean identity and independent perturbation checks passed')
