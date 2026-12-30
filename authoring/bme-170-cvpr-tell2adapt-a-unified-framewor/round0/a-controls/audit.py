"""Mechanical checks of coordinate conventions and negative cases."""
from judge import check
from phantom import REGIMES,phantom,reference
import numpy as np
from cine import reconstruct

def rejected(c,p):
    try:
        check(c,p,truth,*data[-2:],data[0].shape[1:])
    except ValueError:
        return
    raise AssertionError('invalid trajectory passed')

for i,name in enumerate(REGIMES):
    data,truth=phantom(name,np.random.SeedSequence([1703,i,0]))
    c,p=reconstruct(*data)
    g=reference(truth,c)
    assert np.all(check(c,g,truth,*data[-2:],data[0].shape[1:])==0)
    rejected(c+7,p)
    bad=p.copy()
    bad[0,0,0]=bad[0,1,0]
    rejected(c,bad)
    bad=p.copy()
    bad[-1,1,-1]=34
    rejected(c,bad)
    # A whole-pixel outer expansion changes sector thickness by exactly one spacing.
    bad=g.copy()
    bad[:,1]+=1
    loss=check(c,bad,truth,*data[-2:],data[0].shape[1:])
    assert loss[0]==loss[3]==0 and abs(loss[-1]-data[-2])<1e-10
    # Add a constant area offset on frame zero only. Both cyclic increments must count.
    bad=g.copy()
    bad[0,0]=np.sqrt(bad[0,0]**2+1)
    loss=check(c,bad,truth,*data[-2:],data[0].shape[1:])
    exact=np.sqrt(2/len(c))/np.mean(g[:,0]**2)/data[-1]
    assert abs(loss[3]-exact)<1e-10
print('Metric and negative geometry checks passed for all',len(REGIMES),'regimes.')
