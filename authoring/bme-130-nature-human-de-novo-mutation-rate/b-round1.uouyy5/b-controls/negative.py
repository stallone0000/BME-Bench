import numpy as np
from pathlib import Path
import sys
b=Path(__file__).resolve().parent
sys.path.insert(0,str(b.parents[2]/'tasks'/b.parent.name/'tests'))
from metrics import evaluate
from cohort import REGIMES,generate
for name in REGIMES:
    for j in range(6):
        a,(y,x,c)=generate(name,j)
        for key in ('switch','flip','error','dropout','decay','slip','risk','father','orient','link'):
            assert np.all((0<=a[key])&(a[key]<=1))
        assert np.all(np.diff(a['pos'])>0)
        assert np.array_equal(x[1:],y[1:]!=y[:-1])
        assert np.array_equal(a['valid'],(a['depth'][:,:2].min(1)>=10)[:,None] & (a['depth'][:,2:]>=10))
        for key in ('calls','parents','desc'):
            val=a[key]
            assert not (val%a['unit'].reshape((-1,)+(1,)*(val.ndim-1))).any()
        assert (np.diff(a['calls'],axis=-1)>=0).all()
        assert (np.diff(a['parents'],axis=-1)>=0).all()
print('72 input and truth checks passed')
o=[y.astype(float),x.astype(float),np.eye(13)[np.where(a['valid'],c,0)]]
assert (evaluate(a,(y,x,c),o)[:,0]==0).all()
for label,index,ix,value in [('nan',0,0,np.nan),('negative',0,0,-.1),('start',1,0,1),('edge',1,1,1-o[1][1]),('simplex',2,0,.4),('mask',2,~a['valid'],np.eye(13)[1]),('shape',0,None,None)]:
    wrong=[v.copy() for v in o]
    if ix is None:
        wrong[index]=wrong[index][:-1]
    else:
        wrong[index][ix]=value
    try:
        evaluate(a,(y,x,c),wrong)
    except AssertionError:
        print(label,'rejected')
    else:
        raise AssertionError(label)
