"""Independent geometric spot checks on the two suites, without reading predictions."""
import sys
sys.path.insert(0,'/tests')
from grade import strain
from phantom import cohort,REGIMES,valid
import numpy as np
for seed in (6485192,int(sys.argv[1])):
    identity=0.
    ratio=[np.inf,-np.inf]
    maxnorm=0.
    for index in range(len(REGIMES)):
        a,u=cohort(seed,index)
        x=a['xyz']
        Q=np.linalg.qr(np.random.default_rng(index).normal(size=(3,3)))[0]
        identity=max(identity,np.abs(strain(a,(x@Q+12)-x)).max(),
                     np.abs(strain(a,-.2*x)+.18).max())
        vals=np.array([valid(x,a['faces']-1,m) for m in u])
        ratio=[min(ratio[0],vals.min()),max(ratio[1],vals.max())]
        maxnorm=max(maxnorm,np.linalg.norm(u,axis=2).max())
        assert np.allclose(np.linalg.norm(a['beam'],axis=2),1)
        assert np.all(a['sigma']>0)
        assert np.all(np.isfinite(u))
    assert identity<1e-12 and ratio[0]>=.05 and ratio[1]<=2.5 and maxnorm<=40
    print('seed',seed,'rigid and scaling maximum absolute strain error',identity,'true signed area ratio',*ratio,'maximum motion',maxnorm)
