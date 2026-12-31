"""Analytic checks of the target and stress-conditioned metric masks."""
import sys
sys.path.insert(0,'/tests')
import b_grader as g
import numpy as np
for cfg in g.HIDDEN_SESSIONS:
    d=g.generate_hidden_session(np.random.default_rng(55631),'/tests',cfg)
    X,L,xyz,active,regime=[d[key] for key in ('X','L','xyz','active','regime')]
    for state,n in ((True,5),(False,3)):
        for k in range(4):
            assert (((active==state)&(regime==k)).reshape(-1,32).sum(1)==n).all()
    def check(Y):
        return g.evaluate_session(X,Y,L,xyz,active,regime)
    assert not check(X*0)[0] and not check(X*9)[0]
    ok,_,scores=check(-X)
    assert ok
    for k,v in zip(g.CEILINGS['Pooled'],[2,2,0,0,2]):
        assert abs(scores[k]-v)<1.e-12
    delta=np.where(active, .02, .01)*(regime+1)
    ok,_,scores=check(X*(1+delta[:,None,None]))
    assert ok
    for k,row in enumerate(scores['by_stress'].values()):
        for key,v in zip(g.CEILINGS['Pooled'],[.01625,.01,0,.01625,.02]):
            assert abs(row[key]-v*(k+1))<1.e-12
    print(cfg['id'],'ok')
