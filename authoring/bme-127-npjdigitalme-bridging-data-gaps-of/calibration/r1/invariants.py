"""Private numerical and conservation regressions against the frozen audit."""
import ast
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,'/workspace')
p = Path('/tests/grade.py')
tree = ast.parse(p.read_text())
tree.body = [n for n in tree.body if isinstance(n,ast.FunctionDef) and n.name in ('audit','require')]
exec(compile(tree,str(p),'exec'))

rng = np.random.default_rng(752)
d = np.repeat([1,2],10)
y = np.tile([1.,1.,0,0,0,0,0,0,0,0],2)
w = np.tile([.2,0,.2,.3,.3,0,0,0,0,0],(4,2))
history = []
for t in range(4):
    history.append((np.ones(len(d)) if not t else .35+1.3*(((d-1)>>(t-1))%2),
                    tuple(rng.normal(size=(len(d),n)) for n in (18,22,18,12))))
w[1,2:4] = [.055,.445]
w[3,3:5] = [.5,.1]
actual = audit(history,d,y,w)
independent = []
for b in range(4):
    grads = []
    for t,(a,B) in enumerate(history):
        x = B[b]*a[:,None]
        var = 1.e-24
        for j in [1,2]:
            for label,keep in [(1.,1),(0.,3)]:
                block = x[(d==j)&(y==label)]
                n = len(block)
                var += (n/10)**2*(1/keep-1/n)*np.linalg.norm(block-block.mean(0))**2/(n-1)
        grads.append((w[t]@x-.1*x.sum(0))/np.sqrt(var))
    v = np.linalg.solve(np.eye(4)-np.eye(4,k=-1)*.65,grads)
    independent.append(np.linalg.norm(np.vstack([v,.5*np.cumsum(v,axis=0)]))/2)
print('trajectory absolute difference',np.max(np.abs(actual-independent)))
assert np.allclose(actual,independent,atol=1.e-13,rtol=0)
for name,indices,values in [('changed support',[0,1],[0,.2]),('negative weight',[1],[-1.e-12]),
                            ('support or box',[2,3],[.05,.45]),('event mass',[0],[.21])]:
    bad=w.copy()
    bad[2,indices] = values
    try:
        audit(history,d,y,bad)
    except ValueError as e:
        assert str(e)==name, e
        print('rejected',name)
    else:
        raise AssertionError(name)
